#!/usr/bin/env python3
"""Genome-wide Viterbi prediction using learned parameters.

Single-pass parquet loading: reads each file once, partitions fibers by chromosome.
No Baum-Welch — uses pre-learned parameters from chrIII training.

Usage:
    python run_predict_genome.py --fasta PATH --kmer-model PATH \
        --parquet-dir DIR [--parquet-dir DIR ...] \
        --outdir results/ --workers 32
"""

import sys
sys.path.insert(0, '.')

import argparse
import numpy as np
import pickle
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count
from collections import defaultdict

import pyarrow.parquet as pq
from Bio import SeqIO

from fiberseq_hmm.hmm import viterbi, forward_backward
from fiberseq_hmm.emissions import (load_kmer_model, make_kmer_log_emission_seq,
                                     get_position_kmer_rates, OPEN, PROTECTED)
from fiberseq_hmm.transitions import make_log_initial_probs, make_distance_log_transition_matrices
from fiberseq_hmm.strand import (get_observable_positions, build_observation_vector,
                                  get_inter_observation_distances)


# Learned parameters from chrIII whole-chromosome training
LEARNED_LAMBDA = 97.5
LEARNED_ENRICHMENT = 5.92
LEARNED_P_METH_PROT = 0.0128
LEARNED_LOG_INIT = None  # will use 0.5/0.5


def load_genome(fasta_path):
    """Load all chromosomes from multi-record FASTA."""
    genome = {}
    for rec in SeqIO.parse(fasta_path, 'fasta'):
        genome[rec.id] = str(rec.seq).upper()
    return genome


def load_fibers_single_pass(parquet_paths, genome, kmer_rates,
                             min_qual=0.4, min_observable=20,
                             chunk_size=2_000_000):
    """Load all fibers from parquet in a single pass, partitioned by chromosome.

    Returns dict: chrom -> list of fiber dicts
    """
    # Precompute observable positions for each chromosome/strand
    print("  Precomputing observable positions...")
    obs_positions = {}  # (chrom, strand) -> positions array
    for chrom, seq in genome.items():
        if chrom == 'chrM':
            continue  # skip mitochondrial
        for strand in ['+', '-']:
            positions = get_observable_positions(seq, strand)
            obs_positions[(chrom, strand)] = positions
    print(f"  {len(obs_positions)} chrom/strand combinations")

    # Single pass through all parquet files
    fibers_raw = defaultdict(dict)  # chrom -> {read_id -> fiber_info}

    for pi, path in enumerate(parquet_paths):
        t0 = time.time()
        pf = pq.ParquetFile(path)
        columns = ['read_id', 'chrom', 'ref_position', 'ref_mod_strand',
                    'alignment_start', 'alignment_end', 'mod_qual']

        for batch in pf.iter_batches(batch_size=chunk_size, columns=columns):
            df = batch.to_pandas()
            df = df[(df['chrom'] != '.') & (df['chrom'] != 'chrM') & (df['ref_position'] > 0)]

            if len(df) == 0:
                continue

            # Group by chromosome
            for chrom, chrom_df in df.groupby('chrom'):
                if chrom not in genome:
                    continue

                # Get unique fibers in this batch
                fiber_info = chrom_df.groupby('read_id', as_index=False).agg({
                    'alignment_start': 'first',
                    'alignment_end': 'first',
                    'ref_mod_strand': 'first'
                })

                chrom_fibers = fibers_raw[chrom]
                for _, row in fiber_info.iterrows():
                    rid = row['read_id']
                    if rid not in chrom_fibers:
                        chrom_fibers[rid] = {
                            'read_id': rid,
                            'start': int(row['alignment_start']),
                            'end': int(row['alignment_end']),
                            'strand': row['ref_mod_strand'],
                            'meth_positions': set()
                        }

                # Methylation calls
                meth_df = chrom_df[chrom_df['mod_qual'] >= min_qual]
                for rid, pos in zip(meth_df['read_id'], meth_df['ref_position']):
                    if rid in chrom_fibers:
                        chrom_fibers[rid]['meth_positions'].add(int(pos))

            del df

        elapsed = time.time() - t0
        print(f"  File {pi+1}/{len(parquet_paths)}: {Path(path).name} ({elapsed:.0f}s)")

    # Build observation vectors per chromosome
    print("\n  Building observation vectors...")
    result = {}
    total_fibers = 0
    for chrom in sorted(fibers_raw.keys()):
        chrom_seq = genome[chrom]
        chrom_len = len(chrom_seq)
        fibers = []

        for fiber in fibers_raw[chrom].values():
            strand = fiber['strand']
            key = (chrom, strand)
            if key not in obs_positions:
                continue

            all_positions = obs_positions[key]
            fiber_start = max(fiber['start'], 0)
            fiber_end = min(fiber['end'], chrom_len)
            mask = (all_positions >= fiber_start) & (all_positions < fiber_end)
            positions = all_positions[mask]

            if len(positions) < min_observable:
                continue

            observations = build_observation_vector(positions, fiber['meth_positions'])

            fiber_dict = {
                'read_id': fiber['read_id'],
                'strand': strand,
                'positions': positions,
                'observations': observations,
                'meth_positions': fiber['meth_positions'],
                'fiber_start': fiber_start,
                'fiber_end': fiber_end,
                'kmer_rates': get_position_kmer_rates(
                    chrom_seq, positions, strand, kmer_rates),
            }
            fibers.append(fiber_dict)

        result[chrom] = fibers
        total_fibers += len(fibers)
        print(f"    {chrom}: {len(fibers):,} fibers")

    # Free memory
    del fibers_raw
    print(f"  Total: {total_fibers:,} fibers across {len(result)} chromosomes")
    return result


def decode_fiber(args):
    """Viterbi + posteriors for a single fiber."""
    fiber, lam, enrichment, p_prot, log_init = args
    obs = fiber['observations'].astype(np.int8)
    distances = get_inter_observation_distances(fiber['positions'])
    log_trans_seq = make_distance_log_transition_matrices(distances, lam)
    log_emit_seq = make_kmer_log_emission_seq(fiber['kmer_rates'], enrichment, p_prot)
    path, log_prob = viterbi(log_trans_seq, log_emit_seq, log_init, obs)
    posteriors = forward_backward(log_trans_seq, log_emit_seq, log_init, obs)
    return {
        'fiber': fiber,
        'path': path,
        'posteriors': posteriors,
        'log_prob': log_prob,
    }


def main():
    parser = argparse.ArgumentParser(description='Genome-wide Viterbi prediction')
    parser.add_argument('--fasta', required=True, help='Reference FASTA (multi-chrom)')
    parser.add_argument('--kmer-model', required=True, help='K-mer methylation model TSV')
    parser.add_argument('--parquet-dir', action='append', required=True,
                        help='Directory containing parquet files')
    parser.add_argument('--outdir', default='results', help='Output directory')
    parser.add_argument('--workers', type=int, default=0,
                        help='Parallel workers for Viterbi (0 = cpu_count)')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    log_init = make_log_initial_probs(p_open=0.5)
    n_workers = args.workers if args.workers > 0 else cpu_count()

    # Load genome
    print("Loading genome...")
    genome = load_genome(args.fasta)
    for chrom in sorted(genome.keys()):
        print(f"  {chrom}: {len(genome[chrom]):,} bp")
    total_bp = sum(len(s) for s in genome.values())
    print(f"  Total: {total_bp:,} bp")

    # Load k-mer model
    print("\nLoading k-mer model...")
    kmer_rates = load_kmer_model(args.kmer_model)
    print(f"  {len(kmer_rates)} k-mers")

    # Find parquet files
    parquet_paths = []
    for d in args.parquet_dir:
        parquet_paths.extend(str(p) for p in sorted(Path(d).glob('*.parquet')))
    print(f"\nFound {len(parquet_paths)} parquet files")

    # Single-pass loading
    t0 = time.time()
    print("\nLoading fibers (single pass)...")
    chrom_fibers = load_fibers_single_pass(parquet_paths, genome, kmer_rates)
    load_time = time.time() - t0
    print(f"\nLoading done in {load_time:.0f}s")

    # Viterbi per chromosome
    print(f"\nRunning Viterbi ({n_workers} workers)...")
    t0 = time.time()

    all_results = {}
    total_decoded = 0
    for chrom in sorted(chrom_fibers.keys()):
        fibers = chrom_fibers[chrom]
        if len(fibers) == 0:
            continue

        tc = time.time()
        decode_args = [(f, LEARNED_LAMBDA, LEARNED_ENRICHMENT,
                        LEARNED_P_METH_PROT, log_init) for f in fibers]

        with Pool(n_workers) as pool:
            results = pool.map(decode_fiber, decode_args)

        results.sort(key=lambda r: (r['fiber']['strand'], r['fiber']['fiber_start']))
        all_results[chrom] = results
        total_decoded += len(results)
        print(f"  {chrom}: {len(results):,} fibers in {time.time()-tc:.0f}s")

    viterbi_time = time.time() - t0
    print(f"\nViterbi done: {total_decoded:,} fibers in {viterbi_time:.0f}s")

    # Save per-chromosome pickles (genome-wide would be huge)
    for chrom, results in all_results.items():
        save_data = {
            'results': results,
            'learned_lam': LEARNED_LAMBDA,
            'open_enrichment': LEARNED_ENRICHMENT,
            'p_meth_protected': LEARNED_P_METH_PROT,
            'chrom': chrom,
            'chrom_len': len(genome[chrom]),
        }
        out_pkl = outdir / f"hmm_{chrom}.pkl"
        with open(out_pkl, 'wb') as f:
            pickle.dump(save_data, f)
        print(f"  Saved {out_pkl} ({len(results):,} fibers)")

    print(f"\nTotal time: load={load_time:.0f}s + viterbi={viterbi_time:.0f}s = {load_time+viterbi_time:.0f}s")


if __name__ == '__main__':
    main()
