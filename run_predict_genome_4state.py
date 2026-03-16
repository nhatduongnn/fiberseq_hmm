#!/usr/bin/env python3 -u
"""Genome-wide 4-state Viterbi prediction using learned parameters.

Uses parameters from qc_all training run. Saves per-chromosome pickles
for downstream analysis (locus plots, autocorrelation, etc).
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
from fiberseq_hmm.emissions import (
    load_kmer_model, make_kmer_log_emission_seq_4state,
    get_position_kmer_rates,
)
from fiberseq_hmm.transitions import (
    make_distance_log_transition_matrices_4state,
    make_log_initial_probs_4state,
)
from fiberseq_hmm.strand import (
    get_observable_positions, build_observation_vector,
    get_inter_observation_distances,
)

# Learned parameters from qc_all training (will be loaded from pickle)
PARAMS = None
LOG_INIT = None

MIN_QUAL = 0.4
MIN_OBSERVABLE = 20


def load_genome(fasta_path):
    genome = {}
    for rec in SeqIO.parse(fasta_path, 'fasta'):
        genome[rec.id] = str(rec.seq).upper()
    return genome


def load_fibers_single_pass(parquet_paths, genome, kmer_rates,
                             min_qual=0.4, min_observable=20,
                             min_fiber_length=1000,
                             m6a_rate_range=None,
                             chunk_size=2_000_000):
    """Load all fibers from parquet in a single pass, partitioned by chromosome.

    Args:
        min_fiber_length: minimum alignment length in bp
        m6a_rate_range: (lo, hi) tuple for per-fiber m6A rate filter, or None
    """
    print("  Precomputing observable positions...")
    obs_positions = {}
    for chrom, seq in genome.items():
        if chrom == 'chrM':
            continue
        for strand in ['+', '-']:
            obs_positions[(chrom, strand)] = get_observable_positions(seq, strand)
    print(f"  {len(obs_positions)} chrom/strand combinations")

    fibers_raw = defaultdict(dict)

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

            for chrom, chrom_df in df.groupby('chrom'):
                if chrom not in genome:
                    continue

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

                meth_df = chrom_df[chrom_df['mod_qual'] >= min_qual]
                for rid, pos in zip(meth_df['read_id'], meth_df['ref_position']):
                    if rid in chrom_fibers:
                        chrom_fibers[rid]['meth_positions'].add(int(pos))

            del df

        elapsed = time.time() - t0
        print(f"  File {pi+1}/{len(parquet_paths)}: {Path(path).name} ({elapsed:.0f}s)")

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

            # Fiber length filter
            fiber_len = fiber_end - fiber_start
            if fiber_len < min_fiber_length:
                continue

            observations = build_observation_vector(positions, fiber['meth_positions'])

            # m6A rate filter
            if m6a_rate_range is not None:
                rate = np.mean(observations)
                if rate < m6a_rate_range[0] or rate > m6a_rate_range[1]:
                    continue

            kr = get_position_kmer_rates(chrom_seq, positions, strand, kmer_rates)

            fibers.append({
                'read_id': fiber['read_id'],
                'strand': strand,
                'positions': positions,
                'observations': observations,
                'fiber_start': fiber_start,
                'fiber_end': fiber_end,
                'kmer_rates': kr,
            })

        result[chrom] = fibers
        total_fibers += len(fibers)
        print(f"    {chrom}: {len(fibers):,} fibers")

    del fibers_raw
    print(f"  Total: {total_fibers:,} fibers across {len(result)} chromosomes")
    return result


def decode_fiber(args):
    """Viterbi for a single fiber using 4-state model."""
    fiber, params, log_init = args
    obs = fiber['observations'].astype(np.int8)
    distances = get_inter_observation_distances(fiber['positions'])

    log_trans = make_distance_log_transition_matrices_4state(
        distances,
        params['lam_nuc'], params['lam_linker'],
        params['lam_open'], params['lam_tf'],
        params['p_nuc_to_linker'], params['p_open_to_tf'])

    log_emit = make_kmer_log_emission_seq_4state(
        fiber['kmer_rates'],
        params['open_enrichment'],
        params['p_meth_nuc'],
        params['p_meth_tf'],
        linker_enrichment=params['linker_enrichment'])

    path, log_prob = viterbi(log_trans, log_emit, log_init, obs)

    return {
        'fiber': fiber,
        'path': path,
        'log_prob': log_prob,
    }


def main():
    parser = argparse.ArgumentParser(description='Genome-wide 4-state Viterbi prediction')
    parser.add_argument('--fasta', required=True)
    parser.add_argument('--kmer-model', required=True)
    parser.add_argument('--parquet-dir', action='append', required=True)
    parser.add_argument('--params-pkl', required=True,
                        help='Training results pickle (e.g. hmm_4state_abf1_qc_all.pkl)')
    parser.add_argument('--outdir', default='results_4state')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--min-fiber-length', type=int, default=1000,
                        help='Minimum fiber alignment length in bp (default: 1000)')
    parser.add_argument('--m6a-rate-lo', type=float, default=None,
                        help='Minimum per-fiber m6A rate (e.g. 0.05)')
    parser.add_argument('--m6a-rate-hi', type=float, default=None,
                        help='Maximum per-fiber m6A rate (e.g. 0.40)')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    # Load learned parameters
    print(f"Loading parameters from {args.params_pkl}...")
    with open(args.params_pkl, 'rb') as f:
        train_data = pickle.load(f)
    params = train_data['result']
    log_init = params['log_init']
    print(f"  lam_nuc={params['lam_nuc']:.0f}, lam_open={params['lam_open']:.0f}, "
          f"lam_linker={params['lam_linker']:.0f}, lam_tf={params['lam_tf']:.0f}")
    print(f"  e_open={params['open_enrichment']:.2f}, e_linker={params['linker_enrichment']:.2f}")
    print(f"  p_nuc={params['p_meth_nuc']:.4f}, p_tf={params['p_meth_tf']:.4f}")
    print(f"  p_n2l={params['p_nuc_to_linker']:.3f}, p_o2tf={params['p_open_to_tf']:.4f}")

    n_workers = args.workers if args.workers > 0 else cpu_count()

    # Load genome
    print("\nLoading genome...")
    genome = load_genome(args.fasta)
    for chrom in sorted(genome.keys()):
        print(f"  {chrom}: {len(genome[chrom]):,} bp")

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
    m6a_rate_range = None
    if args.m6a_rate_lo is not None or args.m6a_rate_hi is not None:
        lo = args.m6a_rate_lo if args.m6a_rate_lo is not None else 0.0
        hi = args.m6a_rate_hi if args.m6a_rate_hi is not None else 1.0
        m6a_rate_range = (lo, hi)

    print(f"\nQC filters: min_fiber_length={args.min_fiber_length}bp, m6a_rate_range={m6a_rate_range}")

    t0 = time.time()
    print("\nLoading fibers (single pass)...")
    chrom_fibers = load_fibers_single_pass(
        parquet_paths, genome, kmer_rates,
        min_fiber_length=args.min_fiber_length,
        m6a_rate_range=m6a_rate_range)
    load_time = time.time() - t0
    print(f"\nLoading done in {load_time:.0f}s")

    # Viterbi per chromosome
    print(f"\nRunning Viterbi ({n_workers} workers)...")
    t0 = time.time()

    total_decoded = 0
    for chrom in sorted(chrom_fibers.keys()):
        fibers = chrom_fibers[chrom]
        if len(fibers) == 0:
            continue

        tc = time.time()
        decode_args = [(f, params, log_init) for f in fibers]

        with Pool(n_workers) as pool:
            results = pool.map(decode_fiber, decode_args)

        results.sort(key=lambda r: (r['fiber']['strand'], r['fiber']['fiber_start']))
        total_decoded += len(results)
        print(f"  {chrom}: {len(results):,} fibers in {time.time()-tc:.0f}s")

        # Save per-chromosome pickle
        save_data = {
            'results': results,
            'params': params,
            'chrom': chrom,
            'chrom_len': len(genome[chrom]),
        }
        out_pkl = outdir / f"hmm4_{chrom}.pkl"
        with open(out_pkl, 'wb') as f:
            pickle.dump(save_data, f)
        print(f"    Saved {out_pkl}")

        # Free memory
        del results
        del chrom_fibers[chrom]

    viterbi_time = time.time() - t0
    print(f"\nViterbi done: {total_decoded:,} fibers in {viterbi_time:.0f}s")
    print(f"Total time: load={load_time:.0f}s + viterbi={viterbi_time:.0f}s = {load_time+viterbi_time:.0f}s")


if __name__ == '__main__':
    main()
