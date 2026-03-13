#!/usr/bin/env python3
"""Whole-chromosome HMM training and Viterbi decoding.

Tiles chrIII into windows, loads all fibers, trains Baum-Welch on a subsample,
then decodes all fibers with Viterbi.

Usage:
    python run_whole_chrom.py [--chrom chrIII] [--fasta PATH] [--kmer-model PATH]
                              [--parquet-dir DIR ...] [--outdir results/]
"""

import sys
sys.path.insert(0, '.')

import argparse
import numpy as np
import pickle
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count

from fiberseq_hmm.io import load_fibers_from_parquet
from fiberseq_hmm.hmm import viterbi, forward_backward, baum_welch_kmer
from fiberseq_hmm.emissions import (load_kmer_model, make_kmer_log_emission_seq,
                                     OPEN, PROTECTED)
from fiberseq_hmm.transitions import make_log_initial_probs, make_distance_log_transition_matrices
from fiberseq_hmm.strand import get_inter_observation_distances
from Bio import SeqIO


def load_chrom_sequence(fasta_path, chrom):
    """Load a specific chromosome from a multi-record FASTA."""
    for rec in SeqIO.parse(fasta_path, 'fasta'):
        if rec.id == chrom:
            return str(rec.seq).upper()
    raise ValueError(f"Chromosome {chrom} not found in {fasta_path}")


def load_fibers_windowed(parquet_paths, fasta_path, chrom, chrom_len,
                         kmer_rates, window_size=50000, overlap=10000,
                         min_qual=0.4, min_observable=20):
    """Load fibers tiling the whole chromosome with overlapping windows.

    Deduplicates fibers that appear in multiple windows by read_id.
    """
    all_fibers = {}
    n_windows = 0

    for start in range(0, chrom_len, window_size - overlap):
        end = min(start + window_size, chrom_len)
        n_windows += 1

        fibers = load_fibers_from_parquet(
            parquet_paths, fasta_path, start, end,
            chrom=chrom, min_qual=min_qual, min_observable=min_observable,
            kmer_rates=kmer_rates,
        )

        for f in fibers:
            rid = f['read_id']
            if rid not in all_fibers:
                all_fibers[rid] = f
            else:
                # Keep the version with more positions
                if len(f['positions']) > len(all_fibers[rid]['positions']):
                    all_fibers[rid] = f

        if n_windows % 5 == 0:
            print(f"  Window {n_windows}: {start:,}-{end:,}, "
                  f"{len(fibers)} fibers ({len(all_fibers)} unique total)")

    print(f"  Total: {n_windows} windows, {len(all_fibers)} unique fibers")
    return list(all_fibers.values())


def decode_fiber(args):
    """Viterbi + posteriors for a single fiber. For multiprocessing."""
    fiber, lam, open_enrichment, p_meth_protected, log_init = args
    obs = fiber['observations'].astype(np.int8)
    distances = get_inter_observation_distances(fiber['positions'])
    log_trans_seq = make_distance_log_transition_matrices(distances, lam)
    log_emit_seq = make_kmer_log_emission_seq(fiber['kmer_rates'], open_enrichment, p_meth_protected)
    path, log_prob = viterbi(log_trans_seq, log_emit_seq, log_init, obs)
    posteriors = forward_backward(log_trans_seq, log_emit_seq, log_init, obs)
    return {
        'fiber': fiber,
        'path': path,
        'posteriors': posteriors,
        'log_prob': log_prob,
    }


def main():
    parser = argparse.ArgumentParser(description='Whole-chromosome HMM training')
    parser.add_argument('--chrom', default='chrIII', help='Chromosome name')
    parser.add_argument('--fasta', required=True, help='Reference FASTA path')
    parser.add_argument('--kmer-model', required=True, help='K-mer methylation model TSV')
    parser.add_argument('--parquet-dir', action='append', required=True,
                        help='Directory containing parquet files (can specify multiple)')
    parser.add_argument('--outdir', default='results', help='Output directory')
    parser.add_argument('--max-iter', type=int, default=30, help='Max Baum-Welch iterations')
    parser.add_argument('--train-subsample', type=int, default=2000,
                        help='Max fibers for Baum-Welch training (0 = all)')
    parser.add_argument('--workers', type=int, default=0,
                        help='Parallel workers for Viterbi (0 = cpu_count)')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    # Load reference
    print(f"Loading {args.chrom} from {args.fasta}...")
    chrom_seq = load_chrom_sequence(args.fasta, args.chrom)
    chrom_len = len(chrom_seq)
    print(f"  {args.chrom}: {chrom_len:,} bp")

    # Write single-chrom FASTA for io.py (which expects single-record FASTA)
    tmp_fasta = outdir / f"{args.chrom}.fa"
    with open(tmp_fasta, 'w') as f:
        f.write(f">{args.chrom}\n{chrom_seq}\n")
    print(f"  Wrote temp FASTA: {tmp_fasta}")

    # Load k-mer model
    print("Loading k-mer model...")
    kmer_rates = load_kmer_model(args.kmer_model)
    print(f"  {len(kmer_rates)} k-mers")

    # Find parquet files
    parquet_paths = []
    for d in args.parquet_dir:
        parquet_paths.extend(str(p) for p in sorted(Path(d).glob('*.parquet')))
    print(f"Found {len(parquet_paths)} parquet files")

    # Load all fibers
    t0 = time.time()
    print(f"\nLoading fibers across {args.chrom}...")
    fibers = load_fibers_windowed(
        parquet_paths, str(tmp_fasta), args.chrom, chrom_len,
        kmer_rates=kmer_rates,
    )
    print(f"Loaded {len(fibers)} fibers in {time.time()-t0:.1f}s")

    # Stats
    n_positions = sum(len(f['positions']) for f in fibers)
    n_meth = sum(f['observations'].sum() for f in fibers)
    print(f"  Total positions: {n_positions:,}")
    print(f"  Total methylated: {n_meth:,} ({100*n_meth/n_positions:.1f}%)")

    # Subsample for training if needed
    train_fibers = fibers
    if args.train_subsample > 0 and len(fibers) > args.train_subsample:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(fibers), args.train_subsample, replace=False)
        train_fibers = [fibers[i] for i in idx]
        print(f"\nSubsampled {len(train_fibers)} fibers for training")

    # Prepare training data
    obs_list = [f['observations'].astype(np.int8) for f in train_fibers]
    dist_list = [get_inter_observation_distances(f['positions']) for f in train_fibers]
    rate_list = [f['kmer_rates'] for f in train_fibers]
    log_init = make_log_initial_probs(p_open=0.5)

    # Baum-Welch
    t0 = time.time()
    print(f"\nRunning Baum-Welch on {len(train_fibers)} fibers...")
    result = baum_welch_kmer(
        obs_list, dist_list, rate_list, log_init.copy(),
        lam=65.0, open_enrichment=6.0, p_meth_protected=0.012,
        max_iter=args.max_iter, tol=1e-4
    )
    bw_time = time.time() - t0
    print(f"Baum-Welch done in {bw_time:.1f}s ({len(result['ll_history'])} iterations)")

    lam = result['lam']
    enrich = result['open_enrichment']
    p_prot = result['p_meth_protected']
    learned_init = result['log_init']
    print(f"  lambda={lam:.1f}bp, enrichment={enrich:.2f}, P(meth|PROT)={p_prot:.4f}")

    # Viterbi on all fibers (parallel)
    n_workers = args.workers if args.workers > 0 else cpu_count()
    t0 = time.time()
    print(f"\nRunning Viterbi on {len(fibers)} fibers ({n_workers} workers)...")

    decode_args = [(f, lam, enrich, p_prot, learned_init) for f in fibers]

    with Pool(n_workers) as pool:
        results = pool.map(decode_fiber, decode_args)

    viterbi_time = time.time() - t0
    print(f"Viterbi done in {viterbi_time:.1f}s")

    # Sort by strand then position
    results.sort(key=lambda r: (r['fiber']['strand'], r['fiber']['fiber_start']))

    # Save
    save_data = {
        'results': results,
        'learned_lam': lam,
        'open_enrichment': enrich,
        'p_meth_protected': p_prot,
        'learned_init': learned_init,
        'chrom': args.chrom,
        'chrom_len': chrom_len,
        'll_history': result['ll_history'],
        'n_train_fibers': len(train_fibers),
        'n_total_fibers': len(fibers),
        'bw_time': bw_time,
        'viterbi_time': viterbi_time,
    }

    out_pkl = outdir / f"hmm_{args.chrom}.pkl"
    with open(out_pkl, 'wb') as f:
        pickle.dump(save_data, f)
    print(f"\nSaved {out_pkl}")
    print(f"Total time: {bw_time + viterbi_time:.1f}s")


if __name__ == '__main__':
    main()
