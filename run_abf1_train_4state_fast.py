#!/usr/bin/env python3 -u
"""Train 4-state HMM (OPEN / NUCLEOSOME / LINKER / TF_BOUND) on Abf1 sites.

Single-pass parquet loading: scans each parquet file once, collecting fibers
for all Abf1 sites simultaneously. Then trains via Baum-Welch, Viterbi-decodes,
and produces a 4-color composite aligned to motif center.
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

from fiberseq_hmm.io import load_reference_sequences
from fiberseq_hmm.hmm import viterbi, forward_backward, baum_welch_kmer_4state
from fiberseq_hmm.emissions import (
    load_kmer_model, make_kmer_log_emission_seq_4state,
    get_position_kmer_rates,
    OPEN, NUCLEOSOME, LINKER, TF_BOUND_4,
)
from fiberseq_hmm.transitions import (
    make_log_initial_probs_4state,
    make_distance_log_transition_matrices_4state,
)
from fiberseq_hmm.strand import (
    get_observable_positions, build_observation_vector,
    get_inter_observation_distances,
)

# ── Config ──────────────────────────────────────────────────────────────────

BASE = '/cwork/dmm29/fiberseq_hmm'
FASTA = f"{BASE}/data/yeast_UCSC-sacCer3_SGD-R64.fasta"
KMER_MODEL = f"{BASE}/data/kmer_methylation_model.tsv"
ABF1_BED = f"{BASE}/data/15254_YEP/15254_chexmix_filtered_peaks.bed"
PARQUET_DIRS = [
    f"{BASE}/data/chrIII_mata",
    f"{BASE}/data/chrIII_matalpha",
]
FLANK = 600          # bp flanking motif center
MIN_SCORE = 1000     # ChExMix score; 1000 = high-confidence Abf1 sites
MIN_QUAL = 0.4       # minimum m6A call quality
MIN_OBSERVABLE = 10  # minimum observable positions per fiber
OUTPUT_PKL = 'hmm_4state_abf1_fast.pkl'
OUTPUT_COMPOSITE = 'abf1_4state_fast_composite.png'

# Yeast chromosome name mapping (sacCer3 uses chrI-chrXVI)
CHROM_MAP = {
    'chr1': 'chrI', 'chr2': 'chrII', 'chr3': 'chrIII', 'chr4': 'chrIV',
    'chr5': 'chrV', 'chr6': 'chrVI', 'chr7': 'chrVII', 'chr8': 'chrVIII',
    'chr9': 'chrIX', 'chr10': 'chrX', 'chr11': 'chrXI', 'chr12': 'chrXII',
    'chr13': 'chrXIII', 'chr14': 'chrXIV', 'chr15': 'chrXV', 'chr16': 'chrXVI',
}


def load_abf1_sites(bed_path, min_score=0.0):
    """Load Abf1 sites from ChExMix BED file."""
    sites = []
    with open(bed_path) as f:
        for line in f:
            if line.startswith('track'):
                continue
            parts = line.strip().split('\t')
            chrom_bed = parts[0]
            start, end = int(parts[1]), int(parts[2])
            score = float(parts[4])
            strand = parts[5] if len(parts) > 5 else '+'

            if score < min_score:
                continue

            chrom = CHROM_MAP.get(chrom_bed, chrom_bed)
            center = (start + end) // 2
            sites.append({
                'chrom': chrom,
                'center': center,
                'strand': strand,
                'score': score,
            })
    return sites


def load_fibers_single_pass(parquet_paths, sites, ref_seqs, kmer_rates_dict):
    """Load fibers for all sites in a single pass per parquet file.

    For each parquet, scans once and assigns reads to overlapping sites.
    Returns list of (fiber_dict, site) tuples.
    """
    # Build lookup: for each chrom, list of (site_idx, region_start, region_end)
    site_regions = defaultdict(list)
    for i, site in enumerate(sites):
        start = site['center'] - FLANK
        end = site['center'] + FLANK
        site_regions[site['chrom']].append((i, start, end))

    # Precompute observable positions per chrom
    obs_positions = {}
    for chrom in site_regions:
        if chrom not in ref_seqs:
            continue
        ref = ref_seqs[chrom]
        obs_positions[(chrom, '+')] = get_observable_positions(ref, '+')
        obs_positions[(chrom, '-')] = get_observable_positions(ref, '-')

    # Per-read accumulator: read_id -> {chrom, strand, start, end, meth_positions, site_indices}
    fibers_raw = {}

    for pi, path in enumerate(parquet_paths):
        print(f"  Scanning parquet {pi+1}/{len(parquet_paths)}: {Path(path).name}")
        pf = pq.ParquetFile(path)
        columns = ['read_id', 'chrom', 'ref_position', 'ref_mod_strand',
                    'alignment_start', 'alignment_end', 'mod_qual']

        for batch in pf.iter_batches(batch_size=2_000_000, columns=columns):
            df = batch.to_pandas()
            df = df[df['ref_position'] > 0]
            if len(df) == 0:
                continue

            # Process each chromosome present in this batch
            for chrom in df['chrom'].unique():
                if chrom not in site_regions:
                    continue

                chrom_df = df[df['chrom'] == chrom]
                regions = site_regions[chrom]

                # Get per-fiber alignment bounds
                fiber_info = chrom_df.groupby('read_id', as_index=False).agg({
                    'alignment_start': 'first',
                    'alignment_end': 'first',
                    'ref_mod_strand': 'first',
                })

                # For each site region, find overlapping fibers
                for site_idx, reg_start, reg_end in regions:
                    overlapping = fiber_info[
                        (fiber_info['alignment_start'] < reg_end) &
                        (fiber_info['alignment_end'] > reg_start)
                    ]

                    for _, row in overlapping.iterrows():
                        read_id = row['read_id']
                        key = (read_id, site_idx)
                        if key not in fibers_raw:
                            fibers_raw[key] = {
                                'read_id': read_id,
                                'chrom': chrom,
                                'start': int(row['alignment_start']),
                                'end': int(row['alignment_end']),
                                'strand': row['ref_mod_strand'],
                                'meth_positions': set(),
                                'site_idx': site_idx,
                            }

                # Collect methylation calls for reads we care about
                read_ids_needed = {k[0] for k in fibers_raw if fibers_raw[k]['chrom'] == chrom}
                if not read_ids_needed:
                    continue

                meth_df = chrom_df[
                    (chrom_df['read_id'].isin(read_ids_needed)) &
                    (chrom_df['mod_qual'] >= MIN_QUAL)
                ]
                for read_id, pos in zip(meth_df['read_id'], meth_df['ref_position']):
                    # Add to all site entries for this read
                    for key in fibers_raw:
                        if key[0] == read_id and fibers_raw[key]['chrom'] == chrom:
                            fibers_raw[key]['meth_positions'].add(int(pos))

            del df

    print(f"  Raw fiber-site pairs: {len(fibers_raw)}")

    # Build observation vectors
    result = []
    for key, fiber in fibers_raw.items():
        chrom = fiber['chrom']
        strand = fiber['strand']
        site_idx = fiber['site_idx']
        site = sites[site_idx]

        if chrom not in ref_seqs:
            continue

        ref = ref_seqs[chrom]
        all_pos = obs_positions.get((chrom, strand))
        if all_pos is None:
            continue

        reg_start = site['center'] - FLANK
        reg_end = site['center'] + FLANK
        fiber_start = max(fiber['start'], reg_start)
        fiber_end = min(fiber['end'], reg_end)

        mask = (all_pos >= fiber_start) & (all_pos < fiber_end)
        positions = all_pos[mask]

        if len(positions) < MIN_OBSERVABLE:
            continue

        observations = build_observation_vector(positions, fiber['meth_positions'])
        kr = get_position_kmer_rates(ref, positions, strand, kmer_rates_dict)

        result.append(({
            'read_id': fiber['read_id'],
            'strand': strand,
            'positions': positions,
            'observations': observations,
            'meth_positions': fiber['meth_positions'],
            'fiber_start': fiber_start,
            'fiber_end': fiber_end,
            'kmer_rates': kr,
        }, site))

    return result


def main():
    # Load reference genome (all chromosomes)
    print("Loading reference genome...")
    ref_seqs = load_reference_sequences(FASTA)
    print(f"  {len(ref_seqs)} chromosomes")

    # Load k-mer model
    print("Loading k-mer model...")
    kmer_rates = load_kmer_model(KMER_MODEL)
    print(f"  {len(kmer_rates)} k-mers")

    # Find parquet files
    parquet_paths = []
    for d in PARQUET_DIRS:
        parquet_paths.extend(str(p) for p in sorted(Path(d).glob('*.parquet')))
    print(f"Found {len(parquet_paths)} parquet files")

    # Load Abf1 sites
    sites = load_abf1_sites(ABF1_BED, min_score=MIN_SCORE)
    print(f"Loaded {len(sites)} Abf1 sites (score >= {MIN_SCORE})")

    # Single-pass fiber loading
    print("\nLoading fibers (single-pass)...")
    all_fiber_data = load_fibers_single_pass(parquet_paths, sites, ref_seqs, kmer_rates)

    print(f"\nTotal fibers: {len(all_fiber_data)}")
    if len(all_fiber_data) == 0:
        print("No fibers found! Check parquet paths and chromosome names.")
        sys.exit(1)

    # Build observation/distance/rate lists
    obs_list = [f['observations'].astype(np.int8) for f, _ in all_fiber_data]
    dist_list = [get_inter_observation_distances(f['positions']) for f, _ in all_fiber_data]
    rate_list = [f['kmer_rates'] for f, _ in all_fiber_data]

    # Initial parameters
    log_init = make_log_initial_probs_4state(p_open=0.3, p_nuc=0.5, p_linker=0.15, p_tf=0.05)

    # Run 4-state Baum-Welch (lam_nuc is FIXED at 147bp)
    print("\nRunning 4-state Baum-Welch (fast: 10k fiber subsample, 15 iter)...")
    result = baum_welch_kmer_4state(
        obs_list, dist_list, rate_list, log_init.copy(),
        lam_nuc=147.0,         # FIXED: full 147bp nucleosome
        lam_linker=20.0,       # short linker dwell
        lam_open=80.0,         # accessible chromatin dwell
        lam_tf=12.0,           # short TF footprint dwell
        p_nuc_to_linker=0.7,   # when leaving NUC, prob of LINKER vs OPEN
        p_open_to_tf=0.05,     # when leaving OPEN, prob of TF vs NUC
        open_enrichment=5.0,
        p_meth_nuc=0.02,
        p_meth_tf=0.02,
        max_iter=15, tol=1e-4,
        e_step_max_fibers=10000,
    )

    lam_nuc = result['lam_nuc']
    lam_linker = result['lam_linker']
    lam_open = result['lam_open']
    lam_tf = result['lam_tf']
    p_nuc_to_linker = result['p_nuc_to_linker']
    p_open_to_tf = result['p_open_to_tf']
    enrich = result['open_enrichment']
    p_nuc_meth = result['p_meth_nuc']
    p_tf_meth = result['p_meth_tf']
    learned_init = result['log_init']

    print(f"\nConverged after {len(result['ll_history'])} iterations")
    print(f"  lam_nuc={lam_nuc:.1f}bp (fixed), lam_open={lam_open:.1f}bp")
    print(f"  lam_linker={lam_linker:.1f}bp, lam_tf={lam_tf:.1f}bp")
    print(f"  p_nuc_to_linker={p_nuc_to_linker:.4f}, p_open_to_tf={p_open_to_tf:.4f}")
    print(f"  enrichment={enrich:.2f}, P(meth|NUC)={p_nuc_meth:.4f}, P(meth|TF)={p_tf_meth:.4f}")

    # Viterbi decode all fibers
    print("\nViterbi decoding...")
    decoded = []
    for f, site in all_fiber_data:
        obs = f['observations'].astype(np.int8)
        distances = get_inter_observation_distances(f['positions'])
        log_trans = make_distance_log_transition_matrices_4state(
            distances, lam_nuc, lam_linker, lam_open, lam_tf,
            p_nuc_to_linker, p_open_to_tf)
        log_emit = make_kmer_log_emission_seq_4state(
            f['kmer_rates'], enrich, p_nuc_meth, p_tf_meth)
        path, log_prob = viterbi(log_trans, log_emit, learned_init, obs)
        posteriors = forward_backward(log_trans, log_emit, learned_init, obs)
        decoded.append({
            'fiber': f,
            'site': site,
            'path': path,
            'posteriors': posteriors,
            'log_prob': log_prob,
        })

    # Build composite aligned to motif center
    print("Building motif-aligned composite...")
    composite_width = 2 * FLANK + 1
    state_counts = np.zeros((composite_width, 4))
    coverage = np.zeros(composite_width)

    for d in decoded:
        site = d['site']
        positions = d['fiber']['positions']
        path = d['path']

        offsets = positions - site['center']
        if site['strand'] == '-':
            offsets = -offsets

        for offset, state in zip(offsets, path):
            if -FLANK <= offset <= FLANK:
                idx = offset + FLANK
                state_counts[idx, state] += 1
                coverage[idx] += 1

    safe_cov = np.maximum(coverage, 1)
    state_fractions = state_counts / safe_cov[:, np.newaxis]

    # Plot composite -- stacked area: OPEN, LINKER, TF_BOUND, NUCLEOSOME
    offsets_bp = np.arange(-FLANK, FLANK + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Stack order: OPEN (bottom), LINKER, TF_BOUND, NUCLEOSOME (top)
    y0 = np.zeros(composite_width)
    y1 = state_fractions[:, OPEN]
    y2 = y1 + state_fractions[:, LINKER]
    y3 = y2 + state_fractions[:, TF_BOUND_4]

    ax1.fill_between(offsets_bp, y0, y1,
                     color='#2ecc71', alpha=0.8, label='OPEN')
    ax1.fill_between(offsets_bp, y1, y2,
                     color='#f39c12', alpha=0.8, label='LINKER')
    ax1.fill_between(offsets_bp, y2, y3,
                     color='#9b59b6', alpha=0.8, label='TF_BOUND')
    ax1.fill_between(offsets_bp, y3, 1.0,
                     color='#95a5a6', alpha=0.8, label='NUCLEOSOME')
    ax1.set_ylabel('State fraction')
    ax1.set_title(f'4-State HMM Composite at Abf1 Sites (n={len(decoded)} fibers, '
                  f'{len(sites)} sites)')
    ax1.legend(loc='upper right')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax1.set_ylim(0, 1)

    ax2.fill_between(offsets_bp, 0, coverage, color='gray', alpha=0.4)
    ax2.set_ylabel('Coverage (fibers)')
    ax2.set_xlabel('Distance from Abf1 motif center (bp)')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_COMPOSITE, dpi=150)
    print(f"Saved {OUTPUT_COMPOSITE}")

    # Segment length distributions
    print("\nSegment length distributions:")
    state_info = [
        (OPEN, 'OPEN'),
        (NUCLEOSOME, 'NUCLEOSOME'),
        (LINKER, 'LINKER'),
        (TF_BOUND_4, 'TF_BOUND'),
    ]
    for state, name in state_info:
        lengths = []
        for d in decoded:
            path = d['path']
            positions = d['fiber']['positions']
            in_seg = False
            seg_start = 0
            for i in range(len(path)):
                if path[i] == state and not in_seg:
                    in_seg = True
                    seg_start = positions[i]
                elif path[i] != state and in_seg:
                    lengths.append(positions[i - 1] - seg_start + 1)
                    in_seg = False
            if in_seg:
                lengths.append(positions[-1] - seg_start + 1)
        if lengths:
            lengths = np.array(lengths)
            print(f"  {name}: n={len(lengths)}, median={np.median(lengths):.0f}bp, "
                  f"mean={np.mean(lengths):.0f}bp, p25={np.percentile(lengths, 25):.0f}bp, "
                  f"p75={np.percentile(lengths, 75):.0f}bp")
        else:
            print(f"  {name}: no segments found")

    # Save results
    save_data = {
        'result': result,
        'decoded': decoded,
        'state_fractions': state_fractions,
        'coverage': coverage,
        'sites': sites,
        'n_fibers': len(all_fiber_data),
    }
    with open(OUTPUT_PKL, 'wb') as f:
        pickle.dump(save_data, f)
    print(f"\nSaved {OUTPUT_PKL}")


if __name__ == '__main__':
    main()
