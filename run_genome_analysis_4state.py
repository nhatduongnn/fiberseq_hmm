#!/usr/bin/env python3 -u
"""Genome-wide analysis of 4-state Viterbi predictions.

Produces:
  1. Autocorrelation of per-base protection signal (nucleosome periodicity)
  2. Per-state coverage tracks
  3. Locus plot for ERV46 region (chrI:~61939 ±500bp)

Reads per-chromosome pickles from run_predict_genome_4state.py output.
"""

import sys
sys.path.insert(0, '.')

import argparse
import numpy as np
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

STATE_NAMES = {0: 'OPEN', 1: 'NUC', 2: 'LINKER', 3: 'TF_BOUND'}
STATE_COLORS = {
    0: '#4DAF4A',     # OPEN - green
    1: '#377EB8',     # NUC - blue
    2: '#4DAF4A',     # LINKER - same green as OPEN
    3: '#E41A1C',     # TF_BOUND - red
}


def load_chrom_results(results_dir, chroms=None):
    """Load per-chromosome pickles. Returns dict of chrom -> list of decoded fibers."""
    results_dir = Path(results_dir)
    chrom_data = {}
    for pkl in sorted(results_dir.glob('hmm4_*.pkl')):
        chrom = pkl.stem.replace('hmm4_', '')
        if chroms is not None and chrom not in chroms:
            continue
        print(f"  Loading {pkl.name}...")
        with open(pkl, 'rb') as f:
            data = pickle.load(f)
        chrom_data[chrom] = data
        print(f"    {len(data['results']):,} fibers, {data['chrom_len']:,} bp")
    return chrom_data


def compute_protection_track(chrom_data, chrom, bin_size=1):
    """Compute per-base protection fraction (NUC or TF state) across a chromosome."""
    data = chrom_data[chrom]
    chrom_len = data['chrom_len']
    n_bins = chrom_len // bin_size + 1
    nuc_count = np.zeros(n_bins, dtype=np.float64)
    total_count = np.zeros(n_bins, dtype=np.float64)

    for r in data['results']:
        positions = r['fiber']['positions']
        path = r['path']
        bins = positions // bin_size
        valid = bins < n_bins
        bins = bins[valid]
        path = path[valid]
        # NUC = state 1
        nuc_count[bins] += (path == 1)
        total_count[bins] += 1

    return nuc_count, total_count


def autocorrelation_analysis(chrom_data, outdir, max_lag=2000, bin_size=10):
    """Compute autocorrelation of nucleosome protection signal across all chromosomes."""
    print("\n=== Autocorrelation analysis ===")

    all_autocorr = np.zeros(max_lag // bin_size + 1)
    n_chroms = 0

    for chrom in sorted(chrom_data.keys()):
        nuc_count, total_count = compute_protection_track(chrom_data, chrom, bin_size=bin_size)
        # Protection fraction, smoothed
        safe = np.maximum(total_count, 1)
        prot_frac = nuc_count / safe
        # Mask low-coverage regions
        good = total_count >= 5
        prot_frac[~good] = np.nan

        # Fill NaN with mean for autocorrelation
        mean_val = np.nanmean(prot_frac)
        filled = np.where(np.isnan(prot_frac), mean_val, prot_frac)
        centered = filled - mean_val

        n_lags = max_lag // bin_size + 1
        var = np.sum(centered ** 2)
        if var == 0:
            continue

        autocorr = np.zeros(n_lags)
        N = len(centered)
        for lag in range(n_lags):
            autocorr[lag] = np.sum(centered[:N-lag] * centered[lag:]) / var

        all_autocorr += autocorr
        n_chroms += 1
        print(f"  {chrom}: mean protection = {mean_val:.3f}")

    all_autocorr /= n_chroms
    lags_bp = np.arange(len(all_autocorr)) * bin_size

    # Plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lags_bp, all_autocorr, 'b-', linewidth=1)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Lag (bp)')
    ax.set_ylabel('Autocorrelation')
    ax.set_title(f'Nucleosome protection autocorrelation ({n_chroms} chromosomes, bin={bin_size}bp)')
    ax.set_xlim(0, max_lag)

    # Mark peaks
    from scipy.signal import find_peaks
    peaks, props = find_peaks(all_autocorr[1:], distance=10 // bin_size * 10, prominence=0.01)
    peaks += 1  # offset from skipping lag=0
    for p in peaks[:5]:
        ax.axvline(lags_bp[p], color='red', alpha=0.3, linestyle=':')
        ax.annotate(f'{lags_bp[p]}bp', (lags_bp[p], all_autocorr[p]),
                    textcoords='offset points', xytext=(5, 5), fontsize=8, color='red')

    fig.tight_layout()
    out = outdir / 'autocorrelation_nuc_protection.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"  Saved {out}")
    plt.close(fig)

    return lags_bp, all_autocorr


def coverage_analysis(chrom_data, outdir):
    """Compute genome-wide per-state coverage summary."""
    print("\n=== Coverage analysis ===")

    chrom_stats = []
    for chrom in sorted(chrom_data.keys()):
        data = chrom_data[chrom]
        chrom_len = data['chrom_len']
        n_fibers = len(data['results'])

        # Count state calls across all fibers
        state_bp = {0: 0, 1: 0, 2: 0, 3: 0}
        total_obs = 0
        for r in data['results']:
            path = r['path']
            positions = r['fiber']['positions']
            # Use inter-position distances to estimate bp per state
            if len(positions) < 2:
                continue
            dists = np.diff(positions)
            for i in range(len(path) - 1):
                state_bp[path[i]] += dists[i]
                total_obs += dists[i]

        chrom_stats.append({
            'chrom': chrom,
            'chrom_len': chrom_len,
            'n_fibers': n_fibers,
            'state_bp': state_bp,
            'total_obs': total_obs,
        })
        fracs = {STATE_NAMES[s]: state_bp[s] / max(total_obs, 1) for s in range(4)}
        print(f"  {chrom}: {n_fibers:,} fibers, "
              f"OPEN={fracs['OPEN']:.1%}, NUC={fracs['NUC']:.1%}, "
              f"LINKER={fracs['LINKER']:.1%}, TF={fracs['TF_BOUND']:.1%}")

    # Summary plot
    chroms = [s['chrom'] for s in chrom_stats]
    x = np.arange(len(chroms))
    width = 0.8

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Top: fiber counts
    counts = [s['n_fibers'] for s in chrom_stats]
    ax1.bar(x, counts, width, color='steelblue')
    ax1.set_ylabel('Number of fibers')
    ax1.set_title('Fiber count per chromosome')
    ax1.set_xticks(x)
    ax1.set_xticklabels(chroms, rotation=45, ha='right', fontsize=8)

    # Bottom: stacked state fractions
    bottoms = np.zeros(len(chroms))
    colors = ['#4DAF4A', '#377EB8', '#4DAF4A', '#E41A1C']
    alphas = [0.9, 0.9, 0.5, 0.9]
    labels = ['OPEN', 'NUC', 'LINKER', 'TF_BOUND']
    for si in [0, 2, 3, 1]:  # plot order: OPEN, LINKER, TF, NUC
        fracs = []
        for s in chrom_stats:
            tot = max(s['total_obs'], 1)
            fracs.append(s['state_bp'][si] / tot)
        ax2.bar(x, fracs, width, bottom=bottoms, color=colors[si],
                alpha=alphas[si], label=labels[si])
        bottoms += fracs

    ax2.set_ylabel('State fraction')
    ax2.set_title('State composition per chromosome')
    ax2.set_xticks(x)
    ax2.set_xticklabels(chroms, rotation=45, ha='right', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_ylim(0, 1)

    fig.tight_layout()
    out = outdir / 'coverage_per_chrom.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"  Saved {out}")
    plt.close(fig)

    return chrom_stats


def locus_plot(chrom_data, outdir, chrom='chrI', region_start=61000, region_end=63000,
               locus_name='ERV46'):
    """Plot raw m6A and HMM states for fibers at a specific locus."""
    center = (region_start + region_end) // 2
    print(f"\n=== Locus plot: {locus_name} ({chrom}:{region_start:,}-{region_end:,}) ===")

    if chrom not in chrom_data:
        print(f"  WARNING: {chrom} not in results, skipping")
        return

    data = chrom_data[chrom]

    # Include all fibers that overlap the region (already QC-filtered during prediction)
    fiber_list = []
    for r in data['results']:
        positions = r['fiber']['positions']
        if positions[-1] < region_start or positions[0] > region_end:
            continue
        mask = (positions >= region_start) & (positions <= region_end)
        if mask.sum() < 3:
            continue

        pos = positions[mask]
        obs = r['fiber']['observations'][mask]
        path = r['path'][mask]

        fiber_list.append({
            'positions': pos,
            'observations': obs,
            'path': path,
            'strand': r['fiber']['strand'],
        })

    print(f"  {len(fiber_list)} fibers overlap region")
    if len(fiber_list) == 0:
        return

    # Subsample if too many
    MAX_FIBERS = 1000
    if len(fiber_list) > MAX_FIBERS:
        step = len(fiber_list) / MAX_FIBERS
        fiber_list = [fiber_list[int(i * step)] for i in range(MAX_FIBERS)]

    n_fibers = len(fiber_list)
    composite_width = region_end - region_start + 1
    x = np.arange(region_start, region_end + 1)

    # Composites
    meth_counts = np.zeros(composite_width)
    total_counts = np.zeros(composite_width)
    state_counts = np.zeros((composite_width, 4))
    coverage = np.zeros(composite_width)

    for fd in fiber_list:
        for j in range(len(fd['positions'])):
            idx = int(fd['positions'][j]) - region_start
            if 0 <= idx < composite_width:
                meth_counts[idx] += fd['observations'][j]
                total_counts[idx] += 1
                state_counts[idx, fd['path'][j]] += 1
                coverage[idx] += 1

    meth_rate = np.where(total_counts > 0, meth_counts / total_counts, np.nan)
    safe_cov = np.maximum(coverage, 1)
    state_frac = state_counts / safe_cov[:, np.newaxis]

    # ---- PLOT ----
    fig, axes = plt.subplots(4, 1, figsize=(14, 20),
                              gridspec_kw={'height_ratios': [1.2, 2.5, 1.2, 2.5]})

    # Panel 1: Composite raw m6A
    ax = axes[0]
    ax.bar(x, meth_rate, width=1, color='darkred', alpha=0.5, linewidth=0)
    ax.axvline(center, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('P(methylated)')
    ax.set_title(f'Raw m6A signal at {locus_name} ({chrom}:{region_start:,}-{region_end:,})')
    ax.set_xlim(region_start, region_end)
    ax.set_ylim(0, 0.5)

    # Panel 2: Single-fiber m6A scatter
    ax = axes[1]
    all_x = []
    all_y = []
    for fi, fd in enumerate(fiber_list):
        meth_pos = fd['positions'][fd['observations'] == 1]
        for mp in meth_pos:
            all_x.append(mp)
            all_y.append(fi)
    if all_x:
        ax.scatter(all_x, all_y, s=1.5, c='darkred', alpha=0.7, linewidths=0)
    ax.axvline(center, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('Fiber')
    ax.set_title(f'Raw m6A calls ({n_fibers} fibers)')
    ax.set_xlim(region_start, region_end)
    ax.set_ylim(-1, n_fibers)
    ax.invert_yaxis()

    # Panel 3: HMM state composite (stacked)
    ax = axes[2]
    accessible = state_frac[:, 0] + state_frac[:, 2]  # OPEN + LINKER
    y0 = np.zeros(composite_width)
    y1 = accessible
    y2 = y1 + state_frac[:, 3]  # + TF
    ax.fill_between(x, y0, y1, color='#4DAF4A', alpha=0.8, label='OPEN+LINKER')
    ax.fill_between(x, y1, y2, color='#E41A1C', alpha=0.8, label='TF_BOUND')
    ax.fill_between(x, y2, 1.0, color='#377EB8', alpha=0.8, label='NUC')
    ax.axvline(center, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('State fraction')
    ax.set_title('HMM 4-state calls (composite)')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlim(region_start, region_end)
    ax.set_ylim(0, 1)

    # Panel 4: Single-fiber HMM segments
    ax = axes[3]
    for fi, fd in enumerate(fiber_list):
        pos = fd['positions']
        path = fd['path']
        seg_start = pos[0]
        seg_state = path[0]
        for j in range(1, len(pos)):
            if path[j] != seg_state:
                s0 = max(seg_start, region_start)
                s1 = min(pos[j-1], region_end)
                if s1 > s0:
                    ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                            facecolor=STATE_COLORS[seg_state],
                                            alpha=0.6, linewidth=0))
                seg_start = pos[j]
                seg_state = path[j]
        # Last segment
        s0 = max(seg_start, region_start)
        s1 = min(pos[-1], region_end)
        if s1 > s0:
            ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                    facecolor=STATE_COLORS[seg_state],
                                    alpha=0.6, linewidth=0))

    ax.axvline(center, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('Fiber')
    ax.set_xlabel(f'Position on {chrom} (bp)')
    ax.set_title(f'HMM 4-state segments ({n_fibers} fibers)')
    ax.set_xlim(region_start, region_end)
    ax.set_ylim(-1, n_fibers)
    ax.invert_yaxis()

    legend_elements = [
        Patch(facecolor='#4DAF4A', label='OPEN/LINKER'),
        Patch(facecolor='#377EB8', label='NUC'),
        Patch(facecolor='#E41A1C', label='TF_BOUND'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    fig.tight_layout()
    out = outdir / f'locus_{locus_name}_{chrom}.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"  Saved {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Genome-wide 4-state analysis')
    parser.add_argument('--results-dir', required=True,
                        help='Directory with hmm4_chr*.pkl files')
    parser.add_argument('--outdir', default=None,
                        help='Output directory for plots (default: same as results-dir)')
    parser.add_argument('--locus-chrom', default='chrI')
    parser.add_argument('--locus-start', type=int, default=61000)
    parser.add_argument('--locus-end', type=int, default=63000)
    parser.add_argument('--locus-name', default='ERV46')
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else Path(args.results_dir)
    outdir.mkdir(exist_ok=True)

    # Load all available chromosome results
    print("Loading chromosome results...")
    chrom_data = load_chrom_results(args.results_dir)

    if not chrom_data:
        print("ERROR: No chromosome pickles found!")
        sys.exit(1)

    # 1. Coverage analysis
    coverage_analysis(chrom_data, outdir)

    # 2. Autocorrelation
    autocorrelation_analysis(chrom_data, outdir)

    # 3. Locus plot
    locus_plot(chrom_data, outdir,
               chrom=args.locus_chrom, region_start=args.locus_start,
               region_end=args.locus_end, locus_name=args.locus_name)

    print("\nDone!")


if __name__ == '__main__':
    main()
