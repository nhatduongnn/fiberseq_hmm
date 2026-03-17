#!/usr/bin/env python3 -u
"""Genome-wide 4-state analysis: composite figure per QC variant.

Panels:
  A. Raw m6A composite aligned at Abf1 motif centers
  B. HMM state calls aligned at Abf1 motif centers (fiber heatmap)
  C. Nucleosome protection autocorrelation
  D. Segment length distributions by state
  E. ERV46 locus: raw m6A (top) + HMM states (bottom)

Reads:
  - Training pickle (Abf1-aligned decoded fibers) for panels A, B, D (Abf1)
  - Genome-wide per-chromosome pickles for panels C, D (genome-wide), E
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
from matplotlib.gridspec import GridSpec

# Chromosome name mapping (FIMO uses arabic, we use roman)
ARAB_TO_ROMAN = {
    'chr1': 'chrI', 'chr2': 'chrII', 'chr3': 'chrIII', 'chr4': 'chrIV',
    'chr5': 'chrV', 'chr6': 'chrVI', 'chr7': 'chrVII', 'chr8': 'chrVIII',
    'chr9': 'chrIX', 'chr10': 'chrX', 'chr11': 'chrXI', 'chr12': 'chrXII',
    'chr13': 'chrXIII', 'chr14': 'chrXIV', 'chr15': 'chrXV', 'chr16': 'chrXVI',
}

STATE_COLORS = {
    0: '#4DAF4A',     # OPEN - green
    1: '#377EB8',     # NUC - blue
    2: '#4DAF4A',     # LINKER - same green as OPEN
    3: '#E41A1C',     # TF_BOUND - red
}

ABF1_WINDOW = 600
MAX_ABF1_FIBERS = 2000


def load_fimo_matched_sites(peaks_bed, fimo_path):
    """Match score=1000 ChExMix peaks to FIMO motifs for strand orientation."""
    peaks = []
    with open(peaks_bed) as f:
        for line in f:
            if line.startswith('track'):
                continue
            parts = line.strip().split('\t')
            if int(parts[4]) == 1000:
                peaks.append((parts[0], int(parts[1])))

    fimo = []
    with open(fimo_path) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split('\t')
            if parts[0] != '1':
                continue
            start_0 = int(parts[2]) - 1
            stop = int(parts[3])
            center = (start_0 + stop) // 2
            fimo.append((parts[1], center, parts[4], start_0, stop))

    matched = []
    for pchrom, psummit in peaks:
        best = None
        best_dist = 999999
        for fchrom, fcenter, fstrand, fstart, fstop in fimo:
            if fchrom != pchrom:
                continue
            d = abs(fcenter - psummit)
            if d < best_dist:
                best_dist = d
                best = (fchrom, fcenter, fstrand)
        if best and best_dist <= 20:
            roman = ARAB_TO_ROMAN.get(best[0], best[0])
            matched.append((roman, best[1], best[2]))

    return matched


def build_abf1_data(train_pkl, fimo_matched):
    """Extract Abf1-aligned fiber data from training pickle."""
    with open(train_pkl, 'rb') as f:
        data = pickle.load(f)

    decoded = data['decoded']

    # Build FIMO strand lookup
    fimo_strand = {}
    for chrom, center, strand in fimo_matched:
        fimo_strand[(chrom, center)] = strand
        # Also store for fuzzy matching
        for offset in range(-20, 21):
            fimo_strand.setdefault((chrom, center + offset), strand)

    composite_width = 2 * ABF1_WINDOW + 1
    meth_counts = np.zeros(composite_width)
    total_counts = np.zeros(composite_width)
    state_counts = np.zeros((composite_width, 4))
    coverage = np.zeros(composite_width)

    fiber_list = []

    for d in decoded:
        site = d['site']
        positions = d['fiber']['positions']
        obs = d['fiber']['observations']
        path = d['path']

        # Get FIMO strand
        key = (site['chrom'], site['center'])
        strand = fimo_strand.get(key)
        if strand is None:
            continue

        rel_pos = positions - site['center']
        if strand == '-':
            rel_pos = -rel_pos

        mask = (rel_pos >= -ABF1_WINDOW) & (rel_pos <= ABF1_WINDOW)
        if mask.sum() < 5:
            continue

        rp = rel_pos[mask]
        ob = obs[mask]
        pa = path[mask]

        # Composite
        for j in range(len(rp)):
            idx = int(rp[j]) + ABF1_WINDOW
            if 0 <= idx < composite_width:
                meth_counts[idx] += ob[j]
                total_counts[idx] += 1
                state_counts[idx, pa[j]] += 1
                coverage[idx] += 1

        # Require spanning central ±100bp for fiber heatmap
        if rp[0] > -100 or rp[-1] < 100:
            continue

        # State segments
        segments = []
        seg_start = rp[0]
        seg_state = pa[0]
        for j in range(1, len(rp)):
            if pa[j] != seg_state:
                segments.append((seg_start, rp[j-1], seg_state))
                seg_start = rp[j]
                seg_state = pa[j]
        segments.append((seg_start, rp[-1], seg_state))

        # m6A positions
        meth_rp = rp[ob == 1]

        fiber_list.append({
            'meth_rp': meth_rp,
            'segments': segments,
        })

    # Randomly shuffle fibers (no strand separation, no sorting)
    rng = np.random.default_rng(42)
    rng.shuffle(fiber_list)

    if len(fiber_list) > MAX_ABF1_FIBERS:
        fiber_list = fiber_list[:MAX_ABF1_FIBERS]

    meth_rate = np.where(total_counts > 0, meth_counts / total_counts, np.nan)
    safe_cov = np.maximum(coverage, 1)
    state_frac = state_counts / safe_cov[:, np.newaxis]

    print(f"  Abf1: {len(fiber_list)} fibers for heatmap, {len(fimo_matched)} sites")
    return meth_rate, state_frac, fiber_list


def compute_autocorrelation(chrom_data, max_lag=2000, bin_size=10):
    """Compute autocorrelation of nucleosome protection signal across all chromosomes."""
    all_autocorr = np.zeros(max_lag // bin_size + 1)
    n_chroms = 0

    for chrom in sorted(chrom_data.keys()):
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
            path_v = path[valid]
            nuc_count[bins] += (path_v == 1)
            total_count[bins] += 1

        safe = np.maximum(total_count, 1)
        prot_frac = nuc_count / safe
        good = total_count >= 5
        prot_frac[~good] = np.nan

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
        print(f"    {chrom}: mean protection = {mean_val:.3f}")

    all_autocorr /= n_chroms
    lags_bp = np.arange(len(all_autocorr)) * bin_size
    print(f"  Autocorrelation: {n_chroms} chromosomes")
    return lags_bp, all_autocorr


def compute_segment_lengths(chrom_data):
    """Compute segment length distributions from genome-wide Viterbi paths."""
    seg_lengths = {0: [], 1: [], 2: [], 3: []}

    for chrom in sorted(chrom_data.keys()):
        for r in chrom_data[chrom]['results']:
            positions = r['fiber']['positions']
            path = r['path']
            if len(positions) < 2:
                continue

            seg_start_pos = positions[0]
            seg_state = path[0]
            for j in range(1, len(path)):
                if path[j] != seg_state:
                    seg_len = positions[j-1] - seg_start_pos
                    if seg_len > 0:
                        seg_lengths[seg_state].append(seg_len)
                    seg_start_pos = positions[j]
                    seg_state = path[j]
            # Last segment
            seg_len = positions[-1] - seg_start_pos
            if seg_len > 0:
                seg_lengths[seg_state].append(seg_len)

    for s in seg_lengths:
        seg_lengths[s] = np.array(seg_lengths[s])

    return seg_lengths


def build_locus_data(chrom_data, chrom, region_start, region_end):
    """Extract fibers overlapping a locus from genome-wide predictions."""
    if chrom not in chrom_data:
        print(f"  WARNING: {chrom} not in results")
        return None, None

    data = chrom_data[chrom]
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
        })

    # Random order
    rng = np.random.default_rng(42)
    rng.shuffle(fiber_list)

    MAX_FIBERS = 1000
    if len(fiber_list) > MAX_FIBERS:
        fiber_list = fiber_list[:MAX_FIBERS]

    # Composites
    composite_width = region_end - region_start + 1
    meth_counts = np.zeros(composite_width)
    total_counts = np.zeros(composite_width)

    for fd in fiber_list:
        for j in range(len(fd['positions'])):
            idx = int(fd['positions'][j]) - region_start
            if 0 <= idx < composite_width:
                meth_counts[idx] += fd['observations'][j]
                total_counts[idx] += 1

    meth_rate = np.where(total_counts > 0, meth_counts / total_counts, np.nan)

    print(f"  Locus {chrom}:{region_start}-{region_end}: {len(fiber_list)} fibers")
    return meth_rate, fiber_list


def make_composite_figure(tag, abf1_meth_rate, abf1_state_frac, abf1_fibers,
                          lags_bp, autocorr, seg_lengths,
                          locus_meth_rate, locus_fibers,
                          locus_chrom, locus_start, locus_end, locus_name,
                          outdir):
    """Build the 7-panel composite figure."""

    fig = plt.figure(figsize=(18, 28))
    gs = GridSpec(7, 2, figure=fig, height_ratios=[1.0, 2.5, 1.0, 2.5, 1.0, 1.0, 2.5],
                  hspace=0.35, wspace=0.3)

    abf1_x = np.arange(-ABF1_WINDOW, ABF1_WINDOW + 1)
    n_abf1 = len(abf1_fibers)

    # --- Panel A: Raw m6A composite at Abf1 (full width) ---
    ax = fig.add_subplot(gs[0, :])
    ax.bar(abf1_x, abf1_meth_rate, width=1, color='darkred', alpha=0.5, linewidth=0)
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('P(methylated)')
    ax.set_title(f'A. Raw m6A composite at Abf1 sites (score=1000)', fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(-ABF1_WINDOW, ABF1_WINDOW)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel('Distance from Abf1 motif center (bp)')

    # --- Panel B: HMM state segments at Abf1 (full width) ---
    ax = fig.add_subplot(gs[1, :])
    for fi, fd in enumerate(abf1_fibers):
        for seg_start, seg_end, state in fd['segments']:
            s0 = max(seg_start, -ABF1_WINDOW)
            s1 = min(seg_end, ABF1_WINDOW)
            if s1 > s0:
                ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                        facecolor=STATE_COLORS[state],
                                        alpha=0.6, linewidth=0))
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('Fiber')
    ax.set_xlabel('Distance from Abf1 motif center (bp)')
    ax.set_title(f'B. HMM 4-state calls at Abf1 sites ({n_abf1} fibers, random order)',
                 fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(-ABF1_WINDOW, ABF1_WINDOW)
    ax.set_ylim(-1, n_abf1)
    ax.invert_yaxis()
    legend_elements = [
        Patch(facecolor='#4DAF4A', label='OPEN/LINKER'),
        Patch(facecolor='#377EB8', label='NUC'),
        Patch(facecolor='#E41A1C', label='TF_BOUND'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    # --- Panel C: Autocorrelation (left) ---
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(lags_bp, autocorr, 'b-', linewidth=1)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Lag (bp)')
    ax.set_ylabel('Autocorrelation')
    ax.set_title('C. Nucleosome protection autocorrelation', fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(0, 2000)

    # Mark peaks
    try:
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(autocorr[1:], distance=8, prominence=0.01)
        peaks += 1
        for p in peaks[:4]:
            ax.axvline(lags_bp[p], color='red', alpha=0.3, linestyle=':')
            ax.annotate(f'{lags_bp[p]}bp', (lags_bp[p], autocorr[p]),
                        textcoords='offset points', xytext=(5, 5), fontsize=7, color='red')
    except ImportError:
        pass

    # --- Panel D: Segment length distributions (right, panel C row) ---
    ax = fig.add_subplot(gs[2, 1])
    state_labels = {0: 'OPEN', 1: 'NUC', 2: 'LINKER', 3: 'TF_BOUND'}
    state_plot_colors = {0: '#4DAF4A', 1: '#377EB8', 2: '#90C987', 3: '#E41A1C'}
    bins_short = np.arange(0, 100, 2)
    bins_long = np.arange(0, 500, 5)

    for state in [1, 0, 2, 3]:
        lengths = seg_lengths[state]
        if len(lengths) == 0:
            continue
        b = bins_long if state == 1 else bins_short
        ax.hist(lengths, bins=b, alpha=0.5, color=state_plot_colors[state],
                label=f"{state_labels[state]} (n={len(lengths):,}, med={np.median(lengths):.0f}bp)",
                density=True)

    ax.set_xlabel('Segment length (bp)')
    ax.set_ylabel('Density')
    ax.set_title('D. Segment length distributions', fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(0, 500)
    ax.legend(fontsize=7)

    # --- Panel E: Locus raw m6A scatter (full width) ---
    locus_x = np.arange(locus_start, locus_end + 1)
    n_locus = len(locus_fibers)

    ax = fig.add_subplot(gs[3, :])
    ax.bar(locus_x, locus_meth_rate, width=1, color='darkred', alpha=0.5, linewidth=0)
    ax.set_ylabel('P(methylated)')
    ax.set_title(f'E. Raw m6A at {locus_name} ({locus_chrom}:{locus_start:,}-{locus_end:,})',
                 fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(locus_start, locus_end)
    ax.set_ylim(0, 0.5)

    # --- Panel F: Locus m6A scatter per fiber (full width) ---
    ax = fig.add_subplot(gs[4, :])
    all_x = []
    all_y = []
    for fi, fd in enumerate(locus_fibers):
        meth_pos = fd['positions'][fd['observations'] == 1]
        for mp in meth_pos:
            all_x.append(mp)
            all_y.append(fi)
    if all_x:
        ax.scatter(all_x, all_y, s=0.8, c='darkred', alpha=0.6, linewidths=0)
    ax.set_ylabel('Fiber')
    ax.set_title(f'F. Raw m6A calls at {locus_name} ({n_locus} fibers)',
                 fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(locus_start, locus_end)
    ax.set_ylim(-1, n_locus)
    ax.invert_yaxis()

    # --- Panel G: Locus HMM state segments (full width) ---
    ax = fig.add_subplot(gs[5, :])
    for fi, fd in enumerate(locus_fibers):
        pos = fd['positions']
        path = fd['path']
        seg_start = pos[0]
        seg_state = path[0]
        for j in range(1, len(pos)):
            if path[j] != seg_state:
                s0 = max(seg_start, locus_start)
                s1 = min(pos[j-1], locus_end)
                if s1 > s0:
                    ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                            facecolor=STATE_COLORS[seg_state],
                                            alpha=0.6, linewidth=0))
                seg_start = pos[j]
                seg_state = path[j]
        s0 = max(seg_start, locus_start)
        s1 = min(pos[-1], locus_end)
        if s1 > s0:
            ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                    facecolor=STATE_COLORS[seg_state],
                                    alpha=0.6, linewidth=0))

    ax.set_ylabel('Fiber')
    ax.set_xlabel(f'Position on {locus_chrom} (bp)')
    ax.set_title(f'G. HMM 4-state calls at {locus_name} ({n_locus} fibers)',
                 fontsize=11, fontweight='bold', loc='left')
    ax.set_xlim(locus_start, locus_end)
    ax.set_ylim(-1, n_locus)
    ax.invert_yaxis()
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    out = outdir / f'composite_4state_{tag}.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"  Saved {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Genome-wide 4-state composite analysis')
    parser.add_argument('--train-pkl', required=True,
                        help='Training pickle (e.g. hmm_4state_abf1_qc_all.pkl)')
    parser.add_argument('--results-dir', required=True,
                        help='Directory with hmm4_chr*.pkl files')
    parser.add_argument('--peaks-bed', required=True,
                        help='ChExMix peaks BED file')
    parser.add_argument('--fimo-path', required=True,
                        help='FIMO motifs file')
    parser.add_argument('--tag', required=True,
                        help='Label for output (e.g. qc_all)')
    parser.add_argument('--outdir', default=None)
    parser.add_argument('--locus-chrom', default='chrI')
    parser.add_argument('--locus-start', type=int, default=61000)
    parser.add_argument('--locus-end', type=int, default=63000)
    parser.add_argument('--locus-name', default='ERV46')
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else Path(args.results_dir)
    outdir.mkdir(exist_ok=True)

    # 1. Load FIMO-matched sites
    print("Loading FIMO-matched Abf1 sites...")
    fimo_matched = load_fimo_matched_sites(args.peaks_bed, args.fimo_path)
    print(f"  {len(fimo_matched)} matched sites")

    # 2. Build Abf1 composite data from training pickle
    print("Building Abf1 composite...")
    abf1_meth_rate, abf1_state_frac, abf1_fibers = build_abf1_data(args.train_pkl, fimo_matched)

    # 3. Load genome-wide results
    print("Loading genome-wide results...")
    results_dir = Path(args.results_dir)
    chrom_data = {}
    for pkl in sorted(results_dir.glob('hmm4_*.pkl')):
        chrom = pkl.stem.replace('hmm4_', '')
        print(f"  Loading {pkl.name}...")
        with open(pkl, 'rb') as f:
            data = pickle.load(f)
        chrom_data[chrom] = data

    # 4. Autocorrelation
    print("Computing autocorrelation...")
    lags_bp, autocorr = compute_autocorrelation(chrom_data)

    # 5. Segment lengths
    print("Computing segment lengths...")
    seg_lengths = compute_segment_lengths(chrom_data)
    for s in range(4):
        name = {0: 'OPEN', 1: 'NUC', 2: 'LINKER', 3: 'TF_BOUND'}[s]
        if len(seg_lengths[s]) > 0:
            print(f"  {name}: n={len(seg_lengths[s]):,}, median={np.median(seg_lengths[s]):.0f}bp")

    # 6. Locus data
    print("Building locus data...")
    locus_meth_rate, locus_fibers = build_locus_data(
        chrom_data, args.locus_chrom, args.locus_start, args.locus_end)

    # 7. Composite figure
    print("Making composite figure...")
    make_composite_figure(
        args.tag, abf1_meth_rate, abf1_state_frac, abf1_fibers,
        lags_bp, autocorr, seg_lengths,
        locus_meth_rate, locus_fibers,
        args.locus_chrom, args.locus_start, args.locus_end, args.locus_name,
        outdir)

    print("\nDone!")


if __name__ == '__main__':
    main()
