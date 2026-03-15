#!/usr/bin/env python3
"""Plot individual fiber HMM state calls aligned to Abf1 motif center.

Matches the style of abf1_genome_wide.png. Uses FIMO motif orientation
for proper strand alignment.
"""

import sys
sys.path.insert(0, '.')

import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

WINDOW = 600
ZOOM = 50
MAX_FIBERS = 5000

# Chromosome name mapping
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


def main():
    pkl_path = sys.argv[1] if len(sys.argv) > 1 else 'results/hmm_4state_abf1_topo.pkl'
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'results/abf1_4state_fiber_heatmap.png'

    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    decoded = data['decoded']
    sites = data['sites']

    # Load FIMO-matched sites for proper motif orientation
    matched = load_fimo_matched_sites(
        'data/15254_YEP/15254_chexmix_filtered_peaks.bed',
        'data/15254_YEP/15254_FIMO_Motifs')
    print(f"FIMO-matched sites: {len(matched)}")

    # Build lookup: (chrom, center) -> strand from FIMO
    fimo_strand = {}
    for chrom, center, strand in matched:
        fimo_strand[(chrom, center)] = strand

    # Composites and per-fiber data
    composite_width = 2 * WINDOW + 1
    meth_counts = np.zeros(composite_width)
    total_counts = np.zeros(composite_width)
    open_sum = np.zeros(composite_width, dtype=np.float64)
    open_count = np.zeros(composite_width)
    state_counts = np.zeros((composite_width, 4))
    coverage = np.zeros(composite_width)

    # Per-fiber: collect (meth_positions, segments, sort_key)
    fiber_list = []

    for d in decoded:
        site = d['site']
        positions = d['fiber']['positions']
        obs = d['fiber']['observations']
        path = d['path']

        # Use FIMO strand for orientation
        key = (site['chrom'], site['center'])
        strand = fimo_strand.get(key)
        if strand is None:
            # Fallback: try matching within 20bp
            for (c, ctr, s) in matched:
                if c == site['chrom'] and abs(ctr - site['center']) <= 20:
                    strand = s
                    break
        if strand is None:
            continue  # skip sites without FIMO match

        rel_pos = positions - site['center']
        if strand == '-':
            rel_pos = -rel_pos

        mask = (rel_pos >= -WINDOW) & (rel_pos <= WINDOW)
        if mask.sum() < 5:
            continue

        rp = rel_pos[mask]
        ob = obs[mask]
        pa = path[mask]

        # Composite
        for j in range(len(rp)):
            idx = int(rp[j]) + WINDOW
            if 0 <= idx < composite_width:
                meth_counts[idx] += ob[j]
                total_counts[idx] += 1
                state_counts[idx, pa[j]] += 1
                coverage[idx] += 1

        # Require spanning central ±100bp
        if rp[0] > -100 or rp[-1] < 100:
            continue

        # m6A positions for scatter
        meth_rp = rp[ob == 1]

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

        # Sort key: m6A count in central ±20bp
        center_mask = (rp >= -20) & (rp <= 20)
        sort_key = np.sum(ob[center_mask])

        fiber_list.append({
            'meth_rp': meth_rp,
            'segments': segments,
            'sort_key': sort_key,
        })

    print(f"Fibers spanning center: {len(fiber_list)}")

    # No sorting — show fibers in natural order
    # fiber_list.sort(key=lambda x: -x['sort_key'])

    # Subsample
    if len(fiber_list) > MAX_FIBERS:
        step = len(fiber_list) / MAX_FIBERS
        fiber_list = [fiber_list[int(i * step)] for i in range(MAX_FIBERS)]

    n_fibers = len(fiber_list)
    print(f"Plotting {n_fibers} fibers...")

    # Composite rates
    meth_rate = np.where(total_counts > 0, meth_counts / total_counts, np.nan)
    safe_cov = np.maximum(coverage, 1)
    state_frac = state_counts / safe_cov[:, np.newaxis]
    x = np.arange(-WINDOW, WINDOW + 1)
    motif_half = 7

    # ---- PLOT ----
    fig, axes = plt.subplots(4, 1, figsize=(14, 20),
                              gridspec_kw={'height_ratios': [1.2, 2.5, 1.2, 2.5]})

    # Panel 1: Composite raw m6A (bar plot like original)
    ax = axes[0]
    ax.bar(x, meth_rate, width=1, color='darkred', alpha=0.5, linewidth=0)
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('P(methylated)')
    ax.set_title(f'Raw m6A signal (composite, {len(matched)} Abf1 sites, score=1000)')
    ax.set_xlim(-WINDOW, WINDOW)
    ax.set_ylim(0, 0.5)

    # Panel 2: Single-fiber m6A (scatter like original)
    ax = axes[1]
    all_x = []
    all_y = []
    for fi, fd in enumerate(fiber_list):
        for mp in fd['meth_rp']:
            if -WINDOW <= mp <= WINDOW:
                all_x.append(mp)
                all_y.append(fi)
    if all_x:
        ax.scatter(all_x, all_y, s=1.5, c='darkred', alpha=0.7, linewidths=0)
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('Fiber')
    ax.set_title(f'Raw m6A calls ({n_fibers} fibers, sorted by m6A at center)')
    ax.set_xlim(-WINDOW, WINDOW)
    ax.set_ylim(-1, n_fibers)
    ax.invert_yaxis()

    # Panel 3: HMM state composite (stacked)
    ax = axes[2]
    accessible = state_frac[:, 0] + state_frac[:, 2]  # OPEN + LINKER
    y0 = np.zeros(composite_width)
    y1 = accessible
    y2 = y1 + state_frac[:, 3]  # + TF
    ax.fill_between(x, y0, y1, color='#4DAF4A', alpha=0.8, label='OPEN')
    ax.fill_between(x, y1, y2, color='#E41A1C', alpha=0.8, label='TF_BOUND')
    ax.fill_between(x, y2, 1.0, color='#377EB8', alpha=0.8, label='NUCLEOSOME')
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('State fraction')
    ax.set_title('HMM 4-state calls (composite)')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlim(-WINDOW, WINDOW)
    ax.set_ylim(0, 1)

    # Panel 4: Single-fiber HMM segments (rectangles like original)
    ax = axes[3]
    for fi, fd in enumerate(fiber_list):
        for seg_start, seg_end, state in fd['segments']:
            s0 = max(seg_start, -WINDOW)
            s1 = min(seg_end, WINDOW)
            if s1 > s0:
                ax.add_patch(Rectangle((s0, fi - 0.4), s1 - s0, 0.8,
                                        facecolor=STATE_COLORS[state],
                                        alpha=0.6, linewidth=0))
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_ylabel('Fiber')
    ax.set_xlabel('Distance from Abf1 motif center (bp)')
    ax.set_title(f'HMM 4-state segments ({n_fibers} fibers, sorted by m6A at center)')
    ax.set_xlim(-WINDOW, WINDOW)
    ax.set_ylim(-1, n_fibers)
    ax.invert_yaxis()

    legend_elements = [
        Patch(facecolor='#4DAF4A', label='OPEN'),
        Patch(facecolor='#377EB8', label='NUC'),
        Patch(facecolor='#E41A1C', label='TF_BOUND'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved {out_path}")


if __name__ == '__main__':
    main()
