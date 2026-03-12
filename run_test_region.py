#!/usr/bin/env python3
"""Run HMM on chrIII:103250-104750 test region and visualize results."""

import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from fiberseq_hmm.io import load_fibers_from_parquet
from fiberseq_hmm.hmm import viterbi, forward_backward, baum_welch_distance
from fiberseq_hmm.emissions import make_log_emission_matrix, OPEN, PROTECTED
from fiberseq_hmm.transitions import make_log_initial_probs, make_distance_log_transition_matrices
from fiberseq_hmm.strand import get_inter_observation_distances
from pathlib import Path

# Config
REGION_START = 102000
REGION_END = 106000
FASTA = '../haber-fiberseq/chr03.fsa'
PARQUET_DIRS = [
    '../fiber/methylation_files/chrIII_mata',
    '../fiber/methylation_files/chrIII_matalpha',
]

# Find parquet files
parquet_paths = []
for d in PARQUET_DIRS:
    parquet_paths.extend(str(p) for p in sorted(Path(d).glob('*.parquet')))
print(f"Found {len(parquet_paths)} parquet files")

# Load fibers
print("Loading fibers...")
fibers = load_fibers_from_parquet(
    parquet_paths, FASTA, REGION_START, REGION_END, min_qual=0.4
)
print(f"Loaded {len(fibers)} overlapping fibers")

if len(fibers) == 0:
    print("No fibers found!")
    sys.exit(1)

# Print some stats
for i, f in enumerate(fibers[:3]):
    n_meth = f['observations'].sum()
    n_pos = len(f['observations'])
    print(f"  Fiber {i}: strand={f['strand']}, {n_pos} positions, {n_meth} methylated ({100*n_meth/n_pos:.1f}%)")

# Initial parameters
log_emit = make_log_emission_matrix(p_meth_open=0.8, p_meth_protected=0.05)
log_init = make_log_initial_probs(p_open=0.5)

# Build observation and distance lists
obs_list = [f['observations'].astype(np.int8) for f in fibers]
dist_list = [get_inter_observation_distances(f['positions']) for f in fibers]

# Run Baum-Welch with distance-dependent transitions
print("\nRunning Baum-Welch (distance-dependent transitions)...")
learned_lam, learned_emit, learned_init, ll_history = baum_welch_distance(
    obs_list, dist_list, log_emit.copy(), log_init.copy(),
    lam=50.0, max_iter=30, tol=1e-4
)

print(f"Converged after {len(ll_history)} iterations")
print(f"Learned lambda: {learned_lam:.1f} bp")
print(f"Learned emission probs:")
emit_prob = np.exp(learned_emit)
print(f"  P(meth|OPEN):      {emit_prob[0,1]:.4f}")
print(f"  P(meth|PROTECTED): {emit_prob[1,1]:.4f}")

# Run Viterbi on each fiber with learned parameters + distance-dependent transitions
print("\nRunning Viterbi on all fibers...")
results = []
for f in fibers:
    obs = f['observations'].astype(np.int8)
    distances = get_inter_observation_distances(f['positions'])
    log_trans_seq = make_distance_log_transition_matrices(distances, learned_lam)
    path, log_prob = viterbi(log_trans_seq, learned_emit, learned_init, obs)
    posteriors = forward_backward(log_trans_seq, learned_emit, learned_init, obs)
    results.append({
        'fiber': f,
        'path': path,
        'posteriors': posteriors,
        'log_prob': log_prob,
    })

# Sort by strand then by fraction OPEN
results.sort(key=lambda r: (r['fiber']['strand'], -np.mean(r['path'] == OPEN)))

# Save results for fast plotting iteration
import pickle
save_data = {
    'results': results,
    'learned_lam': learned_lam,
    'learned_emit': learned_emit,
    'learned_init': learned_init,
    'region_start': REGION_START,
    'region_end': REGION_END,
    'll_history': ll_history,
}
with open('hmm_results.pkl', 'wb') as f:
    pickle.dump(save_data, f)
print("Saved hmm_results.pkl")

# Plot: accessibility (top), raw methylation (middle), HMM states (bottom)
from matplotlib.image import imread

accessibility_img = imread('images/accessibility_103250_104750.png')

fig, axes = plt.subplots(3, 1, figsize=(18, 16),
                         gridspec_kw={'height_ratios': [1, 1.5, 1.5]})

# Top: existing accessibility plot
axes[0].imshow(accessibility_img)
axes[0].set_axis_off()
axes[0].set_title('K-mer Normalized Accessibility', fontsize=12)

# Middle and bottom: raw methylation and HMM state calls
for ax_idx, (ax, title) in enumerate(zip(axes[1:], ['Raw Methylation', 'HMM State Calls'])):
    for y_idx, r in enumerate(results):
        positions = r['fiber']['positions']
        obs = r['fiber']['observations']
        strand = r['fiber']['strand']

        if ax_idx == 0:
            meth_mask = obs == 1
            unmeth_mask = obs == 0
            color = '#d62728' if strand == '+' else '#1f77b4'
            ax.scatter(positions[meth_mask], [y_idx] * np.sum(meth_mask),
                      c=color, s=0.3, alpha=0.7)
            ax.scatter(positions[unmeth_mask], [y_idx] * np.sum(unmeth_mask),
                      c='#dddddd', s=0.1, alpha=0.3)
        else:
            path = r['path']
            open_mask = path == OPEN
            prot_mask = path == PROTECTED
            ax.scatter(positions[open_mask], [y_idx] * np.sum(open_mask),
                      c='#2ca02c', s=0.3, alpha=0.7, label='OPEN' if y_idx == 0 else '')
            ax.scatter(positions[prot_mask], [y_idx] * np.sum(prot_mask),
                      c='#9467bd', s=0.3, alpha=0.7, label='PROTECTED' if y_idx == 0 else '')

    ax.set_xlim(REGION_START, REGION_END)
    ax.set_ylim(-1, len(results) + 1)
    ax.set_xlabel('Genomic position (bp)')
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(f'Fibers ({len(results)})')

axes[2].legend(loc='upper right', markerscale=10)

n_watson = sum(1 for r in results if r['fiber']['strand'] == '+')
n_crick = len(results) - n_watson
fig.suptitle(f'HMM Chromatin State Calls: chrIII:{REGION_START}-{REGION_END}\n'
             f'Watson(+)={n_watson}, Crick(-)={n_crick}', fontsize=14)

plt.tight_layout()
output = f'images/hmm_states_{REGION_START}_{REGION_END}.png'
plt.savefig(output, dpi=150)
print(f"\nSaved {output}")
plt.close()
