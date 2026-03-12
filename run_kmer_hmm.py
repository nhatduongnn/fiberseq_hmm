#!/usr/bin/env python3
"""Run HMM with k-mer emissions and distance-dependent transitions."""

import sys
sys.path.insert(0, '.')

import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')

from fiberseq_hmm.io import load_fibers_from_parquet
from fiberseq_hmm.hmm import viterbi, forward_backward, baum_welch_kmer
from fiberseq_hmm.emissions import (load_kmer_model, make_kmer_log_emission_seq,
                                     OPEN, PROTECTED)
from fiberseq_hmm.transitions import make_log_initial_probs, make_distance_log_transition_matrices
from fiberseq_hmm.strand import get_inter_observation_distances
from pathlib import Path

# Config
REGION_START = 102000
REGION_END = 106000
FASTA = '../haber-fiberseq/chr03.fsa'
KMER_MODEL = '../haber-fiberseq/kmer_methylation_model.tsv'
PARQUET_DIRS = [
    '../fiber/methylation_files/chrIII_mata',
    '../fiber/methylation_files/chrIII_matalpha',
]

# Load k-mer model
print("Loading k-mer model...")
kmer_rates = load_kmer_model(KMER_MODEL)
print(f"  {len(kmer_rates)} k-mers, rates range: {min(kmer_rates.values()):.4f} - {max(kmer_rates.values()):.4f}")

# Find parquet files
parquet_paths = []
for d in PARQUET_DIRS:
    parquet_paths.extend(str(p) for p in sorted(Path(d).glob('*.parquet')))
print(f"Found {len(parquet_paths)} parquet files")

# Load fibers with k-mer rates
print("Loading fibers...")
fibers = load_fibers_from_parquet(
    parquet_paths, FASTA, REGION_START, REGION_END,
    min_qual=0.4, kmer_rates=kmer_rates
)
print(f"Loaded {len(fibers)} overlapping fibers")

if len(fibers) == 0:
    print("No fibers found!")
    sys.exit(1)

# Print stats
for i, f in enumerate(fibers[:3]):
    n_meth = f['observations'].sum()
    n_pos = len(f['observations'])
    mean_rate = f['kmer_rates'].mean()
    print(f"  Fiber {i}: strand={f['strand']}, {n_pos} pos, "
          f"{n_meth} meth ({100*n_meth/n_pos:.1f}%), mean kmer rate={mean_rate:.4f}")

# Build lists
obs_list = [f['observations'].astype(np.int8) for f in fibers]
dist_list = [get_inter_observation_distances(f['positions']) for f in fibers]
rate_list = [f['kmer_rates'] for f in fibers]

log_init = make_log_initial_probs(p_open=0.5)

# Run Baum-Welch with k-mer emissions
print("\nRunning Baum-Welch (k-mer emissions + distance transitions)...")
result = baum_welch_kmer(
    obs_list, dist_list, rate_list, log_init.copy(),
    lam=50.0, open_enrichment=5.0, p_meth_protected=0.02,
    max_iter=30, tol=1e-4
)

lam = result['lam']
enrich = result['open_enrichment']
p_prot = result['p_meth_protected']
learned_init = result['log_init']
ll_history = result['ll_history']

print(f"\nConverged after {len(ll_history)} iterations")
print(f"Learned: lambda={lam:.1f}bp, enrichment={enrich:.2f}, P(meth|PROT)={p_prot:.4f}")

# Run Viterbi on each fiber
print("\nRunning Viterbi on all fibers...")
results = []
for f in fibers:
    obs = f['observations'].astype(np.int8)
    distances = get_inter_observation_distances(f['positions'])
    log_trans_seq = make_distance_log_transition_matrices(distances, lam)
    log_emit_seq = make_kmer_log_emission_seq(f['kmer_rates'], enrich, p_prot)
    path, log_prob = viterbi(log_trans_seq, log_emit_seq, learned_init, obs)
    posteriors = forward_backward(log_trans_seq, log_emit_seq, learned_init, obs)
    results.append({
        'fiber': f,
        'path': path,
        'posteriors': posteriors,
        'log_prob': log_prob,
    })

# Sort by strand then by fraction OPEN
results.sort(key=lambda r: (r['fiber']['strand'], -np.mean(r['path'] == OPEN)))

# Save results
save_data = {
    'results': results,
    'learned_lam': lam,
    'open_enrichment': enrich,
    'p_meth_protected': p_prot,
    'learned_init': learned_init,
    'region_start': REGION_START,
    'region_end': REGION_END,
    'll_history': ll_history,
}
with open('hmm_results_kmer.pkl', 'wb') as f:
    pickle.dump(save_data, f)
print("Saved hmm_results_kmer.pkl")
