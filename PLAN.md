# FiberSeq HMM: Implementation Plan

## Context

We're building a chromatin state caller for single-fiber FiberSeq m6A data. The goal is to segment each nanopore fiber into OPEN and PROTECTED intervals using an HMM on binary methylation calls at adenine positions.

**Starting simple:** 1-mer emissions (no k-mer context), fixed 2x2 transition matrix, binary methylation input. We'll iterate toward distance-dependent transitions and k-mer emissions once the core works.

**Test region:** chrIII:103250-104750 (1.5kb, 56% AT). Both MATa and MATalpha strain data.

**Data:** Parquet files at `../fiber/methylation_files/chrIII_mata/` and `chrIII_matalpha/` contain only methylated adenines (one row per m6A call). Reference FASTA (`haber-fiberseq/chr03.fsa`) needed to enumerate all A/T positions for the unmethylated denominator.

## Step 1: Visualize the test region

Run the existing plotting script from `haber-fiberseq/`:

```bash
cd /home/davidm/src/haber-fiberseq
python plot_region_accessibility.py \
  --region 103250-104750 \
  --parquet-dirs ../fiber/methylation_files/chrIII_mata ../fiber/methylation_files/chrIII_matalpha \
  --anchored \
  --cluster
```

This uses `load_fibers_for_region()` (plot_region_accessibility.py:59-128) to load fibers, computes k-mer normalized accessibility, and plots strand-colored heatmaps. Gives us a visual baseline before HMM work.

## Step 2: Create fiberseq_hmm repo

Location: `/home/davidm/src/fiberseq_hmm`

```
fiberseq_hmm/
  __init__.py
  hmm.py          # Forward, backward, Viterbi, Baum-Welch (all log-space)
  emissions.py    # 1-mer emission model: P(m6A | state), 2 params
  transitions.py  # Fixed 2x2 transition matrix (upgrade to distance-dependent later)
  strand.py       # Strand-aware A/T position enumeration + observation building
  simulate.py     # Synthetic fiber generator from known parameters
  io.py           # Load from parquet + FASTA, output BED
tests/
  test_strand.py  # Strand math: Watson A positions, Crick T positions, k-mer extraction
  test_hmm.py     # Forward/backward on 3-position toy example, hand-verified
  test_roundtrip.py  # Simulate → Baum-Welch → verify parameter recovery
requirements.txt  # numpy, pysam (optional), biopython (for FASTA)
```

### 2a: strand.py — Strand-aware observation extraction

**Key functions:**
- `get_observable_positions(ref_seq, strand)` → list of 0-based positions
  - Watson (+): all A positions on + strand
  - Crick (−): all T positions on + strand (= A on − strand)
- `build_observation_vector(observable_positions, methylated_positions)` → binary array
  - 1 if position in methylated set, 0 otherwise
- `get_inter_observation_distances(observable_positions)` → array of gaps (for future distance-dependent transitions)

All positions in + strand genomic coordinates.

**Reuse:** The strand logic in `haber-fiberseq/plot_region_accessibility.py:33-56` (`build_position_expected_rates`) already handles Watson A / Crick T enumeration with k-mer context. Our version is simpler (no k-mer for now).

### 2b: emissions.py — 1-mer emission model

Two parameters:
- `p_meth_open` ≈ 0.8 (P(m6A=1 | OPEN))
- `p_meth_protected` ≈ 0.05 (P(m6A=1 | PROTECTED))

Returns log-emission probabilities: `log_emit[state, obs]` (2×2 matrix).

### 2c: transitions.py — Fixed transition matrix

Simple 2×2 log-transition matrix:
```
         OPEN    PROTECTED
OPEN     0.95    0.05
PROT     0.05    0.95
```

Later upgrade path: distance-dependent exponential decay.

### 2d: hmm.py — Core algorithms (all log-space)

Implement `logsumexp` locally (no scipy).

Functions:
- `forward(log_trans, log_emit, log_init, observations)` → log_alpha matrix
- `backward(log_trans, log_emit, observations)` → log_beta matrix
- `forward_backward(...)` → posterior probabilities per position per state
- `viterbi(...)` → MAP state path + log probability
- `baum_welch(observations_list, ...)` → learned parameters
  - E-step: forward-backward on each fiber
  - M-step: update emission probs, transition matrix, initial state probs
  - Convergence: log-likelihood change < 1e-4

All take numpy arrays. No classes — pure functions.

### 2e: simulate.py — Synthetic data

- `generate_state_sequence(n_positions, trans_matrix, init_probs)` → state array
- `generate_observations(states, emission_probs)` → observation array
- `generate_fibers(n_fibers, n_positions, params)` → list of (states, obs) pairs

### 2f: io.py — Data loading

- `load_fibers_from_parquet(parquet_paths, fasta_path, region_start, region_end, min_qual=0.4)` → list of fiber dicts with full observation vectors
  - Reuse pattern from `haber-fiberseq/plot_region_accessibility.py:59-128` for parquet loading
  - Cross-reference FASTA to get all A (Watson) or T (Crick) positions
  - Build binary observation vector: 1 if methylated, 0 if not
- `states_to_bed(states, positions, fiber_id, chrom)` → BED intervals

## Step 3: Tests (priority order)

1. **test_strand.py** — Known sequence `ACGTACGT`:
   - Watson observes positions [0, 4] (the A's)
   - Crick observes positions [3, 7] (the T's)
   - Distance arrays correct

2. **test_hmm.py** — 3-position toy example:
   - Hand-compute forward/backward probabilities
   - Verify Viterbi path
   - Verify posteriors sum to 1

3. **test_roundtrip.py** — Generate 1000 fibers, run Baum-Welch, check parameter recovery within 10%

## Step 4: Run on test region

- Load fibers for chrIII:103250-104750 from both strains
- Run Viterbi on each fiber
- Plot state calls alongside methylation marks
- Compare to the accessibility plot from Step 1

## Verification

1. Run `python -m pytest tests/` — all tests pass
2. Generate visualization of test region (Step 1)
3. Run HMM on test region, visually compare state calls to raw methylation pattern
4. Roundtrip test: simulated data recovers known parameters
