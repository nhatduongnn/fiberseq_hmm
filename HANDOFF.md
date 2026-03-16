# FiberSeq HMM: Student Handoff

## What this project does

Single-fiber chromatin state calling from FiberSeq m6A data using Hidden Markov Models. Each fiber is a single-molecule snapshot of chromatin accessibility. The HMM segments noisy binary methylation calls into coherent chromatin states (open, nucleosome, linker, TF-bound).

## Repository layout

```
fiberseq_hmm/                      # Python package
  emissions.py                     # Per-position emission models (1-mer, 5-mer, 4-state)
  transitions.py                   # Distance-dependent transition matrices (2-state, 4-state)
  hmm.py                           # Forward, backward, Viterbi, Baum-Welch (N-state generic core)
  strand.py                        # Watson A / Crick T position enumeration
  simulate.py                      # Synthetic fiber generator for testing
  io.py                            # Load fibers from parquet + FASTA

run_abf1_train_4state_separate.py  # 4-state training at Abf1 sites (current best)
run_predict_genome_4state.py       # Genome-wide Viterbi using trained parameters
run_genome_analysis_4state.py      # Autocorrelation, coverage, locus plots from predictions
plot_fiber_states.py               # Fiber heatmap visualization at Abf1 composite

submit_*.sh / slurm_*.sh           # SLURM job scripts for DCC cluster
experiment_*.txt                   # Notes on experiment variants

tests/
  test_4state.py                   # 4-state emission, transition, topology, roundtrip tests
  test_hmm.py                      # Forward/backward correctness
  test_roundtrip.py                # 2-state simulate -> Baum-Welch -> recover
  test_strand.py                   # Position enumeration
```

## Data locations

### DCC cluster (`/cwork/dmm29/fiberseq_hmm/`)

```
data/
  yeast_UCSC-sacCer3_SGD-R64.fasta      # Reference genome
  kmer_methylation_model.tsv             # 5-mer methylation rates (256 k-mers)
  15254_YEP/
    15254_chexmix_filtered_peaks.bed     # Abf1 binding sites (score=1000 = high-confidence, ~130 sites)
    15254_FIMO_Motifs                    # FIMO motif scan (strand orientation for each site)
  chrIII_mata/       # 7 parquet files, chrIII ONLY (MATa strain)
  chrIII_matalpha/   # 6 parquet files, ALL 16 chromosomes (MATalpha strain)
```

**Important:** `chrIII_mata` only contains chrIII reads. `chrIII_matalpha` contains all chromosomes. So chrIII has ~3x more fibers than other chromosomes (data from both sources).

### Local (same parquet files)

```
/home/davidm/src/fiber/methylation_files/chrIII_mata/
/home/davidm/src/fiber/methylation_files/chrIII_matalpha/
```

### Trained model pickles (DCC only)

```
fiberseq_hmm/
  hmm_4state_abf1_qc_all.pkl            # Training results: params, decoded fibers, composites
  hmm_4state_abf1_qc_p10p90.pkl
  hmm_4state_abf1_qc_p25p75.pkl
  hmm_4state_abf1_qc_all_soft.pkl       # Soft quality score variants
  hmm_4state_abf1_qc_p10p90_soft.pkl
  hmm_4state_abf1_qc_p25p75_soft.pkl

  results_4state_qc_all/                 # Genome-wide Viterbi results (per-chrom pickles)
    hmm4_chrI.pkl ... hmm4_chrXI.pkl     # (chrXII-XVI missing, OOM'd at 64GB)
  results_4state_qc_p10p90/
    hmm4_chrI.pkl ... hmm4_chrXVI.pkl    # Complete, all 16 chroms
  results_4state_qc_p25p75/
    hmm4_chrI.pkl ... hmm4_chrXVI.pkl    # Complete, all 16 chroms
```

## The 4-state model

### States

| State | Index | Methylation | Dwell time | What it represents |
|-------|-------|-------------|------------|--------------------|
| OPEN | 0 | High (kmer_rate x enrichment) | Long (~100bp) | Accessible chromatin (NDRs) |
| NUCLEOSOME | 1 | Low (p_meth_nuc ~0.02) | Long (147bp, fixed) | Histone-wrapped DNA |
| LINKER | 2 | Moderate (kmer_rate x linker_enrichment) | Short (~15bp) | Accessible DNA between nucleosomes |
| TF_BOUND | 3 | Low (p_meth_tf ~0.007) | Short (~20bp) | Transcription factor footprint |

### Topology (which transitions are allowed)

```
OPEN <---> LINKER <---> NUC      LINKER bridges between accessible and nucleosome regimes
                NUC -> LINKER -> NUC   Nucleosome arrays with short linkers between them
OPEN <---> TF_BOUND <---> OPEN  TF footprints sit inside accessible regions
```

**Forbidden transitions** (set to epsilon ~1e-10):
- OPEN <-> NUC (direct) — must go through LINKER
- NUC <-> TF_BOUND — TFs don't bind inside nucleosomes
- LINKER <-> TF_BOUND — TF footprints are in OPEN regions, not linkers

This topology prevents short nucleosome calls inside NDRs (the LINKER buffer forces a minimum transition path) and keeps TF calls confined to accessible regions.

### Emissions

```python
# Per-position, depends on 5-mer sequence context
P(meth | OPEN, pos)   = min(kmer_rate[pos] * open_enrichment, 0.99)
P(meth | NUC, pos)    = p_meth_nuc           # constant, ~0.02
P(meth | LINKER, pos) = min(kmer_rate[pos] * linker_enrichment, 0.99)
P(meth | TF, pos)     = p_meth_tf            # constant, ~0.007
```

### Transitions (distance-dependent)

Between consecutive observable adenines separated by distance `d`:
```
P(stay in state | d) = exp(-d / lambda_state)
P(leave state | d)   = 1 - exp(-d / lambda_state)
```

This correctly handles variable adenine density — GC-rich regions with few A's get appropriately uncertain transitions.

### Parameters: what's fixed vs learned

| Parameter | Typical value | Fixed/Learned | Notes |
|-----------|---------------|---------------|-------|
| lam_nuc | 147 bp | **Fixed** | Nucleosome core length |
| lam_open | 100 bp | **Fixed** | NDR dwell |
| lam_linker | 15 bp | **Fixed** | Short linker dwell |
| lam_tf | 20 bp | **Fixed** | TF footprint dwell |
| open_enrichment | 6-8x | Learned | How much more methylation in OPEN vs baseline |
| linker_enrichment | 3-5x | Learned | Capped at 0.6x open_enrichment |
| p_meth_nuc | ~0.02 | Learned | Background methylation under nucleosomes |
| p_meth_tf | ~0.007 | Learned | Background methylation under TF |
| p_nuc_to_linker | 0.6-0.7 | Learned | Mixing prob: NUC exit goes to LINKER |
| p_open_to_tf | 0.005-0.2 | Learned | Mixing prob: OPEN exit goes to TF (very sensitive) |

Lambdas are fixed because the grid search has trouble separating them from the mixing probabilities — too many correlated degrees of freedom.

## QC fiber filtering (training)

Three variants tested, each with different per-fiber m6A rate filters:

| Variant | m6A rate filter | Fibers (Abf1 training) | TF segments found |
|---------|----------------|------------------------|-------------------|
| qc_all | >= 0.05 | ~15,400 | 24 (p_o2tf stuck at 0.005) |
| qc_p10p90 | 0.099 - 0.246 | ~12,600 | ~1,000 (p_o2tf = 0.20) |
| qc_p25p75 | 0.125 - 0.194 | ~7,900 | 28 (p_o2tf stuck at 0.005) |

All variants also require: fibers span ±500bp from Abf1 motif center, min fiber length 1000bp, min quality 0.4.

**Key caveat:** The QC variants have not been formally compared (no held-out log-likelihood, no cross-validation, no bootstrap confidence intervals on TF counts). The differences in TF segment counts may reflect optimizer sensitivity (p_open_to_tf grid search landing in different local optima) rather than real signal from the fiber quality mix. Nucleosome segmentation (autocorrelation, coverage fractions) is nearly identical across all three variants. Properly comparing them would require held-out evaluation or bootstrap resampling.

## Soft quality scores

Instead of binary observations (methylated if qual >= 0.4), use the quality score directly as a soft observation (float 0.0-1.0). Emission becomes:
```
log P(obs=q | state) = q * log(p_meth_state) + (1-q) * log(1-p_meth_state)
```

Tested for all three QC variants. Results: slightly lower enrichment values, similar TF detection pattern. No formal comparison done (would need held-out likelihood or similar). Not a clear improvement.

## Running tests

```bash
# Fast unit tests (~0.2s)
python -m pytest tests/test_4state.py -k "not roundtrip" -v

# Full suite including roundtrip simulation (~13min)
python -m pytest tests/test_4state.py -v
```

Tests cover: emission shape/normalization, transition topology (forbidden transitions near zero), forward/backward posteriors sum to 1, Viterbi returns valid states, and a roundtrip simulation test (generate synthetic 4-state data, run Baum-Welch, check parameter recovery).

## Training on DCC

```bash
# 1. Push code
git push origin 4state-hmm

# 2. SSH with agent forwarding (needed for git on DCC)
ssh -A dmm29@dcc-login.oit.duke.edu

# 3. Pull and run
cd /cwork/dmm29/fiberseq_hmm/fiberseq_hmm
git pull origin 4state-hmm
source .venv/bin/activate

# 4. Submit training
sbatch submit_abf1_train_4state.sh

# 5. Monitor
squeue -u dmm29
tail -f abf1_4state_<jobid>.out
```

Never run compute on the login node — always sbatch. Typical resources: `--mem=32G --cpus-per-task=8 --time=8:00:00 --partition=common`.

For genome-wide prediction, need more memory for large chromosomes (chrXII with 200k+ fibers OOM'd at 64GB with 16 workers via pool.map).

## Plotting: FIMO strand orientation

When making composite plots aligned to Abf1 motif centers, fibers must be oriented by the FIMO-matched motif strand, not the fiber strand:

```python
# Match ChExMix peaks (score=1000) to nearest FIMO motif hit (within 20bp)
# FIMO file: data/15254_YEP/15254_FIMO_Motifs
# Peaks file: data/15254_YEP/15254_chexmix_filtered_peaks.bed

# When aligning fiber positions relative to motif center:
rel_pos = positions - motif_center
if fimo_strand == '-':
    rel_pos = -rel_pos  # flip for minus-strand motifs
```

This ensures the composite shows the motif in a consistent orientation regardless of which strand it's on. Without this, minus-strand sites would be mirror-imaged and blur the composite.

See `plot_fiber_states.py:load_fimo_matched_sites()` for the full matching logic and `plot_fiber_states.py:main()` for the 4-panel plot (raw m6A composite, raw m6A scatter, HMM state composite, HMM state segments).

Plotting conventions:
- OPEN: green (#4DAF4A)
- NUCLEOSOME: blue (#377EB8)
- LINKER: green (same as OPEN in heatmaps)
- TF_BOUND: red (#E41A1C)
- Fibers shown in natural order (no sorting)
- Scatter-style m6A marks (not heatmap blocks)

## Development history

1. **2-state (OPEN/PROTECTED):** 1-mer emissions, fixed transitions → distance-dependent transitions → 5-mer emissions. Validated with nucleosome repeat length autocorrelation (~174bp), genome-wide prediction (1.47M fibers, 16 chroms).

2. **3-state (OPEN/NUC/TF_BOUND):** Added TF state with short dwell time. Worked but TF and NUC had identical emissions making them hard to separate. No LINKER state meant direct OPEN↔NUC transitions produced artifacts.

3. **4-state (OPEN/NUC/LINKER/TF_BOUND):** Current model. LINKER bridges OPEN↔NUC, preventing short NUC calls inside NDRs. Separate LINKER enrichment (lower than OPEN) gives the model more emission flexibility. Fixed lambdas after finding grid search couldn't reliably separate them from mixing probs.

4. **QC variants:** Tested fiber quality filtering at three stringency levels. Nucleosome segmentation is consistent across all three. TF segment counts vary but no statistical test was done to determine if differences are meaningful vs optimizer noise.

5. **Soft quality scores:** Tested using m6A quality as continuous observation instead of binary threshold. No formal comparison to binary; no clear improvement observed.

## Known issues and open problems

### TF detection is unreliable
The main problem. TF_BOUND and NUC have nearly identical emissions (both low methylation). The only discriminating signal is dwell time (short vs long protected segments), which is weak. Most QC variants find almost no TF segments — p_open_to_tf gets stuck at its lower bound.

### Potential next steps
- **Motif-informed transition prior:** Increase p_open_to_tf at genomic positions near known motif sites (from FIMO scans). Simplest approach — modulate the transition matrix per-position. Risk: becomes circular if validating at the same motif sites.
- **Posterior decoding:** Use forward-backward posteriors (P(TF|data) at each position) instead of Viterbi, which is conservative. May reveal TF signal where Viterbi won't commit.
- **Different TF emission model:** TF protection is qualitatively different from nucleosome protection — sharp ~15bp footprint flanked by high accessibility, vs extended ~147bp protection. Could model local context (neighboring observations) to distinguish them.
- **TSS composite validation:** Aggregate all TSSs genome-wide to validate NDR + phased nucleosome array pattern (not yet done).

### Genome-wide qc_all incomplete
chrXII-XVI missing due to OOM at 64GB (chrXII has 200k+ fibers). Fix: use `pool.imap_unordered` with chunksize instead of `pool.map`, or request more memory.

## Key references

- [RoboCOP](https://academic.oup.com/nar/article/49/14/7925/6320408) — Nucleotide-level chromatin occupancy HMM with sequence-aware priors. Our collaborator (Zhong lab) has this tool. Much more complex model but similar goals.
- The 5-mer methylation model (`kmer_methylation_model.tsv`) comes from empirical genome-wide fiber data — same normalization used in standard FiberSeq k-mer accessibility analysis.
