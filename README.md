# FiberSeq HMM: Single-Fiber Chromatin State Caller

Hidden Markov Models for segmenting single-fiber FiberSeq m6A data into chromatin states. Supports a **2-state** model (OPEN / PROTECTED) and a **4-state** model (OPEN / NUCLEOSOME / LINKER / TF_BOUND).

## Rationale

FiberSeq uses m6A-Tracer to methylate accessible adenines on individual chromatin fibers. Each fiber is a single-molecule snapshot of chromatin accessibility. The raw output is a set of binary methylation calls at each adenine position — but these are noisy. An HMM integrates the methylation signal across neighboring positions and accounts for the underlying chromatin state, producing cleaner state calls than thresholding individual positions.

## Model

**States:** OPEN (0) and PROTECTED (1)

```mermaid
stateDiagram-v2
    direction LR
    OPEN --> PROTECTED: 1 - exp(-d/λ)
    PROTECTED --> OPEN: 1 - exp(-d/λ)
    OPEN --> OPEN: exp(-d/λ)
    PROTECTED --> PROTECTED: exp(-d/λ)
```

**Observations:** Binary methylation calls (0/1) at each observable adenine position (Watson A or Crick T on the reference strand).

**Emissions:** Per-position probability of methylation given state, based on the 5-mer sequence context around each adenine:
- P(meth | OPEN, position) = kmer_rate(position) x enrichment_factor
- P(meth | PROTECTED, position) = p_meth_protected (constant)

The k-mer rates are empirically derived from genome-wide fiber data (see `kmer_methylation_model.tsv`). The enrichment factor and p_meth_protected are learned by Baum-Welch.

**Transitions:** Distance-dependent exponential decay:
- P(stay in same state | distance d between consecutive A positions) = exp(-d / lambda)
- P(switch state | distance d) = 1 - exp(-d / lambda)

This correctly handles variable A density — GC-rich stretches with few adenines get appropriately uncertain state calls rather than forcing the same transition probability as AT-rich stretches.

Lambda is learned by Baum-Welch via grid search.

## Development progression

The model was developed iteratively, starting simple and adding complexity only when justified by the data.

### Stage 1: 1-mer emissions + fixed 2x2 transitions

Global emission probabilities — same P(meth|OPEN) for all positions. Fixed transition matrix with P(stay)=0.95.

Baum-Welch learned P(meth|OPEN)=0.47, P(meth|PROT)=0.02. This was a sanity check that the approach works. The raw methylation has ~66 switches per fiber; the HMM smooths this to ~12 state switches — confirming it does real segmentation, not just coloring in methylation marks.

### Stage 2: 1-mer emissions + distance-dependent transitions

Replaced the fixed transition matrix with per-step matrices based on genomic distance between consecutive A positions. Learned lambda=78bp.

**Why:** A fixed transition probability treats each A-to-A step equally, but two A's 50bp apart should have a much higher chance of being in different states than two A's 2bp apart. The exponential decay model correctly composes — P(stay) over a total distance D is the same whether observed as one jump or many small jumps.

### Stage 3: 5-mer emissions + distance-dependent transitions

Replaced global P(meth|OPEN) with per-position rates from the empirical 5-mer model. Each adenine's emission probability depends on its 2bp flanking context on each side (256 possible 5-mers, rates ranging from 0.025 to 0.11).

**Why:** Different sequence contexts have different intrinsic methylation efficiencies even in open chromatin. Without k-mer normalization, GC-rich contexts with inherently low methylation rates get incorrectly called as PROTECTED. This is the same normalization used in k-mer accessibility plots.

Learned parameters: enrichment=6.26x, P(meth|PROT)=0.012, lambda=65bp.

### Model comparison

The 5-mer model improves log-likelihood by ~2000 units over the 1-mer model on the same 996 fibers:

![Model comparison](images/model_comparison.png)

Key observations:
- PROTECTED run lengths peak near nucleosome size (147bp) in both models
- OPEN run lengths are right-skewed with median ~37bp (linker-sized)
- The HMM produces ~12 state switches per fiber vs ~66 methylation switches — 5x smoothing
- ~15-18% of OPEN runs are short (<5 positions) — likely noise, potential target for improvement

### Raw methylation vs HMM state calls

996 fibers at chrIII:102000-106000. Top panel shows raw methylation marks (Watson red, Crick blue). Bottom panel shows HMM OPEN state calls (green).

**1-mer + distance model:**

![1-mer states vs raw](images/states_vs_raw_1mer.png)

**5-mer + distance model:**

![5-mer states vs raw](images/states_vs_raw_kmer.png)

Both models segment the noisy methylation data into coherent OPEN/PROTECTED intervals. The vertical structure — columns of green (accessible linkers) separated by white gaps (nucleosomes) — matches the known chromatin architecture at this locus.

### Nucleosome repeat length validation

Autocorrelation of the per-base protection signal confirms the HMM recovers real nucleosome periodicity. Both models show a clear peak at ~172bp, consistent with the expected yeast nucleosome repeat length (~165bp = 147bp core + 18bp linker):

![Protection autocorrelation](images/protection_autocorrelation.png)

The oscillations decay over ~5-6 nucleosomes, as expected for phased arrays that lose positioning further from boundary elements.

## Whole-chromosome results

Trained on all of chrIII (316,620bp) using 106,506 fibers from MATa and MATalpha strains. Baum-Welch trained on a 2,000-fiber subsample; Viterbi decoded all fibers (16 workers, ~27 min).

**Learned parameters** (whole-chromosome vs 4kb test region):

| Parameter | Test region (996 fibers) | Whole chrIII (106,506 fibers) |
|---|---|---|
| lambda | 65bp | 97.5bp |
| enrichment | 6.26x | 5.92x |
| P(meth\|PROT) | 0.012 | 0.013 |

Lambda increased from 65 to 97.5bp with more data — the model expects longer runs before state switches when trained on the full chromosome. Emission parameters are stable across scales.

### Run length distributions

![Whole chrIII run lengths](images/whole_chrom_run_lengths.png)

- **PROTECTED** median=130bp, mode near 147bp nucleosome core — as expected
- **OPEN** median=38bp (linker-sized), right-skewed
- 607,940 OPEN runs and 653,367 PROTECTED runs across 106k fibers

### Nucleosome repeat length (whole chromosome)

With 106k fibers the autocorrelation signal is much stronger — first peak at **176bp** with amplitude 0.4 (vs 0.1 in the test region), and clear harmonics at 348bp (~2x) and 516bp (~3x):

![Whole chrIII autocorrelation](images/whole_chrom_autocorrelation.png)

The signal remains positive out to 2kb, consistent with long-range nucleosome phasing from boundary elements (centromere, silenced cassettes, promoter NDRs).

## Genome-wide prediction

Applied the chrIII-learned parameters (lambda=97.5bp, enrichment=5.92x, P(meth|PROT)=0.013) to all 16 chromosomes using MATalpha FiberSeq data. No retraining — Viterbi decoding only.

**1,465,551 fibers** across the 12.1Mb yeast genome (32 workers, ~2 hours on DCC cluster).

### Coverage

Uniform ~65x coverage across all chromosomes except chrXII (173x, due to rDNA repeat expansion):

![Genome-wide coverage](images/genome_wide_coverage.png)

### Run length distributions

![Genome-wide run lengths](images/genome_wide_run_lengths.png)

- **OPEN** median=49bp (linker-sized), 12.4M runs total
- **PROTECTED** median=127bp, mode near 147bp nucleosome core, 12.5M runs total
- Consistent with chrIII training results (median OPEN=38bp, PROTECTED=130bp)

### Nucleosome repeat length

Autocorrelation of the per-base protection signal on chrIV (largest chromosome, 158k fibers) confirms nucleosome periodicity with NRL=**174bp** and clean harmonics at 342bp (2x), 504bp (3x), 660bp (4x):

![Genome-wide autocorrelation](images/genome_wide_autocorrelation.png)

### Abf1 footprint validation

Validated HMM state calls against 128 high-confidence Abf1 binding sites (ChExMix score=1000, matched to FIMO motif 1 hits within 20bp) across all 16 chromosomes. 21,093 fibers spanning +/-200bp of motif centers, aligned by FIMO motif center with strand correction.

![Abf1 genome-wide footprint](images/abf1_genome_wide.png)

The composite shows classic GRF (general regulatory factor) architecture:
- **Two-lobed NDR** flanking the Abf1 motif, with P(OPEN) peaking at ~0.8 on each side
- **Sharp dip at motif center** corresponding to the Abf1 footprint. The motif (TCGTGTATAATGATA) contains multiple adenines that *could* be methylated in open chromatin but are protected by TF binding, producing a real accessibility dip distinct from sequence composition effects
- **Flanking nucleosome positioning** visible as periodic dips in accessibility at ~150bp intervals
- **Single-fiber sorting** (by center openness) reveals heterogeneity: most fibers are open at Abf1 sites, but a fraction are fully protected

The two-state model cannot distinguish TF-bound from accessible linker -- both are called OPEN. The footprint dip at the motif center demonstrates that a multi-state model is needed to properly resolve TF occupancy on individual fibers.

## 4-state model: OPEN / NUCLEOSOME / LINKER / TF_BOUND

### Motivation

The 2-state model conflates all accessible chromatin (NDRs, linkers between nucleosomes) into OPEN, and all protection (nucleosomes, TF binding) into PROTECTED. To resolve TF footprints and distinguish linker DNA from NDRs, we extended to 4 states:

| State | Methylation | Dwell time | Represents |
|-------|-------------|------------|------------|
| OPEN | High (k-mer x enrichment) | ~100bp | Accessible chromatin (NDRs) |
| NUCLEOSOME | Low (~0.02) | 147bp (fixed) | Histone-wrapped DNA |
| LINKER | Moderate (k-mer x linker_enrichment) | ~15bp | Accessible DNA between nucleosomes |
| TF_BOUND | Low (~0.007) | ~20bp | Transcription factor footprint |

### Topology

Transition constraints prevent biologically implausible state sequences:

```mermaid
stateDiagram-v2
    direction LR
    OPEN --> LINKER: λ_open
    LINKER --> OPEN: λ_linker
    LINKER --> NUC: λ_linker
    NUC --> LINKER: λ_nuc
    OPEN --> TF_BOUND: λ_open
    TF_BOUND --> OPEN: λ_tf

    note right of NUC
        λ_nuc = 147bp (fixed)
    end note
    note left of TF_BOUND
        λ_tf = 20bp
    end note
```

LINKER bridges the accessible and nucleosome regimes — there is no direct OPEN-NUC transition. TF_BOUND sits exclusively within accessible regions — no NUC-TF or LINKER-TF transitions. This prevents short nucleosome calls inside NDRs and keeps TF calls confined to accessible regions.

### Training

Trained at 130 high-confidence Abf1 binding sites (ChExMix score=1000) using fibers spanning ±500bp from motif center. All four lambda parameters are **fixed** (lam_nuc=147, lam_open=100, lam_linker=15, lam_tf=20); Baum-Welch learns emission parameters (open_enrichment, linker_enrichment, p_meth_nuc, p_meth_tf) and mixing probabilities (p_nuc_to_linker, p_open_to_tf).

Three QC variants were tested with different per-fiber m6A rate filters (qc_all: rate >= 0.05; qc_p10p90: rate in 10th-90th percentile; qc_p25p75: rate in 25th-75th percentile). Nucleosome segmentation is consistent across all three. TF segment counts vary across variants, but no formal statistical comparison was performed — the differences may reflect optimizer sensitivity rather than real signal.

### Genome-wide results

Applied trained parameters via Viterbi decoding to all 16 chromosomes (377k-936k fibers depending on QC variant). The composite figure below (qc_all variant, chrI-XI) shows:

![4-state composite qc_all](images/composite_4state_qc_all.png)

**Panel A — Abf1 raw m6A composite:** Two-lobed NDR flanking the motif center, consistent with 2-state results.

**Panel B — HMM state calls at Abf1 sites:** Fibers in random order. Clear NDR (green OPEN/LINKER) surrounding positioned nucleosomes (blue). The motif center shows mostly OPEN, not TF_BOUND — the model struggles to call TF footprints (see below).

**Panel C — Nucleosome protection autocorrelation:** First peak at **170bp** (nucleosome repeat length) with harmonics at 340bp, 510bp. Consistent across all QC variants and with 2-state results (~174bp).

**Panel D — Segment length distributions:** NUC median=128bp (mode near 147bp core), OPEN median=74bp, LINKER median=20bp, TF_BOUND median=52bp.

**Panels E-G — ERV46 locus (chrI:61,000-63,000):** Raw m6A and HMM states at a specific locus. Clear nucleosome array with positioned nucleosomes and accessible regions between them.

### TF detection: open problem

The main limitation of the 4-state model is unreliable TF_BOUND detection. NUC and TF_BOUND have nearly identical emissions (both low methylation); the only discriminating signal is dwell time (short vs long protected segments), which is weak. The mixing probability p_open_to_tf is sensitive to initialization and often gets stuck at its lower bound during Baum-Welch.

Potential directions:
- **Motif-informed transition priors** — boost p_open_to_tf at positions near known motif sites (FIMO)
- **Posterior decoding** — forward-backward posteriors may reveal TF signal where Viterbi won't commit
- **K-mer-aware TF emissions** — TF footprints protect specific adenines in motif sequences with distinctive k-mer contexts, which could help distinguish TF from nucleosome protection

## Test region

**chrIII:103250-104750** (1.5kb) — chosen for clear chromatin structure with parallel accessibility stripes indicating nucleosome positioning and TF binding. Both MATa and MATalpha strain data. 189 spanning fibers (104 Watson, 85 Crick). Expanded region (102000-106000) gives 996 partial-overlap fibers.

## Usage

```bash
# Setup
cd /home/davidm/src/fiberseq_hmm
source .venv/bin/activate

# Run tests (21 tests)
python -m pytest tests/ -v

# Run k-mer HMM on test region
python run_kmer_hmm.py

# Results saved to hmm_results_kmer.pkl
# Plotting: load pickle, iterate on visualization without re-running HMM
```

## Architecture

```
fiberseq_hmm/
  emissions.py    — Emission models (1-mer, 5-mer, 2/3/4-state)
  hmm.py          — Forward, backward, Viterbi, Baum-Welch (log-space, N-state generic core)
  transitions.py  — Distance-dependent transition matrices (2/3/4-state with topology)
  strand.py       — Watson A / Crick T position enumeration
  simulate.py     — Synthetic fiber generator for testing
  io.py           — Load fibers from parquet + FASTA with optional k-mer rates
run_abf1_train_4state_separate.py  — 4-state Baum-Welch training at Abf1 sites
run_predict_genome_4state.py       — Genome-wide 4-state Viterbi prediction
run_genome_analysis_4state.py      — Composite analysis: autocorrelation, segments, locus plots
plot_fiber_states.py               — Fiber heatmap visualization with FIMO strand matching
run_whole_chrom.py                 — 2-state whole-chromosome training + Viterbi decoding
run_predict_genome.py              — 2-state genome-wide prediction
tests/
  test_4state.py  — 4-state emissions, transitions, topology, roundtrip simulation
  test_strand.py  — Position enumeration and observation vectors
  test_hmm.py     — Forward/backward correctness, hand-computed values
  test_roundtrip.py — 2-state simulate -> Baum-Welch -> parameter recovery
```

## Dependencies

- numpy, scipy, biopython, pyarrow, pandas, matplotlib

## Next steps

1. **Improve TF detection** — motif-informed transition priors, posterior decoding, or k-mer-aware TF emissions (see [HANDOFF.md](HANDOFF.md) for details)
2. **TSS composite plot** — aggregate all TSSs genome-wide to show NDR + phased nucleosome array
3. **Formal QC variant comparison** — held-out log-likelihood or bootstrap to determine if fiber quality filtering meaningfully affects results
4. ~~**4-state model**~~ — done (OPEN/NUC/LINKER/TF_BOUND with topology constraints)
5. ~~**Whole-chromosome training**~~ — done (chrIII, 106k fibers, lambda=97.5bp)
6. ~~**Genome-wide prediction**~~ — done (2-state: 1.47M fibers; 4-state: 377k-936k fibers across QC variants)
7. ~~**Abf1 footprint validation**~~ — done (128 sites, 21k spanning fibers, clear NDR + flanking nucleosomes)
