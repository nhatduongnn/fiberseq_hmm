# FiberSeq HMM: Single-Fiber Chromatin State Caller

A two-state Hidden Markov Model for segmenting single-fiber FiberSeq m6A data into **OPEN** (accessible) and **PROTECTED** (nucleosome/TF-bound) intervals.

## Rationale

FiberSeq uses m6A-Tracer to methylate accessible adenines on individual chromatin fibers. Each fiber is a single-molecule snapshot of chromatin accessibility. The raw output is a set of binary methylation calls at each adenine position — but these are noisy. An HMM integrates the methylation signal across neighboring positions and accounts for the underlying chromatin state, producing cleaner state calls than thresholding individual positions.

## Model

**States:** OPEN (0) and PROTECTED (1)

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

The two-state model cannot distinguish TF-bound from accessible linker -- both are called OPEN. The footprint dip at the motif center demonstrates that a three-state model (OPEN / NUCLEOSOME / TF-BOUND) is needed to properly resolve TF occupancy on individual fibers.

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
  emissions.py    — 1-mer and 5-mer emission models
  hmm.py          — Forward, backward, Viterbi, Baum-Welch (scipy-vectorized, log-space)
  transitions.py  — Fixed and distance-dependent transition matrices
  strand.py       — Watson A / Crick T position enumeration
  simulate.py     — Synthetic fiber generator for testing
  io.py           — Load fibers from parquet + FASTA with optional k-mer rates
run_whole_chrom.py  — Whole-chromosome Baum-Welch training + Viterbi decoding
run_predict_genome.py — Genome-wide Viterbi prediction using learned parameters
tests/
  test_strand.py  — Position enumeration and observation vectors
  test_hmm.py     — Forward/backward correctness, hand-computed values
  test_roundtrip.py — Simulate -> Baum-Welch -> parameter recovery
```

## Dependencies

- numpy, scipy, biopython, pyarrow, pandas, matplotlib

## Next steps

1. **Three-state model: OPEN / NUCLEOSOME / TF-BOUND** — The two-state model cannot distinguish TF footprints from accessible linker, since both are called OPEN. Adding a TF-BOUND state (short protected segments ~10-20bp flanked by accessible regions, with distinct emission parameters) would enable direct detection of TF occupancy on individual fibers. This is the key step toward [RoboCOP](https://academic.oup.com/nar/article/49/14/7925/6320408)-style multi-factor chromatin occupancy modeling on single molecules.
2. **TSS composite plot** — aggregate all TSSs genome-wide to show NDR + phased nucleosome array
3. ~~**Whole-chromosome training**~~ — done (chrIII, 106k fibers, lambda=97.5bp)
4. ~~**Genome-wide prediction**~~ — done (1.47M fibers, 16 chromosomes, ~65x coverage)
5. ~~**Abf1 footprint validation**~~ — done (128 sites, 21k spanning fibers, clear NDR + flanking nucleosomes)
