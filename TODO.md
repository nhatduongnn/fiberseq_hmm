# FiberSeq HMM — TODO

## Current state
- 2-state HMM (OPEN/PROTECTED) working with k-mer emissions + distance-dependent transitions
- Learned params: lambda=65bp, enrichment=6.26x, P(meth|PROT)=0.012
- 996 partial-overlap fibers on chrIII:102000-106000
- Results saved in `hmm_results_kmer.pkl`

## Next up

### 1. Abf1 footprint validation
- Find Abf1 binding sites on chrIII (motif scan or SGD ChIP annotations)
- Pull spanning fibers for each site, run Viterbi with learned params
- Align fibers to motif center, plot OPEN spans
- Expect: ~10-17bp protected notch flanked by highly accessible regions
- This is the key validation that the model resolves TF-scale features

### 2. TSS composite plot
- Get all chrIII TSS coordinates (SGD GFF)
- Orient by gene strand (flip minus-strand genes)
- Window: -500 to +500bp relative to TSS
- Run Viterbi on fibers overlapping each window (use learned params, no retraining)
- Stack all fibers from all TSSs, cluster, plot
- Expect: NDR at TSS, phased +1/+2/+3 nucleosomes downstream

### 3. Fix non-monotonic LL in Baum-Welch
- Lambda grid search on subsample causes LL to drift upward after iter 7
- Fix: evaluate lambda candidates on all fibers (feasible now with scipy), or use golden-section search
- Also: track best-LL parameters and return those instead of last iteration

### 4. Asymmetric lambda
- Currently same P(switch) for OPEN→PROT and PROT→OPEN
- Nucleosomes (~147bp) should have longer dwell than linkers (~30bp)
- Add lambda_open and lambda_prot as separate parameters

### 5. Short run cleanup
- 18% of OPEN runs are <5 positions — likely noise
- Options: post-filter, minimum run length prior, or increase lambda
- The Abf1 validation (#1) will inform whether short runs are real signal or noise

## Longer term

### 6. Three-state model (nucleosome / linker / TF-bound)
- Run length distributions show PROTECTED is mostly nucleosome-sized (median 112bp)
- Small spike at <20bp could be TF footprints, but not clearly bimodal
- Wait for Abf1 validation and TSS composite before adding complexity
- If TF footprints show up consistently, add third state with short dwell time

### 7. Whole-chromosome run
- Scale to all of chrIII, then full genome
- Will need performance work (parallelize per-fiber Viterbi, batch parquet loading)

