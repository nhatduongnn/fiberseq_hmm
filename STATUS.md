# FiberSeq HMM — Implementation Status

## What's done

### Package structure (`fiberseq_hmm/`)
All core modules implemented:
- `strand.py` — Watson A / Crick T position enumeration, observation vector construction
- `emissions.py` — 1-mer emission model (2 params: p_meth_open, p_meth_protected)
- `transitions.py` — Fixed 2x2 transition matrix + initial state probs
- `hmm.py` — Forward, backward, forward-backward, Viterbi, Baum-Welch (all log-space)
- `simulate.py` — Synthetic fiber generator
- `io.py` — Load fibers from parquet + FASTA, output BED intervals

### Tests (`tests/`)
All 21 tests pass:
- `test_strand.py` (9 tests) — Position enumeration, observation vectors, distances
- `test_hmm.py` (10 tests) — Forward/backward shapes, hand-computed values, posteriors sum to 1, Viterbi paths, log-likelihood consistency
- `test_roundtrip.py` (2 tests) — Simulate 500 fibers → Baum-Welch → recover parameters within 10%

### Baseline visualization
- Generated accessibility plot for chrIII:103250-104750 with 1250bp flanks
- Saved to `images/accessibility_103250_104750.png`
- Shows nice nucleosome/linker/TF parallel stripe pattern

### Step 4 script
- `run_test_region.py` — Written but not yet run
- Loads fibers, runs Baum-Welch to learn params, Viterbi on each fiber, plots raw methylation vs HMM state calls side by side

## What's left

1. **Install missing deps** — need `pandas` and `matplotlib` in this venv (activate venv first, then `uv pip install pandas matplotlib`)
2. **Run `run_test_region.py`** — will produce `images/hmm_states_103250_104750.png`
3. **Visual comparison** — compare HMM state calls to baseline accessibility plot
4. **Iterate** — tune parameters or add distance-dependent transitions if needed

## Venv note
The `.venv` here is Python 3.14. When installing packages, activate it first so `uv pip` targets the correct environment:
```bash
cd /home/davidm/src/fiberseq_hmm
source .venv/bin/activate
uv pip install pandas matplotlib
```

## Test region
- **chrIII:103250-104750** (1.5kb) — chosen for clear chromatin structure (parallel accessibility stripes = nucleosome positioning + TF binding)
- Both MATa and MATalpha strain data from `../fiber/methylation_files/chrIII_mata/` and `chrIII_matalpha/`
- 189 spanning fibers (104 Watson, 85 Crick)
