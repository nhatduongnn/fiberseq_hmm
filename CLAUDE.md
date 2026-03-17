# FiberSeq HMM

## DCC Cluster Access

- SSH with agent forwarding: `ssh -A dmm29@dcc-login.oit.duke.edu`
- Always use `dmm29@` username
- Never run compute on login nodes — always submit via `sbatch`
- Partition: `common`
- Typical resources: `--mem=8G --cpus-per-task=2 --time=4:00:00`

## DCC File Layout

```
/cwork/dmm29/fiberseq_hmm/
  fiberseq_hmm/                    # git repo checkout (working dir for scripts)
    .venv/                         # Python 3.12 venv (activate before running)
    fiberseq_hmm/                  # Python package
    run_*.py                       # Training/prediction scripts
    submit_*.sh / slurm_*.sh       # SLURM job scripts
    tests/
    results/

/cwork/dmm29/fiberseq_hmm/data/   # NOT in git — large files
  yeast_UCSC-sacCer3_SGD-R64.fasta
  kmer_methylation_model.tsv       # 5-mer methylation rates
  15254_YEP/                       # ChExMix Abf1 peak data
    15254_chexmix_filtered_peaks.bed  # Abf1 binding sites (score=1000 = high-confidence)
  chrIII_mata/                     # Parquet files (chrIII only, 7 files)
  chrIII_matalpha/                 # Parquet files (all 16 chromosomes, 6 files)
```

Paths in run scripts are relative to the inner `fiberseq_hmm/` dir. Data is at `../data/` from there. The kmer model is at `../data/kmer_methylation_model.tsv`.

## Syncing Code to DCC

Use git via GitLab (origin: `git@gitlab.oit.duke.edu:dmm29/fiberseq_hmm.git`):
```bash
# Local: push branch
git push -u origin <branch>

# DCC (with ssh -A for agent forwarding):
cd /cwork/dmm29/fiberseq_hmm/fiberseq_hmm
git fetch origin
git checkout <branch>
```

## SLURM Job Patterns

```bash
# Submit
sbatch submit_abf1_train_4state.sh

# Monitor
squeue -u dmm29
cat abf1_4state_<jobid>.out   # stdout (use python -u for unbuffered output)

# Cancel
scancel <jobid>
```

SLURM scripts must: `cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && python -u <script>.py`

## Training Data

- Abf1 sites: `15254_chexmix_filtered_peaks.bed` with `MIN_SCORE=1000` gives ~130 high-confidence sites
- Fibers: single-pass parquet loading scans each file once, matches reads to all sites
- Minimum quality: `MIN_QUAL=0.4` for m6A calls
- Flanking region: +/-200bp from motif center

## Model Architecture

States: OPEN (0), NUCLEOSOME (1), LINKER (2), TF_BOUND (3)

- OPEN: high methylation, long dwell — accessible chromatin
- NUCLEOSOME: low methylation, long dwell (lam_nuc=147bp, FIXED) — histone-wrapped
- LINKER: moderate methylation, short dwell — accessible DNA between nucleosomes or bridging NDR/NUC
- TF_BOUND: low methylation, short dwell — blocked by transcription factor

Topology: OPEN <-> LINKER <-> NUC (LINKER bridges between regimes), NUC -> LINKER -> NUC (nucleosome arrays), OPEN <-> TF <-> OPEN (TF footprints in accessible regions). No direct OPEN<->NUC or NUC<->TF transitions. This prevents short nucleosome calls inside NDRs.

## Running Tests

```bash
# Fast unit tests (~0.2s)
python -m pytest tests/test_4state.py -k "not roundtrip" -v

# Full suite including roundtrip simulation (~13min)
python -m pytest tests/test_4state.py -v
```
