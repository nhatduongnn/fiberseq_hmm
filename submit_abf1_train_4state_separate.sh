#!/bin/bash
#SBATCH --job-name=abf1_4sS
#SBATCH --output=abf1_4state_separate_%j.out
#SBATCH --error=abf1_4state_separate_%j.err
#SBATCH --time=8:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=common

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm
source .venv/bin/activate
python -u run_abf1_train_4state_separate.py
