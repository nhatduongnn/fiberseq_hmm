#!/bin/bash
#SBATCH --job-name=abf1_4state
#SBATCH --output=abf1_4state_%j.out
#SBATCH --error=abf1_4state_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --partition=common

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm
source .venv/bin/activate
python -u run_abf1_train_4state.py
