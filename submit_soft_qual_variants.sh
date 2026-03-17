#!/bin/bash
# Submit soft quality score variants in parallel

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm

for VARIANT in qc_all qc_p10p90 qc_p25p75; do
    sbatch --job-name="abf1_${VARIANT}_soft" \
           --output="abf1_${VARIANT}_soft_%j.out" \
           --error="abf1_${VARIANT}_soft_%j.err" \
           --time=8:00:00 \
           --mem=32G \
           --cpus-per-task=8 \
           --partition=common \
           --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && export OMP_NUM_THREADS=8 && export OPENBLAS_NUM_THREADS=8 && python -u run_abf1_train_4state_separate.py --variant ${VARIANT} --soft-qual"
    echo "Submitted variant: ${VARIANT} --soft-qual"
done
