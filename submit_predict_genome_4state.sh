#!/bin/bash
# Submit genome-wide 4-state prediction for all three QC variants

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm

for VARIANT in qc_all qc_p10p90 qc_p25p75; do
    sbatch --job-name="pred4_${VARIANT}" \
           --output="predict_4state_${VARIANT}_%j.out" \
           --error="predict_4state_${VARIANT}_%j.err" \
           --time=12:00:00 \
           --mem=64G \
           --cpus-per-task=16 \
           --partition=common \
           --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && export OMP_NUM_THREADS=16 && export OPENBLAS_NUM_THREADS=16 && python -u run_predict_genome_4state.py --fasta ${BASE}/data/yeast_UCSC-sacCer3_SGD-R64.fasta --kmer-model ${BASE}/data/kmer_methylation_model.tsv --parquet-dir ${BASE}/data/chrIII_mata --parquet-dir ${BASE}/data/chrIII_matalpha --params-pkl hmm_4state_abf1_${VARIANT}.pkl --outdir results_4state_${VARIANT} --workers 16"
    echo "Submitted: ${VARIANT}"
done
