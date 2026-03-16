#!/bin/bash
# Submit genome-wide composite analysis for all three QC variants

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm

PEAKS=${BASE}/data/15254_YEP/15254_chexmix_filtered_peaks.bed
FIMO=${BASE}/data/15254_YEP/15254_FIMO_Motifs

for VARIANT in qc_all qc_p10p90 qc_p25p75; do
    sbatch --job-name="analysis_${VARIANT}" \
           --output="analysis_${VARIANT}_%j.out" \
           --error="analysis_${VARIANT}_%j.err" \
           --time=2:00:00 \
           --mem=32G \
           --cpus-per-task=2 \
           --partition=common \
           --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && python -u run_genome_analysis_4state.py --train-pkl hmm_4state_abf1_${VARIANT}.pkl --results-dir results_4state_${VARIANT} --peaks-bed ${PEAKS} --fimo-path ${FIMO} --tag ${VARIANT}"
    echo "Submitted: ${VARIANT}"
done
