#!/bin/bash
# Submit genome-wide 4-state prediction for all three QC variants
# Each uses the same QC filters that were used during training

BASE=/cwork/dmm29/fiberseq_hmm
cd ${BASE}/fiberseq_hmm

COMMON="--fasta ${BASE}/data/yeast_UCSC-sacCer3_SGD-R64.fasta --kmer-model ${BASE}/data/kmer_methylation_model.tsv --parquet-dir ${BASE}/data/chrIII_mata --parquet-dir ${BASE}/data/chrIII_matalpha --workers 16 --min-fiber-length 1000"

# qc_all: rate >= 0.05
sbatch --job-name="pred4_all" \
       --output="predict_4state_qc_all_%j.out" \
       --error="predict_4state_qc_all_%j.err" \
       --time=12:00:00 --mem=64G --cpus-per-task=16 --partition=common \
       --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && export OMP_NUM_THREADS=16 && python -u run_predict_genome_4state.py ${COMMON} --params-pkl hmm_4state_abf1_qc_all.pkl --outdir results_4state_qc_all --m6a-rate-lo 0.05"
echo "Submitted: qc_all (rate >= 0.05)"

# qc_p10p90: rate 0.099-0.246 (from training QC)
sbatch --job-name="pred4_p1090" \
       --output="predict_4state_qc_p10p90_%j.out" \
       --error="predict_4state_qc_p10p90_%j.err" \
       --time=12:00:00 --mem=64G --cpus-per-task=16 --partition=common \
       --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && export OMP_NUM_THREADS=16 && python -u run_predict_genome_4state.py ${COMMON} --params-pkl hmm_4state_abf1_qc_p10p90.pkl --outdir results_4state_qc_p10p90 --m6a-rate-lo 0.099 --m6a-rate-hi 0.246"
echo "Submitted: qc_p10p90 (rate 0.099-0.246)"

# qc_p25p75: rate 0.125-0.194 (from training QC)
sbatch --job-name="pred4_p2575" \
       --output="predict_4state_qc_p25p75_%j.out" \
       --error="predict_4state_qc_p25p75_%j.err" \
       --time=12:00:00 --mem=64G --cpus-per-task=16 --partition=common \
       --wrap="cd ${BASE}/fiberseq_hmm && source .venv/bin/activate && export OMP_NUM_THREADS=16 && python -u run_predict_genome_4state.py ${COMMON} --params-pkl hmm_4state_abf1_qc_p25p75.pkl --outdir results_4state_qc_p25p75 --m6a-rate-lo 0.125 --m6a-rate-hi 0.194"
echo "Submitted: qc_p25p75 (rate 0.125-0.194)"
