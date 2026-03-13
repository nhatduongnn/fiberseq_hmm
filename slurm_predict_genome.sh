#!/bin/bash
#SBATCH --job-name=fiberseq_predict
#SBATCH --partition=common
#SBATCH --account=macalpinelab
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=results/slurm_predict_%j.out
#SBATCH --error=results/slurm_predict_%j.err

GENOME_DIR="/hpc/group/macalpinelab/macalpine_vm_backup/illumina_pipeline/genomes/yeast/yeast_UCSC-sacCer3_SGD-R64/fasta_files"
DATA_DIR="/cwork/dmm29/fiberseq_hmm/data"

cd /cwork/dmm29/fiberseq_hmm/fiberseq_hmm

export PATH=$HOME/.local/bin:$PATH
source .venv/bin/activate
export PYTHONUNBUFFERED=1

mkdir -p results

python run_predict_genome.py \
    --fasta "${GENOME_DIR}/yeast_UCSC-sacCer3_SGD-R64.fasta" \
    --kmer-model "${DATA_DIR}/kmer_methylation_model.tsv" \
    --parquet-dir "${DATA_DIR}/chrIII_matalpha" \
    --outdir results \
    --workers 32
