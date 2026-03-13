#!/bin/bash
#SBATCH --job-name=fiberseq_hmm
#SBATCH --partition=common
#SBATCH --account=macalpinelab
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=results/slurm_%j.out
#SBATCH --error=results/slurm_%j.err

GENOME_DIR="/hpc/group/macalpinelab/macalpine_vm_backup/illumina_pipeline/genomes/yeast/yeast_UCSC-sacCer3_SGD-R64/fasta_files"
DATA_DIR="/cwork/dmm29/fiberseq_hmm/data"

cd /cwork/dmm29/fiberseq_hmm/fiberseq_hmm
source .venv/bin/activate

mkdir -p results

export PYTHONUNBUFFERED=1

python run_whole_chrom.py \
    --chrom chrIII \
    --fasta "${GENOME_DIR}/yeast_UCSC-sacCer3_SGD-R64.fasta" \
    --kmer-model "${DATA_DIR}/kmer_methylation_model.tsv" \
    --parquet-dir "${DATA_DIR}/chrIII_mata" \
    --parquet-dir "${DATA_DIR}/chrIII_matalpha" \
    --outdir results \
    --max-iter 30 \
    --train-subsample 2000 \
    --workers 16
