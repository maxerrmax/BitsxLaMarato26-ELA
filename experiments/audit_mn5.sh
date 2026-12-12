#!/bin/bash
#SBATCH -A nct_404
#SBATCH -p gpp
#SBATCH -q gp_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
module load intel mkl python/3.12.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
umask 077
case "$1" in
  veu) python3 -m experiments.audit_voice_q3 dsp --jobs "$SLURM_CPUS_PER_TASK" ;;
  durada) python3 -m experiments.audit_voice_q3 durada ;;
  final)
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
    python3 -m src.train_final --avaluacio-final --models-out data_proc/models/audit_1212/final_models.joblib --n-jobs 8 ;;
  pont|mort|bulbar) python3 -m experiments.audit_proact "$1" ;;
  *) exit 2 ;;
esac
