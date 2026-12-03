#!/usr/bin/env bash
#SBATCH --job-name=yolo_articulo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5%2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/yolo_articulo_%A_%a.out
#SBATCH --error=jobs/logs/yolo_articulo_%A_%a.err

# Replica exacta de la ablacion del articulo IET (Tabla 6): 3 datasets x 2 configuraciones, una GPU cada una
# maximo 2 a la vez (limite de Hypatia: 2 GPU por usuario). batch 32 con acumulacion a 64 (nbs=64) porque
# 64 no cabe en una RTX 6000 de 24 GB. 8 workers con 60G de RAM (con 32G se colgaba).
# Antes, en ~/proyecto-FAC:
#   mkdir -p datasets/articulo && cd datasets/articulo
#   for z in ~/Dataset_Balanceado.zip ~/Dataset_Balanceado_nopre.zip ~/Dataset_Balanceado_Preproc.zip; do python -m zipfile -e "$z" .; done
#   cd ~/proyecto-FAC && sbatch jobs/yolo_articulo.sbatch

# Variante sin el cuarto vuelo (misma particion, solo imagenes de los 3 videos: 935/75/48):
#   EXTRA=--sin-cuarto-vuelo sbatch --array=0-5%2 --job-name=yolo_sin4 jobs/yolo_articulo.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
DS=(balanceado balanceado nopre nopre preproc preproc)
CF=(heavy_aug warm_restart heavy_aug warm_restart heavy_aug warm_restart)
i=${SLURM_ARRAY_TASK_ID:-0}
PYTHONPATH=scripts python scripts/yolo_articulo.py --dataset "${DS[$i]}" --config "${CF[$i]}" --device 0 --workers 8 ${EXTRA:-}
