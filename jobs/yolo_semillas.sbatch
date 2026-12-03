#!/usr/bin/env bash
#SBATCH --job-name=yolo_semillas
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-19%1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/yolo_semillas_%A_%a.out
#SBATCH --error=jobs/logs/yolo_semillas_%A_%a.err

# Variacion por reentrenamiento: las 5 versiones del dataset x 2 recetas con las semillas 1 y 2 (la semilla 0
# ya esta en resultados/yolo_datasets). Mismo split sin fuga y mismo YOLO (2 GPU, batch 64) que la semilla 0.
# Una corrida por tarea, de a una (limite de 2 GPU por usuario). Cada corrida queda en
#   resultados/yolo_semillas/s<semilla>/sin_fuga_93grupos/<receta>/<version>/metricas_test.csv
# Necesita dataset_conhud_grano y dataset_original_prep (los arma jobs/yolo_conhud.sbatch).
# Uso:  sbatch jobs/yolo_semillas.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
VERSIONES=(original sin_hud denoised conhud_grano original_prep)
RECETAS=(heavy_aug warm_restart)
i=${SLURM_ARRAY_TASK_ID:-0}
SEM=$(( 1 + i / 10 ))            # 0-9 -> semilla 1, 10-19 -> semilla 2
CFG=${RECETAS[$(( (i / 5) % 2 ))]}
DS=${VERSIONES[$(( i % 5 ))]}
echo "tarea $i: semilla $SEM, $CFG, $DS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/yolo_comparar_datasets.py --split config/splits/sin_fuga_93grupos.csv \
    --configs "$CFG" --datasets "$DS" --semilla "$SEM" --device 0,1 \
    --salida "resultados/yolo_semillas/s${SEM}"
