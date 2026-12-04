#!/usr/bin/env bash
#SBATCH --job-name=yolo_prep_combos
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/yolo_prep_combos_%j.out
#SBATCH --error=jobs/logs/yolo_prep_combos_%j.err

# Combina la limpieza de este trabajo con el preprocesamiento del articulo (mediana + CLAHE), sin reentrenar
# los modelos de ruido (el preprocesamiento va DESPUES de quitar el HUD):
#   sin_hud_prep   = sin HUD + mediana + CLAHE              (en vez de nuestra limpieza de ruido)
#   denoised_prep  = sin HUD + limpieza + mediana + CLAHE   (despues de nuestra limpieza)
#   conhud_grano_prep = con HUD + limpieza + mediana + CLAHE (control: sin quitar el HUD)
# Mismo split sin fuga y mismo YOLO que las otras 5 versiones (esas solo se reevaluan), y bootstrap pareado.
# Uso:  sbatch jobs/yolo_prep_combos.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
for v in sin_hud denoised conhud_grano; do
  [ -f "datasets/dataset_${v}_prep/resumen.json" ] || python scripts/preprocesar_iet.py \
      --entrada "datasets/dataset_${v}" --salida "datasets/dataset_${v}_prep"
  cat "datasets/dataset_${v}_prep/resumen.json"; echo
done
python scripts/yolo_comparar_datasets.py --split config/splits/sin_fuga_93grupos.csv --configs heavy_aug warm_restart \
    --datasets original sin_hud denoised conhud_grano original_prep sin_hud_prep denoised_prep conhud_grano_prep --device 0,1
python scripts/yolo_bootstrap_pareado.py --split config/splits/sin_fuga_93grupos.csv \
    --runs resultados/yolo_datasets/sin_fuga_93grupos --labels datasets/dataset_original/labels
grep todas resultados/yolo_datasets/sin_fuga_93grupos/resumen.csv
