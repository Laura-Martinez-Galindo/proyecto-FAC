#!/usr/bin/env bash
#SBATCH --job-name=yolo_conhud
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/yolo_conhud_%j.out
#SBATCH --error=jobs/logs/yolo_conhud_%j.err

# Cuarta version del dataset para la comparacion de YOLO: imagenes ORIGINALES (con HUD) limpiadas con el
# ganador de grano de cada regimen (F2F, CVF-SID, PUCA), sin quitar el HUD. Todo en un solo trabajo:
#   1) aplica los 3 modelos ya entrenados a dataset_original (no reentrena; se salta lo que ya exista)
#   2) arma datasets/dataset_conhud_grano (mismos nombres, etiquetas y split)
#   2b) arma datasets/dataset_original_prep: originales con el preprocesamiento del articulo (mediana + CLAHE)
#   3) entrena y evalua YOLO (heavy_aug y warm_restart) con el mismo split sin fuga. original, sin_hud y
#      denoised ya tienen best.pt: solo se vuelven a evaluar, para que resumen.csv quede con las 5 versiones.
#   4) bootstrap pareado (diferencias entre versiones con intervalos del 95 %) y un .tar sin pesos
# Uso:  sbatch jobs/yolo_conhud.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
module load cuda/12.1 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv
L=resultados/denoising/listas_fase2

echo "== 1) limpieza de las imagenes con HUD  $(date '+%F %T')"
#           regimen        experimento ycolor
for linea in "HDEO_DDE_HAZE f2f_f2 1" "HDEO_HAZE cvfsid_f2 0" "HDEO_DDE puca_f2 0"; do
  read -r F E Y <<< "$linea"
  C="cache/denoising/${F}/${E}"
  [ -f "${C}/modelo.pt" ] || { echo "!! falta ${C}/modelo.pt"; exit 1; }
  if [ -n "$(ls -A "${C}/salidas_con_hud" 2>/dev/null || true)" ]; then
    echo "${E}: salidas_con_hud ya existe, se reutiliza"
  else
    python scripts/denoising.py inferir --checkpoint "${C}/modelo.pt" --lista "${L}/${F}_evaluacion.csv" \
        --entrada datasets/dataset_original/images --salida "${C}/salidas_con_hud" --vecinos original
  fi
  if [ "$Y" = "1" ] && [ -z "$(ls -A "${C}_ycolor/salidas_con_hud" 2>/dev/null || true)" ]; then
    python scripts/color_original.py --entrada datasets/dataset_original/images --base "${C}/salidas_con_hud" \
        --salida "${C}_ycolor/salidas_con_hud"
  fi
done

echo "== 2) dataset_conhud_grano  $(date '+%F %T')"
python scripts/construir_dataset_denoised.py --sin-hud datasets/dataset_original --carpeta-salidas salidas_con_hud \
    --salida datasets/dataset_conhud_grano --forzar
echo "dataset_conhud_grano: $(ls datasets/dataset_conhud_grano/images | wc -l) imagenes," \
     "faltantes: $(($(wc -l < datasets/dataset_conhud_grano/faltantes.csv) - 1))"

echo "== 2b) dataset_original_prep (mediana + CLAHE del articulo IET)  $(date '+%F %T')"
[ -f datasets/dataset_original_prep/resumen.json ] || python scripts/preprocesar_iet.py \
    --entrada datasets/dataset_original --salida datasets/dataset_original_prep
cat datasets/dataset_original_prep/resumen.json

echo "== 3) YOLO sobre las 5 versiones  $(date '+%F %T')"
python scripts/yolo_comparar_datasets.py --split config/splits/sin_fuga_93grupos.csv \
    --configs heavy_aug warm_restart --datasets original sin_hud denoised conhud_grano original_prep --device 0,1
grep todas resultados/yolo_datasets/sin_fuga_93grupos/resumen.csv

echo "== 4) bootstrap pareado con las 5 versiones  $(date '+%F %T')"
python scripts/yolo_bootstrap_pareado.py --split config/splits/sin_fuga_93grupos.csv \
    --runs resultados/yolo_datasets/sin_fuga_93grupos --labels datasets/dataset_original/labels
S=resultados/yolo_datasets/sin_fuga_93grupos
tar -cf "${S}.tar" --exclude='*.pt' "${S}" && ls -lh "${S}.tar"
