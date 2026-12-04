#!/usr/bin/env bash
#SBATCH --job-name=dn_reentrenar_prep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/dn_reentrenar_prep_%j.out
#SBATCH --error=jobs/logs/dn_reentrenar_prep_%j.err

# Ablacion del orden: sin HUD -> mediana + CLAHE -> limpieza de ruido (version prep_denoised).
# Como el preprocesamiento cambia como se ve el ruido, los 3 modelos ganadores (F2F, CVF-SID, PUCA) se
# REENTRENAN con los mismos argumentos de su checkpoint pero con frames sin HUD + mediana + CLAHE
# (FAC_PREPROC=iet en scripts/fac_denoise/datos.py), y luego se aplican a dataset_sin_hud_prep.
#   1) reentrena los 3 modelos (dos a la vez, uno por GPU)            -> cache/denoising_prep/<regimen>/<exp>
#   2) limpia dataset_sin_hud_prep con cada modelo de su regimen
#   3) arma datasets/dataset_prep_denoised (mismos nombres, etiquetas y split)
#   4) YOLO (heavy_aug y warm_restart) y bootstrap pareado con todas las versiones
# Necesita dataset_sin_hud_prep (lo arma jobs/yolo_prep_combos.sbatch). Se puede relanzar: salta lo hecho.
# Uso:  sbatch jobs/denoising_reentrenar_prep.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
module load cuda/12.1 2>/dev/null || true
export FAC_PREPROC=iet
[ -f datasets/dataset_sin_hud_prep/resumen.json ] || { echo "!! falta dataset_sin_hud_prep (jobs/yolo_prep_combos.sbatch)"; exit 1; }
L=resultados/denoising/listas_fase2
export SLURM_CPUS_PER_TASK=8   # dos entrenamientos a la vez: 8 CPUs cada uno

entrenar() {  # $1 regimen  $2 experimento  $3 gpu
  local S="cache/denoising_prep/$1/$2"
  if [ -f "${S}/modelo.pt" ]; then echo "$2: ya reentrenado"; return 0; fi
  mkdir -p "$S"
  CUDA_VISIBLE_DEVICES=$3 python scripts/reentrenar_con_prep.py --base "cache/denoising/$1/$2/modelo.pt" \
      --salida "$S" > "jobs/logs/dn_reentrenar_prep_${SLURM_JOB_ID:-0}_$2.log" 2>&1
}
echo "== 1) reentrenamiento  $(date '+%F %T')"
entrenar HDEO_DDE_HAZE f2f_f2 0 & P1=$!
entrenar HDEO_HAZE cvfsid_f2 1 & P2=$!
wait $P1; wait $P2
entrenar HDEO_DDE puca_f2 0
for e in f2f_f2 cvfsid_f2 puca_f2; do tail -n 2 jobs/logs/dn_reentrenar_prep_${SLURM_JOB_ID:-0}_${e}.log 2>/dev/null || true; done

echo "== 2) limpieza de dataset_sin_hud_prep  $(date '+%F %T')"
for linea in "HDEO_DDE_HAZE f2f_f2 1" "HDEO_HAZE cvfsid_f2 0" "HDEO_DDE puca_f2 0"; do
  read -r F E Y <<< "$linea"
  C="cache/denoising_prep/${F}/${E}"
  [ -f "${C}/modelo.pt" ] || { echo "!! falta ${C}/modelo.pt"; exit 1; }
  python scripts/denoising.py inferir --checkpoint "${C}/modelo.pt" --lista "${L}/${F}_evaluacion.csv" \
      --entrada datasets/dataset_sin_hud_prep/images --salida "${C}/salidas"
  if [ "$Y" = "1" ]; then
    python scripts/color_original.py --entrada datasets/dataset_sin_hud_prep/images --base "${C}/salidas" \
        --salida "${C}_ycolor/salidas"
  fi
done

echo "== 3) dataset_prep_denoised  $(date '+%F %T')"
python scripts/construir_dataset_denoised.py --sin-hud datasets/dataset_sin_hud_prep --cache cache/denoising_prep \
    --salida datasets/dataset_prep_denoised --forzar
echo "dataset_prep_denoised: $(ls datasets/dataset_prep_denoised/images | wc -l) imagenes," \
     "faltantes: $(($(wc -l < datasets/dataset_prep_denoised/faltantes.csv) - 1))"

echo "== 4) YOLO y bootstrap  $(date '+%F %T')"
unset FAC_PREPROC
python scripts/yolo_comparar_datasets.py --split config/splits/sin_fuga_93grupos.csv --configs heavy_aug warm_restart \
    --datasets original sin_hud denoised conhud_grano original_prep sin_hud_prep denoised_prep conhud_grano_prep prep_denoised \
    --device 0,1
python scripts/yolo_bootstrap_pareado.py --split config/splits/sin_fuga_93grupos.csv \
    --runs resultados/yolo_datasets/sin_fuga_93grupos --labels datasets/dataset_original/labels
grep todas resultados/yolo_datasets/sin_fuga_93grupos/resumen.csv
