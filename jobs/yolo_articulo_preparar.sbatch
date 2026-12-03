#!/usr/bin/env bash
#SBATCH --job-name=yolo_art_prep
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/yolo_articulo_prep_%j.out
#SBATCH --error=jobs/logs/yolo_articulo_prep_%j.err

# Descomprime los 3 datasets del articulo en un nodo de calculo (no en el login) y verifica los conteos.
# Si una carpeta quedo a medias, la borra y la vuelve a descomprimir. Si algo no cuadra, falla y no
# arranca el entrenamiento.
# Uso (en ~/proyecto-FAC):
#   sbatch --dependency=afterok:$(sbatch --parsable jobs/yolo_articulo_preparar.sbatch) jobs/yolo_articulo.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs datasets/articulo
declare -A TRAIN=([Dataset_Balanceado]=1351 [Dataset_Balanceado_nopre]=4994 [Dataset_Balanceado_Preproc]=5008)
for d in Dataset_Balanceado Dataset_Balanceado_nopre Dataset_Balanceado_Preproc; do
  dest=datasets/articulo/$d
  ok=1
  for p in train val test; do
    want=175; [ "$p" = train ] && want=${TRAIN[$d]}
    for s in images labels; do
      n=$(ls "$dest/$p/$s" 2>/dev/null | wc -l)
      [ "$n" -eq "$want" ] || ok=0
    done
  done
  if [ $ok -eq 1 ]; then echo "$d ya estaba completo"; continue; fi
  echo "$d incompleto o ausente: descomprimiendo de nuevo"
  rm -rf "$dest"
  python3 -m zipfile -e "$HOME/$d.zip" datasets/articulo
  for p in train val test; do
    want=175; [ "$p" = train ] && want=${TRAIN[$d]}
    for s in images labels; do
      n=$(ls "$dest/$p/$s" | wc -l)
      echo "$d $p/$s: $n (esperado $want)"
      [ "$n" -eq "$want" ] || { echo "ERROR: conteo distinto en $d $p/$s"; exit 1; }
    done
  done
done
du -sh datasets/articulo
echo "Listo"
