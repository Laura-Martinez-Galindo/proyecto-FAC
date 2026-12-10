#!/usr/bin/env bash
#SBATCH --job-name=empaquetar_limpieza
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/empaquetar_limpieza_%j.out
#SBATCH --error=jobs/logs/empaquetar_limpieza_%j.err
#
# Junta en un solo tar los recursos de la limpieza que necesita el pipeline integrado:
# pesos de ProPainter, los tres denoisers ganadores, configuraciones, listas de la fase 2,
# tabla de regimenes, logs de ProPainter, entorno y una lista SHA-256 de las mascaras HUD.
# No copia frames, videos, mascaras ni imagenes. El tar es privado: no se sube a ningun repo.
#
# Uso, desde la raiz del repo en el nodo de login:
#   bash jobs/enviar.sh jobs/empaquetar_recursos_limpieza.sbatch
# Resultado: entregas/recursos_limpieza.tar y entregas/recursos_limpieza.tar.sha256
set -uo pipefail
RAIZ="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$RAIZ"
mkdir -p jobs/logs entregas
DEST="entregas/recursos_limpieza"
rm -rf "$DEST" && mkdir -p "$DEST/info"
FALTANTES="$DEST/info/faltantes.txt"; : > "$FALTANTES"

copiar () {  # copiar <ruta relativa al repo>
  if [ -e "$1" ]; then mkdir -p "$DEST/$(dirname "$1")" && cp -a "$1" "$DEST/$1"
  else echo "$1" >> "$FALTANTES"; fi
}

echo "== ProPainter"
for w in raft-things.pth recurrent_flow_completion.pth ProPainter.pth; do copiar "ProPainter/weights/$w"; done
{ echo "commit: $(git -C ProPainter rev-parse HEAD 2>/dev/null)"
  echo "remoto: $(git -C ProPainter remote get-url origin 2>/dev/null)"
  echo "cambios locales:"; git -C ProPainter status --short 2>/dev/null; } > "$DEST/info/propainter_revision.txt"

echo "== Denoisers ganadores (segun config/denoising/ganadores.json)"
./fac_env311/bin/python - "$DEST/info/denoisers.txt" <<'EOF' > /tmp/ganadores_$$.txt
import json, sys
g = json.load(open("config/denoising/ganadores.json"))
with open(sys.argv[1], "w") as f:
    for reg, v in g.items():
        f.write(f"{reg}\t{v['metodo']}\t{v['entrenamiento']}\t{v['experimento']}\n")
        print(f"cache/denoising/{reg}/{v['entrenamiento']}")
EOF
while read -r d; do
  copiar "$d/modelo.pt"; copiar "$d/configuracion.json"
done < /tmp/ganadores_$$.txt
rm -f /tmp/ganadores_$$.txt

echo "== Configuraciones, regimenes y listas"
copiar config/videos.json
copiar config/videos.lock
for f in config/denoising/*.json config/denoising/*.tsv; do copiar "$f"; done
copiar resultados/denoising/listas_fase2
REG=$(find datasets -maxdepth 3 -name regimenes_dataset.csv 2>/dev/null | head -1)
if [ -n "$REG" ]; then copiar "$REG"; else echo "regimenes_dataset.csv" >> "$FALTANTES"; fi

echo "== Logs y jobs de ProPainter"
mkdir -p "$DEST/info/logs_hud"
ls -t jobs/logs/*hud* 2>/dev/null | head -20 | while read -r f; do cp -a "$f" "$DEST/info/logs_hud/"; done
for f in jobs/*hud*.sbatch scripts/limpiar_hud.py; do [ -e "$f" ] && copiar "$f"; done

echo "== Mascaras HUD: solo lista SHA-256, sin imagenes"
for v in videos/*/; do
  m="${v}mascaras_hud"
  [ -d "$m" ] || continue
  n=$(basename "$v")
  find "$m" -name '*.png' -print0 | sort -z | xargs -0 -r sha256sum > "$DEST/info/mascaras_${n}.sha256"
  echo "$n: $(wc -l < "$DEST/info/mascaras_${n}.sha256") mascaras" >> "$DEST/info/mascaras_resumen.txt"
done

echo "== Entorno"
{ echo "proyecto-FAC: $(git rev-parse HEAD)"
  echo "fecha: $(date --iso-8601=seconds)"
  echo "nodo: $(hostname)"
  ffmpeg -version 2>/dev/null | head -1
  ./fac_env311/bin/python -c "import sys,torch,torchvision;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda);print('torchvision',torchvision.__version__)" 2>&1
} > "$DEST/info/entorno.txt"
./fac_env311/bin/python -m pip freeze > "$DEST/info/pip_freeze_fac_env311.txt" 2>/dev/null

echo "== Hashes y tar"
( cd "$DEST" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
tar -cf entregas/recursos_limpieza.tar -C entregas recursos_limpieza
sha256sum entregas/recursos_limpieza.tar > entregas/recursos_limpieza.tar.sha256
du -h entregas/recursos_limpieza.tar
echo "Faltantes:"; cat "$FALTANTES"
echo "LISTO"
