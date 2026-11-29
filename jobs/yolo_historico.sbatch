#!/usr/bin/env bash
#SBATCH --job-name=yolo_historico
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=lf.martinezg1@uniandes.edu.co
#SBATCH --output=jobs/logs/yolo_historico_%j.out
#SBATCH --error=jobs/logs/yolo_historico_%j.err

# Mismo YOLO (yolo11m, heavy_aug y warm_restart) con la particion historica del articulo
# (scripts/yolo_historico.py) y, al final, intervalos bootstrap de test (scripts/yolo_bootstrap.py).
# Antes: subir historico_iet.tar a ~/proyecto-FAC y descomprimirlo:  tar xf historico_iet.tar -C datasets
# Uso:  sbatch --test-only jobs/yolo_historico.sbatch   y luego   sbatch jobs/yolo_historico.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p jobs/logs
source fac_env311/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
PYTHONPATH=scripts python scripts/yolo_historico.py --datos datasets/historico_iet --salida resultados/yolo_historico \
    --epocas "${EPOCAS:-150}" --paciencia "${PACIENCIA:-20}" --device 0,1
python scripts/yolo_bootstrap.py --imagenes datasets/historico_iet/images/test \
    --labels datasets/historico_iet/labels/test --runs resultados/yolo_historico
tar -cf resultados/yolo_historico.tar --exclude='*.pt' resultados/yolo_historico && ls -lh resultados/yolo_historico.tar
