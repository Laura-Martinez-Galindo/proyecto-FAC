#!/usr/bin/env python3
"""Reentrena un modelo de ruido ya elegido con los frames sin HUD + mediana + CLAHE (FAC_PREPROC=iet).

Usa EXACTAMENTE los mismos argumentos de entrenamiento guardados en el checkpoint original (metodo, pasos,
parche, lr, semilla, parada temprana...); solo cambia la carpeta de salida y la entrada preprocesada.
Uso: FAC_PREPROC=iet python scripts/reentrenar_con_prep.py \\
        --base cache/denoising/HDEO_HAZE/cvfsid_f2/modelo.pt --salida cache/denoising_prep/HDEO_HAZE/cvfsid_f2
"""
import argparse, os, sys
from argparse import Namespace
from pathlib import Path

if os.environ.get("FAC_PREPROC") != "iet":
    sys.exit("Falta FAC_PREPROC=iet (si no, se reentrenaria sin el preprocesamiento).")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import denoising  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--salida", required=True)
a = ap.parse_args()
ck = torch.load(a.base, map_location="cpu", weights_only=False)
args = Namespace(**ck["args"])
args.salida = a.salida
args.workers = int(os.environ.get("SLURM_CPUS_PER_TASK", getattr(args, "workers", 4)))
print("reentrenando", ck["metodo"], "con", {k: v for k, v in vars(args).items() if k in
      ("pasos", "parche", "batch", "lr", "semilla", "parada_temprana", "lista")}, flush=True)
denoising.cmd_entrenar(args)
