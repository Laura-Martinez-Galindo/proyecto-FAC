#!/usr/bin/env python3
"""Aplica a un dataset el preprocesamiento del articulo IET (seccion 3.3): filtro de mediana + CLAHE.

Segun el articulo:
  1) mediana solo en los frames donde los pixeles casi negros (< 30) mas los casi blancos (> 225) superan el
     1 % del total (indicador de ruido sal y pimienta);
  2) CLAHE a todos los frames.
El articulo no publica el tamano del kernel de la mediana ni los parametros del CLAHE; aqui se usan
mediana 3x3 y CLAHE de OpenCV con clipLimit 2.0 y rejilla 8x8 (sus valores por defecto), aplicado a la
luminancia (canal L de Lab) para no alterar el color. Si los autores comparten su script, se reemplazan.

Mismas imagenes, nombres y etiquetas que la entrada. Escribe resumen.json con cuantos frames llevaron mediana.
Uso: python scripts/preprocesar_iet.py --entrada datasets/dataset_original --salida datasets/dataset_original_prep
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np


def preprocesar(img: np.ndarray, kernel: int, clip: float, rejilla: int, umbral: float) -> tuple[np.ndarray, bool]:
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    extremos = np.count_nonzero((gris < 30) | (gris > 225)) / gris.size
    con_mediana = bool(extremos > umbral)
    if con_mediana:
        img = cv2.medianBlur(img, kernel)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(rejilla, rejilla))
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        img = clahe.apply(img)
    return img, con_mediana


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default="datasets/dataset_original")
    ap.add_argument("--salida", default="datasets/dataset_original_prep")
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--rejilla", type=int, default=8)
    ap.add_argument("--umbral", type=float, default=0.01)
    a = ap.parse_args()
    ent, sal = Path(a.entrada), Path(a.salida)
    (sal / "images").mkdir(parents=True, exist_ok=True)
    if (ent / "labels").exists():
        shutil.copytree(ent / "labels", sal / "labels", dirs_exist_ok=True)
    for f in ("clases.yaml", "correspondencia.csv"):
        if (ent / f).exists():
            shutil.copy2(ent / f, sal / f)
    n = med = 0
    for p in sorted((ent / "images").iterdir()):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SystemExit(f"!! no se pudo leer {p}")
        out, m = preprocesar(img, a.kernel, a.clip, a.rejilla, a.umbral)
        cv2.imwrite(str(sal / "images" / p.name), out)
        n += 1; med += int(m)
    r = dict(imagenes=n, con_mediana=med, kernel=a.kernel, clip=a.clip, rejilla=a.rejilla, umbral=a.umbral)
    (sal / "resumen.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
