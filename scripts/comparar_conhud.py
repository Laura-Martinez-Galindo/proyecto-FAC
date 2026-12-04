#!/usr/bin/env python3
"""Recortes lado a lado para revisar a ojo que le pasa a la limpieza cuando la imagen conserva el HUD.

Por imagen de test con maquinaria: dos recortes a resolucion completa, uno en el centro (reticula del HUD)
y otro alrededor de la caja de maquinaria mas grande, con 4 columnas:
    original (con HUD) | limpia con HUD (conhud_grano) | sin HUD | sin HUD + limpieza (denoised)
USO PRIVADO: los recortes pueden mostrar HUD; quedan en resultados/_privado (los .jpg no se suben al repo).
Uso: python scripts/comparar_conhud.py --n 8
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="config/splits/sin_fuga_93grupos.csv")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--salida", default="resultados/_privado/conhud_vs")
a = ap.parse_args()
V = ["original", "conhud_grano", "sin_hud", "denoised"]
test = [r["imagen"] for r in csv.DictReader(open(a.split, encoding="utf-8-sig")) if r["split"].strip().lower() == "test"]
sal = Path(a.salida); sal.mkdir(parents=True, exist_ok=True)
hechas = 0
for im in sorted(test):
    lab = Path("datasets/dataset_original/labels") / (Path(im).stem + ".txt")
    filas = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
    maq = [list(map(float, f[1:5])) for f in filas if f[0] == "4"]
    if not maq:
        continue
    ims = [cv2.imread(str(Path(f"datasets/dataset_{v}/images") / im)) for v in V]
    if any(x is None for x in ims):
        continue
    h, w = ims[0].shape[:2]
    cw, ch = w // 4, h // 4
    xc, yc, bw, bh = max(maq, key=lambda b: b[2] * b[3])
    centros = [(w // 2, h // 2), (int(xc * w), int(yc * h))]
    filas_img = []
    for cx, cy in centros:
        x0 = int(np.clip(cx - cw // 2, 0, w - cw)); y0 = int(np.clip(cy - ch // 2, 0, h - ch))
        rec = [x[y0:y0 + ch, x0:x0 + cw] for x in ims]
        filas_img.append(np.concatenate([np.pad(r, ((4, 4), (4, 4), (0, 0)), constant_values=255) for r in rec], 1))
    out = np.concatenate(filas_img, 0)
    out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)  # ampliado para ver el grano
    cv2.imwrite(str(sal / (Path(im).stem + ".jpg")), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    hechas += 1
    if hechas >= a.n:
        break
print(f"{hechas} comparaciones en {sal} (columnas: {' | '.join(V)}; fila 1 centro, fila 2 maquinaria)")
