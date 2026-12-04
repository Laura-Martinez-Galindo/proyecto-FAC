#!/usr/bin/env python3
"""Diferencias pareadas entre versiones del dataset (sin_hud - original, denoised - sin_hud, conhud_grano, original_prep...), con las MISMAS
imagenes remuestreadas en cada repeticion del bootstrap. Si el intervalo del 95 % no contiene 0, la
diferencia no se explica solo por que imagenes quedaron en test.
Uso: python scripts/yolo_bootstrap_pareado.py --split config/splits/sin_fuga_93grupos.csv \
        --runs resultados/yolo_datasets/sin_fuga_93grupos --labels dataset_original/labels
"""
import argparse, csv
from pathlib import Path
import numpy as np
from yolo_bootstrap import cargar, metricas

ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--runs", required=True)
ap.add_argument("--labels", required=True); ap.add_argument("--n", type=int, default=1000)
a = ap.parse_args()
nombres = ["vehicle", "building", "road", "river", "maquinaria"]
test = [Path(r["imagen"]).stem for r in csv.DictReader(open(a.split, encoding="utf-8-sig")) if r["split"].strip().lower() == "test"]
sizes = {im: ((1920, 1080) if im.startswith("video1") else (1280, 720)) for im in test}
filas = []
for cfg in ["heavy_aug", "warm_restart"]:
    hay = [ds for ds in ["original", "sin_hud", "denoised", "conhud_grano", "original_prep", "denoised_prep", "sin_hud_prep", "conhud_grano_prep", "prep_denoised"]
           if (Path(a.runs) / cfg / ds / "test" / "predictions.json").exists()]
    st = {ds: cargar(Path(a.runs) / cfg / ds / "test" / "predictions.json", test, Path(a.labels), sizes) for ds in hay}
    rng = np.random.default_rng(1)
    idxs = [rng.integers(0, len(test), len(test)) for _ in range(a.n)]
    pares = [("sin_hud", "original"), ("denoised", "sin_hud"), ("denoised", "original"),
             ("conhud_grano", "original"),     # limpieza de ruido sin quitar el HUD
             ("denoised", "conhud_grano"),     # quitar el HUD sobre imagenes ya limpias
             ("original_prep", "original"),    # preprocesamiento del articulo (mediana + CLAHE)
             ("denoised", "original_prep"),    # nuestra limpieza frente a la del articulo
             ("denoised_prep", "denoised"),    # mediana + CLAHE despues de nuestra limpieza
             ("sin_hud_prep", "sin_hud"),      # mediana + CLAHE sin nuestra limpieza de ruido
             ("denoised_prep", "original_prep"),
             ("conhud_grano_prep", "conhud_grano"),  # mediana + CLAHE sobre la version limpia con HUD
             ("prep_denoised", "denoised"),          # mediana + CLAHE ANTES de la limpieza (modelos reentrenados)
             ("prep_denoised", "denoised_prep"),     # antes frente a despues de la limpieza
             ("prep_denoised", "sin_hud_prep")]      # con y sin limpieza, ambas con mediana + CLAHE
    for a_, b_ in [(x, y) for x, y in pares if x in st and y in st]:
        pa, pb = metricas(st[a_], range(len(test)), 5), metricas(st[b_], range(len(test)), 5)
        ba = [metricas(st[a_], i, 5) for i in idxs]; bb = [metricas(st[b_], i, 5) for i in idxs]
        for c in ["todas"] + list(range(5)):
            for j, m in enumerate(["precision", "recall", "map50", "map50_95"]):
                d = np.array([x[c][j] - y[c][j] for x, y in zip(ba, bb) if c in x and c in y])
                filas.append(dict(config=cfg, comparacion=f"{a_}-{b_}", clase=c if c == "todas" else nombres[c], metrica=m,
                                  dif=round(float(pa[c][j] - pb[c][j]), 4), lo=round(float(np.percentile(d, 2.5)), 4), hi=round(float(np.percentile(d, 97.5)), 4)))
        print(cfg, a_, b_, "listo", flush=True)
out = Path(a.runs) / "bootstrap_pareado.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
print("->", out)
