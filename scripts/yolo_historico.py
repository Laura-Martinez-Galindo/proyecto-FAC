#!/usr/bin/env python3
"""Replica del YOLO del articulo con su particion historica (1.657 imagenes: 1178 train / 107 val / 372 test).

Sirve para comparar: si con la particion y las imagenes del articulo el mismo YOLO da numeros parecidos a
los publicados, la diferencia con nuestros resultados viene de los datos y de la particion sin fuga, y no
del entrenamiento. Usa las mismas configuraciones (heavy_aug y warm_restart) de yolo_comparar_datasets.py,
sin el preprocesamiento del articulo (mediana + CLAHE) ni su aumentacion externa.

Datos: datasets/historico_iet/{images,labels}/{train,val,test} (copia de Splits/historico_articulo_IET_split).
Salida: resultados/yolo_historico/<config>/{train,test}, metricas_test.csv y resumen.csv; las predicciones de
test quedan en test/predictions.json para los intervalos bootstrap (scripts/yolo_bootstrap.py).
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from yolo_comparar_datasets import CONFIGS

NOMBRES = ["vehicle", "building", "road", "river", "maquinaria"]  # SDZI = maquinaria, como en nuestro dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default="datasets/historico_iet")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--paciencia", type=int, default=20)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--device", default="0,1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--salida", default="resultados/yolo_historico")
    a = ap.parse_args()
    from ultralytics import YOLO

    datos = Path(a.datos).resolve()
    for p in ("train", "val", "test"):
        n = len(list((datos / "images" / p).iterdir()))
        print(f"{p}: {n} imagenes", flush=True)
    data = datos / "data_abs.yaml"
    data.write_text(f"path: {datos}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NOMBRES)), encoding="utf-8")
    sal = Path(a.salida).resolve(); sal.mkdir(parents=True, exist_ok=True)
    resumen = []
    for cfg in a.configs:
        run = sal / cfg
        if not (run / "train" / "weights" / "best.pt").exists():
            c = dict(CONFIGS[cfg]); modelo = c.pop("model")
            YOLO(modelo).train(data=str(data), epochs=a.epocas, patience=a.paciencia, seed=a.semilla, deterministic=True,
                               device=a.device, workers=a.workers, project=str(run), name="train", exist_ok=True, **c)
        best = YOLO(str(run / "train" / "weights" / "best.pt"))
        m = best.val(data=str(data), split="test", imgsz=CONFIGS[cfg]["imgsz"], device=a.device.split(",")[0],
                     project=str(run), name="test", exist_ok=True, save_json=True, plots=True)
        filas = []
        idx = list(m.box.ap_class_index)
        for i, n in enumerate(NOMBRES):
            p, r, ap50, ap = m.box.class_result(idx.index(i)) if i in idx else (None,) * 4
            filas.append(dict(config=cfg, dataset="historico_iet", clase=n, precision=p, recall=r, map50=ap50, map50_95=ap))
        filas.append(dict(config=cfg, dataset="historico_iet", clase="todas", precision=m.box.mp, recall=m.box.mr,
                          map50=m.box.map50, map50_95=m.box.map))
        with open(run / "metricas_test.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
        resumen += filas
        print(json.dumps(filas[-1]), flush=True)
    with open(sal / "resumen.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(resumen[0])); w.writeheader(); w.writerows(resumen)
    print("Resumen:", sal / "resumen.csv")


if __name__ == "__main__":
    main()
