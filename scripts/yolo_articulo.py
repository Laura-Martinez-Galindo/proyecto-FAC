#!/usr/bin/env python3
"""Replica exacta de la ablacion del articulo IET (Tabla 6) con sus mismos datos y su misma division.

Datos (de la carpeta "Deteccion Imagenes FLIR" de Juan Pablo, ya en datasets/ del PC):
  balanceado  Dataset_Balanceado        1351/175/175  sin preprocesamiento, sin aumentacion externa
  nopre       Dataset_Balanceado_nopre  4994/175/175  sin preprocesamiento, con aumentacion externa
  preproc     Dataset_Balanceado_Preproc 5008/175/175 con mediana + CLAHE y aumentacion externa

Configuraciones:
  heavy_aug     copiada del args.yaml de la corrida original de los autores (balanceado_preprocesado4):
                yolo11m, batch 64, lr0 0.01, weight_decay 0.0005, dropout 0.2, mosaic 1.0, mixup 0.3, 1 GPU.
                (La Tabla A.1 dice weight_decay 0.001; se usa el valor de la corrida real.)
  warm_restart  Tabla A.1: lr0 0.05, weight_decay 0.0005, dropout 0.1, mosaic 0.8, mixup 0.1.
Ambas: 150 epocas, paciencia 20, imgsz 640, seed 0, deterministic, cos_lr. El batch 64 no cabe en una GPU de 24 GB:
se usa batch 32 con nbs=64, asi Ultralytics acumula 2 pasos y actualiza los pesos cada 64 imagenes, como los autores.

Valores del articulo (Tabla 6, mAP@50 / precision / recall):
  balanceado  warm 0.761/0.829/0.696   heavy 0.744/0.845/0.641
  nopre       warm 0.724/0.804/0.632   heavy 0.737/0.823/0.674
  preproc     warm 0.743/0.829/0.661   heavy 0.739/0.817/0.679

Uso: python scripts/yolo_articulo.py --dataset balanceado --config heavy_aug
"""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path

DATASETS = {"balanceado": "Dataset_Balanceado", "nopre": "Dataset_Balanceado_nopre",
            "preproc": "Dataset_Balanceado_Preproc"}
CONFIGS = {
    "heavy_aug": dict(lr0=0.01, weight_decay=0.0005, dropout=0.2, mosaic=1.0, mixup=0.3),
    "warm_restart": dict(lr0=0.05, weight_decay=0.0005, dropout=0.1, mosaic=0.8, mixup=0.1),
}
COMUN = dict(batch=32, nbs=64, imgsz=640, optimizer="auto", cos_lr=True, close_mosaic=10, seed=0, deterministic=True,
             pretrained=True, amp=True)
NOMBRES = ["vehicle", "building", "road", "river", "maquinaria"]
# Imagenes del cuarto vuelo (no estan en los 3 videos del proyecto; HUD del 13/08/2021): 416 train, 100 val, 127 test
CUARTO_VUELO = ("video_11min", "frame_000243_scene069")


def sin_cuarto_vuelo(datos: Path) -> Path:
    """Copia (con enlaces simbolicos) de la misma particion sin las imagenes del cuarto vuelo."""
    dest = datos.parent / f"{datos.name}_sin4vuelo"
    for p in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (dest / p / sub).mkdir(parents=True, exist_ok=True)
        for im in (datos / p / "images").iterdir():
            if re.sub(r"^aug_c-?\d+_", "", im.name).startswith(CUARTO_VUELO):  # tambien sus copias aumentadas
                continue
            lab = datos / p / "labels" / (im.stem + ".txt")
            for src, d in ((im, dest / p / "images" / im.name), (lab, dest / p / "labels" / lab.name)):
                if src.exists() and not d.is_symlink():
                    try:
                        d.symlink_to(src.resolve())
                    except FileExistsError:  # otra tarea del arreglo lo creo al mismo tiempo
                        pass
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--raiz", default="datasets/articulo")
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--paciencia", type=int, default=20)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--salida", default="resultados/yolo_articulo")
    ap.add_argument("--sin-cuarto-vuelo", action="store_true",
                    help="misma particion del articulo, pero solo con imagenes de los 3 videos del proyecto")
    a = ap.parse_args()
    from ultralytics import YOLO

    datos = (Path(a.raiz) / DATASETS[a.dataset]).resolve()
    if a.sin_cuarto_vuelo:
        datos = sin_cuarto_vuelo(datos)
    for p in ("train", "val", "test"):
        print(f"{p}: {len(list((datos / p / 'images').iterdir()))} imagenes", flush=True)
    data = datos / "data_abs.yaml"
    data.write_text(f"path: {datos}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NOMBRES)), encoding="utf-8")
    run = Path(a.salida).resolve() / (f"{a.dataset}__{a.config}" + ("__sin4vuelo" if a.sin_cuarto_vuelo else ""))
    w = run / "train" / "weights"
    if (w / "last.pt").exists() and not (run / "metricas_test.csv").exists():
        try:  # retoma una corrida cortada (tiempo o memoria) desde la ultima epoca guardada
            YOLO(str(w / "last.pt")).train(resume=True, device=a.device, workers=a.workers)
        except AssertionError:  # ya habia terminado de entrenar
            pass
    elif not (w / "best.pt").exists():
        YOLO("yolo11m.pt").train(data=str(data), epochs=a.epocas, patience=a.paciencia, device=a.device,
                                 workers=a.workers, project=str(run), name="train", exist_ok=True,
                                 **COMUN, **CONFIGS[a.config])
    m = YOLO(str(run / "train" / "weights" / "best.pt")).val(
        data=str(data), split="test", imgsz=640, device=a.device.split(",")[0], project=str(run), name="test",
        exist_ok=True, save_json=True, plots=True)
    filas, idx = [], list(m.box.ap_class_index)
    for i, n in enumerate(NOMBRES):
        p, r, ap50, ap95 = m.box.class_result(idx.index(i)) if i in idx else (None,) * 4
        filas.append(dict(dataset=a.dataset + ("_sin4vuelo" if a.sin_cuarto_vuelo else ""), config=a.config, clase=n, precision=p, recall=r, map50=ap50, map50_95=ap95))
    filas.append(dict(dataset=a.dataset + ("_sin4vuelo" if a.sin_cuarto_vuelo else ""), config=a.config, clase="todas", precision=m.box.mp, recall=m.box.mr,
                      map50=m.box.map50, map50_95=m.box.map))
    with open(run / "metricas_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print(json.dumps(filas[-1]), flush=True)


if __name__ == "__main__":
    main()
