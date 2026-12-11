#!/usr/bin/env python3
"""Visor HTML de resultados: limpieza (original / sin HUD / sin ruido) y deteccion YOLO.

Lee las imagenes de test de las tres versiones del dataset, sus etiquetas YOLO y las predicciones de
cada corrida (predictions.json), y arma una carpeta con index.html + imagenes JPEG. Se abre con doble
clic, sin servidor.

  python scripts/visor_resultados.py --datasets ~/yolo_an --corridas resultados/yolo_datasets/sin_fuga_93grupos \
      --salida ../visor_resultados
"""
import argparse, collections, csv, glob, json, os
from pathlib import Path
from PIL import Image

CLASES = ["vehículo", "edificación", "vía", "río", "maquinaria"]
VERS = ["original", "sin_hud", "denoised"]


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    i = ix * iy
    return i / (aw * ah + bw * bh - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="carpeta con dataset_original/ dataset_sin_hud/ dataset_denoised/")
    ap.add_argument("--corridas", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lado", type=int, default=1280)
    a = ap.parse_args()
    D, R, S = Path(a.datasets).expanduser(), Path(a.corridas).expanduser(), Path(a.salida).expanduser()
    stems = sorted(Path(p).stem for p in glob.glob(str(D / "dataset_original/images/*.png")))
    imgs = []
    for s in stems:
        W, H = Image.open(D / f"dataset_original/images/{s}.png").size
        gt = []
        lab = D / f"dataset_original/labels/{s}.txt"
        if lab.exists():
            for l in open(lab):
                if l.strip():
                    c, x, y, w, h = map(float, l.split())
                    gt.append([int(c), (x - w / 2) * W, (y - h / 2) * H, w * W, h * H])
        for v in VERS:
            src = D / f"dataset_{v}/images/{s}.png"
            dst = S / "img" / v / f"{s}.jpg"
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                im = Image.open(src).convert("RGB")
                if im.width > a.lado:
                    im = im.resize((a.lado, round(im.height * a.lado / im.width)), Image.LANCZOS)
                im.save(dst, quality=88)
        imgs.append({"id": s, "video": s.split("_")[0].replace("video", "Video "), "W": W, "H": H,
                     "gt": [[g[0]] + [round(x, 1) for x in g[1:]] for g in gt], "pred": {}})
    idx = {im["id"]: im for im in imgs}
    corridas = sorted(p.name for p in R.iterdir() if p.is_dir())
    for cfg in corridas:
        for v in VERS:
            pj = R / cfg / v / "test" / "predictions.json"
            if not pj.exists():
                continue
            by = collections.defaultdict(list)
            for p in json.load(open(pj)):
                if p["score"] >= a.conf:
                    by[p["image_id"]].append(p)
            for s, im in idx.items():
                usados, salida = set(), []
                for p in sorted(by.get(s, []), key=lambda p: -p["score"]):
                    c = p["category_id"] - 1; mejor, j = 0.5, None
                    for k, g in enumerate(im["gt"]):
                        if k in usados or g[0] != c:
                            continue
                        u = iou(p["bbox"], g[1:])
                        if u >= mejor:
                            mejor, j = u, k
                    if j is not None:
                        usados.add(j)
                    salida.append([c] + [round(x, 1) for x in p["bbox"]] + [round(p["score"], 2), j if j is not None else -1])
                im["pred"][f"{cfg}|{v}"] = salida
    metr = []
    rc = R / "resumen.csv"
    if rc.exists():
        metr = list(csv.DictReader(open(rc, encoding="utf-8")))
    S.mkdir(parents=True, exist_ok=True)
    plantilla = (Path(__file__).parent / "visor_resultados.html").read_text(encoding="utf-8")
    datos = json.dumps({"imgs": imgs, "corridas": corridas, "clases": CLASES, "metricas": metr, "conf": a.conf},
                       ensure_ascii=False, separators=(",", ":"))
    (S / "index.html").write_text(plantilla.replace("/*DATOS*/null", datos), encoding="utf-8")
    print("Listo:", S / "index.html", len(imgs), "imagenes")


if __name__ == "__main__":
    main()
