#!/usr/bin/env python3
"""Intervalos de confianza bootstrap para las metricas de YOLO en test, sin volver a correr el modelo.

Usa las predicciones que guardo ultralytics en <run>/test/predictions.json (conf >= 0.001) y las
etiquetas YOLO del dataset. Replica en numpy el calculo de ultralytics (match_predictions + ap_per_class):
precision y recall en el umbral de maxima F1 media, mAP@50 y mAP@50-95 (promedio de clases).
Primero recalcula el valor puntual (debe coincidir con metricas_test.csv) y luego remuestrea las imagenes
de test con reemplazo (por defecto 1000 veces) y reporta el intervalo del 95 %.

Uso:  python scripts/yolo_bootstrap.py --split config/splits/sin_fuga_93grupos.csv \
          --runs resultados/yolo_datasets/sin_fuga_93grupos --labels dataset_original/labels
      python scripts/yolo_bootstrap.py --imagenes datasets/historico_iet/images/test \
          --labels datasets/historico_iet/labels/test --runs resultados/yolo_historico
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

IOUV = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1); ab = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-7)


def match(pred_cls, true_cls, iou):
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    if len(pred_cls) == 0 or len(true_cls) == 0:
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def smooth(y, f=0.1):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0])); mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls, nc):
    i = np.argsort(-conf); tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    px = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1])); p_curve = np.zeros((nc, 1000)); r_curve = np.zeros((nc, 1000))
    present = []
    for ci in range(nc):
        n_l = (target_cls == ci).sum()
        if n_l == 0:
            continue
        present.append(ci)
        sel = pred_cls == ci; n_p = sel.sum()
        if n_p == 0:
            continue
        fpc = (1 - tp[sel]).cumsum(0); tpc = tp[sel].cumsum(0)
        recall = tpc / (n_l + 1e-16); precision = tpc / (tpc + fpc)
        r_curve[ci] = np.interp(-px, -conf[sel], recall[:, 0], left=0)
        p_curve[ci] = np.interp(-px, -conf[sel], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j] = compute_ap(recall[:, j], precision[:, j])
    present = np.array(present)
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
    k = smooth(f1[present].mean(0), 0.1).argmax()
    p, r = p_curve[:, k], r_curve[:, k]
    return present, p, r, ap


def metricas(stats, idx, nc):
    tp = np.concatenate([stats[i][0] for i in idx]); conf = np.concatenate([stats[i][1] for i in idx])
    pc = np.concatenate([stats[i][2] for i in idx]); tc = np.concatenate([stats[i][3] for i in idx])
    present, p, r, ap = ap_per_class(tp, conf, pc, tc, nc)
    out = {"todas": (p[present].mean(), r[present].mean(), ap[present, 0].mean(), ap[present].mean())}
    for c in present:
        out[c] = (p[c], r[c], ap[c, 0], ap[c].mean())
    return out


def cargar(pred_json, test_imgs, labels_dir, sizes):
    preds = {}
    for d in json.load(open(pred_json)):
        preds.setdefault(str(d["image_id"]), []).append(d)
    stats = []
    for im in test_imgs:
        w, h = sizes[im]
        t = np.loadtxt(labels_dir / (im + ".txt"), ndmin=2) if (labels_dir / (im + ".txt")).stat().st_size else np.zeros((0, 5))
        tc = t[:, 0].astype(int)
        tb = np.stack([(t[:, 1] - t[:, 3] / 2) * w, (t[:, 2] - t[:, 4] / 2) * h, (t[:, 1] + t[:, 3] / 2) * w, (t[:, 2] + t[:, 4] / 2) * h], 1) if len(t) else np.zeros((0, 4))
        ps = preds.get(im, [])
        pc = np.array([d["category_id"] - 1 for d in ps], int)  # ultralytics guarda category_id = clase + 1
        conf = np.array([d["score"] for d in ps], float)
        pb = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in ps]).reshape(-1, 4)
        tp = match(pc, tc, box_iou(tb, pb)) if len(tb) and len(pb) else np.zeros((len(pc), len(IOUV)), bool)
        stats.append((tp.astype(float), conf, pc, tc))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, help="CSV imagen,split (o usar --imagenes)")
    ap.add_argument("--imagenes", default=None, help="carpeta con las imagenes de test (lee tamanos con PIL)")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", required=True); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--nombres", default="vehicle,building,road,river,maquinaria")
    ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    nombres = a.nombres.split(","); nc = len(nombres)
    if a.imagenes:
        from PIL import Image
        fs = sorted(f for f in Path(a.imagenes).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        test = [f.stem for f in fs]; sizes = {f.stem: Image.open(f).size for f in fs}
    else:
        test = [Path(r["imagen"]).stem for r in csv.DictReader(open(a.split, encoding="utf-8-sig")) if r["split"].strip().lower() == "test"]
        sizes = {im: ((1920, 1080) if im.startswith("video1") else (1280, 720)) for im in test}
    rng = np.random.default_rng(0); filas = []
    for pj in sorted(p for p in Path(a.runs).rglob("predictions.json") if p.parent.name == "test"):
        rel = pj.relative_to(a.runs).parts[:-2]
        cfg, ds = rel[0], (rel[1] if len(rel) > 1 else "-")
        stats = cargar(pj, test, Path(a.labels), sizes)
        punto = metricas(stats, range(len(test)), nc)
        boots = [metricas(stats, rng.integers(0, len(test), len(test)), nc) for _ in range(a.n)]
        for c, v in punto.items():
            fila = dict(config=cfg, dataset=ds, clase=c if c == "todas" else nombres[c])
            for j, m in enumerate(["precision", "recall", "map50", "map50_95"]):
                xs = np.array([b[c][j] for b in boots if c in b])
                fila[m] = round(float(v[j]), 4); fila[m + "_lo"] = round(float(np.percentile(xs, 2.5)), 4); fila[m + "_hi"] = round(float(np.percentile(xs, 97.5)), 4)
            filas.append(fila)
        print(cfg, ds, {k: round(float(x), 3) for k, x in zip(["P", "R", "mAP50", "mAP"], punto["todas"])}, flush=True)
    out = Path(a.salida or Path(a.runs) / "bootstrap.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print("->", out)


if __name__ == "__main__":
    main()
