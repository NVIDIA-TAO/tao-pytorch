# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure real PAS benchmark crops (test split, non-augmented originals): size, JPEG quality, blur -> real_stats.json.

JPEG quality: IJG estimate from the luminance quantization table.
Blur: variance of the 4-neighbour Laplacian on the grey image, at native size and after resizing to 224 px tall
(the second one is comparable across sizes and with our synthetic crops).
    python3 measure_real.py [--n 400]
"""
import argparse, collections, json, pathlib, random
import numpy as np
from PIL import Image

STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
HERE = pathlib.Path(__file__).resolve().parent


def jpeg_quality(im):
    q = getattr(im, "quantization", None)
    if not q:
        return None
    t = np.array(q[0], float)
    scale = float(np.mean(t / STD_LUMA)) * 100  # PIL returns the table in zigzag order; ratio of means is order-free
    scale = float(np.sum(t) / np.sum(STD_LUMA)) * 100
    qual = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return round(max(1.0, min(100.0, qual)), 1)


def lapvar(g):
    g = g.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def measure(path):
    im = Image.open(path)
    qual = jpeg_quality(im)
    rgb = im.convert("L")
    w, h = rgb.size
    native = lapvar(np.asarray(rgb))
    r = rgb.resize((max(8, round(w * 224 / h)), 224), Image.BICUBIC)
    return {"w": w, "h": h, "q": qual, "lap_native": round(native, 1), "lap_224": round(lapvar(np.asarray(r)), 1)}


def pct(xs, ps=(10, 25, 50, 75, 90)):
    xs = sorted(x for x in xs if x is not None)
    return {f"p{p}": xs[min(len(xs) - 1, int(p / 100 * len(xs)))] for p in ps} if xs else {}


def summarize(recs):
    return {"n": len(recs), "w": pct([r["w"] for r in recs]), "h": pct([r["h"] for r in recs]),
            "aspect_w_over_h": pct([round(r["w"] / r["h"], 3) for r in recs]),
            "jpeg_q": pct([r["q"] for r in recs]), "lap_native": pct([r["lap_native"] for r in recs]),
            "lap_224": pct([r["lap_224"] for r in recs])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--root", default="/root/data_pas")
    args = ap.parse_args()
    rows = json.load(open(f"{args.root}/meta/test_pairs.json"))
    by = collections.defaultdict(set)
    for r in rows:
        if not r.get("is_augmented"):
            by[r["dataset"]].add(f"{args.root}/images_raw/{r['source_split']}/{r['image_path']}")
    rng = random.Random(0)
    out, allrecs = {}, []
    for ds, paths in sorted(by.items()):
        sample = rng.sample(sorted(paths), min(args.n, len(paths)))
        recs = [measure(p) for p in sample]
        allrecs += [dict(r, dataset=ds) for r in recs]
        out[ds] = summarize(recs) | {"unique_images": len(paths)}
    out["ALL (equal per benchmark)"] = summarize(allrecs)
    pilot = sorted(pathlib.Path("/root/pas-pseudo-labeling/sdg_pilot/samples").glob("*/crop_cctv.jpg"))
    out["sdg_pilot crop_cctv (v1-style degradation)"] = summarize([measure(p) for p in pilot])
    (HERE / "real_stats.json").write_text(json.dumps(out, indent=1))
    (HERE / "real_samples.json").write_text(json.dumps(allrecs))
    for k, v in out.items():
        print(f"{k:45s} n={v['n']:4d} h={v['h']} w50={v['w'].get('p50')} q={v['jpeg_q']} lap224={v['lap_224']}")


if __name__ == "__main__":
    main()
