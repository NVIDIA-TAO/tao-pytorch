# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CCTV degradation calibrated on the 6 real PAS benchmarks (calib/real_samples.json, test split originals).

For each synthetic crop: draw one real benchmark crop (benchmarks weighted equally) and copy its
  - height (never upscale: capped at the synthetic crop's own height; aspect ratio kept),
  - JPEG quality (75 or 95 in the real data),
  - sharpness: Laplacian variance after resizing to 224 px tall ("lap_224"); among Gaussian blurs and light unsharp
    masks (radius 1 / 1.5 px, strength capped at USM_MAX_PERCENT so p90 stays ~1700-2000 without halos), the variant whose
    result is closest to the drawn value is applied after downscaling. Z-Image crops alone top out at p90 ~800
    (real 1854), hence the sharpening variants.
"""
import io
import json
import random

import numpy as np
from PIL import Image, ImageFilter

from .common import CALIB

REAL = json.load(open(CALIB / "real_samples.json"))
BY_DS = {}
for r in REAL:
    BY_DS.setdefault(r["dataset"], []).append(r)
RADII = [0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 1.7, 2.0, 2.5, 3.0, 3.6]
# Calibrated offline on 150 pilot crops (calib/sharpen_cap.json): radii 1 + 1.5 px, strength <= 300% gives
# p10/p50/p90 150/696/1868 vs real 159/665/1854 (radius 1 only, <= 100%: p90 1259).
USM_RADII = (1, 1.5)
USM_MAX_PERCENT = 300


def variants(small):
    """(name, image) candidates: blurs (incl. none) and light unsharp masks up to USM_MAX_PERCENT."""
    for r in RADII:
        yield f"blur{r}", (small.filter(ImageFilter.GaussianBlur(r)) if r else small)
    for rr in USM_RADII:
        for pc in range(25, USM_MAX_PERCENT + 1, 25):
            yield f"usm{rr}_{pc}", small.filter(ImageFilter.UnsharpMask(radius=rr, percent=pc, threshold=2))


def lapvar(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def lap224(img):
    return lapvar(img.resize((max(8, round(img.width * 224 / img.height)), 224), Image.BICUBIC))


def degrade(hi: Image.Image, rng: random.Random):
    """-> (JPEG bytes, params dict)."""
    ds = rng.choice(sorted(BY_DS))
    ref = rng.choice(BY_DS[ds])
    h = min(ref["h"], hi.height)
    w = max(8, round(hi.width * h / hi.height))
    small = hi.resize((w, h), Image.LANCZOS)
    best = None
    for name, cand in variants(small):
        d = abs(np.log1p(lap224(cand)) - np.log1p(ref["lap_224"]))
        if best is None or d < best[0]:
            best = (d, name, cand)
    q = int(round(ref["q"] or 75))
    buf = io.BytesIO()
    best[2].save(buf, "JPEG", quality=q)
    out = Image.open(io.BytesIO(buf.getvalue()))
    return buf.getvalue(), {"ref_dataset": ds, "height": h, "width": w, "jpeg_q": q, "filter": best[1],
                            "target_lap_224": ref["lap_224"], "lap_224": round(lap224(out), 1)}
