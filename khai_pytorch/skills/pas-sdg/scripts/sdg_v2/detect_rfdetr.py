# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Person boxes with RF-DETR Base; runs INSIDE cdf-pas-detector:0.1.0 (started by run.py).

Serve mode (model loaded once): /w is the run's output folder. For every batches/<b>/detect.request it writes
batches/<b>/dets.json for batches/<b>/raw/*.png, then replaces the request by detect.done.
    python /code/detect_rfdetr.py --serve /w
"""
import json
import pathlib
import sys
import time

import rfdetr
from PIL import Image

model = rfdetr.RFDETRBase(pretrain_weights="/m/rf-detr-base.pth", device="cuda")


def detect_dir(bdir):
    out_path = bdir / "dets.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for p in sorted((bdir / "raw").glob("*.png")):
        if p.stem in out:
            continue
        im = Image.open(p).convert("RGB")
        d = model.predict(im, threshold=0.3)
        out[p.stem] = {"size": list(im.size), "persons": sorted(
            [{"xyxy": [round(float(v), 1) for v in b], "conf": round(float(c), 3)}
             for b, c, k in zip(d.xyxy, d.confidence, d.class_id) if int(k) == 1], key=lambda b: -b["conf"])}
    tmp = bdir / "dets.json.tmp"
    tmp.write_text(json.dumps(out))
    tmp.replace(out_path)


root = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/w")
print("detector ready", flush=True)
while True:
    for req in sorted(root.glob("batches/*/detect.request")):
        detect_dir(req.parent)
        (req.parent / "detect.done").write_text(str(time.time()))
        req.unlink()
    time.sleep(0.3)
