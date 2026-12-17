# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch (f), skill pas-sdg: in-process person detector (NVIDIA TAO PeopleNet, DetectNet_v2 ResNet-34 ONNX).

Drop-in for the RF-DETR container, like detect_fasterrcnn.py: the same run(bdir) / stop() interface and dets.json:
    {"<cand>": {"size": [W, H], "persons": [{"xyxy": [x1, y1, x2, y2], "conf": c}, ...]}}   # persons sorted by -conf
so the framing / crop gates in run.crop_and_degrade work unchanged.

The model (ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4, resnet34_peoplenet_int8.onnx; classes
person, bag, face) takes a fixed 960x544 RGB input scaled to [0, 1]: the image is fitted into it with its aspect
kept (a portrait pedestrian stretched 3x wider is missed) and the boxes are mapped back. Its outputs are DetectNet_v2
grids, one cell per 16 pixels: a coverage (the cell's confidence that it covers a person) and a box. Cells of at
least CELL_COVERAGE are merged greedily: the strongest cell and every cell whose box overlaps it (IoU >= MERGE_IOU)
make one person, its box their coverage-weighted mean, its conf the strongest cell's coverage.

Two thresholds, as in detect_fasterrcnn.py: boxes >= bystander_thresh are written for the other_person gate, and
"persons" is written empty (-> no_person) when the best box is below score_thresh. On onnxruntime's CPU provider (no
GPU needed): about 50 ms an image. No network: the model loads from a local file.
"""
import json
import os

DEFAULT_MODEL = os.environ.get("SDG_PEOPLENET_MODEL", "")
INPUT_W, INPUT_H = 960, 544        # the network's fixed input (nvinfer_config.txt: infer-dims=3;544;960)
STRIDE, BOX_NORM, OFFSET = 16, 35.0, 0.5   # DetectNet_v2's grid: cell size, box normalizer, cell-center offset
PERSON = 0                         # labels.txt: person, bag, face
CELL_COVERAGE = 0.1                # cells weaker than this are ignored
MERGE_IOU = 0.5                    # a cell box overlapping the strongest one this much is the same person


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class PeopleNetDetector:
    def __init__(self, model=DEFAULT_MODEL, score_thresh=0.7, bystander_thresh=0.25):
        import numpy as np
        import onnxruntime as ort

        if not model or not os.path.isfile(model):
            raise FileNotFoundError(f"PeopleNet model not found: {model!r} (set SDG_PEOPLENET_MODEL or "
                                    "detectors.peoplenet.model)")
        self.np, self.score_thresh = np, float(score_thresh)
        self.bystander_thresh = min(float(bystander_thresh), self.score_thresh)
        self.session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.centers_x = (np.arange(INPUT_W // STRIDE) * STRIDE + OFFSET) / BOX_NORM
        self.centers_y = (np.arange(INPUT_H // STRIDE) * STRIDE + OFFSET) / BOX_NORM

    def detect_image(self, im):
        """PIL RGB image -> {"size": [W, H], "persons": [...]}: boxes >= bystander_thresh, sorted by -conf;
        empty when the best box is below score_thresh (no primary subject)."""
        from PIL import Image

        np = self.np
        scale = min(INPUT_W / im.width, INPUT_H / im.height)
        w, h = round(im.width * scale), round(im.height * scale)
        pad_x, pad_y = (INPUT_W - w) // 2, (INPUT_H - h) // 2
        canvas = Image.new("RGB", (INPUT_W, INPUT_H))
        canvas.paste(im.resize((w, h), Image.BILINEAR), (pad_x, pad_y))
        x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
        coverage, boxes = self.session.run(None, {self.input: x})
        coverage, grid = coverage[0, PERSON], boxes[0, 4 * PERSON:4 * PERSON + 4]
        x1 = (grid[0] - self.centers_x[None, :]) * -BOX_NORM
        y1 = (grid[1] - self.centers_y[:, None]) * -BOX_NORM
        x2 = (grid[2] + self.centers_x[None, :]) * BOX_NORM
        y2 = (grid[3] + self.centers_y[:, None]) * BOX_NORM
        keep = coverage >= CELL_COVERAGE
        cells = sorted(zip(coverage[keep].tolist(), np.stack([x1, y1, x2, y2])[:, keep].T.tolist()),
                       key=lambda cell: -cell[0])
        persons, used = [], [False] * len(cells)
        for i, (conf, box) in enumerate(cells):
            if conf < self.bystander_thresh:
                break                      # the cells are sorted: every later person is weaker
            if used[i]:
                continue
            members = [k for k in range(i, len(cells)) if not used[k] and iou(box, cells[k][1]) >= MERGE_IOU]
            for k in members:
                used[k] = True
            weight = np.array([cells[k][0] for k in members])
            merged = (np.array([cells[k][1] for k in members]) * weight[:, None]).sum(0) / weight.sum()
            bx1, by1, bx2, by2 = ((merged - [pad_x, pad_y, pad_x, pad_y]) / scale).tolist()
            xyxy = [max(0.0, bx1), max(0.0, by1), min(float(im.width), bx2), min(float(im.height), by2)]
            persons.append({"xyxy": [round(v, 1) for v in xyxy], "conf": round(conf, 3)})
        if not persons or persons[0]["conf"] < self.score_thresh:
            persons = []
        return {"size": list(im.size), "persons": persons}

    def run(self, bdir):
        from PIL import Image

        out_path = bdir / "dets.json"
        out = json.loads(out_path.read_text()) if out_path.exists() else {}
        for p in sorted((bdir / "raw").glob("*.png")):
            if p.stem not in out:
                out[p.stem] = self.detect_image(Image.open(p).convert("RGB"))
        tmp = bdir / "dets.json.tmp"
        tmp.write_text(json.dumps(out))
        tmp.replace(out_path)
        (bdir / "detect.done").write_text("peoplenet")

    def stop(self):
        pass
