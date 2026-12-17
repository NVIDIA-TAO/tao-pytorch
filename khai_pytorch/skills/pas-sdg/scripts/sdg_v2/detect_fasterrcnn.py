# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch (b), skill pas-sdg: in-process person detector (torchvision Faster R-CNN ResNet-50 FPN v2, COCO).

Drop-in for the RF-DETR container: same run(bdir) / stop() interface as run.Detector, and the same dets.json:
    {"<cand>": {"size": [W, H], "persons": [{"xyxy": [x1, y1, x2, y2], "conf": c}, ...]}}   # persons sorted by -conf
so the framing / crop gates in run.crop_and_degrade work unchanged.

Two thresholds: every person box scoring >= bystander_thresh (0.45) is written, so the downstream other_person gate
(conf >= 0.5) still sees bystanders; but if the best box scores below score_thresh (0.7) there is no primary subject
and "persons" is written empty (-> no_person), as if only boxes >= score_thresh existed.

No Docker, no network: weights load from a local file (the same COCO checkpoint Verkada SDG v1/v2 use).
"""
import json
import os

# $SDG_FRCNN_WEIGHTS, else torchvision's own cache file name under $TORCH_HOME (default ~/.cache/torch).
WEIGHTS_FILE = "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
DEFAULT_WEIGHTS = os.environ.get("SDG_FRCNN_WEIGHTS") or os.path.join(
    os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub", "checkpoints", WEIGHTS_FILE)
COCO_PERSON = 1  # torchvision COCO label id for "person"


class FasterRCNNDetector:
    def __init__(self, gpu=None, weights=DEFAULT_WEIGHTS, score_thresh=0.7, bystander_thresh=0.45):
        import torch
        import torchvision
        from torchvision.transforms.functional import to_tensor

        self.torch, self.to_tensor, self.score_thresh = torch, to_tensor, float(score_thresh)
        self.bystander_thresh = min(float(bystander_thresh), self.score_thresh)
        use_cuda = gpu not in (None, "", "cpu") and torch.cuda.is_available()
        self.device = torch.device(f"cuda:{int(gpu)}" if use_cuda else "cpu")
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, box_score_thresh=self.bystander_thresh)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model = model.eval().to(self.device)

    def detect_image(self, im):
        """PIL RGB image -> {"size": [W, H], "persons": [...]}: boxes >= bystander_thresh, sorted by -conf;
        empty when the best box is below score_thresh (no primary subject)."""
        with self.torch.inference_mode():
            o = self.model([self.to_tensor(im).to(self.device)])[0]
        persons = [{"xyxy": [round(float(v), 1) for v in b], "conf": round(float(s), 3)}
                   for b, s, k in zip(o["boxes"].cpu(), o["scores"].cpu(), o["labels"].cpu())
                   if int(k) == COCO_PERSON and float(s) >= self.bystander_thresh]
        persons.sort(key=lambda b: -b["conf"])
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
        (bdir / "detect.done").write_text("fasterrcnn")

    def stop(self):
        pass
