# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate OUT/train_sdg_v2.jsonl against the v1 12-key spec (sbtran handoff) -> prints errors, exit 1 if any.

    python3 -m sdg_v2.validate --out pilot150_v2
"""
import argparse
import collections
import json
import re
import sys

from PIL import Image

from .common import ATTRS, ROOT, Vocab

KEYS = ["sample_id", "file_name", "identity", "caption", "query_type", "dataset", "person_id", "image_attr_values",
        "text_attr_values", "image_accessory_ids", "text_accessory_ids", "is_augmented"]
QT = {"e": "easy", "m": "medium", "h": "hard"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    v = Vocab()
    nacc = len(v.acc_names)
    errs, seen, per_img = [], set(), collections.defaultdict(list)
    rows = [json.loads(x) for x in open(out / "train_sdg_v2.jsonl")]
    for n, r in enumerate(rows):
        e = lambda m: errs.append(f"row {n} ({r.get('sample_id')}): {m}")  # noqa: E731
        if list(r) != KEYS:
            e(f"keys/order {list(r)}")
            continue
        m = re.fullmatch(r"p_vtlesdgv2_(\d{7})_([emh])", r["sample_id"])
        if not m:
            e("sample_id pattern")
            continue
        k, t = int(m.group(1)), m.group(2)
        if r["sample_id"] in seen:
            e("duplicate sample_id")
        seen.add(r["sample_id"])
        name = f"synthetic_zimage_v2__{k:05d}_vtle_aug{k}"
        checks = [(r["file_name"] == f"images_vtle_sdg_v2/sdg_v2_{k:05d}.jpg", "file_name"),
                  (r["identity"] == name and r["person_id"] == name, "identity/person_id"),
                  (r["query_type"] == QT[t], "query_type vs suffix"), (r["dataset"] == "NV_Internal_V2", "dataset"),
                  (r["is_augmented"] is True, "is_augmented"),
                  (isinstance(r["caption"], str) and r["caption"].strip() != "", "caption"),
                  (len(r["image_attr_values"]) == 7 and len(r["text_attr_values"]) == 7, "attr lengths")]
        for ok, msg in checks:
            if not ok:
                e(msg)
        for i, a in enumerate(ATTRS):
            iv, tv = r["image_attr_values"][i], r["text_attr_values"][i]
            if not (isinstance(iv, int) and 0 <= iv < len(v.values[a])):
                e(f"image {a} id {iv}")
            if not (tv == -1 or tv == iv):
                e(f"text {a} {tv} != image {iv}")
            if tv == 0:
                e(f"text mentions __missing__ {a}")
        ia, ta = r["image_accessory_ids"], r["text_accessory_ids"]
        if ia != sorted(set(ia)) or any(not (0 < x < nacc) for x in ia):
            e(f"image_accessory_ids {ia}")
        if t in "em" and ta:
            e("text_accessory_ids must be [] on easy/medium")
        if t == "h" and ta not in ([], ia):
            e("hard text_accessory_ids must be [] or image_accessory_ids")
        per_img[k].append(r)
    for k, rs in per_img.items():
        if sorted(x["query_type"] for x in rs) != ["easy", "hard", "medium"]:
            errs.append(f"image {k}: query types {[x['query_type'] for x in rs]}")
        if len({json.dumps([x["image_attr_values"], x["image_accessory_ids"]]) for x in rs}) != 1:
            errs.append(f"image {k}: image-side labels differ between its rows")
        p = out / rs[0]["file_name"]
        try:
            Image.open(p).verify()
        except Exception as exc:  # noqa: BLE001
            errs.append(f"image {k}: {p} unreadable ({exc})")
    if sorted(per_img) != list(range(len(per_img))):
        errs.append("image k numbering is not contiguous from 0")
    print(f"rows {len(rows)}, images {len(per_img)}, schema errors {len(errs)}")
    for x in errs[:30]:
        print("  ", x)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
