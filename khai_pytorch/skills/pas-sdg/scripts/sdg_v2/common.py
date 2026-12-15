# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared constants and the vocabulary (copied, not imported, from tao-pytorch data_generation/vocab.py)."""
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent          # /root/pas-pseudo-labeling/sdg30k_v2
META = pathlib.Path(os.environ.get("SDG_META_DIR", "/root/data_pas/meta"))  # attribute/accessory_vocab.json
# Patch (a), skill pas-sdg: SDG_CONFIG_DIR = one per-run folder holding quotas.json, natural_dist.json and calib/.
# Unset -> the original layout ROOT/config/*.json and ROOT/calib/ (backward compatible).
_CONFIG_DIR = os.environ.get("SDG_CONFIG_DIR")
CONFIG = pathlib.Path(_CONFIG_DIR) if _CONFIG_DIR else ROOT / "config"
CALIB = pathlib.Path(_CONFIG_DIR) / "calib" if _CONFIG_DIR else ROOT / "calib"
ATTRS = ["top outer color", "top outer type", "bottom color", "bottom type", "shoe color", "shoe type", "viewpoint"]
MISSING, WILDCARD = 0, -1

# Major accessory kinds: an unrequested one on the image is a contradiction (reject); requested ones are targets.
KIND = {
    "backpack": lambda s: "backpack" in s or "rucksack" in s,
    "bag": lambda s: "backpack" not in s and any(w in s for w in ("bag", "purse", "tote", "clutch", "satchel")),
    "hat": lambda s: any(w in s.split() for w in ("hat", "cap", "beanie", "beret", "fedora", "helmet")),
    "glasses": lambda s: "glasses" in s or "spectacles" in s,
    "umbrella": lambda s: "umbrella" in s,
    "phone": lambda s: "phone" in s and "earphone" not in s and "headphone" not in s,
    "suitcase": lambda s: "suitcase" in s or "luggage" in s,
}


def norm(v):
    """'T-Shirt' == 't shirt'; 'gray' == 'grey' (attribute vocabulary spelling)."""
    if v is None:
        return None
    return " ".join(str(v).lower().replace("-", " ").replace("_", " ").replace("gray", "grey").split())


def acc_key(phrase):
    """Accessory vocabulary normalization: lowercase, punctuation as spaces, 'grey' -> 'gray'."""
    text = "".join(c if c.isalnum() else " " for c in str(phrase).lower())
    return " ".join("gray" if w == "grey" else w for w in text.split())


def kind_of(phrase):
    s = acc_key(phrase)
    for k, f in KIND.items():
        if f(s):
            return k
    return None


_DISPLAY = {"knee length coat": "knee-length coat", "t shirt": "t-shirt", "flip flops": "flip-flops"}


def display(v):
    n = norm(v)
    return _DISPLAY.get(n, n)


class Vocab:
    def __init__(self, meta=META):
        a = json.load(open(meta / "attribute_vocab.json"))
        c = json.load(open(meta / "accessory_vocab.json"))
        assert a["attributes"] == ATTRS, a["attributes"]
        self.values = {k: list(a["id_to_value"][k]) for k in ATTRS}
        self._ids = {k: {norm(v): i for i, v in enumerate(vs)} for k, vs in self.values.items()}
        self._acc = {acc_key(k): int(v) for k, v in c["value_to_id"].items()}
        self.acc_names = c["id_to_value"]

    def vid(self, attr, value):
        return self._ids[attr].get(norm(value)) if value is not None else None

    def encode(self, labels):
        return [self.vid(a, labels.get(a)) or MISSING if labels.get(a) is not None else MISSING for a in ATTRS]

    def decode(self, ids):
        return [self.values[a][i] for a, i in zip(ATTRS, ids)]

    def acc_id(self, phrase):
        return self._acc.get(acc_key(phrase))


def load_quotas():
    return json.load(open(CONFIG / "quotas.json"))


# v2 fix 6: canonical accessory phrases so ids and quota credits land on the root-cause entries
# ("white handbag" -> "white bag", "black cap" -> "black hat", "grey backpack" -> "gray backpack").
CANON_NOUN = {"bag": "bag", "backpack": "backpack", "hat": "hat", "glasses": "glasses"}
COLOR_WORDS = {"black", "white", "gray", "grey", "blue", "red", "green", "brown", "beige", "pink", "purple", "yellow",
               "orange", "silver", "gold", "navy", "khaki", "tan", "dark", "light", "and"}


def canonical_accessory(phrase, vocab):
    """-> vocab phrase (accessory vocab spelling) or None. Bags/backpacks/hats/glasses collapse to '<color> <noun>'
    when that entry exists; sunglasses and other items keep their exact phrase if the vocab has it."""
    key = acc_key(phrase)
    kind = kind_of(phrase)
    words = key.split()
    if kind in CANON_NOUN and not (kind == "glasses" and "sunglasses" in key):
        colors = []
        for w in words:
            if w in COLOR_WORDS:
                colors.append(w)
            else:
                break
        cand = " ".join(colors + [CANON_NOUN[kind]])
        if colors and vocab.acc_id(cand):
            return cand
    return key if vocab.acc_id(key) else None
