# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""easy / medium / hard captions from VERIFIED labels only (adapted from tao-pytorch data_generation/captions.py).

easy  : two garments, the verified target garments first;
medium: top, bottom and shoes;
hard  : medium + viewpoint + accessories (always a sentence).
About two thirds of easy/medium captions are comma lists, one third sentences, as in the PAS export.
text_attr_values names exactly the attributes the caption mentions (-1 elsewhere).
"""
from .common import ATTRS, WILDCARD, display, norm

LIST_SHARE = 0.66
WORN = {"hat", "cap", "beanie", "helmet", "glasses", "sunglasses", "scarf", "mask", "watch", "necklace"}


def article(p):
    if p.endswith("s") and not p.endswith("dress"):
        return p
    return ("an " if p[0] in "aeiou" else "a ") + p


def garment(lab, ca, ta):
    t = lab.get(ta)
    if t is None or norm(t) == "not visible":
        return None
    used, words = {ta}, display(t)
    c = lab.get(ca)
    if c is not None and norm(c) not in ("not visible", "none"):
        words, used = f"{display(c)} {words}", used | {ca}
    return words, used


def sentence(parts, rng):
    items = [article(p) for p in parts]
    body = ", ".join(items[:-1]) + ", and " + items[-1] if len(items) > 2 else " and ".join(items)
    return f"{rng.choice(['A person wearing', 'A person in', 'Someone wearing'])} {body}" if body else "A person"


def acc_clause(accs):
    worn = [a for a in accs if a.split()[-1] in WORN]
    carried = [a for a in accs if a not in worn]
    parts = (["wearing " + " and ".join(article(a) for a in worn)] if worn else []) + \
            (["carrying " + " and ".join(article(a) for a in carried)] if carried else [])
    return ", " + ", ".join(parts)


def compose(vocab, lab, accs, target_attrs, rng):
    """lab: {attr: value or None}; accs: accessory phrases (vocab spelling); target_attrs: verified target attrs."""
    top = garment(lab, "top outer color", "top outer type")
    bottom = garment(lab, "bottom color", "bottom type")
    shoes = garment(lab, "shoe color", "shoe type")
    allg = [g for g in (top, bottom, shoes) if g]
    first = [g for g in allg if g[1] & set(target_attrs)]
    rest = [g for g in (top, bottom, shoes) if g and g not in first]
    easy = (first + rest)[:2]
    out = []
    for tier, parts in (("easy", easy), ("medium", allg), ("hard", allg)):
        used = set().union(*(u for _, u in parts)) if parts else set()
        phrases = [p for p, _ in parts]
        acc = accs if tier == "hard" else []
        if tier != "hard" and rng.random() < LIST_SHARE and phrases:
            rng.shuffle(phrases)
            cap = ", ".join(phrases)
        else:
            cap = sentence(phrases, rng)
            if acc:
                cap += acc_clause(acc)
            view = lab.get("viewpoint") if tier == "hard" else None
            if view is not None:
                v = display(view)
                cap = (f"{v.capitalize()} of {cap[0].lower()}{cap[1:]}" if rng.random() < 0.5 else f"{cap}, {v}")
                used.add("viewpoint")
        tv = [vocab.vid(a, lab[a]) if a in used else WILDCARD for a in ATTRS]
        out.append({"query_type": tier, "caption": cap, "text_attr_values": tv, "mentions_accessories": bool(acc)})
    return out
