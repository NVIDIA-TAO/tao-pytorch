# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose one batch of SDG v2 jobs: 4 slots (A top/dress, A+ beige overlay, B bottom color, C shoes, D accessory).

Per slot the category counts follow the remaining quota deficits (largest-remainder rounding). Each slot's list is
shuffled independently (random cross-pairing), then values are swapped between images (which keeps every slot's
counts) until every image carries 2-3 targets and no image has a beige top over beige bottoms.
"""
import collections
import json
import random

from . import prompts as P
from .common import CONFIG

NAT = json.load(open(CONFIG / "natural_dist.json"))
A_TARGETS = ["shirt", "sweater", "cropped jacket"]
C_COLORS = ["grey", "beige", "white", "brown", "green", "black"]
PERSON = {
    "age": ["young adult in their twenties", "adult in their thirties", "middle-aged", "older adult in their sixties"],
    "ethnicity": ["East Asian", "Southeast Asian", "South Asian", "Black", "White", "Hispanic", "Middle Eastern"],
    "build": ["slim", "average", "heavyset", "tall", "short"],
    "hair": ["short dark hair", "long hair", "a ponytail", "curly hair", "grey hair", "short blond hair",
             "a shaved head"],
}


def lr_counts(n, weights):
    """Largest-remainder rounding of n over {category: weight} (weights <= 0 get nothing)."""
    w = {k: max(0.0, float(v)) for k, v in weights.items()}
    tot = sum(w.values())
    if tot == 0 or n == 0:
        return {k: 0 for k in w}
    raw = {k: n * v / tot for k, v in w.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def expand(counts, rng):
    xs = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(xs)
    return xs


def draw(rng, joint, keep):
    """Sample 'type|color' from a joint count table, restricted by keep(type, color)."""
    items = [(k.split("|"), c) for k, c in joint.items() if keep(*k.split("|"))]
    (t, c), = rng.choices([i for i, _ in items], weights=[w for _, w in items])
    return t, c


def n_targets(s):
    return ((s["A"] != "natural_top") + bool(s["Aplus"]) + (s["B"] in ("grey", "beige"))
            + (s["C"] != "natural_shoe") + (s["D"] != "none"))


def is_target(s, slot):
    return {"A": s["A"] != "natural_top", "Aplus": bool(s["Aplus"]), "B": s["B"] in ("grey", "beige"),
            "C": s["C"] != "natural_shoe", "D": s["D"] != "none"}[slot]


def ok(s):
    return not (s["Aplus"] and s["B"] == "beige") and not (s["A"] == "dress" and (s["B"] or s["Aplus"]))


def compose_slots(n, weights, rng, lo=2, hi=3):
    """weights: {'A': {...}, 'Aplus': {'beige': w, 'no': w}, 'B': {...}, 'C': {...}, 'D': {...}} -> n slot dicts."""
    A = expand(lr_counts(n, weights["A"]), rng)
    nondress = [i for i, x in enumerate(A) if x != "dress"]
    B = expand(lr_counts(len(nondress), weights["B"]), rng)
    Ap = expand(lr_counts(len(nondress), weights["Aplus"]), rng)
    C = expand(lr_counts(n, weights["C"]), rng)
    D = expand(lr_counts(n, weights["D"]), rng)
    S = [{"A": A[i], "Aplus": False, "B": None, "C": C[i], "D": D[i]} for i in range(n)]
    for j, i in enumerate(nondress):
        S[i]["B"], S[i]["Aplus"] = B[j], Ap[j] == "beige"
    swappable = ["Aplus", "B", "C", "D", "A"]

    def try_swap(i, j, need_from_i):
        """Move one target from i to j (need_from_i=True) by swapping a slot value; keeps all slot counts."""
        slots = swappable[:]
        rng.shuffle(slots)
        for sl in slots:
            if is_target(S[i], sl) != need_from_i or is_target(S[j], sl) == need_from_i:
                continue
            if sl in ("Aplus", "B") and (S[i]["A"] == "dress" or S[j]["A"] == "dress"):
                continue
            if sl == "A" and "dress" in (S[i]["A"], S[j]["A"]):
                continue
            S[i][sl], S[j][sl] = S[j][sl], S[i][sl]
            if ok(S[i]) and ok(S[j]):
                return True
            S[i][sl], S[j][sl] = S[j][sl], S[i][sl]
        return False

    for i in range(n):  # beige-on-beige conflicts: move the beige bottom elsewhere
        if not ok(S[i]):
            for j in rng.sample(range(n), n):
                if S[j]["A"] != "dress" and not S[j]["Aplus"] and S[j]["B"] != "beige":
                    S[i]["B"], S[j]["B"] = S[j]["B"], S[i]["B"]
                    break
    for _ in range(50 * n):
        cnt = [n_targets(s) for s in S]
        high = [i for i in range(n) if cnt[i] > hi]
        low = [i for i in range(n) if cnt[i] < lo]
        if not high and not low:
            break
        if high:
            i = rng.choice(high)
            pool = [j for j in range(n) if cnt[j] < lo] or [j for j in range(n) if cnt[j] < hi]
            if pool:
                try_swap(i, rng.choice(pool), True)
        if low:
            i = rng.choice(low)
            pool = [j for j in range(n) if cnt[j] > hi] or [j for j in range(n) if cnt[j] > lo]
            if pool:
                try_swap(rng.choice(pool), i, True)
    return S


def values_for(s, rng):
    """Concrete requested values (7 attrs; None = not requested), accessory, prompt pieces for one slot dict."""
    req = {}
    t = s["A"]
    if t == "dress":
        _, dc = draw(rng, NAT["bottom"], lambda ty, c: ty == "dress" and c != "beige")
        req.update({"top outer type": None, "top outer color": None, "bottom type": "dress", "bottom color": dc})
    else:
        if t == "natural_top":
            t, c = draw(rng, NAT["top"], lambda ty, c: ty not in A_TARGETS and c != "beige")
        else:
            _, c = draw(rng, NAT["top"], lambda ty, c, t=t: ty == t and c != "beige")
        if s["Aplus"]:
            c = "beige"
        req.update({"top outer type": t, "top outer color": c})
        if s["B"] in ("grey", "beige"):
            bt, _ = draw(rng, NAT["bottom"], lambda ty, c, col=s["B"]: c == col and ty != "dress")
            req.update({"bottom type": bt, "bottom color": s["B"]})
        else:
            bt, bc = draw(rng, NAT["bottom"], lambda ty, c: ty != "dress" and c not in ("grey", "beige"))
            req.update({"bottom type": bt, "bottom color": bc})
    if s["C"] == "sandals":
        st, sc = draw(rng, NAT["shoe"], lambda ty, c: ty == "sandals")
    elif s["C"] == "natural_shoe":
        st, sc = draw(rng, NAT["shoe"], lambda ty, c: ty != "sandals" and c not in C_COLORS)
    else:
        st, sc = draw(rng, NAT["shoe"], lambda ty, c, col=s["C"]: c == col)
    req.update({"shoe type": st, "shoe color": sc})
    acc = None if s["D"] == "none" else s["D"]
    if acc and "backpack" in acc:
        view = rng.choices(["back view", "side view"], [0.6, 0.4])[0]
    elif acc == "black glasses":
        view = rng.choices(["front view", "side view"], [0.6, 0.4])[0]
    else:
        vp = NAT["viewpoint"]
        view = rng.choices(list(vp), list(vp.values()))[0]
    req["viewpoint"] = view
    return req, acc


def targets_of(s, req):
    out = []
    if s["A"] == "dress":
        out.append(("A", "bottom type", "dress"))
    elif s["A"] != "natural_top":
        out.append(("A", "top outer type", s["A"]))
    if s["Aplus"]:
        out.append(("A+", "top outer color", "beige"))
    if s["B"] in ("grey", "beige"):
        out.append(("B", "bottom color", s["B"]))
    if s["C"] == "sandals":
        out.append(("C", "shoe type", "sandals"))
    elif s["C"] != "natural_shoe":
        out.append(("C", "shoe color", s["C"]))
    if s["D"] != "none":
        out.append(("D", "accessory", s["D"]))
    return out


def build_prompt(s, req, acc, rng):
    fam = rng.choice(list(P.SCENES))
    scene = rng.choice(P.SCENES[fam])
    pitch = rng.randint(18, 35)  # v2 fix 2: 15-17 deg cut feet most often
    light = rng.choice(P.LIGHT_MIXED.get(fam) or (P.LIGHT_IN if fam in P.INDOOR else P.LIGHT_OUT))
    p = {k: rng.choice(v) for k, v in PERSON.items()}
    woman = req["bottom type"] in ("dress", "skirt") or req["top outer type"] == "camisole"
    gender = "woman" if woman else rng.choice(["man", "woman"])
    person = f"{P.a(p['build'])} {p['build']} {p['ethnicity']} {gender}, {p['age']}, with {p['hair']}"
    if req["bottom type"] == "dress":
        c = req["bottom color"]
        clothes = f"{P.a(c)} {c} {P.DRESS}"
    else:
        tt = req["top outer type"]
        key = "sweater_cardigan" if tt == "sweater" and rng.random() < 0.2 else tt
        tc, bc = req["top outer color"], req["bottom color"]
        top = P.TOP[key] if isinstance(P.TOP[key], str) else rng.choice(P.TOP[key])
        clothes = f"{P.a(tc)} {tc} {top}, and {bc} {P.BOTTOM[req['bottom type']]}"
    shoe_c = (rng.choices(list(P.GREY_SHOE_SHADES), list(P.GREY_SHOE_SHADES.values()))[0]
              if req["shoe color"] == "grey" else req["shoe color"])
    shoes = P.SHOE[req["shoe type"]].format(c=shoe_c)
    if acc is None:
        acc_text = P.NO_ACCESSORY
    else:
        col, item = acc.split(" ", 1)
        col = "grey" if col == "gray" else col
        if item == "bag":
            acc_text = "The person " + rng.choice(P.BAG_STYLES).format(c=col) + "."
        elif item == "backpack":
            acc_text = "The person " + P.BACKPACK.format(c=col) + "."
        elif item == "glasses":
            acc_text = "The person " + P.GLASSES + "."
        else:
            acc_text = "The person " + rng.choice(P.HAT_STYLES) + "."
    prompt = (f"CCTV surveillance footage from a security camera above {scene}, {P.pitch_text(pitch)}. "
              f"{light[0].upper() + light[1:]}. A single adult pedestrian is {P.VIEW[req['viewpoint']]}, in the middle "
              "distance, filling about two thirds of the frame height; the whole body is visible from head to "
              "shoes, with the ground visible beneath the feet and clear space above the head and below the feet; "
              "the feet are not cut off. No other person is near the pedestrian. "
              f"The pedestrian is {person}, wearing {clothes}, with {shoes}. {acc_text} {P.STYLE}")
    return prompt, {"scene_family": fam, "scene": scene, "pitch_deg": pitch, "light": light, "person": person}


def plan_batch(n, weights, seed, cand_start, lo=2, hi=3):
    rng = random.Random(seed)
    S = compose_slots(n, weights, rng, lo, hi)
    jobs = []
    for i, s in enumerate(S):
        req, acc = values_for(s, rng)
        prompt, meta = build_prompt(s, req, acc, rng)
        jobs.append({"cand": cand_start + i, "seed": rng.randrange(2**31), "slots": s,
                     "targets": targets_of(s, req), "requested": req, "requested_accessory": acc,
                     "prompt": prompt, **meta})
    return jobs


def summarize(jobs):
    c = collections.Counter(len(j["targets"]) for j in jobs)
    per = collections.Counter(f"{t[0]}:{t[2]}" for j in jobs for t in j["targets"])
    return {"n": len(jobs), "targets_per_image": dict(sorted(c.items())), "per_target": dict(sorted(per.items()))}
