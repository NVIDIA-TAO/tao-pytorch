# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pilot / batch metrics -> OUT/pilot_metrics.json + OUT/pilot_tables.md.

    python3 -m sdg_v2.report --out pilot200
"""
import argparse
import collections
import json

import numpy as np

from . import run
from .common import ATTRS, CALIB, ROOT, norm


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    state = json.loads((out / "state.json").read_text())
    L, M = [], {}
    jobs, dec, ver, fr = [], {}, {}, {}
    for b in state["batches_done"]:
        bd = out / "batches" / f"b{b:04d}"
        jobs += json.loads((bd / "jobs.json").read_text())
        dec.update(json.loads((bd / "decisions.json").read_text()))
        ver.update(json.loads((bd / "verify.json").read_text()))
        fr.update(json.loads((bd / "framing.json").read_text()))
    prov = [json.loads(x) for x in open(out / "aug_provenance_sdg_v2.jsonl")]
    rows = [json.loads(x) for x in open(out / "train_sdg_v2.jsonl")]
    n, acc = len(jobs), sum(d["accept"] for d in dec.values())
    M["generated"], M["accepted"] = n, acc
    L += [f"## Overall", "", f"- Accepted: **{pct(acc, n)}**; JSONL rows: {len(rows)} (3 per image)",
          f"- Verified targets per accepted image: **{np.mean([d['n_pass'] for d in dec.values() if d['accept']]):.2f}**"
          f" (requested per image: {np.mean([len(j['targets']) for j in jobs]):.2f})"]

    # per-target pass rate on crop_cctv (all framed+verified candidates) and on crop_hi (diagnostic)
    per = collections.defaultdict(lambda: [0, 0, 0, 0])  # cctv pass, n, hi pass, n_hi
    for j in jobs:
        c = str(j["cand"])
        v = ver.get(c, {})
        if fr.get(c, {}).get("flags") != [] or "cctv" not in v:
            continue
        for st, off in (("cctv", 0), ("hi", 2)):
            if st in v and "error" not in v[st]:
                res, _ = run.check(j, v[st])
                for r in res:
                    key = f"{r['slot']}: {r['value']}"
                    per[key][off] += r["pass"]
                    per[key][off + 1] += 1
    L += ["", "## Per-target pass rate (verifier on the post-blur crop_cctv; crop_hi for diagnosis only)", "",
          "| Slot: target | crop_cctv pass | crop_hi pass | accepted images with it verified |", "|---|---|---|---|"]
    credited = collections.Counter(k for p in prov for k in p["credited"])
    for key in sorted(per, key=lambda k: ("A A+ B C D".split().index(k.split(":")[0]), k)):
        p = per[key]
        ck = key.replace(": ", ":")
        L.append(f"| {key} | {pct(p[0], p[1])} | {pct(p[2], p[3])} | {credited.get(ck, 0)} |")
    slot = collections.defaultdict(lambda: [0, 0])
    for key, p in per.items():
        s = key.split(":")[0]
        slot[s][0] += p[0]
        slot[s][1] += p[1]
    L += ["", "| Slot | crop_cctv pass |", "|---|---|"] + [f"| {s} | {pct(*slot[s])} |" for s in "A A+ B C D".split()
                                                         if s in slot]
    M["per_target"] = {k: v for k, v in per.items()}

    # reject reasons
    rc = collections.Counter()
    for d in dec.values():
        if not d["accept"]:
            for r in d["reasons"]:
                # patch (e): an image with one target needs only that one, so not "fewer than 2"
                rc[r.split("(")[0].split(":")[0] if not r.startswith("only_") else "too few targets passed"] += 1
    L += ["", "## Reject reasons (an image can have several)", "", "| Reason | Images |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in rc.most_common()]
    stray = collections.Counter(x for d in dec.values() for r in d["reasons"] if r.startswith("stray")
                                for x in r.split(":")[1].split(","))
    L.append(f"\nStray accessory kinds: {dict(stray)}")
    noacc = [j for j in jobs if not j["requested_accessory"] and fr.get(str(j['cand']), {}).get("flags") == []]
    n_stray = sum(any(r.startswith("stray") for r in dec[str(j["cand"])]["reasons"]) for j in noacc)
    L.append(f"Stray major accessory on images whose prompt forbade accessories: {pct(n_stray, len(noacc))}")

    # dress
    dj = [j for j in jobs if j["requested"]["bottom type"] == "dress"]
    dres = collections.Counter()
    tleak = 0
    for j in dj:
        v = ver.get(str(j["cand"]), {}).get("cctv")
        if not v or "error" in v:
            dres["not verified/framing"] += 1
            continue
        dres[f"verifier bottom={norm(v['attributes']['bottom type'])}, one-piece check={v.get('dress_mcq', [None])[0]}"] += 1
        tleak += norm(v["attributes"]["top outer type"]) in ("t shirt", "shirt", "camisole")
    acc_dress = [p for p in prov if norm(p["labels"]["bottom type"]) == "dress"]
    leak_rows = sum(1 for p in acc_dress if p["labels"]["top outer type"] is not None)
    nondress_dress = sum("unrequested_dress" in r for d in dec.values() for r in d["reasons"])
    L += ["", "## Dress", "", f"- Requested: {len(dj)}; accepted: {sum(dec[str(j['cand'])]['accept'] for j in dj)}; "
          f"rejected: {sum(not dec[str(j['cand'])]['accept'] for j in dj)}",
          f"- Verifier answers on requested dresses: {dict(dres)}",
          f"- Verifier called the upper part of a requested dress t-shirt/shirt/camisole: {tleak}/{len(dj)} "
          f"(labels ignore it: accepted dress images with a top label: {leak_rows}/{len(acc_dress)})",
          f"- Non-dress requests rejected because the verifier saw a dress: {nondress_dress}"]

    # labels completeness
    miss = collections.Counter()
    for p in prov:
        for a in ATTRS:
            if p["labels"][a] is None and not (a.startswith("top") and norm(p["labels"]["bottom type"]) == "dress"):
                miss[a] += 1
    L += ["", "## Label completeness (accepted images; label = verifier value on crop_cctv; __missing__ only if unmapped; dress tops excluded)", "",
          "| Attribute | __missing__ |", "|---|---|"] + [f"| {a} | {pct(miss[a], len(prov))} |" for a in ATTRS]

    differ = collections.Counter()
    for p in prov:
        for a in ATTRS:
            r = p["requested"].get(a)
            if r is not None and p["labels"][a] is not None and norm(r) != norm(p["labels"][a]):
                differ[a] += 1
    L += ["", "| Attribute | label differs from the request (verifier value kept) |", "|---|---|"] + \
         [f"| {a} | {pct(differ[a], len(prov))} |" for a in ATTRS]
    cam = collections.Counter()
    for c, vv in ver.items():
        for st, x in vv.items():
            if isinstance(x, dict) and "camera_mcq" in x:
                cam[(st, x["camera_mcq"][0])] += 1
    if cam:
        L += ["", "## Camera device visible in crop (VLM check)", "",
              f"- crop_cctv: yes {cam[('cctv', 'A')]} / {cam[('cctv', 'A')] + cam[('cctv', 'B')]}; "
              f"crop_hi: yes {cam[('hi', 'A')]} / {cam[('hi', 'A')] + cam[('hi', 'B')]}"]
        M["camera_yes"] = {f"{k[0]}:{k[1]}": v for k, v in cam.items()}
    acc_rows = [p for p in prov if p["accessories"]]
    canon = collections.Counter(a for p in prov for a in p["accessories"])
    raw = collections.Counter(a for p in prov for a in p["verifier"].get("accessories", []))
    L += ["", "## Accessory canonicalization", "", f"- verifier phrases: {dict(raw.most_common(15))}",
          f"- exported (canonical vocab phrases): {dict(canon.most_common(15))}"]

    # degradation vs real
    real = json.load(open(CALIB / "real_stats.json"))["ALL (equal per benchmark)"]
    deg = [f["degrade"] for f in fr.values() if "degrade" in f]

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]
    L += ["", "## CCTV degradation vs the 6 real benchmarks (equal weight)", "",
          "| | real p10 / p50 / p90 | v2 crop_cctv p10 / p50 / p90 |", "|---|---|---|"]
    for name, rk, xs in (("height px", "h", [d["height"] for d in deg]),
                         ("sharpness (Laplacian var at 224 px)", "lap_224", [d["lap_224"] for d in deg])):
        L.append(f"| {name} | {real[rk]['p10']} / {real[rk]['p50']} / {real[rk]['p90']} | "
                 f"{q(xs, 10)} / {q(xs, 50)} / {q(xs, 90)} |")
    qs = collections.Counter(d["jpeg_q"] for d in deg)
    L.append(f"| JPEG quality | 75 (4 benchmarks), 95 (ICFG, RSTPReid) | {dict(qs)} |")
    capped = sum(d["height"] < d.get("target_h", d["height"]) for d in deg)
    hi_h = sorted(f["hi_size"][1] for f in fr.values() if "hi_size" in f)
    L.append(f"\ncrop_hi heights (cap for the downscale): p10 {q(hi_h, 10)}, p50 {q(hi_h, 50)}, p90 {q(hi_h, 90)}")

    # timing
    runs = [json.loads(x) for x in open(out / "runs.jsonl")] if (out / "runs.jsonl").exists() else []
    if runs:
        wall = sum(r["wall_s"] for r in runs)
        busy = collections.Counter()
        for r in runs:
            busy.update(r["stage_busy_s"])
        gen_s = busy["generate"]
        gpus = state["timing"][0]["generate"].get("urls", 6)
        rate = acc / n
        L += ["", "## Timing (pipelined stages)", "",
              f"- Wall clock: {wall:.0f} s for {n} candidates; stage busy time: "
              + ", ".join(f"{k} {v:.0f} s" for k, v in busy.items()),
              f"- Generation: {n / gen_s:.2f} img/s on {gpus} GPUs ({n / gen_s / gpus:.2f} per GPU)",
              f"- Acceptance {rate:.1%} -> {30000 / rate:,.0f} candidates for 30,000 accepted"]
        M.update(gen_img_s=n / gen_s, gpus=gpus, wall_s=wall, busy=busy)
    rate = acc / n
    M.update(acceptance=rate, reject_reasons=rc)
    (out / "pilot_tables.md").write_text("\n".join(L) + "\n")
    (out / "pilot_metrics.json").write_text(json.dumps(M, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
