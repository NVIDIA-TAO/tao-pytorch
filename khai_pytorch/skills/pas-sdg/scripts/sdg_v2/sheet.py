# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contact sheet of post-blur CCTV crops with verified labels -> OUT/contact_sheet.jpg.

30 accepted images chosen so every requested target appears at least twice where possible, plus 6 rejected ones
(one per main reject reason). Crops are shown at their real pixels, enlarged with nearest-neighbour to 260 px tall.
Runs where Pillow + DejaVu fonts exist (e.g. the vllm-omni image).
    python3 -m sdg_v2.sheet --out pilot200
"""
import argparse
import json
import random

from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, display, norm

F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f, fb, fh = ImageFont.truetype(F, 13), ImageFont.truetype(FB, 13), ImageFont.truetype(FB, 20)
GREEN, RED, GREY, BLACK = (0, 120, 40), (190, 20, 20), (100, 100, 100), (0, 0, 0)
TH, PW = 260, 250


def wrap(d, text, font, width):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) > width and cur:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


def label_text(lab, accs):
    parts = []
    for ca, ta in (("top outer color", "top outer type"), ("bottom color", "bottom type"),
                   ("shoe color", "shoe type")):
        if lab.get(ta):
            parts.append(" ".join(display(x) for x in (lab.get(ca), lab[ta]) if x))
    parts += accs
    if lab.get("viewpoint"):
        parts.append(display(lab["viewpoint"]))
    return ", ".join(parts)


def tile(img_path, head, lines):
    im = Image.open(img_path).convert("RGB")
    size = f"{im.width}x{im.height}"
    im = im.resize((max(1, round(im.width * TH / im.height)), TH), Image.NEAREST)
    t = Image.new("RGB", (im.width + PW + 12, TH + 8), "white")
    t.paste(im, (4, 4))
    d = ImageDraw.Draw(t)
    y = 4
    for text, font, color in [(head, fb, BLACK), (size, f, GREY)] + lines:
        for ln in wrap(d, text, font, PW - 6):
            if y < TH - 10:
                d.text((im.width + 10, y), ln, font=font, fill=color)
                y += 16
        y += 2
    d.rectangle((0, 0, t.width - 1, t.height - 1), outline=(205, 205, 205))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = ROOT / args.out
    rng = random.Random(args.seed)
    prov = [json.loads(x) for x in open(out / "aug_provenance_sdg_v2.jsonl")]
    rows = {}
    for x in open(out / "train_sdg_v2.jsonl"):
        r = json.loads(x)
        rows.setdefault(r["file_name"], {})[r["query_type"]] = r["caption"]
    # accepted: greedy coverage of target keys
    need = {}
    for p in prov:
        for t in p["targets"]:
            need.setdefault(f"{t['slot']}:{t['value']}", 2)
    pick = []
    order = prov[:]
    rng.shuffle(order)
    for p in order:
        keys = [f"{t['slot']}:{t['value']}" for t in p["targets"] if t["pass"]]
        if any(need.get(k, 0) > 0 for k in keys) and len(pick) < 30:
            pick.append(p)
            for k in keys:
                need[k] = need.get(k, 0) - 1
    pick += [p for p in order if p not in pick][: 30 - len(pick)]
    pick.sort(key=lambda p: p["k"])
    tiles = []
    for p in pick:
        tl = [(("OK " if t["pass"] else "MISS ") + f"{t['slot']}: {t['value']}", f, GREEN if t["pass"] else RED)
              for t in p["targets"]]
        tl += [("verified: " + label_text(p["labels"], p["accessories"]), f, BLACK),
               ("hard: " + rows[p["file_name"]]["hard"], f, GREY),
               (f"{p['scene_family']}, pitch {p['pitch_deg']} deg, q{p['degrade']['jpeg_q']}, "
                f"blur r{p['degrade']['blur_radius']}", f, GREY)]
        tiles.append(tile(out / p["file_name"], f"accepted k={p['k']}", tl))
    # rejected: one per main reason
    rej = []
    for b in json.loads((out / "state.json").read_text())["batches_done"]:
        bd = out / "batches" / f"b{b:04d}"
        jobs = {str(j["cand"]): j for j in json.loads((bd / "jobs.json").read_text())}
        dec = json.loads((bd / "decisions.json").read_text())
        ver = json.loads((bd / "verify.json").read_text())
        for c, d in dec.items():
            if not d["accept"] and (bd / "crops" / f"{c}_cctv.jpg").exists():
                rej.append((bd, jobs[c], d, ver.get(c, {}).get("cctv")))
    want = ["feet_cut", "cropped jacket", "C: grey", "stray_accessory", "dress_not_confirmed", "other_person",
            "requested_accessory_missing"]
    chosen = []
    for w in want:
        for r in rej:
            txt = " ".join(r[2]["reasons"]) + " " + " ".join(
                f"{t['slot']}: {t['value']}" for t in r[2]["targets"] if not t["pass"])
            if w in txt and r not in chosen:
                chosen.append(r)
                break
    for bd, j, d, v in chosen[:6]:
        tl = [(("OK " if t["pass"] else "MISS ") + f"{t['slot']}: {t['value']}", f, GREEN if t["pass"] else RED)
              for t in d["targets"]]
        tl += [("why: " + "; ".join(d["reasons"]), fb, RED)]
        if v and "attributes" in v:
            a = v["attributes"]
            tl.append(("verifier: " + ", ".join(f"{a[x]}" for x in ("top outer color", "top outer type", "bottom color",
                                                                     "bottom type", "shoe color", "shoe type"))
                       + "; " + ", ".join(v.get("accessories", [])), f, GREY))
        tiles.append(tile(bd / "crops" / f"{j['cand']}_cctv.jpg", f"REJECTED cand {j['cand']}", tl))
    cols = 6
    cw = max(t.width for t in tiles)
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cw + 6) + 10, 70 + rows_n * (TH + 14)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"SDG v2 pilot ({args.out}): post-blur CCTV crops (training images) with verified labels", font=fh,
           fill=BLACK)
    d.text((10, 38), "Real pixels, enlarged nearest-neighbour to 260 px tall. Green OK / red MISS = requested target vs "
           "verifier :0.2.0 on this crop. Last row: rejected examples.", font=f, fill=GREY)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (10 + c * (cw + 6), 70 + r * (TH + 14)))
    sheet.save(out / "contact_sheet.jpg", quality=90)
    print(out / "contact_sheet.jpg", sheet.size, "accepted", len(pick), "rejected", len(chosen[:6]))


if __name__ == "__main__":
    main()
