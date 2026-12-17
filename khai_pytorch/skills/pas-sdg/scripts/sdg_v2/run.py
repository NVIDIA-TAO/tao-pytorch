# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SDG v2 driver: resumable, pipelined batches.

Three stages run concurrently on different batches (fix 4):
  [generate]  plan batch b+2 and generate its images      (generator: any OpenAI-style images API, see generators.py)
  [prepare]   detect people (warm RF-DETR container) + crop + calibrated CCTV degradation of batch b+1
  [verify]    verifier on crop_cctv, accept, export JSONL rows, checkpoint state.json for batch b (strictly in order)

    # 150-candidate check, batches of 50 (quotas scaled to the batch), crop_hi also verified for diagnostics
    PAS_API_KEY=... python3 -m sdg_v2.run --out pilot150_v2 --pilot 150 --batch-size 50 --diag-hi --camera-check
    # milestone run (resumable; re-run the same command to continue)
    PAS_API_KEY=... python3 -m sdg_v2.run --out full --milestone 30000 --generator "images-api=URL;concurrency=64"

state.json is written after every exported batch (default 500 candidates). OUT/train_sdg_v2.jsonl and
OUT/aug_provenance_sdg_v2.jsonl are rebuilt from the per-batch files, so a crash only re-runs unfinished batches with
the same seeds and the same k numbering. Candidate ids are b * batch_size + i.
"""
import argparse
import base64
import collections
import json
import math
import os
import queue
import random
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from . import captions, plan
from .common import ATTRS, ROOT, Vocab, acc_key, canonical_accessory, kind_of, load_quotas, norm
from .degrade import degrade
from .generators import make_generator

VOCAB = Vocab()
Q = load_quotas()
DETECTOR_IMAGE = "cdf-pas-detector:0.1.0"
RFDETR_DIR = os.environ.get("SDG_RFDETR_DIR", "/root/pas-pseudo-labeling/data/models/rfdetr")  # rf-detr-base.pth
DRESS_OUTER_TYPES = {"cropped jacket", "knee length coat", "hoodie", "sweater"}


def post_json(url, body, headers=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "User-Agent": "sdg-v2", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ----------------------------------------------------------------------------------------------- prepare stage
class Detector:
    """One warm RF-DETR container for the whole run; batches are handed over through request files."""

    def __init__(self, out, gpu):
        self.out, self.name = out, f"sdg-v2-det-{out.name}"
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", self.name, "--gpus", f'"device={gpu}"', "--user", "0",
                        "-v", f"{out}:/w", "-v", f"{RFDETR_DIR}:/m:ro", "-v", f"{ROOT / 'sdg_v2'}:/code:ro",
                        "--entrypoint", "/opt/nvidia/nvidia_entrypoint.sh", DETECTOR_IMAGE,
                        "python", "/code/detect_rfdetr.py", "--serve", "/w"], check=True, capture_output=True)

    def run(self, bdir):
        done = bdir / "detect.done"
        if done.exists() and (bdir / "dets.json").exists():
            dets = json.loads((bdir / "dets.json").read_text())
            if len(dets) >= len(list((bdir / "raw").glob("*.png"))):
                return
        done.unlink(missing_ok=True)
        (bdir / "detect.request").write_text("1")
        while not done.exists():
            st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name], capture_output=True,
                                text=True).stdout.strip()
            if st != "true":
                raise RuntimeError("detector container stopped: " + subprocess.run(
                    ["docker", "logs", "--tail", "20", self.name], capture_output=True, text=True).stderr)
            time.sleep(0.5)

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)


def crop_and_degrade(bdir, jobs, seed, other_person=0.5):
    # Patch (f), skill pas-sdg: other_person = the confidence a second box needs for the other_person gate (0.5 as
    # before; PeopleNet scores a partly hidden bystander lower than Faster R-CNN, so its domain config sets 0.3).
    dets = json.loads((bdir / "dets.json").read_text())
    framing_path = bdir / "framing.json"
    framing = json.loads(framing_path.read_text()) if framing_path.exists() else {}
    (bdir / "crops").mkdir(exist_ok=True)
    for j in jobs:
        c = str(j["cand"])
        if c in framing or c not in dets:
            continue
        d = dets[c]
        W, H = d["size"]
        if not d["persons"]:
            framing[c] = {"flags": ["no_person"]}
            continue
        x1, y1, x2, y2 = d["persons"][0]["xyxy"]
        flags = (["feet_cut"] if y2 >= H - 3 else []) + (["head_cut"] if y1 <= 3 else [])
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1, cx2, cy2 = max(0, x1 - .04 * bw), max(0, y1 - .04 * bh), min(W, x2 + .04 * bw), min(H, y2 + .04 * bh)
        for o in d["persons"][1:]:
            ox1, oy1, ox2, oy2 = o["xyxy"]
            inter = max(0, min(ox2, cx2) - max(ox1, cx1)) * max(0, min(oy2, cy2) - max(oy1, cy1))
            if o["conf"] >= other_person and inter >= 0.25 * (ox2 - ox1) * (oy2 - oy1):
                flags.append("other_person")
                break
        hi = Image.open(bdir / "raw" / f"{c}.png").convert("RGB").crop(tuple(round(v) for v in (cx1, cy1, cx2, cy2)))
        hi.save(bdir / "crops" / f"{c}_hi.jpg", quality=95)
        data, params = degrade(hi, random.Random(seed * 1_000_003 + j["cand"]))
        (bdir / "crops" / f"{c}_cctv.jpg").write_bytes(data)
        framing[c] = {"flags": flags, "box": [x1, y1, x2, y2], "hi_size": list(hi.size),
                      "person_h_frac": round(bh / H, 3), "degrade": params}
    framing_path.write_text(json.dumps(framing))
    return framing


# ----------------------------------------------------------------------------------------------- verify stage
DRESS_Q = ("The image is a crop of one pedestrian from a surveillance camera. What is the person wearing on the "
           "body? Answer with the letter only.\nA. a one-piece dress (a single garment from the shoulders down past "
           "the hips)\nB. a separate top and a skirt\nC. a separate top and trousers or shorts\nD. cannot tell\n"
           "Answer:")
OUTER_Q = ("The image is a crop of one pedestrian from a surveillance camera. Is a jacket, coat or cardigan worn "
           "over the person's clothes? Answer with the letter only.\nA. yes\nB. no\nAnswer:")
# Dedicated cropped-jacket check (the verifier has no plain "jacket" option and calls hood-free bombers / denim /
# leather jackets "hoodie" or "shirt"). A = confirmed; anything else rejects a cropped-jacket-targeted candidate.
JACKET_Q = ("The image is a crop of one pedestrian from a surveillance camera. What is the person's outermost top "
            "garment? Answer with the letter only.\nA. a jacket WITHOUT a hood that ends at or near the waist (for "
            "example a denim, leather or bomber jacket)\nB. a hoodie, or any jacket with a hood\nC. a long coat "
            "reaching the thighs or knees\nD. a shirt, t-shirt or sweater with no jacket over it\nE. cannot tell\n"
            "Answer:")
CAMERA_Q = ("Is a security camera device (for example a dome camera or a bullet camera) visible anywhere in this "
            "image? Answer with the letter only.\nA. yes\nB. no\nAnswer:")


def mcq(vlm, img_b64, text, letters):
    """One letter-answer question to the follow-up VLM: vlm = (url, model, key or None). Skill pas-sdg: the key is
    the VLM's own (--vlm-key-env), never the verifier's. Patch (d): a VLM that returns no logprobs (a hosted model
    that ignores them) answers with its reply's letter, its probability None."""
    url, model, key = vlm
    body = {"model": model, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}},
                {"type": "text", "text": text}]}]}
    r = post_json(url + "/v1/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else None)
    choice = r["choices"][0]
    content = (choice.get("logprobs") or {}).get("content")
    if not content:
        tok = ((choice.get("message") or {}).get("content") or "").strip().rstrip(".")
        return (tok, None) if tok in letters else (None, 0.0)
    for t in content[0]["top_logprobs"]:
        tok = t["token"].strip().rstrip(".")
        if tok in letters:
            return tok, round(math.exp(t["logprob"]), 4)
    return None, 0.0


# Patch (d), skill pas-sdg: a chat VLM as the verifier (--verify-model), asked for what /v1/verify_pas returns.
VERIFY_PROMPT = (
    "This is a CCTV crop of one pedestrian. Label the person for a person attribute search dataset.\n"
    "For each attribute give exactly one value from its list, or null when you cannot tell:\n{attributes}\n"
    "Also list every accessory the person carries or wears (such as a bag, backpack, hat, glasses, umbrella, phone "
    "or suitcase), each as a short phrase '<color> <item>', for example 'black backpack', 'white bag', 'blue hat'; "
    "an empty list when there is none.\n"
    'Reply with JSON only: {{"attributes": {{"<attribute>": "<value or null>"}}, "accessories": ["<phrase>"]}}')


def vlm_verify(verifier, img_b64):
    """The verifier's answer from a chat VLM: verifier = (url, model, key or None), the key the verifier's own. The
    shape /v1/verify_pas returns: {"attributes": {attr: value or None}, "accessories": [phrase]}; a value outside
    the attribute's vocabulary is labelled missing (labels_for). Raises on a reply that holds no JSON object."""
    url, model, key = verifier
    lists = "\n".join(f"- {attr}: " + ", ".join(v for v in VOCAB.values[attr] if v != "__missing__")
                      for attr in ATTRS)
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}},
        {"type": "text", "text": VERIFY_PROMPT.format(attributes=lists)}]}]}
    r = post_json(url + "/v1/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else None)
    text = r["choices"][0]["message"]["content"] or ""
    answer = json.loads(text[text.find("{"):text.rfind("}") + 1])
    attributes = answer.get("attributes") or {}
    return {"attributes": {attr: attributes.get(attr) for attr in ATTRS},
            "accessories": [phrase for phrase in answer.get("accessories") or [] if isinstance(phrase, str)]}


def verify(bdir, jobs, framing, args, key, workers=32):
    """Skill pas-sdg: ``key`` is the verifier's (None: it takes none); the VLM gets its own (--vlm-key-env)."""
    vlm = (args.vlm_url, args.vlm_model, os.environ[args.vlm_key_env] if args.vlm_key_env else None)
    vpath = bdir / "verify.json"
    res = json.loads(vpath.read_text()) if vpath.exists() else {}
    tasks = [(str(j["cand"]), st, j) for j in jobs if "degrade" in framing.get(str(j["cand"]), {})
             for st in (["cctv", "hi"] if args.diag_hi else ["cctv"]) if st not in res.get(str(j["cand"]), {})]

    def one(t):
        c, st, j = t
        b64 = base64.b64encode((bdir / "crops" / f"{c}_{st}.jpg").read_bytes()).decode()
        try:
            if args.verify_model:  # patch (d): a chat VLM labels the crop
                out = vlm_verify((args.verify_url, args.verify_model, key), b64)
            else:
                out = post_json(args.verify_url + "/v1/verify_pas", {"image": b64, "mode": "json"},
                                {"Authorization": f"Bearer {key}"} if key else None)
            if j["requested"]["bottom type"] == "dress" or norm(out["attributes"]["bottom type"]) == "dress":
                out["dress_mcq"] = mcq(vlm, b64, DRESS_Q, "ABCD")
                out["outer_mcq"] = mcq(vlm, b64, OUTER_Q, "AB")
            if j["slots"]["A"] == "cropped jacket":
                out["jacket_mcq"] = mcq(vlm, b64, JACKET_Q, "ABCDE")
            if args.camera_check:
                out["camera_mcq"] = mcq(vlm, b64, CAMERA_Q, "AB")
            return c, st, out
        except Exception as e:  # noqa: BLE001
            return c, st, {"error": repr(e)[:300]}

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for c, st, out in ex.map(one, tasks):
            res.setdefault(c, {})[st] = out
    vpath.write_text(json.dumps(res))
    return res, {"calls": len(tasks), "seconds": round(time.time() - t0, 1)}


def acc_match(accs, phrase):
    kind, color = kind_of(phrase), acc_key(phrase).split()[0]
    for a in accs:
        if kind_of(a) == kind and color in acc_key(a).split():
            return a
    return None


def check(j, v):
    """Per-target pass/fail and contradictions for one job given verifier output v (on crop_cctv)."""
    a = {k: norm(x) for k, x in v["attributes"].items()}
    accs = v.get("accessories", [])
    dress_letter = (v.get("dress_mcq") or [None])[0]
    res = []
    for slot, attr, val in j["targets"]:
        if attr == "accessory":
            ok = acc_match(accs, val) is not None
        elif val == "dress":
            ok = a["bottom type"] == "dress" and dress_letter == "A"
        elif val == "cropped jacket":
            ok = (v.get("jacket_mcq") or [None])[0] == "A"
        else:
            ok = a[attr] == norm(val)
        res.append({"slot": slot, "attr": attr, "value": val, "pass": bool(ok)})
    contra = []
    dress_req = j["requested"]["bottom type"] == "dress"
    if dress_req and not any(r["pass"] for r in res if r["value"] == "dress"):
        contra.append(f"dress_not_confirmed(mcq={dress_letter},bottom={a['bottom type']})")
    if j["slots"]["A"] == "cropped jacket" and not any(r["pass"] for r in res if r["value"] == "cropped jacket"):
        contra.append(f"cropped_jacket_not_confirmed(check={(v.get('jacket_mcq') or [None])[0]},"
                      f"verifier={a['top outer type']})")  # hard guard: no partial-pass acceptance
    if not dress_req and (a["bottom type"] == "dress" or dress_letter == "A"):
        contra.append("unrequested_dress")
    want = kind_of(j["requested_accessory"]) if j["requested_accessory"] else None
    stray = sorted({kind_of(x) for x in accs if kind_of(x) and kind_of(x) != want})
    if stray and Q["acceptance"]["reject_on_unrequested_major_accessory"]:
        contra.append("stray_accessory:" + ",".join(stray))
    if want and Q["acceptance"]["reject_missing_requested_accessory"] and \
            not any(r["pass"] for r in res if r["attr"] == "accessory"):
        contra.append("requested_accessory_missing")
    return res, contra


def labels_for(v, j):
    """v2 fix 5: label = the verifier's own normalized vocab value on crop_cctv for every attribute; __missing__ only
    when its answer is absent or not in the vocabulary. Kept rule: on a dress, the upper part is NOT labeled (the
    verifier calls it t-shirt) unless a distinct outer layer is worn (outer-layer check = yes and the verifier's top
    type is an outer garment). Cropped-jacket targets confirmed by the jacket check are labeled cropped jacket
    (unconfirmed ones never reach export: hard guard in check()). Accessories: every verifier phrase, canonicalized, that exists in the vocab."""
    lab = {}
    for attr in ATTRS:
        val = v["attributes"].get(attr)
        i = VOCAB.vid(attr, val) if val is not None else None
        lab[attr] = VOCAB.values[attr][i] if i else None
    if j["slots"]["A"] == "cropped jacket" and (v.get("jacket_mcq") or [None])[0] == "A":
        lab["top outer type"] = VOCAB.values["top outer type"][VOCAB.vid("top outer type", "cropped jacket")]
    if norm(lab["bottom type"]) == "dress":
        outer = (v.get("outer_mcq") or [None])[0] == "A" and norm(lab["top outer type"]) in DRESS_OUTER_TYPES
        if not outer:
            lab["top outer type"] = lab["top outer color"] = None
    accs = []
    for p in v.get("accessories", []):
        c = canonical_accessory(p, VOCAB)
        if c and c not in accs:
            accs.append(c)
    return lab, accs


def decide(j, framing, ver):
    c = str(j["cand"])
    fr = framing.get(c, {"flags": ["not_generated"]})
    v = (ver.get(c) or {}).get("cctv")
    if fr["flags"] or not v or "error" in v:
        return {"accept": False, "reasons": fr["flags"] or ["verify_error" if v else "not_verified"],
                "targets": [], "n_pass": 0}
    res, contra = check(j, v)
    n_pass = sum(r["pass"] for r in res)
    reasons = list(contra)
    # Patch (e), skill pas-sdg: an image passes min_targets_pass of its targets, or all of them when it has fewer (a
    # quota plan with one slot gives every image one target); an image without a target still fails.
    if n_pass < min(Q["acceptance"]["min_targets_pass"], max(len(res), 1)):
        reasons.append(f"only_{n_pass}_of_{len(res)}_targets")
    if Q["acceptance"]["require_slot_A_or_C_pass"] and not any(r["pass"] for r in res if r["slot"] in ("A", "C")):
        reasons.append("no_slot_A_or_C_pass")
    return {"accept": not reasons, "reasons": reasons, "targets": res, "n_pass": n_pass}


def credit_keys(lab, accs, j):
    """Quota keys an accepted image counts toward, from its verified labels."""
    keys = []
    tt, bt = norm(lab["top outer type"]), norm(lab["bottom type"])
    if tt in plan.A_TARGETS:
        keys.append(f"A:{tt}")
    if bt == "dress":
        keys.append("A:dress")
    if j["slots"]["A"] == "natural_top" and tt and tt not in plan.A_TARGETS:
        keys.append("A:natural_top")
    if norm(lab["top outer color"]) == "beige":
        keys.append("A+:beige")
    bc = norm(lab["bottom color"])
    if bc in ("grey", "beige"):
        keys.append(f"B:{bc}")
    if j["slots"]["B"] == "natural_bottom" and bc and bc not in ("grey", "beige"):
        keys.append("B:natural_bottom")
    sc = norm(lab["shoe color"])
    if sc in plan.C_COLORS:
        keys.append(f"C:{sc}")
    if norm(lab["shoe type"]) == "sandals":
        keys.append("C:sandals")
    if j["slots"]["C"] == "natural_shoe" and sc and sc not in plan.C_COLORS:
        keys.append("C:natural_shoe")
    for a in accs:
        if a in Q["slot_D"]:
            keys.append(f"D:{a}")
    if not j["requested_accessory"]:
        keys.append("D:none")
    return keys


def row(k, cap, ids, acc_ids):
    name = f"synthetic_zimage_v2__{k:05d}_vtle_aug{k}"
    t = cap["query_type"]
    return {"sample_id": f"p_vtlesdgv2_{k:07d}_{t[0]}", "file_name": f"images_vtle_sdg_v2/sdg_v2_{k:05d}.jpg",
            "identity": name, "caption": cap["caption"], "query_type": t, "dataset": "NV_Internal_V2",
            "person_id": name, "image_attr_values": ids, "text_attr_values": cap["text_attr_values"],
            "image_accessory_ids": acc_ids,
            "text_accessory_ids": acc_ids if (t == "hard" and cap["mentions_accessories"]) else [],
            "is_augmented": True}


def export(out, bdir, b, jobs, framing, ver, decisions, k0, seed):
    img_dir = out / "images_vtle_sdg_v2"
    img_dir.mkdir(exist_ok=True)
    rows, prov, credits, k = [], [], collections.Counter(), k0
    rng = random.Random(seed + 99)
    for j in jobs:
        d = decisions[str(j["cand"])]
        if not d["accept"]:
            continue
        v = ver[str(j["cand"])]["cctv"]
        lab, accs = labels_for(v, j)
        ids = VOCAB.encode(lab)
        acc_ids = sorted({VOCAB.acc_id(a) for a in accs})
        target_attrs = [r["attr"] for r in d["targets"] if r["pass"] and r["attr"] != "accessory"]
        caps = captions.compose(VOCAB, lab, [VOCAB.acc_names[i] for i in acc_ids], target_attrs, rng)
        for cp in caps:  # text side never disagrees with the image side
            assert all(t == -1 or t == i for t, i in zip(cp["text_attr_values"], ids)), (cp, ids)
        shutil.copyfile(bdir / "crops" / f"{j['cand']}_cctv.jpg", img_dir / f"sdg_v2_{k:05d}.jpg")
        rows += [row(k, cp, ids, acc_ids) for cp in caps]
        keys = credit_keys(lab, accs, j)
        credits.update(keys)
        prov.append({"k": k, "file_name": f"images_vtle_sdg_v2/sdg_v2_{k:05d}.jpg", "batch": b, "cand": j["cand"],
                     "seed": j["seed"], "prompt": j["prompt"], "slots": j["slots"], "targets": d["targets"],
                     "requested": j["requested"], "requested_accessory": j["requested_accessory"],
                     "verifier": v, "labels": lab, "accessories": accs, "credited": keys,
                     "scene_family": j["scene_family"], "pitch_deg": j["pitch_deg"], "light": j["light"],
                     "person": j["person"], "degrade": framing[str(j["cand"])]["degrade"]})
        k += 1
    for name, data in (("rows.jsonl", rows), ("provenance.jsonl", prov)):
        (bdir / name).write_text("".join(json.dumps(x) + "\n" for x in data))
    return k, credits


def rebuild_master(out, state):
    for name, master in (("rows.jsonl", "train_sdg_v2.jsonl"), ("provenance.jsonl", "aug_provenance_sdg_v2.jsonl")):
        tmp = out / (master + ".tmp")
        with open(tmp, "w") as f:
            for b in state["batches_done"]:
                f.write((out / "batches" / f"b{b:04d}" / name).read_text())
        os.replace(tmp, out / master)


# ----------------------------------------------------------------------------------------------- planning weights
def batch_weights(state, pilot):
    """Slot category weights: remaining quota deficits, inflated by 1/observed pass rate (after 50+ planned)."""
    cr, hist = state["credits"], state["planned"]

    def w(slot, quotas):
        out = {}
        for cat, q in quotas.items():
            key = f"{slot}:{cat}"
            if pilot:
                out[cat] = q
                continue
            rate = cr.get(key, 0) / hist[key] if hist.get(key, 0) >= 50 else 0.8
            out[cat] = max(0, q - cr.get(key, 0)) / max(0.2, rate)
        return out

    nondress = Q["milestone"] - Q["slot_A"]["dress"]
    rest = nondress - Q["slot_A_plus"]["beige"]
    return {"A": w("A", Q["slot_A"]), "B": w("B", Q["slot_B"]), "C": w("C", Q["slot_C"]), "D": w("D", Q["slot_D"]),
            "Aplus": {"beige": w("A+", Q["slot_A_plus"])["beige"],
                      "no": rest if pilot else max(1, rest - (state["accepted"] - cr.get("A+:beige", 0)))}}


# ----------------------------------------------------------------------------------------------- pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder under sdg30k_v2/")
    ap.add_argument("--pilot", type=int, help="stop after this many candidates (quotas scaled to each batch)")
    ap.add_argument("--milestone", type=int, default=Q["milestone"])
    ap.add_argument("--batch-size", type=int, default=Q["batch_size"])
    ap.add_argument("--generator", default="images-api=" + ",".join(f"http://127.0.0.1:{8220 + g}" for g in range(2, 8))
                    + ";concurrency=2", help="see generators.make_generator")
    ap.add_argument("--gen-size", default="576x1024")
    ap.add_argument("--verify-url", default="http://127.0.0.1:8091")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8093")
    # Patch (c), skill pas-sdg: every service gets only its own key; an empty env name = the service takes none.
    ap.add_argument("--verify-key-env", default="PAS_API_KEY", help="env var of the verifier's key ('' = none)")
    # Patch (d), skill pas-sdg: '' = the verifier is a /v1/verify_pas service; a model = a chat VLM asked for it.
    ap.add_argument("--verify-model", default="", help="the verifier's chat VLM model ('' = a /v1/verify_pas service)")
    ap.add_argument("--vlm-model", default="qwen3-vl-30b", help="the model the follow-up VLM is asked for")
    ap.add_argument("--vlm-key-env", default="", help="env var of the follow-up VLM's key ('' = none)")
    ap.add_argument("--det-gpu", default="1")
    # Patch (b), skill pas-sdg: rfdetr = original warm cdf-pas-detector:0.1.0 container (threshold 0.3, fixed in
    # detect_rfdetr.py); fasterrcnn = in-process torchvision Faster R-CNN v2 COCO (detect_fasterrcnn.py).
    # Patch (f): peoplenet = in-process NVIDIA TAO PeopleNet ONNX on onnxruntime's CPU (detect_peoplenet.py).
    ap.add_argument("--detector-backend", choices=["rfdetr", "fasterrcnn", "peoplenet"], default="rfdetr")
    ap.add_argument("--det-score", type=float, default=0.7, help="fasterrcnn/peoplenet primary-subject score threshold")
    ap.add_argument("--det-bystander-score", type=float, default=0.45,
                    help="fasterrcnn/peoplenet: also keep person boxes >= this for the other_person gate")
    ap.add_argument("--det-weights", default=None, help="fasterrcnn checkpoint (default: SDG_FRCNN_WEIGHTS or the local COCO checkpoint)")
    ap.add_argument("--det-model", default=None, help="peoplenet ONNX file (default: SDG_PEOPLENET_MODEL)")
    ap.add_argument("--det-other-person", type=float, default=0.5,
                    help="the confidence a second person box needs to flag other_person")
    ap.add_argument("--diag-hi", action="store_true", help="also verify crop_hi (diagnostics only)")
    ap.add_argument("--camera-check", action="store_true", help="ask the VLM whether a camera device is visible")
    ap.add_argument("--weights-json", help="fixed slot weights for every batch (targeted checks), overrides quotas")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    key = os.environ[args.verify_key_env] if args.verify_key_env else None
    out = ROOT / args.out
    (out / "batches").mkdir(parents=True, exist_ok=True)
    sp = out / "state.json"
    state = json.loads(sp.read_text()) if sp.exists() else {
        "batches_done": [], "next_k": 0, "accepted": 0, "generated": 0, "credits": {}, "planned": {}, "timing": [],
        "batch_size": args.batch_size}
    assert state.get("batch_size", args.batch_size) == args.batch_size, "batch size must not change on resume"
    gen = make_generator(args.generator, args.gen_size)
    lock, stop, errors = threading.Lock(), threading.Event(), []
    q_prep, q_ver = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    t_start = time.time()
    busy = collections.Counter()

    def want_more(b):
        if args.pilot:
            return b * args.batch_size < args.pilot
        with lock:
            rate = state["accepted"] / state["generated"] if state["generated"] else 0.7
            in_flight = b - len(state["batches_done"])
            return state["accepted"] + in_flight * args.batch_size * rate < args.milestone

    def guard(fn):
        def wrapped():
            try:
                fn()
            except Exception:  # noqa: BLE001
                errors.append(traceback.format_exc())
                stop.set()
        return wrapped

    @guard
    def stage_generate():
        b = len(state["batches_done"])
        while not stop.is_set() and want_more(b):
            bdir = out / "batches" / f"b{b:04d}"
            bdir.mkdir(exist_ok=True)
            jp = bdir / "jobs.json"
            if jp.exists():
                jobs = json.loads(jp.read_text())
            else:
                n = min(args.batch_size, args.pilot - b * args.batch_size) if args.pilot else args.batch_size
                with lock:
                    w = (json.load(open(args.weights_json)) if args.weights_json
                         else batch_weights(state, bool(args.pilot)))
                jobs = plan.plan_batch(n, w, args.seed + b, b * args.batch_size)
                jp.write_text(json.dumps(jobs))
            t = time.time()
            g = gen.generate_batch(jobs, bdir / "raw")
            busy["generate"] += time.time() - t
            q_prep.put((b, bdir, jobs, {"generate": g}))
            b += 1
        q_prep.put(None)

    @guard
    def stage_prepare():
        if args.detector_backend == "fasterrcnn":  # patch (b)
            from .detect_fasterrcnn import DEFAULT_WEIGHTS, FasterRCNNDetector
            det = FasterRCNNDetector(args.det_gpu, args.det_weights or DEFAULT_WEIGHTS, args.det_score,
                                     args.det_bystander_score)
        elif args.detector_backend == "peoplenet":  # patch (f)
            from .detect_peoplenet import DEFAULT_MODEL, PeopleNetDetector
            det = PeopleNetDetector(args.det_model or DEFAULT_MODEL, args.det_score, args.det_bystander_score)
        else:
            det = Detector(out, args.det_gpu)
        try:
            while not stop.is_set():
                item = q_prep.get()
                if item is None:
                    break
                b, bdir, jobs, T = item
                t = time.time()
                det.run(bdir)
                T["detect_s"] = round(time.time() - t, 1)
                t2 = time.time()
                framing = crop_and_degrade(bdir, jobs, args.seed + b, args.det_other_person)
                T["crop_degrade_s"] = round(time.time() - t2, 1)
                busy["prepare"] += time.time() - t
                q_ver.put((b, bdir, jobs, framing, T))
        finally:
            det.stop()
            q_ver.put(None)

    @guard
    def stage_verify():
        while not stop.is_set():
            item = q_ver.get()
            if item is None:
                break
            b, bdir, jobs, framing, T = item
            t = time.time()
            ver, T["verify"] = verify(bdir, jobs, framing, args, key)
            decisions = {str(j["cand"]): decide(j, framing, ver) for j in jobs}
            (bdir / "decisions.json").write_text(json.dumps(decisions))
            k_next, credits = export(out, bdir, b, jobs, framing, ver, decisions, state["next_k"], args.seed + b)
            busy["verify_export"] += time.time() - t
            planned = collections.Counter(f"{x[0]}:{x[2]}" for j in jobs for x in j["targets"])
            planned.update(f"{s}:{j['slots'][s]}" for j in jobs for s in "ABCD"
                           if j["slots"][s] in ("natural_top", "natural_bottom", "natural_shoe", "none"))
            with lock:
                for k_, v_ in planned.items():
                    state["planned"][k_] = state["planned"].get(k_, 0) + v_
                for k_, v_ in credits.items():
                    state["credits"][k_] = state["credits"].get(k_, 0) + v_
                T.update(batch=b, n=len(jobs), accepted=k_next - state["next_k"],
                         done_at_s=round(time.time() - t_start, 1))
                state.update(next_k=k_next, accepted=k_next, generated=state["generated"] + len(jobs))
                state["batches_done"].append(b)
                state["timing"].append(T)
                tmp = out / "state.json.tmp"
                tmp.write_text(json.dumps(state, indent=1))
                os.replace(tmp, sp)
                rebuild_master(out, state)
            print(json.dumps({k_: T[k_] for k_ in ("batch", "n", "accepted", "done_at_s")}), flush=True)

    threads = [threading.Thread(target=f) for f in (stage_generate, stage_prepare, stage_verify)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.time() - t_start
    run_log = {"wall_s": round(wall, 1), "stage_busy_s": {k: round(v, 1) for k, v in busy.items()},
               "batches": len(state["batches_done"]), "accepted": state["accepted"], "errors": errors}
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(run_log) + "\n")
    print(json.dumps(run_log, indent=1))
    if errors:
        raise SystemExit("stage failed:\n" + errors[0])


if __name__ == "__main__":
    main()
