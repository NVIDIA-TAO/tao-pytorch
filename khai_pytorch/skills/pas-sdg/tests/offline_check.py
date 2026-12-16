#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for pas-sdg (no network, CPU only). Writes only under WORK (default: a new temp folder).

    python3 tests/offline_check.py [WORK] [--person-image IMG]

Uses $SDG_META_DIR if set, else a small fixture vocabulary written under WORK. Checks that need numpy + Pillow
(planner), onnxruntime + the PeopleNet ONNX file ($SDG_PEOPLENET_MODEL) or torch + torchvision + the Faster R-CNN
weights ($SDG_FRCNN_WEIGHTS or the torchvision cache) are reported as SKIP when those are missing; every other check
runs on a bare Python 3.
"""
import argparse
import json
import os
import pathlib
import py_compile
import subprocess
import sys
import tempfile

SKILL = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = SKILL / "scripts"
PY = sys.executable
OK = []
SKIPS = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def skip(name, why):
    SKIPS.append(name)
    print(f"[SKIP] {name}: {why}", flush=True)


def has(*mods):
    try:
        for m in mods:
            __import__(m)
        return True
    except ImportError:
        return False


def fixture_vocab(dst):
    """Minimal vocab in the PAS format (enough for the planner and Vocab(); ids are NOT the real ones)."""
    vals = {"top outer color": ["beige", "black", "blue", "white", "grey"],
            "top outer type": ["shirt", "sweater", "cropped jacket", "t shirt", "hoodie", "robe"],
            "bottom color": ["beige", "black", "blue", "grey", "white"],
            "bottom type": ["pants", "jeans", "shorts", "skirt", "dress", "leggings"],
            "shoe color": ["black", "white", "beige", "brown", "grey", "green"],
            "shoe type": ["sneakers", "sandals", "boots"],
            "viewpoint": ["front view", "back view", "side view"]}
    attrs = list(vals)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "attribute_vocab.json").write_text(json.dumps(
        {"attributes": attrs, "id_to_value": {a: ["__missing__"] + v for a, v in vals.items()}}))
    acc = ["__none__", "black bag", "white bag", "black backpack", "black glasses", "black hat"]
    (dst / "accessory_vocab.json").write_text(json.dumps(
        {"id_to_value": acc, "value_to_id": {v: i for i, v in enumerate(acc)}}))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", nargs="?", help="scratch folder (default: new temp folder)")
    ap.add_argument("--person-image")
    a = ap.parse_args()
    work = pathlib.Path(a.work or tempfile.mkdtemp(prefix="pas_sdg_offline_")).resolve()
    print(f"work dir: {work}")
    work.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PAS_API_KEY",)}
    vocab_dir = os.environ.get("SDG_META_DIR")
    if not vocab_dir or not (pathlib.Path(vocab_dir) / "attribute_vocab.json").is_file():
        vocab_dir = str(fixture_vocab(work / "fixture_vocab"))
        print(f"SDG_META_DIR not set: using fixture vocabulary {vocab_dir}")
    env["SDG_META_DIR"] = vocab_dir

    # 1) compile + CLI
    files = sorted(SCRIPTS.rglob("*.py")) + [pathlib.Path(__file__)]
    bad = []
    for f in files:
        try:
            py_compile.compile(str(f), cfile=str(work / "pyc" / (f.name + "c")), doraise=True)  # keep the skill tree clean
        except py_compile.PyCompileError as e:
            bad.append(f"{f}: {e}")
    check(f"py_compile {len(files)} files", not bad, "; ".join(bad))
    r = subprocess.run([PY, str(SCRIPTS / "run_skill.py"), "--help"], capture_output=True, text=True)
    check("run_skill.py --help", r.returncode == 0 and "--smoke" in r.stdout)
    r = subprocess.run([PY, str(SCRIPTS / "build_report.py"), "--help"], capture_output=True, text=True)
    check("build_report.py --help", r.returncode == 0)
    run_dir = work / "dryrun"
    r = subprocess.run([PY, str(SCRIPTS / "run_skill.py"), "--quota", "configs/sample_quota_plan.json", "--domain",
                        "configs/domains/nv_pas_cctv.json", "--out", str(run_dir), "--smoke", "--dry-run"],
                       capture_output=True, text=True, cwd=SKILL, env=env)
    print(r.stdout + r.stderr)
    cfg = run_dir / "_skill_config"
    check("run_skill.py --smoke --dry-run", r.returncode == 0 and (cfg / "quotas.json").exists()
          and (cfg / "calib" / "real_samples.json").exists() and (cfg / "natural_dist.json").exists())
    bad_plan = work / "bad_plan.json"
    bad_plan.write_text(json.dumps({"schema_version": "1.0", "milestone": 5, "targets": [
        {"weak_attribute": "bottom type", "target": "leggings", "slot": "B", "count": 5}]}))
    r = subprocess.run([PY, str(SCRIPTS / "run_skill.py"), "--quota", str(bad_plan), "--domain",
                        "configs/domains/nv_pas_cctv.json", "--out", str(work / "bad"), "--dry-run"],
                       capture_output=True, text=True, cwd=SKILL, env=env)
    check("unsupported target refused", r.returncode != 0 and "cannot be generated" in (r.stdout + r.stderr)
          or "is not made by slot" in (r.stdout + r.stderr), (r.stdout + r.stderr).strip().splitlines()[-1])

    # preflight: follow-up targets need a reachable vlm_url (127.0.0.1:9 = closed local port, no remote call)
    dom = json.loads((SKILL / "configs/domains/nv_pas_cctv.json").read_text())
    dom["verification_profile"]["vlm_url"] = "http://127.0.0.1:9"
    (work / "domain_dead_vlm.json").write_text(json.dumps(dom))
    cj = json.loads((SKILL / "configs/sample_quota_plan.json").read_text())
    cj["targets"][0] = {"weak_attribute": "top outer type", "target": "cropped jacket", "slot": "A", "count": 5}
    (work / "plan_cropped_jacket.json").write_text(json.dumps(cj))
    for name, plan_path, want_ok in (("shirt plan passes", "configs/sample_quota_plan.json", True),
                                     ("cropped-jacket plan fails fast", str(work / "plan_cropped_jacket.json"), False)):
        out_dir = work / ("pf_ok" if want_ok else "pf_fail")
        r = subprocess.run([PY, str(SCRIPTS / "run_skill.py"), "--quota", plan_path, "--domain",
                            str(work / "domain_dead_vlm.json"), "--out", str(out_dir), "--smoke", "--dry-run"],
                           capture_output=True, text=True, cwd=SKILL, env=env)
        msg = (r.stdout + r.stderr).strip().splitlines()[-1]
        ok = (r.returncode == 0 and "vlm_url not needed" in r.stdout) if want_ok else \
             (r.returncode != 0 and "preflight" in msg and "cropped jacket" in msg and "Nothing was generated" in msg)
        check(f"preflight: {name} (vlm_url unreachable)", ok, msg[:230])
    os.environ["PAS_API_KEY"] = "offline-test-placeholder"   # real path: no dry-run, guard must stop before Popen
    r = subprocess.run([PY, str(SCRIPTS / "run_skill.py"), "--quota", str(work / "plan_cropped_jacket.json"),
                        "--domain", str(work / "domain_dead_vlm.json"), "--out", str(work / "pf_live"), "--smoke"],
                       capture_output=True, text=True, cwd=SKILL, env={**env, "PAS_API_KEY": "offline-test-placeholder"})
    del os.environ["PAS_API_KEY"]
    check("preflight: live (non-dry-run) cropped-jacket run exits before generation",
          r.returncode != 0 and "sdg_v2.run" not in r.stderr.split("preflight")[-1]
          and not (work / "pf_live" / "batches").exists() and not (work / "pf_live" / "state.json").exists())

    # imports with the per-run config (patch a) + planner on the sample quota
    domain = json.loads((SKILL / "configs/domains/nv_pas_cctv.json").read_text())
    os.environ["SDG_CONFIG_DIR"] = str(cfg)
    os.environ["SDG_META_DIR"] = vocab_dir
    sys.path.insert(0, str(SCRIPTS))
    if not has("numpy", "PIL"):
        for n in ("patch (a)", "planner on sample quota", "service auth (3)", "acceptance (2)",
                  "peoplenet detector checks (4)", "fasterrcnn detector checks (5)"):
            skip(n, "needs numpy + Pillow (use an env with torch/torchvision/Pillow/numpy)")
        return report_section(a, work, PY)
    from sdg_v2 import common, degrade, plan, run  # noqa: E402
    check("patch (a): CONFIG / CALIB follow SDG_CONFIG_DIR",
          common.CONFIG == cfg and common.CALIB == cfg / "calib" and run.Q["milestone"] == 10, f"{common.CONFIG}")
    st = {"credits": {}, "planned": {}, "accepted": 0}
    jobs = plan.plan_batch(10, run.batch_weights(st, True), 20261203, 0)
    s = plan.summarize(jobs)
    check("planner on sample quota (10 jobs, 2-3 targets each)",
          s["n"] == 10 and set(s["targets_per_image"]) <= {2, 3} and s["per_target"] == {
              "A:shirt": 5, "A:sweater": 5, "B:beige": 10, "C:sandals": 4},
          json.dumps(s))
    print("   example prompt:", jobs[0]["prompt"][:220], "...")

    # service auth (no network: post_json captured): each service gets only its own key (patch c)
    seen = {}
    real_post = run.post_json
    run.post_json = lambda url, body, headers=None, timeout=600: (seen.update(url=url, headers=headers, body=body) or {
        "choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A", "logprob": 0.0}]}]}}]})
    ans = run.mcq(("http://vlm.invalid", "vlm-model", "vlm-key-placeholder"), "", "q", "AB")
    with_key = (seen.get("headers") or {}).get("Authorization") == "Bearer vlm-key-placeholder"
    asked = seen["body"]["model"]
    run.mcq(("http://vlm.invalid", "vlm-model", None), "", "q", "AB")
    check("vlm follow-up asks vlm_model and sends its own key only when set", ans == ("A", 1.0) and with_key
          and asked == "vlm-model" and seen["headers"] is None and seen["url"].endswith("/v1/chat/completions"))
    calls = []
    run.post_json = lambda url, body, headers=None, timeout=600: (calls.append((url, headers)) or (
        {"attributes": {"bottom type": "dress"}} if url.endswith("/v1/verify_pas") else
        {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A", "logprob": 0.0}]}]}}]}))
    vdir = work / "verify_fixture"
    (vdir / "crops").mkdir(parents=True, exist_ok=True)
    (vdir / "crops" / "0_cctv.jpg").write_bytes(b"jpeg")
    vjob = {"cand": 0, "requested": {"bottom type": "dress"}, "slots": {"A": "shirt"}}
    vargs = argparse.Namespace(diag_hi=False, camera_check=False, verify_url="http://verifier.invalid", verify_model="",
                               vlm_url="http://vlm.invalid", vlm_model="vlm-model", vlm_key_env="SDG_TEST_VLM_KEY")
    os.environ["SDG_TEST_VLM_KEY"] = "vlm-key-placeholder"
    run.verify(vdir, [vjob], {"0": {"degrade": {}}}, vargs, "verifier-key-placeholder", workers=1)
    keys = {url.rsplit("/v1/", 1)[1]: (headers or {}).get("Authorization") for url, headers in calls}
    (vdir / "verify.json").unlink()
    calls.clear()
    run.verify(vdir, [vjob], {"0": {"degrade": {}}}, vargs, None, workers=1)
    keyless = calls[0][1]
    del os.environ["SDG_TEST_VLM_KEY"]
    run.post_json = real_post
    check("verifier gets its key, the vlm only its own; a keyless verifier gets no header",
          keys == {"verify_pas": "Bearer verifier-key-placeholder", "chat/completions": "Bearer vlm-key-placeholder"}
          and keyless is None, json.dumps(keys))

    # patch (d): a VLM that ignores logprobs answers with its reply's letter; a chat VLM as the verifier
    run.post_json = lambda url, body, headers=None, timeout=600: {
        "choices": [{"message": {"content": "B."}, "logprobs": None}]}
    plain = run.mcq(("http://vlm.invalid", "vlm-model", None), "", "q", "AB")
    run.post_json = lambda url, body, headers=None, timeout=600: {"choices": [{"message": {"content": "maybe"}}]}
    other = run.mcq(("http://vlm.invalid", "vlm-model", None), "", "q", "AB")
    check("a follow-up VLM without logprobs answers with its reply's letter", plain == ("B", None)
          and other == (None, 0.0), json.dumps([plain, other]))
    asked = []
    reply = {"attributes": {"top outer type": "t-shirt", "bottom type": "jeans", "viewpoint": "front view"},
             "accessories": ["black backpack", 3]}
    run.post_json = lambda url, body, headers=None, timeout=600: (asked.append((url, body, headers)) or {
        "choices": [{"message": {"content": "```json\n" + json.dumps(reply) + "\n```"}}]})
    (vdir / "verify.json").unlink()
    cargs = argparse.Namespace(**{**vars(vargs), "verify_model": "chat-vlm", "verify_url": "http://chat.invalid",
                                  "vlm_key_env": ""})
    vjob_plain = {**vjob, "requested": {"bottom type": "jeans"}}
    res, _ = run.verify(vdir, [vjob_plain], {"0": {"degrade": {}}}, cargs, "verifier-key-placeholder", workers=1)
    (url, body, headers), = asked
    answer = res["0"]["cctv"]
    labels, accs = run.labels_for(answer, {**vjob_plain, "slots": {"A": "t shirt"}})
    prompt = body["messages"][0]["content"][1]["text"]
    check("a chat VLM verifier is asked for every attribute from the vocabulary, with the verifier's key",
          url == "http://chat.invalid/v1/chat/completions" and body["model"] == "chat-vlm"
          and headers == {"Authorization": "Bearer verifier-key-placeholder"}
          and all(f"- {attr}: " in prompt for attr in run.ATTRS) and "__missing__" not in prompt, prompt[:200])
    check("its JSON reply reads as the verify_pas answer: every attribute (null when unsaid), accessory phrases only",
          set(answer["attributes"]) == set(run.ATTRS) and answer["attributes"]["shoe type"] is None
          and answer["accessories"] == ["black backpack"] and labels["bottom type"] == "jeans", json.dumps(answer))
    run.post_json = real_post
    from sdg_v2.generators import make_generator  # noqa: E402
    gen = make_generator("images-api=http://a.invalid,http://b.invalid;concurrency=3;model=Tongyi-MAI/Z-Image-Turbo;"
                         "steps=9;guidance=0", "576x1024")
    check("generator spec: model, steps and guidance are sent; urls and concurrency kept",
          gen.extra == {"model": "Tongyi-MAI/Z-Image-Turbo", "num_inference_steps": 9, "guidance_scale": 0.0}
          and gen.urls == ["http://a.invalid", "http://b.invalid"] and gen.concurrency == 3
          and "Authorization" not in gen.headers, json.dumps(gen.extra))

    # acceptance (patch e): an image passes min_targets_pass (2) of its targets, or all of them when it has fewer
    real_check = run.check

    def judged(results):
        run.check = lambda j, v: ([{"slot": slot, "pass": ok} for slot, ok in results], [])
        return run.decide({"cand": 0}, {"0": {"flags": []}}, {"0": {"cctv": {"labels": {}}}})
    verdicts = [judged(r) for r in ([("C", True)], [("C", False)], [("A", True), ("B", False)],
                                    [("A", True), ("C", True)], [])]
    run.check = real_check
    check("patch (e): one target passes alone, two need two, none never passes",
          [v["accept"] for v in verdicts] == [True, False, False, True, False],
          json.dumps([v["reasons"] for v in verdicts]))
    import run_skill  # noqa: E402
    sample = json.loads((SKILL / "configs/sample_quota_plan.json").read_text())
    bottoms = {**sample, "targets": [{"slot": "B", "target": "grey", "count": 10}]}
    check("a quota plan with no slot A or C target drops require_slot_A_or_C_pass; the sample keeps it",
          run_skill.build_quotas(sample, domain)["acceptance"]["require_slot_A_or_C_pass"]
          and not run_skill.build_quotas(bottoms, domain)["acceptance"]["require_slot_A_or_C_pass"])

    # 2) peoplenet backend (patch f) on onnxruntime's CPU: dummy image + optional synthetic person crop
    model = os.environ.get("SDG_PEOPLENET_MODEL", "")
    if not has("onnxruntime") or not pathlib.Path(model).is_file():
        skip("peoplenet detector checks (4)", "needs onnxruntime and the PeopleNet ONNX file in SDG_PEOPLENET_MODEL "
             f"({'missing: ' + (model or '(unset)') if has('onnxruntime') else 'onnxruntime not installed'})")
    else:
        peoplenet_section(a, work, run, domain["optical_profile"]["detectors"]["peoplenet"], model)

    # 3) fasterrcnn backend (patch b) on CPU: dummy image + optional synthetic person crop
    from sdg_v2.detect_fasterrcnn import DEFAULT_WEIGHTS, FasterRCNNDetector
    weights = os.environ.get("SDG_FRCNN_WEIGHTS") or DEFAULT_WEIGHTS
    if not has("torch", "torchvision") or not pathlib.Path(weights).is_file():
        skip("fasterrcnn detector checks (5)", "needs torch + torchvision and the weights file "
             f"({'missing: ' + weights if has('torch', 'torchvision') else 'torch not installed'})")
        return report_section(a, work, PY)
    from PIL import Image
    det = FasterRCNNDetector("cpu", weights, 0.7, 0.45)
    check("fasterrcnn loads local checkpoint (strict state_dict)", det.model is not None, weights)
    bdir = work / "det_fixture" / "batches" / "b0000"
    (bdir / "raw").mkdir(parents=True, exist_ok=True)
    (bdir / "dets.json").unlink(missing_ok=True)
    Image.new("RGB", (576, 1024), (128, 128, 128)).save(bdir / "raw" / "0.png")
    if a.person_image:
        im = Image.open(a.person_image).convert("RGB")
        canvas = Image.new("RGB", (576, 1024), (90, 90, 90))
        im.thumbnail((400, 800))
        canvas.paste(im, ((576 - im.width) // 2, (1024 - im.height) // 2))
        canvas.save(bdir / "raw" / "1.png")
    det.run(bdir)
    dets = json.loads((bdir / "dets.json").read_text())
    shape_ok = all(set(v) == {"size", "persons"} and v["size"] == [576, 1024]
                   and all(set(p) == {"xyxy", "conf"} and len(p["xyxy"]) == 4 and p["conf"] >= 0.45
                           for p in v["persons"])
                   and [p["conf"] for p in v["persons"]] == sorted((p["conf"] for p in v["persons"]), reverse=True)
                   and (not v["persons"] or v["persons"][0]["conf"] >= 0.7)
                   for v in dets.values())
    check("dets.json structure == RF-DETR format", shape_ok and (bdir / "detect.done").exists(),
          json.dumps(dets)[:300])
    if a.person_image:
        check("synthetic person detected", len(dets["1"]["persons"]) >= 1)
    # framing gates consume it unchanged
    fake_jobs = [{"cand": int(k)} for k in dets]
    fr = run.crop_and_degrade(bdir, fake_jobs, 1)
    check("run.crop_and_degrade consumes fasterrcnn dets.json", set(fr) == set(dets),
          json.dumps({k: {kk: v[kk] for kk in v if kk in ("flags", "hi_size")} for k, v in fr.items()}))

    # bystander rule (mocked model outputs)
    import torch

    def fake(scores, labels=None):
        n = len(scores)
        return lambda x: [{"boxes": torch.tensor([[10. + i, 10., 50., 200.] for i in range(n)]).reshape(n, 4),
                           "scores": torch.tensor(scores), "labels": torch.tensor(labels or [1] * n)}]
    real_model = det.model
    det.model = fake([0.92, 0.48, 0.30, 0.95], [1, 1, 1, 3])   # 0.95 is a car, 0.30 below bystander threshold
    r1 = det.detect_image(Image.new("RGB", (64, 256)))
    det.model = fake([0.62, 0.50])                               # no primary subject >= 0.7
    r2 = det.detect_image(Image.new("RGB", (64, 256)))
    det.model = real_model
    check("bystanders >= 0.45 kept, primary needs >= 0.7",
          [p["conf"] for p in r1["persons"]] == [0.92, 0.48] and r2["persons"] == [],
          f"{[p['conf'] for p in r1['persons']]} / {r2['persons']}")
    return report_section(a, work, PY)


def peoplenet_section(a, work, run, settings, model):
    """PeopleNet (patch f) on the CPU: loads, finds nobody on a gray image, writes dets.json for crop_and_degrade,
    and keeps a weak bystander for the other_person gate (mocked grids)."""
    import numpy as np
    from PIL import Image
    from sdg_v2 import detect_peoplenet
    det = detect_peoplenet.PeopleNetDetector(model, settings["person_score_thresh"], settings["bystander_score_thresh"])
    bdir = work / "peoplenet_fixture" / "batches" / "b0000"
    (bdir / "raw").mkdir(parents=True, exist_ok=True)
    (bdir / "dets.json").unlink(missing_ok=True)
    Image.new("RGB", (576, 1024), (128, 128, 128)).save(bdir / "raw" / "0.png")
    if a.person_image:
        im = Image.open(a.person_image).convert("RGB")
        canvas = Image.new("RGB", (576, 1024), (90, 90, 90))
        im.thumbnail((400, 800))
        canvas.paste(im, ((576 - im.width) // 2, (1024 - im.height) // 2))
        canvas.save(bdir / "raw" / "1.png")
    det.run(bdir)
    dets = json.loads((bdir / "dets.json").read_text())
    check("peoplenet loads and finds no person on a gray image (dets.json format)",
          dets["0"] == {"size": [576, 1024], "persons": []} and (bdir / "detect.done").read_text() == "peoplenet",
          json.dumps(dets)[:300])
    if a.person_image:
        check("synthetic person detected (peoplenet)", len(dets["1"]["persons"]) >= 1, json.dumps(dets["1"]))
    framing = run.crop_and_degrade(bdir, [{"cand": int(k)} for k in dets], 1, settings["other_person_thresh"])
    check("run.crop_and_degrade consumes peoplenet dets.json", set(framing) == set(dets)
          and framing["0"]["flags"] == ["no_person"], json.dumps({k: v["flags"] for k, v in framing.items()}))

    # the grid decode and merge (mocked model outputs): a person of 4 cells at 0.9, a bystander cell at 0.3 beside
    # it, a cell at 0.2 (below the bystander threshold)
    cols, rows = detect_peoplenet.INPUT_W // detect_peoplenet.STRIDE, detect_peoplenet.INPUT_H // detect_peoplenet.STRIDE
    cov, grid = np.zeros((1, 3, rows, cols), np.float32), np.zeros((1, 12, rows, cols), np.float32)

    def cell(r, c, conf, box):
        cov[0, 0, r, c] = conf
        cx, cy = det.centers_x[c], det.centers_y[r]
        grid[0, 0:4, r, c] = [cx - box[0] / 35, cy - box[1] / 35, box[2] / 35 - cx, box[3] / 35 - cy]
    for r, c in ((10, 28), (10, 29), (11, 28), (11, 29)):
        cell(r, c, 0.9, (400, 100, 560, 500))
    cell(10, 50, 0.3, (760, 120, 900, 480))
    cell(20, 5, 0.2, (40, 300, 120, 520))
    real_session = det.session
    det.session = type("Session", (), {"run": lambda self, names, feed: [cov, grid]})()
    found = det.detect_image(Image.new("RGB", (960, 544)))
    det.session = real_session
    check("peoplenet merges a person's cells and keeps a bystander >= 0.25; a primary needs >= 0.7",
          [(p["conf"], p["xyxy"]) for p in found["persons"]] == [(0.9, [400.0, 100.0, 560.0, 500.0]),
                                                                 (0.3, [760.0, 120.0, 900.0, 480.0])],
          json.dumps(found))


def report_section(a, work, PY):
    # 4) build_report on a mocked batch
    out = work / "report_fixture"
    b = out / "batches" / "b0000"
    b.mkdir(parents=True, exist_ok=True)
    J = [{"cand": 0, "targets": [["A", "top outer type", "cropped jacket"], ["B", "bottom color", "beige"]]},
         {"cand": 1, "targets": [["A", "top outer type", "cropped jacket"], ["B", "bottom color", "beige"]]},
         {"cand": 2, "targets": [["A", "top outer type", "sweater"], ["B", "bottom color", "beige"]]},
         {"cand": 3, "targets": [["A", "top outer type", "sweater"], ["B", "bottom color", "beige"]]},
         {"cand": 4, "targets": [["A", "top outer type", "sweater"], ["B", "bottom color", "beige"]]}]
    F = {"0": {"flags": [], "degrade": {}}, "1": {"flags": [], "degrade": {}}, "2": {"flags": ["feet_cut"]},
         "3": {"flags": [], "degrade": {}}, "4": {"flags": [], "degrade": {}}}
    V = {"0": {"cctv": {"attributes": {"top outer type": "cropped jacket", "bottom color": "beige"}}},
         "1": {"cctv": {"attributes": {"top outer type": "hoodie", "bottom color": "beige"}}},
         "3": {"cctv": {"attributes": {"top outer type": "sweater", "bottom color": "white"}}},
         "4": {"cctv": {"error": "URLError(timeout)"}}}
    T = lambda c1, c2, p1, p2: [{"slot": "A", "attr": "top outer type", "value": c1, "pass": p1},  # noqa: E731
                                {"slot": "B", "attr": "bottom color", "value": c2, "pass": p2}]
    D = {"0": {"accept": True, "reasons": [], "targets": T("cropped jacket", "beige", True, True), "n_pass": 2},
         "1": {"accept": False, "reasons": ["cropped_jacket_not_confirmed(check=B,verifier=hoodie)",
                                            "only_1_of_2_targets"],
               "targets": T("cropped jacket", "beige", False, True), "n_pass": 1},
         "2": {"accept": False, "reasons": ["feet_cut"], "targets": [], "n_pass": 0},
         "3": {"accept": False, "reasons": ["only_1_of_2_targets"], "targets": T("sweater", "beige", True, False),
               "n_pass": 1},
         "4": {"accept": False, "reasons": ["verify_error"], "targets": [], "n_pass": 0}}
    for n, x in (("jobs.json", J), ("framing.json", F), ("verify.json", V), ("decisions.json", D)):
        (b / n).write_text(json.dumps(x))
    (out / "batches" / "b0001").mkdir(exist_ok=True)
    (out / "state.json").write_text(json.dumps({"batches_done": [0], "accepted": 1, "generated": 5}))
    (out / "train_sdg_v2.jsonl").write_text("{}\n{}\n{}\n")
    (out / "_skill_config").mkdir(exist_ok=True)
    (out / "_skill_config" / "quota_plan.json").write_text((work / "plan_cropped_jacket.json").read_text())
    r = subprocess.run([PY, str(SCRIPTS / "build_report.py"), "--out", str(out)], capture_output=True, text=True)
    print(r.stdout + r.stderr)
    R = json.loads((out / "run_report.json").read_text())
    pt = {(x["slot"], x["value"]): x for x in R["per_target"]}
    check("build_report on mocked batch", r.returncode == 0 and R["unique_accepted_images"] == 1
          and R["total_attempts"] == 5 and R["overall_pass_rate"] == 0.2 and R["manifest_rows"] == 3
          and pt[("A", "cropped jacket")]["accepted"] == 1 and pt[("B", "beige")]["attempts"] == 5
          and "read as 'hoodie'" in pt[("A", "cropped jacket")]["main_drop_reason"]
          and "read as 'white'" in pt[("B", "beige")]["main_drop_reason"]
          and R["batches_unfinished"] == ["b0001"]
          and pt[("A", "cropped jacket")]["weak_attribute"] == "top outer type: cropped jacket"
          and pt[("A", "cropped jacket")]["target"] == 5 and pt[("B", "beige")]["target"] == 10)
    schema = json.loads((SKILL / "references/run_report.schema.json").read_text())
    try:
        import jsonschema
        jsonschema.validate(R, schema)
        check("run_report.json validates against schema (jsonschema)", True)
        jsonschema.validate(json.loads((SKILL / "configs/sample_quota_plan.json").read_text()),
                            json.loads((SKILL / "references/quota_plan.schema.json").read_text()))
        check("sample_quota_plan.json validates against schema (jsonschema)", True)
    except ImportError:
        check("run_report.json has schema-required keys (jsonschema not installed)",
              set(schema["required"]) <= set(R))
    print(f"\n{sum(OK)}/{len(OK)} checks passed" + (f", {len(SKIPS)} skipped" if SKIPS else ""))
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
