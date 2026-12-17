#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-target attempts / accepted / pass rate / main drop reason for one sdg_v2 run folder.

Joins OUT/state.json with OUT/batches/bNNNN/{jobs,framing,decisions,verify}.json and writes OUT/run_report.json +
OUT/run_report.md (schema: references/run_report.schema.json). Only batches listed in state.json["batches_done"] are
counted (finished = exported); other batch folders are listed as unfinished. Read-only on the batches.

    python build_report.py --out /path/to/run [--quota PLAN.json] [--report-dir DIR] [--quiet]

Target = planned quota count per (slot, value), from --quota or else OUT/_skill_config/quota_plan.json.
"""
import argparse
import collections
import json
import pathlib
import re

FRAMING_FLAGS = {"no_person", "feet_cut", "head_cut", "other_person", "not_generated"}


def load(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def norm(v):
    return None if v is None else " ".join(str(v).lower().replace("-", " ").replace("_", " ")
                                           .replace("gray", "grey").split())


def reason_key(r):
    """'dress_not_confirmed(mcq=B,bottom=pants)' -> 'dress_not_confirmed'; 'stray_accessory:bag' kept."""
    return re.sub(r"\(.*\)$", "", r)


def seen_value(v, attr):
    if not v or "error" in v:
        return None
    if attr == "accessory":
        return ",".join(v.get("accessories", [])) or "no accessory"
    return norm((v.get("attributes") or {}).get(attr))


def build(out, quota=None):
    out = pathlib.Path(out).resolve()
    qpath = pathlib.Path(quota) if quota else out / "_skill_config" / "quota_plan.json"
    qplan = load(qpath, {}) or {}
    planned = {(t["slot"], norm(t["target"])): t["count"] for t in qplan.get("targets", [])}
    state = load(out / "state.json", {}) or {}
    done = sorted(state.get("batches_done", []))
    all_b = sorted(p.name for p in (out / "batches").glob("b[0-9][0-9][0-9][0-9]")) if (out / "batches").exists() else []
    unfinished = [b for b in all_b if int(b[1:]) not in done]

    stage = collections.Counter()
    drops = collections.Counter()
    per = collections.OrderedDict()
    accepted_total = attempts_total = 0
    for b in done:
        bdir = out / "batches" / f"b{b:04d}"
        jobs = load(bdir / "jobs.json", [])
        framing = load(bdir / "framing.json", {})
        dec = load(bdir / "decisions.json", {})
        ver = load(bdir / "verify.json", {})
        for j in jobs:
            c = str(j["cand"])
            d = dec.get(c, {"accept": False, "reasons": ["no_decision"], "targets": []})
            fr = framing.get(c)
            v = (ver.get(c) or {}).get("cctv")
            attempts_total += 1
            if fr is None:
                st = "not_generated"
            elif fr.get("flags"):
                st = "framing_drop"
            elif not v or "error" in v:
                st = "verify_error"
            elif d["accept"]:
                st = "accepted"
            else:
                st = "verified_rejected"
            stage[st] += 1
            accepted_total += st == "accepted"
            reasons = [reason_key(r) for r in d.get("reasons", [])]
            if st == "verify_error" and v and "error" in v:
                reasons = ["verify_error"]
            if not d["accept"]:
                drops.update(set(reasons))
            passed = {(t["slot"], t["attr"], t["value"]): t["pass"] for t in d.get("targets", [])}
            for slot, attr, val in j["targets"]:
                k = (slot, attr, val)
                e = per.setdefault(k, {"attempts": 0, "framing_drops": 0, "verify_errors": 0, "target_check_fail": 0,
                                       "accepted": 0, "_why": collections.Counter(), "_seen": collections.Counter()})
                e["attempts"] += 1
                if st == "accepted":
                    e["accepted"] += 1
                    continue
                e["framing_drops"] += st in ("framing_drop", "not_generated")
                e["verify_errors"] += st == "verify_error"
                if st == "verified_rejected" and k in passed and not passed[k]:
                    e["target_check_fail"] += 1
                    e["_seen"][seen_value(v, attr) or "?"] += 1
                    e["_why"]["target_not_seen"] += 1
                else:
                    e["_why"].update(set(reasons))

    rows = []
    for (slot, attr, val), e in per.items():
        main = None
        if e["_why"]:
            # ties: prefer the target's own failure over a sibling target's / framing reason
            r, n = max(e["_why"].items(), key=lambda kv: (kv[1], kv[0] == "target_not_seen"))
            if r == "target_not_seen" and e["_seen"]:
                s, sn = e["_seen"].most_common(1)[0]
                r = f"target_not_seen (read as '{s}' {sn}x)"
            main = f"{r} [{n}/{e['attempts'] - e['accepted']}]"
        rows.append({"weak_attribute": f"{attr}: {val}", "attribute": attr, "value": val, "slot": slot,
                     "target": planned.get((slot, norm(val))), "attempts": e["attempts"],
                     "framing_drops": e["framing_drops"], "verify_errors": e["verify_errors"],
                     "target_check_fail": e["target_check_fail"], "accepted": e["accepted"],
                     "pass_rate": round(e["accepted"] / e["attempts"], 4) if e["attempts"] else None,
                     "main_drop_reason": main})
    rows.sort(key=lambda r: (r["pass_rate"] if r["pass_rate"] is not None else 2, r["slot"], r["value"]))
    manifest = out / "train_sdg_v2.jsonl"
    n_rows = sum(1 for _ in open(manifest)) if manifest.exists() else 0
    return {
        "schema_version": "1.0", "out_dir": str(out), "manifest_path": str(manifest),
        "provenance_path": str(out / "aug_provenance_sdg_v2.jsonl"), "manifest_rows": n_rows,
        "quota_plan_path": str(qpath) if qplan else None,
        "batches_done": len(done), "batches_unfinished": unfinished,
        "unique_accepted_images": accepted_total, "total_attempts": attempts_total,
        "overall_pass_rate": round(accepted_total / attempts_total, 4) if attempts_total else None,
        "stage_counts": dict(stage), "drop_reasons": dict(drops.most_common()), "per_target": rows,
        "guardrail": load(out / "guardrail.json", {}) or {},
    }


def to_md(R):
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = ["# pas-sdg run report", "",
         f"- out_dir: `{R['out_dir']}`", f"- manifest_path: `{R['manifest_path']}` ({R['manifest_rows']} rows)",
         f"- unique_accepted_images: **{R['unique_accepted_images']}**", f"- total_attempts: {R['total_attempts']}",
         f"- overall_pass_rate: **{pct(R['overall_pass_rate'])}**",
         f"- batches_done: {R['batches_done']}" + (f"; unfinished: {', '.join(R['batches_unfinished'])}"
                                                   if R["batches_unfinished"] else ""),
         f"- stages: {', '.join(f'{k} {v}' for k, v in sorted(R['stage_counts'].items()))}", "",
         "| Weak Attribute | Target | Attempts | Accepted | Pass Rate | Main Drop Reason |",
         "|---|---|---:|---:|---:|---|"]
    for r in R["per_target"]:
        tgt = "-" if r["target"] is None else r["target"]
        L.append(f"| {r['weak_attribute']} | {tgt} | {r['attempts']} | {r['accepted']} | "
                 f"{pct(r['pass_rate'])} | {r['main_drop_reason'] or '-'} |")
    L += ["", "Drop reasons over all rejected candidates (one candidate can have several):", ""]
    L += [f"- {k}: {v}" for k, v in R["drop_reasons"].items()] or ["- none"]
    if R.get("guardrail"):
        L += ["", f"Guardrail: `{json.dumps(R['guardrail'])}`"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="sdg_v2 run folder (holds state.json and batches/)")
    ap.add_argument("--quota", help="quota plan for the Target column (default OUT/_skill_config/quota_plan.json)")
    ap.add_argument("--report-dir", help="where to write run_report.{json,md} (default: --out)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    R = build(a.out, a.quota)
    dst = pathlib.Path(a.report_dir or a.out)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "run_report.json").write_text(json.dumps(R, indent=1) + "\n")
    md = to_md(R)
    (dst / "run_report.md").write_text(md)
    if not a.quiet:
        print(md)
        print(json.dumps({k: R[k] for k in ("unique_accepted_images", "total_attempts", "overall_pass_rate",
                                             "manifest_path")}, indent=1))


if __name__ == "__main__":
    main()
