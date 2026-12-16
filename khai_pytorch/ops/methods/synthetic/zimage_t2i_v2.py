# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``zimage_t2i_v2``: synthetic PAS pedestrians for the causes a DEFT round generates for, made by the ``pas-sdg`` run.

The request is the round's routing (khai's ``GenerateRequest``): its ``choice`` names the causes (ledger ids and failure
groups) the round's failure router sent to generation from the root-cause ledger's advice (the round mines the failures
of every other cause), and ``namespace`` (the segment's name) keeps the new rows apart from every other round's. The
method:

1. turns the causes into a quota plan (``pas_quota_plan``: the Job's ``milestone`` and ``count``; dress and cropped
   jacket are left out without a VLM for their follow-up checks);
2. writes the run's domain config: the Job's ``domain_config`` with the Job's services (the gateway's ``/model sdg``
   generator and verifier, the DEFT VLM), its person detector (``detector``), the dataset's PAS vocabulary
   (``vocab_dir``) and a seed of the namespace. A verifier with a ``model`` is a chat VLM the run asks for the
   attributes (``verify_model``); without one it is a ``/v1/verify_pas`` service;
3. runs ``skills/pas-sdg/scripts/run_skill.py`` in the Job's workspace (a pilot of ``candidates`` when set). The run
   checks that the generator and the verifier answer before it generates, then generates, crops, degrades and
   verifies the images and keeps the ones the verifier confirms;
4. returns the kept rows as a ``training`` snapshot in the PAS rows' format (``retrieval.identities``), every
   ``sample_id``, ``identity`` and image under the namespace, and the run's numbers in the provenance.

The run's person detector is NVIDIA TAO PeopleNet, an ONNX file run on onnxruntime's CPU: the host downloads it into
the site's models store for a plan that generates and passes its path (``detector``; the image ships no detector
weights). Nothing in the run uses the Job's GPU. A service's key is read only by the run, from the Job's environment
(the endpoint's ``api_key_env``), and is sent only to that service: it is never part of the request, the result or the
log.
"""
import json
import re
import subprocess
import sys
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema import canonical_role
from khai.core.cv.vocab import ArtifactSchema, Method, Module, Role
from khai.op.components.data import read_jsonl
from khai.op.datasets import get_format
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import Method as RegisteredMethod
from khai.op.registry import register
from khai_pytorch.ops.methods.synthetic.pas_quota_plan import quota_plan_of

PACKAGE = Path(__file__).resolve().parents[3]                 # khai_pytorch/
SKILL = PACKAGE / "skills" / "pas-sdg"
RUN_SKILL = SKILL / "scripts" / "run_skill.py"
DATA_FORMAT = "retrieval.identities"                          # the PAS rows the run writes
REPORT_FILE, MANIFEST_FILE = "run_report.json", "train_sdg_v2.jsonl"
FOLLOWUP_TARGETS = ("dress", "cropped jacket")                # checked by the VLM's follow-up questions
SAMPLE_ID = re.compile(r"^p_vtlesdgv2_(\d{7}_[emh])$")       # the run's own ids: its counter starts at 0 in every run
SEED_RANGE = 1_000_000


@register(Method.ZIMAGE_T2I_V2)
class ZImageT2IV2(RegisteredMethod):
    """Quota-targeted PAS pedestrians for the round's chosen causes, made by the ``pas-sdg`` run."""

    module = Module.SYNTHETIC

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The round's synthetic rows (``GenerateResult``) for ``request``'s chosen causes.

        Nothing is made (``count`` 0, ``dataset`` None, the ``reason`` in the provenance) when the round's routing
        sent no cause to generation (every failure went to mining), when the run can make none of the causes, or when
        it accepted no image. Raises ValueError when the params lack a service or the vocabulary, and RuntimeError when
        the run fails (its exit code; its log is the Job's).
        """
        choice = request["routing"].get("choice") or {}
        if not choice.get("causes"):
            return nothing(request, {"reason": choice.get("reason") or "the round's routing sent no cause to generation"})
        params, namespace = self.params, request["namespace"]
        base = json.loads(resolve(params["domain_config"]).read_text())
        natural = json.loads(skill_path(base["semantic_profile"]["natural_dist"]).read_text())
        exclude = [*params["exclude"], *(() if params.get("vlm") else FOLLOWUP_TARGETS)]
        planned = quota_plan_of(choice["causes"], name=f"khai-{namespace}", milestone=params["milestone"],
                                count=params["count"], top_types={key.split("|")[0] for key in natural["top"]},
                                exclude=exclude)
        listing = {"causes": [cause["cause"] for cause in choice["causes"]],
                   **{key: planned[key] for key in ("targets", "unsupported", "excluded")}}
        if planned["quota_plan"] is None:
            return nothing(request, {**listing, "reason": "the run can make none of the round's causes"})
        missing = [name for name in ("generator", "verifier") if not params.get(name)]
        if missing:
            raise ValueError(f"zimage_t2i_v2 needs the SDG profile's {' and '.join(missing)}: set them with /model sdg")
        if not params.get("vocab_dir"):
            raise ValueError("zimage_t2i_v2 needs the dataset's PAS vocabulary (vocab_dir)")
        detector = params.get("detector")
        if not (isinstance(detector, str) and Path(detector).is_file()):
            raise ValueError(f"zimage_t2i_v2 needs its person detector's ONNX file (detector), not {detector!r}: the "
                             "host puts NVIDIA TAO PeopleNet in the site's models store for a plan that generates")
        workspace = Path(context.workspace)
        out, plan_path, domain_path = workspace / "pas-sdg", workspace / "quota_plan.json", workspace / "domain.json"
        seed = params["seed"] + zlib.crc32(namespace.encode()) % SEED_RANGE
        plan_path.write_text(json.dumps(planned["quota_plan"], indent=1) + "\n")
        domain_path.write_text(json.dumps(self.domain(base, seed), indent=1) + "\n")
        command = [sys.executable, str(RUN_SKILL), "--quota", str(plan_path), "--domain", str(domain_path),
                   "--out", str(out), "--skip-gpu-check", *(["--smoke"] if params.get("candidates") else [])]
        done = subprocess.run(command, cwd=SKILL, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"pas-sdg run_skill.py exited {done.returncode}; its log is the Job's")
        report = json.loads((out / REPORT_FILE).read_text())
        numbers = {**listing, "seed": seed, "run": run_numbers(report)}
        rows = read_jsonl(out / MANIFEST_FILE) if (out / MANIFEST_FILE).is_file() else []
        if not rows:
            return nothing(request, {**numbers, "reason": "the run accepted no image (see its numbers)"})
        images = [out / row["file_name"] for row in rows]
        rows = [namespaced(row, namespace) for row in rows]
        dataset = snapshot(context.artifacts, workspace / "dataset", rows, images)
        return {"schema_version": request["schema_version"], "count": len(rows),
                "sample_ids": [row["sample_id"] for row in rows], "dataset": dataset, "provenance": numbers}

    def domain(self, base: Mapping[str, Any], seed: int) -> dict[str, Any]:
        """The run's domain config: ``base`` with the Job's services, detector, vocabulary, seed and pilot size."""
        params = self.params
        generator, verifier, vlm = params["generator"], params["verifier"], params.get("vlm") or {}
        options = [part for part in base["generator"]["spec"].split(";")[1:] if not part.startswith("model=")]
        spec = ";".join([f"images-api={service_url(generator['base_url'])}", *options,
                         *([f"model={generator['model']}"] if generator.get("model") else [])])
        vocab = str(Path(params["vocab_dir"]).expanduser())
        verification = {**base["verification_profile"], "verify_url": service_url(verifier["base_url"]),
                        "api_key_env": verifier.get("api_key_env"), "verify_model": verifier.get("model") or "",
                        "vlm_url": service_url(vlm["base_url"]) if vlm.get("base_url") else "",
                        "vlm_model": vlm.get("model") or base["verification_profile"].get("vlm_model"),
                        "vlm_api_key_env": vlm.get("api_key_env")}
        guardrails = {**base["guardrails"], "vocab_dir": vocab,
                      **({"smoke_pilot_n": params["candidates"]} if params.get("candidates") else {})}
        optical = base["optical_profile"]
        peoplenet = {**optical["detectors"]["peoplenet"], "model": params["detector"]}
        return {**base, "generator": {**base["generator"], "spec": spec, "token_env": generator.get("api_key_env"),
                                      "seed": seed},
                "semantic_profile": {**base["semantic_profile"], "vocab_dir": vocab},
                "optical_profile": {**optical, "detector_backend": "peoplenet",
                                    "detectors": {**optical["detectors"], "peoplenet": peoplenet}},
                "verification_profile": verification, "guardrails": guardrails}


def nothing(request: Mapping[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    """A result with no rows: why (``provenance["reason"]``) and what was planned."""
    return {"schema_version": request["schema_version"], "count": 0, "sample_ids": [], "dataset": None,
            "provenance": provenance}


def resolve(path: str) -> Path:
    """A path of the params: absolute, or relative to the model stack's package (``skills/pas-sdg/...``)."""
    given = Path(path)
    return given if given.is_absolute() else PACKAGE / given


def skill_path(path: str) -> Path:
    """A path of a domain config: absolute, or relative to the ``pas-sdg`` skill (as ``run_skill.py`` reads it)."""
    given = Path(path)
    return given if given.is_absolute() else SKILL / given


def service_url(url: str) -> str:
    """A service's URL as the run calls it: the run adds the ``/v1/...`` route, so a trailing ``/v1`` is dropped."""
    return url.rstrip("/").removesuffix("/v1")


def run_numbers(report: Mapping[str, Any]) -> dict[str, Any]:
    """What the run did: images kept, attempts and their pass rate (kept of attempted); the verifier's share:
    ``verified``, the images it judged (kept or rejected; not those dropped before it, by the generator, the person
    detector's framing check or a verifier error), and ``verifier_pass_rate``, the share of them it confirmed (None
    when it judged none); and, per target, accepted / attempts / the main drop."""
    per_target = [{key: target[key] for key in ("slot", "value", "accepted", "attempts", "main_drop_reason")
                   if key in target} for target in report.get("per_target") or ()]
    stages = report.get("stage_counts") or {}
    accepted = stages.get("accepted", 0)
    verified = accepted + stages.get("verified_rejected", 0)
    return {"images": report.get("unique_accepted_images", 0), "attempts": report.get("total_attempts"),
            "pass_rate": report.get("overall_pass_rate"), "verified": verified,
            "verifier_pass_rate": round(accepted / verified, 4) if verified else None, "per_target": per_target}


def namespaced(row: Mapping[str, Any], namespace: str) -> dict[str, Any]:
    """A run's row under the round's ``namespace``: the run numbers its samples from 0 in every run, so two rounds
    would share ``sample_id``, ``identity`` (one person per image) and image names. The image moves under
    ``sdg-<namespace>/``. Raises ValueError for an id the run does not write."""
    match = SAMPLE_ID.match(str(row.get("sample_id")))
    if match is None:
        raise ValueError(f"pas-sdg wrote an unexpected sample id {row.get('sample_id')!r}")
    renamed = {"sample_id": f"p_vtlesdgv2_{namespace}_{match.group(1)}", "identity": f"{row['identity']}_{namespace}",
               "file_name": f"sdg-{namespace}/{Path(row['file_name']).name}"}
    if "person_id" in row:
        renamed["person_id"] = f"{row['person_id']}_{namespace}"
    return {**row, **renamed}


def snapshot(artifacts: Any, root: Path, rows: Sequence[Mapping[str, Any]], images: Sequence[Path]) -> dict[str, Any]:
    """``rows`` as a ``training`` dataset snapshot (``khai.dataset.v1``): ``annotations.jsonl`` and each row's image
    (``images``, in order), written in ``root`` and stored as artifacts."""
    layout = get_format(DATA_FORMAT)
    for row, image in zip(rows, images, strict=True):
        target = root / next(iter(layout.assets(row)))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(image.resolve())
    (root / layout.manifest).write_text("".join(json.dumps(row) + "\n" for row in rows))
    names = {layout.manifest, *(name for row in rows for name in layout.assets(row))}
    files = {name: artifacts.put_file(root / name, ArtifactSchema.DATASET_FILE) for name in sorted(names)}
    return artifacts.put_json({"schema_version": SCHEMA_VERSION, "role": canonical_role(Role.TRAINING),
                               "format": DATA_FORMAT, "manifest": layout.manifest, "files": files},
                              ArtifactSchema.DATASET)
