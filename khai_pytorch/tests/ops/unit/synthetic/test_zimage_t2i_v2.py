# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``zimage_t2i_v2`` method: a round's chosen causes to one ``pas-sdg`` run and a training snapshot (the run is
faked; the services are never called)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from khai.core.cv import defaults
from khai.core.cv.schema import kind_schemas
from khai.core.cv.vocab import Method, Module, Role
from khai.core.errors import ValidationError
from khai.core.validation import validate_json
from khai.op import registry
from khai.op.datasets import dataset_rows, require_disjoint
from khai.op.jobs.jobs import JobArtifacts
from khai_pytorch.ops.methods.synthetic import zimage_t2i_v2 as module
from khai_pytorch.ops.methods.synthetic.zimage_t2i_v2 import ZImageT2IV2

GENERATOR = {"base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo", "api_key_env": "KHAI_SDG_KEY_G"}
VERIFIER = {"base_url": "https://verifier.example/", "api_key_env": "KHAI_SDG_KEY_V"}
VLM = {"base_url": "http://host.docker.internal:8000/v1", "model": "qwen3-vl", "api_key_env": "KHAI_DEFT_API_KEY"}
# The PeopleNet ONNX file the host puts in the site's models store and names in the params (the run is faked).
DETECTOR_DIR = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
DETECTOR = Path(DETECTOR_DIR.name) / "resnet34_peoplenet_int8.onnx"
DETECTOR.write_bytes(b"onnx")


def params(**override):
    base = defaults.load({})["methods"]["synthetic"]["zimage_t2i_v2"]
    return {**base, "generator": GENERATOR, "verifier": VERIFIER, "vocab_dir": "/data/pas/vocab",
            "detector": str(DETECTOR), **override}


def request(names=("shoe color=white", "bottom type=dress"), generates=True, namespace="i2"):
    """A round's routing as khai's failure router writes it: the causes it sends to generation (the round mines the
    other failures), or none when every failure goes to mining."""
    causes = [{"cause": f"RC-{number:02d}", "name": name, "failures": 4} for number, name in enumerate(names, 1)]
    if generates:
        choice = {"actions": ["mine", "generate"], "share": 0.2, "causes": causes,
                  "reason": "the causes advised generate hold 20% of the open failures: the round generates for them "
                            "and mines the others"}
    else:
        choice = {"actions": ["mine"], "share": 0.0, "causes": [],
                  "reason": "no cause is advised generate: every failure goes to mining"}
    routing = {"schema_version": 1, "task_profile": "attributes.pas.v1", "report_digest": "b" * 64,
               "rules_digest": "c" * 64, "status": "proposed", "decisions": [], "choice": choice}
    return {"schema_version": 1, "routing": routing, "namespace": namespace}


class FakeRun:
    """Stands for ``subprocess.run``: writes what the real run would (``accepted`` images, 3 rows each, numbered from 0
    as every run does) and keeps each command with the quota plan and domain config it was given."""

    def __init__(self, accepted=2, returncode=0):
        self.accepted, self.returncode, self.calls = accepted, returncode, []

    def __call__(self, command, **kwargs):
        def argument(flag):
            return command[command.index(flag) + 1]

        self.calls.append({"command": command, "kwargs": kwargs, "plan": json.loads(Path(argument("--quota")).read_text()),
                           "domain": json.loads(Path(argument("--domain")).read_text())})
        out = Path(argument("--out"))
        (out / "images_vtle_sdg_v2").mkdir(parents=True, exist_ok=True)
        rows = []
        for k in range(self.accepted):
            image = f"images_vtle_sdg_v2/sdg_v2_{k:05d}.jpg"
            (out / image).write_bytes(f"{out} image {k}".encode())
            identity = f"synthetic_zimage_v2__{k:05d}_vtle_aug{k}"
            for kind, query_type in (("e", "easy"), ("m", "medium"), ("h", "hard")):
                rows.append({"sample_id": f"p_vtlesdgv2_{k:07d}_{kind}", "file_name": image, "identity": identity,
                             "person_id": identity, "caption": "white sneakers", "query_type": query_type,
                             "dataset": "NV_Internal_V2", "image_attr_values": [1, 2, 3, 4, 5, 6, 1],
                             "text_attr_values": [-1, -1, -1, -1, 5, -1, -1], "image_accessory_ids": [],
                             "text_accessory_ids": [], "is_augmented": True})
        if rows:
            (out / "train_sdg_v2.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        # 10 attempts: the verifier rejects 3, the person detector's framing check drops the rest it does not keep
        stages = {"accepted": self.accepted, "verified_rejected": 3, "framing_drop": 7 - self.accepted}
        report = {"unique_accepted_images": self.accepted, "total_attempts": 10, "overall_pass_rate": self.accepted / 10,
                  "stage_counts": stages,
                  "per_target": [{"slot": "C", "value": "white", "accepted": self.accepted, "attempts": 10,
                                  "main_drop_reason": "read as 'grey'", "target": 4}]}
        (out / "run_report.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=self.returncode)


class Job:
    """A Job's context: a workspace and a real artifact store under one temporary folder."""

    def __init__(self, test):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "workspace").mkdir()
        self.context = SimpleNamespace(workspace=root / "workspace", artifacts=JobArtifacts(root / "inputs", root / "out"))


def generate(test, method_params=None, run=None, **request_args):
    """The method's result for one request, with the run faked; (result, fake run, job)."""
    job, run = Job(test), run or FakeRun()
    with mock.patch.object(module.subprocess, "run", run):
        result = ZImageT2IV2(method_params or params()).run(request(**request_args), job.context)
    return result, run, job


class RegistrationTests(unittest.TestCase):
    def test_the_method_is_the_synthetic_modules_zimage_t2i_v2_with_the_defaults_params(self):
        self.assertIs(registry.get(Module.SYNTHETIC, Method.ZIMAGE_T2I_V2), ZImageT2IV2)
        self.assertEqual(ZImageT2IV2(params()).params["milestone"], 500)

    def test_the_requests_here_are_khais_generate_requests(self):
        for generates in (True, False):
            validate_json(request(generates=generates), kind_schemas("generator")[0])

    def test_an_invalid_param_is_refused(self):
        for bad in ({"count": 0}, {"exclude": [""]}, {"generator": {"model": "m"}}, {"detector": 3}):
            with self.assertRaises(ValidationError, msg=bad):
                ZImageT2IV2(params(**bad))


class NothingToMakeTests(unittest.TestCase):
    def test_a_round_that_sends_every_failure_to_mining_makes_nothing_and_runs_nothing(self):
        result, run, _ = generate(self, generates=False)

        self.assertEqual((result["count"], result["dataset"], run.calls), (0, None, []))
        self.assertEqual(result["provenance"]["reason"], "no cause is advised generate: every failure goes to mining")
        validate_json(result, kind_schemas("generator")[1])

    def test_a_round_that_also_mines_generates_for_the_causes_sent_to_generation(self):
        result, run, _ = generate(self, names=("shoe color=white",))

        self.assertEqual(len(run.calls), 1)
        self.assertEqual([target["target"] for target in run.calls[0]["plan"]["targets"]], ["white"])
        self.assertEqual((result["count"], result["provenance"]["causes"]), (6, ["RC-01"]))

    def test_causes_the_run_cannot_make_are_listed_and_nothing_runs(self):
        result, run, _ = generate(self, names=("bottom type=leggings",))

        self.assertEqual((result["count"], run.calls), (0, []))
        self.assertEqual([u["cause"] for u in result["provenance"]["unsupported"]], ["RC-01"])
        self.assertEqual(result["provenance"]["causes"], ["RC-01"])

    def test_without_the_sdg_services_the_job_fails_and_names_the_command(self):
        with self.assertRaisesRegex(ValueError, "generator and verifier.*/model sdg"):
            generate(self, method_params=params(generator=None, verifier=None))

    def test_without_the_datasets_vocabulary_the_job_fails(self):
        with self.assertRaisesRegex(ValueError, "vocab_dir"):
            generate(self, method_params=params(vocab_dir=None))

    def test_without_the_person_detectors_file_the_job_fails_before_it_runs(self):
        catalog = defaults.load({})["methods"]["synthetic"]["zimage_t2i_v2"]["detector"]  # not prepared by the host
        for detector in (None, catalog, str(DETECTOR.with_name("missing.onnx"))):
            run = FakeRun()
            with self.assertRaisesRegex(ValueError, "person detector's ONNX file", msg=detector):
                generate(self, method_params=params(detector=detector), run=run)
            self.assertEqual(run.calls, [])

    def test_a_run_that_fails_fails_the_job_with_its_exit_code(self):
        with self.assertRaisesRegex(RuntimeError, "exited 3"):
            generate(self, run=FakeRun(returncode=3))

    def test_a_run_that_accepts_no_image_makes_nothing_and_gives_its_numbers(self):
        result, _, _ = generate(self, run=FakeRun(accepted=0))

        self.assertEqual((result["count"], result["dataset"]), (0, None))
        self.assertEqual(result["provenance"]["run"]["attempts"], 10)
        self.assertEqual((result["provenance"]["run"]["verified"], result["provenance"]["run"]["verifier_pass_rate"]),
                         (3, 0.0))
        self.assertIn("no image", result["provenance"]["reason"])

    def test_the_verifiers_pass_rate_counts_only_the_images_it_judged(self):
        result, _, _ = generate(self, run=FakeRun(accepted=2))

        run = result["provenance"]["run"]
        # 2 kept of 10 attempted; the verifier judged 5 (2 kept, 3 rejected): the framing drops never reached it
        self.assertEqual((run["images"], run["pass_rate"], run["verified"], run["verifier_pass_rate"]), (2, 0.2, 5, 0.4))
        # a report without stage counts: the verifier's numbers are unknown, not zero
        self.assertEqual((module.run_numbers({})["verified"], module.run_numbers({})["verifier_pass_rate"]), (0, None))


class RunConfigTests(unittest.TestCase):
    def test_the_run_calls_the_jobs_services_each_with_only_its_own_key_name(self):
        _, run, _ = generate(self, method_params=params(vlm=VLM))
        domain = run.calls[0]["domain"]

        spec = domain["generator"]["spec"]
        self.assertTrue(spec.startswith("images-api=http://127.0.0.1:8091;"), spec)
        self.assertIn(";model=Tongyi-MAI/Z-Image-Turbo", spec)
        self.assertIn(";steps=9;guidance=0", spec)
        self.assertEqual(domain["generator"]["token_env"], "KHAI_SDG_KEY_G")
        verification = domain["verification_profile"]
        self.assertEqual((verification["verify_url"], verification["api_key_env"], verification["verify_model"]),
                         ("https://verifier.example", "KHAI_SDG_KEY_V", ""))  # a /v1/verify_pas service
        self.assertEqual((verification["vlm_url"], verification["vlm_model"], verification["vlm_api_key_env"]),
                         ("http://host.docker.internal:8000", "qwen3-vl", "KHAI_DEFT_API_KEY"))
        self.assertEqual((domain["guardrails"]["vocab_dir"], domain["semantic_profile"]["vocab_dir"]),
                         ("/data/pas/vocab", "/data/pas/vocab"))

    def test_the_run_detects_people_with_the_peoplenet_file_the_host_prepared(self):
        _, run, _ = generate(self)
        optical = run.calls[0]["domain"]["optical_profile"]

        self.assertEqual(optical["detector_backend"], "peoplenet")
        peoplenet = optical["detectors"]["peoplenet"]
        self.assertEqual((peoplenet["model"], peoplenet["device_gpu"]), (str(DETECTOR), "cpu"))
        self.assertEqual((peoplenet["person_score_thresh"], peoplenet["other_person_thresh"]), (0.7, 0.3))

    def test_a_verifier_with_a_model_is_a_chat_vlm_the_run_asks_for_the_attributes(self):
        verifier = {"base_url": "https://vlm.example/v1/", "model": "chat-vlm", "api_key_env": "KHAI_SDG_KEY_V"}
        _, run, _ = generate(self, method_params=params(verifier=verifier))
        verification = run.calls[0]["domain"]["verification_profile"]

        self.assertEqual((verification["verify_url"], verification["verify_model"], verification["api_key_env"]),
                         ("https://vlm.example", "chat-vlm", "KHAI_SDG_KEY_V"))

    def test_a_keyless_service_gets_no_key_name(self):
        keyless = {key: value for key, value in GENERATOR.items() if key != "api_key_env"}
        _, run, _ = generate(self, method_params=params(generator=keyless, verifier={"base_url": "http://v:1"}))
        domain = run.calls[0]["domain"]

        self.assertIsNone(domain["generator"]["token_env"])
        self.assertIsNone(domain["verification_profile"]["api_key_env"])
        self.assertIsNone(domain["verification_profile"]["vlm_api_key_env"])

    def test_a_pilot_run_of_the_params_candidates_never_waits_for_an_idle_gpu(self):
        _, run, _ = generate(self, method_params=params(candidates=40))
        call = run.calls[0]

        self.assertIn("--smoke", call["command"])
        self.assertIn("--skip-gpu-check", call["command"])
        self.assertEqual(call["domain"]["guardrails"]["smoke_pilot_n"], 40)
        self.assertEqual(Path(call["kwargs"]["cwd"]), module.SKILL)

    def test_without_a_candidates_limit_the_run_goes_to_the_milestone(self):
        _, run, _ = generate(self, method_params=params(candidates=None))

        self.assertNotIn("--smoke", run.calls[0]["command"])
        self.assertEqual(run.calls[0]["plan"]["milestone"], 500)

    def test_without_a_vlm_the_dress_and_cropped_jacket_causes_are_left_out(self):
        result, run, _ = generate(self, names=("shoe color=white", "bottom type=dress", "top outer type=cropped jacket"))

        self.assertEqual([target["target"] for target in run.calls[0]["plan"]["targets"]], ["white"])
        self.assertEqual([e["cause"] for e in result["provenance"]["excluded"]], ["RC-02", "RC-03"])
        _, with_vlm, _ = generate(self, method_params=params(vlm=VLM), names=("shoe color=white", "bottom type=dress"))
        self.assertEqual([target["target"] for target in with_vlm.calls[0]["plan"]["targets"]], ["white", "dress"])

    def test_each_rounds_namespace_seeds_its_run_differently(self):
        _, first, _ = generate(self, namespace="i2")
        _, again, _ = generate(self, namespace="i2")
        _, second, _ = generate(self, namespace="i3")
        seeds = [run.calls[0]["domain"]["generator"]["seed"] for run in (first, again, second)]

        self.assertEqual(seeds[0], seeds[1])
        self.assertNotEqual(seeds[0], seeds[2])


class SnapshotTests(unittest.TestCase):
    def test_the_rows_are_a_training_snapshot_under_the_rounds_namespace(self):
        result, _, job = generate(self)

        validate_json(result, kind_schemas("generator")[1])
        self.assertEqual(result["count"], 6)
        bundle, rows, _ = dataset_rows(job.context.artifacts, result["dataset"], Role.TRAINING)
        self.assertEqual((bundle["format"], bundle["role"]), ("retrieval.identities", "training"))
        self.assertEqual(sorted(rows), sorted(result["sample_ids"]))
        row = rows["p_vtlesdgv2_i2_0000001_m"]
        self.assertEqual((row["identity"], row["person_id"], row["file_name"]),
                         ("synthetic_zimage_v2__00001_vtle_aug1_i2", "synthetic_zimage_v2__00001_vtle_aug1_i2",
                          "sdg-i2/sdg_v2_00001.jpg"))
        self.assertEqual(row["text_attr_values"], [-1, -1, -1, -1, 5, -1, -1])
        self.assertEqual(result["provenance"]["causes"], ["RC-01", "RC-02"])
        self.assertEqual(result["provenance"]["run"]["images"], 2)

    def test_two_rounds_rows_join_one_training_set(self):
        first, _, first_job = generate(self, namespace="i2")
        second, _, second_job = generate(self, namespace="i3")

        self.assertFalse(set(first["sample_ids"]) & set(second["sample_ids"]))
        require_disjoint(dataset_rows(first_job.context.artifacts, first["dataset"], Role.TRAINING),
                         dataset_rows(second_job.context.artifacts, second["dataset"], Role.TRAINING))

    def test_a_row_the_run_did_not_number_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unexpected sample id"):
            module.namespaced({"sample_id": "p_other_1", "identity": "x", "file_name": "a.jpg"}, "i2")


if __name__ == "__main__":
    unittest.main()
