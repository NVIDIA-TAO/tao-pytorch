# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operation image as the compute port drives it (the container contract): one long-lived Project container that
starts with ``khai-op idle``, each Job one ``docker exec ... khai-op run`` in its directory under the mounted
``/khai/jobs``, a Job's ``cancel`` file giving exit 10, and SIGTERM (``docker stop``) ending ``idle`` with exit 0.

Needs Docker and a built image (``make image``; ``KHAI_PYTORCH_IMAGE``, default ``khai-pytorch:dev``); skipped otherwise."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid

import pytest

from khai.core.cv.container import CANCEL_FILE, CONTRACT_VERSION, MANIFEST_FILE, PROGRESS_FILE, RESULT_FILE, Exit, JobRequest, Stage
from khai.core.cv.payloads import OPERATION_TYPE

IMAGE = os.environ.get("KHAI_PYTORCH_IMAGE", "khai-pytorch:dev")
JOBS = "/khai/jobs"            # the jobs root inside the container (packs.container.roots.jobs)
READY_TIMEOUT_S = 120


def _image_present() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


pytestmark = [pytest.mark.integration, pytest.mark.docker,
              pytest.mark.skipif(not _image_present(), reason=f"needs Docker and the image {IMAGE} (make image)")]


class ProjectContainerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.jobs = Path(self.directory.name).resolve()
        self.name = f"khai.op-test-{uuid.uuid4().hex[:8]}"
        subprocess.run(["docker", "run", "-d", "--name", self.name, "--user", f"{os.getuid()}:{os.getgid()}",
                        "-v", f"{self.jobs}:{JOBS}", IMAGE], check=True, capture_output=True)
        self.addCleanup(subprocess.run, ["docker", "rm", "-f", self.name], capture_output=True)

    def ready_line(self):
        deadline = time.monotonic() + READY_TIMEOUT_S
        while time.monotonic() < deadline:
            logs = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True).stdout
            if logs.strip():
                return json.loads(logs.splitlines()[0])
            time.sleep(0.5)
        self.fail("khai-op idle printed no ready line")

    def job(self, name):
        """A probe Job laid out on the host under the mounted jobs root; returns its directory and its exec argv."""
        directory, inside = self.jobs / "plan_d" / "project_d" / name, f"{JOBS}/plan_d/project_d/{name}"
        images = directory / "inputs" / "images"
        images.mkdir(parents=True)
        for file in ("a.png", "b.png", "c.txt"):
            (images / file).write_text("x")
        payload = {"contract_version": 1, "operation": "probe", "model": "", "pack": "", "checkpoint": "", "config": {},
                   "output": ".", "options": {"uri": f"{inside}/inputs/images", "datasets": {"image_extensions": [".png"]}}}
        request = {"operation": "probe", "payload_type": OPERATION_TYPE, "payload": payload, "plan_id": "plan_d",
                   "project_id": "project_d", "run_id": "run_d", "step_id": name, "stage": Stage.PLANNING.value,
                   "idempotency_key": name}
        (directory / "job.json").write_text(json.dumps(JobRequest.check(request, "job")))
        return directory, ["docker", "exec", self.name, "khai-op", "run", "--job", f"{inside}/job.json",
                           "--inputs", f"{inside}/inputs", "--outputs", f"{inside}/outputs"]

    def test_jobs_are_execs_in_the_idle_project_container_and_a_cancel_file_stops_one(self):
        ready = self.ready_line()
        self.assertEqual((ready["ready"], ready["contract"]), (True, CONTRACT_VERSION))
        directory, run = self.job("job_1")
        completed = subprocess.run(run, capture_output=True, text=True)
        self.assertEqual(completed.returncode, Exit.SUCCEEDED, completed.stderr)
        outputs = directory / "outputs"
        result = json.loads((outputs / RESULT_FILE).read_text())
        self.assertEqual((result["status"], result["container_contract"]), ("succeeded", CONTRACT_VERSION))
        self.assertEqual(json.loads((outputs / result["report"]).read_text())["image_count"], 2)
        self.assertTrue((outputs / MANIFEST_FILE).is_file())
        self.assertEqual(json.loads((directory / PROGRESS_FILE).read_text().splitlines()[-1])["message"], "succeeded")

        directory, run = self.job("job_2")
        subprocess.run(["docker", "exec", self.name, "touch", f"{JOBS}/plan_d/project_d/job_2/{CANCEL_FILE}"], check=True)
        self.assertEqual(subprocess.run(run, capture_output=True).returncode, Exit.CANCELLED)
        self.assertEqual(json.loads((directory / "outputs" / RESULT_FILE).read_text())["status"], "cancelled")

        subprocess.run(["docker", "stop", "-t", "10", self.name], check=True, capture_output=True)
        state = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", self.name], capture_output=True, text=True)
        self.assertEqual(state.stdout.strip(), "0")                     # idle ends cleanly on SIGTERM


if __name__ == "__main__":
    unittest.main()
