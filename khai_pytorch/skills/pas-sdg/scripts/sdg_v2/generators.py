# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image generators behind one interface, so the local Z-Image-Turbo servers can be swapped for a remote endpoint.

    gen = make_generator(spec, size)
    stats = gen.generate_batch(jobs, raw_dir)   # writes raw_dir/<cand>.png; skips files that already exist

Spec strings:
  images-api=URL[,URL...];concurrency=N[;token_env=VAR][;model=NAME][;steps=9;guidance=0]
      OpenAI-style POST {URL}/v1/images/generations {"prompt", "size", "seed", ...} -> data[0].b64_json.
      model=NAME is sent as the request's "model" (an endpoint serving several models needs it).
      This is the API of the local servers (cosmos-local/small_t2i_server.py) and of a vLLM-Omni Z-Image endpoint
      (e.g. the Lepton pas-zimage-turbo deployment; there pass steps=9;guidance=0, and the endpoint token through
      token_env). `concurrency` = requests in flight per URL: 2 for a local 1-GPU server, about 1-2 x replicas
      for a load-balanced endpoint.
Any class with the same generate_batch() can be added here (e.g. an asyncio/httpx client).
"""
import base64
import json
import os
import queue
import threading
import time
import urllib.request


class ImagesAPIGenerator:
    def __init__(self, urls, size, concurrency=2, token=None, extra=None, retries=3, timeout=600):
        self.urls, self.size, self.concurrency = urls, size, concurrency
        self.headers = {"Content-Type": "application/json", "User-Agent": "sdg-v2"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.extra, self.retries, self.timeout = extra or {}, retries, timeout

    def generate_one(self, url, job):
        body = {"prompt": job["prompt"], "size": self.size, "seed": job["seed"], **self.extra}
        req = urllib.request.Request(url.rstrip("/") + "/v1/images/generations", data=json.dumps(body).encode(),
                                     headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return base64.b64decode(json.loads(r.read())["data"][0]["b64_json"])

    def generate_batch(self, jobs, raw_dir):
        raw_dir.mkdir(parents=True, exist_ok=True)
        q = queue.Queue()
        for j in jobs:
            if not (raw_dir / f"{j['cand']}.png").exists():
                q.put(j)
        todo, errors, lock = q.qsize(), {}, threading.Lock()

        def worker(url):
            while True:
                try:
                    j = q.get_nowait()
                except queue.Empty:
                    return
                for attempt in range(self.retries):
                    try:
                        data = self.generate_one(url, j)
                        tmp = raw_dir / f"{j['cand']}.png.tmp"
                        tmp.write_bytes(data)
                        tmp.replace(raw_dir / f"{j['cand']}.png")
                        break
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)[:200]
                        time.sleep(2 * (attempt + 1))
                else:
                    with lock:
                        errors[j["cand"]] = err

        t0 = time.time()
        ts = [threading.Thread(target=worker, args=(u,)) for u in self.urls for _ in range(self.concurrency)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        return {"generated": todo - len(errors), "errors": errors, "seconds": round(time.time() - t0, 1),
                "urls": len(self.urls)}


def make_generator(spec, size):
    kind, _, rest = spec.partition("=")
    if kind != "images-api":
        raise SystemExit(f"unknown generator {kind!r}")
    parts = rest.split(";")
    opts = dict(p.split("=", 1) for p in parts[1:] if p)
    extra = {}
    if "steps" in opts:
        extra["num_inference_steps"] = int(opts["steps"])
    if "guidance" in opts:
        extra["guidance_scale"] = float(opts["guidance"])
    if opts.get("model"):
        extra["model"] = opts["model"]
    token = os.environ.get(opts["token_env"]) if "token_env" in opts else None
    return ImagesAPIGenerator(parts[0].split(","), size, int(opts.get("concurrency", 2)), token, extra)
