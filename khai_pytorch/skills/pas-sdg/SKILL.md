---
name: pas-sdg
description: Use when generating targeted synthetic PAS training images for weak attributes (the data gear's `generate` step) - turning a quota plan into verifier-labelled, CCTV-degraded crops plus a per-target pass-rate report.
---

# PAS synthetic data generation (`generate`)

Wraps the SDG v2 pipeline (`sdg30k_v2`, vendored in `scripts/sdg_v2/`) as one op. A quota plan says how many
images to make per weak attribute value; the run generates, crops, degrades, verifies, keeps what the verifier
confirms, and reports attempts / accepted / pass rate per target. Labels come from the verifier, never from the
request.

## Workflow

| Step | What it does | Runs | Component | Stops the run when |
|---|---|---|---|---|
| plan | per batch, fill slots A (top / dress), A+ (beige top), B (bottom color), C (shoes), D (accessory) from the remaining quota deficits; 2-3 targets per image | in-process | `sdg_v2/plan.py` | - |
| generate | Z-Image-Turbo, OpenAI images API (`/v1/images/generations`) | remote endpoint | `sdg_v2/generators.py` | - (3 retries per image; failures count as `not_generated`) |
| detect + crop | person box, 4% pad; drop `no_person`, `feet_cut`, `head_cut`, `other_person` | `fasterrcnn` in-process, or `rfdetr` Docker | `sdg_v2/detect_fasterrcnn.py` / `detect_rfdetr.py` | detector error |
| degrade | height, JPEG quality, sharpness copied from a random real benchmark crop | in-process | `sdg_v2/degrade.py` + `calib/` | - |
| verify | `/v1/verify_pas` json, or a chat VLM asked for the same answer (`verify_model`, patch (d)); follow-up MCQ for dress / cropped jacket on the `vlm_url` VLM | remote endpoint | `sdg_v2/run.py` | - |
| accept + export | acceptance rules from the domain config; captions from verified labels | in-process | `sdg_v2/run.py`, `captions.py` | milestone accepted, `--pilot` reached, or `max_attempts_per_iter` |
| report | per-target table + totals | in-process | `scripts/build_report.py` | - |

The op entry is in `references/ops.yaml`: KHAI's `generate` operation (component `generate.synthetic`, method
`zimage_t2i_v2` in `khai_pytorch/ops/methods/synthetic/`) runs this skill for the causes a DEFT round's router
chooses to generate for, with the services of the gateway's `/model sdg` profile and the DEFT VLM.

## Inputs & Outputs

| Input | Where | Notes |
|---|---|---|
| `quota_plan` | e.g. `configs/sample_quota_plan.json` | schema `references/quota_plan.schema.json` |
| `domain_config` | `configs/domains/nv_pas_cctv.json` | generator, `optical_profile`, `semantic_profile`, `verification_profile`, `guardrails` |
| `out_dir` | any absolute path | resumable: re-run the same command |
| secrets | the env vars named by `verification_profile.api_key_env` (`PAS_API_KEY`), `vlm_api_key_env` and the generator's `token_env` (null: the service takes no key) | checked for presence only; never printed or written; each key is sent only to its own service |

| Output | Path |
|---|---|
| manifest (`count` = images) | `OUT/train_sdg_v2.jsonl` (3 rows per image: easy / medium / hard), images in `OUT/images_vtle_sdg_v2/` |
| provenance | `OUT/aug_provenance_sdg_v2.jsonl` (prompt, slots, verifier output, labels, degradation) |
| report | `OUT/run_report.json` (schema `references/run_report.schema.json`), `OUT/run_report.md` |
| run config | `OUT/_skill_config/` (generated `quotas.json`, links to `natural_dist.json` and `calib/`) |
| checkpoint | `OUT/state.json`, `OUT/batches/bNNNN/` |

Report columns: `Weak Attribute | Target | Attempts | Accepted | Pass Rate | Main Drop Reason`.
`Weak Attribute` is `<attr>: <value>` and `Target` is the planned quota count from the quota plan.

## What a quota plan can ask for

The vendored planner only makes these; `run_skill.py` refuses anything else.

| Slot | weak_attribute | target values |
|---|---|---|
| A | top outer type | shirt, sweater, cropped jacket, or any top type in `natural_dist.top` (colours drawn from it: `robe` is always white) |
| A | bottom type | dress |
| A+ | top outer color | beige |
| B | bottom color | grey, beige (bottom TYPE is not enforced: "beige pants" = beige bottom, pants ~84%) |
| C | shoe color / shoe type | grey, beige, white, brown, green, black / sandals |
| D | accessory | `<color> bag`, `<color> backpack`, `black glasses`, `black hat` |

Deficit mode only credits slot-A values shirt / sweater / cropped jacket / dress; other A targets are generated but
never counted toward their quota (use `--smoke` or small milestones for them).

## Guardrails

- `max_attempts_per_iter` (full mode): the wrapper stops the run once `state.json` `generated` reaches it.
- `vocab_dir` becomes `SDG_META_DIR`; both vocab files must exist before the run starts.
- `require_idle_gpu_for_detector`: refuses to start if the detector GPU has processes or load.
- Every image needs at least `min_targets_pass` (2) verified targets and no contradiction (unrequested dress or
  accessory, unconfirmed dress / cropped jacket).
- The dress / cropped-jacket follow-up checks call `vlm_url` (`/v1/chat/completions`) for `vlm_model`, with
  `Bearer $<vlm_api_key_env>` when it is set (never the verifier's key). The Lepton verifier does **not** expose that route (404). Without a reachable vLLM those candidates are
  dropped as `verify_error`, and the report shows it.
- Preflight: if the quota plan has a `cropped jacket` or `dress` target (or a class in
  `targeted_followup_classes`, or `camera_check` is on), `GET vlm_url/v1/models` must return 200. Otherwise
  `run_skill.py` exits before any generation call, `--dry-run` included.
- A real run (not `--dry-run`) also checks the generator (`GET /v1/models`) and the verifier (an empty image to
  `/v1/verify_pas`, refused before inference; a chat VLM verifier: `GET /v1/models`) before generating: it stops when one cannot be reached or refuses
  its key (HTTP 401 / 403).
- Detector: `fasterrcnn` needs a primary person scoring 0.7 or more (`--det-score`) and also writes bystander boxes
  scoring 0.45 or more (`--det-bystander-score`), so the `other_person` gate (conf >= 0.5) still works. `rfdetr` uses 0.3.

## How to run: smoke vs full

```bash
cd khai_pytorch/skills/pas-sdg            # from the repo root
PY=python3                                 # needs torch + torchvision + Pillow + numpy
export SDG_META_DIR=<PAS_VOCAB_DIR>        # attribute_vocab.json + accessory_vocab.json
export SDG_FRCNN_WEIGHTS=<WEIGHTS.pth>     # optional; default $TORCH_HOME/hub/checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
export PAS_API_KEY=...                     # from your secret store; never commit it
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt   # only if this Python has no CA bundle (TLS stays verified)

# check config + print the command, no calls
$PY scripts/run_skill.py --quota configs/sample_quota_plan.json --domain configs/domains/nv_pas_cctv.json --out <OUT_DIR> --smoke --dry-run
# smoke: 10 candidates
$PY scripts/run_skill.py --quota configs/sample_quota_plan.json --domain configs/domains/nv_pas_cctv.json --out <OUT_DIR> --smoke
# full: until `milestone` accepted or max_attempts_per_iter
$PY scripts/run_skill.py --quota <plan.json> --domain configs/domains/nv_pas_cctv.json --out <OUT_DIR>
# report again at any time
$PY scripts/build_report.py --out <OUT_DIR>
```

## Vendored code

`scripts/sdg_v2/` is a copy of `src/augmentation_integration/runs/sdg30k_v2/sdg_v2/` with four patches
(`references/vendor_patches.diff`):

- **(a)** `SDG_CONFIG_DIR`: one folder holding `quotas.json`, `natural_dist.json` and `calib/`. When it is unset,
  the original `ROOT/config` and `ROOT/calib` are used.
- **(b)** `--detector-backend {rfdetr,fasterrcnn}`, `--det-score`, `--det-weights`. It adds
  `detect_fasterrcnn.py`, which writes the same `dets.json` format.
- **(c)** Each service gets only its own key: `--verify-key-env` (default `PAS_API_KEY`; `''`: the verifier takes
  none) and `--vlm-key-env` (default none) with `--vlm-model` for the follow-up VLM, which was sent the
  verifier's key before. `generators.py` also takes `model=NAME` in the generator spec.
- **(d)** `--verify-model` (`verification_profile.verify_model`; empty: a `/v1/verify_pas` service): the
  verifier is an OpenAI chat endpoint, and `vlm_verify` asks that VLM for every attribute (one value from the
  dataset's vocabulary, or null) and the accessories as `<color> <item>` phrases, as JSON read into the
  `/v1/verify_pas` answer's shape, so the checks and labels are unchanged. The follow-up MCQs read the reply's
  letter when the VLM returns no logprobs (a hosted model that ignores them).

The config assets are in `scripts/sdg_v2_assets/`.
