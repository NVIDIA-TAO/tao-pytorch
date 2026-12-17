# pas-sdg run report

- out_dir: `<OUT_DIR>`
- manifest_path: `<OUT_DIR>/train_sdg_v2.jsonl` (21 rows)
- unique_accepted_images: **7**
- total_attempts: 10
- overall_pass_rate: **70.0%**
- batches_done: 1
- stages: accepted 7, framing_drop 3

| Weak Attribute | Target | Attempts | Accepted | Pass Rate | Main Drop Reason |
|---|---|---:|---:|---:|---|
| top outer type: sweater | 5 | 5 | 3 | 60.0% | other_person [2/2] |
| bottom color: beige | 10 | 10 | 7 | 70.0% | other_person [3/3] |
| shoe type: sandals | 4 | 4 | 3 | 75.0% | other_person [1/1] |
| top outer type: shirt | 5 | 5 | 4 | 80.0% | other_person [1/1] |

Drop reasons over all rejected candidates (one candidate can have several):

- other_person: 3

Guardrail: `{"max_attempts_per_iter": null, "stopped_by_guardrail": false, "returncode": 0, "wall_s": 15.0, "smoke": true}`
