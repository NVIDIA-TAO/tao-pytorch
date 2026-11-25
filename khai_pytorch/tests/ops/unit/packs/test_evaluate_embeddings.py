# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native ``evaluate`` flow saves each row's unit vector only when the model's predictions are embeddings."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from khai_pytorch.ops import flows


def evaluate(tmp_path, predictions):
    rows = [{"sample_id": str(n)} for n in range(len(predictions))]
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    evaluator = SimpleNamespace(evaluate=lambda rows, images: {"measurements": [{}] * len(rows), "metrics": {"m": 1.0},
                                                               "predictions": predictions})
    job = {"dataset": {"manifest": str(manifest), "images": str(tmp_path)}}
    return flows.evaluate(SimpleNamespace(evaluator=evaluator), job, tmp_path)


def test_embeddings_are_saved_at_unit_length_in_row_order(tmp_path):
    result = evaluate(tmp_path, [{"embedding": [3.0, 4.0]}, {"embedding": [0.0, 2.0]}])
    np.testing.assert_allclose(np.load(tmp_path / result["embeddings"]), [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)


def test_other_predictions_save_no_embeddings(tmp_path):
    result = evaluate(tmp_path, [{"mask": [[True]], "no_target": False}])
    assert "embeddings" not in result and not (tmp_path / flows.EMBEDDINGS).exists()


def test_a_zero_embedding_is_refused(tmp_path):
    with pytest.raises(ValueError, match="nonzero"):
        evaluate(tmp_path, [{"embedding": [0.0, 0.0]}])
