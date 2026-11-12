# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer pack: a tiny CPU model through every declared flow, checkpoint layouts, task-token padding, and (when the
released checkpoint is present locally) equivalence with Hugging Face transformers. Never an accuracy claim."""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("needs torch (runs in the GPU image)")
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from transformers import CLIPTokenizer, OneFormerForUniversalSegmentation

from khai.core.cv.schema import CONTRACT_VERSION
from khai.op.loader import discover, load_entry, load_manifest, merge
from khai.op import flows
from khai_pytorch.ops.models.oneformer.model import build_network, load_network
from khai_pytorch.ops.models.oneformer.model.tokenizer import Tokenizer
from support import with_job_values

REPO = Path(__file__).resolve().parents[3]  # Repository root (khai.op/tests).
RELEASE = REPO / ".khai/models/oneformer_ade20k_swin_tiny"


def tiny_tokenizer(directory):
    """A character-level CLIP BPE vocabulary (no merges): enough for task and prompt strings, no download."""
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for c in chars:
        vocab.setdefault(c, len(vocab))
        vocab.setdefault(c + "</w>", len(vocab))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "vocab.json").write_text(json.dumps(vocab))
    (directory / "merges.txt").write_text("#version: 0.2\n")
    return directory, len(vocab)


def tiny_config(tokenizer, vocab_size):
    return {
        "model": {
            "backbone": {"swin": {"pretrain_img_size": 64, "embed_dim": 32, "depths": [1, 1, 1, 1], "num_heads": [1, 2, 4, 8],
                                  "window_size": 4, "drop_path_rate": 0.0}},
            "sem_seg_head": {"convs_dim": 64, "mask_dim": 64, "transformer_enc_layers": 1, "num_classes": 3},
            "one_former": {"hidden_dim": 64, "nheads": 4, "dim_feedforward": 64, "dec_layers": 2, "class_dec_layers": 1,
                           "num_object_queries": 8, "train_num_points": 256, "dropout": 0.0},
            "text_encoder": {"width": 64, "num_layers": 1, "vocab_size": vocab_size, "n_ctx": 2}},
        "dataset": {"test_min_size": 64, "test_max_size": 96, "train_crop_size": 64, "min_scale": 0.8, "max_scale": 1.2},
        "tokenizer": str(tokenizer), "class_names": ["wall", "floor", "sky"],
        "task_options": {"class_ids": [0, 1, 7]}, "device": "cpu",
        "train": {"epochs": 1, "batch_size": 2, "lr": 1e-4}}


def open_pack(config):
    pack_dir = discover()["oneformer"]
    manifest = load_manifest(pack_dir)
    return load_entry(pack_dir, manifest)(manifest, pack_dir, merge(manifest["defaults"], config))


class OneFormerPackTests(unittest.TestCase):
    def test_every_declared_flow_on_a_tiny_model(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = tiny_config(*tiny_tokenizer(root / "tokenizer"))
            generator = np.random.default_rng(0)
            (root / "images").mkdir(), (root / "labels").mkdir()
            rows = []
            for i in range(3):
                Image.fromarray(generator.integers(0, 255, (48, 72, 3), dtype=np.uint8)).save(root / f"images/{i}.png")
                label = np.zeros((48, 72), np.uint8); label[5:30, 10:40] = 1; label[:4] = 7; label[-3:] = 255
                Image.fromarray(label).save(root / f"labels/{i}.png")
                rows.append({"sample_id": f"s{i}", "file_name": f"images/{i}.png", "target": {"path": f"labels/{i}.png"}})
            manifest = root / "rows.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            pack = open_pack(config)
            checkpoint = root / "init.pth"
            torch.save({"state_dict": build_network(pack.config).state_dict()}, checkpoint)
            data = {"dataset": {"manifest": str(manifest), "images": str(root)}}

            def run(operation, weights, **job):
                output = root / f"{operation}-{len(list(root.glob(operation + '-*')))}"
                return flows.run(with_job_values({"contract_version": CONTRACT_VERSION, "operation": operation, "model": "oneformer",
                                                  "pack": str(discover()["oneformer"]), "checkpoint": str(weights), "config": config,
                                                  "output": str(output), **job})), output

            evaluation, _ = run("evaluate", checkpoint, **data)
            self.assertTrue(0 <= evaluation["metrics"]["miou"] <= 1)
            trained, output = run("train", checkpoint, training=data["dataset"], epochs=2)
            self.assertEqual([e["epoch"] for e in json.loads((output / "training.json").read_text())], [1, 2])
            self.assertTrue(all(np.isfinite(e["loss"]) and e["loss"] > 0 for e in json.loads((output / "training.json").read_text())))
            checkpoint = output / trained["checkpoint"]
            saved = torch.load(checkpoint, weights_only=True)
            self.assertEqual((saved["khai_model"], set(saved["criterion"])), ("oneformer", {"logit_scale"}))
            _, output = run("predict", checkpoint, **data)
            self.assertEqual(len(json.loads((output / "measurements.json").read_text())), 3)
            self.assertIn("miou", run("analyze", checkpoint, **data)[0]["metrics"])
            embedded, output = run("embed", checkpoint, **data)
            self.assertEqual((embedded["embedding_space"], np.load(output / "embeddings.npy").shape), ("oneformer.swin-32.res5-gap.v1", (3, 256)))
            mined, _ = run("mine", checkpoint, **data, pool=data["dataset"],
                           options={"policy": {"top_k": 1, "max_samples": 2, "similarity_threshold": -1}})
            self.assertEqual(mined["status"], "succeeded")

            pack.load(checkpoint)
            mask = pack.predict(rows[0], root)["mask"]
            self.assertEqual(mask.shape, (48, 72))
            self.assertTrue(set(np.unique(mask)) <= {0, 1, 7})
            sample = pack.data.load_training_sample(rows[0], root)
            self.assertEqual(sample["masks"].shape[1:], (64, 64))
            self.assertEqual(sample["texts"].shape, (6, 77))  # num_object_queries - n_ctx prompts.

    def test_checkpoint_layouts_and_task_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer, vocab = tiny_tokenizer(root / "tokenizer")
            config = open_pack(tiny_config(tokenizer, vocab)).config
            state = build_network(config).state_dict()
            # TAO Lightning: "model." prefix, criterion tensors, and an unused Swin classification head.
            tao = {**{"model." + k: v for k, v in state.items()}, "criterion.logit_scale": torch.tensor(2.5),
                   "criterion.empty_weight": torch.ones(4), "model.backbone.head.weight": torch.zeros(1000, 256)}
            torch.save({"state_dict": tao}, root / "tao.pth")
            network, report, criterion = load_network(root / "tao.pth", config, torch.device("cpu"))
            self.assertEqual((report["loaded"], float(criterion["logit_scale"])), (len(state), 2.5))
            torch.save({"model.pixel_level_module.encoder.x": torch.zeros(1)}, root / "hf.pth")
            with self.assertRaisesRegex(ValueError, "original .pth"):
                load_network(root / "hf.pth", config, torch.device("cpu"))
            zero, eos = Tokenizer(tokenizer, "zero")("the task is semantic", 77), Tokenizer(tokenizer, "eos")("the task is semantic", 77)
            self.assertEqual((int(zero[-1]), int(eos[-1])), (0, 1))  # 1 = <|endoftext|> in the tiny vocabulary.
            self.assertTrue(torch.equal(zero[:10], eos[:10]))

    @unittest.skipUnless((RELEASE / "150_16_swin_t_oneformer_ade20k_160k.pth").is_file(), "released OneFormer not downloaded")
    def test_released_checkpoint_matches_hugging_face_transformers(self):
        with tempfile.TemporaryDirectory():
            config = open_pack({"tokenizer": str(RELEASE), "device": "cpu"}).config
            network, report, _ = load_network(RELEASE / "150_16_swin_t_oneformer_ade20k_160k.pth", config, torch.device("cpu"))
        self.assertEqual(report["kept_initialized"], 0)
        reference = OneFormerForUniversalSegmentation.from_pretrained(RELEASE).eval()
        encoded = CLIPTokenizer.from_pretrained(RELEASE)(["the task is semantic"], padding="max_length", max_length=77, return_tensors="pt")
        task = encoded.input_ids * encoded.attention_mask
        torch.manual_seed(0)
        x = torch.randn(1, 3, 256, 320)
        with torch.inference_mode():
            ours, theirs = network.eval()(x, task.float()), reference(pixel_values=x, task_inputs=task)
        self.assertLess((ours["pred_logits"] - theirs.class_queries_logits).abs().max().item(), 1e-3)
        self.assertLess((ours["pred_masks"] - theirs.masks_queries_logits).abs().max().item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
