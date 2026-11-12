# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer, SigLIP2 and DINOv3 packs: tiny CPU models through every declared flow, plus checkpoint
conversions checked against the reference implementations (Hugging Face transformers, timm). Never an accuracy claim."""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("needs torch (runs in the GPU image)")
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import timm
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (DINOv3ViTConfig, DINOv3ViTModel, PreTrainedTokenizerFast, SegformerConfig,
                          SegformerForSemanticSegmentation, SiglipConfig, SiglipImageProcessor, SiglipModel,
                          SiglipProcessor)
from khai.core.cv.schema import CONTRACT_VERSION
from PIL import Image
from support import with_job_values

from khai.op import flows
from khai.op.loader import discover, load_entry, load_manifest, merge, model_manifests
from khai_pytorch.ops.models.dinov3.model import build_encoder
from khai_pytorch.ops.models.segformer.model import build_network, load_network

DINOV3_VIT_S = dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536,
                    num_register_tokens=4, patch_size=16, rope_theta=100.0, layerscale_value=1e-5, query_bias=True,
                    key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True, use_gated_mlp=False, layer_norm_eps=1e-5)


def save_images(root, names, size=(56, 40)):
    generator = np.random.default_rng(0)
    (root / "images").mkdir(exist_ok=True)
    for name in names:
        Image.fromarray(generator.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(root / "images" / name)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def open_pack(model, config):
    pack_dir = discover()[model]
    manifest = load_manifest(pack_dir)
    return load_entry(pack_dir, manifest)(manifest, pack_dir, merge(manifest["defaults"], config))


class FlowRunner:
    def __init__(self, root, model, config):
        self.root, self.model, self.config = root, model, config

    def __call__(self, operation, checkpoint, **job):
        output = self.root / f"{operation}-{len(list(self.root.glob(operation + '-*')))}"
        return flows.run(with_job_values({"contract_version": CONTRACT_VERSION, "operation": operation, "model": self.model,
                                          "pack": str(discover()[self.model]), "checkpoint": str(checkpoint), "config": self.config,
                                          "output": str(output), **job})), output


class SegFormerPackTests(unittest.TestCase):
    CONFIG = {"model": {"backbone": "mit_b0", "embed_dim": 32}, "num_classes": 3, "img_size": 64, "device": "cpu",
              "task_options": {"class_ids": [0, 1, 7]}, "train": {"epochs": 1, "batch_size": 2, "lr": 1e-4}}

    def test_every_declared_flow_on_a_tiny_model(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = [f"{i}.png" for i in range(3)]
            save_images(root, names)
            (root / "labels").mkdir()
            rows = []
            for i, name in enumerate(names):
                label = np.zeros((40, 56), np.uint8); label[5:30, 10:40] = 1; label[:4] = 7; label[-3:] = 255
                Image.fromarray(label).save(root / "labels" / name)
                rows.append({"sample_id": f"s{i}", "file_name": f"images/{name}", "target": {"path": f"labels/{name}"}})
            manifest = write_rows(root / "rows.jsonl", rows)
            checkpoint = root / "init.pth"
            torch.save({"state_dict": build_network(merge(load_manifest(discover()["segformer"])["defaults"], self.CONFIG)).state_dict()}, checkpoint)
            data = {"dataset": {"manifest": manifest, "images": str(root)}}
            run = FlowRunner(root, "segformer", self.CONFIG)

            evaluation, _ = run("evaluate", checkpoint, **data)
            self.assertTrue(0 <= evaluation["metrics"]["miou"] <= 1 and 0 <= evaluation["metrics"]["pixel_accuracy"] <= 1)
            trained, output = run("train", checkpoint, training=data["dataset"], epochs=2)
            self.assertEqual([e["epoch"] for e in json.loads((output / "training.json").read_text())], [1, 2])
            checkpoint = output / trained["checkpoint"]
            self.assertEqual(torch.load(checkpoint, weights_only=True)["khai_model"], "segformer")
            _, output = run("predict", checkpoint, **data)
            self.assertEqual(len(json.loads((output / "measurements.json").read_text())), 3)
            analysis, _ = run("analyze", checkpoint, **data)
            self.assertIn("miou", analysis["metrics"])
            embedded, output = run("embed", checkpoint, **data)
            self.assertEqual((embedded["embedding_space"], np.load(output / "embeddings.npy").shape),
                             ("segformer.mit_b0.mit-gap.v1", (3, 256)))
            mined, _ = run("mine", checkpoint, **data, pool={"manifest": manifest, "images": str(root)},
                           options={"policy": {"top_k": 1, "max_samples": 2, "similarity_threshold": -1}})
            self.assertEqual(mined["status"], "succeeded")

            pack = open_pack("segformer", self.CONFIG)
            pack.load(checkpoint)
            mask = pack.predict(rows[0], root)["mask"]
            self.assertEqual(mask.shape, (40, 56))
            self.assertTrue(set(np.unique(mask)) <= {0, 1, 7})
            unknown = np.zeros((40, 56), np.uint8); unknown[0, 0] = 3  # Not in class_ids and not the ignore value.
            with self.assertRaisesRegex(ValueError, "class_ids"):
                pack.data.load_training_sample({**rows[0], "target": unknown.tolist()}, root)

    def test_dataset_ignore_value_becomes_the_channel_ignore_index_in_training(self):
        # ADE20K's raw labels: 0 = "other" (ignored), classes 1..150. Channel 0 is class 1 and must be trained.
        augmentation = model_manifests()["segformer"]["defaults"]["augmentation"]
        config = {**self.CONFIG, "task_options": {"class_ids": [1, 2, 3], "ignore_index": 0}, "augmentation": {
            key: {**value, "enable": False} if isinstance(value, dict) else False for key, value in augmentation.items()}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_images(root, ["0.png"], size=(64, 64))
            target = np.zeros((64, 64), np.uint8); target[:, 32:] = 1
            pack = open_pack("segformer", config)
            pack.model, pack.device = build_network(pack.config), torch.device("cpu")
            sample = pack.data.load_training_sample({"file_name": "images/0.png", "target": target.tolist()}, root)
            self.assertEqual(set(np.unique(sample["label"].numpy())), {0, 255})
            loss = pack.trainer.training_step(pack.data.collate([sample]))
            self.assertTrue(torch.isfinite(loss) and loss.item() > 0)

    def test_hugging_face_checkpoint_converts_to_identical_logits(self):
        torch.manual_seed(0)
        reference = SegformerForSemanticSegmentation(SegformerConfig(num_labels=3, layer_norm_eps=1e-5)).eval()
        with torch.no_grad():
            for name, buffer in reference.named_buffers():
                if name.endswith("running_mean"): buffer.normal_(0, 0.1)
                if name.endswith("running_var"): buffer.uniform_(0.5, 1.5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hf.pth"
            torch.save(reference.state_dict(), path)
            config = merge(load_manifest(discover()["segformer"])["defaults"],
                                  {"model": {"layer_norm_eps": 1e-5}, "num_classes": 3, "img_size": 64})
            network, report = load_network(path, config, torch.device("cpu"))
        x = torch.randn(2, 3, 64, 64)
        with torch.inference_mode():
            difference = (network.eval()(x) - reference(pixel_values=x).logits).abs().max().item()
        self.assertEqual(report["kept_initialized"], 0)
        self.assertLess(difference, 1e-4)


class EncoderPackTests(unittest.TestCase):
    ROWS = [("a0", "a"), ("a1", "a"), ("b0", "b"), ("b1", "b")]
    TRAIN = {"train": {"epochs": 2, "batch_size": 2, "trainable_blocks": 1}}

    def run_retrieval_flows(self, encoder, root):
        """``encoder``: ``(model, config, checkpoint, embedding space)``; returns the rows and the trained checkpoint.
        The checkpoint is read as a Job stages it: named by its sha256, without a suffix."""
        model, config, release, space = encoder
        checkpoint = root / "inputs" / hashlib.sha256(release.read_bytes()).hexdigest()
        checkpoint.parent.mkdir()
        shutil.copyfile(release, checkpoint)
        rows = [{"sample_id": sid, "file_name": f"{sid}.png", "identity": identity, "caption": identity}
                for sid, identity in self.ROWS]
        save_images(root, [r["file_name"] for r in rows])
        data = {"dataset": {"manifest": write_rows(root / "rows.jsonl", rows), "images": str(root / "images")}}
        run = FlowRunner(root, model, config)
        evaluation, _ = run("evaluate", checkpoint, **data)
        self.assertTrue(0 <= evaluation["metrics"]["retrieval_map"] <= 1)
        analysis, _ = run("analyze", checkpoint, **data)
        self.assertIn("recall_at_1", analysis["metrics"])
        embedded, output = run("embed", checkpoint, **data)
        self.assertEqual((embedded["embedding_space"], json.loads((output / "sample_ids.json").read_text())),
                         (space, [sid for sid, _ in self.ROWS]))
        mined, _ = run("mine", checkpoint, **data, pool=data["dataset"],
                       options={"policy": {"top_k": 1, "max_samples": 2, "similarity_threshold": -1}})
        self.assertEqual(mined["embedding_space"], space)
        trained, output = run("train", checkpoint, training=data["dataset"])
        log = json.loads((output / "training.json").read_text())
        self.assertEqual([entry["epoch"] for entry in log], [1, 2])
        self.assertTrue(all(np.isfinite(entry["loss"]) and entry["loss"] > 0 for entry in log))
        tuned = output / trained["checkpoint"]
        self.assertEqual(torch.load(tuned, weights_only=True)["khai_model"], model)
        retrained, _ = run("evaluate", tuned, **data)                          # loads like the release
        self.assertTrue(0 <= retrained["metrics"]["retrieval_map"] <= 1)
        return rows, tuned

    def assert_only_the_last_blocks_trained(self, before, tuned, prefixes):
        """``prefixes``: ``(trained, frozen)`` state-dict key prefixes."""
        after = torch.load(tuned, weights_only=True)["state_dict"]
        changed = {key for key, value in before.items() if not torch.equal(value, after[key])}
        trained, frozen = prefixes
        self.assertTrue(changed and all(key.startswith(trained) or "norm" in key or "head" in key for key in changed),
                        sorted(changed)[:5])
        self.assertTrue(any(key.startswith(trained) for key in changed))
        self.assertFalse({key for key in changed if key.startswith(frozen)})

    def test_siglip2_flows_and_hugging_face_equivalence(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"
            small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
            reference = SiglipModel(SiglipConfig(vision_config={**small, "image_size": 32, "patch_size": 16},
                                                 text_config={**small, "vocab_size": 64})).eval()
            reference.save_pretrained(snapshot)
            tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            processor = SiglipProcessor(SiglipImageProcessor(size={"height": 32, "width": 32}),
                                        PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"))
            processor.save_pretrained(snapshot)
            config = {"model": {"variant": "siglip2-base-patch16-224", "snapshot": str(snapshot), "image_size": 32,
                                "text_max_length": 8}, "device": "cpu",
                      "train": {"num_epochs": 2, "num_gpus": 1, "gpu_ids": [0], "precision": "fp32",
                                "siglip_loss_mask_mode": "none", "checkpointer": {"enable_topk": False}},
                      "dataset": {"train": {"batch_size": 2, "num_workers": 0, "include_attribute_metadata": False},
                                  "val": {"datasets": []}},
                      "peft": {"enabled": True, "train_logit_calibration": False,
                               "vision": {"mode": "full", "num_last_blocks": 1}, "text": {"mode": "frozen"}}}
            encoder = ("siglip2", config, snapshot / "model.safetensors", "siglip2.siglip2-base-patch16-224.image_text.v2")
            rows, tuned = self.run_retrieval_flows(encoder, root)
            self.assert_only_the_last_blocks_trained(reference.state_dict(), tuned,
                                                     ("vision_model.encoder.layers.1.", "vision_model.encoder.layers.0."))
            pack = open_pack("siglip2", config)
            pack.load(snapshot / "model.safetensors")
            inputs = pack.data.load_sample(rows[0], root / "images")
            with torch.inference_mode():
                expected = torch.nn.functional.normalize(reference.get_image_features(pixel_values=inputs["pixel_values"]), dim=-1)[0]
            np.testing.assert_allclose(pack.predict(rows[0], root / "images")["embedding"], expected.numpy(), atol=1e-6)

    def test_dinov3_flows_and_timm_equivalence(self):
        torch.manual_seed(0)
        reference = timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=0).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            save_file(reference.state_dict(), checkpoint)
            config = {"model": {"arch": "vit_s"}, "image_size": 32, "device": "cpu", **self.TRAIN}
            rows, tuned = self.run_retrieval_flows(("dinov3", config, checkpoint, "dinov3.vit_s.32.cls.v1"), root)
            self.assert_only_the_last_blocks_trained(reference.state_dict(), tuned, ("blocks.11.", "blocks.0."))
            pack = open_pack("dinov3", config)
            pack.load(checkpoint)
            image = pack.data.load_sample(rows[0], root / "images")["image"]
            self.assertEqual(tuple(image.shape), (3, 32, 32))
            with torch.inference_mode():
                expected = reference.forward_features(image[None])[0, 0]
            np.testing.assert_allclose(pack.predict(rows[0], root / "images")["embedding"], expected.numpy(), atol=1e-6)

    def test_dinov3_hugging_face_layout_converts_and_ssl_checkpoints_are_refused(self):
        torch.manual_seed(0)
        reference = DINOv3ViTModel(DINOv3ViTConfig(**DINOV3_VIT_S, image_size=32)).eval()
        with torch.no_grad():  # Release-like weights: nonzero layer scales and biases, zero q/v biases.
            for name, parameter in reference.named_parameters():
                if "lambda1" in name:
                    parameter.normal_(0, 0.5)
                elif name.endswith(("q_proj.bias", "v_proj.bias")):
                    parameter.zero_()
                elif name.endswith("bias"):
                    parameter.normal_(0, 0.05)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "hf.safetensors")
            state = {k: v.contiguous() for k, v in reference.state_dict().items()}
            save_file(state, path)
            encoder = build_encoder("vit_s", path).eval()
            x = torch.randn(2, 3, 32, 32)
            with torch.inference_mode():
                self.assertLess((encoder(x) - reference(pixel_values=x).pooler_output).abs().max().item(), 1e-4)
            save_file({**state, "layer.0.attention.q_proj.bias": torch.ones(384)}, path)
            with self.assertRaisesRegex(ValueError, "nonzero"):
                build_encoder("vit_s", path)
            save_file({"teacher.backbone.cls_token": torch.zeros(1, 1, 384), "mask_token": torch.zeros(1, 384)}, path)
            with self.assertRaisesRegex(ValueError, "SSL"):
                build_encoder("vit_s", path)


if __name__ == "__main__":
    unittest.main()
