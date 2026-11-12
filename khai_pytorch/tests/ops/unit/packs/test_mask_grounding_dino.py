# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO pack: real model operations on tiny CPU inputs, never an accuracy claim."""
import importlib.util
import unittest

from khai.op.loader import PACKS_ROOT, discover, load_entry, load_manifest, model_manifests
from khai.op.tasks.segmentation.referring import TASK as referring_task

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("needs torch (runs in the GPU image)")
import ast
import json
import tempfile
from pathlib import Path

from types import SimpleNamespace

import numpy as np
from PIL import Image
from pycocotools import mask as mask_api
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from support import resolved

from khai_data_services.ops.components.data_enhancer import MiningRequest, RowSet
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.models.mask_grounding_dino.dataloader import Preprocess, ReferringDataset, child
from khai_pytorch.ops.models.mask_grounding_dino.model import MaskGDINOModel, load_model
from khai_pytorch.ops.models.mask_grounding_dino.model.transformer.attention import (
    GDINOMultiScaleDeformableAttention,
)
from khai_pytorch.ops.models.mask_grounding_dino.pack import MaskGroundingDinoPack


class MaskGroundingDinoPackTests(unittest.TestCase):
    def test_unset_text_assets_report_a_readiness_blocker(self):
        """Null asset placeholders report missing setup without raising a path error."""
        manifest = model_manifests()['mask_grounding_dino']
        pack = MaskGroundingDinoPack(manifest, Path('.'), manifest['defaults'])
        result = pack.selfcheck()
        self.assertFalse(result['facts']['text_assets_ready'])
        self.assertIn('Local BERT assets are missing', result['blockers'][0])

    def test_active_python_sources_have_no_external_model_repository_imports(self):
        """Inspect the actual worker package; an empty or missing source tree must fail the check."""
        sources = list(PACKS_ROOT.rglob('*.py'))
        self.assertTrue(sources)
        for path in sources:
            for node in ast.walk(ast.parse(path.read_text())):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ''] if isinstance(node, ast.ImportFrom) else []
                self.assertFalse(any(n.startswith(('nvidia_tao', 'detectron2', 'groundingdino')) for n in names), str(path))

    def test_attention_supports_gradients_without_a_compiled_extension(self):
        layer = GDINOMultiScaleDeformableAttention(16, 4, 2, 2, batch_first=True)
        query = torch.randn(1, 3, 16, requires_grad=True)
        value = torch.randn(1, 5, 16, requires_grad=True)
        output = layer(query, value=value, reference_points=torch.rand(1, 3, 2, 2),
                       spatial_shapes=torch.tensor([[2, 2], [1, 1]]), level_start_index=torch.tensor([0, 4]))
        output.square().sum().backward()
        self.assertEqual(tuple(output.shape), (1, 3, 16))
        self.assertTrue(torch.isfinite(value.grad).all())
        self.assertGreater(value.grad.abs().sum().item(), 0)

    def test_real_model_through_every_deft_component(self):
        serialize = referring_task.serialize
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = root / 'text'; text.mkdir()
            (text / 'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n.\n?\nred\nobject\nblue\n')
            BertTokenizerFast(vocab_file=str(text/'vocab.txt')).save_pretrained(text)
            BertModel(BertConfig(vocab_size=10, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64)).save_pretrained(text)
            options = {'hidden_dim': 256, 'nheads': 8, 'enc_layers': 1, 'dec_layers': 6, 'dim_feedforward': 64,
                       'num_queries': 4, 'num_region_queries': 4, 'activation_checkpoint': False,
                       'text_encoder_type': str(text), 'max_text_len': 256}
            defaults = model_manifests()['mask_grounding_dino']['defaults']   # the recipe beneath the tiny settings
            config = {**defaults, 'model': options, 'device': 'cpu', 'image_size': 128,
                      'train_env': {'KHAI_DEFT_EPOCHS': '1', 'KHAI_DEFT_BATCH_SIZE': '1',
                                    'KHAI_DEFT_LEARNING_RATE': '.00001', 'KHAI_DEFT_BACKBONE_LEARNING_RATE': '.000001'}}
            torch.set_num_threads(2)
            torch.manual_seed(2)
            Image.fromarray(np.full((128,128,3), 180, dtype=np.uint8)).save(root/'image.png')
            mask = np.zeros((128,128), dtype=np.uint8); mask[24:90,20:95] = 1
            rle = mask_api.encode(np.asfortranarray(mask)); rle['counts'] = rle['counts'].decode()
            rows = [{'image_id': i, 'file_name': 'image.png', 'grounding': {'expression_id': 0, 'sent_id': 0,
                     'expression': expression, 'regions': [{'mask': rle}]}} for i, expression in enumerate(['red object', 'blue object'])]
            pack_dir = discover()['mask-grounding-dino']
            pack = load_entry(pack_dir, load_manifest(pack_dir))(load_manifest(pack_dir), pack_dir, config)
            pack.resolved = resolved()                       # the decision values a Job carries
            pack.model, pack.device = MaskGDINOModel(**options), torch.device('cpu')
            # Trainer: the core loop with this model's loss, optimizer and checkpoint format.
            output = root / 'output'; output.mkdir()
            produced = pack.train(TrainingJob(rows[:1], root, output, epochs=2))
            self.assertEqual(produced, output/'model.pth')
            self.assertEqual([entry['epoch'] for entry in json.loads((output/'training.json').read_text())], [1, 2])
            pack.load(output/'model.pth')
            # Inferencer + Evaluator: shared scoring plus this model's diagnostics.
            prediction = pack.predict(rows[0], root)
            self.assertEqual(set(serialize(prediction)), {'no_target', 'mask'})
            evaluation = pack.evaluator.evaluate(rows, root)
            self.assertEqual([m['img_id'] for m in evaluation['measurements']], [0, 1])
            self.assertTrue(0 <= evaluation['metrics']['mean_expression_iou'] <= 1)
            self.assertIn('target_presence_accuracy', evaluation['metrics'])
            # GapAnalyzer: task failures plus this model's expression-length slice.
            report = pack.gap_analyzer.analyze(SimpleNamespace(rows=rows, measurements=evaluation['measurements'], predictions=None))
            self.assertEqual((report['sample_count'], report['samples'][0]['slices']['expression_length']), (2, 'short'))
            # DataEnhancer: model-native text embeddings, mining and pseudo labels.
            vectors = pack.data_enhancer.embed(rows, root)
            self.assertEqual(len(vectors), 2)
            self.assertTrue(all(abs(np.linalg.norm(v) - 1) < 1e-6 and v.shape == (256,) for v in vectors.values()))
            self.assertEqual(pack.data_enhancer.embedding_space(), 'mask-grounding-dino.text.v1')
            forced = {**report, 'samples': [{**s, 'bad': i == 0} for i, s in enumerate(report['samples'])]}
            mined = pack.data_enhancer.mine(MiningRequest(forced, RowSet(rows[:1], root), RowSet(rows[1:], root), {'top_k': 1, 'max_samples': 1, 'similarity_threshold': -1}))
            self.assertEqual([r['image_id'] for r in mined['rows']], [1])
            labeled = pack.data_enhancer.pseudo_label(rows, root)
            self.assertTrue(all(r['grounding']['regions'][0].get('pseudo_label') for r in labeled))
            tensor, target, originals, _ = ReferringDataset(rows[:1], root, Preprocess.from_config(config, "cpu"))[0]
            self.assertEqual((tuple(tensor.shape), target['caption'], tuple(originals.shape)), ((1, 4, 128, 128), 'red object .', (1, 128, 128)))
            incompatible = root / 'invalid.pth'
            torch.save({'state_dict': {}}, incompatible)
            with self.assertRaisesRegex(ValueError, 'complete unencrypted'):
                load_model(incompatible, config, torch.device('cpu'))
            with self.assertRaisesRegex(ValueError, 'escapes'):
                child(root, '../escape.png')


if __name__ == '__main__':
    unittest.main()
