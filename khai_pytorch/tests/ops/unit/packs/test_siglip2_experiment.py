# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executable inherited SigLIP2 experiments on tiny staged models."""
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

try:
    import onnxruntime
except ImportError:
    onnxruntime = None
import numpy as np
import pytest
import torch
from khai.core.cv.config import load_model
from khai.op.loader import load_manifest
from khai.op.postprocess import apply_postprocess
from khai.op.progress import active
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.lightning import launch as launch_script
from khai_pytorch.ops.models.siglip2.model.loss import PairMetadata
from khai_pytorch.ops.models.siglip2.model.objective import Features, contrastive_loss
from khai_pytorch.ops.models.siglip2.pack import SigLIP2Pack
from khai_pytorch.ops.models.siglip2.scripts.experiment import main as experiment_main
from khai_pytorch.ops.models.siglip2.scripts.export import CombinedExport, export_onnx
from khai_pytorch.ops.models.siglip2.scripts.inference import SigLIP2Inferencer
from khai_pytorch.ops.models.siglip2.utils.experiment import validate_experiment
from khai_pytorch.ops.models.siglip2.utils.lora import LoRALinear
from khai_pytorch.ops.models.siglip2.utils.training_state import (
    TrainingCheckpoints,
    TrainingState,
    check_compatible,
)
from siglip2_support import SIGLIP2_PACK_DIR, single_thread, staged_model  # noqa: F401


def experiment_config(staged):
    """Override production recipe settings for a two-pair CPU experiment."""
    return load_model('siglip2', {
        'device': 'cpu', 'model': {'variant': staged.version, 'snapshot': str(staged.root), 'image_size': 8,
                                 'text_max_length': 8},
        'train': {'num_gpus': 1, 'gpu_ids': [0], 'num_epochs': 2, 'precision': 'fp32',
                  'siglip_loss_mask_mode': 'none', 'checkpointer': {'enable_topk': False, 'replace_periodic': False},
                  'optim': {'vision_lr': .001, 'text_lr': .001, 'logit_lr': .001, 'warmup_steps': 0}},
        'dataset': {'train': {'batch_size': 2, 'num_workers': 0, 'datasets': [], 'include_attribute_metadata': False},
                    'val': {'datasets': [], 'num_workers': 0, 'metadata_match_eval': False}},
        'peft': {'enabled': False},
    })


def test_paired_training_and_portable_reload(staged_model, tmp_path):
    """Both fixed and NaFlex towers train and their final checkpoint reloads strictly."""
    config = experiment_config(staged_model)
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    before = deepcopy(pack.model.inner.state_dict())
    rows = []
    for name, color in [('red', 'red'), ('blue', 'blue')]:
        Image.new('RGB', (10, 10), color).save(tmp_path / (name + '.png'))
        rows.append({'file_name': name + '.png', 'caption': name + ' shirt'})
    output = tmp_path / 'training'
    checkpoint = pack.train(TrainingJob(rows, tmp_path, output))
    assert checkpoint.is_file()
    assert (output / 'resume.ckpt').is_file()
    assert (output / 'training.json').is_file()
    assert any(not torch.equal(before[name], value) for name, value in pack.model.inner.state_dict().items())
    reloaded = SigLIP2Pack(pack.manifest, pack.pack_dir, config)
    reloaded.load(checkpoint)
    for name, value in reloaded.model.inner.state_dict().items():
        torch.testing.assert_close(value, pack.model.inner.state_dict()[name])


def test_lora_zero_initialization_and_frozen_base():
    """LoRA starts at the original function and gradients only train the adapter."""
    original = torch.nn.Linear(3, 4)
    adapter = LoRALinear(original, {'rank': 2, 'alpha': 4, 'dropout': 0.0})
    inputs = torch.randn(2, 3)
    torch.testing.assert_close(adapter(inputs), original(inputs))
    adapter(inputs).sum().backward()
    assert original.weight.grad is None
    assert adapter.lora_B.grad is not None and adapter.lora_B.grad.abs().sum() > 0


def test_per_query_promoted_positives_have_total_configured_weight():
    """Metadata-positive normalization matches a manually weighted loss, including diagonal positives."""
    options = load_model('siglip2-pas')['train']
    options['siglip_loss_mask_mode'] = 'attribute_plus_accessory_match_positive'   # the mode under test, not the default
    options['compatible_positive_weight'] = 2.
    features = Features(torch.eye(3), torch.eye(3), torch.tensor(1.), torch.tensor(0.))
    metadata = PairMetadata(torch.ones(3, 1, dtype=torch.long), torch.ones(3, 1, dtype=torch.long),
                            torch.zeros(3, 0, dtype=torch.long), torch.zeros(3, 0, dtype=torch.long))
    actual = contrastive_loss(features, metadata, options)
    expected = -torch.nn.functional.logsigmoid(torch.eye(3)).sum() / 3
    torch.testing.assert_close(actual, expected)


def _pas_loss(mode: str, query_attribute: int) -> torch.Tensor:
    """The PAS loss of three aligned pairs whose images all have attribute 1 and whose first caption states
    ``query_attribute`` (-1: unknown) while the others state 1; logits are 1 on the diagonal and 0 elsewhere."""
    options = load_model('siglip2-pas')['train']
    options['siglip_loss_mask_mode'] = mode
    options['compatible_positive_weight'] = 2.
    features = Features(torch.eye(3), torch.eye(3), torch.tensor(1.), torch.tensor(0.))
    texts = torch.tensor([[query_attribute], [1], [1]])
    metadata = PairMetadata(torch.ones(3, 1, dtype=torch.long), texts,
                            torch.zeros(3, 0, dtype=torch.long), torch.zeros(3, 0, dtype=torch.long))
    return contrastive_loss(features, metadata, options)


def test_a_query_without_evidence_promotes_no_compatible_pair_and_leaves_them_out():
    """As TAO's masked SigLIP loss: a caption that states no attribute or accessory matches every image, so
    its compatible pairs stay out of the loss instead of becoming positives; the other captions' compatible
    pairs are promoted, each carrying the configured weight split among that caption's promoted images."""
    sigmoid = torch.nn.functional.logsigmoid
    diagonal = 3 * sigmoid(torch.tensor(1.))
    promoted = 4 * sigmoid(torch.tensor(0.))  # captions 1 and 2, two promoted images each at weight 2 / 2

    torch.testing.assert_close(_pas_loss('attribute_plus_accessory_match_positive', -1), -(diagonal + promoted) / 3)
    torch.testing.assert_close(_pas_loss('attribute_match_positive', -1), -(diagonal + promoted) / 3)
    torch.testing.assert_close(_pas_loss('attribute_plus_accessory_match_ignore', -1), -diagonal / 3)


def test_a_query_with_an_accessory_promotes_its_compatible_pairs():
    """A required accessory is evidence on its own when the mask matches accessories."""
    options = load_model('siglip2-pas')['train']
    options['siglip_loss_mask_mode'] = 'attribute_plus_accessory_match_positive'
    options['compatible_positive_weight'] = 1.
    features = Features(torch.eye(2), torch.eye(2), torch.tensor(1.), torch.tensor(0.))
    metadata = PairMetadata(torch.ones(2, 1, dtype=torch.long), torch.full((2, 1), -1),
                            torch.tensor([[5], [5]]), torch.tensor([[5], [0]]))
    sigmoid = torch.nn.functional.logsigmoid

    expected = -(2 * sigmoid(torch.tensor(1.)) + sigmoid(torch.tensor(0.))) / 2  # caption 0 promotes image 1
    torch.testing.assert_close(contrastive_loss(features, metadata, options), expected)


@pytest.mark.parametrize('mode', ['attribute_match_positive', 'attribute_plus_accessory_match_positive'])
def test_metadata_positive_masks_refuse_triplet_loss(mode):
    """Triplet loss treats compatible pairs as negatives, which a metadata-positive mask promotes (as TAO)."""
    config = load_model('siglip2-pas', {'train': {'siglip_loss_mask_mode': mode, 'triplet_loss_weight': 0.1}})
    with pytest.raises(ValueError, match='triplet_loss_weight=0'):
        validate_experiment(config)
    config['train']['triplet_loss_weight'] = 0.
    validate_experiment(config)


def test_lora_training_checkpoint_merges_and_reloads(staged_model, tmp_path):
    """Training updates adapters, preserves frozen base weights and exports a portable model."""
    config = experiment_config(staged_model)
    config['peft'].update(enabled=True)
    for name in ('vision', 'text'):
        config['peft'][name].update(mode='lora', num_last_blocks=1, rank=2, alpha=4., dropout=0.)
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    before = pack.model.inner.vision_model.encoder.layers[0].self_attn.q_proj.weight.detach().clone()
    Image.new('RGB', (10, 10), 'red').save(tmp_path / 'red.png')
    Image.new('RGB', (10, 10), 'blue').save(tmp_path / 'blue.png')
    rows = [{'file_name': 'red.png', 'caption': 'red shirt'}, {'file_name': 'blue.png', 'caption': 'blue shirt'}]
    checkpoint = pack.train(TrainingJob(rows, tmp_path, tmp_path / 'lora'))
    projection = pack.model.inner.vision_model.encoder.layers[0].self_attn.q_proj
    torch.testing.assert_close(projection.original.weight, before, rtol=0, atol=0)
    assert projection.lora_B.detach().abs().sum() > 0
    pack.model.eval()
    sample = pack.data.load_sample({'file_name': 'red.png'}, tmp_path)
    with torch.no_grad():
        expected = pack.model.encode_image(sample)
    fresh = SigLIP2Pack(pack.manifest, pack.pack_dir, config)
    fresh.load(checkpoint)
    with torch.no_grad():
        torch.testing.assert_close(fresh.model.encode_image(sample), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
def test_two_cpu_ranks_train_uneven_global_batch(staged_model, tmp_path):
    """The real torchrun entry point completes Gloo training and publishes one portable checkpoint."""
    config = experiment_config(staged_model)
    config['train'].update(num_gpus=2, gpu_ids=[0, 1], num_epochs=1)
    rows = []
    for i in range(5):
        Image.new('RGB', (8, 8), ('red' if i % 2 else 'blue')).save(tmp_path / f'{i}.png')
        rows.append({'file_name': f'{i}.png', 'caption': 'red shirt' if i % 2 else 'blue shirt'})
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    checkpoint = pack.train(TrainingJob(rows, tmp_path, tmp_path / 'distributed'))
    assert checkpoint.is_file()
    value = torch.load(checkpoint, weights_only=True)
    assert all(torch.isfinite(tensor).all() for tensor in value['state_dict'].values())


@pytest.mark.skipif(onnxruntime is None, reason="requires optional onnx and onnxruntime packages")
def test_fixed_onnx_export_matches_pytorch(staged_model, tmp_path):
    """Combined ONNX executes with dynamic batches and agrees with the PyTorch encoders."""
    config = experiment_config(staged_model)
    config['export'].update(on_cpu=True, input_height=8, input_width=8)
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    if staged_model.model.config.model_type == 'siglip2':
        with pytest.raises(ValueError, match='NaFlex ONNX export'):
            export_onnx(pack, tmp_path / 'onnx')
        return
    paths = export_onnx(pack, tmp_path / 'onnx')
    session = onnxruntime.InferenceSession(str(paths[0]), providers=['CPUExecutionProvider'])
    image = torch.randn(2, 3, 8, 8)
    tokens = torch.zeros(2, 8, dtype=torch.long)
    mask = torch.ones_like(tokens)
    actual = session.run(None, {'image': image.numpy(), 'input_ids': tokens.numpy(), 'attention_mask': mask.numpy()})
    with torch.no_grad():
        expected = CombinedExport(pack.model)(image, tokens, mask)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(torch.from_numpy(result), reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('legacy_names', [False, True])
def test_interrupted_training_resumes_same_parameters(staged_model, tmp_path, monkeypatch, legacy_names):
    """Epoch-boundary recovery restores optimizer/schedule and deterministic data order, not just model weights."""
    config = experiment_config(staged_model)
    manifest = load_manifest(SIGLIP2_PACK_DIR)
    folder = SIGLIP2_PACK_DIR
    rows = []
    for index in range(3):
        Image.new('RGB', (10, 10), 'red' if index % 2 else 'blue').save(tmp_path / f'{index}.png')
        rows.append({'file_name': f'{index}.png', 'caption': 'red shirt' if index % 2 else 'blue shirt'})
    complete = SigLIP2Pack(manifest, folder, deepcopy(config))
    complete.load(staged_model.checkpoint)
    expected = complete.train(TrainingJob(rows, tmp_path, tmp_path / 'complete'))
    partial = SigLIP2Pack(manifest, folder, deepcopy(config))
    partial.load(staged_model.checkpoint)

    class StopAfterFirstEpoch:
        def tick(self, update):
            if update.epoch == 2:
                raise RuntimeError('test interruption')

    monkeypatch.setattr(type(partial.trainer), 'progress', property(lambda self: StopAfterFirstEpoch()))
    with pytest.raises(RuntimeError, match='test interruption'):
        partial.train(TrainingJob(rows, tmp_path, tmp_path / 'partial'))
    assert not (tmp_path / 'partial/model.pth').exists()
    monkeypatch.undo()
    recovery = tmp_path / 'partial/resume.ckpt'
    assert json.loads((tmp_path / 'partial/training.json').read_text())[0]['epoch'] == 1
    if legacy_names:
        saved = torch.load(recovery, weights_only=True)
        previous = saved['khai']['config']
        previous['model']['type'] = previous['model'].pop('variant')
        previous['dataset']['train']['type'] = previous['dataset']['train'].pop('dataset_type')
        previous['export']['format'] = previous['export'].pop('export_format')
        torch.save(saved, recovery)
    original = recovery.read_bytes()
    config['train']['resume_training_checkpoint_path'] = str(recovery)
    resumed = SigLIP2Pack(manifest, folder, config)
    resumed.load(staged_model.checkpoint)
    epochs = set()

    class RecordEpochs:
        def tick(self, update):
            epochs.add(update.epoch)

    monkeypatch.setattr(type(resumed.trainer), 'progress', property(lambda self: RecordEpochs()))
    actual = resumed.train(TrainingJob(rows, tmp_path, tmp_path / 'resumed'))
    monkeypatch.undo()
    assert epochs == {2}
    assert [record['epoch'] for record in json.loads((tmp_path / 'resumed/training.json').read_text())] == [1, 2]
    left, right = torch.load(expected, weights_only=True), torch.load(actual, weights_only=True)
    for name, value in left['state_dict'].items():
        torch.testing.assert_close(value, right['state_dict'][name], rtol=0, atol=0)
    assert recovery.read_bytes() == original
    assert 'variant' in right['config']['model']
    assert 'type' not in right['config']['model']


def test_recovery_rejects_changed_training_settings_and_foreign_checkpoints(staged_model, tmp_path):
    """A resumed run keeps its training settings; a pre-Lightning recovery file is refused, not misread."""
    config = experiment_config(staged_model)
    manifest, folder = load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR
    Image.new('RGB', (8, 8), 'red').save(tmp_path / 'red.png')
    Image.new('RGB', (8, 8), 'blue').save(tmp_path / 'blue.png')
    rows = [{'file_name': 'red.png', 'caption': 'red shirt'}, {'file_name': 'blue.png', 'caption': 'blue shirt'}]
    config['train']['num_epochs'] = 1
    first = SigLIP2Pack(manifest, folder, deepcopy(config))
    first.load(staged_model.checkpoint)
    first.train(TrainingJob(rows, tmp_path, tmp_path / 'first'))
    changed = deepcopy(config)
    changed['train'].update(num_epochs=2, resume_training_checkpoint_path=str(tmp_path / 'first/resume.ckpt'))
    changed['train']['optim']['vision_lr'] = .002
    resumed = SigLIP2Pack(manifest, folder, changed)
    resumed.load(staged_model.checkpoint)
    with pytest.raises(ValueError, match='changed train.optim'):
        resumed.train(TrainingJob(rows, tmp_path, tmp_path / 'changed'))
    legacy = tmp_path / 'resume.pth'
    torch.save({'khai_siglip2_training_version': 2, 'config': config}, legacy)
    config['train'].update(num_epochs=2, resume_training_checkpoint_path=str(legacy))
    old = SigLIP2Pack(manifest, folder, config)
    old.load(staged_model.checkpoint)
    with pytest.raises((KeyError, ValueError)):
        old.train(TrainingJob(rows, tmp_path, tmp_path / 'legacy'))
    assert not (tmp_path / 'legacy/model.pth').exists()


@pytest.mark.parametrize('section,old,new', [
    ('model', 'type', 'variant'),
    ('dataset.train', 'type', 'dataset_type'),
    ('export', 'format', 'export_format'),
])
def test_recovery_rejects_conflicting_config_names(tmp_path, section, old, new):
    """Ambiguous recovery metadata fails before any model or optimizer state is restored."""
    config = load_model('siglip2')
    target = config
    for name in section.split('.'):
        target = target[name]
    target[old] = 'conflicting-value'
    with pytest.raises(ValueError, match=f'conflicting {old} and {new}'):
        check_compatible(config, load_model('siglip2'))


def test_inference_accepts_images_and_independent_queries(staged_model, tmp_path, capsys):
    """The actual CLI encodes images without sidecar captions and accepts any number of queries."""
    images = tmp_path / 'images'
    images.mkdir()
    for name in ('red', 'blue'):
        Image.new('RGB', (8, 8), name).save(images / f'{name}.png')
    config = experiment_config(staged_model)
    config['inference'].update(datasets=[{'image_dir': str(images)}], num_workers=0)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    args = ['inference', '--config', str(path), '--checkpoint', str(staged_model.checkpoint)]
    experiment_main([*args, '--output', str(tmp_path / 'image-only')])
    first = json.loads((tmp_path / 'image-only/inference.json').read_text())
    assert len(first['images']) == len(first['image_embeddings']) == 2
    assert 'text_embeddings' not in first
    queries = tmp_path / 'queries.txt'
    queries.write_text('red shirt\nblue shirt\nshirt\n')
    config['inference']['text_file'] = str(queries)
    path.write_text(json.dumps(config))
    experiment_main([*args, '--output', str(tmp_path / 'queries')])
    result = json.loads((tmp_path / 'queries/inference.json').read_text())
    assert len(result['text_embeddings']) == 3
    assert torch.tensor(result['similarities']).shape == (3, 2)
    assert result['texts'] == queries.read_text().splitlines()
    capsys.readouterr()


def test_step_checkpoints_and_frozen_tower_survive_validation(staged_model, tmp_path, monkeypatch):
    """Step saves follow optimizer intervals and validation never enables a frozen tower's dropout."""
    config = experiment_config(staged_model)
    config['model']['freeze_vision_encoder'] = True
    config['train'].update(num_epochs=1, val_check_interval=1, checkpoint_interval_unit='step', checkpoint_interval=2)
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    rows = []
    for index in range(6):
        Image.new('RGB', (8, 8), 'red').save(tmp_path / f'{index}.png')
        rows.append({'file_name': f'{index}.png', 'caption': 'red shirt'})
    manifest = tmp_path / 'validation.jsonl'
    validation = [
        {"file_name": row["file_name"], "role": "gallery"} for row in rows
    ] + [{**row, "role": "query"} for row in rows]
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in validation))
    validate = pack.trainer._validate
    calls = []

    def checked_step(sample):
        assert not pack.model.inner.vision_model.training
        assert pack.model.inner.text_model.training
        return original_step(sample)

    def checked_validation(dataset):
        metrics = validate(dataset)
        calls.append(metrics)
        return metrics

    original_step = pack.trainer.training_step
    monkeypatch.setattr(pack.trainer, 'training_step', checked_step)
    monkeypatch.setattr(pack.trainer, '_validate', checked_validation)
    output = tmp_path / 'step-training'
    pack.train(TrainingJob(rows, tmp_path, output, validation={'manifest': str(manifest), 'images': str(tmp_path)}))
    assert len(calls) >= 3
    assert [path.name for path in output.glob('model_epoch_*')] == ['model_epoch_001_step_2.pth']


@pytest.mark.integration
def test_distributed_loss_gradients_match_single_process(tmp_path):
    """Real uneven DDP batches agree with independent full-batch/weighted-local derivatives."""
    result_path = tmp_path / 'gradient-cases.json'
    script = Path(__file__).resolve().parents[2] / 'siglip2_distributed.py'
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', *launch_script.rendezvous(),
                             '--nproc_per_node=2',
                             str(script), str(result_path)], capture_output=True, text=True, timeout=120, check=False,
                            env=launch_script.environment())
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(json.loads(result_path.read_text())) == 8


def test_cpu_export_is_selected_before_loading_weights(staged_model, tmp_path, capsys):
    """CPU export works even when the experiment normally runs on CUDA."""
    pytest.importorskip('onnx')
    config = experiment_config(staged_model)
    config['device'] = 'cuda'
    config['export'].update(on_cpu=True, input_height=8, input_width=8)
    path = tmp_path / 'export.json'
    path.write_text(json.dumps(config))
    args = ['export', '--config', str(path), '--checkpoint', str(staged_model.checkpoint),
            '--output', str(tmp_path / 'export')]
    if staged_model.version.endswith('-naflex'):
        with pytest.raises(ValueError, match='NaFlex ONNX export'):
            experiment_main(args)
    else:
        experiment_main(args)
        paths = json.loads(capsys.readouterr().out)['onnx']
        assert len(paths) == 1 and Path(paths[0]).is_file()
        with pytest.raises(FileExistsError, match='already exists'):
            experiment_main(args)


def test_topk_keeps_better_same_name_checkpoint(tmp_path):
    """A repeated filename must not replace better weights with a worse validation result."""
    config = load_model('siglip2', {'peft': {'enabled': False}, 'train': {'checkpointer': {
        'enable_topk': True, 'save_top_k': 1, 'mode': 'max', 'monitor': 'score', 'filename': 'best'}}})
    pack = SimpleNamespace(config=config, manifest={'id': 'siglip2'},
                           model=SimpleNamespace(inner=torch.nn.Linear(2, 2)))
    checkpoints = TrainingCheckpoints(pack, tmp_path)
    state = TrainingState()
    checkpoints.best(state, {'score': .8})
    saved = (tmp_path / 'best.pth').read_bytes()
    with torch.no_grad():
        pack.model.inner.weight.add_(1)
    checkpoints.best(state, {'score': .5})
    assert (tmp_path / 'best.pth').read_bytes() == saved
    checkpoints.best(state, {'score': .9})
    result = torch.load(tmp_path / 'best.pth', weights_only=True)
    torch.testing.assert_close(result['state_dict']['weight'], pack.model.inner.weight)


def test_worker_exit_race_preserves_cancellation(tmp_path, monkeypatch):
    """A child disappearing between poll and signal cannot replace the original cancellation."""
    process = SimpleNamespace(pid=123, poll=lambda: None, wait=lambda timeout=None: 0)
    monkeypatch.setattr(launch_script.subprocess, 'Popen', lambda *args, **kwargs: process)

    def already_exited(pid, sig):
        raise ProcessLookupError('child exited')

    def cancelled(update):
        raise RuntimeError('operation cancelled')

    monkeypatch.setattr(launch_script.os, 'killpg', already_exited)
    trainer = SimpleNamespace(num_nodes=lambda: 1, world_size=lambda: 2)
    pack = SimpleNamespace(trainer=trainer, config=load_model('siglip2'), pack_dir=SIGLIP2_PACK_DIR,
                           checkpoint=tmp_path / 'initial.pth', model=None)
    with pytest.raises(RuntimeError, match='operation cancelled'):
        launch_script.launch(pack, TrainingJob([], tmp_path, tmp_path / 'cancelled'), SimpleNamespace(tick=cancelled))


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize('staged_model', ['fixed'], indirect=True)
def test_two_gpu_bf16_ranks_train_with_rank_zero_tracking(staged_model, tmp_path):
    """Two NCCL ranks launched under this process train in bf16; only rank zero tracks and publishes weights."""
    pytest.importorskip('wandb')
    config = experiment_config(staged_model)
    config.update(device='cuda')
    config['train'].update(num_gpus=2, gpu_ids=[0, 1], num_epochs=2, precision='bf16', log_every_n_steps=1)
    config['wandb'].update(enable=True, mode='offline', project='khai-gpu-tests')
    rows = []
    for i in range(6):
        Image.new('RGB', (8, 8), ('red' if i % 2 else 'blue')).save(tmp_path / f'{i}.png')
        rows.append({'file_name': f'{i}.png', 'caption': 'red shirt' if i % 2 else 'blue shirt'})
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    updates = []
    output = tmp_path / 'gpu'
    with active(SimpleNamespace(tick=updates.append)):
        checkpoint = pack.trainer.fit(TrainingJob(rows, tmp_path, output))
    value = torch.load(checkpoint, weights_only=True)
    assert all(torch.isfinite(tensor).all() for tensor in value['state_dict'].values())
    assert [record['epoch'] for record in json.loads((output / 'training.json').read_text())] == [1, 2]
    assert (output / 'resume.ckpt').is_file() and len(list(output.glob('tracking/wandb/offline-run-*'))) == 1
    assert any(update.metrics and update.epoch == 2 for update in updates)   # rank zero's relayed progress
    assert 'NCCL' in (output / 'distributed.log').read_text() or 'nccl' in (output / 'distributed.log').read_text()


def test_export_postprocess_decodes_like_the_inferencer(staged_model, tmp_path):
    """``export.json``'s postprocess entry decodes the graph output into the prediction
    ``Inferencer.postprocess`` makes — the same field, the same values, no model code."""
    config = experiment_config(staged_model)
    config['export'].update(on_cpu=True, input_height=8, input_width=8)
    pack = SigLIP2Pack(load_manifest(SIGLIP2_PACK_DIR), SIGLIP2_PACK_DIR, config)
    pack.load(staged_model.checkpoint)
    if staged_model.model.config.model_type == 'siglip2':
        pytest.skip('NaFlex exports no ONNX graph')
    export_onnx(pack, tmp_path / 'onnx')
    metadata = json.loads((tmp_path / 'onnx' / 'export.json').read_text())
    [graph] = metadata['graphs']
    [entry] = graph['postprocess']
    assert entry == {'output': {'embedding': 'image_embedding'},
                     'carries': pack.manifest['tasks'][0], 'decode': 'in_graph'}

    session = onnxruntime.InferenceSession(str(tmp_path / 'onnx' / graph['file']['path']),
                                           providers=['CPUExecutionProvider'])
    image = torch.randn(1, 3, 8, 8)
    tokens = torch.zeros(1, 8, dtype=torch.long)
    outputs = dict(zip([o.name for o in session.get_outputs()],
                       session.run(None, {'image': image.numpy(), 'input_ids': tokens.numpy(),
                                          'attention_mask': torch.ones_like(tokens).numpy()})))
    fields = apply_postprocess(graph['postprocess'], {name: value[0] for name, value in outputs.items()})
    with torch.no_grad():
        expected = SigLIP2Inferencer.postprocess(SimpleNamespace(), pack.model.encode_image({"pixel_values": image}), {}, {})
    np.testing.assert_allclose(fields['embedding'], expected['embedding'], rtol=1e-5, atol=1e-6)
