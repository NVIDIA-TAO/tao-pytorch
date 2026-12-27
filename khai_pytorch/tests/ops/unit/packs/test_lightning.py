# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The core Trainer on PyTorch Lightning: epoch-boundary resume, cancellation, tracking and launch relay, with a toy
pack on CPU (and on a GPU when one is present)."""
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.pack import ModelPack
from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.lightning import loggers
from khai_pytorch.ops.lightning.launch import RelayProgress, command, read_relay
from khai_pytorch.ops.lightning.training import FileCheckpointIO
from khai.op.progress import Cancelled, Pace, Progress, Update, active

MANIFEST = {"id": "toy", "tasks": ["segmentation.referring.v1"]}
ROWS = [{"image_id": i, "file_name": f"{i}.png"} for i in range(6)]


class ToyData(DataModule):
    def load_sample(self, row, image_root):
        return torch.tensor([float(row["image_id"]), 1.0]), torch.tensor(float(row["image_id"]) * 2)


class ToyTrainer(Trainer):
    shuffle = True

    def batch_size(self):
        return 2

    def accumulation_steps(self):
        return 2

    def precision(self):
        return self.config.get("precision", "fp32")

    def build_optimizer(self):
        return torch.optim.SGD(self.model.parameters(), lr=0.01)

    def build_scheduler(self, optimizer, total_steps):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / (total_steps + 1))

    def training_step(self, sample):
        features, target = sample
        device = next(self.model.parameters()).device
        return ((self.model(features.to(device)).squeeze(-1) - target.to(device)) ** 2).mean()

    def save_checkpoint(self, path):
        torch.save(self.model.state_dict(), path)


class ToyPack(ModelPack):
    data_module_class = ToyData
    trainer_class = ToyTrainer


def toy_pack(config=None, device="cpu", seed=0):
    pack = ToyPack(MANIFEST, ".", {"seed": 3, **(config or {})})
    torch.manual_seed(seed)
    pack.model = torch.nn.Linear(2, 1).to(device)
    return pack


class CancelAtEpoch:
    """Progress that cancels the Job when an update of ``epoch`` arrives, and records every epoch it sees."""

    def __init__(self, epoch=None):
        self.epoch, self.seen = epoch, set()

    def tick(self, update):
        self.seen.add(update.epoch)
        if update.epoch == self.epoch:
            raise Cancelled("cancelled", "Cancelled: cancel was written", retryable=True)


def train(pack, output, epochs=3, progress=None):
    with active(progress or CancelAtEpoch()):
        return pack.train(TrainingJob(ROWS, ".", output, epochs=epochs))


def test_a_cancelled_run_publishes_no_checkpoint_and_its_rerun_resumes_at_the_epoch_boundary(tmp_path):
    expected = toy_pack()
    train(expected, tmp_path / "complete")
    pack, stop = toy_pack(), CancelAtEpoch(epoch=2)
    with pytest.raises(Cancelled):
        train(pack, tmp_path / "job", progress=stop)
    assert not (tmp_path / "job/model.pth").exists()
    assert (tmp_path / "job/resume.ckpt").is_file()
    assert [record["epoch"] for record in json.loads((tmp_path / "job/training.json").read_text())] == [1]
    rerun, seen = toy_pack(seed=99), CancelAtEpoch()      # other initial weights: the state must come from resume.ckpt
    checkpoint = train(rerun, tmp_path / "job", progress=seen)
    assert seen.seen == {2, 3}
    assert [record["epoch"] for record in json.loads((tmp_path / "job/training.json").read_text())] == [1, 2, 3]
    for left, right in zip(torch.load(checkpoint, weights_only=True).values(), expected.model.state_dict().values()):
        torch.testing.assert_close(left, right)


def test_resume_refuses_a_missing_file_and_another_models_state(tmp_path):
    pack = toy_pack({"train": {"resume_training_checkpoint_path": str(tmp_path / "missing.ckpt")}})
    with pytest.raises(ValueError, match="not a file"):
        train(pack, tmp_path / "missing")
    train(toy_pack(), tmp_path / "toy", epochs=1)
    other = toy_pack({"train": {"resume_training_checkpoint_path": str(tmp_path / "toy/resume.ckpt")}})
    other.manifest = {**MANIFEST, "id": "other"}
    with pytest.raises(ValueError, match="toy's, not other's"):
        train(other, tmp_path / "other", epochs=2)
    assert not (tmp_path / "other/model.pth").exists()


class MomentumTrainer(ToyTrainer):
    """A trainer whose optimizer keeps state (a momentum buffer per parameter), kept for the test to inspect."""
    optimizers = []

    def build_optimizer(self):
        self.optimizers.append(torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9))
        return self.optimizers[-1]


class MomentumPack(ToyPack):
    trainer_class = MomentumTrainer


def test_the_optimizer_state_is_saved_for_resume_and_dropped_when_training_ends(tmp_path):
    pack = MomentumPack(MANIFEST, ".", {"seed": 3})
    pack.model = torch.nn.Linear(2, 1)
    train(pack, tmp_path, epochs=2)
    saved = torch.load(tmp_path / "resume.ckpt", weights_only=False)["optimizer_states"][0]["state"]
    assert saved and all("momentum_buffer" in state for state in saved.values())
    assert not MomentumTrainer.optimizers[-1].state    # nothing left for Lightning's teardown to copy to the host
    assert sorted(path.name for path in tmp_path.iterdir() if "partial" in path.name) == []


class WorkerTrainer(ToyTrainer):
    """A trainer whose batches come from two loader worker processes."""

    def train_dataloader(self, job, epoch):
        dataset = self.pack.data.training_dataset(job.rows, job.image_root)
        return torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=self.pack.data.collate)


class WorkerPack(ToyPack):
    trainer_class = WorkerTrainer


def test_the_loader_workers_stop_before_the_teardown_copies_the_model_to_the_host(tmp_path, monkeypatch):
    teardown, alive = pl.strategies.Strategy.teardown, []

    def counted(strategy):
        alive.append(len(multiprocessing.active_children()))
        teardown(strategy)

    monkeypatch.setattr(pl.strategies.Strategy, "teardown", counted)
    pack = WorkerPack(MANIFEST, ".", {"seed": 3})
    pack.model = torch.nn.Linear(2, 1)
    train(pack, tmp_path, epochs=2)
    assert alive == [0]


def test_a_checkpoint_is_written_straight_to_its_file_and_a_failed_write_keeps_the_last_one(tmp_path, monkeypatch):
    target = tmp_path / "out/resume.ckpt"
    FileCheckpointIO().save_checkpoint({"weights": torch.ones(2)}, target)

    def failing(value, path):
        Path(path).write_bytes(b"partial")
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", failing)
    with pytest.raises(OSError, match="No space"):
        FileCheckpointIO().save_checkpoint({"weights": torch.zeros(2)}, target)
    assert [path.name for path in target.parent.iterdir()] == ["resume.ckpt"]
    torch.testing.assert_close(torch.load(target, weights_only=True)["weights"], torch.ones(2))


def test_progress_lines_carry_the_running_loss_and_cancel_through_the_job_progress(tmp_path):
    output = tmp_path / "job"
    output.mkdir()
    with active(Progress(output, Pace(every_s=0, poll_s=0))):
        toy_pack().train(TrainingJob(ROWS, ".", output, epochs=1))
    lines = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert [(line["step"], line["of"], line["epoch"]) for line in lines] == [(1, 3, 1), (2, 3, 1), (3, 3, 1)]
    assert all(line["metrics"]["loss"] >= 0 for line in lines)
    (tmp_path / "cancelled").mkdir()
    (tmp_path / "cancelled/cancel").touch()
    with active(Progress(tmp_path / "cancelled", Pace(every_s=0, poll_s=0))), pytest.raises(Cancelled):
        toy_pack().train(TrainingJob(ROWS, ".", tmp_path / "cancelled", epochs=1))
    assert not (tmp_path / "cancelled/model.pth").exists()


def test_offline_wandb_tracking_records_its_run_with_a_redacted_config(tmp_path):
    pytest.importorskip("wandb")
    config = {"wandb": {"enable": True, "mode": "offline", "project": "khai-tests", "name": "toy", "tags": ["unit"],
                        "entity": "", "group": "", "run_id": "", "save_code": False, "sync_tensorboard": False,
                        "reinit": False},
              "provider": {"api_key": "do-not-upload", "endpoint": "kept"}, "train": {"log_every_n_steps": 1}}
    output = tmp_path / "tracked"
    train(toy_pack(config), output, epochs=2)
    run = loggers.tracked_run(output)
    assert (run["provider"], run["mode"], run["project"], run["url"], run["directory"]) == \
        ("wandb", "offline", "khai-tests", None, "tracking")
    [directory] = list((output / "tracking/wandb").glob(f"offline-run-*-{run['run_id']}"))
    recorded = (directory / f"run-{run['run_id']}.wandb").read_bytes()   # what `wandb sync` uploads
    assert b"do-not-upload" not in recorded and b"<redacted>" in recorded and b"kept" in recorded
    assert b"train/loss" in recorded and b"train/epoch_loss" in recorded
    assert not any(path.is_symlink() for path in (output / "tracking").rglob("*"))


def test_tracking_is_off_without_an_enabled_section_and_secrets_are_redacted(tmp_path):
    assert loggers.build_loggers({}, tmp_path) == []
    assert loggers.build_loggers({"wandb": {"enable": False}}, tmp_path) == []
    assert not (tmp_path / "tracking").exists()
    assert loggers.public_config({"a": {"secret_token": "x", "password": "", "n": [{"api_key": "y"}]}}) == \
        {"a": {"secret_token": "<redacted>", "password": "", "n": [{"api_key": "<redacted>"}]}}


def test_unsupported_precision_fails_before_training(tmp_path):
    with pytest.raises(ValueError, match="Unsupported training precision"):
        train(toy_pack({"precision": "fp8"}), tmp_path / "fp8", epochs=1)


def test_rank_zero_relays_its_latest_update(tmp_path):
    relay = RelayProgress(tmp_path / "progress.json")
    relay.tick(Update("train", step=1, of=3, epoch=1, metrics={"loss": torch.tensor(2.0)}))
    assert read_relay(tmp_path / "progress.json") == Update("train", step=1, of=3, epoch=1, metrics={"loss": 2.0})
    relay.tick(Update("train", step=3, of=3, epoch=2))
    assert read_relay(tmp_path / "progress.json") == Update("train", step=3, of=3, epoch=2)
    relay.check()                                                          # never cancels: the supervisor does
    assert read_relay(tmp_path / "absent.json") is None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device and CUDA-enabled torch")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_mixed_precision_training_on_the_gpu_the_model_was_loaded_on(tmp_path, precision):
    pack = toy_pack({"precision": precision}, device="cuda:0")
    checkpoint = train(pack, tmp_path / precision, epochs=2)
    state = torch.load(checkpoint, weights_only=True)
    assert all(torch.isfinite(tensor).all() for tensor in state.values())
    assert next(pack.model.parameters()).device == torch.device("cuda:0")
    assert len(json.loads((tmp_path / precision / "training.json").read_text())) == 2


def test_the_ranks_meet_at_a_local_address(tmp_path):
    """A container without a network cannot resolve its own host name, which torchrun would take."""
    pack = SimpleNamespace(pack_dir=tmp_path, checkpoint=tmp_path / "model.pth")
    line = command(pack, tmp_path, 2)
    assert line[line.index("--local-addr") + 1] == "127.0.0.1"
    assert line.index("--local-addr") < line.index("-m", 3)   # an option of torchrun, not of the ranks
