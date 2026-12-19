import copy
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import petct.engine as engine
import petct.full_training as full
from petct.config import ConfigError, load_config, validate_config


def test_full_preset_and_invalid_modes():
    path = Path(__file__).resolve().parents[1] / "configs/train_full.yaml"
    config = load_config(path)
    validate_config(config, "train")
    assert config["data"]["train"]["manifest"] == [
        "../dataset/train.txt", "../dataset/valid.txt"
    ]
    assert list(config["data"]["validation_cohorts"]) == [
        "multi_hospital", "france", "SPH_test"
    ]
    assert config["output"]["save_checkpoint"] is False
    enabled = load_config(path, ["training.leakage_simulation.enabled=true"])
    validate_config(enabled, "train")
    assert full.leakage_simulation_settings(enabled)["cohort_samples"] == {
        "multi_hospital": 2, "france": 1, "SPH_test": 3,
    }
    for command in ("hpo", "crossval", "two-stage"):
        with pytest.raises(ConfigError, match="only by train"):
            validate_config(config, command)
    mixed = copy.deepcopy(config)
    mixed["data"]["validation"] = mixed["data"]["train"]
    with pytest.raises(ConfigError, match="cannot mix"):
        validate_config(mixed, "train")


def test_regularized_full_preset_preserves_sources_and_enables_training_controls():
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = load_config(configs / "train_full_regularized.yaml")
    baseline = load_config(configs / "train_full.yaml")
    validate_config(config, "train")
    for field in ("train", "validation_cohorts"):
        assert config["data"][field] == baseline["data"][field]
    assert config["evaluation"] == baseline["evaluation"]
    assert config["model"]["params"]["backbone_trainable_stages"] == ["layer4"]
    assert config["training"]["loss"]["label_smoothing"] == 0.05
    optimizer = config["training"]["optimizer"]
    assert 0 < optimizer["backbone_learning_rate"] < optimizer["learning_rate"]
    assert full.leakage_simulation_settings(config) is None
    assert config["output"]["run_name"] != baseline["output"]["run_name"]
    assert config["output"]["save_checkpoint"] is False


@pytest.mark.parametrize("override, message", [
    ("training.loss.label_smoothing=-0.1", "label_smoothing"),
    ("training.loss.label_smoothing=true", "label_smoothing"),
    ("training.loss.label_smoothing=1.0", "label_smoothing"),
    ("training.optimizer.backbone_learning_rate=0", "backbone_learning_rate"),
    ("training.optimizer.backbone_learning_rate=.inf", "backbone_learning_rate"),
    ("model.name=densenet3d", "requires fusion3d"),
])
def test_regularized_full_preset_rejects_invalid_controls(override, message):
    path = Path(__file__).resolve().parents[1] / "configs/train_full_regularized.yaml"
    with pytest.raises(ConfigError, match=message):
        validate_config(load_config(path, [override]), "train")


def test_cohort_mean_is_equal_weight_and_rejects_undefined_auc():
    result = full.cohort_mean_metrics({
        "a": {"auc": 0.9, "loss": 0.1, "tp": 1000},
        "b": {"auc": 0.3, "loss": 0.3, "tp": 1},
        "c": {"auc": 0.6, "loss": 0.2, "tp": 2},
    })
    assert result["auc"] == pytest.approx(0.6)
    assert result["loss"] == pytest.approx(0.2)
    for invalid in (None, float("nan")):
        with pytest.raises(ConfigError, match="Every validation cohort"):
            full.cohort_mean_metrics({"a": {"auc": invalid, "loss": 1}})


def test_common_epoch_checkpoint_early_stopping_and_scheduler(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 2)
    curves = [(1.0, 0.4, 0.4), (0.7, 0.8, 0.9), (0.8, 0.6, 0.7)]
    epoch = 0
    scheduler_losses = []

    def train(*args):
        nonlocal epoch
        epoch += 1
        with torch.no_grad():
            model.weight.fill_(epoch)
        return {"loss": 1.0}, None, None

    def validate(*args):
        return full.cohort_mean_metrics({
            str(i): {"auc": auc, "loss": i + epoch / 10}
            for i, auc in enumerate(curves[epoch - 1])
        })

    class Scheduler:
        def __init__(self, *args, **kwargs):
            pass

        def step(self, loss):
            scheduler_losses.append(loss)

    monkeypatch.setattr(engine, "train_epoch", train)
    monkeypatch.setattr(engine, "ReduceLROnPlateau", Scheduler)
    result = engine.fit(
        model, [], None,
        {"device": "cpu", "training": {"epochs": 10, "early_stopping_patience": 1},
         "output": {"save_checkpoint": True}},
        tmp_path, logging.getLogger("test"), validation_evaluator=validate,
    )
    assert result["best_epoch"] == 2
    assert epoch == 3
    assert model.weight[0, 0].item() == 2
    assert scheduler_losses == pytest.approx([1.1, 1.2, 1.3])
    assert torch.load(tmp_path / "best.pt", weights_only=True)["weight"][0, 0].item() == 2


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, ct, pet):
        return self.linear(torch.stack([ct.mean((1, 2, 3)), pet.mean((1, 2, 3))], dim=1))


def _dataset(root, identifier="27"):
    return SimpleNamespace(
        identifiers=[identifier],
        samples=[(root / "ct" / identifier, root / "pet" / identifier, 0)],
    )


def test_same_local_id_at_different_hospitals_is_allowed(tmp_path):
    train = _dataset(tmp_path / "sph")
    france = _dataset(tmp_path / "france")
    external = _dataset(tmp_path / "external")
    grouped = SimpleNamespace(datasets=[external])
    full.validate_no_image_overlap(train, {"france": france, "multi_hospital": grouped})


@pytest.mark.parametrize("modality", ["ct", "pet"])
def test_reused_single_modality_directory_is_rejected(tmp_path, modality):
    train = _dataset(tmp_path / "sph")
    external = _dataset(tmp_path / "france", "other_id")
    ct, pet, label = external.samples[0]
    train_ct, train_pet, _ = train.samples[0]
    external.samples = [(train_ct if modality == "ct" else ct,
                         train_pet if modality == "pet" else pet, label)]
    with pytest.raises(ConfigError, match="Image directory overlap"):
        full.validate_no_image_overlap(train, {"france": external})


def test_reused_directory_between_validation_cohorts_is_rejected(tmp_path):
    train = _dataset(tmp_path / "sph")
    external = _dataset(tmp_path / "external")
    grouped = SimpleNamespace(datasets=[SimpleNamespace(datasets=[external])])
    with pytest.raises(ConfigError, match="Image directory overlap"):
        full.validate_no_image_overlap(train, {"a": grouped, "b": external})


def test_path_alias_cannot_bypass_overlap_check(tmp_path):
    train = _dataset(tmp_path / "sph")
    aliased = _dataset(tmp_path / "other" / ".." / "sph")
    with pytest.raises(ConfigError, match="Image directory overlap"):
        full.validate_no_image_overlap(train, {"france": aliased})


@pytest.mark.parametrize("simulate_leakage", [False, True])
def test_full_training_cpu_smoke_and_overlap_rejection(tmp_path, monkeypatch, simulate_leakage):
    ids = [f"case{i}" for i in range(12)]
    pd.DataFrame({"patient_id": ids, "label": [i % 2 for i in range(12)]}).to_csv(
        tmp_path / "metadata.csv", index=False
    )
    for i, identifier in enumerate(ids):
        for modality in ("ct", "pet"):
            directory = tmp_path / modality / identifier
            directory.mkdir(parents=True)
            for z in range(2):
                Image.fromarray(np.full((4, 4), 20 + i * 20 + z, np.uint8)).save(
                    directory / f"{z}.png"
                )

    def source(name, subset):
        path = tmp_path / f"{name}.txt"
        path.write_text("\n".join(subset), encoding="utf-8")
        return {"manifest": str(path), "metadata": str(tmp_path / "metadata.csv"),
                "ct_root": str(tmp_path / "ct"), "pet_root": str(tmp_path / "pet")}

    train = source("train", ids[:3])
    extra = source("extra", ids[2:4])
    train["manifest"] = [train["manifest"], extra["manifest"]]
    config = {"device": "cpu", "seed": 42,
              "data": {"depth": 2, "image_size": 4, "train": train,
                       "validation_cohorts": {
                           "a": {"members": {"site": source("a", ids[4:6])}},
                           "b": source("b", ids[6:8]), "c": source("c", ids[8:])}},
              "model": {}, "training": {"epochs": 1, "num_workers": 0, "pin_memory": False},
              "output": {"save_checkpoint": True, "save_prediction_ids": True}}
    monkeypatch.setattr(full, "build_model", lambda config: TinyModel())
    observed = []
    original_epoch_loader = full.LeakageEpochLoader

    class ObservedEpochLoader(original_epoch_loader):
        def __call__(self, epoch):
            loader = super().__call__(epoch)
            observed.append((len(loader.dataset),
                             [len(s) for s in loader.dataset.datasets[1:]]))
            return loader

    monkeypatch.setattr(full, "LeakageEpochLoader", ObservedEpochLoader)
    config["training"]["leakage_simulation"] = {
        "enabled": simulate_leakage, "cohort_samples": {"a": 2, "b": 1, "c": 3},
    }
    output = tmp_path / "run"
    result = full.run_full_training(config, run_directory=output)
    assert result["best_epoch"] == 1
    assert observed == ([(10, [2, 1, 3])] if simulate_leakage else [])
    reports = json.loads((output / "metrics.json").read_text())
    assert "external" not in reports
    assert reports["validation"]["auc"] == pytest.approx(np.mean([
        stats["auc"] for stats in reports["validation_cohorts"].values()
    ]))
    assert len(pd.read_csv(output / "predictions_train.csv")) == 4
    for name, count in (("a", 2), ("b", 2), ("c", 4)):
        assert len(pd.read_csv(output / f"predictions_{name}.csv")) == count
    assert {p.name for p in output.glob("predictions_*.csv")} == {
        "predictions_train.csv", "predictions_a.csv", "predictions_b.csv", "predictions_c.csv"
    }
    broken = copy.deepcopy(config)
    broken["data"]["validation_cohorts"]["b"] = source("overlap", ids[:2])
    with pytest.raises(ConfigError, match="overlap"):
        full.run_full_training(broken, run_directory=tmp_path / "overlap_run")
