"""Full-development training with equal-weight validation-cohort AUC selection."""

from pathlib import Path

import numpy as np

from petct.artifacts import (
    configure_logging,
    prepare_run_directory,
    save_json,
    save_predictions,
    save_resolved_config,
)
from petct.config import (
    ConfigError,
    leakage_simulation_settings,
    training_prediction_export_enabled,
    validate_config,
    validation_prediction_export_enabled,
)
from petct.data import loader_from_config, prediction_identifiers
from petct.engine import evaluate_loader, fit, set_seed
from petct.leakage import LeakageEpochLoader
from petct.models import build_model


def cohort_mean_metrics(metrics):
    """Do not pool patients or silently omit cohorts with undefined AUC."""
    if not metrics or any(
        row.get("auc") is None or not np.isfinite(row["auc"]) for row in metrics.values()
    ):
        raise ConfigError("Every validation cohort must have finite AUC (both classes required)")
    return {
        "auc": float(np.mean([row["auc"] for row in metrics.values()])),
        "loss": float(np.mean([row["loss"] for row in metrics.values()])),
        **{f"{name}_auc": row["auc"] for name, row in metrics.items()},
    }


def _image_paths(dataset):
    """Scope local IDs by their actual modality directories, resolving path aliases."""
    if hasattr(dataset, "datasets"):
        return set().union(*(_image_paths(member) for member in dataset.datasets))
    return {
        (modality, Path(path).resolve())
        for ct, pet, _ in dataset.samples
        for modality, path in (("ct", ct), ("pet", pet))
    }


def validate_no_image_overlap(training_dataset, validation_datasets):
    """Reject reused CT or PET directories, not equal local IDs from unrelated sites.

    Different paths cannot establish patient-level independence across institutions;
    that requires a separate patient linkage audit.
    """
    seen = _image_paths(training_dataset)
    for name, dataset in validation_datasets.items():
        paths = _image_paths(dataset)
        if seen & paths:
            raise ConfigError(
                f"Image directory overlap between training/validation cohorts: {name}"
            )
        seen.update(paths)


def run_full_training(config, *, run_directory: Path | None = None, epoch_callback=None):
    """Restore and export exactly one common epoch for every validation cohort."""
    validate_config(config, "train")
    set_seed(int(config.get("seed", 42)), bool(config.get("deterministic", True)))
    directory = run_directory or prepare_run_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(directory)
    save_resolved_config(config, directory)
    logger.warning(
        "Former test cohorts are now validation cohorts used for model selection. "
        "No independent test evaluation is performed."
    )
    data = config["data"]
    training = loader_from_config(config, data["train"], training=True)
    cohorts = {
        name: loader_from_config(config, source, training=False)
        for name, source in data["validation_cohorts"].items()
    }
    # Local case identifiers are not globally unique across institutions.
    validate_no_image_overlap(
        training.dataset, {name: loader.dataset for name, loader in cohorts.items()}
    )
    for name, loader in cohorts.items():
        labels = {
            sample[2] for dataset in getattr(loader.dataset, "datasets", [loader.dataset])
            for sample in dataset.samples
        }
        if labels != {0, 1}:
            raise ConfigError(f"Validation cohort requires both label classes: {name}")

    def validate(model, criterion, device):
        return cohort_mean_metrics({
            name: evaluate_loader(model, loader, criterion, device)[0]
            for name, loader in cohorts.items()
        })

    fit_options = {}
    leakage = leakage_simulation_settings(config)
    if leakage is not None:
        fit_options["epoch_train_loader"] = LeakageEpochLoader(config, training, leakage, logger)
    fitted = fit(
        build_model(config), training, None, config, directory, logger, epoch_callback,
        validation_evaluator=validate,
        **fit_options,
    )
    output = config["output"]
    metrics = {}
    export_validation = validation_prediction_export_enabled(config)
    for name, loader in cohorts.items():
        stats, labels, probabilities = evaluate_loader(
            fitted["model"], loader, fitted["criterion"], fitted["device"]
        )
        metrics[name] = stats
        save_predictions(
            directory / f"predictions_{name}.csv", labels, probabilities, export_validation,
            identifiers=prediction_identifiers(
                loader, export_validation and bool(output.get("save_prediction_ids", False))
            ),
        )
    if training_prediction_export_enabled(config):
        loader = loader_from_config(config, data["train"], training=False)
        _, labels, probabilities = evaluate_loader(
            fitted["model"], loader, fitted["criterion"], fitted["device"]
        )
        save_predictions(
            directory / "predictions_train.csv", labels, probabilities, True,
            identifiers=prediction_identifiers(
                loader, bool(output.get("save_prediction_ids", False))
            ),
        )
    results = {
        "best_epoch": fitted["best_epoch"],
        "selection": "equal_weight_validation_cohort_mean_auc",
        "validation": cohort_mean_metrics(metrics),
        "validation_cohorts": metrics,
    }
    save_json(directory / "metrics.json", results)
    return {"run_directory": directory, "results": results, **fitted}
