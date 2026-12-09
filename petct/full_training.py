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
    training_prediction_export_enabled,
    validate_config,
    validation_prediction_export_enabled,
)
from petct.data import loader_from_config, prediction_identifiers
from petct.engine import evaluate_loader, fit, set_seed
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
    # Validate membership and labels before the first training epoch.
    seen = set(training.dataset.identifiers)
    for name, loader in cohorts.items():
        ids = set(loader.dataset.identifiers)
        if seen & ids:
            raise ConfigError(f"Case overlap between training/validation cohorts: {name}")
        seen.update(ids)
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

    fitted = fit(
        build_model(config), training, None, config, directory, logger, epoch_callback,
        validation_evaluator=validate,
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
