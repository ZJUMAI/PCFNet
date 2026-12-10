"""Explicit, opt-in test contamination for leakage-sensitivity experiments."""

from __future__ import annotations

import logging
import random
from typing import Any

from torch.utils.data import ConcatDataset, DataLoader, Subset

from petct.config import ConfigError, validate_split_config
from petct.data import CombinedPETCTDataset, dataset_from_config, loader_for_dataset


class LeakageEpochLoader:
    """Resample labeled held-out cases per epoch without mutating any source."""

    def __init__(
        self,
        config: dict[str, Any],
        train_loader: DataLoader,
        settings: dict[str, Any],
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.train_dataset = train_loader.dataset
        self.counts = settings["cohort_samples"]
        self.seed = int(config.get("seed", 42))
        self.logger = logger
        self.source_key = (
            "validation_cohorts" if "validation_cohorts" in config["data"] else "external"
        )
        self.source_role = "validation" if self.source_key == "validation_cohorts" else "test"
        self.sources = {}
        for name in settings["cohorts"]:
            count = self.counts[name]
            if count == 0:
                continue
            source = config["data"][self.source_key][name]
            validate_split_config(source, f"data.{self.source_key}.{name}", allow_groups=True)
            # Separate training views ensure paired augmentation never affects evaluation.
            if "members" in source:
                dataset = CombinedPETCTDataset(
                    [
                        dataset_from_config(config, member, training=True)
                        for member in source["members"].values()
                    ]
                )
            else:
                dataset = dataset_from_config(config, source, training=True)
            if count > len(dataset):
                raise ConfigError(
                    f"Leakage sample count ({count}) exceeds cohort {name!r} "
                    f"size ({len(dataset)}); sampling is without replacement"
                )
            self.sources[name] = dataset
        logger.warning(
            "LEAKAGE SIMULATION ENABLED: labeled %s cases enter training every epoch; "
            "source cohorts remain intact. Metrics on sampled groups are contaminated, "
            "not unbiased generalization performance. cohorts=%s cohort_samples=%s",
            self.source_role,
            ",".join(self.sources),
            self.counts,
        )

    def __call__(self, epoch: int) -> DataLoader:
        """Draw afresh without replacement per cohort; allow repeats across epochs."""

        rng = random.Random(self.seed + epoch)
        additions = [
            Subset(dataset, rng.sample(range(len(dataset)), self.counts[name]))
            for name, dataset in self.sources.items()
        ]
        dataset = ConcatDataset([self.train_dataset, *additions])
        self.logger.info(
            "epoch=%d leakage_simulation=true original_train_cases=%d "
            "sampled_%s_cases=%d total_train_cases=%d",
            epoch,
            len(self.train_dataset),
            self.source_role,
            sum(self.counts.values()),
            len(dataset),
        )
        return loader_for_dataset(self.config, dataset, training=True, seed=self.seed + epoch)
