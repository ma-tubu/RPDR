from __future__ import annotations

import torch

MODALITIES = ("v", "t", "a")


class FoldStandardizer:
    """Per-modality standardization fitted on training indices."""

    def __init__(self, means, stds, fitted_indices):
        self.means, self.stds, self.fitted_indices = (means, stds, list(fitted_indices))

    @classmethod
    def fit(cls, features, train_indices):
        indices = list(train_indices)
        n = len(features["v"])
        if (
            not indices
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or (max(indices) >= n)
        ):
            raise ValueError("Provide unique, valid, nonempty training indices")
        means, stds = ({}, {})
        for m in MODALITIES:
            x = features[m][indices].double()
            means[m] = x.mean(0).float()
            stds[m] = x.std(0, unbiased=False).clamp_min(1e-06).float()
        return cls(means, stds, indices)

    def transform(self, features):
        return {
            m: (features[m] - self.means[m].to(features[m].device))
            / self.stds[m].to(features[m].device)
            for m in MODALITIES
        }

    def state_dict(self):
        return {
            "means": self.means,
            "stds": self.stds,
            "fitted_indices": self.fitted_indices,
        }
