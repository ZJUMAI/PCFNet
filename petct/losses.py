"""Loss functions used by PET/CT classifiers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class FocalLoss(nn.Module):
    """Binary focal loss implemented on two-class logits."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing:
            log_probabilities = functional.log_softmax(logits, dim=-1)
            target_weights = functional.one_hot(targets, num_classes=2).to(log_probabilities.dtype)
            smooth = self.label_smoothing
            target_weights = target_weights * (1.0 - smooth) + smooth / 2
            alpha = logits.new_tensor([1.0 - self.alpha, self.alpha])
            focal_weight = (1.0 - log_probabilities.exp()).pow(self.gamma)
            class_loss = -alpha * focal_weight * log_probabilities
            return (target_weights * class_loss).sum(dim=-1).mean()
        cross_entropy = functional.cross_entropy(logits, targets, reduction="none")
        probability = torch.exp(-cross_entropy)
        alpha_t = torch.where(
            targets == 1,
            torch.as_tensor(self.alpha, device=logits.device),
            torch.as_tensor(1.0 - self.alpha, device=logits.device),
        )
        return (alpha_t * (1.0 - probability).pow(self.gamma) * cross_entropy).mean()
