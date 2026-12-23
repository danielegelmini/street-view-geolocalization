from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

import s2sphere as s2
import numpy as np

class CrossEntropyWithLabelSmoothing(nn.Module):
    def __init__(self, smoothing: float = 0.0, ignore_index: int = -1):
        super().__init__()
        self.smoothing = float(smoothing)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B,C], target: [B]
        if self.smoothing <= 0.0:
            return F.cross_entropy(logits, target, ignore_index=self.ignore_index)

        # Handle ignore_index by masking first
        mask = target != self.ignore_index
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        
        # Filter out ignored samples
        logits = logits[mask]
        target = target[mask]

        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)

        # smoothed target distribution
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        # Compute loss
        loss = torch.sum(-true_dist * log_probs, dim=-1)
        
        return torch.mean(loss)

def compute_loss_weights(label_maps, coarse_label_idx):
    """One weight per level, inversely proportional to its mean cell area (sum = 1)."""

    weights = []

    for idx in coarse_label_idx:
        cell_list = label_maps[f"label_config_{idx + 1}"].to_list()

        sum_of_areas = 0

        for cell in cell_list:

          cell_id = s2.CellId.from_token(cell)
          cell = s2.Cell(cell_id)

          # steradians: the unit cancels out in the normalisation below
          sum_of_areas += cell.exact_area()

        weights.append(len(cell_list)/sum_of_areas)

    return torch.tensor(np.array(weights) / sum(weights), dtype=torch.float32)
