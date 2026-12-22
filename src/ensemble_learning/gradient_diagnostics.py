"""Geometry of the existing uniform objective, measured without optimizer steps."""
from __future__ import annotations

import hashlib
from itertools import combinations

import torch
from torch.nn import functional as F

from ensemble_learning.neural_training import _encoder_task_gradients, _prediction_map


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def diagnose_batch(model, features, labels, weights, horizons, target, strategy):
    logits = _prediction_map(model(features), strategy, horizons)
    losses = [
        F.cross_entropy(logits[h].float(), labels[:, i], weight=weights[h])
        for i, h in enumerate(horizons)
    ]
    vectors = _encoder_task_gradients(model, losses)
    return describe_gradients(vectors, horizons, target)


def describe_gradients(vectors, horizons, target):
    # Accumulate the small encoder Gram matrix in float64 on the CPU. Avoid per-pair
    # CUDA synchronization and reduce roundoff for nearly parallel gradients.
    gs = torch.stack(vectors).cpu().double()
    if not torch.isfinite(gs).all():
        raise ValueError("Nonfinite encoder gradient")
    gram = gs @ gs.T
    norms = gram.diag().sqrt()
    t = horizons.index(target)
    target_norm = float(norms[t])
    tasks = []
    for i, h in enumerate(horizons):
        norm = float(norms[i])
        dot = float(gram[i, t])
        tasks.append({
            "horizon": h, "norm": norm,
            "norm_ratio_to_target": norm / target_norm if target_norm else None,
            "projection_on_target": dot / target_norm if target_norm else None,
            "coefficient_on_target": dot / target_norm**2 if target_norm else None,
        })
    pairs = []
    for i, j in combinations(range(len(horizons)), 2):
        denominator = float(norms[i] * norms[j])
        cosine = max(-1., min(1., float(gram[i, j]) / denominator)) if denominator else None
        pairs.append({"h1": horizons[i], "h2": horizons[j], "cosine": cosine,
                      "conflict": cosine < 0 if cosine is not None else None,
                      "pair_role": "target_aux" if t in (i, j) else "aux_aux"})
    norm_sum = float(norms.sum())
    sum_norm = float(gs.sum(dim=0).norm())
    coefficient = float(gram[:, t].mean()) / target_norm**2 if target_norm else None
    aggregate = {
        "target_norm": target_norm, "mean_gradient_norm": sum_norm / len(horizons),
        "mean_projection_on_target": coefficient * target_norm if coefficient is not None else None,
        "mean_projection_relative_to_target": coefficient,
        "cancellation": max(0., min(1., 1 - sum_norm / norm_sum)) if norm_sum else None,
    }
    return tasks, pairs, aggregate
