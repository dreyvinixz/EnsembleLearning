"""Guarded longitudinal observation of fixed batches and actual AdamW steps."""
from __future__ import annotations

import hashlib
import json
import math
import random
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

from ensemble_learning.gradient_diagnostics import describe_gradients, state_digest
from ensemble_learning.neural_training import _encoder_task_gradients, _prediction_map

ANCHOR_KEYS = ["instrument", "session_date", "decision_time", "y_5m", "y_10m", "y_15m"]


def tensor_hash(*values):
    digest = hashlib.sha256()
    for x in values:
        x = x.detach().cpu().contiguous()
        digest.update(str((x.dtype, x.shape)).encode())
        digest.update(x.numpy().tobytes())
    return digest.hexdigest()


def tree_hash(value):
    if isinstance(value, torch.Tensor):
        return tensor_hash(value)
    if isinstance(value, dict):
        value = tuple((k, tree_hash(v)) for k, v in value.items())
    elif isinstance(value, (tuple, list)):
        value = tuple(tree_hash(v) for v in value)
    return hashlib.sha256(repr(value).encode()).hexdigest()


def rng_hash(device):
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else cpu
    return tree_hash((cpu, cuda, random.getstate(), np.random.get_state()))


def fixed_batches(windows, batch_size, fold, phase, sampling_seed, batches):
    count = batch_size*batches
    if len(windows.anchors) < count:
        raise ValueError("Too few anchors for the T02.1 diagnostic batches")
    seed = sampling_seed + int(fold[-2:])*2 + (phase == "refit")
    selected = np.random.default_rng(seed).permutation(len(windows.anchors))[:count]
    for chunk in selected.reshape(batches, batch_size):
        digest = hashlib.sha256(windows.anchors.iloc[chunk][ANCHOR_KEYS].to_csv(index=False).encode())
        digest.update(windows.row_indices[chunk].tobytes())
        yield chunk, digest.hexdigest()


def cosine(left, right):
    norm_product = float(left.norm()*right.norm())
    return max(-1., min(1., float(left @ right)/norm_product)) if norm_product else None


def step_counts(optimizer):
    return sorted({int(state["step"].item()) for state in optimizer.state.values()})


class Observer:
    def __init__(self, stream, design, sampling_seed):
        self.stream, self.design, self.sampling_seed = stream, design, sampling_seed
        self.partitions = {}

    def bind(self, fold, fit, refit):
        self.partitions = {"fit": fit, "refit": refit}

    def phase(self, fold, phase, model, optimizer, scaler, generator, dataset, weights,
              horizons, target, strategy, batch_size):
        fixed = list(fixed_batches(self.partitions[phase], batch_size, fold, phase,
                                  self.sampling_seed, self.design["fixed_batches"]))
        return PhaseObserver(
            self.stream, fold, phase, model, optimizer, scaler, generator,
            dataset, weights, horizons, target, strategy, batch_size,
            self.design["pilot_step_stride"], fixed,
        )


class PhaseObserver:
    def __init__(self, stream, fold, phase, model, optimizer, scaler, generator, dataset,
                 weights, horizons, target, strategy, batch_size, stride, batches):
        self.stream, self.fold, self.phase = stream, fold, phase
        self.model, self.optimizer, self.scaler, self.generator = model, optimizer, scaler, generator
        self.dataset, self.weights, self.horizons, self.target = dataset, weights, horizons, target
        self.strategy, self.batch_size, self.stride = strategy, batch_size, stride
        self.batches = batches
        self.device = next(model.parameters()).device
        self.params = tuple(model.encoder.parameters())
        self.steps_per_epoch = math.ceil(len(dataset)/batch_size)

    def guard(self):
        return {
            "model": state_digest(self.model), "rng": rng_hash(self.device),
            "loader_rng": tensor_hash(self.generator.get_state()),
            "modes": tuple(m.training for m in self.model.modules()),
            "grads": tree_hash(tuple(p.grad for p in self.model.parameters())),
            "optimizer": tree_hash(self.optimizer.state_dict()),
            "scaler": tree_hash(self.scaler.state_dict()),
        }

    def write(self, kind, epoch, **data):
        self.stream.write(json.dumps({"fold": self.fold, "phase": self.phase, "kind": kind,
                                      "epoch": epoch, **data}, allow_nan=False) + "\n")

    def measure(self, losses):
        vectors = _encoder_task_gradients(self.model, losses)
        tasks, pairs, aggregate = describe_gradients(vectors, self.horizons, self.target)
        for row, loss in zip(tasks, losses, strict=True):
            row["loss"] = float(loss.detach())
        for (i, j), pair in zip(combinations(range(len(vectors)), 2), pairs, strict=True):
            pair["inner_product"] = float(vectors[i].cpu().double() @ vectors[j].cpu().double())
        return vectors, {"tasks": tasks, "pairs": pairs, "geometry": aggregate}

    def fixed(self, epoch):
        before = self.guard()
        for batch, (indices, digest) in enumerate(self.batches):
            features = self.dataset.feature_tensor[indices].to(self.device)
            labels = self.dataset.target_tensor[indices].to(self.device)
            logits = _prediction_map(self.model(features), self.strategy, self.horizons)
            losses = [F.cross_entropy(logits[h].float(), labels[:, i], weight=self.weights[h])
                      for i, h in enumerate(self.horizons)]
            _, record = self.measure(losses)
            self.write("fixed", epoch, batch=batch, batch_sha256=digest,
                       step=epoch*self.steps_per_epoch, state_sha256=before["model"], **record)
        if self.guard() != before:
            raise ValueError("Fixed diagnostic mutated training state")
        actual = step_counts(self.optimizer)
        if actual != ([epoch*self.steps_per_epoch] if epoch else []):
            raise ValueError("Unexpected actual AdamW step counter")
        self.write("guard", epoch, adamw_steps=actual, checks=before)

    def before_step(self, epoch, offset, features, labels, losses):
        batch = offset//self.batch_size
        if batch % self.stride and batch != self.steps_per_epoch-1:
            return None
        before = self.guard()
        vectors, record = self.measure(losses)
        if self.guard() != before:
            raise ValueError("Training observer mutated state before the original backward")
        weights = torch.cat([p.detach().flatten() for p in self.params]).cpu().double()
        raw = torch.stack(vectors).cpu().double()
        return epoch, batch, tensor_hash(features, labels), weights, raw, record

    def after_step(self, observation):
        epoch, batch, digest, weights, raw, record = observation
        after = torch.cat([p.detach().flatten() for p in self.params]).cpu().double()
        update = after - weights
        step = (epoch-1)*self.steps_per_epoch + batch + 1
        if step_counts(self.optimizer) != [step] or not torch.isfinite(update).all():
            raise ValueError("Invalid observed AdamW step")
        self.write("actual", epoch, batch=batch, step=step, batch_sha256=digest,
                   update_norm=float(update.norm()),
                   update_cosine_target_negative=cosine(update, -raw[self.horizons.index(self.target)]),
                   update_cosine_mean_negative=cosine(update, -raw.mean(dim=0)), **record)

    def selected(self, best, last):
        self.write("selection", last, selected_epoch=best, last_epoch=last)
