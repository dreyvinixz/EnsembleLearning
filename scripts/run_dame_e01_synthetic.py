"""Run E01-only synthetic identities and E00-style interval coverage diagnostics."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.synthetic_regimes import (
    SyntheticDesign,
    SyntheticSchedule,
    generate_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]
E00 = ROOT / "reports/dame-e00-experimental-feasibility"
DESIGN = ROOT / "experiments/dame-e01-synthetic.json"
T01_ROOT = ROOT.parent / "t01-robustness"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_coverage():
    sys.path.insert(0, str(T01_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "dame_t01_coverage_source", T01_ROOT / "scripts/consolidate_dame_t01_robustness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identity_summary(design, schedule, settings):
    seed = settings["seed"]
    hidden = generate_trajectory(replace(design, signal_visible=False), schedule, seed=seed)
    visible = generate_trajectory(replace(design, signal_visible=True), schedule, seed=seed)
    np.testing.assert_array_equal(hidden.forecasts.target, visible.forecasts.target)
    np.testing.assert_array_equal(hidden.truth.outcome, visible.truth.outcome)
    np.testing.assert_array_equal(hidden.truth.regime, visible.truth.regime)
    baseline = hidden.truth.center
    informed = visible.truth.eta_current
    outcome = visible.truth.outcome
    observed_gain = float(np.mean((baseline - outcome) ** 2 - (informed - outcome) ** 2))
    theoretical_gain = float(design.advantage**2 * (2 * design.signal_accuracy - 1)**2)
    error = abs(observed_gain - theoretical_gain)
    if error > settings["identity_absolute_tolerance"]:
        raise ValueError(f"Paired Brier identity outside Monte Carlo tolerance: {error}")

    duplicate_design = replace(design, noise_sd=0.025, shared_noise_fraction=1.0)
    duplicated = generate_trajectory(duplicate_design, schedule, seed=seed)
    duplicate_experts = bool(np.array_equal(duplicated.forecasts.target[:, 2],
                                            duplicated.forecasts.target[:, 7]))
    if not duplicate_experts:
        raise ValueError("Perfectly shared zero-bias experts are not exact duplicates")

    complement_design = replace(design, interior_biases=(0.0,) * 6,
                                additional_biases=(-0.02, 0.02))
    complementary = generate_trajectory(complement_design, schedule, seed=seed)
    return {
        "seed": seed,
        "sample_size": len(outcome),
        "visible_hidden_target_identical": True,
        "visible_hidden_outcome_identical": True,
        "analytic_expected_brier_gain": theoretical_gain,
        "observed_paired_brier_gain": observed_gain,
        "absolute_error": error,
        "declared_tolerance": settings["identity_absolute_tolerance"],
        "perfect_redundancy_exact_duplicate": duplicate_experts,
        "symmetric_complementary_fixture_expert_count": int(
            complementary.forecasts.target.shape[1] - 2),
        "persistent_hidden_signal_caveat": (
            "A current hidden signal under persistent regimes does not establish that history is uninformative."),
    }


def run(output: Path) -> None:
    settings = json.loads(DESIGN.read_text())
    output.mkdir(parents=True)
    t01 = load_coverage()
    coverage = pd.DataFrame(t01.coverage(
        t01.read_json(t01.PROTOCOL), settings["coverage_repetitions"], settings["bootstrap_draws"]))
    expected = 2 * 4 * 3 * 2
    if len(coverage) != expected or not coverage.joint_coverage.between(0, 1).all():
        raise ValueError("Coverage roster or values are invalid")
    coverage.to_csv(output / "coverage.csv", index=False)
    schedule = SyntheticSchedule(development=10, calibration=10,
                                 evaluation=settings["identity_sample_size"], warmup=0,
                                 label_delay=1)
    identities = identity_summary(SyntheticDesign(), schedule, settings)
    (output / "identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    report = f"""# E01 — Preparação sintética e cobertura

E01 usou apenas variáveis sintéticas e a função de cobertura congelada no T01. Foram avaliadas
{len(coverage)} células (período × cenário × tamanho de bloco × família) com {settings['coverage_repetitions']}
replicações e {settings['bootstrap_draws']} reamostragens internas por intervalo. A cobertura
conjunta mais baixa foi {coverage.joint_coverage.min():.3f} e a mais alta {coverage.joint_coverage.max():.3f}.
O erro Monte Carlo é registrado para cada célula. Estas simulações diagnosticam calibração sob
geradores artificiais específicos e não validam cobertura em dados de mercado.

As identidades pareadas usam {identities['sample_size']} observações sintéticas, mesma seed e fluxos
aleatórios: tornar o sinal corrente visível não altera previsão-alvo, regime ou resultado; o ganho
empírico de Brier é comparado à identidade condicional analítica com tolerância pré-fixada de
{settings['identity_absolute_tolerance']}. A redundância perfeita gera especialistas duplicados.
Um fixture com especialistas simétricos de viés oposto verifica construção complementar; não houve
treino de gate nem alegação de ganho aprendido.

Quando o regime persiste, esconder o sinal corrente não remove necessariamente informação histórica.
A separação de informação corrente e história autorizada permanece requisito para qualquer etapa
futura. Não foram lidos dados privados, maio real ou junho; nenhum modelo foi treinado.
"""
    (output / "E01.md").write_text(report)
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.iterdir())}
    manifest = {
        "design": settings,
        "design_sha256": sha(DESIGN),
        "generator_sha256": sha(ROOT / "src/ensemble_learning/synthetic_regimes.py"),
        "coverage_source_sha256": sha(T01_ROOT / "scripts/consolidate_dame_t01_robustness.py"),
        "coverage_summary": {
            "cells": len(coverage),
            "minimum": float(coverage.joint_coverage.min()),
            "maximum": float(coverage.joint_coverage.max()),
        },
        "identities": identities,
        "real_training": False,
        "private_data": False,
        "files": files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["coverage_summary"] | {"identities": identities}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} OUTPUT")
    run(Path(sys.argv[1]))
