"""Create a clearly provisional report from a copied E1 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def preview(checkpoint: Path, report: Path) -> None:
    raw = checkpoint.read_bytes()
    import io
    metrics = pd.read_csv(io.BytesIO(raw))
    completed = metrics.loc[(metrics.status == "ok") & metrics.validation_mcc.notna()].copy()
    if completed.empty:
        raise ValueError("Checkpoint has no completed candidate metrics")
    lines = [
        "# Task E1 — prévia parcial da triagem interna", "",
        (f"Gerada em {datetime.now(UTC).isoformat()}; SHA-256 do checkpoint: "
        f"`{hashlib.sha256(raw).hexdigest()}`."), "",
        ("**Prévia incompleta:** a execução continua e o conjunto de candidatos avaliados varia por "
        "fold e horizonte. Valores selecionados entre candidatos incompletos podem mudar."), "",
        ("Os dados abaixo são métricas de validação interna cronológica. Não demonstram melhoria "
        "confirmatória, desempenho externo ou PnL. Disponibilidade histórica B0: `NOT_EVALUATED`."), "",
        f"Registros concluídos no checkpoint: **{len(completed)}**.", "",
        "## Cobertura atual", "",
        "| Fold | Horizonte | Método | Registros de classificadores |",
        "| --- | ---: | --- | ---: |",
    ]
    for (fold, horizon, method), group in completed.groupby(["fold", "horizon_minutes", "method"]):
        lines.append(f"| {fold} | {horizon} min | {method} | {len(group)} |")
    lines.extend([
        "", "## Maior MCC disponível no checkpoint", "",
        "Esta tabela usa apenas os candidatos já concluídos; não é o ranking final da triagem.", "",
        "| Fold | Horizonte | Classificador | Representação | Configuração | MCC interno |",
        "| --- | ---: | --- | --- | --- | ---: |",
    ])
    for (fold, horizon, classifier), group in completed.groupby(["fold", "horizon_minutes", "classifier"]):
        best = group.sort_values(["validation_mcc", "n_features_or_components", "configuration"],
                                 ascending=[False, True, True]).iloc[0]
        lines.append(
            f"| {fold} | {horizon} min | {classifier} | {best.representation} | "
            f"`{best.configuration}` | {best.validation_mcc:.4f} |"
        )
    lines.extend(["", ("A rodada final deverá incluir os quatro folds, todos os métodos ou seus "
                  "bloqueios, e a auditoria dos artefatos e transformadores."), ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    preview(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
