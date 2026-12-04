"""Validate A01 pairing and calculate descriptive monthly baseline metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.pairing import KEYS, paired_metrics
from ensemble_learning.tracking import classification_metrics
from scripts.validate_monthly_predictions import expected_predictions, validate_experiment


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--classical-root', type=Path, required=True)
    parser.add_argument('--corrected-neural-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = expected_predictions(args.snapshot)
    validation = validate_experiment(args.experiment, expected)
    baseline = pd.read_parquet(args.experiment / 'predictions.parquet')
    sources = {'gaussian_nb': args.experiment}
    for name in ('majority', 'LR_42', 'random_forest', 'hist_gradient_boosting', 'xgboost'):
        sources['logreg' if name == 'LR_42' else name] = args.classical_root / name
    records, alignment = [], []
    for name, path in sources.items():
        validate_experiment(path, expected)
        pred = pd.read_parquet(path / 'predictions.parquet')
        paired, _ = paired_metrics(baseline, pred)
        alignment.append({'name': name, 'rows': len(paired), 'sha256': sha(path / 'predictions.parquet')})
        for period, subset in [('development_oof_feb_apr', pred[pred.fold != 'fold04']),
                               ('may_validation', pred[pred.fold == 'fold04'])]:
            for scale, group in subset.groupby('scale'):
                metrics = classification_metrics(group.y_true, group.p_up)
                records.append({'model': name, 'period': period, 'scale': scale,
                                **{k: metrics[k] for k in ('n', 'mcc', 'accuracy', 'macro_f1',
                                    'roc_auc', 'average_precision', 'brier', 'log_loss')}})
    neural_paths = sorted(args.corrected_neural_root.glob('EXP_*/recovered.parquet'))
    if len(neural_paths) != 16:
        raise ValueError(f'Expected 16 corrected neural runs, got {len(neural_paths)}')
    for path in neural_paths:
        manifest = json.loads((path.parent / 'manifest.json').read_text())
        if manifest.get('snapshot_sha256') != sha(args.snapshot) or manifest.get('test_june_accessed') is not False:
            raise ValueError(f'Invalid corrected manifest: {path}')
        pred = pd.read_parquet(path)[KEYS + ['y_true_recovered', 'p_corrected']].rename(
            columns={'y_true_recovered': 'y_true', 'p_corrected': 'p_up'}
        )
        paired, _ = paired_metrics(baseline, pred)
        alignment.append({'name': path.parent.name, 'rows': len(paired), 'sha256': sha(path)})
    pd.DataFrame(records).to_csv(args.output / 'comparison.csv', index=False)
    (args.output / 'alignment.json').write_text(json.dumps({'snapshot_sha256': sha(args.snapshot),
        'validation': validation, 'comparisons': alignment}, indent=2) + '\n')


if __name__ == '__main__':
    main()
