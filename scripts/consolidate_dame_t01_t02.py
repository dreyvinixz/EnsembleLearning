"""Summarize archived T01 predictions and T02 gradient logs; never fit models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .run_dame_t01_b5 import ARMS, digest, summarize, target_predictions
else:
    from run_dame_t01_b5 import ARMS, digest, summarize, target_predictions

ROOT = Path('results/dame-t02-b5-gradient-20261217')
OUT = Path('reports/dame-t01-t02-consolidation')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = {}
    summaries = []
    for seed in (42, 43):
        root = ROOT / f'seed{seed}'
        pilot = json.loads((root / 'pilot_manifest.json').read_text())
        assert pilot['seed'] == seed and pilot['test_june_accessed'] is False
        reference = None
        for arm, _, _ in ARMS:
            path = root / arm
            for file, key in [('manifest.json', 'manifest_sha256'), ('predictions.parquet', 'predictions_sha256')]:
                assert digest(path / file) == pilot['runs'][arm][key], (seed, arm, file)
                provenance[str(path / file)] = pilot['runs'][arm][key]
            pred = target_predictions(path, seed)
            if reference is None:
                reference = pred
            summaries.extend(summarize(reference, pred, arm, seed))
        archived = pd.read_csv(root / 'paired_summary.csv')
        fresh = pd.DataFrame(summaries[-8:])
        pd.testing.assert_frame_equal(fresh, archived, check_exact=False, rtol=1e-10, atol=1e-12)
        provenance[str(root / 'pilot_manifest.json')] = digest(root / 'pilot_manifest.json')
        provenance[str(root / 'paired_summary.csv')] = digest(root / 'paired_summary.csv')
    pd.DataFrame(summaries).to_csv(OUT / 't01-metrics.csv', index=False)
    gradients = []
    for seed in (42, 43):
        p = ROOT / f'grad{seed}.jsonl'
        provenance[str(p)] = digest(p)
        g = pd.read_json(p, lines=True)
        assert (g.seed == seed).all()
        assert g.cosine.dropna().between(-1.000001, 1.000001).all()
        g['negative'] = np.where(g.cosine.notna(), (g.cosine < 0).astype(float), np.nan)
        gradients.append(g)
    df = pd.concat(gradients, ignore_index=True)
    group = ['seed', 'arm', 'fold', 'phase', 'epoch', 'h1', 'h2']
    stats = df.groupby(group, as_index=False).agg(records=('cosine', 'size'), valid_cosines=('cosine', 'count'), cosine_mean=('cosine', 'mean'), cosine_median=('cosine', 'median'), negative_fraction=('negative', 'mean'), norm1_median=('norm1', 'median'), norm2_median=('norm2', 'median'))
    stats.to_csv(OUT / 't02-gradients-by-fold-epoch.csv', index=False)
    group2 = ['seed', 'arm', 'phase', 'h1', 'h2']
    allstats = df.groupby(group2, as_index=False).agg(records=('cosine', 'size'), valid_cosines=('cosine', 'count'), cosine_mean=('cosine', 'mean'), cosine_median=('cosine', 'median'), negative_fraction=('negative', 'mean'), norm1_median=('norm1', 'median'), norm2_median=('norm2', 'median'))
    allstats.to_csv(OUT / 't02-gradients-summary.csv', index=False)
    (OUT / 'source-sha256.json').write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    print('Verified prediction hashes, pairing, fold counts and archived T01 summaries; gradient rows:', len(df))
    print(allstats.to_string(index=False))

if __name__ == '__main__':
    main()
