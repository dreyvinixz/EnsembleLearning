"""Plot already-computed training-only F1 diagnostic correlation matrices."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/win_f1_v2/audit/revision2"


def main() -> None:
    for fold in range(1, 5):
        for method in ("pearson", "spearman"):
            matrix = pd.read_csv(AUDIT / f"fold{fold:02}_{method}.csv", index_col=0)
            fig, ax = plt.subplots(figsize=(16, 14), constrained_layout=True)
            image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90, fontsize=5)
            ax.set_yticks(range(len(matrix)), matrix.index, fontsize=5)
            ax.set_title(f"F1 {method.title()} — fold {fold:02}, training anchors only")
            fig.colorbar(image, ax=ax, label="Correlation")
            fig.savefig(AUDIT / f"fold{fold:02}_{method}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
