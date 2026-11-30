"""Run the frozen E1 grid for one fold in a separate intermediate directory."""
from __future__ import annotations

import argparse
from pathlib import Path

import run_feature_selection_screening as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=("fold01", "fold02", "fold03", "fold04"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = runner.build_internal_folds

    def select_fold(frame):
        return tuple(fold for fold in original(frame) if fold.fold == args.fold)

    runner.build_internal_folds = select_fold
    runner.run(args.output.resolve())


if __name__ == "__main__":
    main()
