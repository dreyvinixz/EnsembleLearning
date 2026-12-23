"""Seal the five committed L01 source documents for the Mission 03 queue."""
from pathlib import Path
from shutil import copyfile

from scripts.audit_dame_mission02 import sha, write_manifest

if __name__ == "__main__":
    root = Path("reports/dame-l01")
    output = Path("results/dame-m03-l01-v1")
    output.mkdir(parents=True)
    for name in ("LITERATURE_REVIEW.md", "NOVELTY_MATRIX.md", "RESEARCH_QUESTIONS.md",
                 "BASELINE_CANDIDATES.md", "references.bib"):
        copyfile(root / name, output / name)
    write_manifest(output, {"status": "complete", "design": sha(Path("experiments/dame-mission03.json")),
                           "source": sha(Path(__file__)), "review_asof": "2026-12-23"})
