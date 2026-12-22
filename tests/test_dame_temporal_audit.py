"""Synthetic boundaries and reporting imports without neural dependencies."""
import subprocess
import sys

import pandas as pd
import pytest

from ensemble_learning.validation import validate_label_availability


@pytest.mark.parametrize(
    "end,release,snapshot,prior",
    [(-2, -1, True, True), (0, 1, False, False), (1, 2, False, False),
     (-2, 1, False, True), (-2, None, False, True)],
)
def test_cutoff_and_release(end, release, snapshot, prior):
    cutoff = pd.Timestamp("2026-02-02T13:00:00Z")
    frame = pd.DataFrame({"session_date": ["2026-01-30"]})
    for h in (5, 10, 15):
        frame[f"y_{h}m"] = 1
        frame[f"label_info_end_{h}m"] = cutoff + pd.Timedelta(minutes=end)
        frame[f"label_known_at_{h}m"] = (
            pd.NaT if release is None else cutoff + pd.Timedelta(minutes=release)
        )
    for policy, accepted in (("snapshot", snapshot), ("prior_session", prior)):
        if accepted:
            validate_label_availability(frame, cutoff, policy=policy)
        else:
            with pytest.raises(ValueError, match="unavailable|prior sessions"):
                validate_label_availability(frame, cutoff, policy=policy)


def test_reports_import_without_torch():
    subprocess.run([sys.executable, "-c", """
import sys
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise ModuleNotFoundError('torch blocked', name='torch')
sys.meta_path.insert(0, NoTorch())
from scripts.run_dame_t01_b5 import summarize
from scripts.consolidate_dame_t01_t02 import main
assert callable(summarize) and callable(main)
assert 'ensemble_learning.neural_training' not in sys.modules
"""], check=True)
