import pandas as pd
import pytest

from scripts.run_dame_t02_4 import channels, ridge, splits


def test_preprocessing_trains_only_on_training_rows():
    train = pd.DataFrame({"x": [0, 1, 2], "y": [1, 2, 3]})
    test = pd.DataFrame({"x": [3, 10_000]})
    first, base, _ = ridge(train, test, ["x"], "y", .1)
    one, _, _ = ridge(train, test.iloc[:1], ["x"], "y", .1)
    assert base == 2
    assert first[0] == pytest.approx(one[0])



@pytest.mark.parametrize(("scheme", "group"), [("contrast_out", "contrast"),
                                                ("target_out", "target")])
def test_crossed_holdouts(scheme, group):
    data = pd.DataFrame([
        (seed, f"fold{fold:02d}", target, f"{target}-{aux}")
        for seed in (42, 43) for fold in range(1, 5) for target in (5, 10) for aux in (15, 20)
    ], columns=["seed", "fold", "target", "contrast"])
    for train, test in splits(data, scheme):
        a, b = data[train], data[test]
        assert a.fold.max() < b.fold.min()
        assert set(a[group]).isdisjoint(b[group])
        assert set(a.seed).isdisjoint(b.seed)



def test_pair_channels_keep_auxiliary_pair_separate():
    roster = pd.DataFrame({"job": ["s42"], "target": [10], "auxiliaries": ["b5+b15"]})
    pairs = pd.DataFrame({"job": ["s42"] * 3, "h1": [5, 10, 5], "h2": [10, 15, 15],
                          "pair_role": ["target_aux", "target_aux", "aux_aux"]})
    assert channels(pairs, roster).channel.tolist() == ["target_aux1", "target_aux2", "aux_aux"]
