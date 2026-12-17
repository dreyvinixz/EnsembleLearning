import pytest

from ensemble_learning.dame_target_tasks import resolve_target_runs, selection_loss


@pytest.mark.parametrize("target", [5, 10, 15])
def test_all_target_ablation_arms(target):
    others = [h for h in (5, 10, 15) if h != target]
    assert resolve_target_runs("independent", target) == ((target,),)
    for aux in [(others[0],), (others[1],), tuple(others)]:
        assert resolve_target_runs("mtl", target, aux) == (tuple(sorted((target, *aux))),)


def test_legacy_and_selection():
    assert resolve_target_runs("independent") == ((5,), (10,), (15,))
    assert resolve_target_runs("mtl") == ((5, 10, 15),)
    losses = {5: {"loss": 0.4}, 10: {"loss": 0.8}}
    assert selection_loss(losses, 5, 0.6) == 0.4
    assert selection_loss(losses, None, 0.6) == 0.6


@pytest.mark.parametrize("strategy,target,aux", [
    ("mtl", 5, ()), ("independent", 5, (10,)), ("mtl", 5, (5,)),
    ("mtl", 5, (10, 10)), ("mtl", 5, (20,)), ("mtl", None, (10,)),
])
def test_invalid_arms(strategy, target, aux):
    with pytest.raises(ValueError):
        resolve_target_runs(strategy, target, aux)
