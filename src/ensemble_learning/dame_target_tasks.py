"""Target-oriented DAME neural training controls (T01)."""

from ensemble_learning import HORIZONS


def resolve_target_runs(strategy, target_horizon=None, auxiliary_horizons=()):
    """Return supervised horizons; legacy calls retain the original runs."""
    aux = tuple(auxiliary_horizons)
    if strategy not in ("independent", "mtl"):
        raise ValueError("Choose independent or mtl for target-oriented experiments")
    if target_horizon is None:
        if aux:
            raise ValueError("Auxiliary horizons require a target horizon")
        return tuple((h,) for h in HORIZONS) if strategy == "independent" else (HORIZONS,)
    if target_horizon not in HORIZONS or any(h not in HORIZONS for h in aux):
        raise ValueError("Horizons must be 5, 10 or 15")
    if target_horizon in aux or len(set(aux)) != len(aux):
        raise ValueError("Auxiliary horizons must be distinct from each other and the target")
    if (strategy == "independent" and aux) or (strategy == "mtl" and not aux):
        raise ValueError("IL requires zero auxiliaries and MTL requires at least one")
    return (tuple(h for h in HORIZONS if h == target_horizon or h in aux),)


def selection_loss(validation, target_horizon, mean_loss):
    """Use inner-validation target CE without changing the optimization loss."""
    if target_horizon is None:
        return mean_loss
    return float(validation[target_horizon]["loss"])
