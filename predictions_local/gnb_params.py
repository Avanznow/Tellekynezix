"""
GaussianNB hyperparameters set from the Artificial Intelligence tab (issue #10).

Author: Usama Hashmi
"""

VAR_SMOOTHING_DEFAULT = 1e-9
VAR_SMOOTHING_MIN = 1e-12
VAR_SMOOTHING_MAX = 1e-1


def default_gnb_params():
    return {"var_smoothing": VAR_SMOOTHING_DEFAULT, "priors": None}


def parse_var_smoothing(value):
    """Return var_smoothing as a float in [1e-12, 1e-1]; raise ValueError otherwise."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Var Smoothing must be a number, got {value!r}")
    if not VAR_SMOOTHING_MIN <= v <= VAR_SMOOTHING_MAX:
        raise ValueError(f"Var Smoothing must be between {VAR_SMOOTHING_MIN:g} and {VAR_SMOOTHING_MAX:g}, got {v:g}")
    return v


def parse_priors(text):
    """
    Parse class priors typed as comma-separated probabilities, e.g. "0.2, 0.2, 0.1, 0.1, 0.2, 0.2".
    Empty text or "None" means None (priors learned from the class frequencies).
    Values must be non-negative and sum to 1.
    """
    text = (text or "").strip()
    if text == "" or text.lower() == "none":
        return None
    try:
        priors = [float(p) for p in text.replace(";", ",").split(",") if p.strip()]
    except ValueError:
        raise ValueError(f"Priors must be comma-separated numbers, got {text!r}")
    if len(priors) < 2:
        raise ValueError("Priors need one probability per class (at least 2)")
    if any(p < 0 for p in priors):
        raise ValueError("Priors cannot be negative")
    if abs(sum(priors) - 1.0) > 1e-6:
        raise ValueError(f"Priors must sum to 1, they sum to {sum(priors):g}")
    return priors


def format_priors(priors):
    return "None" if priors is None else ", ".join(f"{p:g}" for p in priors)
