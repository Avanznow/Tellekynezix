"""Live decoder for the LightGBM model of lightgbm_train.ipynb, used by the Avatar GUI (GUI5.run_lightgbm).

The filtering, screening and features below are the notebook's, copied so the GUI can import them (a notebook cannot be
imported). tests/test_gui_lightgbm_route.py checks that both give the same features for the same window; change them
together.

One press of "Read my mind" gives the decoder a capture of capture_samples raw samples (16 channels, 125 Hz, uV). The
capture is filtered as a recording was in training, cut into 2 s windows one second apart, each window is screened and
featurised with the training rules, and the class probabilities of the usable windows are averaged: the command is the
class with the highest mean probability.
"""
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

FS = 125                       # Hz, sampling rate of the 16-channel Cyton + Daisy board
N_CHANNELS = 16
WINDOW, STRIDE = 2 * FS, FS    # 2 s windows, one every second
AMPLITUDE_LIMIT_UV = 300.0     # a window with |x| above this on any channel is dropped
FLAT_LIMIT_UV = 1.0            # a window with peak-to-peak below this on any channel is dropped; a flat channel is dead
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
LABELS = ["backward", "forward", "landing", "left", "right", "takeoff"]
MODEL_DIR = Path(__file__).resolve().parent / "output"

bandpass = butter(4, [1, 45], btype="bandpass", fs=FS, output="sos")
mu_band = butter(4, [8, 30], btype="bandpass", fs=FS, output="sos")
iu = np.triu_indices(N_CHANNELS)


def filter_recording(raw):
    "raw (16, samples) uV -> offset removed, 1-45 Hz band-passed, dead channels (flat over the capture) as NaN."
    x = np.asarray(raw, np.float64)
    x = sosfiltfilt(bandpass, x - x.mean(axis=1, keepdims=True), axis=1)
    x[x.std(axis=1) < FLAT_LIMIT_UV] = np.nan
    return x


def window_ok(w):
    "The training screen: no channel above the amplitude limit, no momentarily flat channel, at least one channel alive."
    if np.isnan(w).all():
        return False
    return bool(np.nanmax(np.abs(w)) <= AMPLITUDE_LIMIT_UV and np.nanmin(w.max(axis=1) - w.min(axis=1)) >= FLAT_LIMIT_UV)


def log_cov(w):
    "Upper triangle of the matrix logarithm of the channel covariance; NaN for pairs that involve a dead channel."
    good = ~np.isnan(w).any(axis=1)
    if good.sum() < 2:
        return np.full(len(iu[0]), np.nan)
    c = np.cov(w[good])
    c = 0.999 * c + 0.001 * np.trace(c) / len(c) * np.eye(len(c))   # slight shrinkage keeps the matrix well conditioned
    vals, vecs = np.linalg.eigh(c)
    full = np.full((N_CHANNELS, N_CHANNELS), np.nan)
    full[np.ix_(good, good)] = (vecs * np.log(vals)) @ vecs.T
    return full[iu]


def extract_features(w):
    "One filtered window (16, 250) with NaN on dead channels -> 352 features (80 band powers, 2 x 136 log-covariances)."
    dead = np.isnan(w).any(axis=1)
    f, pxx = welch(np.nan_to_num(w), fs=FS, nperseg=FS)
    band_power = np.stack([np.log(pxx[:, (f >= lo) & (f < hi)].sum(axis=1) + 1e-12) for lo, hi in BANDS.values()], axis=1)
    band_power[dead] = np.nan
    w_mu = sosfiltfilt(mu_band, np.nan_to_num(w), axis=1)
    w_mu[dead] = np.nan
    return np.concatenate([band_power.ravel(), log_cov(w), log_cov(w_mu)])


FEATURE_COLS = [f"ch{c}_{b}" for c in range(N_CHANNELS) for b in BANDS] + \
               [f"logcov_{i}_{j}" for i, j in zip(*iu)] + [f"logcov_8_30hz_{i}_{j}" for i, j in zip(*iu)]


class LightGBMDecoder:
    """The saved booster plus the capture geometry the GUI needs. decode() is the callback the quality gate calls."""

    sfreq = float(FS)
    n_channels = N_CHANNELS
    context_windows = 3                                                # windows voted over per press (4 s capture: a 10 s recording gives two presses)
    capture_samples = (context_windows - 1) * STRIDE + WINDOW           # 500 samples = 4 s
    capture_seconds = capture_samples / FS

    def __init__(self, model_dir=MODEL_DIR, model_name=None):
        """model_name: "lightgbm_trained" (default; trained on every window) or "lightgbm_heldout_files" (trained without
        the 20 % held-out recordings listed in output/heldout_recordings.txt, for an honest replay demo). The environment
        variable AVATAR_LIGHTGBM_MODEL selects it when model_name is None."""
        model_dir = Path(model_dir)
        self.model_name = model_name or os.environ.get("AVATAR_LIGHTGBM_MODEL", "lightgbm_trained")
        # read as text, not model_file: a Windows checkout with core.autocrlf rewrites the model to CRLF, which
        # LightGBM's parser rejects ("expect a tree here"); read_text() normalises the line endings
        self.booster = lgb.Booster(model_str=(model_dir / f"{self.model_name}.txt").read_text(encoding="utf-8"))
        meta = json.loads((model_dir / f"{self.model_name}.json").read_text())
        self.classes = list(meta["classes"])
        if meta["feature_cols"] != FEATURE_COLS:
            raise ValueError("the saved model's features differ from this module's; re-run lightgbm_train.ipynb")
        self.n_features = len(FEATURE_COLS)
        self.heldout_files_accuracy = meta.get("heldout_files_accuracy")
        self.last_decision = None

    def decode(self, raw):
        """raw (16, n >= 250) uV -> dict(prediction_label, confidence). Raises ValueError when no window passes the screen,
        which the quality gate reports as a withheld result."""
        raw = np.asarray(raw, np.float64)
        if raw.shape[0] != self.n_channels or raw.shape[1] < WINDOW:
            raise ValueError(f"capture must be {self.n_channels} channels x at least {WINDOW} samples, got {raw.shape}")
        x = filter_recording(raw)
        starts = range(0, x.shape[1] - WINDOW + 1, STRIDE)
        windows = [x[:, s:s + WINDOW] for s in starts]
        usable = [w for w in windows if window_ok(w)]
        if not usable:
            raise ValueError(f"none of the {len(windows)} windows passed the amplitude / flat-line screen")
        proba = self.booster.predict(np.array([extract_features(w) for w in usable], dtype=np.float32))
        mean = proba.mean(axis=0)
        label = self.classes[int(mean.argmax())]
        self.last_decision = dict(label=label, confidence=float(mean.max()), windows_used=len(usable), windows_total=len(windows),
                                  probabilities={c: float(p) for c, p in zip(self.classes, mean)})
        return dict(prediction_label=label, confidence=float(mean.max()))
