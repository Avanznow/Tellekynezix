"""
Artificial Intelligence tab engine (issue #537).

Author: Usama Hashmi (GitHub: u-hashmi) - SE 640 Final, issue #537

Trains and deploys the Machine Learning models offered in the
[ Artificial Intelligence ] tab - Random Forest, GaussianNB and Deep Learning -
with the selected Framework - PyTorch, TensorFlow or JAX.

Training data:
  * a folder of OpenBCI recordings (.txt/.csv); each file is labeled by the drone
    command found in its path relative to the folder (backward, forward, land,
    left, right, takeoff), or
  * BrainFlow synthetic board data when no folder is chosen (demo only: the
    synthetic signal carries no command information, so expect chance accuracy).

Trained models are saved to ai_models/<model>_<framework>.joblib and loaded by Deploy.
This module has no Qt dependency so it can be tested from the command line.
"""
import os
import time

import joblib
import numpy as np
import pandas as pd

COMMANDS = ["backward", "forward", "land", "left", "right", "takeoff"]
# "takeoff"/"land" first so "landing" or "take_off_left" style names resolve sensibly
_LABEL_ORDER = ["takeoff", "take_off", "land", "backward", "forward", "left", "right"]
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_models")
MAX_ROWS_PER_CLASS = 20000
TEST_FRACTION = 0.2
REG_LAMBDA = 1e-4
SEED = 42


def _log_noop(_msg):
    pass


# ---------------------------------------------------------------- data loading

def label_from_path(rel_path):
    p = rel_path.lower()
    for key in _LABEL_ORDER:
        if key in p:
            return "takeoff" if key == "take_off" else key
    return None


def read_recording(path):
    """Return the EEG samples of one OpenBCI GUI or BrainFlow recording as (rows, channels)."""
    df = pd.read_csv(path, comment="%", skipinitialspace=True, low_memory=False)
    cols = [c for c in df.columns if "EXG Channel" in str(c)]
    if cols:
        data = df[cols]
    else:
        # BrainFlow raw file: tab separated, no header, EEG in columns 1..16 (Cyton Daisy)
        df = pd.read_csv(path, sep="\t", header=None, comment="%")
        data = df.iloc[:, 1:17]
    return data.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.float32)


def load_folder(folder, log=_log_noop):
    rng = np.random.default_rng(SEED)
    per_class = {}
    skipped = 0
    for dirpath, _dirs, files in os.walk(folder):
        for name in sorted(files):
            if not name.lower().endswith((".txt", ".csv")):
                continue
            path = os.path.join(dirpath, name)
            label = label_from_path(os.path.relpath(path, folder))
            if label is None:
                skipped += 1
                continue
            try:
                rows = read_recording(path)
            except Exception as e:
                log(f"Skipped {name}: {e}")
                skipped += 1
                continue
            if len(rows):
                per_class.setdefault(label, []).append(rows)

    if skipped:
        log(f"Skipped {skipped} file(s) without a readable command label")
    if len(per_class) < 2:
        raise ValueError("Need recordings for at least 2 commands in the dataset folder")

    widths = {r.shape[1] for chunks in per_class.values() for r in chunks}
    if len(widths) != 1:
        raise ValueError(f"Recordings have different channel counts: {sorted(widths)}")

    classes = sorted(per_class)
    X, y = [], []
    for idx, label in enumerate(classes):
        rows = np.concatenate(per_class[label])
        if len(rows) > MAX_ROWS_PER_CLASS:
            rows = rows[rng.choice(len(rows), MAX_ROWS_PER_CLASS, replace=False)]
        X.append(rows)
        y.append(np.full(len(rows), idx))
        log(f"  {label}: {len(rows)} samples")
    return np.concatenate(X), np.concatenate(y), classes


def _stream_board(board_id, seconds, params=None):
    from brainflow.board_shim import BoardShim, BrainFlowInputParams
    BoardShim.disable_board_logger()
    board = BoardShim(board_id, params or BrainFlowInputParams())
    board.prepare_session()
    try:
        board.start_stream()
        time.sleep(seconds)
        data = board.get_board_data()
        board.stop_stream()
    finally:
        board.release_session()
    return data[BoardShim.get_eeg_channels(board_id)].T.astype(np.float32)


def synthetic_dataset(seconds_per_class=2, log=_log_noop):
    from brainflow.board_shim import BoardIds
    log(f"Recording {seconds_per_class * len(COMMANDS)}s from the BrainFlow synthetic board...")
    rows = _stream_board(BoardIds.SYNTHETIC_BOARD.value, seconds_per_class * len(COMMANDS))
    chunks = np.array_split(rows, len(COMMANDS))
    X = np.concatenate(chunks)
    y = np.concatenate([np.full(len(c), i) for i, c in enumerate(chunks)])
    return X, y, list(COMMANDS)


def capture_sample(live=False, seconds=2):
    """Capture a short EEG window to classify: synthetic board, or a live Cyton Daisy headset."""
    from brainflow.board_shim import BoardIds
    if not live:
        return _stream_board(BoardIds.SYNTHETIC_BOARD.value, seconds)
    from predictions_local.brainflowprocessor import BrainFlowDataProcessor
    proc = BrainFlowDataProcessor(board_id=BoardIds.CYTON_DAISY_BOARD.value, sample_time=seconds)
    proc.capture_data()
    return proc.extract_eeg_data().to_numpy(np.float32)


def split(X, y):
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(X))
    n_test = max(1, int(len(X) * TEST_FRACTION))
    return X[order[n_test:]], y[order[n_test:]], X[order[:n_test]], y[order[:n_test]]


def per_class_precision(y_true, y_pred, n_classes):
    out = []
    for c in range(n_classes):
        predicted = y_pred == c
        out.append(float((y_true[predicted] == c).mean()) if predicted.any() else 0.0)
    return out


# ---------------------------------------------------------------- Random Forest

def _train_random_forest(framework, X, y, n_classes, params, log):
    # PyTorch, TensorFlow and JAX have no built-in random forest; the parameters in the
    # tab are scikit-learn's, so scikit-learn fits the forest for every framework.
    from sklearn.ensemble import RandomForestClassifier
    max_depth = str(params.get("max_depth", "")).strip()
    max_features = params.get("max_features", "sqrt")
    if max_features == "auto":  # removed from scikit-learn 1.3; "sqrt" was its classifier meaning
        max_features = "sqrt"
    log(f"Random Forest has no native {framework} implementation; using scikit-learn")
    clf = RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 100)),
        max_depth=int(max_depth) if max_depth else None,
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        max_features=max_features,
        criterion=params.get("criterion", "gini"),
        n_jobs=-1,
        random_state=SEED,
    )
    clf.fit(X, y)
    return clf


def _predict_random_forest(framework, state, X):
    return state.predict(X)


# ---------------------------------------------------------------- GaussianNB

def _load_torch_gnb():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "prediction-gaussiannb", "pytorch", "gaussiannb_model.py")
    spec = importlib.util.spec_from_file_location("avatar_gnb_pytorch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GaussianNB


def _gnb_log_posterior(lib, X, priors, means, variances):
    # log P(c) + sum_f log N(x_f | mu_cf, var_cf), for every sample and class
    diff = X[:, None, :] - means[None, :, :]
    log_lik = -0.5 * (lib.log(2 * np.pi * variances)[None, :, :] + diff ** 2 / variances[None, :, :])
    return lib.log(priors + 1e-10)[None, :] + log_lik.sum(axis=2)


def _train_gaussiannb(framework, X, y, n_classes, params, log):
    smoothing = float(params.get("var_smoothing", 1e-9))
    if framework == "PyTorch":
        import torch
        GaussianNB = _load_torch_gnb()
        model = GaussianNB(num_features=X.shape[1], num_classes=n_classes)
        model.fit(torch.from_numpy(X), torch.from_numpy(y))
        priors, means = model.class_priors.numpy(), model.means.numpy()
        variances = model.variances.numpy() + smoothing
    elif framework == "TensorFlow":
        import tensorflow as tf
        Xt, yt = tf.constant(X), tf.constant(y, dtype=tf.int32)
        counts = tf.math.bincount(yt, minlength=n_classes, dtype=tf.float32)
        means_t = tf.math.unsorted_segment_mean(Xt, yt, n_classes)
        sq = tf.math.unsorted_segment_mean(tf.square(Xt), yt, n_classes)
        priors = (counts / tf.reduce_sum(counts)).numpy()
        means = means_t.numpy()
        variances = (sq - tf.square(means_t)).numpy() + smoothing
    else:  # JAX
        import jax.numpy as jnp
        Xj, onehot = jnp.asarray(X), jnp.eye(n_classes)[jnp.asarray(y)]
        counts = onehot.sum(axis=0)
        means_j = (onehot.T @ Xj) / jnp.maximum(counts, 1)[:, None]
        sq = (onehot.T @ Xj ** 2) / jnp.maximum(counts, 1)[:, None]
        priors = np.asarray(counts / counts.sum())
        means = np.asarray(means_j)
        variances = np.asarray(sq - means_j ** 2) + smoothing
    variances = np.maximum(variances, smoothing).astype(np.float32)
    return {"priors": priors.astype(np.float32), "means": means.astype(np.float32),
            "variances": variances}


def _predict_gaussiannb(framework, state, X):
    if framework == "PyTorch":
        import torch
        args = [torch.from_numpy(state[k]) for k in ("priors", "means", "variances")]
        return _gnb_log_posterior(torch, torch.from_numpy(X), *args).argmax(dim=1).numpy()
    if framework == "TensorFlow":
        import tensorflow as tf
        priors, means, variances = (tf.constant(state[k]) for k in ("priors", "means", "variances"))
        diff = tf.constant(X)[:, None, :] - means[None, :, :]
        log_lik = -0.5 * (tf.math.log(2 * np.pi * variances)[None, :, :]
                          + tf.square(diff) / variances[None, :, :])
        scores = tf.math.log(priors + 1e-10)[None, :] + tf.reduce_sum(log_lik, axis=2)
        return tf.argmax(scores, axis=1).numpy()
    import jax.numpy as jnp
    args = [jnp.asarray(state[k]) for k in ("priors", "means", "variances")]
    return np.asarray(_gnb_log_posterior(jnp, jnp.asarray(X), *args).argmax(axis=1))


# ---------------------------------------------------------------- Deep Learning

HIDDEN = [128, 64]


def _train_deep_learning(framework, X, y, n_classes, params, log):
    trainer = {"PyTorch": _dl_torch_train, "TensorFlow": _dl_tf_train, "JAX": _dl_jax_train}
    return trainer[framework](X, y, n_classes, params, log)


def _predict_deep_learning(framework, state, X):
    predictor = {"PyTorch": _dl_torch_predict, "TensorFlow": _dl_tf_predict, "JAX": _dl_jax_predict}
    return predictor[framework](state, X)


def _batches(n, batch_size, rng):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


# PyTorch

def _dl_torch_net(n_in, n_classes, activation, dropout):
    import torch.nn as nn
    act = {"ReLU": nn.ReLU, "LeakyReLU": nn.LeakyReLU, "Tanh": nn.Tanh,
           "Sigmoid": nn.Sigmoid, "GELU": nn.GELU}[activation]
    layers, width = [], n_in
    for h in HIDDEN:
        layers += [nn.Linear(width, h), act(), nn.Dropout(dropout)]
        width = h
    layers.append(nn.Linear(width, n_classes))
    return nn.Sequential(*layers)


def _dl_torch_train(X, y, n_classes, p, log):
    import torch
    torch.manual_seed(SEED)
    net = _dl_torch_net(X.shape[1], n_classes, p["activation"], p["dropout"])
    lr, momentum = p["learning_rate"], p["momentum"]
    opt = {
        "Adam": lambda ps: torch.optim.Adam(ps, lr=lr),
        "AdamW": lambda ps: torch.optim.AdamW(ps, lr=lr),
        "SGD": lambda ps: torch.optim.SGD(ps, lr=lr, momentum=momentum),
        "RMSProp": lambda ps: torch.optim.RMSprop(ps, lr=lr, momentum=momentum),
    }[p["optimizer"]](net.parameters())
    loss_fn = torch.nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    rng = np.random.default_rng(SEED)
    for epoch in range(p["epochs"]):
        net.train()
        total = 0.0
        for idx in _batches(len(X), p["batch_size"], rng):
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), yt[idx])
            weights = [w for name, w in net.named_parameters() if name.endswith("weight")]
            if p["regularization"] == "L1":
                loss = loss + REG_LAMBDA * sum(w.abs().sum() for w in weights)
            else:
                loss = loss + REG_LAMBDA * sum((w ** 2).sum() for w in weights)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        log(f"  epoch {epoch + 1}/{p['epochs']} loss {total / len(X):.4f}")
    return {"weights": {k: v.numpy() for k, v in net.state_dict().items()},
            "activation": p["activation"], "n_in": X.shape[1], "n_classes": n_classes}


def _dl_torch_predict(state, X):
    import torch
    net = _dl_torch_net(state["n_in"], state["n_classes"], state["activation"], 0.0)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state["weights"].items()})
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(X)).argmax(dim=1).numpy()


# TensorFlow

def _dl_tf_net(n_in, n_classes, activation, dropout, regularization):
    import tensorflow as tf
    act = {"ReLU": "relu", "LeakyReLU": tf.nn.leaky_relu, "Tanh": "tanh",
           "Sigmoid": "sigmoid", "GELU": "gelu"}[activation]
    reg = tf.keras.regularizers.l1(REG_LAMBDA) if regularization == "L1" \
        else tf.keras.regularizers.l2(REG_LAMBDA)
    layers = [tf.keras.Input(shape=(n_in,))]
    for h in HIDDEN:
        layers += [tf.keras.layers.Dense(h, activation=act, kernel_regularizer=reg),
                   tf.keras.layers.Dropout(dropout)]
    layers.append(tf.keras.layers.Dense(n_classes, kernel_regularizer=reg))
    return tf.keras.Sequential(layers)


def _dl_tf_train(X, y, n_classes, p, log):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    net = _dl_tf_net(X.shape[1], n_classes, p["activation"], p["dropout"], p["regularization"])
    lr, momentum = p["learning_rate"], p["momentum"]
    opt = {
        "Adam": lambda: tf.keras.optimizers.Adam(lr),
        "AdamW": lambda: tf.keras.optimizers.AdamW(lr),
        "SGD": lambda: tf.keras.optimizers.SGD(lr, momentum=momentum),
        "RMSProp": lambda: tf.keras.optimizers.RMSprop(lr, momentum=momentum),
    }[p["optimizer"]]()
    net.compile(optimizer=opt,
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))

    class _EpochLog(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            log(f"  epoch {epoch + 1}/{p['epochs']} loss {logs['loss']:.4f}")

    net.fit(X, y, batch_size=p["batch_size"], epochs=p["epochs"], verbose=0,
            callbacks=[_EpochLog()])
    return {"weights": net.get_weights(), "activation": p["activation"],
            "regularization": p["regularization"], "n_in": X.shape[1], "n_classes": n_classes}


def _dl_tf_predict(state, X):
    net = _dl_tf_net(state["n_in"], state["n_classes"], state["activation"], 0.0,
                     state["regularization"])
    net.set_weights(state["weights"])
    return net(X, training=False).numpy().argmax(axis=1)


# JAX (no optax dependency: the four optimizers are written out below)

def _dl_jax_forward(params, X, activation, dropout=0.0, key=None):
    import jax
    import jax.numpy as jnp
    act = {"ReLU": jax.nn.relu, "LeakyReLU": jax.nn.leaky_relu, "Tanh": jnp.tanh,
           "Sigmoid": jax.nn.sigmoid, "GELU": jax.nn.gelu}[activation]
    h = X
    for W, b in params[:-1]:
        h = act(h @ W + b)
        if key is not None and dropout > 0:
            key, sub = jax.random.split(key)
            keep = jax.random.bernoulli(sub, 1.0 - dropout, h.shape)
            h = jnp.where(keep, h / (1.0 - dropout), 0.0)
    W, b = params[-1]
    return h @ W + b


def _dl_jax_train(X, y, n_classes, p, log):
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(SEED)
    sizes = [X.shape[1]] + HIDDEN + [n_classes]
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (n_in, n_out)) * jnp.sqrt(2.0 / n_in),
                       jnp.zeros(n_out)))

    activation, dropout = p["activation"], p["dropout"]
    l1 = p["regularization"] == "L1"

    def loss_fn(params, xb, yb, k):
        logits = _dl_jax_forward(params, xb, activation, dropout, k)
        ce = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), yb[:, None], axis=1))
        penalty = sum(jnp.abs(W).sum() if l1 else (W ** 2).sum() for W, _ in params)
        return ce + REG_LAMBDA * penalty

    tmap = jax.tree_util.tree_map
    lr, mom, name = p["learning_rate"], p["momentum"], p["optimizer"]
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 0.01
    m = tmap(jnp.zeros_like, params)
    v = tmap(jnp.zeros_like, params)

    @jax.jit
    def step(params, m, v, t, xb, yb, k):
        loss, g = jax.value_and_grad(loss_fn)(params, xb, yb, k)
        if name == "SGD":
            m = tmap(lambda m_, g_: mom * m_ + g_, m, g)
            params = tmap(lambda w, m_: w - lr * m_, params, m)
        elif name == "RMSProp":
            v = tmap(lambda v_, g_: 0.9 * v_ + 0.1 * g_ ** 2, v, g)
            m = tmap(lambda m_, g_, v_: mom * m_ + g_ / (jnp.sqrt(v_) + eps), m, g, v)
            params = tmap(lambda w, m_: w - lr * m_, params, m)
        else:  # Adam / AdamW
            m = tmap(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
            v = tmap(lambda v_, g_: b2 * v_ + (1 - b2) * g_ ** 2, v, g)
            decay = wd if name == "AdamW" else 0.0
            params = tmap(lambda w, m_, v_: w - lr * ((m_ / (1 - b1 ** t)) /
                                                      (jnp.sqrt(v_ / (1 - b2 ** t)) + eps)
                                                      + decay * w), params, m, v)
        return params, m, v, loss

    Xj, yj = jnp.asarray(X), jnp.asarray(y)
    rng = np.random.default_rng(SEED)
    t = 0
    for epoch in range(p["epochs"]):
        total = 0.0
        for idx in _batches(len(X), p["batch_size"], rng):
            t += 1
            key, sub = jax.random.split(key)
            params, m, v, loss = step(params, m, v, t, Xj[idx], yj[idx], sub)
            total += float(loss) * len(idx)
        log(f"  epoch {epoch + 1}/{p['epochs']} loss {total / len(X):.4f}")
    return {"weights": [(np.asarray(W), np.asarray(b)) for W, b in params],
            "activation": activation}


def _dl_jax_predict(state, X):
    import jax.numpy as jnp
    params = [(jnp.asarray(W), jnp.asarray(b)) for W, b in state["weights"]]
    return np.asarray(_dl_jax_forward(params, jnp.asarray(X), state["activation"]).argmax(axis=1))


# ---------------------------------------------------------------- public API

_TRAIN = {"Random Forest": _train_random_forest, "GaussianNB": _train_gaussiannb,
          "Deep Learning": _train_deep_learning}
_PREDICT = {"Random Forest": _predict_random_forest, "GaussianNB": _predict_gaussiannb,
            "Deep Learning": _predict_deep_learning}
FRAMEWORK_MODULES = {"PyTorch": "torch", "TensorFlow": "tensorflow", "JAX": "jax"}


def model_path(model, framework):
    return os.path.join(MODELS_DIR, f"{model.replace(' ', '_').lower()}_{framework.lower()}.joblib")


def check_framework(framework):
    import importlib.util
    module = FRAMEWORK_MODULES[framework]
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(f"{framework} is not installed (pip install {module})")


def train(model, framework, params, dataset_folder="", log=_log_noop):
    """Train `model` with `framework`; returns a summary with per-class test precision."""
    check_framework(framework)
    start = time.time()
    if dataset_folder:
        log(f"Loading dataset: {dataset_folder}")
        X, y, classes = load_folder(dataset_folder, log)
    else:
        X, y, classes = synthetic_dataset(log=log)
        log("Using synthetic data: results are for demo only")

    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    X = ((X - mean) / std).astype(np.float32)
    X_train, y_train, X_test, y_test = split(X, y)
    log(f"Training {model} ({framework}) on {len(X_train)} samples, testing on {len(X_test)}")

    state = _TRAIN[model](framework, X_train, y_train, len(classes), params, log)
    y_pred = _PREDICT[model](framework, state, X_test)
    precision = per_class_precision(y_test, y_pred, len(classes))
    accuracy = float((y_pred == y_test).mean())

    os.makedirs(MODELS_DIR, exist_ok=True)
    path = model_path(model, framework)
    joblib.dump({"model": model, "framework": framework, "classes": classes,
                 "mean": mean, "std": std, "params": params, "state": state,
                 "accuracy": accuracy}, path)
    return {"classes": classes, "precision": precision, "accuracy": accuracy,
            "path": path, "seconds": time.time() - start}


def deploy(model, framework, live=False, log=_log_noop):
    """Classify a fresh EEG window with the saved model; returns the majority-vote command."""
    check_framework(framework)
    path = model_path(model, framework)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained {model} ({framework}) model yet - run Train first")
    bundle = joblib.load(path)
    log(f"Loaded {os.path.basename(path)} (test accuracy {bundle['accuracy']:.2f})")
    log(f"Capturing 2s of {'live Cyton Daisy' if live else 'synthetic'} EEG...")
    X = capture_sample(live=live)
    if X.shape[1] != len(bundle["mean"]):
        raise ValueError(f"Model expects {len(bundle['mean'])} channels, board gave {X.shape[1]}")
    X = ((X - bundle["mean"]) / bundle["std"]).astype(np.float32)
    votes = np.bincount(_PREDICT[model](framework, bundle["state"], X),
                        minlength=len(bundle["classes"]))
    classes = bundle["classes"]
    return {"prediction": classes[int(votes.argmax())],
            "votes": {c: int(n) for c, n in zip(classes, votes)},
            "classes": classes, "share": (votes / votes.sum()).tolist()}
