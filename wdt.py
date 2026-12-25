"""Shared routines for the WDT notebooks. All inputs stay local."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, precision_recall_curve)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

SEED = 42
SENSORS = [f"{stem}_{i}" for stem, n in (
    ("tank", 8), ("pump", 6), ("flow_sensor", 4), ("valv", 22)
) for i in range(1, n + 1)]
NETWORK = """mac_s mac_d ip_s ip_d sport dport proto flags size modbus_fn n_pkt_src
n_pkt_dst modbus_response icmp_pkt_no arp_pkt_no tcp_pkt_no mb_request_no mb_response_no
pkt_size payload_size fc1_pkt_no fc3_pkt_no fc5_pkt_no fc6_pkt_no fin_flag_no
syn_flag_no rst_flag_no psh_flag_no ack_flag_no""".split()
ORIGINAL = (["time"] + SENSORS + ["physical_label_n", "physical_label", "time_1"]
            + NETWORK + ["network_label_n", "network_label"])
# Avoid session identifiers, wall clocks, endpoint IDs, labels and file metadata.
ALLOWED = SENSORS + NETWORK[4:]
CATEGORIES = {"proto", "modbus_fn", "flags"}
GROUPS = ["Attack1", "Attack2", "Normal", "Attack3", "Attack4"]


def example_data():
    """Five artificial recordings for testing software, with no source rows."""
    rng = np.random.default_rng(SEED)
    chunks = []
    for i, name in enumerate(GROUPS):
        n = 72
        event = np.zeros(n, dtype=int)
        if name != "Normal":
            event[12:22] = 1
            event[42:53] = 1
        flow = rng.normal(12, 2, n) - 3 * event
        flow[3] = np.nan
        chunks.append(pd.DataFrame({
            "time": pd.date_range(f"2024-01-0{i+1}", periods=n, freq="s"),
            "session_id": name, "tank_1": rng.normal(40, 4, n) + 3 * event,
            "tank_2": rng.normal(34, 3, n), "flow_sensor_1": flow,
            "pump_1": rng.integers(0, 2, n), "valv_1": rng.integers(0, 2, n),
            "proto": rng.choice(["TCP", "Modbus"], n), "size": rng.integers(60, 101, n),
            "tcp_pkt_no": rng.poisson(4 + 3 * event), "arp_pkt_no": rng.poisson(1, n),
            "pkt_size": rng.normal(70, 7, n) + 6 * event,
            "physical_label_n": event * (np.arange(n) < 30),
            "network_label_n": event * (np.arange(n) >= 30)}))
    return pd.concat(chunks, ignore_index=True)


def recording_blocks(f):
    """Provisional grouping for the observed five time ranges only."""
    t = pd.to_datetime(f["time"], errors="raise")
    if t.isna().any() or "time_1" not in f or not t.eq(pd.to_datetime(f["time_1"], errors="raise")).all():
        raise ValueError("Time columns do not match. Supply verified recording IDs.")
    # The separation uses time only. Never derive the target from a recording name.
    ranges = [
        ("Attack1", "2021-04-09 18:23:00", "2021-04-09 18:31:00"),
        ("Attack2", "2021-04-19 15:37:00", "2021-04-19 15:44:00"),
        ("Attack3", "2021-04-09 19:42:00", "2021-04-09 19:48:00"),
        ("Attack4", "2022-02-21 14:45:00", "2022-02-21 14:52:00"),
        ("Normal",  "2021-04-09 11:30:00", "2021-04-09 11:38:00")]
    ids = pd.Series(index=f.index, dtype="object")
    for name, start, end in ranges:
        ids.loc[t.between(pd.Timestamp(start), pd.Timestamp(end))] = name
    if ids.isna().any() or set(ids) != set(GROUPS):
        raise ValueError("Time ranges differ from this project. Supply verified session_id values.")
    print("Exploratory run using five inferred time blocks. Verify the original recordings.")
    return ids


def read_local(folder="data", positional=False, infer_blocks=False):
    """Use an explicit session_id or the five merged source files."""
    folder = Path(folder)
    def load(path):
        f = pd.read_csv(path, low_memory=False, na_values=["N/A"])
        f.columns = f.columns.str.strip().str.lower()
        # Pandas disambiguates the repeated Time header as Time.1.
        legacy = [("label_n" if c.endswith("_label_n") else "label" if c.endswith("_label")
                   else "time.1" if c == "time_1" else c) for c in ORIGINAL]
        if [c for c in f.columns if c != "session_id"] == legacy:
            # Preserve a verified session ID even if it was inserted in the
            # middle of a file that still has the old duplicate headers.
            names = iter(ORIGINAL)
            f.columns = [c if c == "session_id" else next(names) for c in f.columns]
        if positional:
            sid = f.pop("session_id") if "session_id" in f else None
            if len(f.columns) != len(ORIGINAL):
                raise ValueError("Expected 75 columns apart from session_id.")
            f.columns = ORIGINAL
            if sid is not None:
                f["session_id"] = sid
        if not f.columns.is_unique:
            raise ValueError(f"Ambiguous headers in {path.name}.")
        return f

    combined = [p for p in (folder/"CyberPhysical.csv", folder/"CyberPhysical (1).csv") if p.is_file()]
    if len(combined) > 1:
        raise ValueError("Keep a single combined file in the data directory.")
    if combined:
        f = load(combined[0])
        if "session_id" not in f and infer_blocks:
            f["session_id"] = recording_blocks(f)
        if "session_id" not in f:
            raise ValueError("Recover session_id from the original recording before combining files.")
        return f
    parts = []
    for name in GROUPS:
        f = load(folder / (name + ".csv"))
        if "session_id" in f and not f["session_id"].eq(name).all():
            raise ValueError(f"Session IDs disagree with the filename {name}.csv.")
        if parts and set(f.columns) - {"session_id"} != set(parts[0].columns) - {"session_id"}:
            raise ValueError("Every recording must have the same fields.")
        parts.append(f.assign(session_id=name))
    return pd.concat(parts, ignore_index=True)


def targets(frame):
    """0 means normal. 1 includes faults and other labelled events."""
    labels = []
    for stream in ("physical", "network"):
        col = stream + "_label_n"
        code = pd.to_numeric(frame[col], errors="raise")
        if not code.isin([0, 1]).all():
            raise ValueError(f"Check {col}. Require binary 0/1 and no missing values.")
        name = stream + "_label"
        if name in frame:
            desc = frame[name].astype("string").str.strip().str.lower()
            if desc.isna().any() or desc.eq("").any() or (desc.eq("normal") != code.eq(0)).any():
                raise ValueError(f"Check the correspondence of {name} to {col} before using this dataset.")
        labels.append(code.astype(bool))
    return (labels[0] | labels[1]).astype(int)


def features(frame, columns=None):
    fields = [c for c in ALLOWED if c in frame] if columns is None else list(columns)
    if set(fields) - set(ALLOWED) or not set(fields) & set(SENSORS) or not set(fields) & set(NETWORK):
        raise ValueError("Supply approved physical and network measurement fields only.")
    X = frame.loc[:, fields].copy()
    for c in fields:
        if c in CATEGORIES:
            X[c] = X[c].map(lambda a: str(a).strip() if pd.notna(a) else np.nan).astype(object)
        else:
            X[c] = pd.to_numeric(X[c], errors="raise").astype(float)
            if np.isinf(X[c]).any():
                raise ValueError(f"Non-finite value in {c}.")
    return X


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series
    group: pd.Series
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def split(raw):
    f = raw.drop_duplicates().reset_index(drop=True)
    group = f.session_id.astype("string").str.strip()
    if group.isna().any() or set(group) != set(GROUPS):
        raise ValueError("Expect session_id values Attack1, Attack2, Attack3, Attack4 and Normal.")
    y, X = targets(f), features(f)
    if y[group == "Normal"].any():
        raise ValueError("Positive observations in the Normal recording. Check mapping.")
    if "time" in f:
        key = pd.util.hash_pandas_object(f[["time", *X.columns]], index=False)
        if (group.groupby(key).nunique() > 1).any():
            raise ValueError("Identical timestamp and measurements span recordings. Check duplicates.")
    folds = [np.flatnonzero(group.isin(ids)) for ids in (GROUPS[:3], GROUPS[3:4], GROUPS[4:])]
    for ix in folds:
        if y.iloc[ix].nunique() != 2:
            raise ValueError("This example requires both classes in each partition. Review the protocol.")
    return Split(X, y, group, *folds)


def prepare(X):
    numeric = [c for c in X if c not in CATEGORIES]
    categoric = [c for c in X if c in CATEGORIES]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categoric)
    ], verbose_feature_names_out=False)


def neural(a, b, kind, epochs):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    L = tf.keras.layers
    if kind == "cnn":
        layers = [L.Input((a.shape[1], 1)), L.Conv1D(32, 3, activation="relu", padding="same"),
                  L.MaxPooling1D(2, padding="same"), L.Dropout(0.2),
                  L.Conv1D(64, 3, activation="relu", padding="same"),
                  L.MaxPooling1D(2, padding="same"), L.Flatten(), L.Dense(100, activation="relu")]
        a = a[:, :, None]
    else:
        layers = [L.Input((a.shape[1],)), L.Dense(64, activation="relu"),
                  L.Dropout(0.2), L.Dense(32, activation="relu")]
    model = tf.keras.Sequential(layers + [L.Dropout(0.2), L.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    weights = compute_sample_weight("balanced", b).astype("float32")
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        order = rng.permutation(len(b))
        for k in range(0, len(b), 32):
            ix = order[k:k+32]
            model.train_on_batch(a[ix], b[ix], sample_weight=weights[ix])
    return model


def fit_models(X, y, names, epochs):
    """All preprocessing and supervised selection live inside this training call."""
    if y.nunique() != 2:
        raise ValueError("A training fold lacks a class. Check session selection.")
    prep = prepare(X)
    a = prep.fit_transform(X).astype("float32")
    b = y.to_numpy()
    select = None
    if len(names) == 1 and names[0] in ("ann", "knn", "nb") and a.shape[1] > 20:
        select = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED),
                     n_features_to_select=20, step=0.1).fit(a, b)
        a = select.transform(a)
    models = {}
    for name in names:
        if name in ("cnn", "ann"):
            models[name] = neural(a, b, name, epochs)
        else:
            model = {"rf": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED),
                     "svm": SVC(kernel="rbf", class_weight="balanced"),
                     "gb": GradientBoostingClassifier(random_state=SEED),
                     "knn": KNeighborsClassifier(n_neighbors=5), "nb": GaussianNB()}[name]
            if name == "gb":
                model.fit(a, b, sample_weight=compute_sample_weight("balanced", b))
            else:
                model.fit(a, b)
            models[name] = model
    return prep, select, models


def scores(bundle, a):
    _, selection, models = bundle
    if selection is not None:
        a = selection.transform(a)
    cols = []
    for name, m in models.items():
        if name == "cnn":
            p = m(a[:, :, None], training=False).numpy().ravel()
        elif name == "ann":
            p = m(a, training=False).numpy().ravel()
        elif name == "svm":
            p = m.decision_function(a)
        else:
            p = m.predict_proba(a)[:, 1]
        cols.append(p)
    return np.column_stack(cols)


@dataclass
class Detector:
    base: tuple
    meta: object = None
    threshold: float = 0.5

    def transform(self, frame):
        prep = self.base[0]
        return prep.transform(features(frame, prep.feature_names_in_)).astype("float32")

    def score_transformed(self, a):
        p = scores(self.base, a)
        if self.meta is None:
            return p[:, 0]
        return self.meta.predict_proba(np.column_stack([a, p]))[:, 1]

    def score(self, frame):
        return self.score_transformed(self.transform(frame))

    def alerts(self, measurements):
        p = self.score(measurements)
        return pd.DataFrame({"score": p, "alert": p >= self.threshold}, index=measurements.index)


def train(d, method="stack", epochs=10):
    X, y, groups = d.X.iloc[d.train], d.y.iloc[d.train], d.group.iloc[d.train]
    if method == "stack":
        from xgboost import XGBClassifier
        names = ("cnn", "svm", "rf")
        oof = np.full((len(y), len(names)), np.nan)
        used = np.zeros(len(y), dtype=int)
        for fit, out in LeaveOneGroupOut().split(X, y, groups):
            assert set(groups.iloc[fit]).isdisjoint(groups.iloc[out])
            fold = fit_models(X.iloc[fit], y.iloc[fit], names, epochs)
            a = fold[0].transform(X.iloc[out]).astype("float32")
            oof[out] = scores(fold, a)
            used[out] += 1
        if not (np.isfinite(oof).all() and (used == 1).all()):
            raise ValueError("Each training row needs one out-of-fold prediction.")
        base = fit_models(X, y, names, epochs)
        design = np.column_stack([base[0].transform(X).astype("float32"), oof])
        meta = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.08,
                             n_jobs=2, random_state=SEED, eval_metric="logloss")
        detector = Detector(base, meta.fit(design, y.to_numpy()))
    else:
        detector = Detector(fit_models(X, y, (method,), epochs))
    # Choose the threshold on the validation recording only.
    prob = detector.score(d.X.iloc[d.valid])
    p, r, thresholds = precision_recall_curve(d.y.iloc[d.valid], prob)
    f1 = 2*p[:-1]*r[:-1] / np.maximum(p[:-1]+r[:-1], 1e-12)
    detector.threshold = float(thresholds[np.argmax(f1)])
    return detector


def evaluate(d, detector):
    out = detector.alerts(d.X.iloc[d.test])
    y, yhat = d.y.iloc[d.test], out.alert.astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return pd.Series(dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                          recall=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
                          auroc=roc_auc_score(y, out.score), false_alarm_rate=fp/(fp+tn),
                          tp=tp, fp=fp, tn=tn, fn=fn))


def explain(d, detector, position=0):
    """LIME explanation for one held-out observation, in transformed coordinates."""
    from lime.lime_tabular import LimeTabularExplainer
    reference = detector.transform(d.X.iloc[d.train])
    fields = detector.base[0].get_feature_names_out().tolist()
    cats = [i for i, name in enumerate(fields) if any(name.startswith(c+"_") for c in CATEGORIES)]
    local = LimeTabularExplainer(reference, feature_names=fields, categorical_features=cats,
                               class_names=["Normal", "Event"], random_state=SEED)
    def predict(a):
        p = detector.score_transformed(a.astype("float32"))
        return np.column_stack([1-p, p])
    row = detector.transform(d.X.iloc[[d.test[position]]])[0]
    exp = local.explain_instance(row, predict, num_features=min(12, len(fields)), num_samples=600)
    return pd.DataFrame(exp.as_list(), columns=["Condition", "Local weight"])
