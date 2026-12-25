"""Compare detection rules across recordings without fitting on the evaluation rows."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             average_precision_score)
from sklearn.pipeline import make_pipeline

import wdt


def trailing_features(data, window=10):
    """Summarise the current and previous observations in each input recording.

    The caller must verify acquisition order. A row count is not a duration.
    Group names are used only for resets. Measurements come from wdt.split.
    """
    if window < 2 or not isinstance(window, int):
        raise ValueError("Use an integer window of at least two observations.")
    if set(data.X) - set(wdt.ALLOWED):
        raise ValueError("Unexpected field in measurements.")
    parts = []
    for _, frame in data.X.groupby(data.group, sort=False):
        features = {}
        for c in ("tcp_pkt_no", "arp_pkt_no", "icmp_pkt_no", "n_pkt_src", "n_pkt_dst",
                  "size", "payload_size", "syn_flag_no", "rst_flag_no", "fin_flag_no"):
            if c in frame:
                r = frame[c].rolling(window, min_periods=1)
                features[c + "_mean"] = r.mean()
                features[c + "_peak"] = r.max()
                features[c + "_range"] = r.max() - r.min()
        if "proto" in frame:
            for name in ("Modbus", "ICMP", "ARP", "TCP"):
                series = frame["proto"].eq(name).astype(float)
                features["rate_" + name] = series.rolling(window, min_periods=1).mean()
        for kind in ("tank_", "pump_", "valv_", "flow_sensor_"):
            cols = [c for c in wdt.SENSORS if c.startswith(kind) and c in frame]
            if cols:
                energy = frame[cols].diff().abs().sum(axis=1)
                features[kind + "change"] = energy
                features[kind + "change_mean"] = energy.rolling(window, min_periods=1).mean()
                features[kind + "change_peak"] = energy.rolling(window, min_periods=1).max()
        parts.append(pd.DataFrame(features, index=frame.index))
    result = pd.concat(parts).reindex(data.X.index)
    if result.empty:
        raise ValueError("No measurements supported by the window example.")
    return result


def designs(data):
    full = data.X
    if set(full) - set(wdt.ALLOWED):
        raise ValueError("Unexpected field in measurements.")
    without_ports = full.drop(columns=["sport", "dport"], errors="ignore")
    rolling = trailing_features(data)
    return {"row": full, "no_ports": without_ports,
            "window": pd.concat([without_ports, rolling], axis=1),
            "changes": rolling}


def estimate(name):
    if name == "Forest":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=wdt.SEED)
    if name == "Logistic":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    raise ValueError(name)


def threshold_for_balance(y, scores):
    """Maximise sensitivity + specificity. Resolve ties with the highest finite threshold."""
    if np.unique(y).size != 2 or not np.isfinite(scores).all():
        raise ValueError("Need both validation classes and finite scores.")
    fp, tp, t = roc_curve(y, scores, drop_intermediate=False)
    valid = np.isfinite(t)
    return float(t[valid][np.argmax((tp - fp)[valid])])


def metrics(y, p, cut):
    tn, fp, fn, tp = (int(z) for z in confusion_matrix(y, p >= cut, labels=[0, 1]).ravel())
    has_both = (tp + fn) > 0 and (tn + fp) > 0
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return dict(accuracy=(tp + tn) / len(y), balanced_acc=(recall + specificity) / 2,
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
                auroc=roc_auc_score(y, p) if has_both else np.nan,
                average_precision=average_precision_score(y, p) if has_both else np.nan,
                tp=tp, fp=fp, tn=tn, fn=fn)


@dataclass
class Fitted:
    name: str
    view: str
    model: object
    threshold: float
    validation: dict

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


def fit_candidate(X, y, train, valid, name, view):
    if not set(train).isdisjoint(valid):
        raise ValueError("Training and validation overlap.")
    model = make_pipeline(wdt.prepare(X.iloc[train]), estimate(name))
    model.fit(X.iloc[train], y.iloc[train])
    p = model.predict_proba(X.iloc[valid])[:, 1]
    cut = threshold_for_balance(y.iloc[valid], p)
    return Fitted(name, view, model, cut, metrics(y.iloc[valid], p, cut))

# This exploratory shortlist was chosen using training and validation measurements.
CANDIDATES = (("Forest", "row"), ("Forest", "window"),
              ("Logistic", "no_ports"), ("Logistic", "changes"))


def comparisons(data, include_stack=False, epochs=10):
    """Fit the declared shortlist. Report every method, regardless of its test result."""
    for a, b in ((data.train, data.valid), (data.train, data.test), (data.valid, data.test)):
        if not set(data.group.iloc[a]).isdisjoint(data.group.iloc[b]):
            raise ValueError("Recording overlap between partitions.")
    views = designs(data)
    fitted = [fit_candidate(views[v], data.y, data.train, data.valid, n, v) for n, v in CANDIDATES]
    runs = {}
    for m in fitted:
        table = views[m.view]
        if m.view == "row" and m.name == "Forest":
            runs["Forest / fixed 0.5"] = (m.score, table, 0.5)
        runs[m.name + " / " + m.view] = (m.score, table, m.threshold)
    if include_stack:
        model = wdt.train(data, method="stack", epochs=epochs)
        val_p = model.score(data.X.iloc[data.valid])
        runs["Stack / F1"] = (model.score, data.X, model.threshold)
        runs["Stack / balanced"] = (model.score, data.X, threshold_for_balance(data.y.iloc[data.valid], val_p))

    # Each model and cutoff above is frozen before applying it to test rows.
    scores = {k: (score(table.iloc[data.test]), cut) for k, (score, table, cut) in runs.items()}
    scores["Always normal"] = (np.zeros(len(data.test)), 0.5)
    y_test = data.y.iloc[data.test]
    return pd.DataFrame.from_dict(
        {k: dict(cutoff=cut, **metrics(y_test, p, cut)) for k, (p, cut) in scores.items()},
        orient="index")


def rotations(data):
    """Rotate four mixed recordings through test and validation. Normal stays in training."""
    mixed = [g for g in wdt.GROUPS if g != "Normal"]
    if set(data.group) != set(wdt.GROUPS):
        raise ValueError("The rotation needs all five recording groups.")
    for name in mixed:
        if data.y[data.group == name].nunique() != 2:
            raise ValueError(f"Both classes are required in {name}.")
    for test in mixed:
        for valid in mixed:
            if test == valid:
                continue
            keep = ~data.group.isin([test, valid])
            yield test, valid, wdt.Split(data.X, data.y, data.group, np.flatnonzero(keep),
                                         np.flatnonzero(data.group == valid),
                                         np.flatnonzero(data.group == test))


def sensitivity(data, include_stack=False, epochs=10):
    """Twelve comparisons on four test blocks. Results across splits are dependent."""
    frames = []
    for test, valid, split in rotations(data):
        print(f"Testing {test}, validating on {valid}", flush=True)
        out = comparisons(split, include_stack=include_stack, epochs=epochs)
        frames.append(out.rename_axis("method").reset_index().assign(test=test, validation=valid))
    return pd.concat(frames, ignore_index=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Folder of locally prepared CSVs. Omit for synthetic demo.")
    parser.add_argument("--infer-blocks", action="store_true", help="Explore the original minute-resolution file.")
    parser.add_argument("--stack", action="store_true", help="Include the neural stack. Needs full dependencies.")
    parser.add_argument("--rotate", action="store_true", help="Check all 12 test/validation assignments.")
    opts = parser.parse_args()
    if opts.data:
        frame = wdt.read_local(opts.data, infer_blocks=opts.infer_blocks)
        print("Local exploratory evaluation. Verify recording IDs, alignment and acquisition order.")
    else:
        if opts.infer_blocks:
            parser.error("--infer-blocks requires --data")
        frame = wdt.example_data()
        print("Synthetic demonstration only. These numbers do not measure WDT performance.")
    data = wdt.split(frame)
    opts_model = dict(include_stack=opts.stack, epochs=10 if opts.data else 2)
    if opts.rotate:
        results = sensitivity(data, **opts_model)
        print(results.round(5).to_string(index=False))
        print("Unweighted averages across dependent assignments")
        cols = ["accuracy", "balanced_acc", "precision", "recall", "f1", "auroc", "average_precision"]
        print(results.groupby("method")[cols].mean().round(5).to_string())
    else:
        print("Train on Attack1, Attack2 and Normal. Validate on Attack3. Test on Attack4.")
        results = comparisons(data, **opts_model)
        print(results.round(5).to_string())


if __name__ == "__main__":
    main()
