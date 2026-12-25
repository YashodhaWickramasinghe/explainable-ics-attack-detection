"""Trace row origins in the original evaluation. Never use this split to train a model."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from wdt import ORIGINAL, targets


def audit(path):
    from imblearn.combine import SMOTEENN
    frame = pd.read_csv(path)
    if frame.shape[1] != len(ORIGINAL):
        raise ValueError("Use the original 75-column project CSV in its original column order.")
    frame.columns = ORIGINAL
    frame = frame.drop_duplicates().reset_index(drop=True)
    y = targets(frame).to_numpy()
    times = pd.to_datetime(frame.time, errors="raise")
    print("Distinct timestamps", times.nunique())
    print("Positive observations after removing duplicates", int(y.sum()))
    print("Historical split diagnostic only. No classifiers are trained.")
    for key in frame:
        if frame[key].isna().any():
            replacement = (frame[key].mode()[0] if frame[key].dtype == object
                           else frame[key].mean())
            frame[key] = frame[key].fillna(replacement)
    for key in ["time", "time_1"]:
        stamp = pd.to_datetime(frame[key], errors="raise")
        for part in ("year", "month", "day", "hour", "minute", "second"):
            frame[key + "_" + part] = getattr(stamp.dt, part)
    frame = frame.drop(columns=["time", "time_1", "physical_label", "network_label"])
    for key in ["mac_s", "mac_d", "ip_s", "ip_d"]:
        frame[key] = LabelEncoder().fit_transform(frame[key].astype(str))
    frame = pd.get_dummies(frame, columns=["proto", "modbus_fn"])
    for key in frame.select_dtypes(include="bool"):
        frame[key] = frame[key].astype(int)
    # Intentionally reproduce the original error for counting only. Keep both
    # numeric labels in the historical sampler and split after resampling.
    X = StandardScaler().fit_transform(frame)
    sampler = SMOTEENN(random_state=42)
    _, resampled = sampler.fit_resample(X, y)
    # SMOTE appends synthetic rows after all original rows. ENN records the
    # positions that it retained from this longer, intermediate array.
    source = sampler.enn_.sample_indices_
    train, test = train_test_split(np.arange(len(source)), test_size=0.30, random_state=42)
    is_generated = source[test] >= len(y)
    real_train = source[train][source[train] < len(y)]
    real_test = source[test][~is_generated]
    shared_times = set(times.iloc[real_train]) & set(times.iloc[real_test])
    print("Original, resampled and test rows", len(y), len(source), len(test))
    print("Synthetic rows in test", int(is_generated.sum()))
    print("Synthetic positives among all test positives",
          int(resampled[test][is_generated].sum()), "of", int(resampled[test].sum()))
    print("Timestamps shared by recorded training and test rows", len(shared_times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Original combined project CSV")
    audit(parser.parse_args().csv)
