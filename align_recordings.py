"""Optional strict join for tables already aligned to the same UTC second."""
import pandas as pd

KEY = ["session_id", "time"]


def align_seconds(physical, network, packet_summary):
    """Each table must have exactly one row per matched session and second.

    This is a new alignment option. It cannot recover lost timestamp precision.
    It refuses ambiguous matches or implicit row loss.
    """
    merged = None
    for kind, table in zip(("physical", "network", "packets"), (physical, network, packet_summary)):
        table = table.copy()
        if not set(KEY).issubset(table) or table.empty or table[KEY].isna().any().any():
            raise ValueError(f"{kind} needs nonempty session_id and time.")
        times = pd.to_datetime(table["time"], errors="raise")
        if not isinstance(times.dtype, pd.DatetimeTZDtype):
            raise ValueError(f"Confirm the time zone of {kind} before converting to UTC.")
        if not times.eq(times.dt.floor("s")).all():
            raise ValueError(f"Aggregate {kind} to whole seconds first.")
        table["time"] = times.dt.tz_convert("UTC")
        if table.duplicated(KEY).any():
            raise ValueError(f"Repeated session and timestamp in {kind}. Review the aggregation.")
        if merged is None:
            merged = table
            continue
        if set(merged).intersection(table).difference(KEY):
            raise ValueError("Resolve overlapping column names before merging.")
        merged = merged.merge(table, on=KEY, how="outer", validate="one_to_one", indicator=True)
        missing = int(merged["_merge"].ne("both").sum())
        if missing:
            raise ValueError(f"{missing} unmatched keys while adding {kind}. Review recording coverage.")
        merged = merged.drop(columns="_merge")
    return merged.sort_values(KEY).reset_index(drop=True)
