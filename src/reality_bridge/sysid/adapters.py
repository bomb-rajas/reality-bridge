"""Load logged joint data from a LeRobot v3 parquet dataset (pandas + pyarrow only)."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd


def load_lerobot_joint_log(root, joint: int, episodes=None):
    """Return [(t, q_cmd, q_meas), ...], one tuple per episode, in ascending episode_index order.

    `joint` is the column index (0-5) into `action` (commanded) and `observation.state` (measured).
    Stored values are ASSUMED to be degrees and converted to rad by pi/180. Unconfirmed: the data looks like
    LeRobot's normalized [-100, 100] range (see README 'Real data'). The conversion sets the absolute scale of
    fitted Kp/Kd/frictionloss/bias. Errors reported by scripts/real_sysid.py are converted back, so they stay in stored units.
    `t` is seconds from the episode's first frame.
    `episodes` optionally restricts to a set of episode_index values.
    """
    files = sorted(pathlib.Path(root).glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data/chunk-*/file-*.parquet under {root}")
    cols = ["action", "observation.state", "episode_index", "timestamp"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    if episodes is not None:
        df = df[df["episode_index"].isin(list(episodes))]
    out = []
    for _, g in df.sort_values(["episode_index", "timestamp"]).groupby("episode_index"):
        q_cmd = np.stack(g["action"].to_numpy())[:, joint].astype(float)
        q_meas = np.stack(g["observation.state"].to_numpy())[:, joint].astype(float)
        ts = g["timestamp"].to_numpy(dtype=float)
        out.append((ts - ts[0], np.deg2rad(q_cmd), np.deg2rad(q_meas)))
    return out
