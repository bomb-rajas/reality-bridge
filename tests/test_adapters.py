import pathlib

import numpy as np
import pandas as pd
import pytest

from reality_bridge.sysid.adapters import load_lerobot_joint_log

REAL = pathlib.Path(__file__).resolve().parents[1] / "data" / "svla_so101_pickplace"


def _write_tiny(root):
    rows = []
    for ep, n in [(1, 3), (0, 2)]:  # written out of order on purpose
        for i in range(n):
            a = [float(ep * 10 + i + j) for j in range(6)]
            rows.append({"action": a, "observation.state": [x + 0.5 for x in a],
                         "episode_index": ep, "timestamp": np.float32(i / 30.0)})
    f = root / "data" / "chunk-000" / "file-000.parquet"
    f.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(f)


def test_tiny_parquet_per_episode_and_units(tmp_path):
    _write_tiny(tmp_path)
    out = load_lerobot_joint_log(tmp_path, joint=2)
    assert [len(t) for t, _, _ in out] == [2, 3]  # ascending episode_index: ep 0 first
    t, qc, qm = out[1]
    assert np.allclose(t, [0.0, 1 / 30, 2 / 30])
    assert np.allclose(qc, np.deg2rad([12.0, 13.0, 14.0]))
    assert np.allclose(qm - qc, np.deg2rad(0.5))


def test_episode_filter_and_missing_root(tmp_path):
    _write_tiny(tmp_path)
    out = load_lerobot_joint_log(tmp_path, joint=0, episodes=[1])
    assert len(out) == 1 and len(out[0][0]) == 3
    with pytest.raises(FileNotFoundError):
        load_lerobot_joint_log(tmp_path / "missing", joint=0)


@pytest.mark.skipif(not REAL.exists(), reason="real dataset not downloaded (data/ is gitignored)")
def test_real_dataset_shape():
    out = load_lerobot_joint_log(REAL, joint=1)
    assert len(out) == 50
    assert sum(len(t) for t, _, _ in out) == 11939
    t = out[0][0]
    assert np.allclose(np.diff(t), 1 / 30, atol=1e-4)
