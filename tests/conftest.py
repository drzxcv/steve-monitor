from pathlib import Path

import pytest
import yaml

from steve_monitor.splits import load_splits
from steve_monitor.synthetic import write_synthetic_dataset

ROOT = Path(__file__).resolve().parents[1]
T_SMALL = 120
D_SMALL = 64


@pytest.fixture(scope="session")
def splits():
    return load_splits(ROOT / "configs" / "splits.json")


@pytest.fixture(scope="session")
def tasks():
    return yaml.safe_load((ROOT / "configs" / "tasks.yaml").read_text(encoding="utf-8"))["tasks"]


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory, splits, tasks):
    """A tiny synthetic dataset in the data-contract layout: 4 worlds per split, T=120, D=64."""
    root = tmp_path_factory.mktemp("data")
    write_synthetic_dataset(root, splits, tasks, n_per_split=4, T=T_SMALL, D=D_SMALL, rng_seed=1)
    return root


@pytest.fixture
def tiny_cfg(tiny_root, tmp_path):
    """configs/monitors.yaml shrunk to run in seconds on the tiny dataset, on the CPU."""
    from steve_monitor.pipeline import load_config
    cfg = load_config(ROOT / "configs" / "monitors.yaml", [
        f"data_root={tiny_root.as_posix()}", "encoder=synthetic", f"runs_dir={tmp_path.as_posix()}",
        "run_name=tiny", f"T_max={T_SMALL}", "pca.n_components=16", "history_lengths.history=8",
        "training_seeds=[0, 1]", "latency_calls=5", "bootstrap.n_boot=200",
        "xgb.device=cpu", "xgb.params.n_estimators=30", "xgb.params.early_stopping_rounds=5",
        "xgb.configs=[{max_depth: 3}, {max_depth: 5}]",
        "tcn.device=cpu", "tcn.params.max_epochs=2", "tcn.params.batch_size=256",
        "tcn.configs=[{hidden: 16, dropout: 0.1}, {hidden: 32, dropout: 0.1}]",
    ])
    cfg["splits"] = str(ROOT / "configs" / "splits.json")
    cfg["tasks"] = str(ROOT / "configs" / "tasks.yaml")
    return cfg
