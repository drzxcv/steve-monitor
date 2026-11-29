"""train() + evaluate() on a tiny synthetic dataset, through the same code the scripts call."""
import json

import numpy as np
import pytest

from steve_monitor.data import FeatureProjector, load_split
from steve_monitor.pipeline import evaluate, train


def test_train_and_evaluate_end_to_end(tiny_cfg, splits, capsys):
    out = train(tiny_cfg, log=lambda _: None)
    selection = json.loads((out / "selection.json").read_text())
    for kind in ("xgb", "tcn"):
        for variant in ("latest", "history"):
            entry = selection[kind][variant]
            assert len(entry["candidates"]) == 2 and set(entry["seeds"]) == {"0", "1"}
            assert all(0 < s["threshold"] < 1 for s in entry["seeds"].values())

    # PCA in the run was fit on train worlds only
    train_trials = load_split(tiny_cfg["data_root"], "synthetic", "train", splits, ["logs", "dirt"])
    reference = FeatureProjector.fit(train_trials, 16, tiny_cfg["pca"]["max_fit_frames"])
    saved = FeatureProjector.load(out / "projector.pkl")
    assert np.allclose(saved.pca.components_, reference.pca.components_)

    results = evaluate(tiny_cfg, split="test")
    printed = capsys.readouterr().out
    for label in ("time-only", "XGB latest", "XGB history", "CNN latest", "CNN history", "Paired macro-F1",
                  "Stopping replay"):
        assert label in printed
    rows = results["rows"]
    assert list(rows) == ["time", "xgb_latest", "xgb_history", "tcn_latest", "tcn_history"]
    assert rows["xgb_latest"]["H"] == 1 and rows["tcn_history"]["H"] == 8
    for row in rows.values():
        assert 0 <= row["macro_f1_mean"] <= 1
        lo, hi = row["macro_f1_ci"]
        assert lo <= hi
    assert results["n_worlds"] == 4 and results["bootstrap"]["n_boot"] == 200
    assert -1 <= results["paired_cnn_minus_xgb_history"]["diff"] <= 1
    assert set(results["paired"]) == {"cnn_minus_xgb_history", "xgb_history_minus_latest",
                                      "cnn_history_minus_latest", "xgb_history_minus_time", "cnn_history_minus_time"}
    assert results["paired"]["cnn_minus_xgb_history"] == results["paired_cnn_minus_xgb_history"]

    with pytest.raises(SystemExit, match="evaluated once"):
        evaluate(tiny_cfg, split="test", log=lambda _: None)


def test_config_limits_are_enforced(tiny_cfg):
    tiny_cfg["xgb"]["configs"] = [{"max_depth": d} for d in range(2, 6)]   # 4 configs x 2 lengths = 8 > 6
    with pytest.raises(ValueError, match="allows 6"):
        train(tiny_cfg, log=lambda _: None)
