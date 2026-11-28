import json
import shutil

import pytest

from steve_monitor.data import FeatureProjector, load_split

TASKS = ["logs", "dirt"]


def test_no_world_in_two_splits(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(splits[a]) & set(splits[b]), f"{a} and {b} share worlds"


def test_loaded_trials_come_from_their_split_only(tiny_root, splits):
    seen = {}
    for split in ("train", "val", "test"):
        trials = load_split(tiny_root, "synthetic", split, splits, TASKS)
        assert trials and all(t.seed in splits[split] and t.split == split for t in trials)
        seen[split] = {t.seed for t in trials}
        # both tasks of a world are in the same split
        assert {t.seed for t in trials if t.task == "logs"} == {t.seed for t in trials if t.task == "dirt"}
    assert not (seen["train"] & seen["val"]) and not (seen["train"] & seen["test"]) and not (seen["val"] & seen["test"])


def test_meta_split_disagreeing_with_splits_json_is_rejected(tiny_root, splits, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(tiny_root, root)
    seed = splits["val"][0]
    meta_path = root / "trials" / "logs" / str(seed) / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["split"] = "train"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="splits.json"):
        load_split(root, "synthetic", "val", splits, TASKS)


def test_pca_refuses_non_train_trials(tiny_root, splits):
    val = load_split(tiny_root, "synthetic", "val", splits, TASKS)
    with pytest.raises(ValueError, match="train worlds only"):
        FeatureProjector.fit(val, n_components=8)

