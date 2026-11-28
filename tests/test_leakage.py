"""No future leakage: changing anything after step t never changes a monitor's prediction at t."""
import copy

import numpy as np
import pytest

from steve_monitor.data import FeatureProjector, build_windows, load_split, window_trial
from steve_monitor.models import make_monitor

TASKS = ("logs", "dirt")
T_MAX = 120


@pytest.fixture(scope="module")
def fitted(tiny_root, splits):
    train = load_split(tiny_root, "synthetic", "train", splits, TASKS)
    val = load_split(tiny_root, "synthetic", "val", splits, TASKS)
    proj = FeatureProjector.fit(train, n_components=16)
    out = {"proj": proj, "val": val}
    for H in (1, 8):
        tr, va = (build_windows(x, proj, H, T_MAX, TASKS) for x in (train, val))
        out[("xgb", H)] = make_monitor("xgb", {"n_estimators": 40, "max_depth": 4, "early_stopping_rounds": 10,
                                               "device": "cpu"}, seed=0)
        out[("tcn", H)] = make_monitor("tcn", {"hidden": 16, "max_epochs": 2, "device": "cpu"}, seed=0)
        out[("xgb", H)].fit(tr, va)
        out[("tcn", H)].fit(tr, va)
    return out


@pytest.mark.parametrize("kind", ["xgb", "tcn"])
@pytest.mark.parametrize("H", [1, 8])
def test_future_changes_do_not_move_past_predictions(fitted, kind, H):
    monitor, proj = fitted[(kind, H)], fitted["proj"]
    trial = fitted["val"][0]
    t0 = trial.T // 2

    changed = copy.deepcopy(trial)
    rng = np.random.default_rng(0)
    changed.features[t0 + 1:] = (rng.standard_normal(changed.features[t0 + 1:].shape) * 5).astype(np.float16)
    changed.actions[t0 + 1:] = rng.standard_normal(changed.actions[t0 + 1:].shape) * 5
    changed.label[t0 + 1:] = 1 - changed.label[t0 + 1:]

    p_before = monitor.predict_proba(window_trial(trial, proj.transform(trial.features), H, T_MAX, TASKS))
    p_after = monitor.predict_proba(window_trial(changed, proj.transform(changed.features), H, T_MAX, TASKS))
    np.testing.assert_array_equal(p_before[:t0 + 1], p_after[:t0 + 1])
    assert not np.allclose(p_before[t0 + 1:], p_after[t0 + 1:])   # the change was big enough to matter later


def test_cnn_layers_are_causal_inside_the_window():
    """Perturbing the last step of a window leaves the conv activations at earlier steps unchanged."""
    import torch
    from steve_monitor.models.tcn import CausalConvNet, auto_kernel_size

    torch.manual_seed(0)
    net = CausalConvNet(5, hidden=8, kernel_size=auto_kernel_size(16), dropout=0.0).eval()
    x = torch.randn(2, 16, 5)
    y = x.clone()
    y[:, -1] += 10.0

    def trunk(inp):
        h = inp.transpose(1, 2)
        for conv, pad in zip(net.convs, net.pads):
            h = torch.relu(conv(torch.nn.functional.pad(h, (pad, 0))))
        return h

    with torch.no_grad():
        assert torch.equal(trunk(x)[:, :, :-1], trunk(y)[:, :, :-1])
    assert 1 + (auto_kernel_size(16) - 1) * 7 >= 16 and 1 + (auto_kernel_size(32) - 1) * 7 >= 32
