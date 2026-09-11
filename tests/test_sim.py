"""Smoke tests on a synthetic random network (no FlyWire data needed)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from flypoke import sim as S
from flypoke.data import Network


def make_net(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    neurons = pd.DataFrame({
        "root_id": np.arange(n), "super_class": "central", "cell_class": "c",
        "cell_sub_class": ["a" if i % 2 else "b" for i in range(n)], "cell_type": "t",
        "side": "left", "top_nt": "acetylcholine",
    })
    W = sp.random(n, n, density=20 / n, format="csr", random_state=seed, dtype=np.float32)
    W.data = np.round(W.data * 30 + 5) * np.where(rng.random(W.nnz) < 0.3, -1, 1)
    return Network(neurons, W.astype(np.float32), min_syn=5)


def test_stimulated_neurons_fire_at_requested_rate():
    net = make_net()
    rec = S.run(net, [S.Stimulus(np.arange(100), 100.0)], S.Params(t_run=500), n_trials=4, seed=0)
    r = rec.rates(net.n)
    assert abs(r[:100].mean() - 100.0) < 10
    assert (r[100:] > 0).any(), "activity should propagate downstream"


def test_no_stimulus_is_silent():
    net = make_net()
    rec = S.run(net, [], S.Params(t_run=100), n_trials=1)
    assert rec.ids.size == 0


def test_silence_removes_outputs():
    net = make_net()
    stim = np.arange(50)
    base = S.run(net, [S.Stimulus(stim, 150.0)], S.Params(t_run=300), n_trials=2, seed=0).rates(net.n)
    cut = S.run(net, [S.Stimulus(stim, 150.0)], S.Params(t_run=300), n_trials=2, seed=0,
                silence=np.arange(net.n)).rates(net.n)
    assert base[50:].sum() > 0
    assert cut[50:].sum() == 0


def test_selector():
    net = make_net(100)
    assert len(net.select("cell_sub_class=a")) == 50
    assert len(net.select("cell_sub_class=a|b,side=left")) == 100
    assert net.select("root_id=3,7").tolist() == [3, 7]
