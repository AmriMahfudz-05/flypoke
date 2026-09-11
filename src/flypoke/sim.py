"""Leaky integrate-and-fire simulation of the whole FlyWire brain.

Model and constants follow Shiu et al. 2024, "A Drosophila computational
brain model reveals sensorimotor processing", Nature 634:210-219
(https://github.com/philshiu/Drosophila_brain_model):

    dv/dt = (v_rest - v + g) / tau_m        (unless refractory)
    dg/dt = -g / tau_syn
    on presynaptic spike, after delay:  g += w_syn * sign * n_synapses
    v > v_th  ->  spike, v = v_reset, g = 0, refractory for t_refr

Stimulated neurons are driven by a Poisson process at ``rate`` Hz. In the
original model each Poisson event is large enough to guarantee a spike, so we
simply emit the Poisson spikes directly and let these neurons ignore their
own membrane dynamics and refractory period.

Integration uses exponential Euler with dt = 0.1 ms, treating g as constant
over one step. Only spiking neurons touch the sparse matrix, so a full
139k-neuron, 1 s trial runs in seconds on a laptop.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Network


@dataclass
class Params:
    dt: float = 0.1          # ms
    v_rest: float = -52.0    # mV
    v_reset: float = -52.0   # mV
    v_th: float = -45.0      # mV
    tau_m: float = 20.0      # ms  membrane time constant
    tau_syn: float = 5.0     # ms  synaptic time constant
    t_refr: float = 2.2      # ms  refractory period
    delay: float = 1.8       # ms  synaptic delay
    w_syn: float = 0.275     # mV  per synapse
    t_run: float = 1000.0    # ms  per trial


@dataclass
class Stimulus:
    """Neuron indices to drive with independent Poisson spike trains."""
    indices: np.ndarray
    rate: float              # Hz


@dataclass
class SpikeRecord:
    times: np.ndarray        # ms
    ids: np.ndarray          # neuron index
    trial: np.ndarray
    n_trials: int
    t_run: float

    def rates(self, n_neurons: int) -> np.ndarray:
        """Mean firing rate (Hz) per neuron across trials."""
        counts = np.bincount(self.ids, minlength=n_neurons)
        return counts / (self.n_trials * self.t_run / 1000.0)

    def rate_std(self, n_neurons: int) -> np.ndarray:
        per_trial = np.zeros((self.n_trials, n_neurons))
        for k in range(self.n_trials):
            per_trial[k] = np.bincount(self.ids[self.trial == k], minlength=n_neurons)
        return per_trial.std(axis=0) / (self.t_run / 1000.0)


def run_trial(
    net: Network,
    stimuli: list[Stimulus],
    params: Params = Params(),
    silence: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one trial; return (spike times in ms, neuron indices)."""
    rng = rng or np.random.default_rng()
    p = params
    N = net.n
    W = net.W
    if silence is not None and len(silence):
        W = W.tolil()
        W[silence, :] = 0
        W = W.tocsr()
    W = W * np.float32(p.w_syn)

    n_steps = int(round(p.t_run / p.dt))
    delay_steps = max(1, int(round(p.delay / p.dt)))
    refr_steps = int(round(p.t_refr / p.dt))
    decay_m = np.float32(np.exp(-p.dt / p.tau_m))
    decay_s = np.float32(np.exp(-p.dt / p.tau_syn))
    gain = np.float32(1.0 - decay_m)

    v = np.full(N, p.v_rest, dtype=np.float32)
    g = np.zeros(N, dtype=np.float32)
    refr_until = np.zeros(N, dtype=np.int64)

    stim_idx = np.concatenate([s.indices for s in stimuli]) if stimuli else np.empty(0, dtype=np.int64)
    stim_prob = np.concatenate([np.full(len(s.indices), s.rate * p.dt / 1000.0) for s in stimuli]) if stimuli else np.empty(0)
    is_stim = np.zeros(N, dtype=bool)
    is_stim[stim_idx] = True

    pending: deque[np.ndarray] = deque([np.empty(0, dtype=np.int64) for _ in range(delay_steps)])
    spike_t: list[np.ndarray] = []
    spike_i: list[np.ndarray] = []

    for step in range(n_steps):
        # deliver delayed spikes
        arriving = pending.popleft()
        if len(arriving):
            g += np.asarray(W[arriving].sum(axis=0)).ravel()

        # integrate (exponential Euler; g held constant within a step)
        active = refr_until <= step
        v = np.where(active, p.v_rest + (v - p.v_rest) * decay_m + g * gain, v)
        g *= decay_s

        # threshold crossings among non-stimulated neurons
        fired = (v > p.v_th) & active & ~is_stim
        spk = np.flatnonzero(fired)
        # Poisson-driven stimulated neurons (no refractory period, as in the original)
        if len(stim_idx):
            poisson = stim_idx[rng.random(len(stim_idx)) < stim_prob]
            spk = np.concatenate([spk, poisson])

        if len(spk):
            v[spk] = p.v_reset
            g[spk] = 0.0
            refr_until[spk] = step + refr_steps
            spike_t.append(np.full(len(spk), step * p.dt, dtype=np.float32))
            spike_i.append(spk)
        pending.append(spk)

    if spike_t:
        return np.concatenate(spike_t), np.concatenate(spike_i)
    return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)


def run(
    net: Network,
    stimuli: list[Stimulus],
    params: Params = Params(),
    n_trials: int = 5,
    silence: np.ndarray | None = None,
    seed: int | None = 0,
    progress=None,
) -> SpikeRecord:
    rng = np.random.default_rng(seed)
    ts, ids, trials = [], [], []
    for k in range(n_trials):
        t, i = run_trial(net, stimuli, params, silence=silence, rng=rng)
        ts.append(t); ids.append(i); trials.append(np.full(len(t), k))
        if progress:
            progress(k + 1, n_trials)
    return SpikeRecord(
        times=np.concatenate(ts), ids=np.concatenate(ids), trial=np.concatenate(trials),
        n_trials=n_trials, t_run=params.t_run,
    )


def rate_table(net: Network, rec: SpikeRecord, min_rate: float | None = None) -> pd.DataFrame:
    """Per-neuron firing rates joined with annotations, sorted by rate."""
    rates = rec.rates(net.n)
    std = rec.rate_std(net.n)
    df = net.neurons.copy()
    df["rate_hz"] = rates
    df["rate_std"] = std
    if min_rate is not None:
        df = df[df["rate_hz"] > min_rate]
    df = df.sort_values("rate_hz", ascending=False)
    return df
