"""flypoke command line: poke neurons in the FlyWire brain and see what fires."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import data as D
from . import sim as S

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)
console = Console(width=max(Console().width, 150))


def _net(min_syn: int) -> D.Network:
    with console.status("loading network (first run builds and caches the matrix)..."):
        return D.build_network(min_syn=min_syn)


def _print_rates(df: pd.DataFrame, top: int, title: str) -> None:
    t = Table(title=title, show_lines=False)
    for c in ["rate_hz", "root_id", "super_class", "cell_class", "cell_sub_class", "cell_type", "side", "top_nt"]:
        t.add_column(c, justify="right" if c == "rate_hz" else "left", no_wrap=True)
    for _, r in df.head(top).iterrows():
        t.add_row(f"{r.rate_hz:6.1f}", str(r.root_id), *[str(r[c]) if pd.notna(r[c]) else "" for c in
                  ["super_class", "cell_class", "cell_sub_class", "cell_type", "side", "top_nt"]])
    console.print(t)


def _summarise(df: pd.DataFrame, by: str) -> None:
    g = df.groupby(by, dropna=False).agg(n=("rate_hz", "size"), mean_hz=("rate_hz", "mean"), max_hz=("rate_hz", "max"))
    g = g.sort_values("n", ascending=False)
    t = Table(title=f"active neurons by {by}")
    t.add_column(by); t.add_column("n", justify="right"); t.add_column("mean Hz", justify="right"); t.add_column("max Hz", justify="right")
    for k, r in g.iterrows():
        t.add_row(str(k), str(int(r.n)), f"{r.mean_hz:.1f}", f"{r.max_hz:.1f}")
    console.print(t)


@app.command()
def download():
    """Fetch the FlyWire v783 annotation and connection tables into ./data."""
    D.ensure_data()
    console.print(f"data ready in {D.DATA_DIR.resolve()}")


@app.command()
def info(min_syn: int = typer.Option(5, help="drop connections with fewer synapses")):
    """Basic statistics of the loaded network."""
    net = _net(min_syn)
    W = net.W
    exc = W.data[W.data > 0].sum(); inh = -W.data[W.data < 0].sum()
    console.print(f"neurons: {net.n:,}")
    console.print(f"connections (>= {min_syn} syn): {W.nnz:,}")
    console.print(f"synapses in those connections: {int(exc + inh):,}  (excitatory {int(exc):,}, inhibitory {int(inh):,})")
    console.print(net.neurons["super_class"].value_counts().to_string())


@app.command()
def find(query: str = typer.Argument(..., help="substring matched against class/type columns (case-insensitive)"),
         min_syn: int = 5):
    """Search annotations to discover selector values."""
    net = _net(min_syn)
    n = net.neurons
    cols = ["super_class", "cell_class", "cell_sub_class", "cell_type", "hemibrain_type"]
    mask = np.zeros(net.n, dtype=bool)
    for c in cols:
        mask |= n[c].astype("string").str.contains(query, case=False, regex=False).fillna(False).to_numpy()
    hit = n[mask]
    console.print(f"{len(hit):,} neurons match {query!r}")
    console.print(hit.groupby(cols[1:4] + ["side"], dropna=False).size().sort_values(ascending=False).head(40).to_string())


@app.command()
def poke(
    stim: str = typer.Option(..., help="selector, e.g. 'cell_sub_class=sugar/water,side=left' or 'root_id=1,2,3'"),
    rate: float = typer.Option(150.0, help="Poisson drive of stimulated neurons (Hz)"),
    stim2: Optional[str] = typer.Option(None, help="second stimulated population"),
    rate2: float = typer.Option(150.0),
    silence: Optional[str] = typer.Option(None, help="selector for neurons whose outputs are cut"),
    trials: int = typer.Option(5),
    t_run: float = typer.Option(1000.0, help="trial duration (ms)"),
    top: int = typer.Option(30, help="rows to print"),
    min_rate: float = typer.Option(1.0, help="only report neurons above this rate (Hz)"),
    min_syn: int = typer.Option(5),
    seed: int = typer.Option(0),
    out: Optional[Path] = typer.Option(None, help="write full rate table as CSV"),
    watch: Optional[str] = typer.Option(None, help="selector for neurons to always report, e.g. the MN9 motor neuron"),
):
    """Stimulate a set of neurons and report who fires."""
    net = _net(min_syn)
    stimuli = [S.Stimulus(net.select(stim), rate)]
    console.print(escape(f"stimulating {len(stimuli[0].indices)} neurons [{stim}] at {rate:g} Hz"))
    if stim2:
        stimuli.append(S.Stimulus(net.select(stim2), rate2))
        console.print(escape(f"stimulating {len(stimuli[1].indices)} neurons [{stim2}] at {rate2:g} Hz"))
    sil = net.select(silence) if silence else None
    if sil is not None:
        console.print(escape(f"silencing {len(sil)} neurons [{silence}]"))

    params = S.Params(t_run=t_run)
    with console.status("simulating...") as st:
        rec = S.run(net, stimuli, params, n_trials=trials, silence=sil, seed=seed,
                    progress=lambda k, n: st.update(f"simulating trial {k}/{n}..."))
    df = S.rate_table(net, rec)
    stim_set = set(np.concatenate([s.indices for s in stimuli]))
    df["stimulated"] = df.index.isin(stim_set)
    active = df[(df.rate_hz > min_rate) & ~df.stimulated]

    console.print(f"{len(active):,} non-stimulated neurons fire above {min_rate:g} Hz "
                  f"({int(rec.ids.size / trials):,} spikes per trial)")
    _print_rates(active, top, "most active downstream neurons")
    _summarise(active, "super_class")
    if watch:
        w = df.loc[net.select(watch)]
        _print_rates(w.sort_values("rate_hz", ascending=False), len(w), escape(f"watched neurons [{watch}]"))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index_label="index")
        console.print(f"wrote {out}")


@app.command()
def feeding(trials: int = 5, rate: float = 150.0, min_syn: int = 5, seed: int = 0):
    """Replicate the sugar -> proboscis motor neuron result of Shiu et al. 2024.

    Drives sugar-sensing gustatory neurons, then bitter neurons, then both,
    and reports the firing rate of the ingestion motor neurons (MN9 and kin).
    """
    net = _net(min_syn)
    sugar = net.select("cell_sub_class=sugar|water")
    bitter = net.select("cell_sub_class=bitter")
    mn = net.select("cell_sub_class=ingestion_motor_neuron")
    mn9 = net.index_of([720575940660219265, 720575940618238523])  # MN9 right/left (CB0701)
    conds = {
        "sugar": [S.Stimulus(sugar, rate)],
        "bitter": [S.Stimulus(bitter, rate)],
        "sugar + bitter": [S.Stimulus(sugar, rate), S.Stimulus(bitter, rate)],
    }
    t = Table(title=f"ingestion motor neuron firing (Hz, mean over {trials} trials)")
    t.add_column("condition"); t.add_column("MN9 (R)", justify="right"); t.add_column("MN9 (L)", justify="right")
    t.add_column("all ingestion MNs, mean", justify="right"); t.add_column("active neurons > 1 Hz", justify="right")
    for name, stimuli in conds.items():
        with console.status(f"{name}...") as st:
            rec = S.run(net, stimuli, S.Params(), n_trials=trials, seed=seed,
                        progress=lambda k, n: st.update(f"{name}: trial {k}/{n}"))
        r = rec.rates(net.n)
        stim_idx = np.concatenate([s.indices for s in stimuli])
        n_active = int(((r > 1.0)).sum() - len(stim_idx))
        t.add_row(name, f"{r[mn9[0]]:.1f}", f"{r[mn9[1]]:.1f}", f"{r[mn].mean():.1f}", f"{n_active:,}")
        console.print(f"[dim]{name}: MN9 R={r[mn9[0]]:.1f} Hz, L={r[mn9[1]]:.1f} Hz[/dim]")
    console.print(t)


if __name__ == "__main__":
    app()
