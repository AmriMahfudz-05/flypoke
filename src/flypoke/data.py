"""Download FlyWire v783 data and build a signed sparse connectivity matrix.

Sources
-------
* Neuron annotations: Schlegel et al. 2024 supplemental file 1, hosted on the
  flyconnectome/flywire_annotations GitHub repository.
* Connections: ``proofread_connections_783.feather`` from Zenodo record
  10676866 (Dorkenwald et al. 2024). One row per (pre, post, neuropil).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA_DIR = Path(os.environ.get("FLYPOKE_DATA", "data"))

ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)
CONNECTIONS_URL = (
    "https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content"
)
ANNOTATIONS_FILE = "Supplemental_file1_neuron_annotations.tsv"
CONNECTIONS_FILE = "proofread_connections_783.feather"

# Sign convention follows Shiu et al. 2024 (Nature): GABA and glutamate are
# inhibitory in the fly central brain, everything else is excitatory.
NT_SIGN = {
    "acetylcholine": 1.0,
    "dopamine": 1.0,
    "serotonin": 1.0,
    "octopamine": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
}

ANNOTATION_COLUMNS = [
    "root_id", "flow", "super_class", "cell_class", "cell_sub_class", "cell_type",
    "hemibrain_type", "top_nt", "top_nt_conf", "side", "nerve", "ito_lee_hemilineage",
]


def _download(url: str, dest: Path) -> None:
    import urllib.request

    from rich.progress import Progress

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh, Progress() as prog:
        total = int(resp.headers.get("Content-Length") or 0) or None
        task = prog.add_task(f"downloading {dest.name}", total=total)
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            prog.update(task, advance=len(chunk))
    tmp.rename(dest)


def ensure_data(data_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """Download the annotation table and connection table if missing."""
    ann = data_dir / ANNOTATIONS_FILE
    con = data_dir / CONNECTIONS_FILE
    if not ann.exists():
        _download(ANNOTATIONS_URL, ann)
    if not con.exists():
        _download(CONNECTIONS_URL, con)
    return ann, con


def load_neurons(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Annotation table, one row per proofread neuron, sorted by root_id.

    The positional index (0..N-1) is the neuron index used in the matrix.
    """
    ann, _ = ensure_data(data_dir)
    df = pd.read_csv(ann, sep="\t", usecols=ANNOTATION_COLUMNS, dtype={"root_id": np.int64},
                     low_memory=False)
    df = df.sort_values("root_id").reset_index(drop=True)
    return df


@dataclass
class Network:
    neurons: pd.DataFrame          # annotation rows; positional index == neuron index
    W: sp.csr_matrix               # rows = presynaptic, cols = postsynaptic, signed synapse counts
    min_syn: int

    @property
    def n(self) -> int:
        return len(self.neurons)

    def index_of(self, root_ids) -> np.ndarray:
        pos = pd.Index(self.neurons["root_id"]).get_indexer(np.asarray(root_ids, dtype=np.int64))
        missing = np.asarray(root_ids)[pos < 0]
        if len(missing):
            raise KeyError(f"root ids not in v783 proofread set: {missing[:5].tolist()}")
        return pos

    def select(self, selector: str) -> np.ndarray:
        """Select neuron indices by ``col=value,col2=v1|v2`` (AND of ORs).

        ``root_id=1,2,3`` is treated specially as a list of root ids.
        """
        if selector.startswith("root_id="):
            ids = [int(x) for x in selector[len("root_id="):].split(",") if x]
            return self.index_of(ids)
        mask = np.ones(self.n, dtype=bool)
        for clause in selector.split(","):
            if not clause.strip():
                continue
            if "=" not in clause:
                raise ValueError(f"bad selector clause {clause!r}; expected col=value")
            col, val = clause.split("=", 1)
            col = col.strip()
            if col not in self.neurons.columns:
                raise ValueError(f"unknown column {col!r}; choose from {list(self.neurons.columns)}")
            vals = {v.strip() for v in val.split("|")}
            mask &= self.neurons[col].astype("string").isin(vals).fillna(False).to_numpy()
        return np.flatnonzero(mask)


def build_network(min_syn: int = 5, data_dir: Path = DATA_DIR, use_cache: bool = True) -> Network:
    """Aggregate the per-neuropil connection table into a signed N x N matrix.

    Weights are synapse counts (summed over neuropils), signed by the
    presynaptic neuron's predicted neurotransmitter. Connections with fewer
    than ``min_syn`` synapses are dropped, as in Shiu et al. 2024.
    """
    neurons = load_neurons(data_dir)
    cache = data_dir / "cache" / f"W_min{min_syn}.npz"
    if use_cache and cache.exists():
        W = sp.load_npz(cache).tocsr()
        return Network(neurons, W, min_syn)

    _, con = ensure_data(data_dir)
    df = pd.read_feather(con, columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
    df = df.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False, as_index=False)["syn_count"].sum()
    df = df[df["syn_count"] >= min_syn]

    idx = pd.Index(neurons["root_id"])
    pre = idx.get_indexer(df["pre_pt_root_id"].to_numpy())
    post = idx.get_indexer(df["post_pt_root_id"].to_numpy())
    keep = (pre >= 0) & (post >= 0)
    pre, post = pre[keep], post[keep]
    count = df["syn_count"].to_numpy()[keep].astype(np.float32)

    sign = neurons["top_nt"].map(NT_SIGN).fillna(1.0).to_numpy(dtype=np.float32)
    W = sp.csr_matrix((count * sign[pre], (pre, post)), shape=(len(neurons), len(neurons)), dtype=np.float32)
    W.sum_duplicates()
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        sp.save_npz(cache, W)
    return Network(neurons, W, min_syn)
