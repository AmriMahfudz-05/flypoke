"""Bangun aset otak 3D untuk flyview: data/brain_volume.bin (format FVB1).

- Shell: posisi soma asli (pos_z adalah indeks section FAFB -> x40 nm).
- Volume: aproksimasi posisi sinapsis = midpoint soma pre/post ditarik ke
  pusat (sinapsis berada di neuropil, di dalam shell soma). Bobot sampling
  = jumlah sinapsis; warna aktivitas nanti dari neuron presinaptik.

Jalankan dari ~/flypoke:  uv run python make_brain_volume.py
"""
import struct
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
N_VOL = 70_000

df = pd.read_csv(DATA / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
                 usecols=["root_id", "pos_x", "pos_y", "pos_z"], engine="pyarrow")
df = df.sort_values("root_id").reset_index(drop=True)
p = df[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float64, copy=True)
p[:, 2] *= 40.0  # indeks section -> nm
p -= np.median(p, axis=0)
p /= np.ptp(p, axis=0).max() / 2.0
print("shell span (normalized):", np.ptp(p, axis=0))

con = pd.read_feather(DATA / "proofread_connections_783.feather",
                      columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
con = con.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False, as_index=False)["syn_count"].sum()
con = con[con["syn_count"] >= 5]
idx = pd.Index(df["root_id"])
pre = idx.get_indexer(con["pre_pt_root_id"].to_numpy())
post = idx.get_indexer(con["post_pt_root_id"].to_numpy())
keep = (pre >= 0) & (post >= 0)
pre, post = pre[keep], post[keep]
w = con["syn_count"].to_numpy()[keep].astype(np.float64)
print("connections:", len(pre))

mid = (p[pre] + p[post]) / 2.0 * 0.55  # tarik ke pusat neuropil
rng = np.random.default_rng(11)
sel = rng.choice(len(pre), size=N_VOL, replace=False, p=w / w.sum())
vol = mid[sel].astype(np.float32)
vol_pre = pre[sel].astype(np.uint32)
shell = p.astype(np.float32)

out = DATA / "brain_volume.bin"
with open(out, "wb") as f:
    f.write(b"FVB1")
    f.write(struct.pack("<II", len(shell), len(vol)))
    f.write(shell.tobytes())
    f.write(vol.tobytes())
    f.write(vol_pre.tobytes())
print(f"saved {out} ({out.stat().st_size/1e6:.1f} MB): shell {len(shell)}, volume {len(vol)}")
