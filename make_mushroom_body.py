"""Ekstraksi subset mushroom body (KC/MBON/DAN/PPL1) + dua jalur asosiasi
KC->MBON untuk plastisitas three-factor di flyview. Output: data/mushroom_body.npz.

  grp 0: kc_food   -> mbon_app (reward-gated, appetitive / belajar makan)
  grp 1: kc_threat -> mbon_av  (punishment-gated, aversive / belajar ancaman)

Jalankan dari ~/flypoke:  uv run python make_mushroom_body.py
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = "data"
df = pd.read_csv(f"{DATA}/Supplemental_file1_neuron_annotations.tsv", sep="\t", engine="pyarrow")
df = df.sort_values("root_id").reset_index(drop=True)
cc = df["cell_class"].astype("string").fillna("")
ct = df["cell_type"].astype("string").fillna("")

kc = np.flatnonzero(cc == "Kenyon_Cell")
mbon = np.flatnonzero(cc == "MBON")
dan = np.flatnonzero(cc == "DAN")
dan_ct = ct.iloc[dan]
pam = dan[dan_ct.str.startswith("PAM").to_numpy()]      # reward
ppl1 = dan[dan_ct.str.contains("PPL1", case=False, na=False).to_numpy()]  # punishment

rng = np.random.default_rng(11)
kc_food = np.sort(rng.choice(kc, size=300, replace=False))
kc_threat = np.sort(rng.choice(np.setdiff1d(kc, kc_food), size=300, replace=False))
mbon_sorted = np.sort(mbon)
mbon_app = mbon_sorted[::2]
mbon_av = mbon_sorted[1::2]
app_set = set(mbon_app.tolist())
av_set = set(mbon_av.tolist())

W = sp.load_npz(f"{DATA}/cache/W_min5.npz").tocsr()

w_idx, pre, post, grp = [], [], [], []
for k in kc_food:
    for si in range(W.indptr[k], W.indptr[k + 1]):
        m = W.indices[si]
        if m in app_set:
            w_idx.append(si); pre.append(k); post.append(m); grp.append(0)
for k in kc_threat:
    for si in range(W.indptr[k], W.indptr[k + 1]):
        m = W.indices[si]
        if m in av_set:
            w_idx.append(si); pre.append(k); post.append(m); grp.append(1)

np.savez_compressed(
    f"{DATA}/mushroom_body.npz",
    kc_food=kc_food.astype(np.int64),
    kc_threat=kc_threat.astype(np.int64),
    mbon_app=mbon_app.astype(np.int64),
    mbon_av=mbon_av.astype(np.int64),
    pam=pam.astype(np.int64),
    ppl1=ppl1.astype(np.int64),
    syn_widx=np.array(w_idx, dtype=np.int64),
    syn_pre=np.array(pre, dtype=np.int64),
    syn_post=np.array(post, dtype=np.int64),
    syn_grp=np.array(grp, dtype=np.int64),
)
print(f"KC={len(kc)} MBON={len(mbon)} (app {len(mbon_app)}/av {len(mbon_av)}) "
      f"PAM={len(pam)} PPL1={len(ppl1)}")
print(f"kc_food={len(kc_food)} kc_threat={len(kc_threat)} "
      f"sinapsis plastis={len(w_idx)} (app {grp.count(0)}/av {grp.count(1)})")
print(f"saved {DATA}/mushroom_body.npz")
