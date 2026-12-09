"""Paper 5, exploratory (post hoc, labelled as such): where do decision flips occur?
(1) Flip rate of the MediaPipe world LR (B3) vs the motion-capture reference LR (B2) as a function of the reference's
    distance from its decision threshold |p_ref - 0.5| (quartiles), with participant-bootstrap CIs.
(2) Flip rate per participant and exercise (range across the 9 participants).
(3) Spearman correlation between |p_ref - 0.5| and flipping (point-biserial-like), participant bootstrap.
Valid units only, same out-of-fold predictions as the primary analysis. Output: results/paper5/flip_mechanism.csv"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "paper5"
oof = pd.read_csv(RES / "oof.csv").merge(pd.read_csv(RES / "reps.csv")[["ex", "video", "rep", "cam", "valid"]],
                                          on=["ex", "video", "rep", "cam"])
d = oof[oof.valid].copy()
d["flip"] = ((d.B2 >= 0.5) != (d.B3 >= 0.5)).astype(int)
d["margin"] = (d.B2 - 0.5).abs()
d["q"] = pd.qcut(d.margin, 4, labels=["Q1 (closest to 0.5)", "Q2", "Q3", "Q4 (most confident)"])
d["unit_person"] = d.ex.astype(str) + "_" + d.person.astype(str)
rng = np.random.default_rng(20261129)
people = d.unit_person.unique(); groups = {p: d[d.unit_person == p] for p in people}
boot_q, boot_rho = [], []
for _ in range(10000):
    dd = pd.concat([groups[p] for p in rng.choice(people, len(people))])
    boot_q.append(dd.groupby("q", observed=False).flip.mean().values)
    boot_rho.append(spearmanr(dd.margin, dd.flip).statistic)
boot_q = np.array(boot_q)
rows = []
for i, (q, g) in enumerate(d.groupby("q", observed=False)):
    rows.append(dict(level="margin quartile", group=str(q), n=len(g), margin_range=f"{g.margin.min():.2f}-{g.margin.max():.2f}",
                     flip=g.flip.mean(), lo=np.nanpercentile(boot_q[:, i], 2.5), hi=np.nanpercentile(boot_q[:, i], 97.5)))
rho = spearmanr(d.margin, d.flip).statistic
rows.append(dict(level="spearman margin vs flip", group="all", n=len(d), flip=rho,
                 lo=np.nanpercentile(boot_rho, 2.5), hi=np.nanpercentile(boot_rho, 97.5)))
pp = d.groupby(["ex", "person"]).flip.mean()
for ex, g in pp.groupby(level=0):
    rows.append(dict(level="per-participant flip rate", group=f"Ex{ex}", n=len(g), flip=g.median(), lo=g.min(), hi=g.max()))
R = pd.DataFrame(rows); R.to_csv(RES / "flip_mechanism.csv", index=False)
print(R.round(3).to_string())
print("overall flip rate:", round(d.flip.mean(), 3), "units:", len(d))
