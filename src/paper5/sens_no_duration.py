"""Paper 6 pre-registered sensitivity (plan v0.1/v0.2): duration-free feature sets for B2 (mocap) and B3 (MediaPipe)
logistic regressions, identical leave-one-person-out folds; reports balanced accuracy and kappa(B3 vs B2).
Output: results/paper5/sens_no_duration.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parent))
import analyze_p6 as A  # noqa: E402

d = pd.read_csv(A.OUT / "reps.csv"); d = d[d.valid].reset_index(drop=True)
fm = [c for c in d if c.startswith("mocap_")]; fp = [c for c in d if c.startswith("mp_")]
pred = {"B2": np.full(len(d), np.nan), "B3": np.full(len(d), np.nan)}
for ex in sorted(d.ex.unique()):
    e = d.ex == ex
    for p in sorted(d[e].person.unique()):
        tr, te = (e & (d.person != p)).values, (e & (d.person == p)).values
        for k, cols in (("B2", fm), ("B3", fp)):
            Xtr = d.loc[tr, cols].fillna(d.loc[tr, cols].median()).values
            Xte = d.loc[te, cols].fillna(d.loc[tr, cols].median()).values
            pred[k][te] = A.lr().fit(Xtr, d.y.values[tr]).predict_proba(Xte)[:, 1]
yh = {k: (v >= 0.5).astype(int) for k, v in pred.items()}
rows = [dict(analysis="duration-free", model=k, ba=balanced_accuracy_score(d.y, yh[k])) for k in yh]
rows.append(dict(analysis="duration-free", model="B3 vs B2", kappa=cohen_kappa_score(yh["B2"], yh["B3"]),
                 flip=float(np.mean(yh["B2"] != yh["B3"]))))
R = pd.DataFrame(rows); R.to_csv(A.OUT / "sens_no_duration.csv", index=False); print(R.round(3).to_string())
