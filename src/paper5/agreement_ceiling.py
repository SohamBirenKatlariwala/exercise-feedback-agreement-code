"""Paper 5 post hoc control (added 5 Dec 2026, logged in docs/analysis_plan_paper5.md): is the low decision agreement
between the video (B3) and motion-capture (B2) classifiers larger than the disagreement expected between two
equally plausible motion-capture classifiers? Identical leave-one-person-out folds and logistic-regression set-up.
  C1 learner swap   : mocap random forest (500 trees) vs mocap logistic regression (B2)
  C2 resampling     : 50 paired replicates; in every fold each model is fitted on a participant-bootstrap resample of
                      the training persons. kappa(mocap_a, mocap_b) = reference self-agreement; kappa(mocap_a, video_b)
                      = cross-modality agreement under the same resampling. Paired difference summarised over replicates.
  C3 cross-camera   : B3 verdicts from the two cameras for the same repetition.
Participant-cluster bootstrap (2,000) for C1 and C3. Output: results/paper5/agreement_ceiling.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parent))
import analyze_p6 as A  # noqa: E402

rng = np.random.default_rng(20261205)
d = pd.read_csv(A.OUT / "reps.csv"); d = d[d.valid].reset_index(drop=True)
fm = [c for c in d if c.startswith("mocap_")] + ["duration"]; fp = [c for c in d if c.startswith("mp_")] + ["duration"]
y = d.y.values
oof = pd.read_csv(A.OUT / "oof.csv")
assert len(oof) == len(d)
b2 = (oof["B2"].values >= 0.5).astype(int); b3 = (oof["B3"].values >= 0.5).astype(int)


def fit_pred(tr_idx, te, cols, model=None):
    Xtr = d.loc[tr_idx, cols]; med = Xtr.median()
    m = model if model is not None else A.lr()
    return m.fit(Xtr.fillna(med).values, y[tr_idx]).predict_proba(d.loc[te, cols].fillna(med).values)[:, 1]


folds = []
for ex in sorted(d.ex.unique()):
    e = (d.ex == ex).values
    for p in sorted(d[e].person.unique()):
        folds.append((ex, p, e & (d.person != p).values, e & (d.person == p).values))

# C1: learner swap within motion capture
rf = np.full(len(d), np.nan)
for ex, p, tr, te in folds:
    rf[te] = fit_pred(np.where(tr)[0], te, fm, RandomForestClassifier(500, class_weight="balanced", random_state=0))
rfh = (rf >= 0.5).astype(int)

# C3: cross-camera pairs for B3
key = ["ex", "person", "rep"]
w = d[key + ["cam"]].assign(b3=b3, b2=b2).pivot_table(index=key, columns="cam", values="b3").dropna()

# cluster bootstrap helper
clusters = d.groupby(["ex", "person"]).indices
ck = list(clusters)


def boot_kappa(a, b, idx_fn, n=2000):
    out = []
    for _ in range(n):
        pick = [ck[i] for i in rng.integers(0, len(ck), len(ck))]
        ii = idx_fn(pick)
        if len(np.unique(a[ii])) > 1 or len(np.unique(b[ii])) > 1:
            out.append(cohen_kappa_score(a[ii], b[ii]))
    return np.percentile(out, [2.5, 97.5])


rows = []
lo, hi = boot_kappa(b2, b3, lambda pick: np.concatenate([clusters[k] for k in pick]))
rows.append(dict(control="observed B3 vs B2", kappa=cohen_kappa_score(b2, b3), lo=lo, hi=hi, flip=np.mean(b2 != b3), n=len(d)))
lo, hi = boot_kappa(b2, rfh, lambda pick: np.concatenate([clusters[k] for k in pick]))
rows.append(dict(control="C1 mocap RF vs mocap LR", kappa=cohen_kappa_score(b2, rfh), lo=lo, hi=hi,
                 flip=np.mean(b2 != rfh), n=len(d), ba_rf=A.balanced_accuracy_score(y, rfh)))
wi = w.reset_index()
wc = {k: np.where((wi.ex == k[0]) & (wi.person == k[1]))[0] for k in ck}
a17, a18 = wi["c17"].values.astype(int), wi["c18"].values.astype(int)
lo, hi = boot_kappa(a17, a18, lambda pick: np.concatenate([wc[k] for k in pick]))
rows.append(dict(control="C3 B3 camera 17 vs camera 18", kappa=cohen_kappa_score(a17, a18), lo=lo, hi=hi,
                 flip=np.mean(a17 != a18), n=len(wi)))

# C2: paired participant-resampling replicates
kmm, kmv = [], []
for r in range(50):
    pa, pb, pv = (np.full(len(d), np.nan) for _ in range(3))
    for ex, p, tr, te in folds:
        persons = np.array(sorted(d.loc[tr, "person"].unique()))
        def resample():
            pick = rng.choice(persons, len(persons), replace=True)
            return np.concatenate([np.where(tr & (d.person == q).values)[0] for q in pick])
        ia, ib = resample(), resample()
        pa[te] = fit_pred(ia, te, fm); pb[te] = fit_pred(ib, te, fm); pv[te] = fit_pred(ib, te, fp)
    ha, hb, hv = ((x >= 0.5).astype(int) for x in (pa, pb, pv))
    kmm.append(cohen_kappa_score(ha, hb)); kmv.append(cohen_kappa_score(ha, hv))
kmm, kmv = np.array(kmm), np.array(kmv); diff = kmm - kmv
rows.append(dict(control="C2 mocap vs mocap (resampled training persons)", kappa=kmm.mean(),
                 lo=np.percentile(kmm, 2.5), hi=np.percentile(kmm, 97.5), n=len(d)))
rows.append(dict(control="C2 mocap vs video (same resampling)", kappa=kmv.mean(),
                 lo=np.percentile(kmv, 2.5), hi=np.percentile(kmv, 97.5), n=len(d)))
rows.append(dict(control="C2 difference (mocap-mocap minus mocap-video)", kappa=diff.mean(),
                 lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), n=len(d), frac_pos=np.mean(diff > 0)))
R = pd.DataFrame(rows); R.to_csv(A.OUT / "agreement_ceiling.csv", index=False)
print(R.round(3).to_string())
