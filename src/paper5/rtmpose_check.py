"""Paper 5 second-estimator check (docs/second_estimator_plan.md): decision fidelity with RTMPose-m 2D features.
Identical to the MediaPipe 2D pipeline of analyze_p6.py (same angles from image landmarks, same 24 features + duration,
same L2 logistic regression, same fixed leave-one-participant-out folds per exercise), only the landmark source changes.
Compared with the motion-capture reference classifier B2 from the primary out-of-fold predictions.
Output: results/paper5/rtmpose_check.csv"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper5"))
import analyze_p6 as A  # noqa: E402

RTM = ROOT / "results" / "paper5" / "rtmpose"
rng = np.random.default_rng(20261129)
seg = pd.read_csv(A.D / "raw" / "Segmentation.csv", sep=";")
seg = seg[seg.exercise_id.isin([1, 2, 3]) & (seg.mocap_erroneous == 0)]
oof = pd.read_csv(ROOT / "results" / "paper5" / "oof.csv")
rows = []
for (ex, vid), g in seg.groupby(["exercise_id", "video_id"]):
    for cam, fn in A.CAM.items():
        f = RTM / f"Ex{ex}" / f"{vid}-{fn}.npz"
        if not f.exists():
            continue
        z = np.load(f); img = z["img"][..., :2]
        s2 = A.angle_series(img, "mp")
        for _, r in g.iterrows():
            a, b = int(r.first_frame), min(int(r.last_frame) + 1, len(img))
            if b - a < 10:
                continue
            row = dict(ex=ex, video=vid, rep=int(r.repetition_number), cam=cam,
                       rtm_det=float(np.mean(~np.isnan(z["img"][a:b, 0, 0]))))
            row.update({f"rtm_{k}": v for k, v in A.feats(s2, a, b).items()})
            rows.append(row)
R = pd.DataFrame(rows)
d = oof.merge(R, on=["ex", "video", "rep", "cam"], how="inner")
reps = pd.read_csv(ROOT / "results" / "paper5" / "reps.csv")[["ex", "video", "rep", "cam", "duration", "valid"]]
d = d.merge(reps, on=["ex", "video", "rep", "cam"]); d = d[d.valid & (d.rtm_det >= 0.8)].reset_index(drop=True)
fr = [c for c in d if c.startswith("rtm_") and c != "rtm_det"]
d["RTM"] = np.nan
for ex in sorted(d.ex.unique()):
    e = d.ex == ex
    for p in sorted(d[e].person.unique()):
        tr, te = (e & (d.person != p)).values, (e & (d.person == p)).values
        cols = fr + ["duration"]
        Xtr = d.loc[tr, cols].fillna(d.loc[tr, cols].median()).values
        Xte = d.loc[te, cols].fillna(d.loc[tr, cols].median()).values
        d.loc[te, "RTM"] = A.lr().fit(Xtr, d.y.values[tr]).predict_proba(Xte)[:, 1]


def stats(dd, k):
    yh = (dd[k] >= 0.5).astype(int); rh = (dd.B2 >= 0.5).astype(int)
    return balanced_accuracy_score(dd.y, yh), cohen_kappa_score(rh, yh), float(np.mean(rh != yh))


keys = d[["ex", "person"]].drop_duplicates().values.tolist()
groups = {tuple(k): d[(d.ex == k[0]) & (d.person == k[1])] for k in keys}
out = []
for k in ("RTM", "B3_2d", "B3", "B2"):
    ba, ka, fl = stats(d, k)
    bs = np.array([stats(pd.concat([groups[tuple(keys[i])] for i in rng.integers(0, len(keys), len(keys))]), k)
                   for _ in range(2000)])
    out.append(dict(model=k, n=len(d), ba=ba, ba_lo=np.percentile(bs[:, 0], 2.5), ba_hi=np.percentile(bs[:, 0], 97.5),
                    kappa_vs_B2=ka, kappa_lo=np.nanpercentile(bs[:, 1], 2.5), kappa_hi=np.nanpercentile(bs[:, 1], 97.5),
                    flip_vs_B2=fl))
    for ex in (1, 2, 3):
        s = d[d.ex == ex]; b_, k_, f_ = stats(s, k)
        out.append(dict(model=f"{k}_Ex{ex}", n=len(s), ba=b_, kappa_vs_B2=k_, flip_vs_B2=f_))
O = pd.DataFrame(out); O.to_csv(ROOT / "results" / "paper5" / "rtmpose_check.csv", index=False)
print(O.round(3).to_string())
