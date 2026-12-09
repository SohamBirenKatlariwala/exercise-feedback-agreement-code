"""Paper 6: decision fidelity of MediaPipe vs motion-capture features for upper-limb exercise correctness
(REHAB24-6 Ex1-3). Implements docs/analysis_plan_paper5.md v0.2-v0.3.
Models: B0 majority, B1 duration-only LR, B2 mocap LR (reference), B3 MediaPipe-world LR, B3-2D MediaPipe-2D LR,
P1 MediaPipe random forest, P2 MediaPipe 1D-CNN (5 seeds), T mocap-trained LR applied to MediaPipe.
Outputs: results/paper5/{reps.csv, oof.csv, metrics.csv, comparisons.csv, flips_by_view.csv}
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, cohen_kappa_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "rehab24-6"
MPD = ROOT / "results" / "paper5" / "mediapipe" / "full"
OUT = ROOT / "results" / "paper5"; OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261117)
NBOOT = 10_000
CAM = {"c17": "Camera17-30fps", "c18": "Camera18-30fps-transposed"}
J = {"mocap": dict(sh=(7, 12), el=(8, 13), wr=(9, 14), hip=(16, 21), kn=(17, 22), an=(18, 23)),
     "mp": dict(sh=(11, 12), el=(13, 14), wr=(15, 16), hip=(23, 24), kn=(25, 26), an=(27, 28))}
SEQ_J = ["sh", "el", "wr", "hip", "kn", "an"]


def ang(a, b, c):
    u, v = a - b, c - b
    cs = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def smooth(x):
    s = pd.Series(x).interpolate(limit=5, limit_area="inside")
    s = s.ffill().bfill().values
    if np.isnan(s).all():
        return s
    b, a = butter(2, 6.0 / 15.0)
    return filtfilt(b, a, s)


def angle_series(P, src):
    m = J[src]; out = {}
    for k, side in ((0, "L"), (1, "R")):
        out[f"shabd_{side}"] = ang(P[:, m["hip"][k]], P[:, m["sh"][k]], P[:, m["el"][k]])
        out[f"elb_{side}"] = 180 - ang(P[:, m["sh"][k]], P[:, m["el"][k]], P[:, m["wr"][k]])
    out["hip"] = np.mean([180 - ang(P[:, m["sh"][k]], P[:, m["hip"][k]], P[:, m["kn"][k]]) for k in (0, 1)], 0)
    out["knee"] = np.mean([180 - ang(P[:, m["hip"][k]], P[:, m["kn"][k]], P[:, m["an"][k]]) for k in (0, 1)], 0)
    return {k: smooth(v) for k, v in out.items()}


def feats(series, a, b):
    f = {}
    for k, v in series.items():
        s = v[a:b]
        f[f"{k}_peak"], f[f"{k}_min"] = np.nanmax(s), np.nanmin(s)
        f[f"{k}_rom"], f[f"{k}_mean"] = np.nanmax(s) - np.nanmin(s), np.nanmean(s)
    return f


def seq_tensor(P, a, b):
    m = J["mp"]
    idx = [m[j][k] for j in SEQ_J for k in (0, 1)]
    X = P[a:b][:, idx, :3].astype(float)
    X = pd.DataFrame(X.reshape(len(X), -1)).interpolate(limit_area="inside").ffill().bfill().values.reshape(len(X), len(idx), 3)
    hip = (P[a:b, m["hip"][0], :3] + P[a:b, m["hip"][1], :3]) / 2
    sh = (P[a:b, m["sh"][0], :3] + P[a:b, m["sh"][1], :3]) / 2
    torso = np.nanmean(np.linalg.norm(sh - hip, axis=1))
    hip = pd.DataFrame(hip).interpolate(limit_area="inside").ffill().bfill().values
    X = (X - hip[:, None, :]) / (torso if torso > 0 else 1.0)
    t0 = np.linspace(0, 1, len(X)); t1 = np.linspace(0, 1, 64)
    Y = np.stack([np.interp(t1, t0, X[:, j, c]) for j in range(X.shape[1]) for c in range(3)])
    return Y.astype(np.float32)          # (36, 64)


def build():
    seg = pd.read_csv(D / "raw" / "Segmentation.csv", sep=";")
    seg = seg[seg.exercise_id.isin([1, 2, 3]) & (seg.mocap_erroneous == 0)]
    rows, seqs = [], []
    for (ex, vid), g in seg.groupby(["exercise_id", "video_id"]):
        m3 = np.load(D / "3d_joints" / f"Ex{ex}" / f"{vid}-30fps.npy")[..., :3]
        mocap_s = angle_series(m3, "mocap")
        for cam, fn in CAM.items():
            f = MPD / f"Ex{ex}" / f"{vid}-{fn}.npz"
            if not f.exists():
                continue
            z = np.load(f); world, img = z["img"].copy(), z["world"]
            img = z["img"][..., :2]
            T = min(len(world), len(m3))
            mp_s, mp2_s = angle_series(z["world"], "mp"), angle_series(img, "mp")
            for _, r in g.iterrows():
                a, b = int(r.first_frame), min(int(r.last_frame) + 1, T)
                if b - a < 10:
                    continue
                det = np.mean(~np.isnan(z["img"][a:b, 0, 0]))
                row = dict(ex=ex, video=vid, person=int(r.person_id), rep=int(r.repetition_number), cam=cam,
                           view=r.cam17_orientation if cam == "c17" else ("side" if r.cam17_orientation == "front" else r.cam17_orientation),
                           y=int(r.correctness), duration=(b - a) / 30.0, det=det,
                           extra=int(r[f"extra_person_in_cam{cam[1:]}"]), valid=det >= 0.8)
                row.update({f"mocap_{k}": v for k, v in feats(mocap_s, a, b).items()})
                row.update({f"mp_{k}": v for k, v in feats(mp_s, a, b).items()})
                row.update({f"mp2d_{k}": v for k, v in feats(mp2_s, a, b).items()})
                rows.append(row); seqs.append(seq_tensor(z["world"], a, b))
    return pd.DataFrame(rows), np.stack(seqs)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        L = []
        for i, o in [(36, 32), (32, 64), (64, 64)]:
            L += [nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU()]
        self.f = nn.Sequential(*L); self.h = nn.Linear(64, 1)

    def forward(self, x):
        return self.h(self.f(x).mean(-1)).squeeze(-1)


def train_cnn(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN(); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    pos = max(ytr.mean(), 1e-3); w = torch.tensor((1 - pos) / pos, dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=w)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.tensor(Xva), torch.tensor(yva, dtype=torch.float32)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(100):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(32):
            opt.zero_grad(); lossf(m(Xt[idx]), yt[idx]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(Xv), yv).item() if len(Xv) else 0.0
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10:
                break
    m.load_state_dict(best_state); m.eval()
    return m


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def oof_predict(d, S):
    """Leave-one-person-out predictions for every model; returns probabilities per row."""
    fm = [c for c in d if c.startswith("mocap_")]; fp = [c for c in d if c.startswith("mp_")]
    f2 = [c for c in d if c.startswith("mp2d_")]
    out = {k: np.full(len(d), np.nan) for k in ["B0", "B1", "B2", "B3", "B3_2d", "P1", "P2", "T"]}
    for ex in sorted(d.ex.unique()):
        e = d.ex == ex
        persons = sorted(d[e].person.unique())
        for p in persons:
            tr, te = (e & (d.person != p)).values, (e & (d.person == p)).values
            ytr = d.y.values[tr]
            out["B0"][te] = float(np.mean(ytr) >= 0.5)
            for key, cols in [("B1", ["duration"]), ("B2", fm + ["duration"]), ("B3", fp + ["duration"]),
                              ("B3_2d", f2 + ["duration"])]:
                Xtr = d.loc[tr, cols].fillna(d.loc[tr, cols].median()).values
                Xte = d.loc[te, cols].fillna(d.loc[tr, cols].median()).values
                out[key][te] = lr().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            Xtr = d.loc[tr, fp + ["duration"]].fillna(d.loc[tr, fp + ["duration"]].median())
            Xte = d.loc[te, fp + ["duration"]].fillna(d.loc[tr, fp + ["duration"]].median())
            out["P1"][te] = RandomForestClassifier(500, class_weight="balanced", random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            # transfer: train on mocap features, apply to MediaPipe features (same feature names)
            Xm = d.loc[tr, fm + ["duration"]]; Xm = Xm.fillna(Xm.median()).values
            Xp = d.loc[te, fp + ["duration"]].fillna(d.loc[tr, fp + ["duration"]].median()).values
            out["T"][te] = lr().fit(Xm, ytr).predict_proba(Xp)[:, 1]
            # CNN: inner validation person = lowest-numbered training person
            vp = min(q for q in persons if q != p)
            tr_in, va = tr & (d.person != vp).values, (e & (d.person == vp)).values
            probs = []
            for seed in range(5):
                m = train_cnn(S[tr_in], d.y.values[tr_in], S[va], d.y.values[va], seed)
                with torch.no_grad():
                    probs.append(torch.sigmoid(m(torch.tensor(S[te]))).numpy())
            out["P2"][te] = np.mean(probs, 0)
    return out


def metrics(y, prob, ref=None):
    yh = (prob >= 0.5).astype(int)
    r = dict(ba=balanced_accuracy_score(y, yh), f1=f1_score(y, yh, average="macro"), mcc=matthews_corrcoef(y, yh),
             auc=roc_auc_score(y, prob) if len(np.unique(prob)) > 1 else np.nan, brier=brier_score_loss(y, prob))
    if ref is not None:
        rh = (ref >= 0.5).astype(int)
        r["kappa_vs_B2"] = cohen_kappa_score(rh, yh) if len(np.unique(rh)) > 1 or len(np.unique(yh)) > 1 else np.nan
        r["flip_vs_B2"] = float(np.mean(rh != yh))
    return r


if __name__ == "__main__":
    reps, S = build()
    reps.to_csv(OUT / "reps.csv", index=False)
    keep = reps.valid.values
    d, S = reps[keep].reset_index(drop=True), S[keep]
    print(f"rows {len(reps)}, valid {len(d)}; per ex: {d.groupby('ex').size().to_dict()}; persons {d.groupby('ex').person.nunique().to_dict()}")
    P = oof_predict(d, S)
    oof = d[["ex", "video", "person", "rep", "cam", "view", "y", "extra"]].copy()
    for k, v in P.items():
        oof[k] = v
    oof.to_csv(OUT / "oof.csv", index=False)
    models = list(P)
    rows = []
    persons = oof[["ex", "person"]].drop_duplicates().values
    for scope, sub in [("all", oof)] + [(f"Ex{e}", oof[oof.ex == e]) for e in (1, 2, 3)]:
        for k in models:
            r = metrics(sub.y.values, sub[k].values, None if k == "B2" else sub.B2.values)
            r.update(scope=scope, model=k, n=len(sub)); rows.append(r)
    # person bootstrap CIs (pooled over exercises; person = exercise x person cluster)
    keys = [tuple(x) for x in persons]
    groups = {kk: oof[(oof.ex == kk[0]) & (oof.person == kk[1])] for kk in keys}
    boot = {k: {"ba": [], "kappa": []} for k in models}
    for _ in range(NBOOT):
        dd = pd.concat([groups[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])
        for k in models:
            yh = (dd[k].values >= 0.5).astype(int)
            boot[k]["ba"].append(balanced_accuracy_score(dd.y.values, yh))
            rh = (dd.B2.values >= 0.5).astype(int)
            boot[k]["kappa"].append(cohen_kappa_score(rh, yh) if k != "B2" else 1.0)
    M = pd.DataFrame(rows)
    for k in models:
        sel = (M.scope == "all") & (M.model == k)
        M.loc[sel, "ba_lo"], M.loc[sel, "ba_hi"] = np.nanpercentile(boot[k]["ba"], [2.5, 97.5])
        M.loc[sel, "kappa_lo"], M.loc[sel, "kappa_hi"] = np.nanpercentile(boot[k]["kappa"], [2.5, 97.5])
    M.to_csv(OUT / "metrics.csv", index=False)
    comp = []
    for a, b, fam in [("P2", "B3", "primary"), ("P1", "B3", "secondary"), ("B3", "B2", "secondary"), ("T", "B3", "secondary"),
                      ("B3", "B1", "secondary"), ("B3", "B0", "secondary"), ("P2", "P1", "secondary"), ("B3_2d", "B3", "secondary")]:
        for met in ("ba", "kappa"):
            if met == "kappa" and "B2" in (a, b):
                continue
            diff = np.array(boot[a][met]) - np.array(boot[b][met])
            obs = (M[(M.scope == "all") & (M.model == a)].iloc[0][("ba" if met == "ba" else "kappa_vs_B2")] -
                   M[(M.scope == "all") & (M.model == b)].iloc[0][("ba" if met == "ba" else "kappa_vs_B2")])
            p = min(1.0, 2 * min(np.nanmean(diff <= 0), np.nanmean(diff >= 0)))
            comp.append(dict(comparison=f"{a}-{b}", metric=met, family=fam, diff=obs,
                             lo=np.nanpercentile(diff, 2.5), hi=np.nanpercentile(diff, 97.5), p_boot=p))
    C = pd.DataFrame(comp); sec = C.family == "secondary"
    order = C[sec].p_boot.sort_values().index; m = sec.sum()
    C.loc[order, "p_holm"] = np.minimum(1, np.maximum.accumulate([C.loc[i, "p_boot"] * (m - j) for j, i in enumerate(order)]))
    C.to_csv(OUT / "comparisons.csv", index=False)
    fl = []
    for (ex, view), g in oof.groupby(["ex", "view"]):
        for k in ["B3", "P1", "P2", "T"]:
            fl.append(dict(ex=ex, view=view, model=k, n=len(g), flip=np.mean((g[k] >= 0.5) != (g.B2 >= 0.5))))
    pd.DataFrame(fl).to_csv(OUT / "flips_by_view.csv", index=False)
    # sensitivity: exclude extra person >= 2; duration-free MediaPipe LR
    s1 = oof[oof.extra < 2]
    sens = [dict(analysis="no extra person", model=k, **metrics(s1.y.values, s1[k].values, s1.B2.values)) for k in ["B3", "P1", "P2"]]
    pd.DataFrame(sens).to_csv(OUT / "sensitivity.csv", index=False)
    print(M[M.scope == "all"].round(3).to_string()); print(C.round(3).to_string())
