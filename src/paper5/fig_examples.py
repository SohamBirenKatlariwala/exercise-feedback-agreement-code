"""Paper 5, figure: (a-c) one frame of each exercise (REHAB24-6, Camera17) with the MediaPipe skeleton, face blurred;
(d) a decision flip: the arm-abduction unit where the motion-capture reference classifier (B2) and the MediaPipe logistic
regression (B3) disagree, chosen objectively as the flip unit with the smallest frame-wise shoulder-abduction difference
between MediaPipe (world) and motion capture. Output: figures/paper5/fig4_examples.pdf/png"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper5"))
import analyze_p6 as A  # noqa: E402

D = A.D; MPD = A.MPD; FIG = ROOT / "figures" / "paper5"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
seg = pd.read_csv(D / "raw" / "Segmentation.csv", sep=";")
oof = pd.read_csv(ROOT / "results" / "paper5" / "oof.csv")
reps = pd.read_csv(ROOT / "results" / "paper5" / "reps.csv")
oof = oof.merge(reps[["ex", "video", "rep", "cam", "valid"]], on=["ex", "video", "rep", "cam"])
oof = oof[oof.valid]


def series(ex, vid, cam):
    m3 = np.load(D / "3d_joints" / f"Ex{ex}" / f"{vid}-30fps.npy")[..., :3]
    z = np.load(MPD / f"Ex{ex}" / f"{vid}-{A.CAM[cam]}.npz")
    return A.angle_series(m3, "mocap"), A.angle_series(z["world"], "mp"), z


def rep_frames(ex, vid, rep):
    r = seg[(seg.exercise_id == ex) & (seg.video_id == vid) & (seg.repetition_number == rep)].iloc[0]
    return int(r.first_frame), int(r.last_frame) + 1


# (d) flip selection: B2 correct, B3 wrong, Ex1, smallest frame-wise shoulder-abduction MAE (moving side = larger mocap ROM)
cand = oof[(oof.ex == 1) & ((oof.B2 >= 0.5).astype(int) == oof.y) & ((oof.B3 >= 0.5).astype(int) != oof.y)]
best = None
for _, r in cand.iterrows():
    mo, mp, _ = series(1, r.video, r.cam); a, b = rep_frames(1, r.video, r.rep)
    side = max(("L", "R"), key=lambda s: np.nanmax(mo[f"shabd_{s}"][a:b]) - np.nanmin(mo[f"shabd_{s}"][a:b]))
    mae = np.nanmean(np.abs(mp[f"shabd_{side}"][a:b] - mo[f"shabd_{side}"][a:b]))
    if best is None or mae < best[0]:
        best = (mae, r, side)
mae, fr, side = best
print("flip example:", fr.video, "rep", fr.rep, fr.cam, fr['view'], "truth", fr.y, "B2", round(fr.B2, 2), "B3", round(fr.B3, 2), "MAE", round(mae, 1))


def frame_with_skeleton(ex, vid, cam, fi):
    v = D / f"Ex{ex}" / f"{vid}-{A.CAM[cam]}.mp4"
    c = cv2.VideoCapture(str(v)); c.set(cv2.CAP_PROP_POS_FRAMES, fi); _, im = c.read(); c.release()
    z = np.load(MPD / f"Ex{ex}" / f"{vid}-{A.CAM[cam]}.npz"); P = z["img"][fi, :, :2]
    H, W = im.shape[:2]
    if np.isfinite(P[:11]).all():
        x0, x1 = int(np.min(P[:11, 0]) - 0.6 * (np.ptp(P[:11, 0]) + 40)), int(np.max(P[:11, 0]) + 0.6 * (np.ptp(P[:11, 0]) + 40))
        y0, y1 = int(np.min(P[:11, 1]) - 90), int(np.max(P[:11, 1]) + 60)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        im[y0:y1, x0:x1] = cv2.GaussianBlur(im[y0:y1, x0:x1], (0, 0), 8)
    for a, b in EDGES:
        if np.isfinite(P[[a, b]]).all():
            cv2.line(im, tuple(np.int32(P[a])), tuple(np.int32(P[b])), (255, 255, 255), 6, cv2.LINE_AA)
    for j in range(11, 29):
        if np.isfinite(P[j]).all():
            cv2.circle(im, tuple(np.int32(P[j])), 9, (40, 90, 220), -1, cv2.LINE_AA)
    pts = P[11:29][np.isfinite(P[11:29]).all(1)]
    pad = 0.25 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    cx0, cx1 = int(max(pts[:, 0].min() - pad, 0)), int(min(pts[:, 0].max() + pad, W))
    cy0, cy1 = int(max(min(pts[:, 1].min(), y0) - pad, 0)), int(min(pts[:, 1].max() + pad, H))
    out = cv2.cvtColor(im[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB).astype(float) / 255.0
    return np.clip(out ** 0.6, 0, 1)          # brighten the dark laboratory footage (display only)


panels = []
for ex, name in ((1, "Arm abduction"), (2, "Arm V/W"), (3, "Push-up")):
    if ex == 1:
        vid, cam, rep = fr.video, fr.cam, fr.rep
    else:
        g = oof[(oof.ex == ex) & (oof.cam == "c17")].iloc[0]; vid, cam, rep = g.video, g.cam, g.rep
    a, b = rep_frames(ex, vid, rep)
    mo, _, _ = series(ex, vid, cam)
    key = f"shabd_{side}" if ex == 1 else ("shabd_L" if ex == 2 else "elb_L")
    fi = a + int(np.nanargmax(mo[key][a:b]))           # frame of peak movement
    panels.append((name, frame_with_skeleton(ex, vid, cam, fi)))

fig = plt.figure(figsize=(7.16, 1.75))
gs = fig.add_gridspec(1, 5, width_ratios=[0.62, 0.62, 0.9, 0.22, 2.1], wspace=0.08)
for i, (name, im) in enumerate(panels):
    ax = fig.add_subplot(gs[0, i]); ax.imshow(im); ax.axis("off")
    ax.set_title(f"({'abc'[i]}) {name}", fontsize=7)
ax = fig.add_subplot(gs[0, 4])
mo, mp, _ = series(1, fr.video, fr.cam); a, b = rep_frames(1, fr.video, fr.rep)
t = np.arange(b - a) / 30.0
ax.plot(t, mo[f"shabd_{side}"][a:b], color="black", lw=1.1, label="Motion capture")
ax.plot(t, mp[f"shabd_{side}"][a:b], color="#2b6cb0", lw=1.1, ls="--", label="MediaPipe")
truth = "correct" if fr.y == 1 else "incorrect"
lab = lambda p: "correct" if p >= 0.5 else "incorrect"
ax.set_title(f"(d) Similar angles, different decisions ({fr['view']} view; physiotherapist: {truth})", fontsize=7)
ax.set_xlim(0, t[-1] * 1.85)
ax.text(0.99, 0.50, f"Mean |difference| {mae:.1f}°\nMocap model: {lab(fr.B2)} ({fr.B2:.2f})\n"
        f"MediaPipe model: {lab(fr.B3)} ({fr.B3:.2f})", transform=ax.transAxes, fontsize=6, va="center", ha="right")
ax.set_xlabel("Time in repetition (s)", fontsize=6.5); ax.set_ylabel("Shoulder abduction (°)", fontsize=6.5)
ax.tick_params(labelsize=6); ax.legend(fontsize=6, frameon=False, loc="upper right")
fig.savefig(FIG / "fig4_examples.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
fig.savefig(FIG / "fig4_examples.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
print("figure written")

# --- column-width version with only panel (d); the exercise frames now appear in the pipeline figure ---
fig2, ax = plt.subplots(figsize=(3.5, 1.55))
ax.plot(t, mo[f"shabd_{side}"][a:b], color="black", lw=1.1, label="Motion capture")
ax.plot(t, mp[f"shabd_{side}"][a:b], color="#2b6cb0", lw=1.1, ls="--", label="MediaPipe")
ax.set_xlim(0, t[-1] * 1.85)
ax.text(0.99, 0.5, f"Mean |difference| {mae:.1f}°\nMocap model: {lab(fr.B2)} ({fr.B2:.2f})\nMediaPipe model: {lab(fr.B3)} ({fr.B3:.2f})",
        transform=ax.transAxes, fontsize=5.8, va="center", ha="right")
ax.set_xlabel("Time in repetition (s)", fontsize=6.5); ax.set_ylabel("Shoulder abduction (°)", fontsize=6.5)
ax.tick_params(labelsize=6); ax.legend(fontsize=5.8, frameon=False, loc="upper right")
fig2.tight_layout(pad=0.2)
fig2.savefig(FIG / "fig4_flip.pdf"); fig2.savefig(FIG / "fig4_flip.png", dpi=300)
print("column flip figure written")
