# Pre-defined analysis plan: Paper 6 (decision fidelity of MediaPipe for upper-limb exercise correctness)

Version 0.1, 2026-11-17. Drafted before any outcome was computed. The scout counted correctness × orientation labels (dataset labels only); no classifier was run.

**Status:** draft. It depends on two things:
- the user approving the revised scope rule (`docs/paper_scope_boundaries.md` §7)
- a full-text check of Černek et al., SISAP 2024 (doi:10.1007/978-3-031-75823-2_2), which proposes similarity-based discrimination of exercise performance on REHAB24-6. If that paper already compares estimated-pose and mocap decisions, this plan is dropped.

## Working title
Angle Error Is Not Decision Error: Motion-Capture and MediaPipe Features Give Different Exercise-Correctness Decisions

## Data
- REHAB24-6 (CC BY-NC 4.0), **upper-limb exercises only**: Ex1 arm abduction, Ex2 arm VW, Ex3 push-up.
- 35 recordings × 2 cameras; OptiTrack 3D (0 NaN).
- Physiotherapist binary correctness labels.
- Usable repetitions: 178 / 208 / 96 (11 mocap_erroneous excluded). 9 persons per exercise.
- Paper 1 excludes Ex1–3 by design; no angle accuracy is reported here.

## Research questions
- **RQ1 (primary):** With identical features, classifier and folds, how often does a correctness classifier on MediaPipe features reach the same decision as one on motion-capture features?
- **RQ2:** Do the two differ in balanced accuracy against the physiotherapist?
- **RQ3:** Which views and exercises account for the decision flips?

## Features (per repetition, identical definitions for both sources)
- Peak and range of shoulder abduction, elbow extension, and trunk lateral and forward lean.
- Repetition duration (shared by both sources, which isolates the pose-derived features).
- **Push-ups:** elbow flexion range and hip sag (shoulder–hip–ankle angle).
- **MediaPipe sources:** 3D world landmarks (primary) and 2D pixel landmarks per camera (secondary).

## Model and evaluation
- L2 logistic regression, C = 1, class-balanced, scaler fitted in-fold; one model per exercise.
- Fixed leave-one-person-out folds.
- **Majority-class baseline.**
- **Primary outcome:** Cohen's κ between MediaPipe-based and mocap-based out-of-fold decisions, and the decision flip rate. 95% CIs from a person bootstrap (10,000).
- **RQ2:** balanced accuracy of each against the labels, with the paired person-bootstrap difference.
- **RQ3:** flip rate by camera view; per-feature standardised differences, reported descriptively.

## Sensitivity analyses
- Exclude repetitions with an extra person in view (`extra_person ≥ 2`).
- Duration-free feature set, to guard against trivial separation by duration.
- Lighting is confounded with person, so it is reported only.

## Risks
- Only 9 persons.
- Novelty depends on the SISAP 2024 check.
- Untyped errors.
- Adjacent to Paper 2's error detection. The difference: no cross-camera disagreement or abstention, a different dataset, and the reference is mocap decisions.

## Compute
About 205k frames at 1080p, full model, about 2 h with 3 parallel processes.

---
## v0.2 (2026-11-17, before any outcome): models compared, metrics and statistics
Scope rule approved by the user (§7 of the scope document).

### Models (one per exercise; fixed leave-one-person-out folds)
| ID | Model | Input | Role |
|---|---|---|---|
| B0 | Majority class (training fold) | – | No-information baseline |
| B1 | Logistic regression | Repetition duration only | Trivial-cue baseline |
| B2 | Logistic regression | Mocap features | **Reference classifier** ("lab" decisions) |
| B3 | Logistic regression | MediaPipe world-landmark features | Standard video baseline |
| P1 | Random forest (500 trees, balanced) | MediaPipe world-landmark features | Proposed (non-linear features) |
| P2 | **1D-CNN on time series**: 3 conv blocks (k=5, 32–64 ch) → global average pooling → linear; each repetition resampled to 64 frames; body-frame normalised MediaPipe world landmarks (hip-centred, scaled by torso length) | MediaPipe sequence | **Proposed (sequence model)** |
| T | Logistic regression trained on mocap features, applied to MediaPipe features | Cross-domain | **Lab-to-video transfer test** |

All scalers, class weights and the CNN's early stopping (on an inner validation person) use training persons only. The CNN is run with 5 seeds and the same fixed folds; the seed varies only for repeated runs.

### Evaluation metrics
- **Against labels:** balanced accuracy (primary), AUC, macro-F1, MCC, Brier score.
- **Against the reference classifier B2:** Cohen's κ and flip rate (the decision-fidelity primary outcome for RQ1).
- Flip rate by camera view and exercise (RQ3).

### Statistics
- Person bootstrap (10,000) CIs.
- **Primary comparison:** proposed P2 vs standard B3, as the paired bootstrap difference in balanced accuracy and in κ with B2.
- Secondary comparisons: Holm-adjusted.
- The CNN is reported as mean ± SD over 5 seeds, plus a bootstrap of the seed-averaged probabilities.

## v0.3 (2026-11-17, implementation details fixed while writing `src/paper5/analyze_p6.py`, before its first run)
- **Joint maps:**
  - Mocap (`raw/joints_names.txt`): shoulder = LeftArm 7 / RightArm 12; elbow = ForeArm 8 / 13; wrist = Hand 9 / 14; hip = UpLeg 16 / 21; knee = Leg 17 / 22; ankle = Foot 18 / 23.
  - MediaPipe: 11–16, 23–28.
- **Angles (identical code for every source):** for L and R, shoulder abduction ∠(hip, shoulder, elbow) and elbow flexion 180 − ∠(shoulder, elbow, wrist); plus mean hip flexion 180 − ∠(shoulder, hip, knee) and mean knee flexion.
  - Processing: gaps ≤ 5 frames interpolated; 6 Hz zero-lag Butterworth.
  - Per repetition: peak, minimum, range and mean of each of the 6 angles (24 features), plus duration in s.
  - The trunk-lean features of v0.1 are dropped: world-frame vertical differs between sources (camera vs lab), which would confound the comparison.
- **Units:**
  - repetition × camera rows for MediaPipe (each repetition is seen by Camera17 and Camera18)
  - mocap features are identical for both cameras of a repetition
  - B2 decisions are therefore compared per row
- **Validity:** a repetition × camera is valid if ≥ 80% of its frames have a detection. mocap_erroneous repetitions are excluded.
- **MediaPipe 2D features** (same angles in pixel coordinates) are reported as a secondary row (B3-2D).
- **CNN:**
  - Input: 12 joints × 3 world coordinates, centred on the mid-hip and scaled by the mean torso length (mid-hip to mid-shoulder) of the repetition, then linearly resampled to 64 frames.
  - Architecture: Conv1d(36→32,5)–BN–ReLU, Conv1d(32→64,5)–BN–ReLU, Conv1d(64→64,5)–BN–ReLU, global average pooling, Linear(64→1).
  - Training: Adam (lr 1e-3, weight decay 1e-4), batch size 32, class-balanced BCE loss, up to 100 epochs.
  - Early stopping (patience 10) on one inner validation person: the lowest-numbered training person.
  - 5 seeds (0–4); the decision is the mean probability over seeds, thresholded at 0.5.
- **Bootstrap:** persons resampled (10,000; seed 20261117). Two-sided bootstrap p-values, Holm across the secondary family.

## 2026-11-29: post hoc exploratory analysis (reported as such)
`src/paper5/flip_mechanism.py` (seed 20261129): flip rate of the MediaPipe world LR vs the motion-capture reference by quartile of the reference's distance from its 0.5 threshold. Q1 (closest) 0.50 [0.41, 0.59]; Q4 (most confident) 0.33 [0.26, 0.39]; Spearman (margin vs flip) −0.14 [−0.20, −0.06]. Per-participant flip rates reproduce the existing consistency analysis. No decision changed.
- 2026-12-02: post hoc, Spearman between reference (B2) and MediaPipe LR (B3) out-of-fold probabilities 0.245 [0.107, 0.375] (participant bootstrap, seed 20261202); per exercise 0.21 / 0.18 / 0.38.
- 2026-12-05: post hoc control (`src/paper5/agreement_ceiling.py`, seed 20261205), added after outcomes were known, in response to the anticipated objection that low agreement only reflects two weak classifiers. Identical LOPO folds and LR set-up. Results: mocap RF vs mocap LR kappa 0.401 [0.247, 0.552] (RF BA 0.605); mocap LR vs mocap LR, each refitted on independent participant-bootstrap resamples of the training persons (50 paired replicates), kappa 0.449 [0.298, 0.591]; mocap vs MediaPipe LR under the same resampling 0.135 [−0.001, 0.242]; paired difference 0.315 [0.135, 0.482], positive in 50/50 replicates. MediaPipe LR camera 17 vs camera 18 for the same repetition (424 pairs) kappa 0.198 [0.026, 0.359]. Participant-cluster bootstrap 2,000. No pre-registered decision changed.
