# Same Accuracy, Different Feedback: Video and Motion-Capture Classifiers Disagree on Exercise Correctness

Code and result tables for the paper of the same title. Exercise-correctness classifiers built identically on MediaPipe and on motion-capture features (REHAB24-6, upper-limb exercises, two camera views) are compared not only on accuracy against the physiotherapist's labels but on whether they make the same decision for each repetition. Includes the laboratory-to-video transfer test, the agreement-ceiling control and a second-estimator check.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/extract_rtmpose.py` | Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md). |
| `src/run_rtm_jobs.py` | Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list (same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... . Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d |
| `src/calibrate_rtm3d.py` | Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17). RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z (z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's summed length of all eight limbs. Uses the video only, never a reference. Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z) |
| `src/paper5/agreement_ceiling.py` | Paper 5 post hoc control (added 5 Dec 2026, logged in docs/analysis_plan_paper5.md): is the low decision agreement between the video (B3) and motion-capture (B2) classifiers larger than the disagreement expected between two equally plausible motion-capture classifiers? Identical leave-one-person-out folds and logistic-regression set-up.   C1 learner swap   : mocap random forest (500 trees) vs mocap logistic regression (B2)   C2 resampling     : 50 paired replicates; in every fold each model is fitted on a participant-bootstrap resample of                       the training persons. kappa(mocap_a, mocap_b) = reference self-agreement; kappa(mocap_a, video_b)                       = cross-modality agreement under the same resampling. Paired difference summarised over replicates.   C3 cross-camera   : B3 verdicts from the two cameras for the same repetition. Participant-cluster bootstrap (2,000) for C1 and C3. Output: results/paper5/agreement_ceiling.csv |
| `src/paper5/analyze_p6.py` | Paper 6: decision fidelity of MediaPipe vs motion-capture features for upper-limb exercise correctness (REHAB24-6 Ex1-3). Implements docs/analysis_plan_paper5.md v0.2-v0.3. Models: B0 majority, B1 duration-only LR, B2 mocap LR (reference), B3 MediaPipe-world LR, B3-2D MediaPipe-2D LR, P1 MediaPipe random forest, P2 MediaPipe 1D-CNN (5 seeds), T mocap-trained LR applied to MediaPipe. Outputs: results/paper5/{reps.csv, oof.csv, metrics.csv, comparisons.csv, flips_by_view.csv} |
| `src/paper5/fig_examples.py` | Paper 5, figure: (a-c) one frame of each exercise (REHAB24-6, Camera17) with the MediaPipe skeleton, face blurred; (d) a decision flip: the arm-abduction unit where the motion-capture reference classifier (B2) and the MediaPipe logistic regression (B3) disagree, chosen objectively as the flip unit with the smallest frame-wise shoulder-abduction difference between MediaPipe (world) and motion capture. Output: figures/paper5/fig4_examples.pdf/png |
| `src/paper5/flip_mechanism.py` | Paper 5, exploratory (post hoc, labelled as such): where do decision flips occur? (1) Flip rate of the MediaPipe world LR (B3) vs the motion-capture reference LR (B2) as a function of the reference's     distance from its decision threshold /p_ref - 0.5/ (quartiles), with participant-bootstrap CIs. (2) Flip rate per participant and exercise (range across the 9 participants). (3) Spearman correlation between /p_ref - 0.5/ and flipping (point-biserial-like), participant bootstrap. Valid units only, same out-of-fold predictions as the primary analysis. Output: results/paper5/flip_mechanism.csv |
| `src/paper5/make_figures.py` | Paper 6 figures. Fig 1: accuracy vs decision agreement per model. Fig 2: decision flips by exercise and view, with the flip rate expected if the two classifiers erred independently. Outputs: figures/paper5/fig{1,2}_*.pdf/png |
| `src/paper5/make_thumbs.py` | Paper 5 pipeline thumbnails: the exercise frames of fig_examples.py (panels a-c), saved separately. |
| `src/paper5/rtmpose_check.py` | Paper 5 second-estimator check (docs/second_estimator_plan.md): decision fidelity with RTMPose-m 2D features. Identical to the MediaPipe 2D pipeline of analyze_p6.py (same angles from image landmarks, same 24 features + duration, same L2 logistic regression, same fixed leave-one-participant-out folds per exercise), only the landmark source changes. Compared with the motion-capture reference classifier B2 from the primary out-of-fold predictions. Output: results/paper5/rtmpose_check.csv |
| `src/paper5/sens_no_duration.py` | Paper 6 pre-registered sensitivity (plan v0.1/v0.2): duration-free feature sets for B2 (mocap) and B3 (MediaPipe) logistic regressions, identical leave-one-person-out folds; reports balanced accuracy and kappa(B3 vs B2). Output: results/paper5/sens_no_duration.csv |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (12 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **REHAB24-6**: Zenodo, doi:10.5281/zenodo.13305826; licence: CC BY-NC 4.0. Extract `3d_joints.zip`, `2d_joints.zip` and `videos.zip` into `data/rehab24-6/` (giving `2d_joints/`, `3d_joints/`, `Ex1/`...`Ex6/`); put `Segmentation.csv` in `data/rehab24-6/raw/`.

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/run_mp_jobs.py p6                  # MediaPipe on REHAB24-6 Ex1-Ex3, both cameras
python src/paper5/analyze_p6.py              # primary analysis
python src/paper5/sens_no_duration.py        # pre-specified sensitivity analysis
python src/paper5/flip_mechanism.py && python src/paper5/agreement_ceiling.py   # exploratory / post hoc control
python src/run_rtm_jobs.py p6 && python src/paper5/rtmpose_check.py
python src/paper5/make_figures.py && python src/paper5/fig_examples.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
