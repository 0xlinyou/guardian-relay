# Guardian Relay — Reproducible Modelling Notebook

`guardian-relay-repro.ipynb` is the public, one-click reproduction notebook for the
PetFinder.my AI Fur Good entry (Guardian Relay). Published at https://www.kaggle.com/code/xiegeorge/guardian-relay-repro
(Kaggle CPU Run All complete, AUC 0.6747; local locked reference 0.682 —
library-version fold differences, conclusions unchanged).

## Contents

1. EDA highlights (no labelled starter set; long-wait target `AdoptionSpeed >= 3`,
   49.73% positive; confounding and fairness baselines)
2. Long-Wait Risk LightGBM with `StratifiedGroupKFold(RescuerID)` (no rescuer
   leakage) + nested group-aware multivariate Platt calibration (`[logit, is_dog, is_mixed_breed]`) — reference AUC 0.682, Brier 0.2261, ECE 0.053 → 0.0175
3. Group calibration / fairness for both raw and Platt-calibrated (`oof_cal`)
   probabilities — raw breed/coat bias <1 pp; global Platt re-opened −3.2 pp for
   Mixed Breed / −2.1 pp Dogs, shipped group-aware Platt pulls both inside
   ±1 pp (+0.72 / −0.30 pp), all large groups ≤±1.5 pp — plus largest-rescuer (459 rows) and
   `Health=3` (n=34) disclosed boundaries
4. Five-class auxiliary line: QWK 0.310 but LogLoss 1.471 worse than prior 1.465 —
   raw probabilities never displayed
5. Visual ablation evidence chain (Pawpularity RMSE 20.43 vs std 20.59, gain
   +0.0034 AUC, single-fold 19.254 / gap 1.7) → visual ONNX cut, Canvas photo
   check ships instead (principle documented in-notebook)
6. Python ↔ browser-JS inference consistency: max error 1.11e-16 on 100 samples
   (bar < 1e-5); export-traversal check re-derived in-notebook for both raw and
   Platt-calibrated probabilities, with `default_left` NaN handling
7. Limitations, explanation whitelist, $0/month cost note

## How to run

- **Kaggle:** attach the two official historical competition sources
  `petfinder-adoption-prediction` and `petfinder-pawpularity-score`, then Run All
  (CPU is enough for the tabular sections).
- **Local:** `pip install scikit-learn lightgbm pandas numpy`, set
  `PETFINDER_DATA_DIR` to a folder containing Adoption `train/train.csv` and
  Pawpularity `train.csv`, then Run All.
- **Smoke:** `QUICK=1` reduces LightGBM to 60 trees — syntax/pipeline check only;
  headline numbers differ from the full 500-tree reference values.
- **GPU visual rerun:** guarded off (`RUN_GPU=False`). The measured results are
  tabled in §5; rerunning needs a Kaggle GPU kernel with both official sources
  (~2.7 h for the 5-fold script `../kaggle-gpu-vision-ablation.py`, plus
  `../kaggle-paw-singlefold.py` for the single-fold debug).

## Data policy

Raw datasets are **not** included here or in any public repo. The notebook only
references the official Kaggle competition data sources; accept each historical
competition's rules before downloading.
