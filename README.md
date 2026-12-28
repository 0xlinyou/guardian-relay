# Guardian Relay

PetFinder.my — AI Fur Good entry: a calibrated **Long-Wait Risk** score plus
**Campaign Readiness** coaching, so overlooked Malaysian shelter pets receive
their next ringgit. Free for shelters, 0% platform cut, no login.

- **Live system** (no login, try a preset or enter a new pet):
  https://ai-fur-good.ai-fur-good.workers.dev
- **Public reproduction notebook** (Kaggle, CPU Run All):
  https://www.kaggle.com/code/xiegeorge/guardian-relay-repro
- **Demo video** (2:53, EN/BM/中文 subtitles): https://youtu.be/C89WctWLxLk
- **Competition**: PetFinder.my — AI Fur Good (Kaggle)

## What is in this repository

- `guardian-relay-repro.ipynb` — end-to-end modelling reproduction: EDA,
  long-wait definition (`AdoptionSpeed >= 3`), `StratifiedGroupKFold` by
  rescuer, LightGBM + Platt calibration, group-calibration slices, model
  boundaries, and the honest visual-model ablation (Pawpularity RMSE 20.43
  vs std 20.59, +0.0034 AUC — visual ONNX cut in favour of a browser Canvas
  photo check). Raw datasets are referenced from official Kaggle sources at
  run time and are **never redistributed here**.
- `WRITEUP.md` — competition writeup (≤1,500 words).
- `NOTEBOOK.md` — notebook notes and expected outputs.
- `consistency-check/` — browser JS inference + Python/JS probability
  consistency check (max error ~1e-16 on 100 samples).
- `ATTRIBUTIONS.md` — per-image photo sources and licences.
- `LICENSE` — licence terms (see below).

## Reproduce

1. Open the Kaggle notebook above and Run All on CPU (it attaches the two
   official historical PetFinder data sources), or
2. Run `guardian-relay-repro.ipynb` locally with the official datasets
   downloaded from Kaggle after accepting the competition rules; point
   `PETFINDER_DATA_DIR` at them. Do not commit the raw data.

Headline locked numbers: OOF AUC 0.682 locally (Kaggle CPU rerun ≈0.675 due
to library/fold differences, disclosed in the notebook), group-aware Platt
Brier 0.2261 / ECE 0.0175, browser model 246KB gzip, Python/JS max error
1.11e-16 on 100 samples, Kopi Long-Wait Risk 73% with Campaign Readiness
51 → 64 → 88 live-measured, ~$0 per 1,000 users on Cloudflare Workers + D1.

Payments, monthly giving and DuitNow posters in the live demo are simulated;
no real money moves.

## Licence

- Code: Apache License 2.0 (see `LICENSE`).
- Documentation (`WRITEUP.md`, `NOTEBOOK.md`, this README): Creative Commons
  Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- Photographs: per-image licences in `ATTRIBUTIONS.md` (CC0 / CC BY /
  official starter data). The Apache/CC BY terms above do not relicense
  third-party photos.
