# Zircon zone model

Predicts which 1.5 ft zone a tagged package sits in, from Zircon (QM100) reader data only: signal strength (RSSI) and read counts, one antenna at a time. No phase.
This folder holds the model code, the four test recordings (processed and raw), the saved results, and the documentation.

## What is where

| Folder | Contents |
|---|---|
| `docs/` | `MODEL.md` (what the model is), `FEATURES.md` (every feature), `PROTOCOL.md` (how accuracy is measured), `RESULTS.md` (audited results), `NEW_CAR.md` (use on a new car), `model_and_features.html` and `zircon_all_results.html` (the same in readable pages) |
| `code/` | all scripts; run them from `run/` (see below) |
| `run/` | the working folder: `data_*` (the four processed recordings), `raw_logs/` (the 30 raw Zircon logs of the five recordings), `new_antenna/` (the hand-built antenna runs), `labels/` (ground truth of the 48 tags, from the sheet `ground_truth.png`), `results/` (saved result files), `adaptive_model.pkl` (the layout-independent model), layout templates |

## Setup

Python 3.11, `numpy`, `scikit-learn` (tested with numpy 2.4 and scikit-learn 1.9). `pip install -r requirements.txt`.

## Quick start (run everything from the `run/` folder)

```
cd run
# 1. turn raw logs into a dataset (example: wall middle + lib; left Zircon = antennas 1-4, right = 5-8; ports 1,3,5,7 = named type, 2,4,6,8 = lib)
python ../code/prep_layout.py --out data_wall_middle_lib --title "Wall middle + lib" \
    --left lib_wallcenter_L_R1.txt lib_wallcenter_L_R2.txt lib_wallcenter_L_R3.txt \
    --right lib_wallcenter_R_R1.txt lib_wallcenter_R_R2.txt lib_wallcenter_R_R3.txt \
    --seta-name "wall middle" --seta-ports 1,3,5,7 --setb-name lib --setb-ports 2,4,6,8

# 2. the audited accuracy of all four layouts (5 random fold splits; about 30 minutes on 16 cores)
python ../code/verify_all.py --seeds 5 --workers 16

# 3. every one of the 48 tags, fully blind
python ../code/verify_tags.py --seeds 5 --workers 6

# 4. a new car with any number of Zircons and zones (see docs/NEW_CAR.md)
python ../code/car_tools.py prep    --layout car.json --runs runs.json --src raw_logs --out data_car
python ../code/car_tools.py predict --data data_car --model adaptive_model.pkl --out predictions.csv
```

## The two models

1. **Flat model** (`zircon_v3.py`): one model per layout. 260 features from the 8 antennas, HistGB + logistic regression averaged. Most accurate on the recordings, but tied to 8 antennas.
2. **Adaptive model** (`adaptive_model.py`, used by `car_tools.py`): works for any number of Zircons, zones and antennas per zone. It finds the loudest zone and describes a window of zones around it. Trained on all four recordings pooled.

## Which script does what

| Script | Purpose |
|---|---|
| `prep_layout.py` | raw logs to a dataset (de-duplicates reads, keeps the labelled tags, aggregates peak / average / median / std / reads per antenna) |
| `zircon_v3.py` | the flat model: calibration, the 260 features, training augmentation, HistGB + logistic |
| `zone_scorer.py` | helpers: dataset loading, the flat-model wrapper, the plain loudest-zone rule |
| `verify_all.py`, `verify_sets.py`, `verify_tags.py` | the audited accuracy tests (layouts, single antenna types, per tag) |
| `analyze_layout.py` | a fuller one-recording analysis (single antennas, controls) |
| `damage_nn.py`, `damage_sets.py`, `damage_orient.py`, `reads_test.py` | robustness tests: damaged readings, one antenna per zone, orientation-style training, fewer reads |
| `feature_blocks.py`, `feature_damage.py`, `extra_stats.py` | which feature groups matter; extra statistics |
| `compare_models.py` | HistGB, logistic regression and neural network |
| `cross_layout.py`, `cross_orient.py` | train on some recordings, test on another (other layouts, or tag orientations) |
| `zone_window.py`, `eval_adaptive.py` | the sliding-window design and the zero-shot test of the adaptive model |
| `adaptive_model.py`, `car_tools.py` | the layout-independent model and its command line |

## Honest limits

Read `docs/PROTOCOL.md` before quoting a number. In short: 48 tags, one car, a few sessions, 95% ranges of 10 to 15 points; the four layouts are not statistically separable; real tag-orientation recordings and a larger rig have not been tested yet.
