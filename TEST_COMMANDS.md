# Test Commands - Real Trained Model (Multi-Algorithm Study)

The deployed model (`weights/fusion_best.pth`) is the **Spectrogram Fusion model
(ResNet18 + CNN-BiLSTM-Attention)** — the winner of a 7-algorithm comparison
(see `reports/comparison/MODEL_COMPARISON_REPORT.md`).

All test inputs below are **REAL 60-second ECG windows from held-out PhysioNet
patients a10/a11** — recordings the model never saw during training.

## Setup (Linux / macOS)
```bash
git clone https://github.com/ananthakrishnan754/sleep-apnea-detection-cli.git
cd sleep-apnea-detection-cli
pip install -r requirements.txt
```

## Setup (Windows)
```cmd
git clone https://github.com/ananthakrishnan754/sleep-apnea-detection-cli.git
cd sleep-apnea-detection-cli
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Single-window predictions (real ECG minutes, unseen patients)

Windows from patient a10 (unseen during training):
```bash
python cli/predict_file.py --input test_inputs/a10_apnea_minute55.npy    # -> APNEA DETECTED (~96%)
python cli/predict_file.py --input test_inputs/a10_normal_minute0.npy    # -> NORMAL (~10%)
```

More windows:
```bash
python cli/predict_file.py --input test_inputs/a10_apnea_minute56.npy
python cli/predict_file.py --input test_inputs/a10_apnea_minute57.npy
python cli/predict_file.py --input test_inputs/a10_normal_minute1.npy
python cli/predict_file.py --input test_inputs/a11_apnea_minute17.npy
python cli/predict_file.py --input test_inputs/a11_normal_minute0.npy
```
(Windows CMD: replace `/` with `\`)

## 2. Record-level screening (the strong demo)

Analyzes ALL 516 windows of an 8.6-hour overnight ECG and gives the clinical verdict:
```bash
python cli/eval_record.py --record a10    # -> APNEA SCREENED POSITIVE (true AHI 11.5/h)
python cli/eval_record.py --record a11    # -> APNEA SCREENED POSITIVE (true AHI 28.6/h)
```

## 3. Multi-algorithm comparison (reproduce the study)
```bash
python data/build_windows.py          # build windows from raw PhysioNet files
python train/compare_algorithms.py    # train all 7 algorithms + write report
python train/generate_report.py       # regenerate the full markdown report
```

## Notes
- Predictions come only from the trained network — no hardcoded outputs anywhere.
- `test_inputs/synthetic_demo/` contains synthetic ECG-like demo signals (labelled).
- Results are also saved to `prediction_result.json`.
