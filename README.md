# Isolation Forest Anomaly Detector

## Overview

This repository contains an anomaly detection system using `IsolationForest` from scikit-learn.

## Files

- `anomaly_detector.py`: main script for training, prediction, and tuning.
- `config.yaml`: model and preprocessing parameters.
- `sample_data/`: placeholder for training and testing CSV files.
- `README.md`: usage instructions.
- `evaluation.py`: Task 3 metrics, confusion matrix, robustness check, and HTML report generator.
- `ROBUSTNESS.md`: limitations and improvement notes for the robustness test.

## Requirements

- pandas
- numpy
- scikit-learn
- matplotlib
- joblib

## Dataset

This project uses the UNSW-NB15 training and testing CSV files. The large CSV files are deliberately excluded from GitHub with `.gitignore`; download the dataset separately and place the files in `data/` as `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`.

## Usage

Train model:

```bash
python anomaly_detector.py --mode train --data data/UNSW_NB15_training-set.csv --output isolation_forest_model.pkl
```

Predict:

```bash
python anomaly_detector.py --mode predict --data data/UNSW_NB15_testing-set.csv --model isolation_forest_model.pkl --output detection_results.csv --threshold 0.0
```

Tune threshold:

```bash
python anomaly_detector.py --mode tune --data data/UNSW_NB15_testing-set.csv --model isolation_forest_model.pkl
```

## Task 3: evaluation and robustness

After training, generate the metrics, confusion matrix, threshold plot, robustness result, and HTML report:

```bash
python evaluation.py --data data/UNSW_NB15_testing-set.csv --model isolation_forest_model.pkl --output-dir evaluation_output
```

Open `evaluation_output/evaluation_report.html` in a browser. It is a submission-ready HTML report and includes the operational alert-fatigue recommendation. The test expects UNSW-NB15's `label` convention: `0` for normal and `1` for anomaly.

If you want to add sample files for quick reuse, place them in `sample_data/` and update the command paths accordingly.

## Notes

- The script selects numerical features and uses `StandardScaler`.
- Missing values are filled with medians learned from the training split only.
- Model, scaler, and training medians are saved for reuse.
