"""Train, score, and tune an Isolation Forest network anomaly detector."""

import argparse
import os
from datetime import datetime, timezone
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")  # Allow plots to be generated on servers without a desktop display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(data_path: str, features: list[str]) -> pd.DataFrame:
    """Read the CSV and validate that all configured features exist."""
    frame = pd.read_csv(data_path)
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(sorted(missing))}")
    return frame


def feature_values(frame: pd.DataFrame, features: list[str], medians: Optional[pd.Series] = None) -> tuple[np.ndarray, pd.Series]:
    """Convert selected columns to numeric values and fill missing values safely."""
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    if medians is None:
        medians = numeric.median().fillna(0)
    return numeric.fillna(medians).to_numpy(dtype=float), medians


def labels(frame: pd.DataFrame) -> Optional[np.ndarray]:
    return frame["label"].astype(int).to_numpy() if "label" in frame.columns else None


def threshold_metrics(scores: np.ndarray, truth: np.ndarray, thresholds: list[float]) -> list[dict]:
    rows = []
    for threshold in thresholds:
        predicted = (scores < threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0
        )
        rows.append({"threshold": threshold, "precision": precision, "recall": recall, "f1_score": f1})
    return rows


def plot_thresholds(results: list[dict], output_path: str) -> None:
    x = [row["threshold"] for row in results]
    plt.figure(figsize=(9, 5))
    for key, label in [("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-score")]:
        plt.plot(x, [row[key] for row in results], marker="o", label=label)
    plt.xlabel("Anomaly-score threshold")
    plt.ylabel("Score")
    plt.title("Precision, recall, and F1-score by threshold")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def print_summary(predicted: np.ndarray, scores: np.ndarray, truth: Optional[np.ndarray], threshold: float) -> None:
    count = int(predicted.sum())
    print("\nDetection summary")
    print(f"  Total samples: {len(predicted):,}")
    print(f"  Anomalies detected: {count:,}")
    print(f"  Anomaly rate: {count / len(predicted):.2%}")
    print(f"  Threshold: {threshold}")
    print(f"  Score range: {scores.min():.4f} to {scores.max():.4f}")
    if truth is not None:
        p, r, f1, _ = precision_recall_fscore_support(truth, predicted, average="binary", zero_division=0)
        print(f"  Precision: {p:.4f} | Recall: {r:.4f} | F1-score: {f1:.4f}")


def train(args: argparse.Namespace, config: dict) -> None:
    features = config["features"]
    frame = load_data(args.data, features)
    y = labels(frame)
    # Split before fitting imputers/scaler so the held-out test set is never used in preprocessing.
    train_frame, test_frame = train_test_split(
        frame, test_size=config.get("test_size", 0.2), random_state=config["random_state"],
        stratify=y if y is not None else None,
    )
    x_train, medians = feature_values(train_frame, features)
    x_test, _ = feature_values(test_frame, features, medians)
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)

    model = IsolationForest(n_estimators=config["n_estimators"], contamination=config["contamination"], random_state=config["random_state"])
    model.fit(x_train)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    joblib.dump(model, args.output)
    joblib.dump(scaler, config.get("scaler_path", "standard_scaler.pkl"))
    joblib.dump(medians, config.get("median_path", "feature_medians.pkl"))

    scores = model.decision_function(x_test)
    truth = labels(test_frame)
    results = threshold_metrics(scores, truth, config["thresholds"]) if truth is not None else []
    if results:
        plot_thresholds(results, config.get("plot_path", "precision_recall_thresholds.png"))
        best = max(results, key=lambda row: row["f1_score"])
    else:
        best = {"threshold": 0.0, "precision": 0, "recall": 0, "f1_score": 0}

    print("+==========================================================+")
    print("| ANOMALY DETECTION SYSTEM v1.0                            |")
    print("+==========================================================+")
    print("Training Isolation Forest...")
    print(f"  Samples: {len(frame):,}\n  Features: {len(features)}\n  Contamination: {config['contamination']}")
    print("Model trained successfully!")
    print(f"Model saved: {args.output}\nScaler saved: {config.get('scaler_path', 'standard_scaler.pkl')}")
    print_summary((scores < best["threshold"]).astype(int), scores, truth, best["threshold"])
    if results:
        print(f"Best validation threshold: {best['threshold']} (F1={best['f1_score']:.4f})")


def predict(args: argparse.Namespace, config: dict) -> None:
    features = config["features"]
    frame = load_data(args.data, features)
    medians = joblib.load(config.get("median_path", "feature_medians.pkl"))
    values, _ = feature_values(frame, features, medians)
    scaler = joblib.load(config.get("scaler_path", "standard_scaler.pkl"))
    scores = joblib.load(args.model).decision_function(scaler.transform(values))
    predicted = (scores < args.threshold).astype(int)
    output = frame.copy()
    output.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    output["anomaly_score"], output["is_anomaly"] = scores, predicted
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output.to_csv(args.output, index=False)
    print_summary(predicted, scores, labels(frame), args.threshold)
    print(f"Results saved: {args.output}")


def tune(args: argparse.Namespace, config: dict) -> None:
    frame = load_data(args.data, config["features"])
    truth = labels(frame)
    if truth is None:
        raise ValueError("Threshold tuning requires a 'label' column with 0=normal and 1=anomaly.")
    medians = joblib.load(config.get("median_path", "feature_medians.pkl"))
    values, _ = feature_values(frame, config["features"], medians)
    scores = joblib.load(args.model).decision_function(joblib.load(config.get("scaler_path", "standard_scaler.pkl")).transform(values))
    results = threshold_metrics(scores, truth, config["thresholds"])
    plot_thresholds(results, config.get("plot_path", "precision_recall_thresholds.png"))
    print("Threshold tuning completed.")
    for row in results:
        print(f"Threshold {row['threshold']:>5}: Precision={row['precision']:.4f}, Recall={row['recall']:.4f}, F1={row['f1_score']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolation Forest anomaly detector")
    parser.add_argument("--mode", required=True, choices=["train", "predict", "tune"])
    parser.add_argument("--data", required=True, help="CSV dataset path")
    parser.add_argument("--model", default="isolation_forest_model.pkl")
    parser.add_argument("--output", default="detection_results.csv")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def main() -> None:
    args, config = parse_args(), None
    config = load_config(args.config)
    {"train": train, "predict": predict, "tune": tune}[args.mode](args, config)


if __name__ == "__main__":
    main()
