"""Evaluate the saved anomaly detector and produce Task 3 evidence files."""

import argparse
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support

from anomaly_detector import feature_values, labels, load_config, load_data, plot_thresholds, threshold_metrics


def calculate_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="binary", zero_division=0)
    total = len(truth)
    return {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn), "accuracy": (tp + tn) / total,
        "precision": precision, "recall": recall, "f1_score": f1, "false_positive_rate": fp / (fp + tn) if fp + tn else 0,
    }


def save_confusion_matrix(truth: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=["Normal", "Anomaly"])
    display.plot(cmap="Blues", values_format=",d")
    plt.title("Isolation Forest confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def evasion_test(model, scaled_values: np.ndarray, predicted: np.ndarray, truth: np.ndarray, threshold: float, seed: int) -> dict:
    """Apply 10% noise and small scaling changes only to known anomalies."""
    anomaly_mask = truth == 1
    original = scaled_values[anomaly_mask]
    if len(original) == 0:
        return {"tested": 0, "still_detected": 0, "evasion_success_rate": 0, "status": "NOT AVAILABLE"}
    rng = np.random.default_rng(seed)
    perturbation = rng.uniform(-0.10, 0.10, size=original.shape)
    perturbed = original * (1 + perturbation) * rng.choice([0.9, 1.1], size=(len(original), 1))
    still_detected = int((model.decision_function(perturbed) < threshold).sum())
    detection_rate = still_detected / len(original)
    return {
        "tested": len(original), "still_detected": still_detected,
        "evasion_success_rate": 1 - detection_rate,
        "status": "ROBUST" if detection_rate > 0.80 else "FRAGILE" if detection_rate < 0.50 else "MODERATE",
    }


def make_html_report(path: Path, data_path: str, metrics: dict, evasion: dict, threshold_rows: list[dict], threshold: float) -> None:
    best = max(threshold_rows, key=lambda row: row["f1_score"])
    anomaly_rate = (metrics["tp"] + metrics["fp"]) / (metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"])
    alerts_day = round(anomaly_rate * 10_000)
    drift_note = "Compare Week 1 and Week 4 anomaly rates; retrain if the change exceeds 20%."
    table = "".join(f"<tr><td>{row['threshold']}</td><td>{row['precision']:.2%}</td><td>{row['recall']:.2%}</td><td>{row['f1_score']:.2%}</td></tr>" for row in threshold_rows)
    recommendation = "raise the threshold to reduce analyst load" if alerts_day > 50 else "retain the current threshold and monitor alert quality"
    path.write_text(f"""<!doctype html><html><head><meta charset='utf-8'><title>Model Evaluation Report</title>
<style>body{{font-family:Arial,sans-serif;max-width:900px;margin:36px auto;line-height:1.5;color:#172033}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd4df;padding:8px;text-align:left}}th{{background:#eaf2fb}}.metric{{display:inline-block;margin:8px 18px 8px 0}}</style></head><body>
<h1>Isolation Forest Evaluation Report</h1><p><b>Dataset:</b> {data_path} &nbsp; <b>Decision threshold:</b> {threshold}</p>
<h2>Standard evaluation</h2><p><span class='metric'><b>Accuracy</b><br>{metrics['accuracy']:.2%}</span><span class='metric'><b>Precision</b><br>{metrics['precision']:.2%}</span><span class='metric'><b>Recall</b><br>{metrics['recall']:.2%}</span><span class='metric'><b>F1-score</b><br>{metrics['f1_score']:.2%}</span><span class='metric'><b>False-positive rate</b><br>{metrics['false_positive_rate']:.2%}</span></p>
<p>TP={metrics['tp']:,}, FP={metrics['fp']:,}, TN={metrics['tn']:,}, FN={metrics['fn']:,}. The model catches {metrics['recall']:.1%} of labelled attacks and produces {metrics['false_positive_rate']:.1%} false alarms among normal events.</p><img src='confusion_matrix.png' alt='Confusion matrix' width='550'>
<h2>Threshold analysis</h2><img src='precision_recall_thresholds.png' alt='Threshold plot' width='650'><table><tr><th>Threshold</th><th>Precision</th><th>Recall</th><th>F1-score</th></tr>{table}</table><p>Best F1 threshold is <b>{best['threshold']}</b> ({best['f1_score']:.2%}).</p>
<h2>Robustness check</h2><p>Known anomalies were modified using ±10% feature noise and a 0.9/1.1 scale factor. {evasion['still_detected']:,} of {evasion['tested']:,} perturbed anomalies remained detected. Evasion success rate: <b>{evasion['evasion_success_rate']:.2%}</b>. Status: <b>{evasion['status']}</b>.</p>
<h2>Operational considerations</h2><p>At the observed alert rate, this deployment would create about <b>{alerts_day:,} alerts/day</b> for 10,000 events. Recommendation: {recommendation}. {drift_note}</p>
<p><small>Limitations: labelled attacks may not represent future threats; simple perturbations are not a complete adversarial-security test.</small></p></body></html>""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate anomaly detector performance and robustness")
    parser.add_argument("--data", required=True, help="Labelled evaluation CSV (label: 0 normal, 1 anomaly)")
    parser.add_argument("--model", default="isolation_forest_model.pkl")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default="evaluation_output")
    args = parser.parse_args()
    config = load_config(args.config)
    frame = load_data(args.data, config["features"])
    truth = labels(frame)
    if truth is None:
        raise ValueError("Evaluation requires a label column with 0=normal and 1=anomaly.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values, _ = feature_values(frame, config["features"], joblib.load(config.get("median_path", "feature_medians.pkl")))
    scaled = joblib.load(config.get("scaler_path", "standard_scaler.pkl")).transform(values)
    model = joblib.load(args.model)
    scores = model.decision_function(scaled)
    predicted = (scores < args.threshold).astype(int)
    metrics = calculate_metrics(truth, predicted)
    rows = threshold_metrics(scores, truth, config["thresholds"])
    save_confusion_matrix(truth, predicted, output_dir / "confusion_matrix.png")
    plot_thresholds(rows, str(output_dir / "precision_recall_thresholds.png"))
    evasion = evasion_test(model, scaled, predicted, truth, args.threshold, config["random_state"])
    pd.DataFrame(rows).to_csv(output_dir / "threshold_metrics.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False)
    make_html_report(output_dir / "evaluation_report.html", args.data, metrics, evasion, rows, args.threshold)
    print("+==========================================================+")
    print("| MODEL EVALUATION REPORT                                  |")
    print("+==========================================================+")
    for key, value in metrics.items(): print(f"{key.replace('_', ' ').title()}: {value:.2%}" if isinstance(value, float) else f"{key.upper()}: {value:,}")
    print(f"Evasion success rate: {evasion['evasion_success_rate']:.2%} | Status: {evasion['status']}")
    print(f"Report written to: {output_dir / 'evaluation_report.html'}")


if __name__ == "__main__":
    main()
