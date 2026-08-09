import argparse
from anomaly_detector import predict, load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Predict anomalies with Isolation Forest')
    parser.add_argument('--data', required=True, help='Path to CSV data file.')
    parser.add_argument('--model', default='isolation_forest_model.pkl', help='Path to trained model file.')
    parser.add_argument('--output', default='detection_results.csv', help='Path to save prediction results.')
    parser.add_argument('--threshold', type=float, default=0.0, help='Threshold for anomaly decision.')
    parser.add_argument('--config', default='config.yaml', help='Path to configuration YAML file.')
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    predict(args, config)


if __name__ == '__main__':
    main()
