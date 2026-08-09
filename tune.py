import argparse
from anomaly_detector import tune, load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Tune threshold for Isolation Forest model')
    parser.add_argument('--data', required=True, help='Path to CSV data file.')
    parser.add_argument('--model', default='isolation_forest_model.pkl', help='Path to trained model file.')
    parser.add_argument('--config', default='config.yaml', help='Path to configuration YAML file.')
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    tune(args, config)


if __name__ == '__main__':
    main()
