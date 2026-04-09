"""
main.py — Entry Point
======================
Orchestrates the full pipeline: data loading → feature engineering → train/predict.

Usage:
    # Train the model
    python main.py --mode train

    # Cross-validate (no final model saved)
    python main.py --mode cv

    # Predict a match
    python main.py --mode predict \\
        --team1 "Royal Challengers Bengaluru" \\
        --team2 "Chennai Super Kings" \\
        --venue "M Chinnaswamy Stadium" \\
        --toss_winner "Royal Challengers Bengaluru" \\
        --toss_decision field
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

from src.data.loader import IPLDataLoader, get_player_match_stats
from src.features.engineer import FeatureEngineer
from src.models.predict import MatchPredictor
from src.models.train import IPLModelTrainer

# ── Logging ────────────────────────────────────────────────────────────── #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_features(config: dict):
    """Shared pipeline: load data → engineer features."""
    loader = IPLDataLoader(
        config["paths"]["raw_matches"],
        config["paths"]["raw_deliveries"],
    )
    matches, deliveries = loader.load()
    batting_stats, bowling_stats = get_player_match_stats(deliveries)

    engineer = FeatureEngineer(config)
    feature_df = engineer.build(matches, batting_stats, bowling_stats)

    return feature_df, engineer


def run_train(config: dict) -> None:
    logger.info("=== MODE: TRAIN ===")
    feature_df, _ = build_features(config)

    trainer = IPLModelTrainer(config)
    metrics = trainer.train(feature_df)

    print("\n" + "="*45)
    print("  FINAL TEST SET METRICS")
    print("="*45)
    for k, v in metrics.items():
        print(f"  {k:<15} {v}")
    print("="*45 + "\n")


def run_cv(config: dict) -> None:
    logger.info("=== MODE: CROSS-VALIDATION ===")
    feature_df, _ = build_features(config)

    trainer = IPLModelTrainer(config)
    results = trainer.cross_validate(feature_df)
    print("\nCross-Validation Results:")
    print(results.to_string(index=False))


def run_predict(config: dict, args: argparse.Namespace) -> None:
    logger.info("=== MODE: PREDICT ===")
    feature_df, engineer = build_features(config)

    predictor = MatchPredictor(config)
    predictor.load_model()
    predictor.load_state(feature_df, engineer)

    result = predictor.predict(
        team1=args.team1,
        team2=args.team2,
        venue=args.venue,
        toss_winner=args.toss_winner,
        toss_decision=args.toss_decision,
    )
    print(predictor.predict_display(result))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IPL Match Outcome Predictor")
    parser.add_argument("--mode", choices=["train", "cv", "predict"], required=True)
    parser.add_argument("--team1", type=str, default=None)
    parser.add_argument("--team2", type=str, default=None)
    parser.add_argument("--venue", type=str, default=None)
    parser.add_argument("--toss_winner", type=str, default=None)
    parser.add_argument("--toss_decision", choices=["bat", "field"], default=None)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.mode == "train":
        run_train(config)

    elif args.mode == "cv":
        run_cv(config)

    elif args.mode == "predict":
        if not all([args.team1, args.team2, args.venue]):
            print("Error: --team1, --team2, and --venue are required for predict mode.")
            sys.exit(1)
        run_predict(config, args)


if __name__ == "__main__":
    main()
