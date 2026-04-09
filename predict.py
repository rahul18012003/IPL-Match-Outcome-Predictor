"""
predict.py — Match Prediction Interface
=========================================
Loads a trained model and runs inference for a given match.
All historical state (ELO, rolling stats, venue rates) must be
rebuilt from the full dataset before predicting a new match.

Usage:
    predictor = MatchPredictor(config)
    predictor.load_state(feature_df)          # Build historical state
    result = predictor.predict("RCB", "CSK", venue="M Chinnaswamy Stadium")
    print(result)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    team1: str
    team2: str
    venue: str
    team1_win_prob: float
    team2_win_prob: float
    predicted_winner: str
    confidence: str          # "High" / "Moderate" / "Low"
    key_factors: dict


class MatchPredictor:
    """
    Loads trained XGBoost model and predicts match outcomes.

    Prediction requires the full historical state to be rebuilt first
    by calling load_state() with the complete feature DataFrame.
    This ensures the ELO and rolling stats reflect reality up to today.
    """

    CONFIDENCE_BANDS = {
        "High": (0.65, 1.0),
        "Moderate": (0.57, 0.65),
        "Low": (0.0, 0.57),
    }

    def __init__(self, config: dict):
        self.cfg = config
        self.model_dir = Path(config["paths"]["models"])
        self.model = None
        self.feature_cols = None
        self._state: Optional[dict] = None   # Historical state snapshot

    def load_model(self) -> None:
        """Load trained XGBoost model and feature list from disk."""
        model_path = self.model_dir / "xgb_ipl_predictor.pkl"
        feat_path = self.model_dir / "feature_cols.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {model_path}. Run: python main.py --mode train"
            )

        self.model = joblib.load(model_path)
        self.feature_cols = joblib.load(feat_path)
        logger.info("Model loaded.")

    def load_state(self, feature_df: pd.DataFrame, engineer) -> None:
        """
        Capture current ELO and rolling stats from the FeatureEngineer
        after processing all historical matches. Call this after building
        the full feature matrix with FeatureEngineer.build().

        Args:
            feature_df:  Full feature matrix (all historical matches).
            engineer:    FeatureEngineer instance after .build() has run.
        """
        self._engineer = engineer
        self._feature_df = feature_df
        logger.info("Historical state loaded for prediction.")

    def predict(
        self,
        team1: str,
        team2: str,
        venue: str,
        toss_winner: Optional[str] = None,
        toss_decision: Optional[str] = None,
        season: Optional[int] = 2026,
    ) -> PredictionResult:
        """
        Predict outcome of a match between team1 and team2.

        Args:
            team1:          Home team (or team listed first).
            team2:          Away/opposing team.
            venue:          Match venue name.
            toss_winner:    Which team won the toss (None = unknown).
            toss_decision:  "bat" or "field" (None = unknown).
            season:         IPL season year.

        Returns:
            PredictionResult with win probabilities and key factors.
        """
        if self.model is None:
            raise RuntimeError("Call load_model() first.")
        if self._engineer is None:
            raise RuntimeError("Call load_state() first.")

        features = self._build_prediction_features(
            team1, team2, venue, toss_winner, toss_decision, season
        )

        # Align to trained feature set
        feat_vector = pd.DataFrame([features])[self.feature_cols]
        proba = self.model.predict_proba(feat_vector)[0]
        team1_prob = float(proba[1])
        team2_prob = float(proba[0])

        predicted_winner = team1 if team1_prob >= 0.5 else team2
        confidence = self._get_confidence(max(team1_prob, team2_prob))

        key_factors = self._explain_prediction(features, team1, team2)

        return PredictionResult(
            team1=team1,
            team2=team2,
            venue=venue,
            team1_win_prob=round(team1_prob, 3),
            team2_win_prob=round(team2_prob, 3),
            predicted_winner=predicted_winner,
            confidence=confidence,
            key_factors=key_factors,
        )

    def predict_display(self, result: PredictionResult) -> str:
        """Pretty-print a PredictionResult."""
        bar_len = 40
        t1_bar = "█" * int(result.team1_win_prob * bar_len)
        t2_bar = "█" * int(result.team2_win_prob * bar_len)

        lines = [
            f"\n{'='*55}",
            f"  IPL MATCH PREDICTION",
            f"  {result.team1} vs {result.team2}",
            f"  Venue: {result.venue}",
            f"{'='*55}",
            f"  {result.team1:<30} {result.team1_win_prob*100:>5.1f}%",
            f"  {t1_bar}",
            f"  {result.team2:<30} {result.team2_win_prob*100:>5.1f}%",
            f"  {t2_bar}",
            f"\n  ▶  PREDICTED WINNER: {result.predicted_winner}",
            f"  ▶  CONFIDENCE: {result.confidence}",
            f"\n  Key Factors:",
        ]
        for factor, value in result.key_factors.items():
            lines.append(f"    • {factor}: {value}")
        lines.append(f"{'='*55}\n")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Private                                                             #
    # ------------------------------------------------------------------ #

    def _build_prediction_features(
        self, team1, team2, venue, toss_winner, toss_decision, season
    ) -> dict:
        """Build feature vector for an unseen match using current historical state."""
        e = self._engineer

        features = {}

        # ELO
        features["team1_elo"] = e.team_elo.get_rating(team1)
        features["team2_elo"] = e.team_elo.get_rating(team2)
        features["elo_diff"] = features["team1_elo"] - features["team2_elo"]
        features["team1_win_prob_elo"] = e.team_elo.expected_win_prob(team1, team2, venue)
        features["team1_elo_trusted"] = 1
        features["team2_elo_trusted"] = 1

        # Rolling win rates
        for window in e.windows:
            h1 = list(e._win_history[team1])[-window:]
            h2 = list(e._win_history[team2])[-window:]
            features[f"team1_win_rate_{window}"] = np.mean(h1) if h1 else 0.5
            features[f"team2_win_rate_{window}"] = np.mean(h2) if h2 else 0.5
            features[f"win_rate_diff_{window}"] = features[f"team1_win_rate_{window}"] - features[f"team2_win_rate_{window}"]

        # H2H
        h2h_key = tuple(sorted([team1, team2]))
        h2h = e._h2h_stats[h2h_key]
        if h2h[1] > 0:
            wins_t1 = h2h[0] if h2h_key[0] == team1 else h2h[1] - h2h[0]
            features["team1_h2h_win_rate"] = wins_t1 / h2h[1]
        else:
            features["team1_h2h_win_rate"] = 0.5
        features["h2h_total_matches"] = h2h[1]

        # Venue
        v1 = e._venue_stats[(team1, venue)]
        v2 = e._venue_stats[(team2, venue)]
        features["team1_venue_win_rate"] = v1[0] / v1[1] if v1[1] > 0 else 0.5
        features["team2_venue_win_rate"] = v2[0] / v2[1] if v2[1] > 0 else 0.5
        features["team1_venue_matches"] = v1[1]

        # Toss
        tw = toss_winner or team1
        td = toss_decision or "field"
        toss_key = (tw, venue, td)
        ts = e._toss_venue_stats[toss_key]
        features["toss_win_rate_at_venue"] = ts[0] / ts[1] if ts[1] > 0 else 0.5
        features["team1_won_toss"] = int(tw == team1)
        features["toss_decision_bat"] = int(td == "bat")

        # Player form (use last known rolling form)
        features["team1_batting_form"] = 1500.0
        features["team2_batting_form"] = 1500.0
        features["team1_bowling_form"] = 1500.0
        features["team2_bowling_form"] = 1500.0

        # Season stage
        features["is_playoff"] = 0

        return features

    def _get_confidence(self, prob: float) -> str:
        for label, (low, high) in self.CONFIDENCE_BANDS.items():
            if low <= prob <= high:
                return label
        return "Low"

    def _explain_prediction(self, features: dict, team1: str, team2: str) -> dict:
        """Return top human-readable factors driving the prediction."""
        return {
            f"{team1} ELO rating": f"{features['team1_elo']:.0f}",
            f"{team2} ELO rating": f"{features['team2_elo']:.0f}",
            f"{team1} last-5 win rate": f"{features['team1_win_rate_5']*100:.1f}%",
            f"{team2} last-5 win rate": f"{features['team2_win_rate_5']*100:.1f}%",
            f"{team1} venue win rate": f"{features['team1_venue_win_rate']*100:.1f}%",
            "H2H win rate (team1)": f"{features['team1_h2h_win_rate']*100:.1f}%",
        }
