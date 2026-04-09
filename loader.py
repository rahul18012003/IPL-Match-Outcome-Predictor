"""
loader.py — Data Ingestion & Cleaning
======================================
Loads the Kaggle IPL dataset (matches.csv + deliveries.csv),
standardises team names across seasons (teams were renamed),
and returns clean DataFrames ready for feature engineering.

Data source: https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020
"""

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Team name aliases — IPL teams were renamed/relocated over the years #
# ------------------------------------------------------------------ #
TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Pune Warriors": "Rising Pune Supergiants",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

# Columns to keep from matches.csv
MATCH_COLS = [
    "id", "season", "city", "date", "team1", "team2",
    "toss_winner", "toss_decision", "result",
    "winner", "venue", "player_of_match",
]

# Columns to keep from deliveries.csv
DELIVERY_COLS = [
    "match_id", "inning", "batting_team", "bowling_team",
    "over", "ball", "batsman", "bowler",
    "batsman_runs", "extra_runs", "total_runs",
    "player_dismissed", "dismissal_kind",
]


class IPLDataLoader:
    """
    Loads and cleans IPL historical data.

    Usage:
        loader = IPLDataLoader("data/raw/matches.csv", "data/raw/deliveries.csv")
        matches, deliveries = loader.load()
    """

    def __init__(self, matches_path: str, deliveries_path: str):
        self.matches_path = Path(matches_path)
        self.deliveries_path = Path(deliveries_path)

    def load(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main entry point. Returns (matches_df, deliveries_df).
        Both DataFrames are cleaned and have standardised team names.
        """
        logger.info("Loading IPL data...")
        matches = self._load_matches()
        deliveries = self._load_deliveries()
        deliveries = self._merge_season(matches, deliveries)
        logger.info(
            f"Loaded {len(matches)} matches ({matches['season'].min()}–{matches['season'].max()}) "
            f"and {len(deliveries):,} ball-by-ball records."
        )
        return matches, deliveries

    # ------------------------------------------------------------------ #
    #  Private                                                             #
    # ------------------------------------------------------------------ #

    def _load_matches(self) -> pd.DataFrame:
        df = pd.read_csv(self.matches_path, usecols=lambda c: c in MATCH_COLS)

        # Standardise column names across dataset versions
        df = df.rename(columns={"id": "match_id"})

        # Parse date
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

        # Normalise team names
        for col in ["team1", "team2", "toss_winner", "winner"]:
            if col in df.columns:
                df[col] = df[col].replace(TEAM_NAME_MAP)

        # Drop no-result matches (rain, etc.) — they carry no outcome signal
        df = df[df["result"] != "no result"].copy()

        # Binary target: did team1 win?
        df["team1_won"] = (df["winner"] == df["team1"]).astype(int)

        # Season as int
        df["season"] = df["season"].astype(int)

        df = df.sort_values("date").reset_index(drop=True)
        return df

    def _load_deliveries(self) -> pd.DataFrame:
        df = pd.read_csv(self.deliveries_path, usecols=lambda c: c in DELIVERY_COLS)

        # Normalise team names
        for col in ["batting_team", "bowling_team"]:
            if col in df.columns:
                df[col] = df[col].replace(TEAM_NAME_MAP)

        return df

    def _merge_season(self, matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
        """Attach season year to deliveries for time-aware filtering."""
        season_map = matches.set_index("match_id")["season"].to_dict()
        deliveries["season"] = deliveries["match_id"].map(season_map)
        return deliveries.dropna(subset=["season"])


def get_player_match_stats(deliveries: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate deliveries into per-player per-match batting and bowling stats.

    Returns:
        batting_stats:  [match_id, batsman, runs, balls, dismissal]
        bowling_stats:  [match_id, bowler, wickets, runs_conceded, overs]
    """
    # --- Batting ---
    batting = (
        deliveries.groupby(["match_id", "batsman"])
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("ball", "count"),
        )
        .reset_index()
    )

    # Dismissals — a player can only be out once per innings
    dismissed = (
        deliveries[deliveries["player_dismissed"].notna()]
        .groupby(["match_id", "player_dismissed"])
        .size()
        .reset_index()
        .rename(columns={"player_dismissed": "batsman", 0: "dismissed"})
    )
    dismissed["dismissed"] = 1
    batting = batting.merge(dismissed, on=["match_id", "batsman"], how="left")
    batting["dismissed"] = batting["dismissed"].fillna(0).astype(int)

    # --- Bowling ---
    # Exclude wides and no-balls from wicket count
    wicket_kinds = {
        "caught", "bowled", "lbw", "stumped",
        "caught and bowled", "hit wicket",
    }
    deliveries["is_wicket"] = deliveries["dismissal_kind"].isin(wicket_kinds).astype(int)

    bowling = (
        deliveries.groupby(["match_id", "bowler"])
        .agg(
            wickets=("is_wicket", "sum"),
            runs_conceded=("total_runs", "sum"),
            balls_bowled=("ball", "count"),
        )
        .reset_index()
    )
    bowling["overs"] = bowling["balls_bowled"] / 6.0

    return batting, bowling
