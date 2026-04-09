"""
engineer.py — Feature Engineering Pipeline
============================================
Builds all features from cleaned IPL match and delivery data.
All features are computed using ONLY information available BEFORE the match
to prevent data leakage.

Feature categories:
    1. Team ELO ratings (updated match-by-match)
    2. Rolling win rates (last 5 and 10 matches)
    3. Head-to-head win rates
    4. Venue-specific win rates
    5. Toss advantage at venue
    6. Player form (rolling batting/bowling averages)
    7. Season stage (group vs playoffs)
"""

import logging
from collections import defaultdict, deque
from typing import Dict, List

import numpy as np
import pandas as pd

from src.utils.elo import ELOEngine, PlayerELOEngine

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transforms raw IPL match history into an ML-ready feature matrix.

    Processes matches in CHRONOLOGICAL ORDER. For each match, features
    are built from historical data only (no future leakage).

    Usage:
        fe = FeatureEngineer(config)
        feature_df = fe.build(matches_df, batting_stats_df, bowling_stats_df)
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.windows = config["features"]["rolling_windows"]           # e.g. [5, 10]
        self.top_batters = config["features"]["top_batters"]           # e.g. 3
        self.top_bowlers = config["features"]["top_bowlers"]           # e.g. 3
        self.min_elo_matches = config["features"]["min_matches_for_elo"]

        # ELO engines
        self.team_elo = ELOEngine(
            initial_rating=config["elo"]["initial_rating"],
            k_factor=config["elo"]["k_factor"],
            home_advantage=config["elo"]["home_advantage"],
        )
        self.player_elo = PlayerELOEngine()

        # Rolling state stores  {team: deque of 1/0 outcomes}
        self._win_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max(self.windows)))

        # Venue stats  {(team, venue): [win, total]}
        self._venue_stats: Dict[tuple, List[int]] = defaultdict(lambda: [0, 0])

        # H2H stats  {(team_a, team_b): [wins_by_a, total]}
        self._h2h_stats: Dict[tuple, List[int]] = defaultdict(lambda: [0, 0])

        # Toss stats at venue  {(team, venue, decision): [win, total]}
        self._toss_venue_stats: Dict[tuple, List[int]] = defaultdict(lambda: [0, 0])

        # Match count per team (for ELO trust)
        self._match_count: Dict[str, int] = defaultdict(int)

        # Player rolling form  {player: deque of recent stat}
        self._batting_form: Dict[str, deque] = defaultdict(lambda: deque(maxlen=5))
        self._bowling_form: Dict[str, deque] = defaultdict(lambda: deque(maxlen=5))

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #

    def build(
        self,
        matches: pd.DataFrame,
        batting_stats: pd.DataFrame,
        bowling_stats: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build feature matrix from chronologically sorted matches.

        Args:
            matches:        Clean matches DataFrame (from IPLDataLoader).
            batting_stats:  Per-player per-match batting aggregates.
            bowling_stats:  Per-player per-match bowling aggregates.

        Returns:
            feature_df:  One row per match with all engineered features + target.
        """
        logger.info("Building feature matrix...")
        rows = []

        for _, match in matches.iterrows():
            team1 = match["team1"]
            team2 = match["team2"]
            winner = match["winner"]
            venue = match["venue"]
            season = match["season"]
            toss_winner = match["toss_winner"]
            toss_decision = match["toss_decision"]
            match_id = match["match_id"]

            # ── Snapshot features BEFORE updating state ────────────────
            row = {"match_id": match_id, "season": season, "team1_won": match["team1_won"]}

            # 1. ELO ratings
            row["team1_elo"] = self.team_elo.get_rating(team1)
            row["team2_elo"] = self.team_elo.get_rating(team2)
            row["elo_diff"] = row["team1_elo"] - row["team2_elo"]
            row["team1_win_prob_elo"] = self.team_elo.expected_win_prob(team1, team2, venue)

            # Trust ELO only after min matches
            row["team1_elo_trusted"] = int(self._match_count[team1] >= self.min_elo_matches)
            row["team2_elo_trusted"] = int(self._match_count[team2] >= self.min_elo_matches)

            # 2. Rolling win rates
            for window in self.windows:
                h1 = list(self._win_history[team1])[-window:]
                h2 = list(self._win_history[team2])[-window:]
                row[f"team1_win_rate_{window}"] = np.mean(h1) if h1 else 0.5
                row[f"team2_win_rate_{window}"] = np.mean(h2) if h2 else 0.5
                row[f"win_rate_diff_{window}"] = row[f"team1_win_rate_{window}"] - row[f"team2_win_rate_{window}"]

            # 3. Head-to-head
            h2h_key = tuple(sorted([team1, team2]))
            h2h = self._h2h_stats[h2h_key]
            if h2h[1] > 0:
                wins_t1 = h2h[0] if h2h_key[0] == team1 else h2h[1] - h2h[0]
                row["team1_h2h_win_rate"] = wins_t1 / h2h[1]
            else:
                row["team1_h2h_win_rate"] = 0.5
            row["h2h_total_matches"] = h2h[1]

            # 4. Venue win rates
            v1 = self._venue_stats[(team1, venue)]
            v2 = self._venue_stats[(team2, venue)]
            row["team1_venue_win_rate"] = v1[0] / v1[1] if v1[1] > 0 else 0.5
            row["team2_venue_win_rate"] = v2[0] / v2[1] if v2[1] > 0 else 0.5
            row["team1_venue_matches"] = v1[1]

            # 5. Toss advantage
            toss_key = (toss_winner, venue, toss_decision)
            ts = self._toss_venue_stats[toss_key]
            row["toss_win_rate_at_venue"] = ts[0] / ts[1] if ts[1] > 0 else 0.5
            row["team1_won_toss"] = int(toss_winner == team1)
            row["toss_decision_bat"] = int(toss_decision == "bat")

            # 6. Player form (top N batters/bowlers rolling avg)
            match_batting = batting_stats[batting_stats["match_id"] == match_id]
            match_bowling = bowling_stats[bowling_stats["match_id"] == match_id]

            row["team1_batting_form"] = self._get_team_batting_form(
                team1, match_batting, self.top_batters
            )
            row["team2_batting_form"] = self._get_team_batting_form(
                team2, match_batting, self.top_batters
            )
            row["team1_bowling_form"] = self._get_team_bowling_form(
                team1, match_bowling, self.top_bowlers
            )
            row["team2_bowling_form"] = self._get_team_bowling_form(
                team2, match_bowling, self.top_bowlers
            )

            # 7. Season stage
            row["is_playoff"] = int(self._is_playoff(match_id, matches))

            rows.append(row)

            # ── Update all state AFTER recording features ──────────────
            team1_won = match["team1_won"]
            team2_won = 1 - team1_won

            # Update ELO
            w, l = (team1, team2) if team1_won else (team2, team1)
            self.team_elo.update(w, l, home_team=team1, season=season)

            # Update rolling histories
            self._win_history[team1].append(team1_won)
            self._win_history[team2].append(team2_won)
            self._match_count[team1] += 1
            self._match_count[team2] += 1

            # Update venue stats
            self._venue_stats[(team1, venue)][1] += 1
            self._venue_stats[(team2, venue)][1] += 1
            if team1_won:
                self._venue_stats[(team1, venue)][0] += 1
            else:
                self._venue_stats[(team2, venue)][0] += 1

            # Update H2H
            self._h2h_stats[h2h_key][1] += 1
            if h2h_key[0] == winner:
                self._h2h_stats[h2h_key][0] += 1

            # Update toss stats
            self._toss_venue_stats[toss_key][1] += 1
            if toss_winner == winner:
                self._toss_venue_stats[toss_key][0] += 1

            # Update player form
            self._update_player_form(match_batting, match_bowling)

        feature_df = pd.DataFrame(rows)
        logger.info(f"Feature matrix: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns")
        return feature_df

    # ------------------------------------------------------------------ #
    #  Feature helpers                                                     #
    # ------------------------------------------------------------------ #

    def _get_team_batting_form(
        self, team: str, match_batting: pd.DataFrame, top_n: int
    ) -> float:
        """Average rolling batting rating of team's top N batters."""
        team_batters = match_batting[match_batting["batting_team"] == team]["batsman"].tolist() \
            if "batting_team" in match_batting.columns else []

        ratings = [
            np.mean(list(self._batting_form[p])) if self._batting_form[p] else 1500.0
            for p in team_batters
        ]
        if not ratings:
            return 1500.0
        return float(np.mean(sorted(ratings, reverse=True)[:top_n]))

    def _get_team_bowling_form(
        self, team: str, match_bowling: pd.DataFrame, top_n: int
    ) -> float:
        """Average rolling bowling rating of team's top N bowlers."""
        team_bowlers = match_bowling[match_bowling["bowling_team"] == team]["bowler"].tolist() \
            if "bowling_team" in match_bowling.columns else []

        ratings = [
            np.mean(list(self._bowling_form[p])) if self._bowling_form[p] else 1500.0
            for p in team_bowlers
        ]
        if not ratings:
            return 1500.0
        return float(np.mean(sorted(ratings, reverse=True)[:top_n]))

    def _update_player_form(
        self, batting: pd.DataFrame, bowling: pd.DataFrame
    ) -> None:
        """Update rolling player ELO after match."""
        for _, row in batting.iterrows():
            new_rating = self.player_elo.update_batsman(
                row["batsman"], int(row["runs"]), int(row["balls"])
            )
            self._batting_form[row["batsman"]].append(new_rating)

        for _, row in bowling.iterrows():
            new_rating = self.player_elo.update_bowler(
                row["bowler"], int(row["wickets"]),
                int(row["runs_conceded"]), float(row["overs"])
            )
            self._bowling_form[row["bowler"]].append(new_rating)

    @staticmethod
    def _is_playoff(match_id: int, matches: pd.DataFrame) -> bool:
        """
        Heuristic: last 4 matches of each season are playoffs.
        A more robust approach would parse match type from the dataset.
        """
        season_matches = matches[matches["season"] == matches.loc[matches["match_id"] == match_id, "season"].values[0]]
        season_ids = sorted(season_matches["match_id"].tolist())
        return match_id in season_ids[-4:]


# ------------------------------------------------------------------ #
#  Utilities                                                           #
# ------------------------------------------------------------------ #

def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return feature column names (excludes metadata and target)."""
    exclude = {"match_id", "season", "team1_won"}
    return [c for c in df.columns if c not in exclude]
