"""
elo.py — ELO Rating Engine
===========================
Implements ELO ratings for IPL teams and individual players.

ELO is a zero-sum rating system. After each match:
- Winner gains points proportional to how unexpected the win was.
- Loser loses the same number of points.

Key formula:
    E_a = 1 / (1 + 10^((R_b - R_a) / 400))   ← Expected win probability for team A
    R_a_new = R_a + K * (S_a - E_a)            ← Updated rating
    where S_a = 1 (win), 0 (loss), 0.5 (draw/NR)
"""

from typing import Dict, Tuple


class ELOEngine:
    """
    Tracks ELO ratings for IPL teams across seasons.
    Ratings persist across seasons but decay slightly at season start
    to account for squad changes and year-to-year uncertainty.
    """

    def __init__(
        self,
        initial_rating: float = 1500.0,
        k_factor: float = 32.0,
        home_advantage: float = 50.0,
        season_decay: float = 0.05,
    ):
        """
        Args:
            initial_rating:   Starting ELO for all teams.
            k_factor:         Max ELO change per match. Higher = more volatile.
            home_advantage:   ELO points added to home team's effective rating.
            season_decay:     Fraction by which ratings regress to mean each season.
                              Accounts for squad rebuilds. 0.05 = 5% regression.
        """
        self.initial_rating = initial_rating
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.season_decay = season_decay
        self.ratings: Dict[str, float] = {}
        self._current_season: int = -1

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def get_rating(self, team: str) -> float:
        """Return current ELO rating for a team. Initialises if unknown."""
        return self.ratings.get(team, self.initial_rating)

    def expected_win_prob(self, team_a: str, team_b: str, home_team: str = None) -> float:
        """
        Return team_a's expected win probability against team_b.
        If home_team is provided, applies home advantage boost.
        """
        r_a = self.get_rating(team_a)
        r_b = self.get_rating(team_b)

        if home_team == team_a:
            r_a += self.home_advantage
        elif home_team == team_b:
            r_b += self.home_advantage

        return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))

    def update(
        self,
        winner: str,
        loser: str,
        home_team: str = None,
        no_result: bool = False,
        season: int = None,
    ) -> Tuple[float, float]:
        """
        Update ELO ratings after a match.

        Args:
            winner:     Winning team name.
            loser:      Losing team name.
            home_team:  Venue home team (for home advantage calc).
            no_result:  If True, treat as 0.5-0.5 (rain, etc.)
            season:     Current IPL season year. Triggers decay on new season.

        Returns:
            (new_winner_rating, new_loser_rating)
        """
        # Apply season decay when a new season starts
        if season is not None and season != self._current_season:
            self._apply_season_decay()
            self._current_season = season

        r_winner = self.get_rating(winner)
        r_loser = self.get_rating(loser)

        # Apply home advantage to expected probabilities
        r_winner_adj = r_winner + (self.home_advantage if home_team == winner else 0)
        r_loser_adj = r_loser + (self.home_advantage if home_team == loser else 0)

        e_winner = 1.0 / (1.0 + 10 ** ((r_loser_adj - r_winner_adj) / 400.0))
        e_loser = 1.0 - e_winner

        s_winner = 0.5 if no_result else 1.0
        s_loser = 0.5 if no_result else 0.0

        self.ratings[winner] = r_winner + self.k_factor * (s_winner - e_winner)
        self.ratings[loser] = r_loser + self.k_factor * (s_loser - e_loser)

        return self.ratings[winner], self.ratings[loser]

    def snapshot(self) -> Dict[str, float]:
        """Return copy of current ratings dict."""
        return dict(self.ratings)

    # ------------------------------------------------------------------ #
    #  Private                                                             #
    # ------------------------------------------------------------------ #

    def _apply_season_decay(self) -> None:
        """
        Regress all ratings toward the initial mean at season start.
        Simulates uncertainty from squad changes and coaching reshuffles.
        """
        for team in self.ratings:
            self.ratings[team] = (
                self.ratings[team] * (1 - self.season_decay)
                + self.initial_rating * self.season_decay
            )


class PlayerELOEngine:
    """
    Tracks individual player ELO ratings by role (batsman/bowler).
    Separate ELO per player per opposition team to capture matchup-specific form.
    Uses simpler per-match contribution instead of win/loss signal.
    """

    def __init__(self, initial_rating: float = 1500.0, k_factor: float = 16.0):
        self.initial_rating = initial_rating
        self.k_factor = k_factor
        # {player_name: float}
        self.batting_ratings: Dict[str, float] = {}
        self.bowling_ratings: Dict[str, float] = {}

    def get_batting_rating(self, player: str) -> float:
        return self.batting_ratings.get(player, self.initial_rating)

    def get_bowling_rating(self, player: str) -> float:
        return self.bowling_ratings.get(player, self.initial_rating)

    def update_batsman(self, player: str, runs: int, balls: int) -> float:
        """
        Update batter ELO based on innings performance.
        Expected performance baseline: 30 runs off 25 balls (SR=120).
        """
        if balls == 0:
            return self.get_batting_rating(player)

        strike_rate = (runs / balls) * 100
        # Normalised score: 1.0 = exactly at baseline, >1 = above, <1 = below
        actual = min((runs / 30.0 + strike_rate / 120.0) / 2.0, 2.0)
        expected = 1.0  # baseline

        current = self.get_batting_rating(player)
        self.batting_ratings[player] = current + self.k_factor * (actual - expected)
        return self.batting_ratings[player]

    def update_bowler(self, player: str, wickets: int, runs_conceded: int, overs: float) -> float:
        """
        Update bowler ELO based on innings performance.
        Expected baseline: 0 wickets, economy of 8.0.
        """
        if overs == 0:
            return self.get_bowling_rating(player)

        economy = runs_conceded / overs
        # Lower economy + more wickets = higher score
        actual = min((wickets / 1.0 + max(0, (8.0 - economy) / 8.0)) / 2.0, 2.0)
        expected = 0.5

        current = self.get_bowling_rating(player)
        self.bowling_ratings[player] = current + self.k_factor * (actual - expected)
        return self.bowling_ratings[player]
