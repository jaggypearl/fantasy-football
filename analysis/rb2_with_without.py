"""How a team's backup running back produces with and without its lead back.

For every team-season from 2016 to 2025 (regular season box scores):

* The lead back (RB1) is the team's running back with the most carries plus
  targets per game played, among those with at least MIN_LEAD_GAMES games.
* The backup (RB2) is the next running back by carries plus targets per game,
  counted only in games the lead back played, so a fill-in stretch can't make
  him look like the lead.
* A team game "without RB1" is one the team played and the lead back has no
  box score line in.

It prints the RB2's per-game carries, targets and PPR with and without RB1,
how much of the lead back's workload the RB2 absorbs, and then the question
that matters for projections: in a game RB1 plays, which season-to-date average
of the RB2 predicts his points better, the one over all his games (what the
model saw before) or the one over games RB1 also played.

    python analysis/rb2_with_without.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "box_scores"
SEASONS = range(2016, 2026)
MIN_LEAD_GAMES = 4
MIN_BACKUP_GAMES_WITH = 3
STATS = ("carries", "targets", "fantasy_points_ppr")


def load(season: int) -> pd.DataFrame:
    box = pd.read_csv(RAW / f"box_scores_{season}.csv", low_memory=False)
    box = box[box["season_type"] == "REG"].copy()
    box["position"] = box["position"].replace({"FB": "RB"})
    box["usage"] = box["carries"].fillna(0) + box["targets"].fillna(0)
    for column in STATS:
        box[column] = box[column].fillna(0.0)
    return box


def team_pairs(box: pd.DataFrame, season: int) -> list[dict]:
    """One row per backup-back game: his stats, whether RB1 played, RB1's own line."""
    rows = []
    team_weeks = box.groupby("recent_team")["week"].apply(lambda w: sorted(set(w)))
    rbs = box[box["position"] == "RB"]
    for team, weeks in team_weeks.items():
        backs = rbs[rbs["recent_team"] == team]
        per_game = backs.groupby("player_id")["usage"].agg(["mean", "count"])
        per_game = per_game[per_game["count"] >= MIN_LEAD_GAMES]
        if per_game.empty:
            continue
        lead = per_game["mean"].idxmax()
        lead_weeks = set(backs.loc[backs["player_id"] == lead, "week"])

        with_lead = backs[backs["week"].isin(lead_weeks) & (backs["player_id"] != lead)]
        counts = with_lead.groupby("player_id")["usage"].agg(["mean", "count"])
        counts = counts[counts["count"] >= MIN_BACKUP_GAMES_WITH]
        if counts.empty:
            continue
        backup = counts["mean"].idxmax()
        lead_line = backs[backs["player_id"] == lead].set_index("week")
        lead_avg = lead_line[list(STATS)].mean()

        for _, game in backs[backs["player_id"] == backup].sort_values("week").iterrows():
            rows.append({
                "season": season, "team": team, "week": int(game["week"]),
                "backup": game["player_display_name"], "lead": lead_line["player_display_name"].iloc[0],
                "lead_played": int(game["week"]) in lead_weeks,
                **{stat: float(game[stat]) for stat in STATS},
                **{f"lead_avg_{stat}": float(lead_avg[stat]) for stat in STATS},
            })
    return rows


def main() -> None:
    games = pd.DataFrame([row for season in SEASONS for row in team_pairs(load(season), season)])
    pairs = games.groupby(["season", "team"])
    split = games.groupby(["season", "team", "lead_played"])[list(STATS)].mean().unstack("lead_played")
    both = split.dropna()
    print(f"{len(pairs)} team-seasons, {len(both)} with RB2 games both with and without RB1\n")

    print("RB2 per game (team-seasons with both kinds of game, each weighted equally):")
    for stat in STATS:
        with_, without = both[(stat, True)].mean(), both[(stat, False)].mean()
        print(f"  {stat:20s} with RB1 {with_:5.1f}   without RB1 {without:5.1f}   x{without / with_:.2f}")

    # Share of the lead back's own per-game load that moves to the RB2.
    lead = games.groupby(["season", "team"])[[f"lead_avg_{s}" for s in STATS]].first()
    lead = lead.loc[both.index]
    print("\nShare of RB1's per-game workload the RB2 picks up when RB1 sits:")
    for stat in STATS:
        gained = (both[(stat, False)] - both[(stat, True)]).sum()
        print(f"  {stat:20s} {gained / lead[f'lead_avg_{stat}'].sum():.0%}")

    # The projection question, judged on RB2 games where RB1 played, after at
    # least one earlier game where RB1 sat (the situation a returning starter makes).
    errors = {"all games": [], "games with RB1": []}
    for _, team_games in pairs:
        team_games = team_games.sort_values("week").reset_index(drop=True)
        for i, game in team_games.iterrows():
            before = team_games.iloc[:i]
            if not game["lead_played"] or before.empty or before["lead_played"].all():
                continue
            with_before = before[before["lead_played"]]
            if with_before.empty:
                continue
            errors["all games"].append(before["fantasy_points_ppr"].mean() - game["fantasy_points_ppr"])
            errors["games with RB1"].append(with_before["fantasy_points_ppr"].mean() - game["fantasy_points_ppr"])
    print(f"\nRB2 games with RB1 back, after RB1 had missed time ({len(errors['all games'])} games):")
    for label, values in errors.items():
        values = np.asarray(values)
        print(f"  season average over {label:15s} MAE {np.abs(values).mean():.2f}   bias {values.mean():+.2f}")


if __name__ == "__main__":
    main()
