"""Everything the API derives by setting projections beside what actually happened.

batch_compute.py writes `projections` (each week's last pre-kickoff projection stays
in the table once the week is played) and publish_actuals.py writes `actuals` (box
score lines). Joined, they give:

- graded rows: a projection for a finished week, next to the player's real PPR.
  A projected player with no box score line did not play, and is left out of every
  number here, since the model projects a player on the assumption that he plays.
- ranges: a floor and ceiling around any projection, from how the model's own
  projections of a similar size at the same position actually turned out.
- start/sit odds: the same misses, sampled, to estimate who scores the most.
- points allowed: each defense's PPR allowed per game to each position.
- a track record: error by week and position, against a naive baseline.

Pure Python (no pandas), since the API's dependencies are kept small. The data is a
few thousand rows, rebuilt at most every CACHE_SECONDS.
"""

import bisect
import json
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from api import db

CACHE_SECONDS = 300

# A range is the middle RANGE_COVERAGE of outcomes among the NEIGHBORS graded projections
# at the same position whose size is closest to the one being ranged.
NEIGHBORS = 120
RANGE_LOW, RANGE_HIGH = 0.10, 0.90
RANGE_COVERAGE = RANGE_HIGH - RANGE_LOW
# A track-record week's range is built only from weeks before it, and needs this many of them.
MIN_PRIOR_WEEKS = 2

# Two projections at least this far apart count as a clear call in the head-to-head numbers.
CLEAR_GAP = 3.0

SIMULATIONS = 4000
MISSES_SHOWN = 5

METADATA_PATH = Path(__file__).resolve().parent.parent / "model" / "model_metadata.json"


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------

def quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def kickoff(week: int) -> datetime:
    """Approximate first kickoff of a week: Thursday 8:15pm ET, i.e. Friday 01:15 UTC."""
    week1 = date.fromisoformat(os.environ.get("SEASON_WEEK1_THURSDAY", "2026-09-10"))
    thursday = week1 + timedelta(weeks=week - 1)
    return datetime(thursday.year, thursday.month, thursday.day, tzinfo=timezone.utc) + timedelta(days=1, hours=1, minutes=15)


# ---------------------------------------------------------------------------
# Residual neighborhoods: the basis of ranges and odds
# ---------------------------------------------------------------------------

class Residuals:
    """Graded (projected, actual - projected) pairs at one position, sorted by projection."""

    def __init__(self, pairs: list[tuple[float, float]]):
        pairs = sorted(pairs)
        self.projected = [p for p, _ in pairs]
        self.residuals = [r for _, r in pairs]

    def __len__(self) -> int:
        return len(self.projected)

    def near(self, projected: float, k: int = NEIGHBORS) -> list[float]:
        """Residuals of the k graded projections closest in size to `projected`."""
        n = len(self.projected)
        if n <= k:
            return list(self.residuals)
        hi = bisect.bisect_left(self.projected, projected)
        lo = hi - 1
        picked = []
        while len(picked) < k:
            take_low = hi >= n or (lo >= 0 and projected - self.projected[lo] <= self.projected[hi] - projected)
            if take_low:
                picked.append(self.residuals[lo])
                lo -= 1
            else:
                picked.append(self.residuals[hi])
                hi += 1
        return picked

    def band(self, projected: float) -> tuple[float, float] | None:
        if len(self) < 20:
            return None
        near = sorted(self.near(projected))
        floor = max(0.0, projected + quantile(near, RANGE_LOW))
        ceiling = max(floor, projected + quantile(near, RANGE_HIGH))
        return floor, ceiling


# ---------------------------------------------------------------------------
# The snapshot: everything derived from one read of the two tables
# ---------------------------------------------------------------------------

@dataclass
class Snapshot:
    projections: list[dict]
    actuals: dict[tuple[str, int], dict]
    last_played_week: int | None
    # (team, week) pairs with box scores in. Mid-week, only some teams' games are.
    reported: set[tuple[str, int]] = field(default_factory=set)
    graded: list[dict] = field(default_factory=list)  # projection rows + "actual"
    did_not_play: int = 0
    residuals: dict[str, Residuals] = field(default_factory=dict)
    allowed: dict[tuple[str, str], dict] = field(default_factory=dict)
    record: dict | None = None  # track_record()'s answer, built on first request
    built_at: float = field(default_factory=time.time)


def _build() -> Snapshot:
    projections = db.fetch(f"SELECT {db.PROJECTION_COLUMNS} FROM projections")
    try:
        actual_rows = db.fetch(
            "SELECT player_id, player_name, week, team, opponent, position, fantasy_points_ppr FROM actuals")
    except Exception as error:  # the table does not exist until publish_actuals.py first runs
        if "actuals" not in str(error):
            raise
        actual_rows = []

    actuals = {(row["player_id"], row["week"]): row for row in actual_rows}
    last_played = max((row["week"] for row in actual_rows), default=None)
    snap = Snapshot(projections=projections, actuals=actuals, last_played_week=last_played,
                    reported={(row["team"], row["week"]) for row in actual_rows})

    pairs: dict[str, list[tuple[float, float]]] = {}
    for row in projections:
        actual = actuals.get((row["player_id"], row["week"]))
        if actual is None:
            if (row["team"], row["week"]) in snap.reported:
                snap.did_not_play += 1
            continue
        graded = {**row, "actual": actual["fantasy_points_ppr"]}
        snap.graded.append(graded)
        pairs.setdefault(row["position"], []).append((row["projected_ppr"], graded["actual"] - row["projected_ppr"]))
    snap.residuals = {position: Residuals(p) for position, p in pairs.items()}
    snap.allowed = _points_allowed(actual_rows)
    return snap


def _points_allowed(actual_rows: list[dict]) -> dict[tuple[str, str], dict]:
    """PPR each defense has allowed per game to each position, ranked 1 = most allowed."""
    totals: dict[tuple[str, str], float] = {}
    games: dict[str, set[int]] = {}
    for row in actual_rows:
        key = (row["opponent"], row["position"])
        totals[key] = totals.get(key, 0.0) + row["fantasy_points_ppr"]
        games.setdefault(row["opponent"], set()).add(row["week"])

    allowed = {}
    for position in ("QB", "RB", "WR", "TE"):
        per_game = sorted(((team, totals.get((team, position), 0.0) / len(weeks)) for team, weeks in games.items()),
                          key=lambda item: -item[1])
        for rank, (team, value) in enumerate(per_game, start=1):
            allowed[(team, position)] = {"ppr_allowed_per_game": round(value, 1), "rank": rank,
                                         "of": len(per_game), "games": len(games[team])}
    return allowed


_lock = threading.Lock()
_snapshot: Snapshot | None = None


def snapshot() -> Snapshot:
    global _snapshot
    with _lock:
        if _snapshot is None or time.time() - _snapshot.built_at > CACHE_SECONDS:
            _snapshot = _build()
        return _snapshot


# ---------------------------------------------------------------------------
# Per-projection extras
# ---------------------------------------------------------------------------

def projection_range(position: str, projected: float) -> dict | None:
    residuals = snapshot().residuals.get(position)
    band = residuals.band(projected) if residuals else None
    if band is None:
        return None
    return {"floor": round(band[0], 1), "ceiling": round(band[1], 1), "coverage": RANGE_COVERAGE}


def matchup(opponent: str, position: str) -> dict | None:
    entry = snapshot().allowed.get((opponent, position))
    return {"opponent": opponent, "position": position, **entry} if entry else None


def history(player_id: str) -> list[dict]:
    """The player's season week by week: projection (if one was published) and result (if he played)."""
    snap = snapshot()
    by_week: dict[int, dict] = {}
    missed: set[int] = set()  # weeks his team's box score is in without him
    for row in snap.projections:
        if row["player_id"] == player_id:
            if (row["team"], row["week"]) in snap.reported:
                missed.add(row["week"])
            by_week[row["week"]] = {"week": row["week"], "opponent": row["opponent"],
                                    "projected_ppr": round(row["projected_ppr"], 2), "actual_ppr": None}
    for (pid, week), row in snap.actuals.items():
        if pid == player_id:
            entry = by_week.setdefault(week, {"week": week, "opponent": row["opponent"], "projected_ppr": None})
            entry["actual_ppr"] = round(row["fantasy_points_ppr"], 2)
    for week, entry in by_week.items():
        entry["status"] = ("played" if entry["actual_ppr"] is not None
                           else "did_not_play" if week in missed else "upcoming")
    return [by_week[week] for week in sorted(by_week)]


def chance_to_score_most(players: list[tuple[str, str, float]]) -> dict[str, float]:
    """For (key, position, projected) entries, the share of simulated weeks each scores the most.

    Each simulated week draws one miss per player from the misses of his graded neighbors,
    independently, so it ignores that teammates' outcomes are linked.
    """
    snap = snapshot()
    rng = random.Random(0)  # same inputs, same answer
    pools = []
    for key, position, projected in players:
        residuals = snap.residuals.get(position)
        pools.append((key, projected, residuals.near(projected) if residuals and len(residuals) else [0.0]))
    wins = {key: 0.0 for key, _, _ in pools}
    for _ in range(SIMULATIONS):
        outcomes = [(projected + rng.choice(pool), key) for key, projected, pool in pools]
        best = max(value for value, _ in outcomes)
        leaders = [key for value, key in outcomes if value == best]
        for key in leaders:
            wins[key] += 1 / len(leaders)
    return {key: round(count / SIMULATIONS, 3) for key, count in wins.items()}


# ---------------------------------------------------------------------------
# Rest of season
# ---------------------------------------------------------------------------

def rest_of_season(position: str, from_week: int, limit: int) -> list[dict]:
    snap = snapshot()
    totals: dict[str, dict] = {}
    for row in snap.projections:
        if row["position"] != position or row["week"] < from_week:
            continue
        entry = totals.setdefault(row["player_id"], {
            "player": {k: row[k] for k in ("player_id", "player_name", "position", "team")},
            "projected_ppr": 0.0, "games": 0, "last_week": row["week"]})
        entry["projected_ppr"] += row["projected_ppr"]
        entry["games"] += 1
        # Keep the team of the latest projected week.
        if row["week"] >= entry["last_week"]:
            entry["last_week"] = row["week"]
            entry["player"]["team"] = row["team"]

    played: dict[str, list[float]] = {}
    for (pid, _), row in snap.actuals.items():
        played.setdefault(pid, []).append(row["fantasy_points_ppr"])

    ranked = sorted(totals.values(), key=lambda e: (-e["projected_ppr"], e["player"]["player_name"]))[:limit]
    result = []
    for rank, entry in enumerate(ranked, start=1):
        games_played = played.get(entry["player"]["player_id"], [])
        result.append({
            "rank": rank,
            "player": entry["player"],
            "projected_ppr": round(entry["projected_ppr"], 1),
            "games": entry["games"],
            "per_game": round(entry["projected_ppr"] / entry["games"], 1),
            "season_games": len(games_played),
            "season_ppr_per_game": round(mean(games_played), 1) if games_played else None,
        })
    return result


# ---------------------------------------------------------------------------
# Track record
# ---------------------------------------------------------------------------

def _test_mae() -> dict | None:
    try:
        metrics = json.loads(METADATA_PATH.read_text())["ppr_reconstruction"]
    except (OSError, KeyError, ValueError):
        return None
    return {"season": 2025, "mae": round(metrics["overall"]["mae"], 2),
            "by_position": {p: round(m["mae"], 2) for p, m in metrics["by_position"].items()}}


def _summary(rows: list[dict]) -> dict:
    errors = [row["actual"] - row["projected_ppr"] for row in rows]
    return {
        "n": len(rows),
        "mae": round(mean([abs(e) for e in errors]), 2) if rows else None,
        "bias": round(mean(errors), 2) if rows else None,  # positive: players beat their projections
    }


def head_to_head(rows: list[tuple[dict, float]]) -> dict:
    """How often the higher projection belonged to the higher scorer.

    Every pair of graded players at the same position in the same week is one matchup.
    `rows` are (graded row, player's average so far); that average makes the same picks
    on the same games as a yardstick. Pairs that tie, in points or in the pick, are skipped.
    """
    groups: dict[tuple[int, str], list[tuple[float, float, float]]] = {}
    for row, average in rows:
        groups.setdefault((row["week"], row["position"]), []).append((row["projected_ppr"], average, row["actual"]))
    right = n = clear_right = clear_n = average_right = average_n = 0
    for players in groups.values():
        for i, (p1, b1, a1) in enumerate(players):
            for p2, b2, a2 in players[i + 1:]:
                if a1 == a2:
                    continue
                first = a1 > a2
                if p1 != p2:
                    hit = (p1 > p2) == first
                    n += 1
                    right += hit
                    if abs(p1 - p2) >= CLEAR_GAP:
                        clear_n += 1
                        clear_right += hit
                if b1 != b2:
                    average_n += 1
                    average_right += (b1 > b2) == first
    return {"pairs": n, "rate": round(right / n, 3) if n else None,
            "clear_gap": CLEAR_GAP, "clear_pairs": clear_n,
            "clear_rate": round(clear_right / clear_n, 3) if clear_n else None,
            "baseline_rate": round(average_right / average_n, 3) if average_n else None}


def track_record() -> dict:
    snap = snapshot()
    if snap.record is None:
        snap.record = _track_record(snap)
    return snap.record


def _track_record(snap: Snapshot) -> dict:
    graded = snap.graded
    weeks = sorted({row["week"] for row in graded})

    # Naive baseline: the player's average PPR in his earlier 2026 games. Graded on the same
    # rows as the model, which means rows where the player has at least one earlier game.
    history_by_player: dict[str, list[tuple[int, float]]] = {}
    for (pid, week), row in snap.actuals.items():
        history_by_player.setdefault(pid, []).append((week, row["fantasy_points_ppr"]))
    baseline_rows = []
    for row in graded:
        earlier = [ppr for week, ppr in history_by_player.get(row["player_id"], []) if week < row["week"]]
        if earlier:
            baseline_rows.append((row, mean(earlier)))

    # Out-of-sample range check: each week's ranges come only from weeks before it.
    range_hits = range_n = 0
    range_by_week: dict[int, tuple[int, int]] = {}
    for i, week in enumerate(weeks):
        if i < MIN_PRIOR_WEEKS:
            continue
        prior: dict[str, list[tuple[float, float]]] = {}
        for row in graded:
            if row["week"] < week:
                prior.setdefault(row["position"], []).append((row["projected_ppr"], row["actual"] - row["projected_ppr"]))
        models = {position: Residuals(pairs) for position, pairs in prior.items()}
        hits = n = 0
        for row in graded:
            if row["week"] != week or row["position"] not in models:
                continue
            band = models[row["position"]].band(row["projected_ppr"])
            if band is None:
                continue
            n += 1
            hits += band[0] <= row["actual"] <= band[1]
        range_by_week[week] = (hits, n)
        range_hits += hits
        range_n += n

    # When each week's graded projection was made, relative to that week's first kickoff.
    made: dict[int, datetime] = {}
    for row in graded:
        made[row["week"]] = max(made.get(row["week"], row["computed_at"]), row["computed_at"])

    by_week = []
    for week in weeks:
        rows = [row for row in graded if row["week"] == week]
        base = [(row, b) for row, b in baseline_rows if row["week"] == week]
        hits, n = range_by_week.get(week, (0, 0))
        by_week.append({
            "week": week,
            **_summary(rows),
            "baseline_mae": round(mean([abs(r["actual"] - b) for r, b in base]), 2) if base else None,
            "range_hit_rate": round(hits / n, 3) if n else None,
            "days_before_kickoff": max(0, (kickoff(week) - made[week]).days) if week in made else None,
        })

    by_position = [{"position": position, **_summary([row for row in graded if row["position"] == position])}
                   for position in ("QB", "RB", "WR", "TE")]

    last = weeks[-1] if weeks else None
    last_rows = [row for row in graded if row["week"] == last]

    def miss(row: dict) -> dict:
        return {"player": {k: row[k] for k in ("player_id", "player_name", "position", "team")},
                "opponent": row["opponent"], "projected_ppr": round(row["projected_ppr"], 1),
                "actual_ppr": round(row["actual"], 1), "difference": round(row["actual"] - row["projected_ppr"], 1)}

    by_difference = sorted(last_rows, key=lambda r: r["actual"] - r["projected_ppr"])
    return {
        "weeks": weeks,
        "overall": {
            **_summary(graded),
            "correlation": (round(c, 3) if (c := correlation([r["projected_ppr"] for r in graded],
                                                              [r["actual"] for r in graded])) is not None else None),
            "did_not_play": snap.did_not_play,
            "baseline": {
                "n": len(baseline_rows),
                "model_mae": round(mean([abs(r["actual"] - r["projected_ppr"]) for r, _ in baseline_rows]), 2)
                if baseline_rows else None,
                "baseline_mae": round(mean([abs(r["actual"] - b) for r, b in baseline_rows]), 2)
                if baseline_rows else None,
            },
            "head_to_head": head_to_head(baseline_rows),
            "range": {"coverage_target": RANGE_COVERAGE, "n": range_n,
                      "hit_rate": round(range_hits / range_n, 3) if range_n else None},
        },
        "test_2025": _test_mae(),
        "by_position": by_position,
        "by_week": by_week,
        "last_week": {
            "week": last,
            "beat": [miss(r) for r in reversed(by_difference[-MISSES_SHOWN:])],
            "fell_short": [miss(r) for r in by_difference[:MISSES_SHOWN]],
        },
    }


# ---------------------------------------------------------------------------
# Lookup page: this week's leaders and last week's recap
# ---------------------------------------------------------------------------

POSITIONS = ("QB", "RB", "WR", "TE")
TOP_SCORERS = 5
# A bust is the biggest shortfall among players the model projected as starters.
BUST_MIN_PROJECTED = 8.0


def _row_summary(row: dict) -> dict:
    return {"player": {k: row[k] for k in ("player_id", "player_name", "position", "team")},
            "opponent": row["opponent"]}


def leaders(week: int) -> list[dict]:
    """The top projection at each position for a week."""
    best: dict[str, dict] = {}
    for row in snapshot().projections:
        if row["week"] == week and (row["position"] not in best
                                    or row["projected_ppr"] > best[row["position"]]["projected_ppr"]):
            best[row["position"]] = row
    return [{**_row_summary(best[p]), "projected_ppr": round(best[p]["projected_ppr"], 1),
             "range": projection_range(p, best[p]["projected_ppr"])} for p in POSITIONS if p in best]


def recap(week: int | None) -> dict | None:
    """A played week: each position's top scorers (with what the model projected) and its biggest bust."""
    snap = snapshot()
    week = week if week is not None else snap.last_played_week
    if week is None:
        return None
    projected = {row["player_id"]: row for row in snap.projections if row["week"] == week}

    positions = []
    for position in POSITIONS:
        played = [row for (_, w), row in snap.actuals.items() if w == week and row["position"] == position]
        top = sorted(played, key=lambda r: -r["fantasy_points_ppr"])[:TOP_SCORERS]

        def line(row: dict) -> dict:
            proj = projected.get(row["player_id"])
            return {**_row_summary(row), "actual_ppr": round(row["fantasy_points_ppr"], 1),
                    "projected_ppr": round(proj["projected_ppr"], 1) if proj else None}

        busts = [(proj["projected_ppr"] - row["fantasy_points_ppr"], row) for row in played
                 if (proj := projected.get(row["player_id"])) and proj["projected_ppr"] >= BUST_MIN_PROJECTED
                 and row["fantasy_points_ppr"] < proj["projected_ppr"]]
        bust = max(busts, key=lambda item: item[0], default=None)
        positions.append({"position": position, "top": [line(r) for r in top],
                          "bust": line(bust[1]) if bust else None})
    return {"week": week, "positions": positions}


# ---------------------------------------------------------------------------
# Matchups tab
# ---------------------------------------------------------------------------

MATCHUPS_SHOWN = 5
PLAYERS_PER_MATCHUP = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}


def best_matchups(week: int) -> dict:
    """For each position, the week's games where the offense faces a defense that has allowed the most PPR
    per game to that position, with the offense's top projected players there."""
    snap = snapshot()
    rows = [row for row in snap.projections if row["week"] == week]
    league: dict[str, list[float]] = {}
    for (team, position), entry in snap.allowed.items():
        league.setdefault(position, []).append(entry["ppr_allowed_per_game"])

    positions = []
    for position in POSITIONS:
        games: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            if row["position"] == position:
                games.setdefault((row["team"], row["opponent"]), []).append(row)
        ranked = sorted(
            ((offense, defense, snap.allowed[(defense, position)], players)
             for (offense, defense), players in games.items() if (defense, position) in snap.allowed),
            key=lambda item: item[2]["rank"])[:MATCHUPS_SHOWN]
        positions.append({
            "position": position,
            "league_average": round(mean(league.get(position, [])) or 0.0, 1),
            "matchups": [{
                "team": offense,
                "opponent": defense,
                **allowed,
                "players": [{**_row_summary(p), "projected_ppr": round(p["projected_ppr"], 1)}
                            for p in sorted(players, key=lambda p: -p["projected_ppr"])[:PLAYERS_PER_MATCHUP[position]]],
            } for offense, defense, allowed, players in ranked],
        })
    return {"week": week, "positions": positions}
