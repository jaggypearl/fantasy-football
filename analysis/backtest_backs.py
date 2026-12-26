"""Backtest how prediction.py treats backup RBs when the lead back is out.

    python analysis/backtest_backs.py 2025 --weeks 4 5 6 --set NEXT_BACK_BY=usage --out a.csv

Projects every RB who played, week by week, with prediction.predict() as it stood
before kickoff, and writes projection next to real PPR. The models train on seasons
through 2023 (2024 for early stopping), so both 2025 and 2026 are out of sample.
Teams and reserve status come from nflverse's weekly rosters, since the seasonal
file only holds each player's latest.
"""

import argparse
import re
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_prediction(season: int):
    """prediction.py with its target season swapped, so every path follows."""
    source = (ROOT / "prediction.py").read_text(encoding="utf-8")
    source = re.sub(r"^TARGET_SEASON = \d+", f"TARGET_SEASON = {season}", source, flags=re.M)
    source = re.sub(r"^CONTEXT_SEASON = \d+", f"CONTEXT_SEASON = {season - 1}", source, flags=re.M)
    module = types.ModuleType("prediction")
    module.__file__ = str(ROOT / "prediction.py")
    sys.modules["prediction"] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", type=int)
    parser.add_argument("--weeks", type=int, nargs="+", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    parser.add_argument("--positions", nargs="+", default=["RB"])
    parser.add_argument("--rosters", help="cached weekly rosters parquet (default: download)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prediction = load_prediction(args.season)
    for item in args.set:
        name, value = item.split("=")
        current = getattr(prediction, name)
        setattr(prediction, name, value == "True" if isinstance(current, bool) else type(current)(value))
    import batch_compute

    if args.rosters:
        rosters = pd.read_parquet(args.rosters)
    else:
        import nflreadpy
        rosters = nflreadpy.load_rosters_weekly([args.season]).to_pandas()
    rosters = rosters[(rosters["season"] == args.season) & rosters["gsis_id"].notna()]
    box = pd.read_csv(prediction.BOX_SCORE_PATH, low_memory=False)
    box = box[(box["season_type"] == "REG") & box["position"].isin(args.positions)]
    full_bio = pd.read_csv(prediction.BIO_PATH, low_memory=False)

    real_optional, real_csv = prediction.read_optional_csv, prediction.load_csv
    rows = []
    for week in args.weeks:
        now = rosters[rosters["week"] == week].drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
        bio = full_bio[full_bio["player_id"].isin(now.index)].copy()
        bio["team"], bio["status"] = bio["player_id"].map(now["team"]), bio["player_id"].map(now["status"])
        bio["week"] = week
        prediction.read_optional_csv = lambda path: bio.copy() if path == prediction.BIO_PATH else real_optional(path)
        prediction.load_csv = lambda path, label: bio.copy() if path == prediction.BIO_PATH else real_csv(path, label)
        predictor = batch_compute.BatchPredictor()
        played = box[(box["week"] == week) & box["player_id"].isin(bio["player_id"])]
        with predictor.patched():
            for pid, actual in zip(played["player_id"], played["fantasy_points_ppr"]):
                try:
                    row = predictor.project(pid, predictor.roster_name(pid), week)
                except prediction.PredictionError as error:
                    print(f"skipped {pid} week {week}: {error}")
                    continue
                form = predictor._forms[week]
                lead = form.lead_back(row["team"])
                out = bool(lead) and lead[0] != pid and not form.lead_back_plays(lead[0], lead[2], row["team"])[0]
                rows.append({**{k: row[k] for k in ("player_id", "player_name", "position", "team", "week")},
                             "projected": row["projected_ppr"], "actual": actual, "lead_out": out,
                             "next_back": out and form._next_back_on_chart(row["team"], lead[0]) == pid})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
