"""Write every 2026 skill-player box score line to the `actuals` table in Postgres.

    python publish_actuals.py            # after the weekly fetch, alongside batch_compute.py
    python publish_actuals.py --dry-run  # print what would be written

The API grades its own projections against these rows (track record, floor/ceiling
ranges, start/sit odds) and derives each defense's fantasy points allowed by position.
A player is in here only for weeks he recorded an offensive stat, which is how the
nflverse box score feed defines its rows; a projected player with no row did not play
(or did nothing), and the API leaves that week out of every accuracy number.

`fantasy_points_ppr` is nflverse's own PPR total, so it includes fumbles lost and
two-point conversions, which the models do not project. That is the number a
fantasy league would score, so it is the honest one to grade against.
"""

import argparse

import pandas as pd

import batch_compute
import prediction

BOX_SCORES_PATH = prediction.PROJECT_DIR / "data" / "raw" / "box_scores" / f"box_scores_{prediction.TARGET_SEASON}.csv"
POSITIONS = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}

# Box score column -> the projections table's name for the same stat.
STAT_SOURCES = {
    "attempts": "passing_attempts", "passing_yards": "passing_yards", "passing_tds": "passing_tds",
    "interceptions": "interceptions", "carries": "carries", "rushing_yards": "rushing_yards",
    "rushing_tds": "rushing_tds", "receptions": "receptions", "receiving_yards": "receiving_yards",
    "receiving_tds": "receiving_tds",
}

COLUMNS = ("player_id", "player_name", "position", "team", "week", "opponent", "fantasy_points_ppr",
           "targets") + batch_compute.STAT_COLUMNS

CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS actuals (
    player_id          text             NOT NULL,
    player_name        text             NOT NULL,
    position           text             NOT NULL,
    team               text             NOT NULL,
    week               integer          NOT NULL,
    opponent           text             NOT NULL,
    fantasy_points_ppr double precision NOT NULL,
    targets            double precision,
    {", ".join(f"{column} double precision" for column in batch_compute.STAT_COLUMNS)},
    PRIMARY KEY (player_id, week)
)
"""


def load_actuals() -> pd.DataFrame:
    box = pd.read_csv(BOX_SCORES_PATH)
    box = box[(box["season_type"] == "REG") & box["position"].isin(POSITIONS) & box["player_id"].notna()]
    rows = pd.DataFrame({
        "player_id": box["player_id"],
        "player_name": box["player_display_name"].fillna(box["player_name"]),
        "position": box["position"].map(POSITIONS),
        "team": box["recent_team"].map(prediction.normalize_team),
        "week": box["week"].astype(int),
        "opponent": box["opponent_team"].map(prediction.normalize_team),
        "fantasy_points_ppr": box["fantasy_points_ppr"].fillna(0.0),
        "targets": box["targets"],
    })
    for source, column in STAT_SOURCES.items():
        rows[column] = box[source]
    return rows.drop_duplicates(["player_id", "week"]).reset_index(drop=True)


def write(rows: pd.DataFrame) -> None:
    engine = batch_compute.database_engine()
    values = [tuple(None if pd.isna(v) else v for v in record)
              for record in rows[list(COLUMNS)].itertuples(index=False, name=None)]
    connection = engine.raw_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(CREATE_TABLE)
            # The feed is the whole season to date, so it replaces the table outright: a stat
            # correction to an old week lands, and a row nflverse dropped disappears.
            cursor.execute("DELETE FROM actuals")
            batch_compute.execute_values(
                cursor, f"INSERT INTO actuals ({', '.join(COLUMNS)}) VALUES %s", values, page_size=1000)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish 2026 box score lines to the actuals table.")
    parser.add_argument("--dry-run", action="store_true", help="print a summary without writing")
    args = parser.parse_args()

    rows = load_actuals()
    weeks = sorted(rows["week"].unique())
    print(f"{len(rows)} player-weeks, weeks {weeks[0]}-{weeks[-1]}, "
          f"{rows['player_id'].nunique()} players, positions {rows['position'].value_counts().to_dict()}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    write(rows)
    print(f"Wrote {len(rows)} rows to actuals")


if __name__ == "__main__":
    main()
