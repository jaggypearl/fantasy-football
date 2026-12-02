"""Schedules loader shared by the schedule, weather and strength-of-schedule fetchers.

nfl_data_py.import_schedules reads http://www.habitatring.com/games.csv, which started
returning 404 in late November 2026. nflreadpy.load_schedules serves the same nflverse
games file with an identical column set, so it is used as the fallback.
"""

from urllib.error import HTTPError, URLError

import nfl_data_py as nfl
import nflreadpy as nflread
import pandas as pd


def load_schedules(years: list[int]) -> pd.DataFrame:
    try:
        return nfl.import_schedules(years)
    except (HTTPError, URLError) as exc:
        print(f"  import_schedules({years}) unavailable ({type(exc).__name__}); trying nflreadpy.")
    return nflread.load_schedules(years).to_pandas()
