from pathlib import Path

from schedule_source import load_schedules

from season_args import seasons

START_YEAR = 2010
END_YEAR = 2026
OUTPUT_DIR = Path(__file__).resolve().parent.parent / 'data' / 'raw' / 'schedules'


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for year in seasons(START_YEAR, END_YEAR, __doc__):
        data = load_schedules([year])

        if data is None:
            print(f"No data returned for {year}; skipping.")
            continue

        output_path = OUTPUT_DIR / f"schedules_{year}.csv"
        data.to_csv(output_path, index=False)
        print(f"Saved {output_path}")


if __name__ == '__main__':
    main()
