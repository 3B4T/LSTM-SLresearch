import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
from meteostat import Hourly, Point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch hourly weather data and save it as CSV.")
    parser.add_argument("--lat", type=float, required=True, help="Latitude of the location.")
    parser.add_argument("--lon", type=float, required=True, help="Longitude of the location.")
    parser.add_argument("--start", type=str, required=True, help="Start date, e.g. 2023-01-01.")
    parser.add_argument("--end", type=str, required=True, help="End date, e.g. 2023-12-31.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("weather.csv"),
        help="Output CSV path.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)

    location = Point(args.lat, args.lon)
    data = Hourly(location, start, end).fetch()

    if data.empty:
        raise SystemExit("No data returned for the given location/date range.")

    frame = data.reset_index()

    # Map Meteostat column names to the columns used by test_ai.py.
    result = pd.DataFrame(
        {
            "timestamp": frame["time"],
            "temperature": frame["temp"],
            "humidity": frame["rhum"],
            "pressure": frame["pres"],
            "wind_speed": frame["wspd"],
            "precipitation": frame["prcp"].fillna(0.0),
        }
    )

    result = result.dropna().sort_values("timestamp")
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()
