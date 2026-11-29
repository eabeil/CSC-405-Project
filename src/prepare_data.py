from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


# Constants Mapping Season to File Names
SEASON_FILES = {
    "2010/11": "E0 (29).csv",
    "2011/12": "E0 (28).csv",
    "2012/13": "E0 (27).csv",
    "2013/14": "E0 (26).csv",
    "2014/15": "E0 (25).csv",
    "2015/16": "E0 (19).csv",
    "2016/17": "E0 (20).csv",
    "2017/18": "E0 (21).csv",
    "2018/19": "E0 (22).csv",
    "2019/20": "E0 (23).csv",
    "2020/21": "E0 (24).csv",
}

# fixed column names for the fixture data
FIXTURE_COLUMNS = {
    "Date": "match_date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
}

SCORE_COLUMNS = ["home_goals", "away_goals"]


# cleaning season data from the raw CSV 
def clean_season(path: Path, season: str) -> tuple[pd.DataFrame, int]:
    # read the raw CSV file into a DataFrame, ensuring that all data is treated as strings and that blank lines are not skipped
    raw = pd.read_csv(path, dtype="string", keep_default_na=False, skip_blank_lines=False)
    raw = raw.apply(lambda column: column.str.strip())

    # this line checks for other values besides non empyty strings
    populated = raw.ne("").any(axis=1)
    if not raw.loc[populated, "Div"].eq("E0").all():
        raise ValueError(f"{path.name} contains a record without the Premier League code E0.")


    #standarizes the values and record forms
    fixtures = raw.loc[populated, list(FIXTURE_COLUMNS)].rename(columns=FIXTURE_COLUMNS)
    dates = fixtures["match_date"]

    #deals with the year formats
    four_digit_year = dates.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
    long_dates = pd.to_datetime(dates.where(four_digit_year), format="%d/%m/%Y")
    short_dates = pd.to_datetime(dates.where(~four_digit_year), format="%d/%m/%y")
    fixtures["match_date"] = long_dates.fillna(short_dates)
    fixtures[SCORE_COLUMNS] = fixtures[SCORE_COLUMNS].astype("int64")
    fixtures["result"] = fixtures["result"].str.upper()
    fixtures.insert(0, "season", season)
    if "Time" in raw:
        fixtures["kickoff_time"] = raw["Time"].replace("", pd.NA)
    else:
        fixtures["kickoff_time"] = pd.Series(pd.NA, index=fixtures.index, dtype="string")
    fixtures["source_file"] = path.name
    fixtures["source_row"] = fixtures.index + 2
    return fixtures, len(raw)


# similar to the function above, repeat the work and validates our results
def build_fixtures(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    raw_counts = {}
    for season, filename in SEASON_FILES.items():
        frame, raw_counts[season] = clean_season(data_dir / filename, season)
        frames.append(frame)
    fixtures = pd.concat(frames, ignore_index=True)

    required = fixtures[list(FIXTURE_COLUMNS.values())]
    # this line checks for missing required fixture fields or negative goal counts
    if required.replace("", pd.NA).isna().any().any() or fixtures[SCORE_COLUMNS].lt(0).any().any():
        raise ValueError("Found a missing required fixture field or a negative goal count.")

    dates = fixtures["match_date"].dt
    season_start = dates.year.where(dates.month.ge(8), dates.year - 1)
    if not season_start.eq(fixtures["season"].str[:4].astype(int)).all():
        raise ValueError("A match date falls outside its assigned season.")

    # this line checks for the consistency between the full-time result and the actual score
    home_goals, away_goals = fixtures["home_goals"], fixtures["away_goals"]
    expected = pd.Series("D", index=fixtures.index)
    expected = expected.mask(home_goals.gt(away_goals), "H").mask(home_goals.lt(away_goals), "A")
    if not fixtures["result"].eq(expected).all():
        raise ValueError("A full-time result disagrees with its score.")

    if fixtures["home_team"].eq(fixtures["away_team"]).any():
        raise ValueError("A fixture lists the same club on both sides.")
    if fixtures.duplicated(["season", "home_team", "away_team"]).any():
        raise ValueError("A season contains a duplicate home-away fixture.")

    summary = pd.DataFrame({"Raw records": pd.Series(raw_counts)}).rename_axis("season")
    summary["Fixtures kept"] = fixtures.groupby("season").size().reindex(summary.index, fill_value=0)
    summary["Empty records skipped"] = summary["Raw records"] - summary["Fixtures kept"]
    teams = fixtures.melt(id_vars="season", value_vars=["home_team", "away_team"], value_name="club")
    summary["Clubs"] = teams.groupby("season")["club"].nunique().reindex(summary.index, fill_value=0)
    summary["Kickoff times supplied"] = fixtures["kickoff_time"].notna().groupby(fixtures["season"]).sum()
    if not summary["Fixtures kept"].eq(380).all() or not summary["Clubs"].eq(20).all():
        raise ValueError("Expected 380 fixtures and 20 clubs in each season.")

    fixtures = fixtures.sort_values(["match_date", "home_team", "away_team"], ignore_index=True)
    return fixtures, summary

# exports the cleaned fixture data to a CSV file in the processed directory, ensuring that the directory exists and using a temporary file for atomic writes
def export_fixtures(fixtures: pd.DataFrame, data_dir: Path) -> Path:
    path = data_dir / "processed" / "fixtures.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        fixtures.to_csv(staged, index=False, date_format="%Y-%m-%d")
        staged.replace(path)
    return path

# Im going to use notebook so we need this as our entry
if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "Data"
    fixtures, summary = build_fixtures(data_dir)
    export_fixtures(fixtures, data_dir)
    print(summary.to_string())
    print(f"\nExported {len(fixtures):,} fixtures to Data/processed/fixtures.csv.")