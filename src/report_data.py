import json
from math import comb
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TITLE = "What Wins in the Premier League?"
OUTCOME_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
DATA_SOURCE_URL = "https://www.football-data.co.uk/englandm.php"
CHAMPIONS_SOURCE_URL = "https://www.premierleague.com/en/premier-league-explained"
REPOSITORY_URL = "https://github.com/eabeil/CSC-405-Project"


#fixture counts for both clubs. Flip the score around for the away club.
def _club_match_rows(fixtures: pd.DataFrame) -> pd.DataFrame:
    context = ["season", "match_date", "source_file", "source_row"]
    match_columns = ["home_team", "away_team", "home_goals", "away_goals"]
    home = fixtures[context + match_columns].rename(columns={
        "home_team": "club", "away_team": "opponent",
        "home_goals": "goals_scored", "away_goals": "goals_conceded",
    }).assign(venue="home")
    away = fixtures[context + match_columns].rename(columns={
        "away_team": "club", "home_team": "opponent",
        "away_goals": "goals_scored", "home_goals": "goals_conceded",
    }).assign(venue="away")
    club_matches = pd.concat([home, away], ignore_index=True)
    margin = club_matches["goals_scored"] - club_matches["goals_conceded"]
    club_matches["points"] = 3 * margin.gt(0) + margin.eq(0)
    club_matches["one_goal_win"] = margin.eq(1)
    return club_matches


#this is where we go from individual matches to one row per club and season.
def _season_profiles(club_matches: pd.DataFrame) -> pd.DataFrame:
    profiles = club_matches.groupby(["season", "club"], as_index=False).agg(
        matches=("points", "size"),
        points=("points", "sum"),
        goals_scored=("goals_scored", "sum"),
        goals_conceded=("goals_conceded", "sum"),
        one_goal_wins=("one_goal_win", "sum"),
    )
    profiles["goal_difference"] = profiles["goals_scored"] - profiles["goals_conceded"]

    # these rules settle every standings tie in our data.
    standings_keys = ["season", "points", "goal_difference", "goals_scored"]
    if profiles.duplicated(standings_keys).any():
        raise ValueError("A standings tie needs an additional tie-break rule.")
    profiles = profiles.sort_values(standings_keys, ascending=[True, False, False, False])
    by_season = profiles.groupby("season")
    profiles["position"] = by_season.cumcount() + 1
    profiles["champion"] = profiles["position"].eq(1)
    profiles["scoring_rank"] = by_season["goals_scored"].rank(method="min", ascending=False).astype(int)
    profiles["defense_rank"] = by_season["goals_conceded"].rank(method="min").astype(int)
    return profiles.reset_index(drop=True)


#give each champion a benchmark from its own season, using per-match rates, dont try per half, wasted 30 mins trying it.
def _case_studies(profiles: pd.DataFrame) -> pd.DataFrame:
    case_names = {"2015/16": "Leicester City", "2017/18": "Manchester City"}
    rates = profiles.assign(
        goals_scored_per_match=profiles["goals_scored"] / profiles["matches"],
        goals_conceded_per_match=profiles["goals_conceded"] / profiles["matches"],
        one_goal_win_rate=profiles["one_goal_wins"] / profiles["matches"],
    )
    rate_columns = ["goals_scored_per_match", "goals_conceded_per_match", "one_goal_win_rate"]
    league_rates = rates.groupby("season")[rate_columns].mean().add_prefix("league_")
    cases = rates.loc[rates["champion"] & rates["season"].isin(case_names)].merge(league_rates, on="season")
    return cases.assign(club_name=cases["season"].map(case_names))


def _sign_test(profiles: pd.DataFrame) -> dict:
    champions = profiles.loc[profiles["champion"]]

    # Smaller ranks are better, so a positive gap here favors scoring.
    gaps = champions["defense_rank"] - champions["scoring_rank"]
    scoring_better = int(gaps.gt(0).sum())
    defense_better = int(gaps.lt(0).sum())
    pairs = scoring_better + defense_better
    if pairs == 0:
        raise ValueError("The sign test needs at least one unequal rank pair.")
    # we need to keep the unqual paris to count both bionomial tails with ties.
    statistic = min(scoring_better, defense_better)
    lower_tail = sum(comb(pairs, k) for k in range(statistic + 1)) / 2 ** pairs
    return {
        "scoring_better": scoring_better,
        "defense_better": defense_better,
        "ties": int(gaps.eq(0).sum()),
        "pairs": pairs,
        "statistic": statistic,
        "p_value": min(1.0, 2 * lower_tail),
        "alpha": 0.05,
    }


def _trace_fixture(fixtures: pd.DataFrame, features: pd.DataFrame, club_matches: pd.DataFrame) -> dict:

    #using same example from notebook, lets not reinvent the wheel
    example = features.loc[
        features["season"].eq("2015/16")
        & features["home_team"].eq("Leicester")
        & features["away_team"].eq("Man City")
    ].iloc[0].to_dict()
    score = fixtures.loc[
        fixtures["source_file"].eq(example["source_file"])
        & fixtures["source_row"].eq(example["source_row"]),
        ["home_goals", "away_goals"],
    ].iloc[0]
    example.update(score.to_dict())
    history_columns = [
        "match_date", "opponent", "venue", "goals_scored", "goals_conceded", "source_file", "source_row",
    ]
    for side in ("home", "away"):
        history = club_matches.loc[
            club_matches["season"].eq(example["season"])
            & club_matches["club"].eq(example[f"{side}_team"])
            & club_matches["match_date"].lt(example["match_date"]),
            history_columns,
        ]
        example[f"{side}_history"] = history.sort_values(["match_date", "source_row"]).tail(5).reset_index(drop=True)
    return example


def load_report_data() -> dict:
    # Read prepared fixtures and model results and calculate report summaries.
    processed = ROOT / "Data" / "processed"
    fixtures = pd.read_csv(processed / "fixtures.csv", parse_dates=["match_date"], date_format="%Y-%m-%d")
    features = pd.read_csv(processed / "pre_match_features.csv", parse_dates=["match_date"], date_format="%Y-%m-%d")
    models = json.loads((processed / "model_results.json").read_text(encoding="utf-8"))
    club_matches = _club_match_rows(fixtures)
    club_seasons = _season_profiles(club_matches)

    total_goals = fixtures["home_goals"] + fixtures["away_goals"]
    q1, q3 = total_goals.quantile([0.25, 0.75])
    lower = float(q1 - 1.5 * (q3 - q1))
    upper = float(q3 + 1.5 * (q3 - q1))
    audit = {
        "fixture_count": len(fixtures),
        "season_count": fixtures["season"].nunique(),
        # Recorded in the audit and cleaning notebooks before screening source fields.
        "blank_records_skipped": 1,
        "odds_blank_cells": 1092,
        "missing_kickoff_times": int(fixtures["kickoff_time"].isna().sum()),
        "flagged_high_scores": int((~total_goals.between(lower, upper)).sum()),
        "feature_exclusions": len(fixtures) - len(features),
        "iqr_lower": lower,
        "iqr_upper": upper,
    }
    return {
        "fixtures": fixtures,
        "features": features,
        "club_seasons": club_seasons,
        "case_studies": _case_studies(club_seasons),
        "hypothesis": _sign_test(club_seasons),
        "models": models,
        "audit": audit,
        "trace": _trace_fixture(fixtures, features, club_matches),
    }


def build_ai_evidence(data: dict) -> str:
    #summarizes verified report findings for the local LangChain assistant.
    audit = data["audit"]
    hypothesis = data["hypothesis"]
    models = data["models"]
    champions = data["club_seasons"].loc[data["club_seasons"]["champion"]]
    top_attack = champions["scoring_rank"].le(3)
    top_defense = champions["defense_rank"].le(3)
    selected = models["selected_configuration"]
    selected_test = next(row for row in models["test_results"] if all(
        row[key] == selected[key] for key in ("model", "feature_set", "weighting")
    ))
    best_test = max(models["test_results"], key=lambda row: row["macro_f1"])
    benchmark = next(row for row in models["test_results"] if row["model"] == "Most frequent outcome")
    confusion = models["selected_test_confusion"]
    draw_index = confusion["labels"].index("D")
    draw_row = confusion["matrix"][draw_index]
    splits = models["split_sizes"]


    #giving Qwen a short set of checked facts it can use to explain the report.
    return "\n".join([
        f"Data: {audit['fixture_count']:,} Premier League fixtures across {audit['season_count']} seasons, "


        f"2010/11 through 2020/21. {audit['blank_records_skipped']} entirely blank record was skipped. "


        f"There were {audit['odds_blank_cells']:,} blank values in supplied odds columns, which were excluded. "


        f"Kickoff was unavailable in {audit['missing_kickoff_times']:,} fixtures, which stayed in the data. "


        f"All {audit['flagged_high_scores']} fixtures above {audit['iqr_upper']:g} total goals passed the score "
        "checks and were retained.",
        "Features: average goals scored and conceded for each club's five most recent fixtures in the same "


        f"season, using strictly earlier calendar dates. {audit['feature_exclusions']:,} fixtures lacked five "


        f"prior matches for at least one club. Splits used {splits['train']:,} training, "


        f"{splits['validation']:,} validation, and {splits['test']:,} held-out test fixtures in chronological order.",
        f"Champions: {int(top_attack.sum())} of {len(champions)} ranked in the top three for scoring and "
        f"{int((top_attack & top_defense).sum())} ranked in the top three for both scoring and defense. "
        "Leicester 2015/16 was third in scoring and tied third in defense with 14 one-goal wins. "
        "Manchester City 2017/18 was first on both measures with 10 one-goal wins.",
        "Hypothesis: when the two ranks differ, either is equally likely to be better. The two-sided exact "


        f"paired sign test found {hypothesis['scoring_better']} better scoring ranks, "

        f"{hypothesis['defense_better']} better defensive ranks, and {hypothesis['ties']} ties. "

        f"Statistic {hypothesis['statistic']}, p = {hypothesis['p_value']:.6f} at alpha {hypothesis['alpha']:.2f}. "
        "Evidence of a systematic edge was insufficient; repeated clubs limit independence.",

        f"Models: validation selected {selected['weighting'].lower()} {selected['model'].lower()} using "
        f"{selected['feature_set'].lower()} (validation macro-F1 {selected['validation_macro_f1']:.3f}). "
        f"On the later test seasons it reached {selected_test['accuracy']:.1%} accuracy and "


        f"{selected_test['macro_f1']:.3f} macro-F1, with {draw_row[draw_index]} of {sum(draw_row)} draws correct. "
        f"Always predicting home win gave {benchmark['accuracy']:.1%} accuracy and "
        f"{benchmark['macro_f1']:.3f} macro-F1. {best_test['model']} using both form types had the highest "
        f"observed test macro-F1 ({best_test['macro_f1']:.3f}) and accuracy ({best_test['accuracy']:.1%}). "
        "Each model family achieved its highest test macro-F1 with attack and defense together. ",
    ])


def load_ai_examples() -> list[dict]:
 
    path = ROOT / "report" / "ai_examples.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
