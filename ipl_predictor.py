from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
}

CITY_NAME_MAP = {
    "Bangalore": "Bengaluru",
    "Bengaluru": "Bengaluru",
    "Bombay": "Mumbai",
    "Mohali": "New Chandigarh",
    "New Delhi": "Delhi",
    "Dharamsala": "Dharamshala",
}

FEATURE_COLUMNS = [
    "batting_team",
    "bowling_team",
    "city",
    "target",
    "current_score",
    "runs_left",
    "balls_left",
    "wickets_left",
    "balls_bowled",
    "crr",
    "rrr",
    "pressure",
    "runs_per_wicket",
]


@dataclass(frozen=True)
class MatchState:
    batting_team: str
    bowling_team: str
    city: str
    target: int
    score: int
    wickets_fallen: int
    overs_completed: int
    balls_in_over: int


def normalize_team_name(value: Any) -> Any:
    if pd.isna(value):
        return value
    return TEAM_NAME_MAP.get(str(value), str(value))


def normalize_city_name(value: Any) -> Any:
    if pd.isna(value):
        return value
    cleaned = str(value).strip()
    return CITY_NAME_MAP.get(cleaned, cleaned)


def _normalize_team_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        if column in normalized.columns:
            normalized[column] = normalized[column].map(normalize_team_name)
    return normalized


def _normalize_city_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        if column in normalized.columns:
            normalized[column] = normalized[column].map(normalize_city_name)
    return normalized


def build_training_frame(matches_path: str = "matches.csv", deliveries_path: str = "deliveries.csv") -> pd.DataFrame:
    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)

    matches = _normalize_team_columns(matches, ["team1", "team2", "winner"])
    matches = _normalize_city_columns(matches, ["city"])
    deliveries = _normalize_team_columns(deliveries, ["batting_team", "bowling_team"])

    first_innings = (
        deliveries.loc[deliveries["inning"] == 1]
        .groupby("match_id", as_index=False)["total_runs"]
        .sum()
        .rename(columns={"total_runs": "first_innings_runs"})
    )

    match_df = (
        matches.merge(first_innings, left_on="id", right_on="match_id", how="inner")
        .loc[lambda df: df["dl_applied"] == 0]
        .loc[lambda df: df["winner"].notna()]
        .copy()
    )
    match_df["city"] = match_df["city"].fillna("Unknown")

    chase_df = (
        match_df[["match_id", "city", "winner", "first_innings_runs"]]
        .merge(deliveries, on="match_id", how="inner")
        .loc[lambda df: df["inning"] == 2]
        .copy()
    )

    chase_df["is_legal_ball"] = (
        (chase_df["wide_runs"].fillna(0) == 0) & (chase_df["noball_runs"].fillna(0) == 0)
    ).astype(int)
    chase_df["balls_bowled"] = chase_df.groupby("match_id")["is_legal_ball"].cumsum()
    chase_df["current_score"] = chase_df.groupby("match_id")["total_runs"].cumsum()
    chase_df["target"] = chase_df["first_innings_runs"] + 1
    chase_df["runs_left"] = chase_df["target"] - chase_df["current_score"]

    dismissals = chase_df["player_dismissed"].notna().astype(int)
    chase_df["wickets_fallen"] = dismissals.groupby(chase_df["match_id"]).cumsum().clip(upper=10)
    chase_df["wickets_left"] = 10 - chase_df["wickets_fallen"]
    chase_df["balls_left"] = 120 - chase_df["balls_bowled"]

    balls_bowled = chase_df["balls_bowled"].replace(0, np.nan)
    balls_left = chase_df["balls_left"].replace(0, np.nan)
    wickets_left = chase_df["wickets_left"].replace(0, np.nan)

    chase_df["crr"] = (chase_df["current_score"] * 6 / balls_bowled).fillna(0.0)
    chase_df["rrr"] = (chase_df["runs_left"] * 6 / balls_left).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    chase_df["pressure"] = chase_df["rrr"] - chase_df["crr"]
    chase_df["runs_per_wicket"] = (
        chase_df["runs_left"] / wickets_left
    ).replace([np.inf, -np.inf], np.nan).fillna(chase_df["runs_left"])
    chase_df["result"] = (chase_df["batting_team"] == chase_df["winner"]).astype(int)

    final_df = chase_df.loc[
        (chase_df["balls_bowled"] > 0)
        & (chase_df["balls_left"] >= 0)
        & (chase_df["runs_left"] >= 0)
        & (chase_df["wickets_left"] >= 0),
        ["match_id", *FEATURE_COLUMNS, "result"],
    ].copy()

    final_df["city"] = final_df["city"].fillna("Unknown")
    return final_df.reset_index(drop=True)


def create_feature_row(state: MatchState) -> pd.DataFrame:
    wickets_fallen = int(np.clip(state.wickets_fallen, 0, 10))
    balls_bowled = int(np.clip(state.overs_completed * 6 + state.balls_in_over, 0, 120))
    balls_left = max(120 - balls_bowled, 0)
    wickets_left = max(10 - wickets_fallen, 0)
    score = max(state.score, 0)
    target = max(state.target, 1)
    runs_left = max(target - score, 0)

    crr = (score * 6 / balls_bowled) if balls_bowled else 0.0
    rrr = (runs_left * 6 / balls_left) if balls_left else 0.0
    pressure = rrr - crr
    runs_per_wicket = runs_left / wickets_left if wickets_left else float(runs_left)

    row = {
        "batting_team": normalize_team_name(state.batting_team),
        "bowling_team": normalize_team_name(state.bowling_team),
        "city": normalize_city_name(state.city or "Unknown"),
        "target": target,
        "current_score": score,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "balls_bowled": balls_bowled,
        "crr": crr,
        "rrr": rrr,
        "pressure": pressure,
        "runs_per_wicket": runs_per_wicket,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def compute_summary_lists(training_frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    teams = sorted(set(training_frame["batting_team"]).union(training_frame["bowling_team"]))
    cities = sorted(training_frame["city"].dropna().unique().tolist())
    return teams, cities
