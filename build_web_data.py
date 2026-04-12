from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ipl_predictor import build_training_frame, compute_summary_lists, normalize_city_name


OUTPUT_PATH = Path("site_data.json")

CURRENT_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]

TEAM_HOME_CITIES = {
    "Chennai Super Kings": ["Chennai"],
    "Delhi Capitals": ["Delhi", "Visakhapatnam"],
    "Gujarat Titans": ["Ahmedabad"],
    "Kolkata Knight Riders": ["Kolkata"],
    "Lucknow Super Giants": ["Lucknow"],
    "Mumbai Indians": ["Mumbai"],
    "Punjab Kings": ["Chandigarh", "New Chandigarh", "Dharamsala"],
    "Rajasthan Royals": ["Jaipur", "Guwahati"],
    "Royal Challengers Bengaluru": ["Bengaluru"],
    "Sunrisers Hyderabad": ["Hyderabad"],
}

PAR_SCORES = {
    "Ahmedabad": 188,
    "Bengaluru": 196,
    "Chandigarh": 182,
    "Chennai": 171,
    "Delhi": 184,
    "Dharamsala": 186,
    "Guwahati": 190,
    "Hyderabad": 181,
    "Jaipur": 179,
    "Kolkata": 186,
    "Lucknow": 174,
    "Mumbai": 192,
    "New Chandigarh": 183,
    "Pune": 178,
    "Sharjah": 176,
    "Abu Dhabi": 172,
    "Dubai": 177,
    "Visakhapatnam": 180,
}

VENUE_DIRECTORY = [
    {
        "city": "Ahmedabad",
        "stadium": "Narendra Modi Stadium",
        "tag": "Modern IPL venue",
        "detail": "One of the biggest cricket stadiums in the world and home venue for Gujarat Titans.",
    },
    {
        "city": "Bengaluru",
        "stadium": "M. Chinnaswamy Stadium",
        "tag": "City normalized",
        "detail": "Bangalore and Bengaluru are treated as the same city in the app.",
    },
    {
        "city": "Chandigarh",
        "stadium": "Punjab Cricket Association Stadium, Mohali",
        "tag": "Historical IPL venue",
        "detail": "Older IPL records often use Mohali, which is normalized under Chandigarh in the app.",
    },
    {
        "city": "Chennai",
        "stadium": "M. A. Chidambaram Stadium",
        "tag": "Classic IPL venue",
        "detail": "Chepauk remains one of the strongest home-advantage venues in IPL history.",
    },
    {
        "city": "Delhi",
        "stadium": "Arun Jaitley Stadium",
        "tag": "Renamed venue",
        "detail": "Older data may show Feroz Shah Kotla, but the current venue name is Arun Jaitley Stadium.",
    },
    {
        "city": "Dharamsala",
        "stadium": "Himachal Pradesh Cricket Association Stadium",
        "tag": "Scenic venue",
        "detail": "Used by Punjab Kings for selected home matches.",
    },
    {
        "city": "Guwahati",
        "stadium": "Barsapara Cricket Stadium",
        "tag": "Recent IPL venue",
        "detail": "Used in recent seasons as an additional Rajasthan Royals home venue.",
    },
    {
        "city": "Hyderabad",
        "stadium": "Rajiv Gandhi International Stadium",
        "tag": "Primary home ground",
        "detail": "Regular home venue for Sunrisers Hyderabad.",
    },
    {
        "city": "Jaipur",
        "stadium": "Sawai Mansingh Stadium",
        "tag": "Classic IPL venue",
        "detail": "Traditional home venue for Rajasthan Royals.",
    },
    {
        "city": "Kolkata",
        "stadium": "Eden Gardens",
        "tag": "Iconic venue",
        "detail": "Historic home ground for Kolkata Knight Riders.",
    },
    {
        "city": "Lucknow",
        "stadium": "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium",
        "tag": "Recent IPL venue",
        "detail": "Home venue for Lucknow Super Giants in the newer IPL era.",
    },
    {
        "city": "Mumbai",
        "stadium": "Wankhede Stadium",
        "tag": "Classic IPL venue",
        "detail": "Known for high-scoring chases and dew-assisted finishes.",
    },
    {
        "city": "New Chandigarh",
        "stadium": "Maharaja Yadavindra Singh International Cricket Stadium",
        "tag": "Recent IPL venue",
        "detail": "Modern Punjab Kings venue in Mullanpur near Chandigarh.",
    },
    {
        "city": "Pune",
        "stadium": "Maharashtra Cricket Association Stadium",
        "tag": "Historic IPL venue",
        "detail": "Featured in previous IPL seasons and neutral-phase schedules.",
    },
    {
        "city": "Sharjah",
        "stadium": "Sharjah Cricket Stadium",
        "tag": "UAE venue",
        "detail": "Used in the UAE phase of the IPL.",
    },
    {
        "city": "Abu Dhabi",
        "stadium": "Sheikh Zayed Stadium",
        "tag": "UAE venue",
        "detail": "Part of the IPL's UAE venue rotation.",
    },
    {
        "city": "Dubai",
        "stadium": "Dubai International Cricket Stadium",
        "tag": "UAE venue",
        "detail": "Another major IPL venue used during UAE-hosted phases.",
    },
    {
        "city": "Visakhapatnam",
        "stadium": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
        "tag": "Alternate home venue",
        "detail": "Used for selected Delhi Capitals matches in recent seasons.",
    },
]


def main() -> None:
    training_frame = build_training_frame()
    teams, cities = compute_summary_lists(training_frame)

    player_stats = (
        pd.read_csv("most_runs_average_strikerate.csv")[["batsman", "total_runs", "average", "strikerate"]]
        .sort_values(["total_runs", "strikerate"], ascending=[False, False])
        .head(20)
        .rename(
            columns={
                "batsman": "name",
                "total_runs": "runs",
                "average": "average",
                "strikerate": "strikeRate",
            }
        )
        .to_dict(orient="records")
    )

    team_profiles = (
        pd.read_csv("teamwise_home_and_away.csv")
        .assign(team=lambda df: df["team"].replace({"Royal Challengers Bangalore": "Royal Challengers Bengaluru"}))
        .sort_values("team")
        .to_dict(orient="records")
    )

    recent_cities = sorted({normalize_city_name(item["city"]) for item in VENUE_DIRECTORY})
    city_options = sorted(city for city in set(cities).union(recent_cities) if city != "Unknown")
    team_options = CURRENT_TEAMS

    payload = {
        "appName": "IPL Red Zone Predictor",
        "tagline": "A red-and-black IPL chase dashboard with stadium intel, team matchup context, and live pressure visuals.",
        "teams": team_options,
        "cities": city_options,
        "topBatters": player_stats,
        "teamProfiles": team_profiles,
        "venueDirectory": VENUE_DIRECTORY,
        "teamHomeCities": TEAM_HOME_CITIES,
        "parScores": PAR_SCORES,
        "historicalWindow": {
            "from": "IPL 2008",
            "to": "IPL 2019",
            "note": "Model training uses the local ball-by-ball dataset in this repo. Recent venue coverage is added separately for the frontend.",
        },
    }

    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
