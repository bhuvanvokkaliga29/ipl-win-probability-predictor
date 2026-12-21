"""Unit tests for IPL Win Probability Predictor feature engineering and API helpers."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ipl_predictor import (
    FEATURE_COLUMNS,
    MatchState,
    create_feature_row,
    normalize_city_name,
    normalize_team_name,
)
from api.predict import MODEL, build_projection, build_story


class TestIPLPredictor(unittest.TestCase):
    def test_team_and_city_name_normalization(self):
        self.assertEqual(normalize_team_name("Delhi Daredevils"), "Delhi Capitals")
        self.assertEqual(normalize_team_name("Kings XI Punjab"), "Punjab Kings")
        self.assertEqual(
            normalize_team_name("Royal Challengers Bengaluru"),
            "Royal Challengers Bangalore",
        )
        self.assertEqual(normalize_city_name("Bangalore"), "Bengaluru")
        self.assertEqual(normalize_city_name("Bombay"), "Mumbai")
        self.assertEqual(normalize_city_name("Mohali"), "New Chandigarh")

    def test_create_feature_row_calculates_rates_and_columns(self):
        state = MatchState(
            batting_team="Royal Challengers Bengaluru",
            bowling_team="Mumbai Indians",
            city="Bangalore",
            target=180,
            score=90,
            wickets_fallen=2,
            overs_completed=10,
            balls_in_over=0,
        )
        df = create_feature_row(state)
        self.assertEqual(list(df.columns), FEATURE_COLUMNS)
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["batting_team"], "Royal Challengers Bangalore")
        self.assertEqual(row["city"], "Bengaluru")
        self.assertEqual(row["runs_left"], 90)
        self.assertEqual(row["balls_left"], 60)
        self.assertEqual(row["wickets_left"], 8)
        self.assertAlmostEqual(row["crr"], 9.0, places=4)
        self.assertAlmostEqual(row["rrr"], 9.0, places=4)
        self.assertAlmostEqual(row["pressure"], 0.0, places=4)

    def test_create_feature_row_handles_zero_balls_and_all_out_safely(self):
        start_state = MatchState(
            batting_team="Chennai Super Kings",
            bowling_team="Kolkata Knight Riders",
            city="Chennai",
            target=175,
            score=0,
            wickets_fallen=0,
            overs_completed=0,
            balls_in_over=0,
        )
        df_start = create_feature_row(start_state)
        self.assertEqual(df_start.iloc[0]["crr"], 0.0)
        self.assertEqual(df_start.iloc[0]["balls_left"], 120)

        all_out_state = MatchState(
            batting_team="Chennai Super Kings",
            bowling_team="Kolkata Knight Riders",
            city="Chennai",
            target=175,
            score=140,
            wickets_fallen=10,
            overs_completed=19,
            balls_in_over=3,
        )
        df_out = create_feature_row(all_out_state)
        self.assertEqual(df_out.iloc[0]["wickets_left"], 0)
        self.assertEqual(df_out.iloc[0]["runs_per_wicket"], 35.0)

    def test_model_prediction_bounds_and_chase_monotonicity(self):
        comfortable = MatchState(
            batting_team="Mumbai Indians",
            bowling_team="Chennai Super Kings",
            city="Mumbai",
            target=150,
            score=135,
            wickets_fallen=1,
            overs_completed=16,
            balls_in_over=0,
        )
        difficult = MatchState(
            batting_team="Mumbai Indians",
            bowling_team="Chennai Super Kings",
            city="Mumbai",
            target=220,
            score=95,
            wickets_fallen=7,
            overs_completed=16,
            balls_in_over=0,
        )
        p_comfort = float(MODEL.predict_proba(create_feature_row(comfortable))[0, 1])
        p_diff = float(MODEL.predict_proba(create_feature_row(difficult))[0, 1])
        self.assertGreaterEqual(p_comfort, 0.0)
        self.assertLessEqual(p_comfort, 1.0)
        self.assertGreaterEqual(p_diff, 0.0)
        self.assertLessEqual(p_diff, 1.0)
        self.assertGreater(p_comfort, p_diff)

    def test_build_story_and_projection(self):
        story = build_story(82.0, -2.0, "Mumbai Indians", "Chennai Super Kings")
        self.assertIn("Mumbai Indians", story["headline"])
        self.assertIn("quicker", story["detail"])

        state = MatchState(
            batting_team="Mumbai Indians",
            bowling_team="Chennai Super Kings",
            city="Mumbai",
            target=180,
            score=100,
            wickets_fallen=2,
            overs_completed=12,
            balls_in_over=0,
        )
        proj = build_projection(state)
        self.assertEqual(len(proj), 8)  # overs 12..19
        self.assertEqual(proj[0]["over"], 12)
        self.assertEqual(proj[-1]["over"], 19)
        for point in proj:
            self.assertGreaterEqual(point["winChance"], 0.0)
            self.assertLessEqual(point["winChance"], 100.0)


if __name__ == "__main__":
    unittest.main()
