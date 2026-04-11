from __future__ import annotations

import json
import pickle
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from ipl_predictor import MatchState, create_feature_row


ROOT_DIR = Path(__file__).resolve().parents[1]
PIPE_PATH = ROOT_DIR / "pipe.pkl"


def load_model():
    with PIPE_PATH.open("rb") as pipe_file:
        return pickle.load(pipe_file)


MODEL = load_model()


def build_projection(state: MatchState) -> list[dict]:
    rows: list[dict] = []
    current_run_rate = (state.score / state.overs_completed) if state.overs_completed else 8.0
    wickets_rate = state.wickets_fallen / max(state.overs_completed, 1)

    for over in range(state.overs_completed, 20):
        over_gap = max(over - state.overs_completed, 0)
        projected_score = int(round(state.score + over_gap * current_run_rate))
        projected_wickets = min(10, int(round(state.wickets_fallen + over_gap * wickets_rate)))
        projected_state = MatchState(
            batting_team=state.batting_team,
            bowling_team=state.bowling_team,
            city=state.city,
            target=state.target,
            score=projected_score,
            wickets_fallen=projected_wickets,
            overs_completed=over,
            balls_in_over=0,
        )
        feature_row = create_feature_row(projected_state)
        chasing_win_pct = float(MODEL.predict_proba(feature_row)[0, 1]) * 100
        rows.append(
            {
                "over": over,
                "projectedScore": projected_score,
                "projectedWickets": projected_wickets,
                "winChance": round(chasing_win_pct, 2),
            }
        )

    return rows


def build_story(chasing_win_pct: float, pressure: float, batting_team: str, bowling_team: str) -> dict[str, str]:
    if chasing_win_pct >= 75:
        headline = f"{batting_team} are strong favorites."
    elif chasing_win_pct >= 60:
        headline = f"{batting_team} are slightly ahead."
    elif chasing_win_pct >= 40:
        headline = "This match is right in the balance."
    elif chasing_win_pct >= 25:
        headline = f"{bowling_team} have the edge."
    else:
        headline = f"{bowling_team} are in control."

    if pressure <= -1.2:
        pressure_text = "The batting side is scoring quicker than the asking rate."
    elif pressure <= 0.8:
        pressure_text = "The asking rate is manageable and one good over can change the chase."
    elif pressure <= 2.5:
        pressure_text = "Pressure is building and the next couple of overs matter a lot."
    else:
        pressure_text = "This chase is under serious pressure."

    return {"headline": headline, "detail": pressure_text}


class handler(BaseHTTPRequestHandler):
    def _set_headers(self, status_code: int = 200) -> None:
        self.send_response(status_code)
        self.send_header("Content-type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)
        self.wfile.write(b"{}")

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))

            batting_team = str(payload["battingTeam"]).strip()
            bowling_team = str(payload["bowlingTeam"]).strip()
            city = str(payload["city"]).strip()
            target = int(payload["target"])
            score = int(payload["score"])
            overs_completed = int(payload["oversCompleted"])
            balls_in_over = int(payload["ballsInOver"])
            wickets_fallen = int(payload["wicketsFallen"])

            if batting_team == bowling_team:
                raise ValueError("Choose two different teams.")
            if target < 1:
                raise ValueError("Target must be at least 1.")
            if score < 0 or score > target:
                raise ValueError("Current score must stay between 0 and the target.")
            if overs_completed < 0 or overs_completed > 19:
                raise ValueError("Completed overs must stay between 0 and 19.")
            if balls_in_over < 0 or balls_in_over > 5:
                raise ValueError("Balls into the over must stay between 0 and 5.")
            if wickets_fallen < 0 or wickets_fallen > 9:
                raise ValueError("Wickets lost must stay between 0 and 9.")

            state = MatchState(
                batting_team=batting_team,
                bowling_team=bowling_team,
                city=city,
                target=target,
                score=score,
                wickets_fallen=wickets_fallen,
                overs_completed=overs_completed,
                balls_in_over=balls_in_over,
            )
            feature_row = create_feature_row(state)
            chasing_win_pct = float(MODEL.predict_proba(feature_row)[0, 1]) * 100

            balls_bowled = overs_completed * 6 + balls_in_over
            balls_left = max(120 - balls_bowled, 0)
            runs_left = max(target - score, 0)
            wickets_left = 10 - wickets_fallen
            crr = (score * 6 / balls_bowled) if balls_bowled else 0.0
            rrr = (runs_left * 6 / balls_left) if balls_left else 0.0
            pressure = rrr - crr
            resource_score = max(0, min(100, int(round((balls_left * 0.45) + (wickets_left * 4.5)))))
            projected_final_score = round(score + crr * (balls_left / 6)) if balls_left else score
            last_five_overs_need = min(runs_left, round(rrr * min(30, balls_left) / 6)) if balls_left else 0
            boundaries_needed = -(-runs_left // 4) if runs_left else 0
            balls_per_boundary = round(balls_left / boundaries_needed, 1) if boundaries_needed else 0
            story = build_story(chasing_win_pct, pressure, batting_team, bowling_team)

            response = {
                "ok": True,
                "story": story,
                "favoriteTeam": batting_team if chasing_win_pct >= 50 else bowling_team,
                "chasingWinPct": round(chasing_win_pct, 2),
                "bowlingWinPct": round(100 - chasing_win_pct, 2),
                "runsLeft": runs_left,
                "ballsLeft": balls_left,
                "wicketsLeft": wickets_left,
                "currentRunRate": round(crr, 2),
                "requiredRunRate": round(rrr, 2),
                "pressure": round(pressure, 2),
                "resourceScore": resource_score,
                "projectedFinalScore": projected_final_score,
                "lastFiveOversNeed": last_five_overs_need,
                "ballsPerBoundary": balls_per_boundary,
                "projection": build_projection(state),
            }
            self._set_headers(200)
            self.wfile.write(json.dumps(response).encode("utf-8"))
        except Exception as exc:
            self._set_headers(400)
            self.wfile.write(json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
