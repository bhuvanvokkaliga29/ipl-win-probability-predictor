# IPL Red Zone Predictor

Red-and-black IPL win prediction web app focused on second-innings chase scenarios.

The project combines a trained historical chase model with a more interactive frontend that highlights:

- stadium-aware chase setup
- batting team vs bowling team context
- live win probability and pressure visuals
- phase-by-phase chase breakdown
- venue intelligence and home-vs-away profiles
- a cleaner, more polished fan-style UI for web deployment

## What Changed

This version removes the old `Historical model window` card from the hero area and replaces it with a stronger match-prediction layout.

New experience upgrades include:

- red and black visual theme
- stadium intel panel
- team matchup meter
- interactive pressure graph
- chase breakdown cards
- legacy batting leaders board
- better hero messaging and dashboard copy

## Stack

- Frontend: `index.html`, `styles.css`, `script.js`
- API: `api/predict.py`
- Local Flask app: `app.py`
- Model training: `train_model.py`
- Shared feature engineering: `ipl_predictor.py`
- Frontend data bundle builder: `build_web_data.py`

## Prediction Inputs

The live prediction flow is built around:

- stadium city
- batting team
- bowling team
- target
- current score
- overs completed
- balls in current over
- wickets lost

The backend model uses team names, city, score state, wickets, balls left, current run rate, required run rate, pressure, and related chase features.

## Data Notes

- The trained chase model in this repo is based on the local historical IPL dataset covering `IPL 2008` through `IPL 2019`.
- The web app still includes modern venue guidance and cleaner city normalization so the product feels more current.
- `Bangalore` is normalized to `Bengaluru`.
- `Mohali` is normalized under `Chandigarh`.
- Some frontend venue and par-score insights are curated display features layered on top of the historical model.

## Local Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python build_web_data.py
python app.py
```

Open `http://127.0.0.1:5000`.

If you only want to serve the static files separately, you can still use:

```bash
python -m http.server 3000
```

## Vercel Deploy

1. Push the repo to GitHub.
2. Import it into Vercel.
3. Vercel serves the static frontend from the repo root.
4. `api/predict.py` handles prediction requests as the serverless Python function.

## Important Files

- `index.html`: main UI layout
- `styles.css`: red/black theme and responsive dashboard styling
- `script.js`: picker logic, charts, venue intel, and dashboard rendering
- `api/predict.py`: live prediction API for Vercel
- `app.py`: local Flask runner for the same frontend and prediction flow
- `site_data.json`: frontend bundle for teams, venues, profiles, and batting leaders
- `build_web_data.py`: rebuilds `site_data.json`
- `pipe.pkl`: trained model used for predictions

## Refreshing The Data Bundle

```bash
python train_model.py
python build_web_data.py
```

## Manual Git Commit

You said you want to commit yourself for your streak, so here are the commands to run manually after reviewing the changes:

```bash
git status
git add index.html styles.css script.js site_data.json build_web_data.py README.md
git commit -m "Revamp IPL predictor UI with red-black dashboard and venue insights"
git push origin main
```

If your branch is not `main`, replace it with your branch name.
