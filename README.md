# IPL Chase Lab

Vercel-ready IPL win prediction app with:

- a static web frontend
- a Python prediction API
- cleaned city naming such as `Bangalore -> Bengaluru`
- a curated modern IPL venue directory including places like `Guwahati`, `Lucknow`, and `New Chandigarh`

## Stack

- Frontend: `index.html`, `styles.css`, `script.js`
- API: `api/predict.py`
- Model training: `train_model.py`
- Shared feature engineering: `ipl_predictor.py`

## Data Notes

- The prediction model is trained from the local ball-by-ball dataset in this repo, which covers `IPL 2008` through `IPL 2019`.
- The frontend also includes a cleaned venue guide with newer IPL locations so the app feels current even when the local historical CSV is older.
- `Bangalore` and `Bengaluru` are normalized into one city.
- `Mohali` is normalized under `Chandigarh` for the historical city list.

## Local Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python build_web_data.py
python -m http.server 3000
```

Then open `http://localhost:3000`.

## Vercel Deploy

1. Push this repo to GitHub.
2. Import the repo into Vercel.
3. Vercel will serve the static frontend from the repo root.
4. The Python function at `api/predict.py` handles live predictions.

No Streamlit setup is required anymore.

## Important Files

- `index.html`: main Vercel frontend
- `script.js`: client-side app logic
- `styles.css`: colorful website UI
- `api/predict.py`: serverless prediction API for Vercel
- `site_data.json`: frontend data bundle for teams, cities, batters, and venues
- `pipe.pkl`: trained prediction model used by the API

## Refreshing The Data Bundle

```bash
python train_model.py
python build_web_data.py
```
