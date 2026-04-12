# 🏏 IPL Red Zone Predictor

> **Real-time IPL match prediction with stadium intelligence, live pressure visuals, and venue-aware chase analytics.**

A red-and-black IPL win probability engine for second-innings chase scenarios. Powered by ensemble machine learning, venue analysis, and interactive team matchup context.

### ✨ Key Features

🎯 **Stadium-First Prediction**
- Venue-aware win probability calculations
- Home vs Away team performance profiles
- Par-score intelligence for all 13 IPL 2026 cities

🏟️ **Interactive Dashboard**
- Live phase-by-phase chase breakdown
- Real-time pressure meter and required run rate tracker
- Team matchup meter (batting vs bowling analysis)
- Venue comfort indicators

📊 **Intelligent Analytics**
- Ensemble model (Logistic Regression + Random Forest + Extra Trees)
- Historical IPL dataset (2008-2019) with modern venue updates
- Feature engineering: current run rate, required run rate, pressure metrics
- Model accuracy: **79.64%** | ROC-AUC: **0.8891**

🌍 **IPL 2026 Coverage**
Supporting all 13 official IPL 2026 venues:
- Ahmedabad | Bengaluru | Chennai | Delhi | Dharamshala | Guwahati | Hyderabad | Jaipur | Kolkata | Lucknow | Mumbai | New Chandigarh | Raipur

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | HTML5, CSS3 (Red/Black Theme), Vanilla JavaScript |
| **Backend** | Flask (Local), Vercel Serverless Python |
| **ML Model** | scikit-learn (Ensemble) |
| **Data** | CSV datasets, site_data.json bundle |
| **Deployment** | Vercel + GitHub |

## 📝 How It Works

### Prediction Engine
1. User selects **stadium city** → loads venue intelligence
2. Inputs **batting team**, **bowling team** → calculates team metrics
3. Enters **target**, **current score**, **overs/balls/wickets** → builds match state
4. Model predicts **win probability** using ensemble voting

### Behind the Scenes
- **Categorical Features**: Batting team, Bowling team, City
- **Numeric Features**: Target, Score, Balls left, Wickets left, CRR, RRR, Pressure, Runs/Wicket
- **Ensemble**: 3 models vote (Logistic Regression, Random Forest, Extra Trees)
- **Output**: Win probability %, required run rate, pressure rating

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation & Local Run

```bash
# Clone and setup
git clone https://github.com/bhuvanvokkaliga29/ipl-win-probability-predictor.git
cd ipl-win-probability-predictor

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Train model (optional - skip if using pre-trained)
python train_model.py

# Generate web data
python build_web_data.py

# Start local server
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Alternative: Static Server Only
```bash
python -m http.server 3000
# Open http://127.0.0.1:3000
```

---

## 📦 Project Structure

```
ipl-win-probability-predictor/
├── index.html                    # Main UI layout
├── styles.css                    # Red/black theme styling
├── script.js                     # Pickers, charts, venue logic
├── app.py                        # Local Flask server
├── train_model.py                # Model training pipeline
├── ipl_predictor.py              # Feature engineering & preprocessing
├── build_web_data.py             # Generates site_data.json
├── api/                          
│   └── predict.py                # Vercel serverless function
├── artifacts/
│   ├── model_bundle.pkl          # Trained ensemble model
│   └── model_metrics.json        # Performance metrics
└── data files                    # matches.csv, deliveries.csv, etc.
```
---

## 🎮 Using the Dashboard

### Input Fields
| Field | Purpose |
|-------|---------|
| **City** | Select IPL 2026 venue (affects venue intelligence) |
| **Batting Team** | Team chasing the target |
| **Bowling Team** | Team defending |
| **Target** | Runs needed by batting team |
| **Current Score** | Runs scored so far |
| **Overs Completed** | Overs bowled in the chase |
| **Balls in Over** | Balls completed in current over (0-5) |
| **Wickets Lost** | Wickets fallen (0-9) |

### Output Cards
- **Win Probability**: Percentage chance batting team wins
- **Pressure Meter**: Match pressure indicator
- **Phase Breakdown**: Run distribution across overs
- **Matchup Meter**: Batting skill vs Bowling strength
- **Venue Directory**: All 13 city stadiums with details
- **Team Profiles**: Home vs Away win rates

---

## 📊 Model Performance

```
Training Results (IPL 2008-2019):
├── Logistic Regression: 78.66% accuracy | AUC 0.8617
├── Random Forest:       78.90% accuracy | AUC 0.8873
├── Extra Trees:         79.16% accuracy | AUC 0.8761
└── Ensemble (Voting):   79.64% accuracy | AUC 0.8891 ✨
```

---

## 🌐 Deployment

### Vercel Deploy
1. Push code to GitHub
2. Connect repo to Vercel
3. Vercel serves static files from root
4. `api/predict.py` runs as serverless function
5. Site live at your Vercel domain

### GitHub Integration
- Auto-deploys on every `git push main`
- Model artifacts included in repo
- No additional setup required

---

## 🔄 Updating the Model

```bash
# Retrain model with new data
python train_model.py

# Regenerate web data bundle
python build_web_data.py

# Commit and push
git add artifacts/ pipe.pkl site_data.json
git commit -m "train: Retrain model with latest IPL data"
git push
```

---

## 📝 Data Notes

| Item | Details |
|------|---------|
| **Training Window** | IPL 2008 - IPL 2019 (historical) |
| **Venues** | 13 official IPL 2026 cities |
| **Teams** | 10 current IPL franchises |
| **City Normalization** | Bangalore → Bengaluru, Mohali → New Chandigarh |
| **Par Scores** | Curated average chasing targets per venue |

---

## 📋 Important Files

| File | Purpose |
|------|---------|
| `train_model.py` | Trains ensemble classifier |
| `app.py` | Flask development server |
| `api/predict.py` | Vercel API endpoint |
| `site_data.json` | Frontend data bundle (cities, teams, venues, par scores) |
| `pipe.pkl` | Legacy pipeline for compatibility |
| `artifacts/model_bundle.pkl` | Current trained model |
| `artifacts/model_metrics.json` | Performance metrics snapshot |

---

## 🤝 Contributing

1. Fork the repo
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

This project is open source. Built for IPL enthusiasts and cricket analytics fans.

---

## 👤 Author

Created with ❤️ for IPL fans. Built with Python, ML, and interactive web design.
