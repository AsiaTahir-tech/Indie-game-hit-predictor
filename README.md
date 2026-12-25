# Indie Game Hit Predictor

**CS4135 Data Science Technologies – Semester Project**
Asia Tahir · Malaika Malik

Will a new indie game on Steam become a hit? This project predicts it from information on the game's Steam store page: price, languages, platforms, screenshots, trailers, genres, community tags, PC requirements, description and whether the developer published the game itself.

A **hit** = at least **500 user reviews** with at least **80% positive**. Reviews are used only to build this label, never as model inputs.

> Data comes from the Steam Store and SteamSpy. This is a student project and is not endorsed by or affiliated with Valve or Steam.

---

## Project structure

```
Indie-game-hit-predictor/
├── README.md
├── GETTING_STARTED.md            step-by-step: GitHub, Google Colab, who runs what
├── requirements.txt
├── scraper/
│   ├── 01_steamspy_scraper.ipynb     Malaika – random game sample from Steam search + SteamSpy API (tags, review counts)
│   └── 02_steam_store_scraper.ipynb  Asia    – Steam Store hidden JSON API (store page data)
├── data/
│   ├── raw/                      raw scraped CSVs (created by the scrapers)
│   └── clean/                    indie_games_clean.csv (created by the cleaning notebook)
├── notebooks/
│   ├── 03_data_cleaning.ipynb    Asia
│   ├── 04_eda.ipynb              Malaika
│   └── 05_model_training.ipynb   Asia (sections 1–5, 9) + Malaika (sections 6–8, 10)
├── model/
│   └── indie_hit_model.joblib    saved final model (created by notebook 05)
├── results/                      comparison tables and the interactive Plotly chart
└── app/                          Deliverable 3 – Streamlit web app
    ├── backend.py                Asia    – loads the model, validates input, predicts
    ├── streamlit_app.py          Malaika – pages, form, charts, data & limitations
    ├── requirements.txt          pinned versions for Streamlit Community Cloud
    └── data/                     small result tables shown in the app
```

## Data sources

| Source | What we collect | Limits we respect |
| --- | --- | --- |
| Steam Store search `store.steampowered.com/search/results/?tags=492&json=1` (the JSON API behind the search page) | Random sample of indie games released 2018 – mid 2024: appid, title, release date text | `/search/` not disallowed in robots.txt; 1 request every 1.5 s |
| [SteamSpy API](https://steamspy.com/api.php) | Per-game community tags, languages, positive/negative review counts, developer/publisher (hashed) | robots.txt allows all; 1 request per second; each game requested once |
| Steam Store `store.steampowered.com/api/appdetails` (the JSON API behind store pages) | Type, release date, price, platforms, languages, categories, genres, screenshots, trailers, achievements, age rating, descriptions, minimum PC requirements | `/api/` not disallowed in robots.txt; 1 request every 1.5 s; Steam Web API terms (100,000 calls/day) |

No logins, CAPTCHAs or paywalls are touched. Developer and publisher names are replaced by a SHA-256 hash in the scraper, so **no personal data is stored**.

## How to run

Everything runs in **Google Colab** (free, in the browser, nothing to install). See `GETTING_STARTED.md` for screenshots-free, click-by-click steps.

1. Put the project folder `Indie-game-hit-predictor` in Google Drive under `MyDrive/` (one member shares it with the other).
2. Run the notebooks **in this order** (in Colab: *File → Upload notebook*, then *Runtime → Run all*):

| Step | Notebook | Run time | Produces |
| --- | --- | --- | --- |
| 1 | `scraper/01_steamspy_scraper.ipynb` | ~5 min sample + ~1.5 h SteamSpy | `data/raw/steam_search_sample_raw.csv`, `data/raw/appids_sample.csv`, `data/raw/steamspy_raw.csv` |
| 2 | `scraper/02_steam_store_scraper.ipynb` (can start as soon as `appids_sample.csv` exists) | ~2 h | `data/raw/steam_store_raw.csv` |
| 3 | `notebooks/03_data_cleaning.ipynb` | < 1 min | `data/clean/indie_games_clean.csv` |
| 4 | `notebooks/04_eda.ipynb` | ~1 min | charts, `results/tag_hit_rate_interactive.html` |
| 5 | `notebooks/05_model_training.ipynb` | 15–30 min | `model/indie_hit_model.joblib`, `results/*.csv` |

The scrapers save after every game. If Colab disconnects, run them again and they continue where they stopped.

**Running locally instead of Colab:** `pip install -r requirements.txt`, then open the notebooks with Jupyter from inside their folders (`scraper/` or `notebooks/`); paths resolve to the project root automatically.

## Web app (Deliverable 3)

**Live app:** https://indie-game-hit-predictor.streamlit.app

The app has four pages:
1. **Predict** – describe a store page (price, languages, platforms, screenshots, trailers, genres, Steam features, tags, short description). The model returns a score, a verdict (likely hit / too close to call / unlikely), how the game ranks against the 4,500 games in our data, and "what if" changes.
2. **Findings** – interactive Plotly charts of the main patterns (hit rate by price, languages, trailers, release year, community tags).
3. **Model** – before/after tuning comparison, test results on 2023 – 2024 games, permutation importance, the imputation and hit-definition comparisons.
4. **Data & limitations** – where the data came from, the scraping rules, and when not to trust a prediction.

Wrong or missing input never crashes the app: `backend.validate_inputs()` checks every field and shows a clear message (e.g. "Price: “abc” is not a number"); optional fields left empty are filled by the model's training-data median.

**Run it locally:**
```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```
**Deploy:** share.streamlit.io → Create app → repository `AsiaTahir-tech/Indie-game-hit-predictor`, branch `main`, main file `app/streamlit_app.py` → Advanced settings → Python 3.12 → Deploy. The model was saved with scikit-learn 1.6.1, so `app/requirements.txt` pins that version.

## Method in short

- **Sampling:** Steam search pages for the Indie tag are fetched in random order; games released 2018-01-01 to 2024-06-30 are kept until 4,500 are collected. (SteamSpy's own indie list was tried first but returns only ~1,000 of the most-owned games, which would bias the sample towards hits.)
- **Cleaning:** duplicates from retries removed; inner join on `appid`; only released games of type `game`; release dates parsed from several text formats; window 2018-01-01 to 2024-06-30 (every game at least 2.5 years on sale); prices to USD; languages, RAM and storage parsed out of HTML; categories, genres and the 25 most common tags turned into yes/no columns; leaky columns removed.
- **EDA:** imbalance and hit rate by year, distributions and skew, IQR and Z-score outlier checks (outliers kept, `log1p` in the pipeline), hit rate by price, store-page effort, genres, tags and month, Spearman correlations, interactive Plotly tag chart.
- **Modelling:** scikit-learn pipelines; TF-IDF + Truncated SVD on the short description (feature extraction); mutual-information feature selection for LR and KNN; median vs KNN imputation compared; Logistic Regression, KNN, Random Forest and HistGradientBoosting compared with a dummy baseline; randomized search tuning; **TimeSeriesSplit (5 folds)** on 2018–2022 games and a final test on 2023–mid 2024 games; PR-AUC as main metric; threshold chosen on out-of-fold predictions; permutation importance, calibration, error analysis and limitations.

## Results

The model notebook prints all results and writes them to `results/`:
- `model_comparison_before_after.csv` – every model's cross-validated PR-AUC, ROC-AUC and F1 before and after tuning
- `imputation_comparison.csv` – median vs KNN imputation
- `test_metrics.csv` – final scores on the future test games

## Using the saved model

```python
import joblib, pandas as pd
bundle = joblib.load('model/indie_hit_model.joblib')
model, threshold, features = bundle['pipeline'], bundle['threshold'], bundle['features']
# game_df: a DataFrame with one row and the columns listed in `features`
prob = model.predict_proba(game_df[features])[:, 1][0]
print('hit probability', prob, '->', 'likely hit' if prob >= threshold else 'unlikely hit')
```

Load the model with the same scikit-learn version it was saved with (`bundle['sklearn_version']`).

## Limitations

Store pages are scraped today, not on launch day; removed games are missing; reviews only roughly track sales; the hit threshold is a choice; community tags are added after release. The model ranks games by how much their store page resembles past hits. It does not see marketing, streamers or game quality. Full discussion: section 10 of `05_model_training.ipynb`.

## Team

| Member | Responsibilities |
| --- | --- |
| Asia Tahir | Steam Store scraper, data cleaning, feature engineering and selection, imputation comparison, Logistic Regression and KNN, saving the model, web-app backend |
| Malaika Malik | Game sampling from Steam search and SteamSpy scraper, EDA and Plotly chart, Random Forest and Gradient Boosting, tuning, test evaluation, limitations analysis, web-app frontend |
