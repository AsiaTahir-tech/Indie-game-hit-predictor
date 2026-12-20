# Getting started – step by step

For Asia and Malaika. Do the parts in order. Total hands-on time is about 1 hour; the scrapers then run by themselves for about 2 hours.

---

## Part A · Create the GitHub repository (Asia, 10 minutes)

1. Both of you: make a free account at **github.com** (Sign up) if you do not have one. Tell each other your usernames.
2. Asia: sign in, click the **+** at the top right → **New repository**.
3. Repository name: `Indie-game-hit-predictor`. Choose **Public** (or Private and later add your instructor). Tick **Add a README file**. Click **Create repository**.
4. Add Malaika: in the repository click **Settings** → **Collaborators** → **Add people** → type Malaika's username → **Add**.
5. Malaika: open the invitation email from GitHub (or github.com/notifications) and click **Accept invitation**.
6. Copy the repository link (for example `https://github.com/AsiaTahir-tech/Indie-game-hit-predictor`) and put it in section 7 of the proposal.

### How to upload (commit) files without installing anything
1. Open the repository on github.com → open the folder you want (or stay at the top) → **Add file** → **Upload files**.
2. Drag the file(s) or a whole folder into the page (dragging a folder keeps its structure in Chrome).
3. Under *Commit changes*, write a short message such as `Add SteamSpy scraper` → **Commit changes**.

**Important:** each of you uploads **your own files from your own account**, and you commit in several small steps as you work (not one big upload at the end). The instructor checks the history.

### Who uploads what

| Order | Who | Upload | Commit message example |
| --- | --- | --- | --- |
| 1 | Asia | `README.md`, `requirements.txt`, `GETTING_STARTED.md` (replace the auto-made README) | `Add project README and requirements` |
| 2 | Malaika | `scraper/01_steamspy_scraper.ipynb` | `Add SteamSpy scraper` |
| 3 | Asia | `scraper/02_steam_store_scraper.ipynb` | `Add Steam Store scraper` |
| 4 | Malaika | `data/raw/steam_search_sample_raw.csv`, `data/raw/appids_sample.csv`, `data/raw/steamspy_raw.csv` (after running) | `Add raw SteamSpy data` |
| 5 | Asia | `data/raw/steam_store_raw.csv` (after running) | `Add raw Steam Store data` |
| 6 | Asia | `notebooks/03_data_cleaning.ipynb` (after running), `data/clean/indie_games_clean.csv` | `Add cleaning notebook and clean dataset` |
| 7 | Malaika | `notebooks/04_eda.ipynb` (after running), `results/tag_hit_rate_interactive.html` | `Add EDA notebook` |
| 8 | Asia | `notebooks/05_model_training.ipynb` after running sections 1–5 | `Add preprocessing, feature selection, imputation comparison` |
| 9 | Malaika | `notebooks/05_model_training.ipynb` fully run, `results/*.csv` | `Add model comparison, tuning and test evaluation` |
| 10 | Asia | `model/indie_hit_model.joblib` | `Add saved final model` |

Always upload notebooks **after running them** (in Colab: *File → Download → Download .ipynb*), so the charts and printed results are saved inside them.

---

## Part B · Set up one shared Google Drive folder (Asia, 5 minutes)

Using one shared folder means files made by one of you appear for the other automatically.

1. Asia: open **drive.google.com** → **New** → **Folder** → name it exactly `Indie-game-hit-predictor`.
2. Inside it, create the folders `data`, then inside `data` create `raw` and `clean`. (The notebooks also create any missing folders themselves.)
3. Right-click the `Indie-game-hit-predictor` folder → **Share** → add Malaika's Gmail as **Editor**.
4. Malaika: in Google Drive open **Shared with me** → right-click `Indie-game-hit-predictor` → **Organize** → **Add shortcut** → choose **My Drive**. This puts it at `MyDrive/Indie-game-hit-predictor`, where the notebooks look for it.

---

## Part C · Run the scrapers in Google Colab (both, at the same time)

Google Colab runs Python in your browser for free on Google's computers. Nothing to install.

### Malaika – SteamSpy scraper (start first)
1. Go to **colab.research.google.com** and sign in with your Google account.
2. **File → Upload notebook** → choose `scraper/01_steamspy_scraper.ipynb`.
3. **Runtime → Run all**. When asked, allow access to Google Drive.
4. After about 5 minutes it prints `Saved the appid list for Asia`. Tell Asia to start.
5. Keep the tab open for about 1.5 hours. It prints progress every 100 games.

### Asia – Steam Store scraper (start when Malaika says the list is saved)
1. In Colab: **File → Upload notebook** → `scraper/02_steam_store_scraper.ipynb`.
2. **Runtime → Run all**, allow Google Drive.
3. It reads `appids_sample.csv` from the shared folder. Keep the tab open for about 2 hours.

### If Colab disconnects or stops
Just **Runtime → Run all** again. Finished games are saved and skipped, so it continues where it stopped. If you see many `429 Too Many Requests` messages, the scraper is already slowing down by itself; leave it running.

Tips: keep the laptop plugged in and stop it from sleeping. A free Colab account can run only a limited number of notebooks at once ("Too many sessions"); if that happens, run the second scraper from another Google account and upload `appids_sample.csv` when it asks. Free sessions can also stop after about 90 minutes of no clicking; clicking in the tab now and then helps.

---

## Part D · Cleaning, EDA and modelling

When both raw files exist in `data/raw/`:

1. **Asia:** upload and run `notebooks/03_data_cleaning.ipynb` (under a minute). It saves `data/clean/indie_games_clean.csv`. Check the last line: it must say at least **2,500 games**.
2. **Malaika:** upload and run `notebooks/04_eda.ipynb` (about a minute).
3. **Model:** upload and run `notebooks/05_model_training.ipynb` (15–30 minutes). It saves the model and the result tables.

If the cleaning notebook ends with fewer than 2,500 games: delete `steam_search_sample_raw.csv` and `appids_sample.csv` from `data/raw/`, set `TARGET_GAMES` in notebook 01 to 6000, and run both scrapers again. Games already fetched are skipped, so only the new ones are requested.

---

## Part E · Before the viva

Each of you should be able to explain, for every notebook: what each step does, why we chose it, and the limitations in section 10 of the model notebook. Read the markdown text above every code cell: it is written to explain the decisions.
