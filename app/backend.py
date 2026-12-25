"""
Backend for the Indie Game Hit Predictor web app.
Author: Asia Tahir · CS4135 Data Science Technologies

Everything that is not page layout lives here:
  * loading the trained model and the clean dataset
  * checking (validating) what the user typed, without ever crashing
  * turning the form answers into the exact 70 columns the model was trained on
  * making the prediction and the "what if" comparisons

The frontend (streamlit_app.py) only calls the functions in this file.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# File locations (relative to the repository root, so it works locally and on
# Streamlit Community Cloud)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "model" / "indie_hit_model.joblib"
CLEAN_DATA_PATH = REPO_ROOT / "data" / "clean" / "indie_games_clean.csv"
APP_DATA_DIR = Path(__file__).resolve().parent / "data"

# How close to the threshold a probability must be to be called "uncertain"
UNCERTAIN_BAND = 0.05

# ---------------------------------------------------------------------------
# Options shown in the form. The keys are the model's column names.
# ---------------------------------------------------------------------------
GENRES = {
    "genre_action": "Action", "genre_adventure": "Adventure", "genre_casual": "Casual",
    "genre_rpg": "RPG", "genre_simulation": "Simulation", "genre_strategy": "Strategy",
    "genre_sports": "Sports", "genre_racing": "Racing",
    "genre_massively_multiplayer": "Massively Multiplayer",
}
CATEGORIES = {
    "cat_single_player": "Single-player", "cat_multi_player": "Multi-player",
    "cat_coop": "Co-op", "cat_pvp": "PvP", "cat_cloud": "Steam Cloud saves",
    "cat_workshop": "Steam Workshop", "cat_vr": "VR support",
    "cat_in_app_purchases": "In-app purchases",
    "cat_remote_play_together": "Remote Play Together", "cat_leaderboards": "Leaderboards",
}
CONTROLLER_OPTIONS = {"none": "No controller support", "partial": "Partial", "full": "Full"}
AGE_OPTIONS = [0, 13, 16, 17, 18]

# Limits used by the validator: (smallest allowed, largest allowed)
LIMITS = {
    "price_usd": (0.0, 200.0),
    "n_languages": (1, 110),
    "n_audio_languages": (0, 110),
    "n_screenshots": (0, 200),
    "n_movies": (0, 50),
    "n_achievements": (0, 5000),
    "about_words": (0, 10000),
    "about_images": (0, 200),
    "min_ram_gb": (0.0625, 64.0),
    "min_storage_gb": (0.001, 500.0),
}
SHORT_DESC_MAX_CHARS = 400


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load the saved model bundle (pipeline + threshold + feature list)."""
    bundle = joblib.load(path)
    required = {"pipeline", "threshold", "features", "feature_groups"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Model file is missing: {sorted(missing)}")
    return bundle


def load_clean_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["release_date"])
    df["short_description"] = df["short_description"].fillna("")
    return df


def load_app_table(name: str) -> pd.DataFrame | None:
    """Small result tables saved from the model notebook (app/data/*.csv)."""
    p = APP_DATA_DIR / name
    return pd.read_csv(p) if p.exists() else None


def tag_options(bundle: dict) -> dict:
    """Community-tag columns the model knows, with readable labels."""
    names = {"tag_2d": "2D", "tag_3d": "3D", "tag_rpg": "RPG", "tag_first_person": "First-Person"}
    out = {}
    for col in bundle["feature_groups"]["binary"]:
        if col.startswith("tag_") and col != "tag_early_access":
            out[col] = names.get(col, col[4:].replace("_", " ").title())
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    values: dict = field(default_factory=dict)     # cleaned values
    errors: list = field(default_factory=list)     # stop: no prediction
    notes: list = field(default_factory=list)      # fine, but tell the user

    @property
    def ok(self) -> bool:
        return not self.errors


def _to_number(raw, label: str, res: CheckResult, *, required: bool):
    """Turn any input (number, text, None) into a float, or record a problem."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        if required:
            res.errors.append(f"**{label}** is empty. Please enter a number.")
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
        x = float(raw)
    else:
        text = str(raw).strip().replace(",", ".")
        m = re.fullmatch(r"[-+]?\d+(\.\d+)?", text)
        if not m:
            res.errors.append(f"**{label}**: “{raw}” is not a number.")
            return None
        x = float(text)
    if math.isnan(x) or math.isinf(x):
        res.errors.append(f"**{label}** is not a valid number.")
        return None
    return x


def _in_range(x, key: str, label: str, res: CheckResult):
    lo, hi = LIMITS[key]
    if x is not None and not (lo <= x <= hi):
        res.errors.append(f"**{label}** must be between {lo:g} and {hi:g} (you entered {x:g}).")
        return None
    return x


SIZE_RE = re.compile(r"^\s*([\d.,]+)\s*(tb|gb|g|mb|m)?\s*$", re.I)


def parse_size_gb(raw, label: str, key: str, res: CheckResult):
    """RAM / storage: accepts '4', '4 GB', '512 MB', '1.5gb' or empty (unknown)."""
    if raw is None or str(raw).strip() == "":
        res.notes.append(f"{label} left empty, so the model uses the typical value from the training data.")
        return np.nan
    m = SIZE_RE.match(str(raw))
    if not m:
        res.errors.append(f"**{label}**: “{raw}” is not a size. Try `4`, `4 GB` or `512 MB`.")
        return None
    try:
        num = float(m.group(1).replace(",", "."))
    except ValueError:
        res.errors.append(f"**{label}**: “{raw}” is not a size.")
        return None
    unit = (m.group(2) or "gb").lower()
    gb = num * 1024 if unit.startswith("t") else num / 1024 if unit.startswith("m") else num
    return _in_range(gb, key, label, res)


def validate_inputs(form: dict) -> CheckResult:
    """Check every answer from the form. Never raises: problems go to .errors."""
    res = CheckResult()
    v = res.values
    try:
        is_free = bool(form.get("is_free", False))
        price = 0.0 if is_free else _to_number(form.get("price_usd"), "Price (USD)", res, required=True)
        v["price_usd"] = _in_range(price, "price_usd", "Price (USD)", res)
        if not is_free and v["price_usd"] == 0:
            is_free = True
            res.notes.append("A price of $0 is treated as a free-to-play game.")
        v["is_free"] = int(is_free)

        # (column, label, required?, value used when an optional field is left empty)
        for key, label, required, empty_value in [
            ("n_languages", "Interface languages", True, None),
            ("n_audio_languages", "Full-audio languages", False, 0.0),
            ("n_screenshots", "Screenshots", True, None),
            ("n_movies", "Trailers", True, None),
            ("n_achievements", "Achievements", False, 0.0),
            ("about_words", "'About this game' word count", False, np.nan),
            ("about_images", "Images/GIFs in 'About this game'", False, 0.0),
        ]:
            raw = form.get(key)
            if not required and (raw is None or (isinstance(raw, str) and raw.strip() == "")):
                v[key] = empty_value
                if empty_value is not None and np.isnan(empty_value):
                    res.notes.append(f"{label} left empty, so the model uses the typical value from the training data.")
                continue
            x = _to_number(raw, label, res, required=required)
            if x is not None and abs(x - round(x)) > 1e-9:
                res.errors.append(f"**{label}** must be a whole number.")
                x = None
            v[key] = _in_range(x, key, label, res)

        if v.get("n_languages") is not None and v.get("n_audio_languages") is not None \
                and v["n_audio_languages"] > v["n_languages"]:
            res.errors.append("**Full-audio languages** cannot be more than **interface languages**.")

        v["min_ram_gb"] = parse_size_gb(form.get("min_ram"), "Minimum RAM", "min_ram_gb", res)
        v["min_storage_gb"] = parse_size_gb(form.get("min_storage"), "Minimum storage", "min_storage_gb", res)

        desc = str(form.get("short_description") or "").strip()
        if len(desc) > SHORT_DESC_MAX_CHARS:
            res.notes.append(f"Short description was cut to {SHORT_DESC_MAX_CHARS} characters (Steam's limit is about 300).")
            desc = desc[:SHORT_DESC_MAX_CHARS]
        if not desc:
            res.notes.append("No short description given, so the text part of the model gets no information.")
        v["short_description"] = desc

        age = form.get("required_age", 0)
        v["required_age"] = int(age) if age in AGE_OPTIONS else 0

        release = form.get("release_date")
        try:
            ts = pd.Timestamp(release)
            v["release_month"], v["release_weekday"] = int(ts.month), int(ts.dayofweek)
        except (ValueError, TypeError):
            v["release_month"], v["release_weekday"] = np.nan, np.nan
            res.notes.append("No valid release date, so month and weekday use typical values.")

        cs = form.get("controller_support", "none")
        v["controller_support"] = cs if cs in CONTROLLER_OPTIONS else "none"

        v["genres"] = [g for g in form.get("genres", []) if g in GENRES]
        v["categories"] = [c for c in form.get("categories", []) if c in CATEGORIES]
        v["tags"] = list(form.get("tags", []))
        for key in ["early_access", "platform_mac", "platform_linux", "has_website", "mature_content", "self_published"]:
            v[key] = int(bool(form.get(key, False)))
    except Exception as e:  # last safety net: the app must never crash on input
        res.errors.append(f"Something in the form could not be read ({type(e).__name__}). Please check your answers.")
    return res


# ---------------------------------------------------------------------------
# Building the model input
# ---------------------------------------------------------------------------
def build_feature_row(values: dict, bundle: dict) -> pd.DataFrame:
    """Turn validated answers into one row with exactly the model's columns."""
    row = {col: 0 for col in bundle["features"]}
    for col in ["price_usd", "n_languages", "n_audio_languages", "n_screenshots", "n_movies",
                "about_words", "about_images", "n_achievements", "min_ram_gb", "min_storage_gb",
                "required_age", "release_month", "release_weekday", "is_free", "early_access",
                "platform_mac", "platform_linux", "has_website", "mature_content", "self_published",
                "controller_support", "short_description"]:
        if col in row:
            row[col] = values.get(col, np.nan)

    desc = values.get("short_description", "")
    row["short_desc_words"] = len(desc.split())
    for g in values.get("genres", []):
        row[g] = 1
    row["genre_free_to_play"] = values.get("is_free", 0)
    row["n_genres"] = len(values.get("genres", []))
    for c in values.get("categories", []):
        row[c] = 1
    if (values.get("n_achievements") or 0) > 0:
        row["cat_achievements"] = 1
    for t in values.get("tags", []):
        if t in row:
            row[t] = 1
    if "tag_early_access" in row:
        row["tag_early_access"] = values.get("early_access", 0)

    df = pd.DataFrame([row], columns=bundle["features"])
    num_cols = bundle["feature_groups"]["log"] + bundle["feature_groups"]["numeric"] + bundle["feature_groups"]["binary"]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    df["controller_support"] = df["controller_support"].astype(str)
    df["short_description"] = df["short_description"].fillna("").astype(str)
    return df


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    probability: float
    threshold: float
    verdict: str          # "likely", "uncertain" or "unlikely"
    percentile: float | None = None


def predict(row: pd.DataFrame, bundle: dict, reference_scores: np.ndarray | None = None) -> Prediction:
    p = float(bundle["pipeline"].predict_proba(row)[:, 1][0])
    t = float(bundle["threshold"])
    if abs(p - t) < UNCERTAIN_BAND:
        verdict = "uncertain"
    elif p >= t:
        verdict = "likely"
    else:
        verdict = "unlikely"
    pct = None
    if reference_scores is not None and len(reference_scores):
        pct = float((reference_scores < p).mean() * 100)
    return Prediction(p, t, verdict, pct)


def score_dataset(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Model scores for every game in our data (used to rank a new game)."""
    return bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]


WHAT_IFS = [
    ("Add 5 more interface languages", lambda v: {**v, "n_languages": min((v["n_languages"] or 1) + 5, 110)}),
    ("Add one more trailer", lambda v: {**v, "n_movies": min((v["n_movies"] or 0) + 1, 50)}),
    ("Support Mac and Linux", lambda v: {**v, "platform_mac": 1, "platform_linux": 1}),
    ("Turn on Steam Cloud saves", lambda v: {**v, "categories": sorted(set(v["categories"]) | {"cat_cloud"})}),
    ("Add 10 achievements", lambda v: {**v, "n_achievements": (v["n_achievements"] or 0) + 10}),
]


def what_if(values: dict, bundle: dict, base_probability: float) -> pd.DataFrame:
    """Re-score small changes to the store page. Shows associations, not causes."""
    rows = []
    base_row = build_feature_row(values, bundle)
    for label, change in WHAT_IFS:
        new_row = build_feature_row(change(dict(values)), bundle)
        if new_row.equals(base_row):      # the page already has this, nothing to compare
            continue
        p = float(bundle["pipeline"].predict_proba(new_row)[:, 1][0])
        rows.append({"change": label, "new_probability": p, "difference": p - base_probability})
    return pd.DataFrame(rows).sort_values("difference", ascending=False)
