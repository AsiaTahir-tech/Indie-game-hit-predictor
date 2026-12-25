"""
Frontend for the Indie Game Hit Predictor web app (Streamlit).
Author: Malaika Malik · CS4135 Data Science Technologies

Pages (tabs):
  1. Predict              – a form for a game's store page, the prediction and "what if" changes
  2. Findings             – the main patterns from our data, as charts
  3. Model                – how the models compare and how well the final one works on future games
  4. Data & limitations   – where the data came from and when not to trust the model

All model work is done in backend.py.
Run locally:  streamlit run app/streamlit_app.py
"""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backend as be

st.set_page_config(page_title="Indie Game Hit Predictor", page_icon="🎮", layout="wide")

BLUE = "#257de0"      # main series colour
GREY = "#9c9c9c"      # reference / "before" colour
ORANGE = "#f47230"    # highlight for the user's game


# ---------------------------------------------------------------------------
# Load model and data once (cached between users and page refreshes)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model…")
def get_bundle():
    return be.load_bundle()


@st.cache_data(show_spinner="Loading the data…")
def get_data():
    return be.load_clean_data()


@st.cache_data(show_spinner="Scoring the games in our data…")
def get_reference_scores(_bundle, n_rows):
    return be.score_dataset(get_data(), _bundle)


try:
    bundle = get_bundle()
    data = get_data()
    ref_scores = get_reference_scores(bundle, len(data))
except Exception as e:  # the page should explain the problem instead of crashing
    st.error(f"The model or data could not be loaded: {type(e).__name__}: {e}")
    st.stop()

HIT_RATE = data["is_hit"].mean()
TAGS = be.tag_options(bundle)


def bar_style(fig, height=340, categorical_x=False):
    fig.update_traces(marker_cornerradius=4)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), bargap=0.35, bargroupgap=0.06,
                      yaxis=dict(gridcolor="rgba(128,128,128,0.15)"), xaxis=dict(showgrid=False))
    if categorical_x:
        fig.update_xaxes(type="category")
    return fig


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎮 Indie Game Hit Predictor")
st.markdown(
    "Will a new indie game on Steam become a **hit** (at least 500 reviews, at least 80% positive)? "
    "Describe a store page and the model estimates the chance, based on **4,500 indie games released 2018 – mid 2024**."
)
st.caption("CS4135 Data Science Technologies · Asia Tahir & Malaika Malik · "
           "Data from the Steam Store and SteamSpy. Not affiliated with or endorsed by Valve or Steam.")

tab_predict, tab_findings, tab_model, tab_about = st.tabs(
    ["🔮 Predict", "📊 Findings", "🧪 Model", "ℹ️ Data & limitations"])

# ===========================================================================
# 1. PREDICT
# ===========================================================================
with tab_predict:
    st.subheader("Describe the game's Steam store page")
    st.caption("Fields marked * are needed. Leave the others empty if you don't know them — the model then uses typical values.")

    with st.form("game_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Price and access**")
            is_free = st.checkbox("Free to play")
            price = st.text_input("Price in USD *", value="9.99", help="Undiscounted price, e.g. 9.99")
            age = st.selectbox("Age rating", be.AGE_OPTIONS, format_func=lambda a: "None" if a == 0 else f"{a}+")
            early = st.checkbox("Early Access")
            release = st.date_input("Planned release date", value=dt.date.today() + dt.timedelta(days=90))
        with c2:
            st.markdown("**Reach and store page**")
            n_lang = st.text_input("Interface languages *", value="1")
            n_audio = st.text_input("Full-audio languages", value="0")
            mac = st.checkbox("Mac support")
            linux = st.checkbox("Linux support")
            n_shots = st.text_input("Screenshots *", value="8")
            n_movies = st.text_input("Trailers *", value="1")
            website = st.checkbox("Has a website")
        with c3:
            st.markdown("**Game details**")
            n_ach = st.text_input("Achievements", value="0")
            controller = st.selectbox("Controller support", list(be.CONTROLLER_OPTIONS),
                                      format_func=lambda k: be.CONTROLLER_OPTIONS[k])
            ram = st.text_input("Minimum RAM", placeholder="e.g. 4 GB")
            storage = st.text_input("Minimum storage", placeholder="e.g. 500 MB")
            about_words = st.text_input("'About this game' word count", placeholder="e.g. 200")
            about_images = st.text_input("Images/GIFs in 'About this game'", value="0")
            mature = st.checkbox("Mature content")
            self_pub = st.checkbox("Self-published (no separate publisher)", value=True)

        genres = st.multiselect("Genres", list(be.GENRES), format_func=lambda k: be.GENRES[k])
        cats = st.multiselect("Steam features", list(be.CATEGORIES), default=["cat_single_player"],
                              format_func=lambda k: be.CATEGORIES[k])
        tags = st.multiselect("Community tags (pick those that will fit)", list(TAGS), format_func=lambda k: TAGS[k])
        desc = st.text_area("Short description (the text under the trailer on Steam)", height=90,
                            placeholder="A cozy puzzle adventure about…")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        form = dict(is_free=is_free, price_usd=price, required_age=age, early_access=early, release_date=release,
                    n_languages=n_lang, n_audio_languages=n_audio, platform_mac=mac, platform_linux=linux,
                    n_screenshots=n_shots, n_movies=n_movies, has_website=website, n_achievements=n_ach,
                    controller_support=controller, min_ram=ram, min_storage=storage, about_words=about_words,
                    about_images=about_images, mature_content=mature, self_published=self_pub,
                    genres=genres, categories=cats, tags=tags, short_description=desc)
        check = be.validate_inputs(form)

        if not check.ok:
            st.error("**Please fix these answers first:**\n" + "\n".join(f"- {e}" for e in check.errors))
        else:
            try:
                row = be.build_feature_row(check.values, bundle)
                pred = be.predict(row, bundle, ref_scores)
            except Exception as e:
                st.error(f"The prediction could not be made ({type(e).__name__}). Please check your answers and try again.")
                st.stop()

            if check.notes:
                st.info("**Note:**\n" + "\n".join(f"- {n}" for n in check.notes))

            verdict_text = {
                "likely": ("Looks like a likely hit", "success"),
                "uncertain": ("Too close to call", "warning"),
                "unlikely": ("Unlikely to be a hit", "error"),
            }[pred.verdict]
            r1, r2, r3 = st.columns([1.2, 1, 1])
            with r1:
                getattr(st, verdict_text[1])(f"### {verdict_text[0]}")
            r2.metric("Model score", f"{pred.probability:.0%}",
                      help="Share of trees in the Random Forest that vote 'hit'. Read it as a ranking score, not an exact chance.")
            r3.metric("Ranks higher than", f"{pred.percentile:.0f}% of indie games",
                      help="Compared with the model scores of the 4,500 games in our data.")

            fig = go.Figure()
            fig.add_trace(go.Histogram(x=ref_scores, nbinsx=40, marker_color=GREY, name="Games in our data",
                                       hovertemplate="score %{x}<br>%{y} games<extra></extra>"))
            fig.add_vline(x=pred.threshold, line_dash="dash", line_color="gray",
                          annotation_text=f"hit threshold {pred.threshold:.2f}", annotation_position="top")
            fig.add_vline(x=pred.probability, line_color=ORANGE, line_width=3,
                          annotation_text="your game", annotation_position="bottom right")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                              xaxis_title="Model score", yaxis_title="Games", bargap=0.05)
            st.plotly_chart(fig, width="stretch")

            st.caption(
                f"The average indie game in our data has a {HIT_RATE:.1%} hit rate. The model says 'hit' above a score of "
                f"{pred.threshold:.2f}; scores within ±{be.UNCERTAIN_BAND:.2f} of it are 'too close to call'. "
                "On future games (2023 – 2024) about 1 in 5 games the model flagged really became hits, and it caught "
                "about half of all real hits — so treat this as a screening aid, not a promise.")

            st.markdown("#### What if you changed the store page?")
            wi = be.what_if(check.values, bundle, pred.probability)
            if len(wi):
                wi_show = wi.assign(**{
                    "New score": wi["new_probability"].map("{:.0%}".format),
                    "Change": wi["difference"].map(lambda d: f"{d * 100:+.1f} points"),
                })[["change", "New score", "Change"]].rename(columns={"change": "Change to the page"})
                st.dataframe(wi_show, hide_index=True, width="stretch")
                st.caption("These show what the model has learned from past games. They are associations, not guarantees: "
                           "a better page cannot fix a game players don't enjoy.")

# ===========================================================================
# 2. FINDINGS
# ===========================================================================
with tab_findings:
    st.subheader("What our data shows")
    st.caption(f"{len(data):,} indie games released {data.release_date.min():%b %Y} – {data.release_date.max():%b %Y}. "
               f"Overall hit rate {HIT_RATE:.1%} ({int(data.is_hit.sum())} hits).")

    def rate_table(groups):
        t = data.groupby(groups, observed=False)["is_hit"].agg(["mean", "size"]).reset_index()
        t["hit rate (%)"] = (t["mean"] * 100).round(1)
        first = t.columns[0]
        t[first] = t[first].astype(str)
        return t

    f1, f2 = st.columns(2)
    with f1:
        bands = pd.cut(data["price_usd"], [-0.01, 0, 4.99, 9.99, 19.99, 1000],
                       labels=["Free", "Under $5", "$5 – 10", "$10 – 20", "$20+"])
        t = rate_table(bands).rename(columns={"price_usd": "Price"})
        fig = px.bar(t, x="Price", y="hit rate (%)", custom_data=["size"], color_discrete_sequence=[BLUE],
                     title="Hit rate by price")
        fig.update_traces(hovertemplate="%{x}<br>hit rate %{y}%<br>%{customdata[0]} games<extra></extra>")
        st.plotly_chart(bar_style(fig, categorical_x=True), width="stretch")
        best = t.loc[t["mean"].idxmax()]
        st.caption(f"Games priced {best['Price']} have the highest hit rate ({best['hit rate (%)']}%). "
                   "Very cheap and free games rarely become hits.")
    with f2:
        lg = pd.cut(data["n_languages"], [0, 1, 3, 9, 200], labels=["1", "2 – 3", "4 – 9", "10+"])
        t = rate_table(lg).rename(columns={"n_languages": "Interface languages"})
        fig = px.bar(t, x="Interface languages", y="hit rate (%)", custom_data=["size"],
                     color_discrete_sequence=[BLUE], title="Hit rate by number of languages")
        fig.update_traces(hovertemplate="%{x} languages<br>hit rate %{y}%<br>%{customdata[0]} games<extra></extra>")
        st.plotly_chart(bar_style(fig, categorical_x=True), width="stretch")
        st.caption(f"Games in 10+ languages became hits {t['hit rate (%)'].iloc[-1]}% of the time, "
                   f"against {t['hit rate (%)'].iloc[0]}% for English-only games.")

    f3, f4 = st.columns(2)
    with f3:
        mv = pd.cut(data["n_movies"], [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
        t = rate_table(mv).rename(columns={"n_movies": "Trailers"})
        fig = px.bar(t, x="Trailers", y="hit rate (%)", custom_data=["size"], color_discrete_sequence=[BLUE],
                     title="Hit rate by number of trailers")
        fig.update_traces(hovertemplate="%{x} trailers<br>hit rate %{y}%<br>%{customdata[0]} games<extra></extra>")
        st.plotly_chart(bar_style(fig, categorical_x=True), width="stretch")
        st.caption("More trailers go with more hits: a sign of the effort and budget behind a game.")
    with f4:
        t = rate_table("release_year").rename(columns={"release_year": "Release year"})
        fig = px.line(t, x="Release year", y="hit rate (%)", markers=True, color_discrete_sequence=[BLUE],
                      title="Hit rate by release year", custom_data=["size"])
        fig.update_traces(line_width=2, marker_size=8,
                          hovertemplate="%{x}<br>hit rate %{y}%<br>%{customdata[0]} games<extra></extra>")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), yaxis_rangemode="tozero",
                          yaxis=dict(gridcolor="rgba(128,128,128,0.15)"), xaxis=dict(showgrid=False, dtick=1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Newer games had less time to collect reviews and face more competition, "
                   "so fewer of them reach our hit definition.")

    st.markdown("#### Community tags: how common vs how successful")
    tag_df = pd.DataFrame({
        "tag": [TAGS.get(c, c) for c in TAGS],
        "games": [int(data[c].sum()) for c in TAGS],
        "hits": [int(data.loc[data[c] == 1, "is_hit"].sum()) for c in TAGS],
    })
    tag_df["hit rate (%)"] = (100 * tag_df["hits"] / tag_df["games"].replace(0, np.nan)).round(1)
    # label only the most successful, the least successful and the most common tags; hover shows the rest
    keep = set(tag_df.nlargest(3, "hit rate (%)")["tag"]) | set(tag_df.nsmallest(1, "hit rate (%)")["tag"]) \
        | set(tag_df.nlargest(3, "games")["tag"])
    tag_df["label"] = tag_df["tag"].where(tag_df["tag"].isin(keep), "")
    fig = px.scatter(tag_df, x="games", y="hit rate (%)", size="hits", text="label", size_max=36,
                     color_discrete_sequence=[BLUE], custom_data=["tag", "hits"],
                     labels={"games": "Games with this tag"})
    fig.update_traces(textposition="top center", textfont_size=11, marker_line_width=2, marker_line_color="white",
                      hovertemplate="<b>%{customdata[0]}</b><br>%{x} games, %{customdata[1]} hits<br>hit rate %{y}%<extra></extra>")
    fig.add_hline(y=HIT_RATE * 100, line_dash="dash", line_color="gray", annotation_text="overall hit rate")
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=20, b=10),
                      yaxis=dict(gridcolor="rgba(128,128,128,0.15)"), xaxis=dict(gridcolor="rgba(128,128,128,0.15)"))
    st.plotly_chart(fig, width="stretch")
    top = tag_df.sort_values("hit rate (%)", ascending=False).iloc[0]
    st.caption(f"Bubble size = number of hits. Tags above the dashed line beat the average; "
               f"the highest hit rate belongs to **{top['tag']}** ({top['hit rate (%)']}%).")

# ===========================================================================
# 3. MODEL
# ===========================================================================
with tab_model:
    st.subheader("How well does the model work?")
    tm = be.load_app_table("test_metrics.csv")
    if tm is not None:
        m = dict(zip(tm.iloc[:, 0], tm.iloc[:, 1]))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PR-AUC on future games", f"{float(m['PR-AUC']):.2f}",
                  help="Main metric. A random guess scores about the hit rate.")
        k2.metric("Random guess would score", f"{float(m['random baseline PR-AUC (hit rate)']):.3f}")
        k3.metric("Recall (hits caught)", f"{float(m['recall']):.0%}")
        k4.metric("Precision (flagged games that were hits)", f"{float(m['precision']):.0%}")
        st.caption(f"Final model: {m['model']}. Trained on games released 2018 – 2022 and tested once on "
                   f"{int(float(m['test games']))} games released 2023 – mid 2024, of which {int(float(m['test hits']))} were hits. "
                   "ROC-AUC on the test set: " + f"{float(m['ROC-AUC']):.2f}.")

    mc = be.load_app_table("model_comparison_before_after.csv")
    if mc is not None:
        st.markdown("#### Four models, before and after tuning (cross-validated PR-AUC on 2018 – 2022)")
        mm = mc[mc["model"] != "Dummy (stratified)"]
        long = mm.melt(id_vars="model", value_vars=["PR-AUC before", "PR-AUC after"], var_name="stage", value_name="PR-AUC")
        long["stage"] = long["stage"].str.replace("PR-AUC ", "").str.capitalize() + " tuning"
        fig = px.bar(long, x="model", y="PR-AUC", color="stage", barmode="group",
                     color_discrete_map={"Before tuning": GREY, "After tuning": BLUE})
        dummy = mc.loc[mc["model"] == "Dummy (stratified)", "PR-AUC before"]
        if len(dummy):
            fig.add_hline(y=float(dummy.iloc[0]), line_dash="dash", line_color="gray",
                          annotation_text="random-guess baseline", annotation_position="top left")
        fig.update_traces(hovertemplate="%{x}<br>%{y:.3f}<extra></extra>")
        fig.update_layout(legend_title_text="", xaxis_title="")
        st.plotly_chart(bar_style(fig, 360), width="stretch")
        with st.expander("Table view"):
            st.dataframe(mc, hide_index=True, width="stretch")

    i1, i2 = st.columns(2)
    with i1:
        pi = be.load_app_table("permutation_importance_top5.csv")
        if pi is not None:
            st.markdown("#### What the model relies on most")
            fig = px.bar(pi.iloc[::-1], x="pr_auc_drop", y="label", orientation="h",
                         color_discrete_sequence=[BLUE], labels={"pr_auc_drop": "Drop in PR-AUC when shuffled", "label": ""})
            fig.update_traces(hovertemplate="%{y}<br>PR-AUC drop %{x:.3f}<extra></extra>")
            st.plotly_chart(bar_style(fig, 300), width="stretch")
            st.caption("Permutation importance on the test set: shuffling price hurts the model most.")
    with i2:
        st.markdown("#### Decisions we compared")
        imp = be.load_app_table("imputation_comparison.csv")
        if imp is not None:
            st.markdown("**Filling missing values:** median vs KNN imputation (cross-validated PR-AUC)")
            st.dataframe(imp[["imputer", "model", "PR-AUC", "ROC-AUC"]], hide_index=True, width="stretch")
            st.caption("KNN was only 0.003 better on average, so we kept the simpler median imputer.")
        sens = be.load_app_table("target_sensitivity.csv")
        if sens is not None:
            st.markdown("**Hit definition:** 500 vs 1,000 reviews")
            st.dataframe(sens, hide_index=True, width="stretch")
            st.caption("The model works about as well with a stricter hit definition.")

# ===========================================================================
# 4. DATA & LIMITATIONS
# ===========================================================================
with tab_about:
    st.subheader("Where the data came from")
    st.markdown("""
| Source | What we collected | How |
| --- | --- | --- |
| **Steam Store search** (JSON endpoint behind the search page) | A random sample of 4,500 games with the *Indie* tag released 1 Jan 2018 – 30 Jun 2024 | About 200 random search pages, 1 request every 1.5 s |
| **SteamSpy API** (steamspy.com/api.php) | Community tags, languages, positive/negative review counts | 1 request per game, 1 per second |
| **Steam Store `appdetails`** (JSON endpoint behind store pages) | Price, release date, platforms, languages, genres, features, screenshots, trailers, achievements, requirements, descriptions | 1 request per game, 1 every 1.5 s |

- Both sites' **robots.txt** allow these paths; we stayed far below the Steam Web API limit of 100,000 calls a day and SteamSpy's 1 request per second.
- No logins, CAPTCHAs or paywalls. Developer and publisher names were replaced by a **SHA-256 hash** before saving, so **no personal data** is stored or shown.
- **Hit** = at least 500 reviews and at least 80% positive (reviews are a public stand-in for sales, which Steam does not publish). Review counts are used only to build this label, never as inputs.
""")
    st.subheader("Limitations: when not to trust a prediction")
    st.markdown("""
**Where the model fails**
1. **Hits driven by things not on the store page** — a streamer, a viral trailer, an award or a marketing budget are invisible to the model.
2. **Polished pages that don't sell** — many languages and trailers raise the score, but cannot fix a game players don't enjoy. On future games only about 1 in 5 flagged games became hits.
3. **Few hits to learn from** — the test years held only 51 hits, so results can move a lot with a different sample.

**Built into the data**

4. **Snapshot, not launch day** — pages were collected in Dec 2026. Successful games often add languages, achievements and screenshots *after* launch.
5. **Survivorship** — games removed from Steam are missing, and they were probably mostly flops.
6. **Reviews are a proxy** — review counts track sales only roughly.
7. **The hit definition is a choice** — a different threshold gives different answers.
8. **Tags are community-made** — players add them after release.
9. **The hit rate changes over time** — 7.4% of 2018 – 2022 games were hits but only 3.6% of 2023 – 2024 games, so the model flags too many newer games.

**Do not trust a prediction when**
- the game is not indie, not on Steam, or a free-to-play live-service game;
- the store page is unfinished (no screenshots, no description);
- the score is close to the threshold ("too close to call");
- the market has changed a lot since mid-2024.
""")
    st.caption(f"Model: {bundle.get('model_name', 'Random Forest')} · trained on {bundle.get('trained_on', '')} · "
               f"scikit-learn {bundle.get('sklearn_version', '')}. Code: github.com/AsiaTahir-tech/Indie-game-hit-predictor")
