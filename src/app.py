import altair as alt
import httpx
import pandas as pd
import streamlit as st
from ollama import ResponseError

from local_ai import MODEL_NAME, ask_report_question
from report_data import (
    CHAMPIONS_SOURCE_URL,
    DATA_SOURCE_URL,
    REPOSITORY_URL,
    ROOT,
    TITLE,
    build_ai_evidence,
    load_ai_examples,
    load_report_data,
)


ACCENT = "#A6422A"
NEUTRAL = "#8795A8"
PDF_PATH = ROOT / "report" / "premier_league_report.pdf"


def overview(data):
    audit = data["audit"]
    st.header("From fixtures to analysis")
    st.markdown(
        "**Champions.** How did league winners rank for scoring and goal prevention?\n\n"
        "**Pre-match prediction.** How useful is recent attack, defense, or both for predicting "
        "a home win, draw, or away win?"
    )
    st.write(
        "The source table has one row per match. For the champion analysis, each result "
        "contributes to both teams’ season totals. For prediction, each eligible fixture "
        "has one row with four pre-match averages and a separate outcome label."
    )
    st.subheader("Data audit")
    decisions = pd.DataFrame(
        [
            ("Completely blank record", audit["blank_records_skipped"], "Skipped because it contained no fixture."),
            ("Blank cells in supplied odds fields", audit.get("odds_blank_cells", 1092),
             "Removed betting columns because they aren't relavent to match performance."),
            ("Missing kickoff times", audit["missing_kickoff_times"],
             "Kept the fixtures and used strictly earlier dates for the pre-match lookback."),
            ("High-scoring fixtures flagged by the IQR rule", audit["flagged_high_scores"],
             f"Reviewed totals above {audit['iqr_upper']:g} goals. The scores and results agreed, so we kept them."),
            ("Fixtures without five prior matches for both clubs", audit["feature_exclusions"],
             "Kept for the historical analysis and excluded from prediction."),
        ],
        columns=["Finding", "Count", "Decision"],
    )
    st.dataframe(decisions, hide_index=True, width="stretch")
    st.write(
        "The two day-first date formats were parsed consistently. Each season had 380 "
        "unique fixtures across 20 clubs, and every outcome agreed with the recorded score."
    )
    st.markdown(f"[Football-Data.co.uk season CSVs]({DATA_SOURCE_URL}) · [GitHub repository]({REPOSITORY_URL})")


    with st.expander("Leicester City and Manchester City match history"):
        trace = data["trace"]
        st.write(
            f"Leicester City hosted Manchester City on {trace['match_date']:%B %d, %Y}. "
            f"The match ended {trace['home_goals']}–{trace['away_goals']}, so the target for this fixture was a draw."
        )
        example = pd.DataFrame([
            ("Leicester City", trace["home_avg_scored_last5"], trace["home_avg_conceded_last5"]),
            ("Manchester City", trace["away_avg_scored_last5"], trace["away_avg_conceded_last5"]),
        ], columns=["Club", "Average goals scored", "Average goals conceded"])
        st.dataframe(example, hide_index=True, width="stretch")
        for club, key in (("Leicester City", "home_history"), ("Manchester City", "away_history")):
            history = trace[key].rename(columns={
                "match_date": "Date", "opponent": "Opponent", "venue": "Venue",
                "goals_scored": "Scored", "goals_conceded": "Conceded",
                "source_file": "Source file", "source_row": "Source row",
            })
            st.markdown(f"**{club}**")
            st.dataframe(history, hide_index=True, width="stretch",
                         column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")})


def rank_chart(clubs):
    points = clubs.assign(Group=clubs["champion"].map({True: "Champion", False: "Other clubs"}))
    return alt.Chart(points).mark_point(filled=True).encode(
        x=alt.X("scoring_rank:Q", title="Scoring rank · 1 = most goals",
                scale=alt.Scale(domain=[0.5, 20.5]), axis=alt.Axis(values=[1, 5, 10, 15, 20])),
        y=alt.Y("defense_rank:Q", title="Defensive rank · 1 = fewest goals conceded",
                scale=alt.Scale(domain=[20.5, 0.5]), axis=alt.Axis(values=[1, 5, 10, 15, 20])),
        color=alt.Color("Group:N", scale=alt.Scale(domain=["Champion", "Other clubs"], range=[ACCENT, NEUTRAL]),
                        legend=alt.Legend(title=None, orient="top")),
        shape=alt.Shape("Group:N", scale=alt.Scale(domain=["Champion", "Other clubs"], range=["diamond", "circle"]),
                        legend=None),
        size=alt.condition("datum.champion", alt.value(112), alt.value(53)),
        opacity=alt.condition("datum.champion", alt.value(0.92), alt.value(0.5)),
        order=alt.Order("champion:O", sort="ascending"),
        tooltip=[
            alt.Tooltip("season:N", title="Season"), alt.Tooltip("club:N", title="Club"),
            alt.Tooltip("scoring_rank:Q", title="Scoring rank", format="d"),
            alt.Tooltip("defense_rank:Q", title="Defensive rank", format="d"),
            alt.Tooltip("points:Q", title="Points", format="d"),
        ],
    ).properties(height=340)


def champions_tab(data):
    clubs = data["club_seasons"]
    champions = clubs.loc[clubs["champion"]]
    st.header("How the champions ranked")
    st.write(
        "We grouped each club’s matches by season to calculate its goals and points. We ordered the standings "
        "by points, then goal difference, then goals scored. Clubs with equal goal totals share the same rank."
    )
    season = st.selectbox("Season in the rank plot", ["All seasons", *clubs["season"].unique()], key="champion_season")
    shown = clubs if season == "All seasons" else clubs.loc[clubs["season"].eq(season)]
    st.altair_chart(rank_chart(shown), width="stretch")
    st.caption(
        "Dots can share a rank pair. The upper-left corner represents strong scoring and goal prevention. "
        "All 11 champions ranked in the top three for scoring, and 10 did so on both measures."
    )
    with st.expander("Champion standings and goal totals"):
        st.dataframe(champions[[
            "season", "club", "points", "goals_scored", "goals_conceded",
            "scoring_rank", "defense_rank", "one_goal_wins",
        ]], hide_index=True, width="stretch")
    st.markdown(f"[Premier League’s official champions list]({CHAMPIONS_SOURCE_URL})")

    st.subheader("Leicester City and Manchester City")
    cases = data["case_studies"]
    left, right = st.columns(2)
    for container, suffix, title in (
        (left, "goals_scored_per_match", "Goals scored per match"),
        (right, "goals_conceded_per_match", "Goals conceded per match"),
    ):
        rates = cases[["club_name", suffix, f"league_{suffix}"]].rename(columns={
            "club_name": "Club", suffix: "Champion", f"league_{suffix}": "Season league average",
        }).melt(id_vars="Club", var_name="Comparison", value_name="Rate")
        chart = alt.Chart(rates).mark_bar().encode(
            x=alt.X("Club:N", sort=cases["club_name"].tolist(), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Comparison:N",
            y=alt.Y("Rate:Q", title=title, scale=alt.Scale(domain=[0, 3.1])),
            color=alt.Color("Comparison:N", scale=alt.Scale(
                domain=["Champion", "Season league average"], range=[ACCENT, NEUTRAL]
            ), legend=alt.Legend(title=None, orient="top")),
            tooltip=["Club:N", "Comparison:N", alt.Tooltip("Rate:Q", format=".2f")],
        ).properties(height=225)
        container.altair_chart(chart, width="stretch")
    st.caption(
        "Both champions scored more and conceded less than their respective 20-club season averages. "
        "City was farther from the league average in both directions."
    )
    close_wins = pd.DataFrame({
        "Season": cases["season"],
        "Club": cases["club_name"],
        "Scoring rank": cases["scoring_rank"],
        "Defensive rank": cases["defense_rank"],
        "One-goal wins": cases["one_goal_wins"],
        "Club rate": cases["one_goal_win_rate"].map("{:.1%}".format),
        "League rate": cases["league_one_goal_win_rate"].map("{:.1%}".format),
    })
    st.dataframe(close_wins, hide_index=True, width="stretch")
    st.caption("A one-goal win is a win by exactly one goal. Rates use all club matches as the denominator.")

    st.subheader("Paired sign test")
    test = data["hypothesis"]
    comparison = st.columns(4)
    for column, label, value in zip(
        comparison,
        ("Scoring ranked better", "Defense ranked better", "Tied ranks", "Two-sided p-value"),
        (test["scoring_better"], test["defense_better"], test["ties"], f"{test['p_value']:.3f}"),
    ):
        column.metric(label, value, border=True)
    st.markdown(
        "**Null hypothesis.** Among champion-seasons with different ranks, either rank is equally likely "
        "to be better. **Alternative.** One rank is more likely to be better."
    )
    st.write(
        f"The exact sign test uses the direction of the paired ranks and sets tied pairs aside. "
        f"The smaller sign count was {test['statistic']}. At α = {test['alpha']:.2f}, the data give insufficient "
        "evidence that either rank is systematically better. Seven comparisons and recurring clubs limit inference."
    )


def score_table(frame):
    columns = ["model", "feature_set", "weighting", "accuracy", "macro_f1", "draw_recall"]
    return frame[columns].assign(
        accuracy=frame["accuracy"].map("{:.1%}".format),
        macro_f1=frame["macro_f1"].map("{:.3f}".format),
        draw_recall=frame["draw_recall"].map("{:.1%}".format),
    ).rename(columns={
        "model": "Model", "feature_set": "Inputs", "weighting": "Class weights",
        "accuracy": "Accuracy", "macro_f1": "Macro-F1", "draw_recall": "Draw recall",
    })


def confusion_chart(models):
    confusion = models["selected_test_confusion"]
    labels = [models["outcomes"][code] for code in confusion["labels"]]
    counts = pd.DataFrame([
        (actual, predicted, confusion["matrix"][i][j])
        for i, actual in enumerate(labels) for j, predicted in enumerate(labels)
    ], columns=["Actual", "Predicted", "Fixtures"])
    base = alt.Chart(counts).encode(
        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", sort=labels),
        tooltip=["Actual:N", "Predicted:N", "Fixtures:Q"],
    )
    squares = base.mark_rect().encode(color=alt.Color("Fixtures:Q", scale=alt.Scale(scheme="blues"), legend=None))
    text = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="Fixtures:Q", color=alt.condition("datum.Fixtures >= 90", alt.value("white"), alt.value("#14223A"))
    )
    return (squares + text).properties(height=270)


def predictions_tab(data):
    models = data["models"]
    st.header("Predicting the next match")
    st.write(
        "We compared logistic regression and random forest with attack-only, defense-only, and combined inputs. "
        "We selected class weights on validation macro-F1, which gives home wins, draws, and away wins equal weight."
    )
    ranges = {"train": "2010/11–2016/17", "validation": "2017/18–2018/19", "test": "2019/20–2020/21"}
    split_table = pd.DataFrame([
        (name.title(), ranges[name], count) for name, count in models["split_sizes"].items()
    ], columns=["Split", "Seasons", "Eligible fixtures"])
    st.dataframe(split_table, hide_index=True, width="stretch")

    st.subheader("Held-out comparison")
    results = pd.DataFrame(models["test_results"])
    choice = st.selectbox("Models in the comparison", ["All models", "Logistic regression", "Random forest"],
                          key="model_filter")
    shown = results if choice == "All models" else results.loc[
        results["model"].isin([choice, "Most frequent outcome"])
    ]
    st.dataframe(score_table(shown), hide_index=True, width="stretch")
    st.write(
        "Combined logistic regression had the highest observed test scores at 47.0% accuracy and 0.425 macro-F1. "
        "Combining inputs gave each model family its highest test macro-F1. Always predicting a home win reached "
        "42.4% accuracy and 0.199 macro-F1."
    )
    with st.expander("See all validation candidates"):
        st.dataframe(score_table(pd.DataFrame(models["validation_results"])), hide_index=True, width="stretch")

    st.subheader("Errors for the validation-selected model")
    selected = models["selected_configuration"]
    st.write(f"{selected['model']} · {selected['feature_set']} · {selected['weighting']} class weights")
    st.altair_chart(confusion_chart(models), width="stretch")
    st.caption(
        "The diagonal shows correct predictions. This model got 40 of 149 draws right, "
        "with 51 predicted as home wins and 58 as away wins."
    )
    st.write(
        "The validation-selected model reached 43.5% accuracy and 0.412 macro-F1. "
        "The held-out comparison covers two seasons and matches after both clubs had five games of history."
    )


def ai_tab(data):
    st.header("AI review and conclusions")
    st.write(
        f"Qwen can answer questions about the report. The app passes each question and a summary of the "
        f"results through LangChain to the local Ollama model {MODEL_NAME}."
    )
    with st.form("ask_report"):
        question = st.text_area(
            "Question about the report", max_chars=700, key="report_question",
            placeholder="Why does the report discuss both accuracy and macro-F1?",
        )
        submitted = st.form_submit_button("Ask Qwen", type="primary")
    if submitted:
        st.session_state.pop("report_ai_answer", None)
        if question.strip():
            try:
                with st.spinner("Waiting for local Qwen…"):
                    st.session_state["report_ai_answer"] = ask_report_question(question, build_ai_evidence(data))
            except (ConnectionError, TimeoutError, httpx.HTTPError, ResponseError, RuntimeError, ValueError):
                st.error("Qwen could not answer. Check that Ollama is running with qwen3.5:9b, then try again.")
        else:
            st.warning("Enter a question about the report.")
    if answer := st.session_state.get("report_ai_answer"):
        st.markdown(answer)
        st.caption("The report tables and notebooks contain the results behind this answer.")

    st.subheader("Reviewed AI examples")
    st.write("These prompts reviewed decisions already documented in the analysis notebooks.")
    examples = load_ai_examples()
    for example in examples:
        with st.expander(f"{example['topic']} · {example['decision']}"):
            st.markdown(f"**Prompt**\n\n{example['prompt']}")
            st.markdown(f"**Qwen response**\n\n{example['response']}")
            st.markdown(f"**Review**\n\n{example['rationale']}")
    if not examples:
        st.caption("Reviewed prompt examples will appear after the local calls have been verified.")

    st.subheader("Conclusion")
    st.write(
        "Strong scoring and defending were common among the champions. The paired test gave insufficient "
        "evidence of a systematic edge for either rank. Recent attack and defense contained some predictive "
        "signal together, with modest accuracy gains and particularly difficult draw predictions."
    )


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    try:
        data = load_report_data()
    except FileNotFoundError:
        st.title(TITLE)
        st.error("The prepared data are missing. Follow the README to run data preparation and notebooks 04 and 05.")
        st.stop()

    st.caption("CSC 405 · English Premier League · 2010/11–2020/21")
    st.title(TITLE)
    st.write("How champions balanced scoring and defending, and how much recent form tells us about the next match.")
    cards = st.columns(3)
    cards[0].metric("Matches analyzed", f"{data['audit']['fixture_count']:,}", border=True)
    cards[1].metric("Club-seasons", f"{len(data['club_seasons']):,}", border=True)
    cards[2].metric("Held-out predictions", f"{data['models']['split_sizes']['test']:,}", border=True)
    if PDF_PATH.is_file():
        st.download_button("Download report PDF", PDF_PATH.read_bytes(), PDF_PATH.name,
                           mime="application/pdf", on_click="ignore")

    tabs = st.tabs(["Overview & data", "Champion profiles", "Match predictions", "AI review & conclusions"])
    for tab, render in zip(tabs, (overview, champions_tab, predictions_tab, ai_tab)):
        with tab:
            render(data)


if __name__ == "__main__":
    main()
