import base64
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import shorten
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .report_data import (
    CHAMPIONS_SOURCE_URL, DATA_SOURCE_URL, REPOSITORY_URL, ROOT, TITLE, load_ai_examples, load_report_data,
)


# palette, page dimensions, and output details.
INK = colors.HexColor("#172739")
MUTED = colors.HexColor("#46586B")
BLUE = colors.HexColor("#254B6C")
RULE = colors.HexColor("#D6DFE7")
PALE = colors.HexColor("#F0F4F8")
PAGE_SIZE = (612, 792)
WIDTH = 504
AUTHOR = "Emmanuel Abeil"
OUTPUT = ROOT / "report" / "premier_league_report.pdf"


#shared styles to keep the pages and captions consistent.
STYLES = {
    "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=35, leading=40, textColor=INK, spaceAfter=14),
    "page": ParagraphStyle("Page", fontName="Helvetica-Bold", fontSize=27, leading=31, textColor=INK, spaceAfter=10),
    "section": ParagraphStyle("Section", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=BLUE, spaceBefore=10, spaceAfter=5),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.6, leading=15, textColor=INK, spaceAfter=7),
    "small": ParagraphStyle("Small", fontName="Helvetica", fontSize=9, leading=12.2, textColor=MUTED, spaceAfter=5),
    "review": ParagraphStyle("Review", fontName="Helvetica", fontSize=9, leading=11.5, textColor=INK, spaceAfter=3),
    "review_heading": ParagraphStyle("ReviewHeading", fontName="Helvetica-Bold", fontSize=12, leading=15,
                                     textColor=BLUE, spaceBefore=7, spaceAfter=4),
    "cell": ParagraphStyle("Cell", fontName="Helvetica", fontSize=9.3, leading=12.2, textColor=INK),
    "header": ParagraphStyle("Header", fontName="Helvetica-Bold", fontSize=9.3, leading=12.2, textColor=colors.white),
}


def paragraph(text, style="body"):
    #a paragraph can wrap naturally inside a page or a table cell.
    return Paragraph(text, STYLES[style])


def table(headers, rows, widths):
    # escape cell values because ReportLab reads paragraph text as markup.
    cells = [[paragraph(escape(str(text)), "header") for text in headers]]
    cells.extend([[paragraph(escape(str(text)), "cell") for text in row] for row in rows])
    result = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    # shade alternate rows so it's easy to follow a value across the table.

    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return result


def notebook_chart(notebook, chart_marker, width):
    # Match the chart code so this also works when the editor assigns new cell IDs.
    path = ROOT / "Notebook" / notebook
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    cell = next((cell for cell in cells if cell["cell_type"] == "code"
                 and chart_marker in "".join(cell["source"])), None)
    if cell is None:
        raise ValueError(f"Could not find the chart {chart_marker!r} in {path.name}.")
    encoded = next((output["data"]["image/png"] for output in cell.get("outputs", [])
                    if "image/png" in output.get("data", {})), None)
    if encoded is None:
        raise ValueError(f"Run and save the chart cell in {path.name} before exporting the PDF.")
    # notebook JSON can store the encoded image as one string or a list of lines.
    png = base64.b64decode(encoded if isinstance(encoded, str) else "".join(encoded))
    # scale the height with the width so the chart keeps its proportions.
    original_width, original_height = ImageReader(BytesIO(png)).getSize()
    chart = Image(BytesIO(png), width=width, height=width * original_height / original_width)
    chart.hAlign = "CENTER"
    return chart


def link(label, url):
    # this turns this markup into a clickable link in the PDF.
    return f'<link href="{escape(url)}" color="#254B6C">{escape(label)}</link>'


def overview(data):
    # audit counts the full fixture history. The feature table counts matches we can use for prediction.
    audit = data["audit"]
    features = data["features"]
    example = data["trace"]


    return [
        paragraph("What Wins in the<br/>Premier League?", "title"),
        paragraph(f"{AUTHOR} | CSC 405 project report | Premier League seasons 2010/11 to 2020/21", "small"),
        paragraph(link(f"Project repository at {REPOSITORY_URL.removeprefix('https://')}", REPOSITORY_URL), "small"),
        paragraph("How did champions balance goal scoring and prevention, and how well do those same measures "
                  "predict the next match? The season analysis compares clubs in their own league table. The "
                  "prediction analysis uses the information available before each fixture."),
        Spacer(1, 9),
        table(["Cleaned fixtures", "Seasons", "Club-seasons", "Prediction fixtures"], [[
            f"{audit['fixture_count']:,}", audit["season_count"], len(data["club_seasons"]), f"{len(features):,}",
        ]], [126] * 4),


        #puts each data issue next to the decision it led to.
        paragraph("Data audit", "section"),
        paragraph("Football-Data.co.uk supplied the historical fixtures. We standardized dates, team names, "
                  "and scores and verified scores against the recorded results. Each season has 380 fixtures. "
                  "The cleaned data preserves source filenames and row numbers for traceability."),
        table(["Issue", "Treatment"], [
            (f"{audit['blank_records_skipped']} fully blank record", "Removed the empty row from 2014/15."),
            (f"{audit['missing_kickoff_times']:,} missing kickoff times", "Kept the fixtures and used earlier calendar dates for form."),
            (f"{audit['odds_blank_cells']:,} missing odds values", "Excluded betting fields outside the scoring and defending analysis."),
            (f"{audit['flagged_high_scores']} unusually high scores", "Reviewed and kept all flagged fixtures. The 1.5 x IQR rule flagged totals above seven goals."),
        ], [174, 330]),

        
        # a single match shows what the model knew before kickoff and what happened afterward.
        paragraph("From fixture results to pre-match form", "section"),
        paragraph(f"Average each club's goals scored and conceded over its five previous matches in the same season. "
                  f"We excluded {audit['feature_exclusions']:,} fixtures from prediction because either club had "
                  "fewer than five earlier matches. The target is home win, draw, or away win."),
        table(["29 December 2015", "Scored per match", "Conceded per match"], [
            ("Leicester City", f"{example['home_avg_scored_last5']:.1f}", f"{example['home_avg_conceded_last5']:.1f}"),
            ("Manchester City", f"{example['away_avg_scored_last5']:.1f}", f"{example['away_avg_conceded_last5']:.1f}"),
        ], [200, 150, 154]),
        Spacer(1, 6),
        paragraph(f"The example ended {example['home_goals']}-{example['away_goals']}. The form values above came "
                  "from fixtures completed before that date.", "small"),
        paragraph(link("Football-Data.co.uk historical league results", DATA_SOURCE_URL), "small"),
        PageBreak(),
    ]


def champion_profiles(data):
    clubs = data["club_seasons"]
    champions = clubs.loc[clubs["champion"]]
    top_scoring = champions["scoring_rank"].le(3)
    top_defending = champions["defense_rank"].le(3)


    return [
        paragraph("How champions ranked", "page"),
        paragraph("Each match contributes one row from each club's perspective. Grouping by club and season gives goals "
                  "scored, goals conceded, points, and one-goal wins. The standings use points, goal difference, and "
                  "goals scored. We checked the 11 winners against the official Premier League list."),
        notebook_chart("03_champion_profiles.ipynb", "Scoring and defensive ranks by club-season", 476),
        paragraph("Rank 1 is best on both axes. Orange markers show champions and numbers on those markers count "
                  "champion-seasons at the same rank pair. Equal totals share the same rank.", "small"),
        paragraph("The pattern across 11 titles", "section"),
        table(["Top three for scoring", "Top three defensively", "Top three on both"], [[
            f"{top_scoring.sum()} of {len(champions)}", f"{top_defending.sum()} of {len(champions)}",
            f"{(top_scoring & top_defending).sum()} of {len(champions)}",
        ]], [168] * 3),
        Spacer(1, 7),
        paragraph("The 2012/13 Manchester United title was the exception to the joint top-three pattern. United ranked "
                  "first for scoring and tied for fifth for fewest goals conceded."),
        paragraph(link("Premier League official champions list", CHAMPIONS_SOURCE_URL), "small"),
        PageBreak(),
    ]


def case_comparison(data):
    #full league table tells us whether another club shares each rank.
    test = data["hypothesis"]
    profiles = data["club_seasons"]
    cases = []
    for row in data["case_studies"].itertuples():
        league = profiles.loc[profiles["season"].eq(row.season)]
        ranks = []
        for measure in ("scoring_rank", "defense_rank"):
            rank = getattr(row, measure)
            ranks.append(f"Tied {rank}" if league[measure].eq(rank).sum() > 1 else str(rank))
        cases.append((row.club_name, row.season, *ranks, f"{row.one_goal_wins} of {row.matches}"))

        
    return [
        paragraph("Two title-winning seasons", "page"),
        notebook_chart("03_champion_profiles.ipynb", "champion_bars = ax.bar(", WIDTH),
        paragraph("Orange bars show each champion's goals per match. Gray bars show the average across all 20 clubs "
                  "in its season. City had the larger gap from its league average in both directions.", "small"),
        Spacer(1, 6),
        table(["Champion", "Season", "Scoring rank", "Defensive rank", "One-goal wins"], cases, [140, 70, 97, 102, 95]),
        Spacer(1, 5),
        paragraph("A one-goal win means finishing exactly one goal ahead of the opponent.", "small"),
        #the paired test uses the direction of each rank gap and sets ties aside.
        paragraph("Paired sign test", "section"),
        paragraph("<b>Null hypothesis.</b> Among champion-seasons with unequal ranks, scoring and defensive ranks are "
                  "equally likely to be the better rank. The alternative allows either rank to be better more often."),
        paragraph("Each champion supplies a pair of ordinal ranks. The exact two-sided sign test compares the direction "
                  "of each difference. Ties stay in the descriptive summary and are excluded from the test."),
        table(["Scoring better", "Defense better", "Tied", "Test statistic", "Two-sided p"], [[
            test["scoring_better"], test["defense_better"], test["ties"],
            f"{test['statistic']} (smaller count)", f"{test['p_value']:.3f}",
        ]], [101, 101, 64, 130, 108]),
        Spacer(1, 7),
        paragraph(f"At alpha = {test['alpha']:.2f}, the test provides insufficient evidence that either rank tends to "
                  "be better. Seven pairs were unequal, and several champions recur across seasons."),
        paragraph(link("NIST paired sign test reference", "https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm"), "small"),
        PageBreak(),
    ]


def match_predictions(data):
    models = data["models"]
    sizes = models["split_sizes"]
    chosen = models["selected_configuration"]
    test_rows = sorted(models["test_results"], key=lambda row: row["macro_f1"], reverse=True)
    rows = [(row["model"], row["feature_set"], f"{row['accuracy']:.1%}", f"{row['macro_f1']:.3f}",
             f"{row['draw_recall']:.1%}") for row in test_rows]
    # the actual results run down the matrix in home win, draw, away win order.
    draw_row = models["selected_test_confusion"]["matrix"][1]
    return [
        paragraph("Predicting match outcomes", "page"),
        paragraph("Logistic regression and random forest use attack, defense, and combined inputs. Macro-F1 gives "
                  "each outcome equal weight. "
                  f"{link('Scikit-learn metrics guide', 'https://scikit-learn.org/stable/modules/model_evaluation.html')}"),
        table(["Split", "Seasons", "Fixtures"], [
            ("Training", "2010/11 to 2016/17", f"{sizes['train']:,}"),
            ("Validation", "2017/18 to 2018/19", f"{sizes['validation']:,}"),
            ("Final test", "2019/20 to 2020/21", f"{sizes['test']:,}"),
        ], [147, 227, 130]),
        paragraph("Final test results", "section"),
        table(["Model", "Features", "Accuracy", "Macro-F1", "Draw recall"], rows, [168, 103, 75, 76, 82]),
        Spacer(1, 7),


        paragraph(f"Validation selected the {chosen['weighting'].lower()} {chosen['model'].lower()} using "
                  f"{chosen['feature_set'].lower()} (macro-F1 {chosen['validation_macro_f1']:.3f}). We refitted each "
                  f"configuration on training and validation and scored the same {sizes['test']:,} test fixtures. "
                  "The most-frequent benchmark always predicted a home win. Both models achieved their highest "
                  "observed test macro-F1 with scoring and defense together.", "small"),
        notebook_chart("05_match_outcome_models.ipynb", "Held-out outcomes for the validation-selected model", 265),
        paragraph(f"Rows are actual results and columns are predictions for the validation-selected forest. It "
                  f"correctly identified {draw_row[1]} of {sum(draw_row)} draws. The other draws were called home "
                  f"wins ({draw_row[0]}) or away wins ({draw_row[2]}).", "small"),
        PageBreak(),
    ]


def excerpt(value, limit, start_at=None):
    # flatten Markdown and keep the quoted text short enough to fit the page.
    text = " ".join(str(value).split()).replace("`", "").replace("**", "")
    if start_at and start_at in text:
        text = "... " + text[text.index(start_at):]
    return escape(shorten(text, width=limit, placeholder=" ..."))


def ai_and_conclusions(examples):
    review_focus = {
        "Chronological feature cutoff": "A concrete leakage check",
        "Paired sign test": "A key limitation",
        "Model comparison and draw errors": "To present the highest held-out score",
    }
    content = [
        paragraph("AI review and conclusions", "page"),
        paragraph("We used Qwen 3.5 9B and local Ollama to review completed notebook decisions. We checked each "
                  "answer against the computed evidence. "),
    ]
    if examples:
        #PDF will only just show some examples while Streamlit has the full exchanges.
        content.append(paragraph("Full prompts, responses, and review notes are available in Streamlit.", "small"))
        for item in examples[:4]:
            content.extend([
                paragraph(escape(str(item["topic"])), "review_heading"),
                paragraph(f"<b>Prompt.</b> {excerpt(item['prompt'], 205)}", "review"),
                paragraph(f"<b>Qwen excerpt.</b> {excerpt(item['response'], 205, review_focus.get(item['topic']))}", "review"),
                paragraph(f"<b>{escape(str(item['decision']))}.</b> {escape(str(item['rationale']))}", "review"),
            ])
    content.extend([
        paragraph("Conclusion", "section"),
        paragraph("Champions commonly ranked highly in scoring and goal prevention. Using both measures improved "
                  "held-out macro-F1 within each model family. Draws remained difficult. The title comparison covers "
                  "11 seasons in one league, and the models were tested on two later seasons after both clubs had "
                  "five prior games."),
    ])
    return content


def page_footer(canvas, document):
    #saves and restore the drawing settings so the footer can't affect page content.
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(54, 43, 558, 43)
    canvas.setFont("Helvetica", 8.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(54, 29, "What Wins in the Premier League?")
    canvas.drawRightString(558, 29, f"{document.page}")
    canvas.restoreState()


def build_report(destination: Path = OUTPUT) -> Path:
    data = load_report_data()
    story = overview(data) + champion_profiles(data) + case_comparison(data) + match_predictions(data)
    story.extend(ai_and_conclusions(load_ai_examples()))
    destination.parent.mkdir(parents=True, exist_ok=True)


    #finishes the new PDF before replacing the previous export.
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / destination.name
        document = SimpleDocTemplate(
            str(staged), pagesize=PAGE_SIZE, topMargin=48, bottomMargin=57,
            leftMargin=48, rightMargin=48, title=TITLE, author=AUTHOR, subject="CSC 405 Premier League project report",
        #this will keep the metadate stable, pls dont change your mind later.
            invariant=1,
        )
        document.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
        staged.replace(destination)
    return destination


if __name__ == "__main__":
    print(f"Saved {build_report().relative_to(ROOT)}.")
