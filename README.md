# What Wins in the Premier League?

This project asks how Premier League champions balanced scoring and defending from 2010/11 through 2020/21, and how useful recent attacking and defensive form is for predicting a home win, draw, or away win.

The dataset contains 4,180 fixtures across 11 seasons. The report compares champions with their own leagues, looks more closely at Leicester City in 2015/16 and Manchester City in 2017/18, and evaluates logistic regression and random forest on later seasons. [Football-Data.co.uk Premier League season files](https://football-data.co.uk/englandm.php)

## Run the local report

The workflow was verified with Python 3.14. From the project root, create an environment and install the pinned dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

1. Download the Premier League CSV for each season from the source above. Place the files in `Data/` using the season-to-filename mapping in the [raw fixture audit](Notebook/01_data_audit.ipynb).
2. Run `python src/prepare_data.py` to generate `Data/processed/fixtures.csv`. The [cleaning notebook](Notebook/02_clean_fixtures.ipynb) documents the checks and uses the same script.
3. Select the project’s Python environment as the notebook kernel. Run [champion profiles and hypothesis test](Notebook/03_champion_profiles.ipynb), [pre-match features](Notebook/04_pre_match_features.ipynb), and [model training and evaluation](Notebook/05_match_outcome_models.ipynb) in that order. The last two save `pre_match_features.csv` and `model_results.json` in `Data/processed/`.
4. Launch the report with `python -m streamlit run src/app.py`.

## Ask Qwen about the report

Run [Ollama](https://docs.ollama.com/quickstart) locally with `qwen3.5:9b` installed. Use `ollama pull qwen3.5:9b` if the model is missing. If the Ollama app is closed, open it or run `ollama serve` in a separate terminal. The Streamlit form calls LangChain’s ChatOllama integration at `http://127.0.0.1:11434`.

The four [reviewed examples](report/ai_examples.json) record prompts submitted through the app, actual replies, and checks against the notebooks. They review decisions already documented in the analysis.

## Export the PDF

The [report PDF](report/premier_league_report.pdf) is also downloadable from Streamlit. After running the notebooks, rebuild it from the project root with `python -m src.export_report`.

