# Steam games: release timing, price, popularity and satisfaction

Mini research project for the Probability Theory and Statistics course.

**Team:** Omelianchuk Tymur, Konoval Severyn, Arlamovska Olesia

We study how release timing and price relate to the popularity of video games on Steam (number of reviews) and to player satisfaction (share of positive reviews).

## Hypotheses

1. **Release month vs popularity.** Mean relative popularity differs across the 12 release months. Test: Tukey's HSD (all 66 pairs of months).
2. **Price vs satisfaction.** Among paid games with ≥ 10 reviews, there is a positive linear relationship between price and the share of positive reviews. Test: linear regression with a one-sided t-test for the slope.

## Results

| Hypothesis | Result |
|---|---|
| H1 | **H₀ rejected:** 6 of 66 pairs of months differ. September and October are the best months (≈ +10% reviews), July and December the weakest (≈ −7…−8%). The effect is small. |
| H2 | **Not supported:** the slope is slightly negative (β₁ = −0.00054 per dollar, p ≈ 1, R² = 0.16%). Satisfaction is flat between $2 and $40 and lower for the most expensive games. |

## Repository structure

| Path | Contents |
|---|---|
| `final/01_eda.ipynb` | Exploratory data analysis of the variables we use, and the reasons for each data preparation step |
| `final/02_hypotheses.ipynb` | Testing both hypotheses |
| `final/prepare_data.py` | Data loading and preparation shared by both notebooks |
| `final/report.pdf` | Intermediate report (updated) |
| `Intermediate-report.pdf` | First version of the intermediate report |
| `Intermediate-report-task` | Assignment description |
| `to_much/` | Earlier, broader exploration (more hypotheses and tests than the final version) |

## How to run

1. Download the dataset from Kaggle: [Steam Games Dataset (daily updates)](https://www.kaggle.com/datasets/hubertsidorowicz/steam-games-dataset-daily-updates) and put `steam_games.csv` into `dataset/` (the file is about 1.1 GB, so it is not included in this repository).
2. Create the environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Open the notebooks in `final/` and run them from top to bottom (loading the CSV takes about a minute).
