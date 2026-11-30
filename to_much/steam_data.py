"""Shared data loading and derived variables for the Steam research notebooks."""

import numpy as np
import pandas as pd

DATA_PATH = "dataset/steam_games.csv"

COLUMNS = [
    "app_id", "name", "release_date", "price", "price_status",
    "positive", "negative", "estimated_owners",
]

# A game is a "success" if it collected at least this many reviews.
SUCCESS_THRESHOLD = 50
# Steam shows a rating label only from this many reviews on.
RATING_MIN_REVIEWS = 10
# Releases from these years have had >= ~3 years on the market at the snapshot (Nov 2026).
YEARS = (2018, 2023)

PRICE_BINS = [-0.01, 0, 4.99, 9.99, 19.99, 39.99, np.inf]
PRICE_LABELS = ["free", "<$5", "$5–10", "$10–20", "$20–40", "$40+"]

# Steam's own rating labels, merged into 4 groups (share of positive reviews).
LABEL_BINS = [-0.001, 0.4, 0.7, 0.8, 1.001]
LABEL_NAMES = ["Negative", "Mixed", "Mostly Positive", "Very Positive+"]

# Major Steam seasonal sales, start and end dates inclusive.
# Source: steambase.io/sales/<year>/steam-<summer|autumn|winter>-sale
STEAM_SALES = [
    ("Summer 2018", "2018-06-21", "2018-07-05"),
    ("Autumn 2018", "2018-11-21", "2018-11-27"),
    ("Winter 2018", "2018-12-20", "2019-01-03"),
    ("Summer 2019", "2019-06-25", "2019-07-09"),
    ("Autumn 2019", "2019-11-26", "2019-12-03"),
    ("Winter 2019", "2019-12-19", "2020-01-02"),
    ("Summer 2020", "2020-06-25", "2020-07-09"),
    ("Autumn 2020", "2020-11-25", "2020-12-01"),
    ("Winter 2020", "2020-12-22", "2021-01-05"),
    ("Summer 2021", "2021-06-24", "2021-07-08"),
    ("Autumn 2021", "2021-11-24", "2021-12-01"),
    ("Winter 2021", "2021-12-21", "2022-01-05"),
    ("Summer 2022", "2022-06-23", "2022-07-07"),
    ("Autumn 2022", "2022-11-22", "2022-11-29"),
    ("Winter 2022", "2022-12-22", "2023-01-05"),
    ("Summer 2023", "2023-06-29", "2023-07-13"),
    ("Autumn 2023", "2023-11-21", "2023-11-28"),
    ("Winter 2023", "2023-12-21", "2024-01-04"),
]


def in_major_sale(dates: pd.Series) -> pd.Series:
    """True for dates that fall inside one of STEAM_SALES."""
    flag = pd.Series(False, index=dates.index)
    for _, start, end in STEAM_SALES:
        flag |= dates.between(start, end)
    return flag


def load_games(path: str = DATA_PATH) -> pd.DataFrame:
    """All games that are on sale (paid or free) and have a valid release date."""
    df = pd.read_csv(path, usecols=COLUMNS)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = df[df["price_status"].isin(["paid", "free"]) & df["release_date"].notna()].copy()
    df.loc[df["price"] > 1000, "price"] = np.nan  # a few absurd listings, all with 0 reviews
    df.loc[df["price_status"] == "free", "price"] = 0.0

    df["year"] = df["release_date"].dt.year
    df["month"] = df["release_date"].dt.month
    df["weekday"] = df["release_date"].dt.day_of_week  # 0 = Monday

    df["reviews"] = df["positive"] + df["negative"]
    df["log_reviews"] = np.log10(1 + df["reviews"])
    df["success"] = df["reviews"] >= SUCCESS_THRESHOLD

    df["rated"] = df["reviews"] >= RATING_MIN_REVIEWS
    df["pos_ratio"] = (df["positive"] / df["reviews"]).where(df["rated"])
    df["steam_label"] = pd.cut(df["pos_ratio"], LABEL_BINS, labels=LABEL_NAMES, right=False)

    df["price_tier"] = pd.cut(df["price"], PRICE_BINS, labels=PRICE_LABELS)
    df["is_free"] = df["price_status"] == "free"
    df["in_sale"] = in_major_sale(df["release_date"])
    return df.reset_index(drop=True)


def add_contemporary_baseline(df: pd.DataFrame, window_days: int = 365) -> pd.DataFrame:
    """Compare each game with the games released around the same time.

    rel_log        = log10(1 + reviews) minus the mean over all games released within
                     +-window/2 days; 10**rel_log - 1 is "% more reviews than contemporaries".
    excess_success = success (0/1) minus the success rate of those contemporaries.
    This removes the long-run trend (each year a game gets fewer reviews on average).
    """
    daily = (df.groupby("release_date")
               .agg(log_sum=("log_reviews", "sum"), succ_sum=("success", "sum"), n=("success", "size"))
               .asfreq("D", fill_value=0))
    rolled = daily.rolling(window_days, center=True, min_periods=window_days // 2).sum()
    out = df.copy()
    out["baseline_log"] = out["release_date"].map(rolled["log_sum"] / rolled["n"])
    out["baseline_success"] = out["release_date"].map(rolled["succ_sum"] / rolled["n"])
    out["rel_log"] = out["log_reviews"] - out["baseline_log"]
    out["excess_success"] = out["success"].astype(float) - out["baseline_success"]
    return out
