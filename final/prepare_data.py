"""Loads the Steam dataset and prepares the variables described in the intermediate report.

Both notebooks (01_eda.ipynb and 02_hypotheses.ipynb) use this file, so they work with exactly the same data.
"""

import numpy as np
import pandas as pd

DATA_PATH = "../dataset/steam_games.csv"

# Only the columns the report uses (the CSV is 1.1 GB, mostly game descriptions).
COLUMNS = ["name", "release_date", "price", "price_status", "positive", "negative"]

# Games released in these years have been on sale for at least ~3 years (the data snapshot is from November 2026).
YEARS = (2018, 2023)

# Steam shows a rating only from this many reviews on.
MIN_REVIEWS = 10

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def read_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """The raw dataset, only the columns we use."""
    return pd.read_csv(path, usecols=COLUMNS)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """All games that are currently sold (paid or free) and have a valid release date."""
    df = raw.copy()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = df[df["price_status"].isin(["paid", "free"]) & df["release_date"].notna()].copy()
    df.loc[df["price"] > 1000, "price"] = np.nan        # a few absurd listings (all with 0 reviews)
    df.loc[df["price_status"] == "free", "price"] = 0.0

    df["year"] = df["release_date"].dt.year
    df["month"] = df["release_date"].dt.month

    # Popularity: total number of reviews, analysed on the log scale.
    df["reviews"] = df["positive"] + df["negative"]
    df["log_reviews"] = np.log10(1 + df["reviews"])

    # Satisfaction: share of positive reviews, only for games with >= 10 reviews.
    df["pos_ratio"] = (df["positive"] / df["reviews"]).where(df["reviews"] >= MIN_REVIEWS)
    return df.reset_index(drop=True)


def add_relative_popularity(df: pd.DataFrame, window_days: int = 365) -> pd.DataFrame:
    """Relative popularity = log10(1 + reviews) of a game minus the average log10(1 + reviews)
    of all games released within +-6 months of it (a 365-day window centred on its release date).

    0 means "as popular as a typical game released at the same time";
    10**x - 1 converts it into "% more reviews than its contemporaries".
    """
    daily = (df.groupby("release_date")["log_reviews"].agg(["sum", "size"])
               .asfreq("D", fill_value=0))
    window = daily.rolling(window_days, center=True, min_periods=window_days // 2).sum()
    out = df.copy()
    out["contemporaries_log"] = out["release_date"].map(window["sum"] / window["size"])
    out["rel_popularity"] = out["log_reviews"] - out["contemporaries_log"]
    return out


def load_sample(path: str = DATA_PATH) -> pd.DataFrame:
    """The sample of the report: games released 2018-2023, with relative popularity.

    The +-6-month comparison is computed on the whole catalogue, so games from early 2018 and
    late 2023 are compared with their neighbours from 2017 and 2024 as well.
    """
    games = add_relative_popularity(prepare(read_raw(path)))
    return games[games["year"].between(*YEARS)].reset_index(drop=True)
