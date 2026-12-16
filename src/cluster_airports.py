"""Group airports by how their delays behave, with scikit-learn's K-Means clustering.

Clustering is unsupervised: nobody tells the model what the groups should be. It
looks at each airport's numbers and puts airports with similar numbers together.

Each airport gets a profile from its departures in the TRAINING months only
(Sep 2025 - May 2026), so the groups could later be used as a model input
without leaking anything from the validation or test months:

    early, midday, afternoon, evening   share of departures arriving 15+ minutes late,
                                         by scheduled departure time:
                                         before 10 AM, 10 AM-1 PM, 2-5 PM, 6 PM and later
    size                                 departures per day (log scale, so a hub with
                                         900 a day does not drown out everything else)
    monthly swing                        how much the late rate moves from month to month

Only airports with at least 10 departures a day are grouped (165 airports, 97% of
flights). Smaller ones have too few flights for a reliable profile.

The steps, all from scikit-learn:
    StandardScaler   puts every profile number on the same scale
    KMeans           finds the groups
    silhouette_score measures how well separated the groups are, for each group count

Run (from the project folder):
    .venv\\Scripts\\python src\\cluster_airports.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from load import PROCESSED_DIR, ROOT, load_flights
from train import TEST_START, VALIDATE_START

CLUSTERS_PARQUET = PROCESSED_DIR / "airport_clusters.parquet"
GROUPS_CSV = ROOT / "reports" / "airport_groups.csv"
GROUP_COUNTS_CSV = ROOT / "reports" / "airport_group_counts.csv"

MIN_DEPARTURES_PER_DAY = 10
BLOCKS = ["early", "midday", "afternoon", "evening"]
BLOCK_EDGES = [-1, 9, 13, 17, 23]          # scheduled departure hour: 0-9, 10-13, 14-17, 18-23
SMOOTHING_FLIGHTS = 100                    # pull thin time blocks toward the airport's own average
PROFILE_COLUMNS = BLOCKS + ["log_departures_per_day", "monthly_swing"]

# Four groups. The silhouette score is highest for two groups, but those two mostly split
# big airports from small ones. Three and four score about the same (0.24 and 0.23); four
# gives groups an airline planner can name and act on, and they stay the same across random
# starts. Scores this low mean airports form a continuum: the groups are a useful summary,
# not sharp categories.
N_GROUPS = 4
RANDOM_STATE = 42

GROUP_NAMES = {
    "hubs": "Big hubs, evening build-up",
    "prone": "Delay-prone all day",
    "steady": "Steady, low delay",
    "regional": "Mid-size regional",
}
GROUP_ORDER = [GROUP_NAMES[key] for key in ("hubs", "prone", "steady", "regional")]
NOT_GROUPED = "Too few flights to group"


def airport_profiles(flights: pd.DataFrame) -> pd.DataFrame:
    """One row per airport with at least MIN_DEPARTURES_PER_DAY departures, holding the profile numbers."""
    flights = flights.copy()
    flights["origin"] = flights["origin"].astype(str)
    hour = flights["scheduled_departure_hhmm"] // 100
    flights["block"] = pd.cut(hour, BLOCK_EDGES, labels=BLOCKS)
    days = flights["flight_date"].nunique()

    per_day = flights.groupby("origin").size() / days
    busy = per_day[per_day >= MIN_DEPARTURES_PER_DAY].index
    flights = flights[flights["origin"].isin(busy)]

    overall = flights.groupby("origin")["arrived_late"].mean()
    counts = (flights.groupby(["origin", "block"], observed=False)["arrived_late"]
              .agg(["sum", "size"]).unstack(fill_value=0))
    # A block with few flights (some airports have almost no evening departures) is pulled
    # toward the airport's overall late rate, so a handful of flights can't decide its group.
    rates = counts["sum"].add(SMOOTHING_FLIGHTS * overall, axis=0).div(counts["size"] + SMOOTHING_FLIGHTS)

    monthly = flights.groupby(["origin", flights["flight_date"].dt.to_period("M")])["arrived_late"].mean().unstack()
    profile = rates[BLOCKS].copy()
    profile["log_departures_per_day"] = np.log10(per_day[busy])
    profile["monthly_swing"] = monthly.std(axis=1)
    profile["departures_per_day"] = per_day[busy]
    profile["late_rate"] = overall
    profile.columns.name = None
    return profile.rename_axis("airport")


def group_count_scores(profile: pd.DataFrame, counts=range(2, 9)) -> pd.DataFrame:
    """Silhouette score for each number of groups (higher = better separated)."""
    X = StandardScaler().fit_transform(profile[PROFILE_COLUMNS])
    rows = []
    for k in counts:
        labels = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit_predict(X)
        rows.append({"groups": k, "silhouette": silhouette_score(X, labels),
                     "smallest_group": int(np.bincount(labels).min())})
    return pd.DataFrame(rows)


def name_groups(profile: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Give each K-Means group a readable name from what its airports look like.

    K-Means numbers its groups arbitrarily, so names are attached by their numbers:
    the biggest airports are the hubs, the highest late rate is delay-prone, the lowest
    late rate (of what is left) is steady, and the remaining group is mid-size regional.
    """
    centers = profile.assign(group=labels).groupby("group")[["departures_per_day", "late_rate"]].median()
    names = {}
    hubs = centers["departures_per_day"].idxmax()
    names[hubs] = GROUP_NAMES["hubs"]
    rest = centers.drop(index=hubs)
    prone = rest["late_rate"].idxmax()
    names[prone] = GROUP_NAMES["prone"]
    rest = rest.drop(index=prone)
    steady = rest["late_rate"].idxmin()
    names[steady] = GROUP_NAMES["steady"]
    (regional,) = rest.drop(index=steady).index
    names[regional] = GROUP_NAMES["regional"]
    return names


def stability(profile: pd.DataFrame, labels: np.ndarray, starts: int = 20) -> float:
    """Average agreement (adjusted Rand index, 1 = identical) between this grouping and reruns from other random starts."""
    X = StandardScaler().fit_transform(profile[PROFILE_COLUMNS])
    scores = [adjusted_rand_score(labels, KMeans(N_GROUPS, n_init=50, random_state=seed).fit_predict(X))
              for seed in range(1, starts + 1)]
    return float(np.mean(scores))


def main() -> int:
    flights = load_flights(columns=["flight_date", "origin", "scheduled_departure_hhmm", "arrived_late"])
    training = flights[flights["flight_date"] < VALIDATE_START]
    profile = airport_profiles(training)
    print(f"Airports profiled: {len(profile)} (at least {MIN_DEPARTURES_PER_DAY} departures a day)")

    scores = group_count_scores(profile)
    print(scores.round(3).to_string(index=False))

    model = make_pipeline(StandardScaler(), KMeans(n_clusters=N_GROUPS, n_init=50, random_state=RANDOM_STATE))
    labels = model.fit_predict(profile[PROFILE_COLUMNS])
    names = name_groups(profile, labels)
    profile["group"] = pd.Categorical([names[label] for label in labels], categories=GROUP_ORDER)
    agreement = stability(profile, labels)
    print(f"Agreement with 20 reruns from other random starts: {agreement:.3f} (1 = identical)")

    # Do the groups still differ in months the clustering never saw?
    flights = flights.copy()
    flights["origin"] = flights["origin"].astype(str)
    flights["period"] = np.where(flights["flight_date"] >= TEST_START, "test",
                                 np.where(flights["flight_date"] >= VALIDATE_START, "validate", "train"))
    flights["group"] = flights["origin"].map(profile["group"].astype(str)).fillna(NOT_GROUPED)
    by_period = (flights.groupby(["group", "period"])["arrived_late"].mean().unstack()
                 .reindex(GROUP_ORDER + [NOT_GROUPED]) * 100)

    summary = profile.groupby("group", observed=True).agg(
        airports=("late_rate", "size"),
        median_departures_per_day=("departures_per_day", "median"),
        **{f"{block}_late_pct": (block, "mean") for block in BLOCKS},
        monthly_swing_pts=("monthly_swing", "mean"),
    )
    for column in [c for c in summary.columns if c.endswith("_pct")]:
        summary[column] *= 100
    summary["monthly_swing_pts"] *= 100
    summary = summary.join(by_period.add_suffix("_months_late_pct"))
    summary["example_airports"] = [
        ", ".join(profile[profile["group"] == group].sort_values("departures_per_day", ascending=False).index[:6])
        for group in summary.index
    ]
    print(summary.drop(columns="example_airports").round(1).to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    profile.reset_index().to_parquet(CLUSTERS_PARQUET, index=False)
    GROUPS_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.round(2).reset_index().to_csv(GROUPS_CSV, index=False)
    scores.round(4).to_csv(GROUP_COUNTS_CSV, index=False)
    print(f"Saved {CLUSTERS_PARQUET}, {GROUPS_CSV} and {GROUP_COUNTS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
