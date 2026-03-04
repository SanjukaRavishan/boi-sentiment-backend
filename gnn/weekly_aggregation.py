"""
Phase 3: Weekly Aggregation
Converts news_processed data into weekly sector sentiment matrix.
"""
import pandas as pd
from db.database import get_collection


SECTOR_LABELS = [
    "Apparel",
    "Auto Components",
    "Electrical and Electronics",
    "Food Processing",
    "Information Technology",
    "Logistics",
    "Medical and Pharmaceutical",
    "Tourism and Leisure"
]

# Map LABEL_X to sector names
LABEL_TO_SECTOR = {
    "LABEL_0": "Apparel",
    "LABEL_1": "Auto Components",
    "LABEL_2": "Electrical and Electronics",
    "LABEL_3": "Food Processing",
    "LABEL_4": "Information Technology",
    "LABEL_5": "Logistics",
    "LABEL_6": "Medical and Pharmaceutical",
    "LABEL_7": "Other",
    "LABEL_8": "Tourism and Leisure"
}


def normalize_sector(sector):
    """Convert LABEL_X to actual sector name."""
    if sector in LABEL_TO_SECTOR:
        return LABEL_TO_SECTOR[sector]
    return sector


def load_news_processed():
    """Step 3.1: Load news_processed from MongoDB into DataFrame."""
    col = get_collection("news_processed")
    docs = list(col.find({}, {
        "_id": 0,
        "date": 1,
        "sector": 1,
        "sentiment_score": 1,
        "macro": 1
    }))

    if not docs:
        print("No documents found in news_processed")
        return None

    df = pd.DataFrame(docs)
    print(f"Loaded {len(df)} documents from news_processed")
    return df


def prepare_weekly_data(df):
    """Steps 3.2 - 3.5: Convert to weekly sector sentiment matrix."""

    # Normalize sector names
    df["sector"] = df["sector"].apply(normalize_sector)

    # Exclude "Other" sector
    df = df[df["sector"] != "Other"].copy()

    # Step 3.2: Convert date to datetime and extract week
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"])
    # Remove timezone before converting to period
    df["date"] = df["date"].dt.tz_localize(None)
    df["week"] = df["date"].dt.to_period("W")

    # Step 3.3: Group by week + sector → average sentiment
    weekly = (
        df.groupby(["week", "sector"])
        .agg(
            avg_sentiment=("sentiment_score", "mean"),
            news_count=("sentiment_score", "count"),
            macro_count=("macro", "sum")
        )
        .reset_index()
    )

    print(f"\nWeekly aggregation: {len(weekly)} rows")
    print(f"Weeks covered: {weekly['week'].nunique()}")
    print(f"Sectors: {weekly['sector'].nunique()}")

    # Step 3.4: Pivot to matrix form (rows = weeks, columns = sectors)
    sentiment_matrix = weekly.pivot(
        index="week",
        columns="sector",
        values="avg_sentiment"
    )

    # Step 3.5: Ensure all 8 sectors are present
    for sector in SECTOR_LABELS:
        if sector not in sentiment_matrix.columns:
            sentiment_matrix[sector] = 0.0

    # Reorder columns
    sentiment_matrix = sentiment_matrix[SECTOR_LABELS]

    # Fill missing values with 0
    sentiment_matrix = sentiment_matrix.fillna(0)

    print(f"\nSentiment Matrix Shape: {sentiment_matrix.shape}")
    print(f"(Rows = weeks, Columns = sectors)\n")
    print(sentiment_matrix.head(10))

    return weekly, sentiment_matrix


def store_weekly_data(weekly_df):
    """Step 3.6: Store in MongoDB collection weekly_sector_sentiment."""
    col = get_collection("weekly_sector_sentiment")

    # Clear old data
    col.delete_many({})

    # Convert week period to string for MongoDB storage
    records = weekly_df.copy()
    records["week"] = records["week"].astype(str)
    records = records.to_dict(orient="records")

    col.insert_many(records)
    print(f"Stored {len(records)} rows in weekly_sector_sentiment")


def run_weekly_aggregation():
    """Run the full weekly aggregation pipeline."""
    print("=" * 50)
    print("PHASE 3: Weekly Aggregation")
    print("=" * 50)

    # Step 3.1
    df = load_news_processed()
    if df is None or df.empty:
        print("No data to aggregate")
        return None, None

    # Steps 3.2 - 3.5
    weekly_df, sentiment_matrix = prepare_weekly_data(df)

    # Step 3.6
    store_weekly_data(weekly_df)

    return weekly_df, sentiment_matrix


if __name__ == "__main__":
    weekly_df, matrix = run_weekly_aggregation()
    if matrix is not None:
        print("\n✅ Weekly aggregation complete!")
        print(f"Matrix shape: {matrix.shape}")
