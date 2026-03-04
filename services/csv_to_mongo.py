import pandas as pd
from db.database import get_collection

def load_csv_to_mongo(csv_path: str, collection_name: str = "news_raw"):
    df = pd.read_csv(csv_path)

    records = df.to_dict(orient="records")
    if not records:
        return 0

    collection = get_collection(collection_name)
    collection.insert_many(records)

    return len(records)
