from db.database import get_collection
from services.cleaning import clean_text
from services.sentiment_service import predict_sentiment
from services.sector_service import predict_sector
from services.macro_service import detect_macro
from services.dedup_service import is_duplicate, get_text_hash, clear_cache
from datetime import datetime
import re


def clean_title(raw_title):
    """Clean title: remove URLs but keep readable format (not lowercased)."""
    if not isinstance(raw_title, str):
        return ""
    title = re.sub(r'https?://\S+', '', raw_title)
    title = re.sub(r't\.co/\S+', '', title)
    title = re.sub(r'\s+', ' ', title).strip()
    return title


def run_pipeline(tokenizer_sent, model_sent, label_map,
                 tokenizer_sec, model_sec):

    raw_collections = [
        get_collection("news_raw"),
        get_collection("news_stream")
    ]

    out_col = get_collection("news_processed")
    
    # Clear dedup cache at start of each run
    clear_cache()
    
    total_processed = 0
    total_duplicates = 0

    for raw_col in raw_collections:
        for doc in raw_col.find({"processed": {"$ne": True}}):

            text = clean_text(doc.get("News", ""))

            if not text:
                raw_col.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {"processed": True}}
                )
                continue

            # DEDUPLICATION CHECK
            if is_duplicate(text):
                total_duplicates += 1
                print(f"  [DUPLICATE] {text[:60]}...")
                raw_col.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {"processed": True}}
                )
                continue

            # DATE NORMALIZATION - handle multiple formats
            raw_date = doc.get("date")
            formatted_date = None

            if raw_date:
                # Try ISO format first (NewsAPI)
                try:
                    dt = datetime.fromisoformat(
                        raw_date.replace("Z", "+00:00")
                    )
                    formatted_date = dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
                except Exception:
                    pass

                # Try Twitter format: "Wed Feb 11 06:03:50 +0000 2026"
                if not formatted_date:
                    try:
                        dt = datetime.strptime(raw_date, "%a %b %d %H:%M:%S %z %Y")
                        formatted_date = dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
                    except Exception:
                        pass

                # Try already formatted "2026-02-21T10:25:00.000Z"
                if not formatted_date:
                    try:
                        dt = datetime.strptime(raw_date, "%Y-%m-%dT%H:%M:%S.000Z")
                        formatted_date = dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
                    except Exception:
                        formatted_date = raw_date

            sentiment, score = predict_sentiment(
                text, tokenizer_sent, model_sent, label_map
            )

            sector, sector_conf = predict_sector(
                text, tokenizer_sec, model_sec
            )

            macro = detect_macro(text)

            # Clean title: remove URLs, keep original casing
            raw_title = doc.get("title", doc.get("News", ""))
            display_title = clean_title(raw_title)

            out_col.insert_one({
                "date": formatted_date,
                "text": text,
                "title": display_title,
                "url": doc.get("url", ""),
                "text_hash": get_text_hash(text),
                "sector": sector,
                "sector_conf": sector_conf,
                "sentiment": sentiment,
                "sentiment_score": score,
                "macro": macro,
                "source": doc.get("source")
            })

            raw_col.update_one(
                {"_id": doc["_id"]},
                {"$set": {"processed": True}}
            )
            
            total_processed += 1

    print(f"\n=== Pipeline Summary ===")
    print(f"  Processed: {total_processed}")
    print(f"  Duplicates skipped: {total_duplicates}")
    
    # Clear cache after run
    clear_cache()
