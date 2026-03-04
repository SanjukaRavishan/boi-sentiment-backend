from flask import Flask, jsonify, request
from flask_cors import CORS
from pymongo import MongoClient
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import subprocess
import threading
import re
from services.macro_service import MACRO_KEYWORDS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from db.database import get_collection

load_dotenv()

app = Flask(__name__)
CORS(app)

# MongoDB connection
mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)
db = client["BOI"]  # Changed from "boi" to "BOI" (case-sensitive)
tweets_collection = db["news_processed"]  # Changed from news_stream to news_processed

# Track pipeline status
pipeline_status = {"running": False, "last_run": None, "message": ""}

# Load models ONCE at startup
print("Loading models...")
label_map = ["negative", "neutral", "positive"]

sent_tokenizer = AutoTokenizer.from_pretrained("models/finbert_model")
sent_model = AutoModelForSequenceClassification.from_pretrained("models/finbert_model")
sent_model.eval()

sector_tokenizer = AutoTokenizer.from_pretrained("models/sector_model")
sector_model = AutoModelForSequenceClassification.from_pretrained("models/sector_model")
sector_model.eval()
print("Models loaded ✓")

def run_pipeline_async():
    """Run the pipeline in a background thread."""
    global pipeline_status
    pipeline_status["running"] = True
    pipeline_status["message"] = "Pipeline is running..."
    
    try:
        from services.inference import fetch_and_store_tweets
        from services.newsapi_service import fetch_and_store_news
        from services.rss_service import fetch_and_store_rss
        from pipeline.run_pipeline import run_pipeline

        fetch_and_store_tweets()
        fetch_and_store_news()
        fetch_and_store_rss()

        run_pipeline(
            tokenizer_sent=sent_tokenizer,
            model_sent=sent_model,
            label_map=label_map,
            tokenizer_sec=sector_tokenizer,
            model_sec=sector_model
        )

        pipeline_status["message"] = "Pipeline completed successfully"
        pipeline_status["last_run"] = datetime.utcnow().isoformat()
    except Exception as e:
        pipeline_status["message"] = f"Pipeline error: {str(e)}"
        print(f"Pipeline error: {e}")
    finally:
        pipeline_status["running"] = False

@app.route("/api/pipeline/run", methods=["POST"])
def trigger_pipeline():
    """Trigger the tweet fetching and analysis pipeline."""
    global pipeline_status
    
    if pipeline_status["running"]:
        return jsonify({
            "status": "already_running",
            "message": "Pipeline is already running. Please wait."
        }), 409
    
    # Run pipeline in background thread
    thread = threading.Thread(target=run_pipeline_async)
    thread.start()
    
    return jsonify({
        "status": "started",
        "message": "Pipeline started. Fetching new tweets..."
    })

@app.route("/api/pipeline/status", methods=["GET"])
def get_pipeline_status():
    """Get the current pipeline status."""
    return jsonify(pipeline_status)

def get_date_filter():
    """Parse date filter from query params."""
    period = request.args.get("period", "all")
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    
    # Return empty filter for "all" to get all documents
    if period == "all":
        return {}
    
    now = datetime.utcnow()
    
    if period == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        start_str = start.strftime("%Y-%m-%d")
    elif period == "7days":
        start = now - timedelta(days=7)
        start_str = start.strftime("%Y-%m-%d")
    elif period == "30days":
        start = now - timedelta(days=30)
        start_str = start.strftime("%Y-%m-%d")
    elif period == "custom" and start_date and end_date:
        return {"date": {"$gte": start_date, "$lte": end_date + " 23:59:59"}}
    else:
        return {}
    
    return {"date": {"$gte": start_str}}

# Sector labels mapping (8 main sectors, excluding "Other")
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

# Full list including Other (for normalization)
ALL_SECTORS = SECTOR_LABELS + ["Other"]

# Map LABEL_X to actual sector names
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

def normalize_sector(sector_value):
    """Convert LABEL_X to actual sector name."""
    if sector_value in LABEL_TO_SECTOR:
        return LABEL_TO_SECTOR[sector_value]
    return sector_value

@app.route("/api/dashboard/summary", methods=["GET"])
def get_summary():
    """Get summary statistics for the dashboard."""
    date_filter = get_date_filter()
    
    total_tweets = tweets_collection.count_documents(date_filter)
    
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.append({"$group": {"_id": "$sentiment", "count": {"$sum": 1}}})
    
    sentiment_counts = list(tweets_collection.aggregate(pipeline))
    sentiment_dict = {item["_id"]: item["count"] for item in sentiment_counts}
    
    # Get ALL sector counts first
    sector_pipeline = []
    if date_filter:
        sector_pipeline.append({"$match": date_filter})
    sector_pipeline.append({"$group": {"_id": "$sector", "count": {"$sum": 1}}})
    
    sector_results = list(tweets_collection.aggregate(sector_pipeline))
    
    # Normalize all sectors and aggregate counts
    sector_counts = {}
    for item in sector_results:
        normalized = normalize_sector(item["_id"])
        if normalized != "Other":  # Exclude "Other"
            if normalized in sector_counts:
                sector_counts[normalized] += item["count"]
            else:
                sector_counts[normalized] = item["count"]
    
    # Find the sector with highest count
    top_sector = "N/A"
    max_count = 0
    for sector, count in sector_counts.items():
        if count > max_count:
            max_count = count
            top_sector = sector
    
    positive_pct = (sentiment_dict.get("positive", 0) / total_tweets * 100) if total_tweets > 0 else 0
    negative_pct = (sentiment_dict.get("negative", 0) / total_tweets * 100) if total_tweets > 0 else 0
    
    return jsonify({
        "total_tweets": total_tweets,
        "positive_percent": round(positive_pct, 2),
        "negative_percent": round(negative_pct, 2),
        "top_sector": top_sector
    })

@app.route("/api/dashboard/sentiment-distribution", methods=["GET"])
def get_sentiment_distribution():
    """Get sentiment distribution."""
    date_filter = get_date_filter()
    
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.append({"$group": {"_id": "$sentiment", "count": {"$sum": 1}}})
    
    sentiment_counts = list(tweets_collection.aggregate(pipeline))
    return jsonify(sentiment_counts)

@app.route("/api/dashboard/sector-distribution", methods=["GET"])
def get_sector_distribution():
    """Get sector distribution with 8 main sectors (excluding Other)."""
    date_filter = get_date_filter()
    
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.extend([
        {"$group": {"_id": "$sector", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}}
    ])
    
    sector_counts = list(tweets_collection.aggregate(pipeline))  # This line was missing!
    
    # Convert to dict and normalize LABEL_X to sector names
    sector_dict = {}
    for item in sector_counts:
        sector_name = normalize_sector(item["_id"])
        if sector_name in sector_dict:
            sector_dict[sector_name] += item["count"]
        else:
            sector_dict[sector_name] = item["count"]
    
    # Ensure all 8 main sectors are present (excluding "Other")
    result = []
    for sector in SECTOR_LABELS:  # Only 8 main sectors
        result.append({
            "_id": sector,
            "count": sector_dict.get(sector, 0)
        })
    
    # Sort by count descending
    result.sort(key=lambda x: x["count"], reverse=True)
    
    return jsonify(result)

@app.route("/api/dashboard/tweets", methods=["GET"])
def get_tweets():
    """Get all tweets with pagination and filters."""
    date_filter = get_date_filter()
    
    tweets = list(tweets_collection.find(date_filter).sort("date", -1).limit(100))
    for tweet in tweets:
        tweet["_id"] = str(tweet["_id"])
        tweet["created_at"] = tweet.get("date", "")
        tweet["sentiment_confidence"] = tweet.get("sentiment_score", 0)
        tweet["sector_confidence"] = tweet.get("sector_conf", 0)
        # Normalize sector name
        tweet["sector"] = normalize_sector(tweet.get("sector", "Other"))
    return jsonify(tweets)

@app.route("/api/dashboard/trend", methods=["GET"])
def get_trend():
    """Get sentiment trend over time."""
    date_filter = get_date_filter()
    
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.extend([
        {
            "$group": {
                "_id": {
                    "date": {"$substr": ["$date", 0, 10]},
                    "sentiment": "$sentiment"
                },
                "count": {"$sum": 1}
            }
        },
        {"$sort": {"_id.date": 1}}
    ])
    
    trend_data = list(tweets_collection.aggregate(pipeline))
    return jsonify(trend_data)

@app.route("/api/dashboard/macro-alerts", methods=["GET"])
def get_macro_alerts():
    """Get all macro (crisis) news alerts."""
    date_filter = get_date_filter()
    
    # Add macro filter
    macro_filter = {"macro": 1}
    if date_filter:
        combined_filter = {**date_filter, **macro_filter}
    else:
        combined_filter = macro_filter
    
    # Get macro news
    macro_news = list(tweets_collection.find(combined_filter).sort("date", -1).limit(20))
    
    alerts = []
    for news in macro_news:
        # Find which keywords were detected using word boundaries
        text_lower = news.get("text", "").lower()
        detected_keywords = []
        for kw in MACRO_KEYWORDS:
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text_lower):
                detected_keywords.append(kw)
        
        alerts.append({
            "_id": str(news["_id"]),
            "text": news.get("text", ""),
            "date": news.get("date", ""),
            "keywords": detected_keywords,
            "sentiment": news.get("sentiment", ""),
            "source": news.get("source", "")
        })
    
    # Get total count
    total_count = tweets_collection.count_documents(combined_filter)
    
    return jsonify({
        "count": total_count,
        "alerts": alerts
    })

@app.route("/api/debug", methods=["GET"])
def debug():
    """Debug endpoint to check database connection and data."""
    try:
        # List all collections in the database
        collections = db.list_collection_names()
        collection_info = {}
        for coll_name in collections:
            count = db[coll_name].count_documents({})
            sample = list(db[coll_name].find({}).limit(1))
            for doc in sample:
                doc["_id"] = str(doc["_id"])
            collection_info[coll_name] = {
                "count": count,
                "sample": sample
            }
        
        return jsonify({
            "status": "connected",
            "database": "boi",
            "collections": collection_info
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "API is running"}), 200

@app.route("/api/dashboard/weekly-sentiment", methods=["GET"])
def get_weekly_sentiment():
    """Get monthly sector sentiment trends for line chart."""
    col = db["weekly_sector_sentiment"]
    
    docs = list(col.find({}, {"_id": 0}).sort("week", 1))
    
    if not docs:
        return jsonify({"weeks": [], "sectors": [], "chart_data": [], "total_weeks": 0})
    
    # Aggregate weekly data into monthly
    monthly_data = {}
    for doc in docs:
        # Extract month from week string: "2023-06-19/2023-06-25" → "2023-06"
        week_str = doc["week"]
        try:
            month = week_str[:7]  # "2023-06"
        except:
            continue
        
        sector = doc["sector"]
        key = (month, sector)
        
        if key not in monthly_data:
            monthly_data[key] = {"total_sentiment": 0, "total_count": 0, "macro_count": 0}
        
        monthly_data[key]["total_sentiment"] += doc["avg_sentiment"] * doc["news_count"]
        monthly_data[key]["total_count"] += doc["news_count"]
        monthly_data[key]["macro_count"] += doc.get("macro_count", 0)
    
    # Get sorted months
    months_set = sorted(set(k[0] for k in monthly_data.keys()))
    
    # Build chart-ready data
    chart_data = []
    for month in months_set:
        point = {"week": month}  # Keep key as "week" for frontend compatibility
        for sector in SECTOR_LABELS:
            key = (month, sector)
            if key in monthly_data and monthly_data[key]["total_count"] > 0:
                avg = monthly_data[key]["total_sentiment"] / monthly_data[key]["total_count"]
                point[sector] = round(avg, 4)
                point[f"{sector}_count"] = monthly_data[key]["total_count"]
            else:
                point[sector] = 0
                point[f"{sector}_count"] = 0
        chart_data.append(point)
    
    return jsonify({
        "chart_data": chart_data,
        "sectors": SECTOR_LABELS,
        "total_weeks": len(months_set)
    })

@app.route("/api/gnn/predict", methods=["GET"])
def gnn_predict():
    """Get GNN prediction for next week's sector sentiment."""
    try:
        from gnn.predict import predict_next_week
        result = predict_next_week()

        if result is None:
            return jsonify({"error": "Prediction failed. Model may not be trained."}), 500

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/dashboard/sentiment-trend", methods=["GET"])
def get_sentiment_trend():
    """Get sentiment trend data grouped by time period."""
    from datetime import datetime, timedelta
    from collections import defaultdict
    
    col = get_collection("news_processed")
    period = request.args.get("period", "30d")

    now = datetime.utcnow()

    if period == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        date_format = "%H:00"
    elif period == "7d":
        start = now - timedelta(days=7)
        date_format = "%Y-%m-%d"
    elif period == "30d":
        start = now - timedelta(days=30)
        date_format = "%Y-%m-%d"
    else:
        start = None
        date_format = "%Y-%m"

    all_docs = list(col.find({}, {"_id": 0, "date": 1, "sector": 1, "sentiment_score": 1}))

    docs = []
    for doc in all_docs:
        raw_date = doc.get("date", "")
        if not raw_date:
            continue

        dt = None
        try:
            dt = datetime.strptime(raw_date[:19], "%Y-%m-%d %H:%M:%S")
        except:
            pass
        if dt is None:
            try:
                dt = datetime.strptime(raw_date[:19], "%Y-%m-%dT%H:%M:%S")
            except:
                continue

        if start and dt < start:
            continue

        doc["_dt"] = dt
        docs.append(doc)

    if not docs:
        return jsonify({"labels": [], "sectors": {}, "period": period})

    buckets = defaultdict(lambda: defaultdict(list))

    for doc in docs:
        dt = doc["_dt"]
        # Normalize sector using existing function
        sector = normalize_sector(doc.get("sector", "Other"))
        score = doc.get("sentiment_score", 0)
        if score is None:
            continue
        bucket = dt.strftime(date_format)
        buckets[bucket][sector].append(score)

    sorted_labels = sorted(buckets.keys())

    # Only include the 8 BOI sectors + Other
    all_sectors = set()
    for bucket_data in buckets.values():
        all_sectors.update(bucket_data.keys())

    sector_data = {}
    for sector in sorted(all_sectors):
        values = []
        for label in sorted_labels:
            scores = buckets[label].get(sector, [])
            avg = sum(scores) / len(scores) if scores else None
            values.append(round(avg, 4) if avg is not None else None)
        sector_data[sector] = values

    return jsonify({
        "labels": sorted_labels,
        "sectors": sector_data,
        "period": period
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
