from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import threading
import re
from collections import defaultdict
from services.macro_service import MACRO_KEYWORDS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from db.database import get_collection

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)
db = client["BOI"]
tweets_collection = db["news_processed"]

pipeline_status = {
    "running": False, 
    "last_run": None, 
    "message": "",
    "progress": 0,
    "current_step": ""
}

print("Loading models...")
label_map = ["negative", "neutral", "positive"]
sent_tokenizer = AutoTokenizer.from_pretrained("models/finbert_model")
sent_model = AutoModelForSequenceClassification.from_pretrained("models/finbert_model")
sent_model.eval()
sector_tokenizer = AutoTokenizer.from_pretrained("models/sector_model")
sector_model = AutoModelForSequenceClassification.from_pretrained("models/sector_model")
sector_model.eval()
print("Models loaded ✓")

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]

LABEL_TO_SECTOR = {
    "LABEL_0": "Apparel", "LABEL_1": "Auto Components",
    "LABEL_2": "Electrical and Electronics", "LABEL_3": "Food Processing",
    "LABEL_4": "Information Technology", "LABEL_5": "Logistics",
    "LABEL_6": "Medical and Pharmaceutical", "LABEL_7": "Other",
    "LABEL_8": "Tourism and Leisure"
}

def normalize_sector(sector_value):
    return LABEL_TO_SECTOR.get(sector_value, sector_value)


def build_date_filter(period="all", start_date=None, end_date=None):
    if period == "all":
        return {}
    now = datetime.utcnow()
    if period == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "7days":
        start = now - timedelta(days=7)
    elif period == "30days":
        start = now - timedelta(days=30)
    elif period == "custom" and start_date and end_date:
        return {"date": {"$gte": start_date, "$lte": end_date + " 23:59:59"}}
    else:
        return {}
    return {"date": {"$gte": start.strftime("%Y-%m-%d")}}


# ================= PIPELINE =================

def run_pipeline_async():
    global pipeline_status
    pipeline_status["running"] = True
    pipeline_status["message"] = "Pipeline is running..."
    pipeline_status["progress"] = 0
    pipeline_status["current_step"] = "Initializing"
    
    try:
        from services.inference import fetch_and_store_tweets
        from services.newsapi_service import fetch_and_store_news
        from services.rss_service import fetch_and_store_rss
        from pipeline.run_pipeline import run_pipeline
        
        # Step 1: Fetch tweets (25%)
        pipeline_status["progress"] = 5
        pipeline_status["current_step"] = "Fetching tweets"
        fetch_and_store_tweets()
        
        # Step 2: Fetch news (50%)
        pipeline_status["progress"] = 20
        pipeline_status["current_step"] = "Fetching news"
        fetch_and_store_news()
        
        # Step 3: Fetch RSS (65%)
        pipeline_status["progress"] = 35
        pipeline_status["current_step"] = "Fetching RSS feeds"
        fetch_and_store_rss()
        
        # Step 4: Process and classify (90%)
        pipeline_status["progress"] = 50
        pipeline_status["current_step"] = "Processing and classifying"
        run_pipeline(
            tokenizer_sent=sent_tokenizer, model_sent=sent_model,
            label_map=label_map, tokenizer_sec=sector_tokenizer, model_sec=sector_model
        )
        
        # Complete
        pipeline_status["progress"] = 100
        pipeline_status["current_step"] = "Completed"
        pipeline_status["message"] = "Pipeline completed successfully"
        pipeline_status["last_run"] = datetime.utcnow().isoformat()
    except Exception as e:
        pipeline_status["progress"] = 0
        pipeline_status["current_step"] = "Error"
        pipeline_status["message"] = f"Pipeline error: {str(e)}"
        print(e)
    finally:
        pipeline_status["running"] = False


@app.post("/api/pipeline/run")
def trigger_pipeline():
    if pipeline_status["running"]:
        return {"status": "already_running", "message": "Pipeline is already running."}
    thread = threading.Thread(target=run_pipeline_async)
    thread.start()
    return {"status": "started", "message": "Pipeline started."}


@app.get("/api/pipeline/status")
def get_pipeline_status():
    return pipeline_status


# ================= DASHBOARD =================

@app.get("/api/dashboard/summary")
def get_summary(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    total_tweets = tweets_collection.count_documents(date_filter)

    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.append({"$group": {"_id": "$sentiment", "count": {"$sum": 1}}})
    sentiment_counts = list(tweets_collection.aggregate(pipeline))
    sentiment_dict = {item["_id"]: item["count"] for item in sentiment_counts}

    sector_pipeline = []
    if date_filter:
        sector_pipeline.append({"$match": date_filter})
    sector_pipeline.append({"$group": {"_id": "$sector", "count": {"$sum": 1}}})
    sector_results = list(tweets_collection.aggregate(sector_pipeline))

    sector_counts = {}
    for item in sector_results:
        normalized = normalize_sector(item["_id"])
        if normalized != "Other":
            sector_counts[normalized] = sector_counts.get(normalized, 0) + item["count"]

    top_sector = max(sector_counts, key=sector_counts.get) if sector_counts else "N/A"

    positive_pct = (sentiment_dict.get("positive", 0) / total_tweets * 100) if total_tweets > 0 else 0
    negative_pct = (sentiment_dict.get("negative", 0) / total_tweets * 100) if total_tweets > 0 else 0

    return {
        "total_tweets": total_tweets,
        "positive_percent": round(positive_pct, 2),
        "negative_percent": round(negative_pct, 2),
        "top_sector": top_sector
    }


@app.get("/api/dashboard/sentiment-distribution")
def get_sentiment_distribution(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.append({"$group": {"_id": "$sentiment", "count": {"$sum": 1}}})
    return list(tweets_collection.aggregate(pipeline))


@app.get("/api/dashboard/sector-distribution")
def get_sector_distribution(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.extend([{"$group": {"_id": "$sector", "count": {"$sum": 1}}}, {"$sort": {"count": -1}}])
    sector_counts = list(tweets_collection.aggregate(pipeline))

    sector_dict = {}
    for item in sector_counts:
        name = normalize_sector(item["_id"])
        sector_dict[name] = sector_dict.get(name, 0) + item["count"]

    result = [{"_id": s, "count": sector_dict.get(s, 0)} for s in SECTOR_LABELS]
    result.sort(key=lambda x: x["count"], reverse=True)
    return result


@app.get("/api/dashboard/tweets")
def get_tweets(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    tweets = list(tweets_collection.find(date_filter, {
        "_id": 0, "text": 1, "title": 1, "url": 1, "sentiment": 1,
        "sentiment_score": 1, "sector": 1, "macro": 1, "date": 1, "source": 1
    }).sort("date", -1).limit(100))
    for tweet in tweets:
        tweet["sector"] = normalize_sector(tweet.get("sector", "Other"))
    return {"tweets": tweets, "total": tweets_collection.count_documents(date_filter)}


@app.get("/api/dashboard/macro-alerts")
def get_macro_alerts(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    macro_filter = {"macro": 1}
    combined = {**date_filter, **macro_filter} if date_filter else macro_filter

    macro_news = list(tweets_collection.find(combined).sort("date", -1).limit(20))
    alerts = []
    for news in macro_news:
        text_lower = news.get("text", "").lower()
        detected = [kw for kw in MACRO_KEYWORDS if re.search(r'\b' + re.escape(kw) + r'\b', text_lower)]
        alerts.append({
            "_id": str(news["_id"]), "text": news.get("text", ""),
            "date": news.get("date", ""), "keywords": detected,
            "sentiment": news.get("sentiment", ""), "source": news.get("source", "")
        })
    return {"count": tweets_collection.count_documents(combined), "alerts": alerts}


@app.get("/api/dashboard/trend")
def get_trend(period: str = Query("all"), start_date: str = Query(None), end_date: str = Query(None)):
    date_filter = build_date_filter(period, start_date, end_date)
    pipeline = []
    if date_filter:
        pipeline.append({"$match": date_filter})
    pipeline.extend([
        {"$group": {"_id": {"date": {"$substr": ["$date", 0, 10]}, "sentiment": "$sentiment"}, "count": {"$sum": 1}}},
        {"$sort": {"_id.date": 1}}
    ])
    return list(tweets_collection.aggregate(pipeline))


@app.get("/api/dashboard/sentiment-trend")
def get_sentiment_trend(period: str = Query("30d")):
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

    all_docs = list(tweets_collection.find({}, {"_id": 0, "date": 1, "sector": 1, "sentiment_score": 1}))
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
        return {"labels": [], "sectors": {}, "period": period}

    buckets = defaultdict(lambda: defaultdict(list))
    for doc in docs:
        sector = normalize_sector(doc.get("sector", "Other"))
        score = doc.get("sentiment_score", 0)
        if score is None:
            continue
        buckets[doc["_dt"].strftime(date_format)][sector].append(score)

    sorted_labels = sorted(buckets.keys())
    all_sectors = set()
    for bd in buckets.values():
        all_sectors.update(bd.keys())

    sector_data = {}
    for sector in sorted(all_sectors):
        sector_data[sector] = [
            round(sum(buckets[l].get(sector, [])) / len(buckets[l][sector]), 4) if buckets[l].get(sector) else None
            for l in sorted_labels
        ]

    return {"labels": sorted_labels, "sectors": sector_data, "period": period}


@app.get("/api/dashboard/news-by-sector")
def get_news_by_sector(sector: str = Query(""), period: str = Query("all"), sentiment: str = Query(None)):
    if not sector:
        return {"news": [], "count": 0}

    now = datetime.utcnow()
    start = None
    if period == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "7days":
        start = now - timedelta(days=7)
    elif period == "30days":
        start = now - timedelta(days=30)

    # Build query filter
    query_filter = {"sector": sector}
    if sentiment and sentiment in ["positive", "negative", "neutral"]:
        query_filter["sentiment"] = sentiment

    all_docs = list(tweets_collection.find(
        query_filter,
        {"_id": 0, "text": 1, "title": 1, "url": 1, "sentiment": 1,
         "sentiment_score": 1, "sector": 1, "date": 1, "source": 1}
    ).sort("date", -1))

    if start:
        filtered = []
        for doc in all_docs:
            raw_date = doc.get("date", "")
            if not raw_date:
                continue
            try:
                dt = datetime.strptime(raw_date[:19], "%Y-%m-%d %H:%M:%S")
            except:
                try:
                    dt = datetime.strptime(raw_date[:19], "%Y-%m-%dT%H:%M:%S")
                except:
                    continue
            if dt >= start:
                filtered.append(doc)
        docs = filtered[:100]
    else:
        docs = all_docs[:100]

    return {"news": docs, "count": len(docs)}


@app.get("/api/dashboard/weekly-sentiment")
def get_weekly_sentiment():
    col = db["weekly_sector_sentiment"]
    docs = list(col.find({}, {"_id": 0}).sort("week", 1))
    if not docs:
        return {"weeks": [], "sectors": [], "chart_data": [], "total_weeks": 0}

    monthly_data = {}
    for doc in docs:
        month = doc["week"][:7]
        sector = doc["sector"]
        key = (month, sector)
        if key not in monthly_data:
            monthly_data[key] = {"total_sentiment": 0, "total_count": 0}
        monthly_data[key]["total_sentiment"] += doc["avg_sentiment"] * doc["news_count"]
        monthly_data[key]["total_count"] += doc["news_count"]

    months_set = sorted(set(k[0] for k in monthly_data.keys()))
    chart_data = []
    for month in months_set:
        point = {"week": month}
        for sector in SECTOR_LABELS:
            key = (month, sector)
            if key in monthly_data and monthly_data[key]["total_count"] > 0:
                point[sector] = round(monthly_data[key]["total_sentiment"] / monthly_data[key]["total_count"], 4)
            else:
                point[sector] = 0
        chart_data.append(point)

    return {"chart_data": chart_data, "sectors": SECTOR_LABELS, "total_weeks": len(months_set)}


@app.get("/api/gnn/predict")
def gnn_predict():
    try:
        from gnn.predict import predict_next_week
        result = predict_next_week()
        if result is None:
            raise HTTPException(status_code=500, detail="Prediction failed.")
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health():
    return {"status": "API is running"}


@app.get("/api/debug")
def debug():
    try:
        collections = db.list_collection_names()
        info = {}
        for c in collections:
            info[c] = {"count": db[c].count_documents({})}
        return {"status": "connected", "database": "BOI", "collections": info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=True)