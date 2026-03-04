import os
import json
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv
from db.database import get_collection

load_dotenv()

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSAPI_URL = "https://newsapi.org/v2/everything"
USAGE_FILE = "newsapi_usage.json"

# Simplified queries
QUERIES = [
    '"Sri Lanka" economy',
    '"Sri Lanka" tourism',
    '"Sri Lanka" investment',
    '"Sri Lanka" export',
]

SRI_LANKA_KEYWORDS = [
    "sri lanka", "colombo", "sltda", "boi", "cbsl", 
    "ceylon", "rupee", "lkr", "rajapaksa", "wickremesinghe"
]


def is_relevant(text):
    text_lower = text.lower()
    return any(kw in text_lower for kw in SRI_LANKA_KEYWORDS)


def get_usage():
    if os.path.exists(USAGE_FILE):
        with open(USAGE_FILE, "r") as f:
            data = json.load(f)
            if data.get("date") == datetime.utcnow().strftime("%Y-%m-%d"):
                return data
    return {"date": datetime.utcnow().strftime("%Y-%m-%d"), "count": 0}


def save_usage(usage):
    with open(USAGE_FILE, "w") as f:
        json.dump(usage, f)


def fetch_and_store_news():
    """Fetch news from NewsAPI."""
    if not NEWSAPI_KEY:
        print("❌ NewsAPI key not set")
        return 0
    
    usage = get_usage()
    
    print("\n" + "="*50)
    print(f"NEWSAPI FETCH (used {usage['count']}/100 today)")
    print("="*50)
    
    if usage["count"] >= 95:
        print("⚠️ Daily limit reached. Skipping.")
        return 0
    
    raw_col = get_collection("news_stream")
    total = 0
    from_date = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
    
    for query in QUERIES:
        if usage["count"] >= 95:
            break
        
        print(f"\nQuery: {query}")
        
        params = {
            "q": query,
            "from": from_date,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 10,
            "apiKey": NEWSAPI_KEY
        }
        
        resp = requests.get(NEWSAPI_URL, params=params)
        usage["count"] += 1
        save_usage(usage)
        
        if resp.status_code == 429:
            print("    ⚠️ Rate limited")
            break
        
        if resp.status_code != 200:
            print(f"    ❌ Failed: {resp.status_code}")
            continue
        
        articles = resp.json().get("articles", [])
        stored = 0
        
        for art in articles:
            title = art.get("title", "") or ""
            desc = art.get("description", "") or ""
            url = art.get("url", "")
            text = f"{title}. {desc}".strip()
            
            if not text or "[removed]" in text.lower():
                continue
            
            if not is_relevant(text):
                continue
            
            # Check duplicate by URL
            if url and raw_col.find_one({"url": url}):
                continue
            
            raw_col.insert_one({
                "date": art.get("publishedAt", ""),
                "News": text,
                "source": f"newsapi:{art.get('source', {}).get('name', 'unknown')}",
                "url": url,
                "processed": False
            })
            stored += 1
        
        print(f"    ✓ Stored {stored} articles")
        total += stored
    
    print(f"\nTotal NewsAPI: {total} new articles")
    print(f"API usage today: {usage['count']}/100")
    return total
