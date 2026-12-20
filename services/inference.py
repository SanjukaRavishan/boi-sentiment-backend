import os
import json
import requests
import time
from datetime import datetime
from dotenv import load_dotenv
from db.database import get_collection

load_dotenv()

# Set BLIPBIRD_API_KEY to opt into paid timeline reads by handle.
BLIPBIRD_KEY = os.getenv("BLIPBIRD_API_KEY", "").strip()
API_KEY = BLIPBIRD_KEY or os.getenv("TWITTERAPI_IO_KEY")
PROVIDER = "api.blipbird.com" if BLIPBIRD_KEY else "api.twitterapi.io"
BASE_URL = f"https://{PROVIDER}/twitter"

TWITTER_ACCOUNTS = ["Economynext", "MarketNewsLK", "NewsWireLK"]

TWEET_FETCH_LIMIT = 3
LAST_ID_FILE = "last_tweet_ids.json"
USER_ID_CACHE_FILE = "twitter_user_ids.json"


def load_json(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def parse_twitter_date(date_str):
    """Convert Twitter date to ISO format."""
    try:
        dt = datetime.strptime(date_str, "%a %b %d %H:%M:%S %z %Y")
        return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    except:
        return date_str


def api_request_with_retry(url, headers, params, max_retries=3):
    """Make API request with retry on rate limit."""
    for attempt in range(max_retries):
        if attempt > 0:
            print(f"    Retrying... (attempt {attempt + 1})")
        time.sleep(6)
        resp = requests.get(url, headers=headers, params=params, timeout=30, allow_redirects=False)
        if resp.status_code == 429:
            print(f"    ⚠️ Rate limited - waiting 10 seconds...")
            time.sleep(10)
            continue
        return resp
    return resp


def get_user_id(username):
    """Get Twitter user ID (cached)."""
    cache = load_json(USER_ID_CACHE_FILE)
    if username in cache:
        return cache[username]

    print(f"    Looking up user ID...")
    headers = {"X-API-Key": API_KEY}
    resp = api_request_with_retry(f"{BASE_URL}/user/info", headers, {"userName": username})

    if resp.status_code != 200:
        print(f"     Twitter lookup : {resp.status_code}")
        return None

    user_id = resp.json().get("data", {}).get("id")
    if user_id:
        cache[username] = user_id
        save_json(USER_ID_CACHE_FILE, cache)
        print(f"    ✓ Cached user ID: {user_id}")
    return user_id


def fetch_tweets_for_account(username, last_id=None):
    """Fetch tweets for one account."""
    if BLIPBIRD_KEY:
        # One timeline page per account, without a separate paid user lookup.
        params = {"userName": username}
    else:
        user_id = get_user_id(username)
        if not user_id:
            return [], None
        params = {"userId": user_id}

    print(f"    Fetching tweets...")
    headers = {"X-API-Key": API_KEY}
    resp = api_request_with_retry(f"{BASE_URL}/user/last_tweets", headers, params)

    if resp.status_code != 200:
        print(f"    twitter Fetched : {resp.status_code}")
        return [], None

    payload = resp.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        raise ValueError("Invalid timeline response")
    tweets = payload["data"].get("tweets")
    if payload.get("status") == "error" or not isinstance(tweets, list):
        print(f"    Timeline unavailable for @{username} on {PROVIDER}")
        return [], None
    if not all(isinstance(t, dict) and str(t.get("id")).isdigit() for t in tweets):
        raise ValueError("Invalid tweet ID")
    print(f"    API returned {len(tweets)} total tweets")

    if last_id:
        original_count = len(tweets)
        tweets = [
            t for t in tweets
            if int(t["id"]) > int(last_id)
        ]
        print(f"    After filtering: {len(tweets)} new (was {original_count})")

    tweets = tweets[:TWEET_FETCH_LIMIT]
    newest_id = tweets[0]["id"] if tweets else None
    return tweets, newest_id


def fetch_and_store_tweets():
    """Fetch tweets from all accounts using the selected provider."""
    print("\n" + "="*50)
    print(f"TWITTER FETCH (via {PROVIDER})")
    print("="*50)

    if not API_KEY:
        print("⚠️ Neither BLIPBIRD_API_KEY nor TWITTERAPI_IO_KEY set - skipping")
        return 0

    print(f"Max {TWEET_FETCH_LIMIT} tweets per account\n")

    raw_col = get_collection("news_stream")
    last_ids = load_json(LAST_ID_FILE)
    total_count = 0

    for i, username in enumerate(TWITTER_ACCOUNTS):
        print(f"@{username} ({i+1}/{len(TWITTER_ACCOUNTS)}):")

        last_id = last_ids.get(username)
        if last_id:
            print(f"    Last ID: {last_id}")

        try:
            tweets, newest_id = fetch_tweets_for_account(username, last_id)
        except (requests.exceptions.RequestException, ValueError):
            print(f"    Could not read @{username} on {PROVIDER}")
            continue

        if not tweets:
            print(f"    No new tweets")
            continue

        if newest_id:
            last_ids[username] = str(newest_id)

        for t in tweets:
            text = t.get("text", "")
            tweet_id = str(t.get("id", ""))
            raw_date = t.get("createdAt", "")
            formatted_date = parse_twitter_date(raw_date)
            tweet_url = t.get("url", "")

            display = text[:80] + "..." if len(text) > 80 else text
            print(f"    + {display}")

            raw_col.insert_one({
                "date": formatted_date,
                "News": text,
                "title": text,
                "url": tweet_url,
                "source": f"twitter:@{username}",
                "tweet_id": tweet_id,
                "processed": False
            })

        total_count += len(tweets)
        print(f"    ✓ {len(tweets)} tweets stored")

    save_json(LAST_ID_FILE, last_ids)
    print(f"\nTotal Twitter: {total_count}")
    return total_count
