"""
RSS Feed Service — Fetches news from Sri Lanka RSS feeds.
FREE, unlimited, no API keys needed.
"""
import feedparser
from datetime import datetime
from db.database import get_collection

RSS_FEEDS = [
    {"name": "EconomyNext", "url": "https://economynext.com/feed/"},
    {"name": "BizEnglish", "url": "https://bizenglish.adaderana.lk/feed/"},
    {"name": "LankaBusinessOnline", "url": "https://www.lankabusinessonline.com/feed/"},
]

MAX_PER_FEED = 10  # Max articles per feed per fetch


def parse_rss_date(entry):
    """Convert RSS date to ISO format."""
    try:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            dt = datetime(*entry.published_parsed[:6])
            return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        if hasattr(entry, "published"):
            return entry.published
    except:
        pass
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.000Z")


def fetch_and_store_rss():
    """Fetch news from all RSS feeds."""
    print("\n" + "="*50)
    print("RSS FEED FETCH")
    print("="*50)

    raw_col = get_collection("news_stream")
    total_count = 0

    for feed_info in RSS_FEEDS:
        name = feed_info["name"]
        url = feed_info["url"]

        print(f"\n{name} ({url}):")

        try:
            feed = feedparser.parse(url)
        except Exception as e:
            print(f"    ❌ Failed to parse: {e}")
            continue

        if not feed.entries:
            print(f"    No articles found")
            continue

        print(f"    Found {len(feed.entries)} articles in feed")

        # Batch dedup: collect unique URLs in this batch
        seen_urls = set()
        stored = 0

        for entry in feed.entries[:MAX_PER_FEED]:
            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            summary = entry.get("summary", "").strip()
            date = parse_rss_date(entry)

            # Build news text: title + summary
            text = f"{title}. {summary}" if summary else title

            if not text or not link:
                continue

            # Layer 1: Skip if URL already in this batch
            if link in seen_urls:
                continue
            seen_urls.add(link)

            # Layer 2: Skip if URL already in MongoDB
            if raw_col.find_one({"url": link}):
                continue

            # Store article
            raw_col.insert_one({
                "date": date,
                "News": text,
                "title": title,
                "url": link,
                "source": f"rss:{name}",
                "processed": False
            })

            display = title[:80] + "..." if len(title) > 80 else title
            print(f"    + {display}")
            stored += 1

        total_count += stored
        print(f"    ✓ {stored} new articles stored")

    print(f"\nTotal RSS: {total_count}")
    return total_count
