import hashlib
import re
from datetime import datetime, timedelta
from db.database import get_collection

# In-memory cache for current batch
_recent_hashes = set()
_recent_texts = []


def _normalize_for_hash(text):
    """Normalize text for hash comparison."""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _text_hash(text):
    """Create hash of normalized text."""
    normalized = _normalize_for_hash(text)
    return hashlib.md5(normalized.encode()).hexdigest()


def _jaccard_similarity(text1, text2):
    """Compute Jaccard similarity between two texts."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = words1 & words2
    union = words1 | words2
    return len(intersection) / len(union)


def is_duplicate(text):
    """
    Check if text is duplicate against:
    1. Current batch (in-memory)
    2. Last 1 day of news_processed
    """
    if not text or len(text.strip()) < 20:
        return True

    text_hash = _text_hash(text)

    # Check current batch
    if text_hash in _recent_hashes:
        return True

    # Check last 1 day in news_processed
    processed_col = get_collection("news_processed")
    cutoff = (datetime.utcnow() - timedelta(days=1)).strftime("%Y-%m-%d")

    # Level 1: Hash match
    if processed_col.find_one({"text_hash": text_hash, "date": {"$gte": cutoff}}):
        return True

    # Level 2: Jaccard similarity against last 1 day only
    recent_docs = list(processed_col.find(
        {"date": {"$gte": cutoff}},
        {"text": 1, "_id": 0}
    ))

    for doc in recent_docs:
        if _jaccard_similarity(text, doc.get("text", "")) > 0.7:
            return True

    # Check in-memory batch
    for recent_text in _recent_texts:
        if _jaccard_similarity(text, recent_text) > 0.7:
            return True

    # Not duplicate — add to cache
    _recent_hashes.add(text_hash)
    _recent_texts.append(text)
    return False


def get_text_hash(text):
    return _text_hash(text)


def clear_cache():
    global _recent_hashes, _recent_texts
    _recent_hashes = set()
    _recent_texts = []
