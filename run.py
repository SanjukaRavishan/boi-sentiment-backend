from transformers import AutoTokenizer, AutoModelForSequenceClassification

from services.inference import fetch_and_store_tweets
from services.newsapi_service import fetch_and_store_news
from services.rss_service import fetch_and_store_rss
from pipeline.run_pipeline import run_pipeline

# Load models once
print("Loading models...")
label_map = ["negative", "neutral", "positive"]

sent_tokenizer = AutoTokenizer.from_pretrained("models/finbert_model")
sent_model = AutoModelForSequenceClassification.from_pretrained("models/finbert_model")
sent_model.eval()

sector_tokenizer = AutoTokenizer.from_pretrained("models/sector_model")
sector_model = AutoModelForSequenceClassification.from_pretrained("models/sector_model")
sector_model.eval()
print("Models loaded ✓\n")


def main():
    # Step 1: Fetch from Twitter
    try:
        tweet_count = fetch_and_store_tweets()
    except Exception as e:
        tweet_count = 0
        print(f"Twitter error: {e}")

    # Step 2: Fetch from NewsAPI
    try:
        news_count = fetch_and_store_news()
    except Exception as e:
        news_count = 0
        print(f"NewsAPI error: {e}")

    # Step 3: Fetch from RSS Feeds
    try:
        rss_count = fetch_and_store_rss()
    except Exception as e:
        rss_count = 0
        print(f"RSS error: {e}")

    total = tweet_count + news_count + rss_count
    print("\n" + "="*50)
    print(f"TOTAL FETCHED: {total} (Twitter:{tweet_count} NewsAPI:{news_count} RSS:{rss_count})")
    print("="*50)

    # Step 4: ALWAYS run pipeline
    print("\nRunning analysis pipeline...")
    run_pipeline(
        tokenizer_sent=sent_tokenizer,
        model_sent=sent_model,
        label_map=label_map,
        tokenizer_sec=sector_tokenizer,
        model_sec=sector_model
    )

    print("\n✓ Pipeline finished")


if __name__ == "__main__":
    main()
