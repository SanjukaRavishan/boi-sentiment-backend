import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


def load_service(**keys):
    file = Path(__file__).resolve().parents[1] / "services/inference.py"
    spec = importlib.util.spec_from_file_location("inference", file)
    service = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, keys, clear=True), patch.dict(
        "sys.modules", {"db.database": Mock(), "requests": Mock(), "dotenv": Mock()}
    ):
        spec.loader.exec_module(service)
    service.requests.exceptions.RequestException = OSError
    service.time = Mock()
    service.load_json = Mock(return_value={})
    service.save_json = Mock()
    service.TWITTER_ACCOUNTS = ["NewsWireLK"]
    return service


class TwitterFetch(unittest.TestCase):
    def test_timeline_by_name_without_lookup_or_legacy_key(self):
        s = load_service(BLIPBIRD_API_KEY="new", TWITTERAPI_IO_KEY="old")
        s.load_json.return_value = {"NewsWireLK": "99"}
        response = s.requests.get.return_value
        response.status_code = 200
        response.json.return_value = {
            "data": {"tweets": [{"id": str(i), "text": "news"} for i in range(103, 98, -1)]},
            "has_next_page": True, "next_cursor": "more",
        }
        self.assertEqual(s.fetch_and_store_tweets(), 3)
        s.requests.get.assert_called_once_with(
            "https://api.blipbird.com/twitter/user/last_tweets",
            headers={"X-API-Key": "new"}, params={"userName": "NewsWireLK"},
            timeout=30, allow_redirects=False,
        )
        self.assertEqual(s.get_collection.return_value.insert_one.call_count, 3)
        s.save_json.assert_called_once_with(s.LAST_ID_FILE, {"NewsWireLK": "103"})

    def test_legacy_still_uses_cached_id(self):
        s = load_service(TWITTERAPI_IO_KEY="old", BLIPBIRD_API_KEY=" ")
        s.load_json.return_value = {"NewsWireLK": "123"}
        s.requests.get.return_value.status_code = 410
        self.assertEqual(s.fetch_tweets_for_account("NewsWireLK"), ([], None))
        args, kwargs = s.requests.get.call_args
        self.assertEqual(args[0], "https://api.twitterapi.io/twitter/user/last_tweets")
        self.assertEqual(kwargs["headers"], {"X-API-Key": "old"})
        self.assertEqual(kwargs["params"], {"userId": "123"})

    def test_provider_error_does_not_advance_checkpoint_or_switch_keys(self):
        s = load_service(BLIPBIRD_API_KEY="new", TWITTERAPI_IO_KEY="old")
        response = s.requests.get.return_value
        response.status_code = 200
        response.json.return_value = {"status": "error", "data": {"tweets": [{"id": "42"}]}}
        self.assertEqual(s.fetch_and_store_tweets(), 0)
        s.get_collection.return_value.insert_one.assert_not_called()
        s.save_json.assert_called_once_with(s.LAST_ID_FILE, {})
        s.requests.get.assert_called_once()

    def test_timeout_and_bad_payload_preserve_last_id(self):
        s = load_service(BLIPBIRD_API_KEY="new")
        s.load_json.return_value = {"NewsWireLK": "42"}
        bad = Mock(status_code=200)
        bad.json.return_value = {"data": {"tweets": [{}]}}
        s.requests.get.side_effect = [OSError(), bad]
        for _ in range(2):
            self.assertEqual(s.fetch_and_store_tweets(), 0)
            s.save_json.assert_called_with(s.LAST_ID_FILE, {"NewsWireLK": "42"})

    def test_no_key_skips_twitter(self):
        s = load_service()
        self.assertEqual(s.fetch_and_store_tweets(), 0)
        s.requests.get.assert_not_called()
