"""Offline unit tests for extracting inline/option images from chat replies.

Run: py -3 tests/test_chat_media_output.py
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = tempfile.TemporaryDirectory(prefix="muse-chat-media-test-")
os.environ.update(MUSE2API_HOME=HOME.name, MUSE2API_PROFILE_ROOT=HOME.name,
                  MUSE2API_KEY="media-test-key", MUSE2API_AUTO_UPDATE="0")
import app  # noqa: E402
import engine as engine_module  # noqa: E402
from store import Store  # noqa: E402


class FakePage:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def js(self, script, **kwargs):
        self.calls.append(script)
        if not self._responses:
            return None
        val = self._responses.pop(0)
        return val if isinstance(val, str) else json.dumps(val)


class ChatMediaCollectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = app.CFG
        self.eng = engine_module.MuseEngine(self.cfg)

    def test_no_new_images_returns_immediately_without_sleep(self):
        self.eng.page = FakePage([
            {"ready": [], "loading": 0},
            {"ready": [], "loading": 0},
            {"imgs": [], "bgs": [], "canvases": [], "videos": [], "iframes": [], "bigSvgs": 0, "shadowHosts": 0, "attTids": []},
        ])
        slept = []
        dump_path = os.path.join(self.cfg.data_dir, "debug-chat-media.json")
        if os.path.exists(dump_path):
            os.remove(dump_path)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MUSE2API_DEBUG_CHAT_MEDIA", None)
            out = self.eng._collect_chat_images(
                {"https://old/1.png"}, _now=lambda: 0.0, _sleep=slept.append)
        self.assertEqual(out, [])
        self.assertEqual(slept, [])
        self.assertIn("https://old/1.png", self.eng.page.calls[0])
        self.assertFalse(os.path.exists(dump_path))

        with patch.dict(os.environ, {"MUSE2API_DEBUG_CHAT_MEDIA": "1"}):
            out = self.eng._collect_chat_images(
                {"https://old/1.png"}, _now=lambda: 0.0, _sleep=slept.append)
        self.assertEqual(out, [])
        self.assertTrue(os.path.isfile(dump_path))
        with open(dump_path, encoding="utf-8") as f:
            dumped = json.load(f)
        self.assertEqual(dumped["reason"], "no-new-img")
        self.assertEqual(dumped["saved_count"], 0)

    def test_waits_for_loading_cards_and_saves_distinct_images(self):
        t = [0.0]
        def fake_now():
            return t[0]
        def fake_sleep(dt):
            t[0] += dt

        self.eng.page = FakePage([
            {"ready": [{"src": "blob:1", "w": 512, "h": 512, "alt": "shiba 1"}], "loading": 3},
            {"ready": [
                {"src": "blob:1", "w": 512, "h": 512, "alt": "shiba 1"},
                {"src": "blob:2", "w": 512, "h": 512, "alt": "shiba 2"},
                {"src": "blob:dup", "w": 512, "h": 512, "alt": "dup"},
                {"src": "blob:ref", "w": 512, "h": 512, "alt": "ref"},
                {"src": "blob:fail", "w": 512, "h": 512, "alt": "fail"},
                {"src": "blob:vid", "w": 512, "h": 512, "alt": "vid"},
            ], "loading": 0},
            {"ready": [
                {"src": "blob:1", "w": 512, "h": 512, "alt": "shiba 1"},
                {"src": "blob:2", "w": 512, "h": 512, "alt": "shiba 2"},
                {"src": "blob:dup", "w": 512, "h": 512, "alt": "dup"},
                {"src": "blob:ref", "w": 512, "h": 512, "alt": "ref"},
                {"src": "blob:fail", "w": 512, "h": 512, "alt": "fail"},
                {"src": "blob:vid", "w": 512, "h": 512, "alt": "vid"},
            ], "loading": 0},
            {"ready": [
                {"src": "blob:1", "w": 512, "h": 512, "alt": "shiba 1"},
                {"src": "blob:2", "w": 512, "h": 512, "alt": "shiba 2"},
                {"src": "blob:dup", "w": 512, "h": 512, "alt": "dup"},
                {"src": "blob:ref", "w": 512, "h": 512, "alt": "ref"},
                {"src": "blob:fail", "w": 512, "h": 512, "alt": "fail"},
                {"src": "blob:vid", "w": 512, "h": 512, "alt": "vid"},
            ], "loading": 0},
        ])
        ref_bytes = b"reference-image"
        ref_hash = hashlib.sha256(ref_bytes).hexdigest()
        payloads = {
            "blob:1": (b"shiba-one", "image/webp", "blob:1"),
            "blob:2": (b"shiba-two", "image/png", "blob:2"),
            "blob:dup": (b"shiba-one", "image/webp", "blob:dup"),
            "blob:ref": (ref_bytes, "image/png", "blob:ref"),
            "blob:vid": (b"video-bytes", "video/mp4", "blob:vid"),
        }

        def fake_extract(src, expect="image", retries=4):
            if src == "blob:fail":
                raise RuntimeError("boom")
            return payloads[src]

        with patch.object(self.eng, "extract_bytes", side_effect=fake_extract):
            saved = self.eng._collect_chat_images(
                set(), upload_hashes={ref_hash}, wait_s=5.0,
                _now=fake_now, _sleep=fake_sleep)

        self.assertEqual(len(saved), 2)
        self.assertEqual([x["ext"] for x in saved], [".webp", ".png"])
        self.assertEqual([x["alt"] for x in saved], ["shiba 1", "shiba 2"])
        for item in saved:
            self.assertTrue(os.path.isfile(item["path"]))
            self.assertEqual(item["kind"], "image")

    def test_chat_stream_turn_collects_media_only_when_callback_given(self):
        fake_samples = [
            {"cnt": 0, "total": 0, "all_total": 0, "user_cnt": 0,
             "txt": "", "stop": False, "after_last_user": None},
            {"cnt": 1, "total": 1, "all_total": 2, "user_cnt": 1,
             "txt": "生成好了，你看一下这几只柴犬。", "stop": False, "after_last_user": True},
        ]
        idx = [0]
        def fake_poll():
            i = min(idx[0], len(fake_samples) - 1)
            idx[0] += 1
            return dict(fake_samples[i])

        fake_media = [{"filename": "abc.webp", "kind": "image", "alt": ""}]
        got_media = []
        with patch.object(self.eng, "_stable_chat_baseline", return_value={
                "cnt": 0, "txt": "", "user_cnt": 0, "baseline_wait_s": 0.0}), \
             patch.object(self.eng, "_chat_image_sources", return_value={"old"}) as srcs, \
             patch.object(self.eng, "_send"), \
             patch.object(self.eng, "_poll_chat_full", side_effect=fake_poll), \
             patch.object(self.eng, "_collect_chat_images", return_value=fake_media) as collect:
            out = "".join(self.eng._chat_stream_turn(
                "生成柴犬", 10, None, on_media=got_media.extend,
                upload_hashes={"h1"}, _now=lambda: 0.0, _sleep=lambda _: None))
        self.assertEqual(out, "生成好了，你看一下这几只柴犬。")
        srcs.assert_called_once()
        collect.assert_called_once_with({"old"}, upload_hashes={"h1"})
        self.assertEqual(got_media, fake_media)

        # Without on_media, baseline image scan and collection are skipped entirely.
        idx[0] = 0
        with patch.object(self.eng, "_stable_chat_baseline", return_value={
                "cnt": 0, "txt": "", "user_cnt": 0, "baseline_wait_s": 0.0}), \
             patch.object(self.eng, "_chat_image_sources") as srcs, \
             patch.object(self.eng, "_send"), \
             patch.object(self.eng, "_poll_chat_full", side_effect=fake_poll), \
             patch.object(self.eng, "_collect_chat_images") as collect:
            out = "".join(self.eng._chat_stream_turn(
                "你好", 10, None, _now=lambda: 0.0, _sleep=lambda _: None))
        self.assertEqual(out, "生成好了，你看一下这几只柴犬。")
        srcs.assert_not_called()
        collect.assert_not_called()


class ChatMediaFormattingAndStreamTests(unittest.TestCase):
    def test_format_markdown_respects_public_base_and_cleans_alt(self):
        with patch.object(app.CFG, "public_base", "http://10.10.10.19:18610/"):
            md = app._format_chat_media_markdown([
                {"filename": "a.webp", "alt": "  柴犬 [1]\n候选 "},
                {"filename": "b.webp", "alt": "x" * 60},
                {"filename": "c.webp", "alt": ""},
            ])
        self.assertEqual(
            md,
            "\n\n![柴犬 1 候选](http://10.10.10.19:18610/v1/media/a.webp)\n"
            "![选项 2](http://10.10.10.19:18610/v1/media/b.webp)\n"
            "![选项 3](http://10.10.10.19:18610/v1/media/c.webp)",
        )
        with patch.object(app.CFG, "public_base", ""):
            self.assertEqual(
                app._format_chat_media_markdown([{"filename": "only.png", "alt": ""}]),
                "\n\n![图片](/v1/media/only.png)",
            )

    def test_safe_chat_stream_appends_media_markdown(self):
        store = Store(app.CFG)
        store.accounts = []
        store.tasks = {}
        account = store.add_account({"hatch_sess": "fixture"}, "fixture")
        pool = app.AccountPoolManager(store)
        lock = app.ConcurrencyLock(1)

        def fake_chat_stream(*args, on_media=None, **kwargs):
            yield "生成好了，请审核。"
            if on_media is not None:
                on_media([
                    {"filename": "s1.webp", "kind": "image", "alt": ""},
                    {"filename": "s2.webp", "kind": "image", "alt": ""},
                ])

        with patch.object(app, "store", store), \
             patch.object(app, "ACCOUNT_POOL", pool), \
             patch.object(app, "GEN_LOCK", lock), \
             patch.object(app, "_renew_and_persist", return_value=None), \
             patch.object(app, "_sync_cookies"), \
             patch.object(app.CFG, "public_base", "http://10.10.10.19:18610"), \
             patch.object(app.engine, "start"), \
             patch.object(app.engine, "close_current_page"), \
             patch.object(app.engine, "chat_stream", side_effect=fake_chat_stream):
            out = "".join(app.safe_chat_stream(
                account["cookies"], "生成柴犬", None, 5, account["id"]))

        self.assertEqual(
            out,
            "生成好了，请审核。\n\n"
            "![选项 1](http://10.10.10.19:18610/v1/media/s1.webp)\n"
            "![选项 2](http://10.10.10.19:18610/v1/media/s2.webp)",
        )

    def test_request_base_url_and_context_fallback(self):
        class FakeURL:
            scheme = "http"
            netloc = "10.10.10.19:18610"

        class FakeReq:
            def __init__(self, headers):
                self.headers = headers
                self.url = FakeURL()

        with patch.object(app.CFG, "public_base", ""):
            self.assertEqual(
                app._request_base_url(FakeReq({"host": "10.10.10.19:18610"})),
                "http://10.10.10.19:18610",
            )
            self.assertEqual(
                app._request_base_url(FakeReq({
                    "x-forwarded-proto": "https, http",
                    "x-forwarded-host": "muse.example.com, internal",
                    "host": "127.0.0.1:18610",
                })),
                "https://muse.example.com",
            )
        with patch.object(app.CFG, "public_base", "https://configured.example.com/"):
            self.assertEqual(
                app._request_base_url(FakeReq({"host": "10.10.10.19:18610"})),
                "https://configured.example.com",
            )

        store = Store(app.CFG)
        store.accounts = []
        store.tasks = {}
        account = store.add_account({"hatch_sess": "fixture"}, "fixture")
        pool = app.AccountPoolManager(store)
        lock = app.ConcurrencyLock(1)

        def fake_chat_stream(*args, on_media=None, **kwargs):
            yield "ok"
            if on_media is not None:
                on_media([{"filename": "ctx.webp", "kind": "image", "alt": ""}])

        with patch.object(app, "store", store), \
             patch.object(app, "ACCOUNT_POOL", pool), \
             patch.object(app, "GEN_LOCK", lock), \
             patch.object(app, "_renew_and_persist", return_value=None), \
             patch.object(app, "_sync_cookies"), \
             patch.object(app.CFG, "public_base", ""), \
             patch.object(app.engine, "start"), \
             patch.object(app.engine, "close_current_page"), \
             patch.object(app.engine, "chat_stream", side_effect=fake_chat_stream), \
             app._with_request_base("http://10.10.10.19:18610"):
            out = "".join(app.safe_chat_stream(
                account["cookies"], "生成柴犬", None, 5, account["id"]))

        self.assertEqual(out, "ok\n\n![图片](http://10.10.10.19:18610/v1/media/ctx.webp)")

    def test_get_media_sets_webp_content_type(self):
        os.makedirs(app.CFG.media_dir, exist_ok=True)
        path = os.path.join(app.CFG.media_dir, "sample.webp")
        with open(path, "wb") as f:
            f.write(b"RIFF\x00\x00\x00\x00WEBP")
        resp = app.get_media("sample.webp")
        self.assertEqual(resp.media_type, "image/webp")


if __name__ == "__main__":
    unittest.main(verbosity=2)
