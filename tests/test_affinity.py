"""会话亲和 affinity.py 单元测试（不连 muse.ai）。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (SessionStore, build_handoff, incremental_messages,
                      resolve_session_key, truncate_transcript, valid_thread_path)


class ResolveKeyTest(unittest.TestCase):
    def test_explicit_body_key_wins_alone(self):
        # body 显式 session_key/session_id 单独优先，不与 header 组合
        key = resolve_session_key({"X-Session-Id": "head-1"},
                                  {"session_key": "body-1", "user": "u1"})
        self.assertEqual(key, "body-1")
        key = resolve_session_key({"X-Session-Id": "head-1"},
                                  {"session_id": "body-2",
                                   "prompt_cache_key": "p1"})
        self.assertEqual(key, "body-2")

    def test_body_priority(self):
        self.assertEqual(resolve_session_key({}, {"user": "u", "session_id": "s"}), "s")
        self.assertEqual(resolve_session_key({}, {"user": "u", "prompt_cache_key": "p"}), "p")
        self.assertEqual(resolve_session_key(None, {"user": "u"}), "u")

    def test_object_body_and_invalid(self):
        class Req:
            session_key = "obj-1"
        self.assertEqual(resolve_session_key({}, Req()), "obj-1")
        self.assertIsNone(resolve_session_key({"x-session-id": "  "}, {}))
        self.assertIsNone(resolve_session_key({}, {"user": "bad\x01key"}))
        self.assertIsNone(resolve_session_key(None, None))


class IncrementalTest(unittest.TestCase):
    def test_prefix_delta(self):
        state = {"chat_history": [
            {"role": "system", "content": "设定"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，有什么可以帮你"},
        ]}
        msgs = state["chat_history"] + [{"role": "user", "content": "继续"}]
        delta, is_prefix = incremental_messages(state, msgs)
        self.assertTrue(is_prefix)
        self.assertEqual(delta, [{"role": "user", "content": "继续"}])

    def test_assistant_replay_tolerated(self):
        state = {"chat_history": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "完整回复内容在这里"},
        ]}
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "完整回复内容"},
                {"role": "user", "content": "next"}]
        delta, is_prefix = incremental_messages(state, msgs)
        self.assertTrue(is_prefix)
        self.assertEqual(len(delta), 1)

    def test_mismatch_full(self):
        state = {"chat_history": [{"role": "user", "content": "旧"}]}
        msgs = [{"role": "user", "content": "新"}]
        delta, is_prefix = incremental_messages(state, msgs)
        self.assertFalse(is_prefix)
        self.assertEqual(delta, msgs)


class HandoffTest(unittest.TestCase):
    def test_truncation_keeps_head_and_tail(self):
        entries = [{"role": "system", "kind": "chat", "content": "开头设定" + "设" * 500}]
        entries += [{"role": "user", "kind": "chat", "content": f"中间{i}" + "中" * 500}
                    for i in range(10)]
        entries.append({"role": "user", "kind": "chat", "content": "最近一条" + "近" * 500})
        text = truncate_transcript(entries, 2000)
        self.assertLessEqual(len(text), 2100)
        self.assertIn("开头设定", text)
        self.assertIn("最近一条", text)
        self.assertIn("已省略", text)

    def test_handoff_contains_current(self):
        state = {"transcript": [{"role": "user", "kind": "video", "content": "第一镜",
                                 "assets": [{"filename": "a.mp4", "url": "/v1/media/a.mp4"}]}]}
        text = build_handoff(state, "生成第二镜", reason="额度迁移", limit=5000)
        self.assertIn("第一镜", text)
        self.assertIn("a.mp4", text)
        self.assertIn("生成第二镜", text)
        self.assertIn("不要重新生成历史内容", text)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "sessions.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_persistence_and_record_chat(self):
        store = SessionStore(self.path, max_turns=2)
        msgs = [{"role": "user", "content": "你好"}]
        store.record_chat("toonflow-main", msgs, "你好！", "acc1",
                          "/thread/abc123", new_thread=True)
        # 新实例从盘恢复
        store2 = SessionStore(self.path, max_turns=2)
        state = store2.get("toonflow-main")
        self.assertEqual(state["account_id"], "acc1")
        self.assertEqual(state["thread_path"], "/thread/abc123")
        self.assertEqual(state["turns"], 1)
        self.assertEqual(len(state["transcript"]), 2)
        # 第二轮增量只追加新消息
        msgs2 = msgs + [{"role": "assistant", "content": "你好！"},
                        {"role": "user", "content": "继续"}]
        store2.record_chat("toonflow-main", msgs2, "好的", "acc1", "/thread/abc123")
        state = store2.get("toonflow-main")
        self.assertEqual(len(state["transcript"]), 4)
        self.assertTrue(store2.needs_rotation(state))

    def test_record_media_and_migration(self):
        store = SessionStore(self.path)
        store.record_media("s1", "video", "第一镜提示词",
                           {"filename": "v1.mp4", "url": "/v1/media/v1.mp4"},
                           "acc1", "/thread/t1", new_thread=True)
        state = store.apply_migration("s1", "acc2", "/thread/t2")
        self.assertEqual(state["account_id"], "acc2")
        self.assertEqual(state["thread_path"], "/thread/t2")
        self.assertEqual(state["migrations"], 1)
        self.assertEqual(state["thread_turns"], 0)
        # transcript 保留，迁移后交接包能带上
        text = build_handoff(store.get("s1"), "第二镜", limit=5000)
        self.assertIn("第一镜提示词", text)

    def test_thread_path_validation(self):
        self.assertEqual(valid_thread_path("/thread/abc-123_X"), "/thread/abc-123_X")
        self.assertIsNone(valid_thread_path("/thread/new"))
        self.assertIsNone(valid_thread_path("https://evil.example/thread/abc"))
        self.assertIsNone(valid_thread_path(None))


if __name__ == "__main__":
    unittest.main()
