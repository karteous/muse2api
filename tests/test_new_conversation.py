"""Toonflow 新建会话开新 Muse 旁聊：session key 组合 + 历史兜底判定。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (SessionStore, is_new_host_conversation,
                      normalize_session_key, resolve_session_key)


class ResolveCombineTest(unittest.TestCase):
    def test_header_namespace_plus_prompt_cache_key(self):
        key = resolve_session_key({"X-Session-Id": "toonflow-main"},
                                  {"prompt_cache_key": "conv-1"})
        self.assertEqual(key, "toonflow-main#conv-1")
        other = resolve_session_key({"X-Session-Id": "toonflow-main"},
                                    {"prompt_cache_key": "conv-2"})
        self.assertNotEqual(key, other)

    def test_header_namespace_plus_user(self):
        self.assertEqual(
            resolve_session_key({"x-session-key": "ns"}, {"user": "u-9"}),
            "ns#u-9")

    def test_prompt_cache_key_preferred_over_user(self):
        self.assertEqual(
            resolve_session_key({"X-Session-Id": "ns"},
                                {"user": "u", "prompt_cache_key": "p"}),
            "ns#p")

    def test_header_only_unchanged_media_path(self):
        # 媒体供应商只发 header、无 body 标识：key 不变
        self.assertEqual(
            resolve_session_key({"X-Session-Id": "toonflow-main"}, {}),
            "toonflow-main")
        self.assertEqual(
            resolve_session_key({"X-Session-Id": "toonflow-main"}, None),
            "toonflow-main")

    def test_same_header_and_body_not_combined(self):
        self.assertEqual(
            resolve_session_key({"X-Session-Id": "same"},
                                {"prompt_cache_key": "same"}),
            "same")

    def test_long_body_hashed_within_limit(self):
        long_a = "a" * 250
        long_b = "b" * 250
        ka = resolve_session_key({"X-Session-Id": "toonflow-main"},
                                 {"prompt_cache_key": long_a})
        kb = resolve_session_key({"X-Session-Id": "toonflow-main"},
                                 {"prompt_cache_key": long_b})
        self.assertLessEqual(len(ka), 256)
        self.assertEqual(normalize_session_key(ka), ka)
        self.assertNotEqual(ka, kb)  # 哈希保留区分度
        self.assertTrue(ka.startswith("toonflow-main#"))

    def test_long_header_and_body_within_limit(self):
        key = resolve_session_key({"X-Session-Id": "n" * 240},
                                  {"prompt_cache_key": "c" * 240})
        self.assertLessEqual(len(key), 256)
        self.assertEqual(normalize_session_key(key), key)


def _state(**over):
    state = {
        "account_id": "acc-1",
        "thread_path": "/thread/abc123",
        "transcript": [
            {"role": "user", "kind": "chat", "content": "旧问题"},
            {"role": "assistant", "kind": "chat", "content": "旧回复"},
        ],
        "chat_history": [
            {"role": "system", "content": "设定"},
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回复"},
        ],
        "tools_signature": "sig-old",
        "turns": 3, "thread_turns": 3, "thread_chars": 999,
    }
    state.update(over)
    return state


class NewHostConversationTest(unittest.TestCase):
    def test_first_user_only_is_new_conversation(self):
        msgs = [{"role": "system", "content": "设定v2"},
                {"role": "user", "content": "新会话第一句"}]
        self.assertTrue(is_new_host_conversation(_state(), msgs))

    def test_with_assistant_history_not_new(self):
        msgs = [{"role": "system", "content": "设定"},
                {"role": "user", "content": "旧问题"},
                {"role": "assistant", "content": "旧回复"},
                {"role": "user", "content": "继续"}]
        self.assertFalse(is_new_host_conversation(_state(), msgs))

    def test_with_tool_history_not_new(self):
        msgs = [{"role": "user", "content": "问题"},
                {"role": "tool", "content": "结果"}]
        self.assertFalse(is_new_host_conversation(_state(), msgs))

    def test_multiple_user_only_not_new(self):
        msgs = [{"role": "user", "content": "一"},
                {"role": "user", "content": "二"}]
        self.assertFalse(is_new_host_conversation(_state(), msgs))

    def test_stored_without_assistant_reply_not_new(self):
        state = _state(
            transcript=[{"role": "user", "kind": "chat", "content": "旧问题"}],
            chat_history=[{"role": "user", "content": "旧问题"}])
        msgs = [{"role": "user", "content": "重试首句"}]
        self.assertFalse(is_new_host_conversation(state, msgs))

    def test_no_state_or_no_thread_not_new(self):
        msgs = [{"role": "user", "content": "你好"}]
        self.assertFalse(is_new_host_conversation(None, msgs))
        self.assertFalse(is_new_host_conversation({}, msgs))
        self.assertFalse(is_new_host_conversation(
            _state(thread_path=None, transcript=[]), msgs))

    def test_transcript_only_assistant_counts(self):
        state = _state(thread_path=None, chat_history=[])
        msgs = [{"role": "user", "content": "新首句"}]
        self.assertTrue(is_new_host_conversation(state, msgs))


class ResetConversationTest(unittest.TestCase):
    def test_reset_keeps_account_clears_conversation(self):
        with tempfile.TemporaryDirectory() as d:
            store = SessionStore(os.path.join(d, "sessions.json"))
            msgs = [{"role": "system", "content": "设定"},
                    {"role": "user", "content": "旧问题"}]
            store.record_chat("toonflow-main", msgs, "旧回复", "acc-1",
                              "/thread/old123", new_thread=True,
                              sent_entries=msgs, tools_signature="sig-old")
            state = store.reset_conversation("toonflow-main")
            self.assertEqual(state["account_id"], "acc-1")
            self.assertIsNone(state["thread_path"])
            self.assertEqual(state["transcript"], [])
            self.assertEqual(state["chat_history"], [])
            self.assertIsNone(state["tools_signature"])
            self.assertEqual(state["turns"], 0)
            self.assertEqual(state["thread_turns"], 0)
            self.assertEqual(state["thread_chars"], 0)
            # 落盘一致
            self.assertEqual(store.get("toonflow-main")["transcript"], [])

    def test_record_after_reset_only_new_conversation(self):
        with tempfile.TemporaryDirectory() as d:
            store = SessionStore(os.path.join(d, "sessions.json"))
            old = [{"role": "user", "content": "旧问题"}]
            store.record_chat("k", old, "旧回复", "acc-1", "/thread/old123",
                              new_thread=True, sent_entries=old,
                              tools_signature="sig-old")
            store.reset_conversation("k")
            new = [{"role": "system", "content": "设定"},
                   {"role": "user", "content": "新首句"}]
            state = store.record_chat("k", new, "新回复", "acc-1",
                                      "/thread/new456", new_thread=True,
                                      sent_entries=new,
                                      tools_signature="sig-new")
            contents = [e["content"] for e in state["transcript"]]
            self.assertNotIn("旧问题", contents)
            self.assertNotIn("旧回复", contents)
            self.assertIn("新首句", contents)
            self.assertIn("新回复", contents)
            self.assertEqual(state["thread_path"], "/thread/new456")
            self.assertEqual(state["tools_signature"], "sig-new")
            self.assertEqual(state["turns"], 1)
            self.assertEqual(state["thread_turns"], 1)
            hist = [m["content"] for m in state["chat_history"]]
            self.assertEqual(hist, ["设定", "新首句", "新回复"])


if __name__ == "__main__":
    unittest.main()
