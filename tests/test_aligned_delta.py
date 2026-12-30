"""aligned_delta 锚点对齐测试：复用 thread 时历史对不上也不新开。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (SYSTEM_UPDATE_MARKER, SessionStore, aligned_delta)


def state_of(msgs):
    return {"chat_history": list(msgs)}


class AlignedDeltaTest(unittest.TestCase):
    def test_normal_prefix(self):
        stored = [{"role": "system", "content": "设定"},
                  {"role": "user", "content": "你好"},
                  {"role": "assistant", "content": "你好！"}]
        msgs = stored + [{"role": "user", "content": "继续"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "prefix")
        self.assertEqual(delta, [{"role": "user", "content": "继续"}])

    def test_system_change_with_new_message(self):
        # Toonflow 典型形态：system 每轮带动态画布状态，前缀必对不上
        stored = [{"role": "system", "content": "设定 画布:空 时间:10:00"},
                  {"role": "user", "content": "画一只猫"},
                  {"role": "assistant", "content": "好的"}]
        msgs = [{"role": "system", "content": "设定 画布:有猫 时间:10:05"},
                {"role": "user", "content": "画一只猫"},
                {"role": "assistant", "content": "好的"},
                {"role": "user", "content": "再画一只狗"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "prefix+system")
        self.assertEqual(len(delta), 2)
        self.assertTrue(delta[0]["content"].startswith(SYSTEM_UPDATE_MARKER))
        self.assertIn("画布:有猫", delta[0]["content"])
        self.assertEqual(delta[1], {"role": "user", "content": "再画一只狗"})

    def test_system_only(self):
        stored = [{"role": "system", "content": "旧设定"},
                  {"role": "user", "content": "你好"},
                  {"role": "assistant", "content": "你好！"}]
        msgs = [{"role": "system", "content": "新设定"}] + stored[1:]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "system_only")
        self.assertEqual(len(delta), 1)
        self.assertIn("新设定", delta[0]["content"])

    def test_system_update_truncated(self):
        stored = [{"role": "system", "content": "旧"},
                  {"role": "user", "content": "你好"},
                  {"role": "assistant", "content": "好"}]
        msgs = [{"role": "system", "content": "头" * 3000 + "尾" * 3000}] + stored[1:] + \
               [{"role": "user", "content": "继续"}]
        delta, mode = aligned_delta(state_of(stored), msgs, system_limit=1000)
        self.assertEqual(mode, "prefix+system")
        self.assertLess(len(delta[0]["content"]), 1200)
        self.assertIn("已省略", delta[0]["content"])

    def test_middle_inserted_tool_result_anchor(self):
        stored = [{"role": "user", "content": "建个图片节点"},
                  {"role": "assistant", "content": "【请求调用工具】addNode"}]
        msgs = [{"role": "user", "content": "建个图片节点"},
                {"role": "user", "content": "【工具执行结果】\n节点已建"},
                {"role": "assistant", "content": "【请求调用工具】addNode"},
                {"role": "user", "content": "再建一个"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "anchor")
        self.assertEqual(delta, [{"role": "user", "content": "再建一个"}])

    def test_tool_result_after_anchor_is_delta(self):
        stored = [{"role": "user", "content": "建个图片节点"},
                  {"role": "assistant", "content": "【请求调用工具】addNode"}]
        msgs = stored + [{"role": "tool", "content": "节点已建"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "prefix")
        self.assertEqual(delta, [{"role": "tool", "content": "节点已建"}])

    def test_assistant_rewritten_anchor_on_user(self):
        stored = [{"role": "user", "content": "写个大纲"},
                  {"role": "assistant", "content": "第一章……第二章……（完整版）"}]
        msgs = [{"role": "user", "content": "写个大纲"},
                {"role": "assistant", "content": "大纲已生成（宿主摘要版）"},
                {"role": "user", "content": "展开第一章"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "anchor")
        self.assertEqual(delta[-1], {"role": "user", "content": "展开第一章"})
        self.assertEqual(len(delta), 2)

    def test_fallback_no_anchor(self):
        stored = [{"role": "user", "content": "旧问题"},
                  {"role": "assistant", "content": "旧回答"}]
        msgs = [{"role": "user", "content": "完全不同的新问题"},
                {"role": "assistant", "content": "新回答"},
                {"role": "user", "content": "最新一条"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "fallback")
        self.assertEqual(delta, [{"role": "user", "content": "最新一条"}])

    def test_fallback_with_system_change(self):
        stored = [{"role": "system", "content": "旧设定"},
                  {"role": "user", "content": "旧问题"},
                  {"role": "assistant", "content": "旧回答"}]
        msgs = [{"role": "system", "content": "新设定"},
                {"role": "user", "content": "最新一条"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "fallback+system")
        self.assertTrue(delta[0]["content"].startswith(SYSTEM_UPDATE_MARKER))
        self.assertEqual(delta[1], {"role": "user", "content": "最新一条"})

    def test_truncated_history_anchor(self):
        # 客户端只回放最近几条 + 新消息
        stored = [{"role": "user", "content": f"问题{i}"} for i in range(5)] + \
                 [{"role": "assistant", "content": "最后回答"}]
        msgs = [{"role": "assistant", "content": "最后回答"},
                {"role": "user", "content": "新问题"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "anchor")
        self.assertEqual(delta, [{"role": "user", "content": "新问题"}])

    def test_oversized_anchor_delta_falls_back(self):
        stored = [{"role": "user", "content": "锚点问题"},
                  {"role": "assistant", "content": "锚点回答"}]
        msgs = [{"role": "user", "content": "锚点问题"}] + \
               [{"role": "user", "content": f"中间{i}"} for i in range(40)] + \
               [{"role": "user", "content": "最新一条"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "fallback")
        self.assertEqual(delta, [{"role": "user", "content": "最新一条"}])

    def test_initial_and_empty(self):
        msgs = [{"role": "user", "content": "你好"}]
        delta, mode = aligned_delta(None, msgs)
        self.assertEqual((delta, mode), (msgs, "initial"))
        delta, mode = aligned_delta(state_of(msgs), [])
        self.assertEqual((delta, mode), ([], "empty"))


class RecordChatSentEntriesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "sessions.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fallback_sent_entries_no_transcript_bloat(self):
        store = SessionStore(self.path)
        msgs1 = [{"role": "user", "content": "旧问题"}]
        store.record_chat("s", msgs1, "旧回答", "acc1", "/thread/t1",
                          new_thread=True, sent_entries=msgs1)
        # 历史完全对不上：实际只发了最后一条，transcript 只追加这一条+回复
        msgs2 = [{"role": "user", "content": "别的历史1"},
                 {"role": "assistant", "content": "别的历史2"},
                 {"role": "user", "content": "最新一条"}]
        sent = [{"role": "system",
                 "content": SYSTEM_UPDATE_MARKER + "新设定"},
                {"role": "user", "content": "最新一条"}]
        state = store.record_chat("s", msgs2, "新回答", "acc1", "/thread/t1",
                                  sent_entries=sent)
        contents = [e["content"] for e in state["transcript"]]
        self.assertEqual(contents, ["旧问题", "旧回答", "最新一条", "新回答"])
        # chat_history 仍是全量最新，下一轮锚点可用
        self.assertEqual(state["chat_history"][-1],
                         {"role": "assistant", "content": "新回答"})
        self.assertEqual(len(state["chat_history"]), 4)

    def test_reuse_capture_miss_keeps_thread_path(self):
        store = SessionStore(self.path)
        msgs = [{"role": "user", "content": "你好"}]
        store.record_chat("s", msgs, "好", "acc1", "/thread/t1",
                          new_thread=True, sent_entries=msgs)
        msgs2 = msgs + [{"role": "assistant", "content": "好"},
                        {"role": "user", "content": "继续"}]
        # 复用轮捕获失败（None）：保留原路径，不丢
        state = store.record_chat("s", msgs2, "好的", "acc1", None,
                                  sent_entries=[msgs2[-1]])
        self.assertEqual(state["thread_path"], "/thread/t1")
        # 新开轮捕获失败：清掉旧路径，下一轮交接包新开
        state = store.record_chat("s", msgs2, "好的", "acc1", None,
                                  new_thread=True, sent_entries=[msgs2[-1]])
        self.assertIsNone(state["thread_path"])


if __name__ == "__main__":
    unittest.main()
