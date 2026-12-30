"""复用 thread prompt 降噪测试：system 实质差异、工具协议签名、排版。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (SYSTEM_UPDATE_MARKER, TOOL_REMINDER, SessionStore,
                      aligned_delta, material_system_update,
                      render_delta_prompt, tool_prompt_mode, tools_signature)

BASE_SYSTEM = ("你是 Toonflow 的创作助手，负责剧本、分镜与节点操作。\n"
               "回答要简洁，先给结论再给细节。\n"
               "涉及画布操作时优先使用宿主动作。\n")


def state_of(msgs, **extra):
    state = {"chat_history": list(msgs)}
    state.update(extra)
    return state


class MaterialSystemUpdateTest(unittest.TestCase):
    def test_dynamic_only_diff_not_attached(self):
        old = [BASE_SYSTEM + "当前时间: 2026-12-30 16:00\n"
               "画布状态: 节点数 3\n项目ID: 123456789\n"]
        new = [BASE_SYSTEM + "当前时间: 2026-12-30 16:10\n"
               "画布状态: 节点数 5\n项目ID: 987654321\n"]
        self.assertIsNone(material_system_update(old, new))

    def test_dynamic_tokens_inside_lines_masked(self):
        old = [BASE_SYSTEM + "会话编号 abcdef0123456789 开始于 09:30\n"]
        new = [BASE_SYSTEM + "会话编号 0123456789abcdef 开始于 16:10\n"]
        self.assertIsNone(material_system_update(old, new))

    def test_material_diff_attaches_only_changed_lines(self):
        old = [BASE_SYSTEM + "当前时间: 16:00\n"]
        new = [BASE_SYSTEM + "当前时间: 16:10\n"
               "从现在起所有回复只用英文，不要再用中文。\n"
               "生成图片前必须先向用户确认画幅比例。\n"]
        update = material_system_update(old, new)
        self.assertIsNotNone(update)
        self.assertIn("只用英文", update)
        self.assertIn("确认画幅比例", update)
        # 只附差异段，不重发整段旧设定
        self.assertNotIn("创作助手", update)
        self.assertLessEqual(len(update), 800)

    def test_material_diff_capped_at_800(self):
        old = [BASE_SYSTEM]
        new = [BASE_SYSTEM + "\n".join(
            f"新增规则第{i}条：这是足够长的实质设定内容用于撑爆上限。" for i in range(60))]
        update = material_system_update(old, new)
        self.assertIsNotNone(update)
        self.assertLessEqual(len(update), 820)
        self.assertIn("已省略", update)

    def test_removed_rule_is_material(self):
        old = [BASE_SYSTEM + "禁止调用任何宿主动作，只能用文字回答。\n"]
        new = [BASE_SYSTEM]
        update = material_system_update(old, new)
        self.assertIsNotNone(update)
        self.assertIn("已移除", update)
        self.assertIn("禁止调用", update)

    def test_aligned_delta_dynamic_system_no_update_entry(self):
        stored = [{"role": "system", "content": BASE_SYSTEM + "当前时间: 16:00"},
                  {"role": "user", "content": "你好"},
                  {"role": "assistant", "content": "你好！"}]
        msgs = [{"role": "system", "content": BASE_SYSTEM + "当前时间: 16:10"},
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
                {"role": "user", "content": "现在几点了"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "prefix")
        self.assertEqual(delta, [{"role": "user", "content": "现在几点了"}])

    def test_aligned_delta_material_system_attached(self):
        stored = [{"role": "system", "content": BASE_SYSTEM},
                  {"role": "user", "content": "你好"},
                  {"role": "assistant", "content": "你好！"}]
        msgs = [{"role": "system",
                 "content": BASE_SYSTEM + "从现在起所有回复只用英文。\n"},
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
                {"role": "user", "content": "继续"}]
        delta, mode = aligned_delta(state_of(stored), msgs)
        self.assertEqual(mode, "prefix+system")
        self.assertTrue(delta[0]["content"].startswith(SYSTEM_UPDATE_MARKER))
        self.assertIn("只用英文", delta[0]["content"])
        self.assertIn("直接回答最后的用户消息", delta[0]["content"])
        self.assertEqual(delta[1], {"role": "user", "content": "继续"})

    def test_full_system_for_handoff_keeps_complete(self):
        stored = [{"role": "system", "content": BASE_SYSTEM + "当前时间: 16:00"},
                  {"role": "user", "content": "你好"}]
        msgs = [{"role": "system", "content": BASE_SYSTEM + "当前时间: 16:10"},
                {"role": "user", "content": "你好"},
                {"role": "user", "content": "继续"}]
        delta, mode = aligned_delta(state_of(stored), msgs,
                                    system_limit=4000, full_system=True)
        self.assertTrue(mode.endswith("+system"))
        self.assertIn("创作助手", delta[0]["content"])


TOOLS_A = [{"type": "function", "function": {
    "name": "addNode", "description": "建节点",
    "parameters": {"type": "object",
                   "properties": {"kind": {"type": "string"}},
                   "required": ["kind"]}}}]
TOOLS_B = [{"type": "function", "function": {
    "name": "addNode", "description": "建节点",
    "parameters": {"type": "object",
                   "properties": {"kind": {"type": "string"},
                                  "title": {"type": "string"}},
                   "required": ["kind"]}}}]


class ToolsSignatureTest(unittest.TestCase):
    def test_signature_stable_and_sensitive(self):
        sig_a = tools_signature(TOOLS_A)
        self.assertIsNotNone(sig_a)
        self.assertEqual(sig_a, tools_signature(TOOLS_A))
        # 参数结构变化 -> 签名变化
        self.assertNotEqual(sig_a, tools_signature(TOOLS_B))
        # tool_choice 变化 -> 签名变化
        self.assertNotEqual(sig_a, tools_signature(TOOLS_A, "required"))
        # 无工具 / none -> None
        self.assertIsNone(tools_signature([]))
        self.assertIsNone(tools_signature(TOOLS_A, "none"))

    def test_tool_prompt_mode(self):
        sig = tools_signature(TOOLS_A)
        # 首轮/迁移/轮换强制完整版
        self.assertEqual(tool_prompt_mode({"tools_signature": sig}, sig,
                                          force_full=True), "full")
        # 同 thread 签名一致 -> 提醒
        self.assertEqual(tool_prompt_mode({"tools_signature": sig}, sig),
                         "reminder")
        # 签名变化 / 未存过签名 -> 完整版
        self.assertEqual(tool_prompt_mode({"tools_signature": "old"}, sig),
                         "full")
        self.assertEqual(tool_prompt_mode({}, sig), "full")
        self.assertEqual(tool_prompt_mode(None, sig), "full")
        # 无 tools 不发
        self.assertEqual(tool_prompt_mode({"tools_signature": sig}, None),
                         "none")

    def test_record_chat_persists_and_clears_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(os.path.join(tmp, "sessions.json"))
            msgs = [{"role": "user", "content": "你好"}]
            sig = tools_signature(TOOLS_A)
            state = store.record_chat("s", msgs, "好", "acc1", "/thread/t1",
                                      new_thread=True, sent_entries=msgs,
                                      tools_signature=sig)
            self.assertEqual(state["tools_signature"], sig)
            # None 不改
            state = store.record_chat("s", msgs, "好", "acc1", "/thread/t1",
                                      sent_entries=msgs)
            self.assertEqual(state["tools_signature"], sig)
            # 空串清除（实际新开 thread 却只发了提醒）
            state = store.record_chat("s", msgs, "好", "acc1", "/thread/t2",
                                      sent_entries=msgs, tools_signature="")
            self.assertIsNone(state["tools_signature"])


class RenderDeltaPromptTest(unittest.TestCase):
    def test_single_user_raw(self):
        self.assertEqual(
            render_delta_prompt([{"role": "user", "content": "现在几点了"}]),
            "现在几点了")

    def test_single_user_with_reminder_user_last_raw(self):
        out = render_delta_prompt(
            [{"role": "user", "content": "现在几点了"}], middle=TOOL_REMINDER)
        self.assertTrue(out.endswith("现在几点了"))
        self.assertNotIn("用户：", out)
        self.assertIn(TOOL_REMINDER, out)

    def test_system_update_front_user_last(self):
        delta = [{"role": "system",
                  "content": SYSTEM_UPDATE_MARKER + "以下仅为背景更新……\n只用英文"},
                 {"role": "user", "content": "现在几点了"}]
        out = render_delta_prompt(delta, middle=TOOL_REMINDER)
        self.assertTrue(out.startswith(SYSTEM_UPDATE_MARKER))
        self.assertTrue(out.endswith("现在几点了"))
        self.assertNotIn("用户：", out)

    def test_multi_turn_last_user_raw(self):
        delta = [{"role": "user", "content": "【工具执行结果】\n节点已建"},
                 {"role": "assistant", "content": "好的"},
                 {"role": "user", "content": "继续下一步"}]
        out = render_delta_prompt(delta)
        self.assertTrue(out.endswith("继续下一步"))
        self.assertIn("助手：\n好的", out)

    def test_empty_delta_retry_last_user_raw(self):
        msgs = [{"role": "user", "content": "旧问题"},
                {"role": "assistant", "content": "旧回答"},
                {"role": "user", "content": "最新一条"}]
        self.assertEqual(render_delta_prompt([], "全量", msgs), "最新一条")


if __name__ == "__main__":
    unittest.main()
