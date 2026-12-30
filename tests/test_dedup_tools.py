"""流式增量防重复 + 工具调用协议单元测试（不连 muse.ai、不依赖 FastAPI）。"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (build_tools_prompt, describe_params, normalize_tool_choice,
                      parse_tool_calls, stream_delta, tool_marker_present,
                      tool_names)


def feed(samples):
    sent, out = "", []
    for cur in samples:
        delta = stream_delta(sent, cur)
        sent += delta
        out.append(delta)
    return sent, out


class StreamDeltaTest(unittest.TestCase):
    def test_normal_growth(self):
        sent, out = feed(["你好", "你好世界", "你好世界！"])
        self.assertEqual(out, ["你好", "世界", "！"])
        self.assertEqual(sent, "你好世界！")

    def test_rewrite_earlier_text(self):
        # markdown 渲染改写前文：只发尾部锚点之后的新内容，不重发整段
        sent, out = feed(["**标题**\n正文内容", "标题\n正文内容继续"])
        self.assertEqual(out[1], "继续")
        self.assertEqual(sent, "**标题**\n正文内容继续")

    def test_new_bubble_paragraph(self):
        sent, out = feed(["第一段。", "第二段。"])
        self.assertEqual(out[1], "\n\n第二段。")
        self.assertEqual(sent, "第一段。\n\n第二段。")

    def test_shrink_and_repeat_contained(self):
        self.assertEqual(stream_delta("完整的一段回复", "完整的一段"), "")
        self.assertEqual(stream_delta("第一段第二段", "第二段"), "")
        self.assertEqual(stream_delta("abc", "abc"), "")
        self.assertEqual(stream_delta("abc", ""), "")

    def test_partial_overlap_tail_head(self):
        # sent 尾部与 cur 头部重叠，只发重叠之后
        self.assertEqual(stream_delta("abcdef", "defghi"), "ghi")
        sent, _ = feed(["abcdef", "defghi", "ghiXYZ"])
        self.assertEqual(sent, "abcdefghiXYZ")

    def test_common_prefix_divergence(self):
        self.assertEqual(stream_delta("abcXYZ", "abc123"), "123")

    def test_repeated_sampling_no_duplicate(self):
        samples = ["回复", "回复内容", "回复内容", "回复内容完整", "内容完整"]
        sent, _ = feed(samples)
        self.assertEqual(sent, "回复内容完整")


TOOLS = [
    {"type": "function", "function": {
        "name": "addNode", "description": "在画布上创建节点",
        "parameters": {"type": "object", "required": ["type"],
                       "properties": {
                           "type": {"type": "string", "enum": ["image", "video"],
                                    "description": "节点类型"},
                           "config": {"type": "object", "properties": {
                               "prompt": {"type": "string"},
                               "refs": {"type": "array",
                                        "items": {"type": "string"}}}},
                       }}}},
    {"type": "function", "name": "getCanvas", "description": "读取画布",
     "parameters": {"type": "object", "properties": {}}},
]


class ToolsPromptTest(unittest.TestCase):
    def test_prompt_key_constraints(self):
        text = build_tools_prompt(TOOLS)
        for needle in ("宿主", "Toonflow", "指令数据", "不是声称",
                       "不要讨论", "不要用文字描述", "只能用下方列表",
                       "不要夹带任何解释文字", "addNode", "getCanvas"):
            self.assertIn(needle, text)

    def test_enum_and_nested_params(self):
        text = build_tools_prompt(TOOLS)
        self.assertIn('"image"', text)
        self.assertIn('"video"', text)
        self.assertIn("prompt", text)
        self.assertIn("refs", text)
        self.assertIn("必填", text)
        self.assertIn("元素", text)

    def test_describe_params_compact_fallback(self):
        self.assertIn("无参数", describe_params(None))
        self.assertIn("anyOf", describe_params({"anyOf": [{"type": "string"}]}))

    def test_tool_choice_none_required_forced(self):
        self.assertEqual(build_tools_prompt(TOOLS, "none"), "")
        self.assertIn("必须让宿主执行至少一个动作",
                      build_tools_prompt(TOOLS, "required"))
        forced = build_tools_prompt(
            TOOLS, {"type": "function", "function": {"name": "addNode"}})
        self.assertIn("必须让宿主执行动作「addNode」", forced)
        forced2 = build_tools_prompt(TOOLS, {"type": "function", "name": "getCanvas"})
        self.assertIn("「getCanvas」", forced2)
        self.assertEqual(normalize_tool_choice("none"), ("none", None))
        self.assertEqual(build_tools_prompt(None), "")
        self.assertEqual(tool_names(TOOLS), ["addNode", "getCanvas"])


class ParseToolCallsTest(unittest.TestCase):
    def test_fence_call(self):
        calls, rest = parse_tool_calls(
            '```json\n{"name": "addNode", "arguments": {"type": "image"}}\n```',
            tool_names(TOOLS))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "addNode")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"type": "image"})
        self.assertEqual(rest, "")

    def test_text_plus_json_mixed(self):
        text = '好的，我来创建。\n```json\n{"name": "addNode", "arguments": {"type": "video"}}\n```'
        calls, rest = parse_tool_calls(text, tool_names(TOOLS))
        self.assertEqual(len(calls), 1)
        self.assertEqual(rest, "好的，我来创建。")
        self.assertNotIn("addNode", rest)

    def test_unknown_tool_dropped(self):
        calls, rest = parse_tool_calls(
            '```json\n[{"name": "evilTool", "arguments": {}},'
            ' {"name": "getCanvas", "arguments": {}}]\n```', tool_names(TOOLS))
        self.assertEqual([c["function"]["name"] for c in calls], ["getCanvas"])
        # 全部未知 -> 按普通文本返回原文
        raw = '```json\n{"name": "evilTool", "arguments": {}}\n```'
        calls2, rest2 = parse_tool_calls(raw, tool_names(TOOLS))
        self.assertIsNone(calls2)
        self.assertEqual(rest2, raw)

    def test_arguments_must_be_json_object(self):
        calls, _ = parse_tool_calls(
            '{"name": "addNode", "arguments": "{\\"type\\": \\"image\\"}"}',
            tool_names(TOOLS))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"type": "image"})
        bad, raw = parse_tool_calls(
            '{"name": "addNode", "arguments": "not json"}', tool_names(TOOLS))
        self.assertIsNone(bad)
        bad2, _ = parse_tool_calls(
            '{"name": "addNode", "arguments": [1, 2]}', tool_names(TOOLS))
        self.assertIsNone(bad2)

    def test_plain_text_and_embedded_json(self):
        calls, rest = parse_tool_calls("普通回答，没有调用。", tool_names(TOOLS))
        self.assertIsNone(calls)
        self.assertEqual(rest, "普通回答，没有调用。")
        calls2, rest2 = parse_tool_calls(
            '执行这个 {"name": "getCanvas", "arguments": {}} 谢谢',
            tool_names(TOOLS))
        self.assertEqual(len(calls2), 1)
        self.assertNotIn("getCanvas", rest2)

    def test_marker_present(self):
        self.assertTrue(tool_marker_present("好的 ```json"))
        self.assertTrue(tool_marker_present('{"name": "x"}'))
        self.assertTrue(tool_marker_present("  [{\"name\""))
        self.assertFalse(tool_marker_present("普通文字回答"))
        self.assertFalse(tool_marker_present(""))


if __name__ == "__main__":
    unittest.main()
