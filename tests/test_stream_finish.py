import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from affinity import decide_stream_error


class DecideStreamErrorTest(unittest.TestCase):
    def test_sent_content_completes_without_error(self):
        d = decide_stream_error(sent_text="你好，Wilson。今天想做点什么？")
        self.assertEqual(d["action"], "complete")
        self.assertEqual(d["flush_text"], "")
        self.assertEqual(d["finish_reason"], "stop")

    def test_buffered_content_is_flushed(self):
        d = decide_stream_error(sent_text="", buffered_text="缓冲里的完整回答")
        self.assertEqual(d["action"], "complete")
        self.assertEqual(d["flush_text"], "缓冲里的完整回答")
        self.assertEqual(d["finish_reason"], "stop")

    def test_sent_plus_buffer_flushes_only_buffer(self):
        d = decide_stream_error(sent_text="前半", buffered_text="后半")
        self.assertEqual(d["action"], "complete")
        self.assertEqual(d["flush_text"], "后半")

    def test_buffer_already_sent_not_repeated(self):
        d = decide_stream_error(sent_text="完整回答", buffered_text="完整回答")
        self.assertEqual(d["action"], "complete")
        self.assertEqual(d["flush_text"], "")

    def test_tool_calls_complete_with_tool_finish(self):
        d = decide_stream_error(sent_text="", buffered_text="我来创建节点",
                                has_tool_calls=True)
        self.assertEqual(d["action"], "complete")
        self.assertEqual(d["flush_text"], "我来创建节点")
        self.assertEqual(d["finish_reason"], "tool_calls")

    def test_no_content_still_errors(self):
        d = decide_stream_error(sent_text="", buffered_text="")
        self.assertEqual(d["action"], "error")
        self.assertEqual(d["flush_text"], "")
        self.assertIsNone(d["finish_reason"])

    def test_none_inputs_error(self):
        d = decide_stream_error(None, None)
        self.assertEqual(d["action"], "error")


if __name__ == "__main__":
    unittest.main()
