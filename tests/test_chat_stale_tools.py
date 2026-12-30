"""文本旧回复误取拦截 + 工具协议压缩测试（不连 muse.ai）。"""
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (build_tools_prompt, chat_baseline_is_stable,
                      chat_baseline_needs_wait, chat_baseline_signature,
                      chat_reply_ready, first_token_wait_action,
                      is_stale_chat_text, tool_names)

for _name, _attrs in (("proxy", {"HTTPProxyRelay": object,
                                 "request_proxy_context": lambda *a, **k: None}),
                      ("cdp", {"CDP": object, "http_json": lambda *a, **k: {}}),
                      ("websocket", {})):
    _mod = types.ModuleType(_name)
    for _k, _v in _attrs.items():
        setattr(_mod, _k, _v)
    sys.modules.setdefault(_name, _mod)
import engine as engine_mod  # noqa: E402

OLD = "你好 Wilson，我能帮你做这些：生图、修图。"


def sample(cnt=1, user=1, txt=OLD, stop=False, after=False):
    return {"cnt": cnt, "total": cnt, "all_total": cnt + user,
            "user_cnt": user, "txt": txt, "stop": stop,
            "after_last_user": after}


class ChatBaselineTest(unittest.TestCase):
    def test_signature_stability(self):
        a = chat_baseline_signature(sample())
        b = chat_baseline_signature(sample(cnt=2))
        self.assertFalse(chat_baseline_is_stable([a, b, b], 3))
        self.assertTrue(chat_baseline_is_stable([b, b, b], 3))
        # 文本仅空白差异归一化后同签名
        c = chat_baseline_signature(sample(txt=OLD.replace(" ", "\n  ")))
        self.assertEqual(a, c)

    def test_stable_baseline_collects_lazy_bubbles(self):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        seq = [sample(cnt=0, user=1, txt=""), sample(cnt=1),
               sample(cnt=2), sample(cnt=2), sample(cnt=2), sample(cnt=2)]
        eng._poll_chat_full = lambda: seq.pop(0) if seq else sample(cnt=2)
        eng._scroll_chat_fraction = lambda f: None
        eng._scroll_bottom = lambda: None
        with mock.patch.object(engine_mod.time, "sleep", lambda *_: None):
            base = eng._stable_chat_baseline()
        self.assertEqual(base["cnt"], 2)
        self.assertEqual(base["txt"], OLD)


class ChatReplyReadyTest(unittest.TestCase):
    def ready(self, **kw):
        base = dict(cur="现在是下午四点。", base_text=OLD, cnt=1,
                    base_cnt=1, seen_stop=False, after_last_user=None,
                    user_cnt=1, base_user_cnt=1)
        base.update(kw)
        return chat_reply_ready(**base)

    def test_stale_text_never_ready_even_if_cnt_grows(self):
        # 懒加载让旧气泡数增加、stop 也见过：旧文本仍不许 yield
        self.assertTrue(is_stale_chat_text(OLD, OLD))
        self.assertFalse(self.ready(cur=OLD, cnt=5, seen_stop=True,
                                    after_last_user=True, user_cnt=2))

    def test_old_position_blocked(self):
        self.assertFalse(self.ready(after_last_user=False, seen_stop=True,
                                    cnt=2, user_cnt=2))

    def test_new_text_evidence_paths(self):
        self.assertTrue(self.ready(after_last_user=True))
        self.assertTrue(self.ready(seen_stop=True))          # 虚拟列表计数不增
        self.assertTrue(self.ready(cnt=2))                   # agent 气泡增多
        self.assertTrue(self.ready(user_cnt=2))              # 用户气泡增多
        self.assertFalse(self.ready())                       # 无任何证据先等

    def test_empty_and_no_baseline(self):
        self.assertFalse(self.ready(cur=""))
        self.assertFalse(is_stale_chat_text("新回复", ""))
        self.assertTrue(self.ready(base_text="", after_last_user=True))


class ChatStreamTurnStaleTest(unittest.TestCase):
    def test_old_reply_not_yielded_new_reply_is(self):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        eng._stable_chat_baseline = lambda **kw: sample(cnt=1, user=1)
        eng._send = lambda prompt: None
        new = sample(cnt=2, user=2, txt="现在是下午四点。", after=True)
        seq = [sample(cnt=2, user=2),          # 旧文本 + cnt 增加：拦截
               sample(cnt=3, user=2),          # 还是旧文本：拦截
               new] + [dict(new) for _ in range(12)]
        eng._poll_chat_full = lambda: seq.pop(0) if seq else dict(new)
        with mock.patch.object(engine_mod.time, "sleep", lambda *_: None):
            out = "".join(eng._chat_stream_turn("现在几点", 60, None))
        self.assertEqual(out, "现在是下午四点。")
        self.assertNotIn("Wilson", out)


def big_tools(n=30):
    return [{"type": "function", "function": {
        "name": "tool%d" % i,
        "description": "很长的工具说明" * 40,
        "parameters": {"type": "object", "required": ["req%d" % i],
                       "properties": dict(
                           [("req%d" % i, {"type": "string",
                                           "enum": ["选项值" * 10] * 10,
                                           "description": "必填说明" * 30})]
                           + [("opt%d" % j,
                               {"type": "object",
                                "description": "可选说明" * 30,
                                "properties": {
                                    "nested": {"type": "array",
                                               "items": {"type": "string"}}}})
                              for j in range(12)])}}}
        for i in range(n)]



class BaselineWaitTest(unittest.TestCase):
    def test_needs_wait_only_reuse_and_all_zero(self):
        zero = sample(cnt=0, user=0, txt="")
        self.assertTrue(chat_baseline_needs_wait(zero, True))
        self.assertFalse(chat_baseline_needs_wait(zero, False))
        self.assertFalse(chat_baseline_needs_wait(sample(cnt=0, user=1, txt=""), True))
        self.assertFalse(chat_baseline_needs_wait(sample(cnt=1, user=0), True))

    def test_reuse_baseline_waits_for_bubbles(self):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        seq = [sample(cnt=0, user=0, txt=""), sample(cnt=0, user=0, txt=""),
               sample(cnt=1, user=1), sample(cnt=1, user=1),
               sample(cnt=1, user=1), sample(cnt=1, user=1)]
        eng._poll_chat_full = lambda: seq.pop(0) if seq else sample()
        eng._scroll_chat_fraction = lambda f: None
        eng._scroll_bottom = lambda: None
        with mock.patch.object(engine_mod.time, "sleep", lambda *_: None):
            base = eng._stable_chat_baseline(reuse_thread=True)
        self.assertEqual(base["cnt"], 1)
        self.assertEqual(base["txt"], OLD)
        self.assertIn("baseline_wait_s", base)


class FirstTokenWaitActionTest(unittest.TestCase):
    def act(self, **kw):
        base = dict(elapsed=0.0, timeout=300.0)
        base.update(kw)
        return first_token_wait_action(**base)

    def test_no_stop_original_40s(self):
        self.assertEqual(self.act(elapsed=39), "wait")
        self.assertEqual(self.act(elapsed=40), "timeout")
        self.assertEqual(self.act(elapsed=100), "timeout")

    def test_stop_present_extends_to_180(self):
        self.assertEqual(self.act(elapsed=60, stop_present=True), "wait")
        self.assertEqual(self.act(elapsed=179, stop_present=True), "wait")
        self.assertEqual(self.act(elapsed=180, stop_present=True), "fallback")
        self.assertEqual(self.act(elapsed=180, stop_present=True,
                                  fallback_done=True), "timeout")

    def test_stop_capped_by_timeout(self):
        self.assertEqual(self.act(elapsed=59, timeout=60,
                                  stop_present=True), "wait")
        self.assertEqual(self.act(elapsed=60, timeout=60,
                                  stop_present=True), "fallback")
        self.assertEqual(self.act(elapsed=60, timeout=60, stop_present=True,
                                  fallback_done=True), "timeout")

    def test_stop_gone_grace_then_fallback(self):
        self.assertEqual(self.act(elapsed=50, seen_stop=True,
                                  stop_gone_elapsed=5), "wait")
        self.assertEqual(self.act(elapsed=60, seen_stop=True,
                                  stop_gone_elapsed=10), "fallback")
        self.assertEqual(self.act(elapsed=60, seen_stop=True,
                                  stop_gone_elapsed=10,
                                  fallback_done=True), "timeout")


class _FakeClock:
    def __init__(self, step=5.0):
        self.t = 0.0
        self.step = step

    def now(self):
        return self.t

    def sleep(self, _dt):
        self.t += self.step


class ChatStreamFirstTokenWaitTest(unittest.TestCase):
    def make_engine(self, poll):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        eng._stable_chat_baseline = lambda **kw: sample(cnt=0, user=0, txt="")
        eng._send = lambda prompt: None
        eng._poll_chat_full = poll
        eng._agent_text = lambda: ""
        eng.page = types.SimpleNamespace(js=lambda *a, **k: "")
        return eng

    def test_stop_present_beyond_40s_still_gets_text(self):
        clock = _FakeClock(step=5.0)
        new = sample(cnt=1, user=1, txt="现在是下午四点。", after=True)

        def poll():
            # 前 50 秒只有 stop、无文本（旧逻辑 40 秒就超时）
            if clock.t < 50:
                return sample(cnt=0, user=1, txt="", stop=True, after=None)
            return dict(new)

        eng = self.make_engine(poll)
        out = "".join(eng._chat_stream_turn(
            "现在几点", 300, None, reuse_thread=True,
            _now=clock.now, _sleep=clock.sleep))
        self.assertEqual(out, "现在是下午四点。")
        self.assertGreater(clock.t, 40)

    def test_stop_gone_grace_fallback_extracts(self):
        clock = _FakeClock(step=5.0)

        def poll():
            if clock.t < 10:
                return sample(cnt=0, user=1, txt="", stop=True, after=None)
            return sample(cnt=0, user=1, txt="", stop=False, after=None)

        eng = self.make_engine(poll)
        eng._agent_text = lambda: "兜底取到的回复。"
        # 兜底拿到首字后第二阶段采样仍为空文本会一直等到 deadline：
        # 让 poll 在兜底后返回同文本以便稳定收尾。
        orig_poll = eng._poll_chat_full
        state = {"fb": False}
        real_agent_text = eng._agent_text

        def agent_text():
            state["fb"] = True
            return real_agent_text()
        eng._agent_text = agent_text

        def poll2():
            if state["fb"]:
                return sample(cnt=1, user=1, txt="兜底取到的回复。",
                              after=True)
            return orig_poll()
        eng._poll_chat_full = poll2
        out = "".join(eng._chat_stream_turn(
            "现在几点", 300, None, reuse_thread=True,
            _now=clock.now, _sleep=clock.sleep))
        self.assertEqual(out, "兜底取到的回复。")

    def test_no_stop_still_times_out_at_40(self):
        clock = _FakeClock(step=5.0)
        eng = self.make_engine(
            lambda: sample(cnt=0, user=1, txt="", stop=False, after=None))
        with self.assertRaises(engine_mod.MuseGenerationError):
            "".join(eng._chat_stream_turn(
                "现在几点", 300, None, _now=clock.now, _sleep=clock.sleep))
        self.assertLessEqual(clock.t, 50)


class ToolsPromptCompactTest(unittest.TestCase):
    def test_budget_and_all_names_present(self):
        tools = big_tools(30)
        text = build_tools_prompt(tools)
        self.assertLessEqual(len(text), 3000)
        for name in tool_names(tools):
            self.assertIn(name, text)

    def test_required_and_enum_kept_when_fits(self):
        text = build_tools_prompt(big_tools(2))
        self.assertIn("req0*(必填)", text)
        self.assertIn("可选值:", text)
        self.assertIn("opt0", text)

    def test_many_tools_names_still_complete(self):
        tools = big_tools(200)
        text = build_tools_prompt(tools)
        for name in tool_names(tools):
            self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()


class SubmissionEvidenceTest(unittest.TestCase):
    def test_evidence_priority(self):
        from affinity import submission_evidence
        self.assertEqual(submission_evidence(
            user_cnt=2, base_user_cnt=1, stop=True), "user_bubble")
        self.assertEqual(submission_evidence(stop=True), "stop")
        # 输入框清空宽限前不单独采信，宽限后采信；纯附件不算
        self.assertIsNone(submission_evidence(composer_len=0))
        self.assertEqual(submission_evidence(
            composer_len=0, accept_cleared=True), "composer_cleared")
        self.assertIsNone(submission_evidence(
            composer_len=0, had_text=False, accept_cleared=True))
        self.assertIsNone(submission_evidence(composer_len=100,
                                              accept_cleared=True))


class _FakePage:
    def __init__(self, prompt_len):
        self.prompt_len = prompt_len

    def js(self, script):
        if "getBoundingClientRect" in script:
            return '{"x": 10, "y": 10}'
        if "HTMLTextAreaElement" in script:
            return self.prompt_len
        return None

    def send(self, *args):
        return None


class SendConfirmRetryTest(unittest.TestCase):
    def make_engine(self, confirm_seq, prompt="现在几点"):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        eng.page = _FakePage(len(prompt))
        eng._poll_chat_full = lambda: sample(cnt=1, user=1)
        eng.clicks = 0
        eng.enters = []

        def click():
            eng.clicks += 1
            return "clicked"
        eng._click_send = click
        eng._press_enter = lambda ctrl=False: eng.enters.append(ctrl)
        seq = list(confirm_seq)
        eng._confirm_submitted = lambda *a, **k: seq.pop(0)
        return eng

    def run_send(self, eng, prompt="现在几点"):
        with mock.patch.object(engine_mod.time, "sleep", lambda *_: None):
            return eng._send(prompt)

    def test_retry_click_then_confirmed(self):
        eng = self.make_engine([(None, 4), ("user_bubble", 0)])
        self.assertEqual(self.run_send(eng), "clicked")
        self.assertEqual(eng.clicks, 2)   # 首点 + 重试点一次
        self.assertEqual(eng.enters, [])

    def test_already_submitted_never_reclicks(self):
        eng = self.make_engine([("user_bubble", 0)])
        self.run_send(eng)
        self.assertEqual(eng.clicks, 1)
        self.assertEqual(eng.enters, [])

    def test_cleared_grace_no_reclick(self):
        eng = self.make_engine([(None, 0), ("composer_cleared", 0)])
        self.run_send(eng)
        self.assertEqual(eng.clicks, 1)
        self.assertEqual(eng.enters, [])

    def test_unsubmitted_raises_delivery_error(self):
        eng = self.make_engine([(None, 4)] * 4)
        with self.assertRaises(engine_mod.MuseDeliveryError):
            self.run_send(eng)
        # 首点 -> 重试点 -> Enter -> Ctrl+Enter，之后抛错不取回复
        self.assertEqual(eng.clicks, 2)
        self.assertEqual(eng.enters, [False, True])
