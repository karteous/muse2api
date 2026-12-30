"""同对话复用时旧成品误判为新结果的回归测试（不连 muse.ai）。"""
import hashlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity import (attachment_sources, baseline_is_stable,
                      baseline_signature, latest_media_result,
                      media_candidate_ready, prompts_differ)

# engine 依赖 proxy.py（本地副本没有），导入前打桩
_proxy = types.ModuleType("proxy")
_proxy.HTTPProxyRelay = object
_proxy.request_proxy_context = lambda *a, **k: None
sys.modules.setdefault("proxy", _proxy)
_cdp = types.ModuleType("cdp")
_cdp.CDP = object
_cdp.http_json = lambda *a, **k: {}
sys.modules.setdefault("cdp", _cdp)
import engine as engine_mod  # noqa: E402


def att(src, after=True, tid="hatch-chat-attachment-presentation-image"):
    return {"tid": tid, "src": src, "vSrc": "", "iSrc": src,
            "hasVideo": False, "hasImg": True, "w": 100, "h": 100,
            "videoWrapper": False, "afterLastUser": after}


class BaselineStableTest(unittest.TestCase):
    def test_signature_and_stability(self):
        a = [att("blob:old1")]
        b = [att("blob:old1"), att("blob:old2")]
        samples = [baseline_signature(a), baseline_signature(b),
                   baseline_signature(b), baseline_signature(b)]
        self.assertFalse(baseline_is_stable(samples[:3], 3))
        self.assertTrue(baseline_is_stable(samples[1:], 3))
        self.assertFalse(baseline_is_stable(samples, 5))

    def test_sources_union_keys(self):
        atts = [{"src": "s1", "vSrc": "v1", "iSrc": "i1"}, {"src": "s2"}]
        self.assertEqual(attachment_sources(atts),
                         frozenset({"s1", "v1", "i1", "s2"}))

    def test_stable_baseline_collects_lazy_old_atts(self):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        seq = [[], [att("blob:old")], [att("blob:old")],
               [att("blob:old")], [att("blob:old")], [att("blob:old")],
               [att("blob:old")], [att("blob:old")]]
        eng.attachments = lambda: seq.pop(0) if seq else [att("blob:old")]
        eng._agent_count = lambda: 1
        eng._scroll_chat_fraction = lambda f: None
        eng._scroll_bottom = lambda: None
        import time as _t
        with mock.patch.object(engine_mod.time, "sleep", lambda *_: None):
            atts, sources, max_cnt = eng._stable_baseline(_t.monotonic() + 30)
        self.assertIn("blob:old", sources)
        self.assertEqual(max_cnt, 1)
        self.assertEqual(len(atts), 1)


class CandidateGateTest(unittest.TestCase):
    def ready(self, **kw):
        base = dict(src_new=True, agent_cnt=1, base_agent_cnt=1,
                    media_cnt=1, base_media_cnt=1, seen_stop=False,
                    text_changed=False, after_last_user=True)
        base.update(kw)
        return media_candidate_ready(**base)

    def test_old_src_changed_no_new_bubble_blocked(self):
        # 旧图 blob 地址变了（src_new）但新一轮还没开始：不许返回
        self.assertFalse(self.ready())
        self.assertFalse(self.ready(after_last_user=None))

    def test_old_position_always_blocked(self):
        # 在最后一个用户气泡之前 = 旧成品，有证据也不放行
        self.assertFalse(self.ready(after_last_user=False, agent_cnt=2,
                                    media_cnt=2, seen_stop=True,
                                    text_changed=True))

    def test_new_bubble_after_user_ready(self):
        self.assertTrue(self.ready(agent_cnt=2))
        self.assertTrue(self.ready(media_cnt=2))
        self.assertTrue(self.ready(seen_stop=True))

    def test_virtual_list_fallback_text_changed(self):
        # 计数不增（虚拟列表）但新气泡文本变化 + 位置在用户气泡之后
        self.assertTrue(self.ready(text_changed=True))
        self.assertFalse(self.ready(text_changed=True, after_last_user=None))

    def test_src_in_baseline_blocked(self):
        self.assertFalse(self.ready(src_new=False, agent_cnt=5))


class LatestResultTest(unittest.TestCase):
    def test_latest_and_prompt(self):
        state = {"transcript": [
            {"role": "user", "kind": "image", "content": "第一张"},
            {"role": "assistant", "kind": "image", "content": "已生成图片",
             "assets": [{"filename": "a.webp"}]},
            {"role": "user", "kind": "video", "content": "视频"},
            {"role": "assistant", "kind": "video", "content": "已生成视频",
             "assets": [{"filename": "b.mp4"}]},
        ]}
        self.assertEqual(latest_media_result(state, "image"),
                         ("第一张", "a.webp"))
        self.assertEqual(latest_media_result(state, "video"), ("视频", "b.mp4"))
        self.assertIsNone(latest_media_result(None, "image"))

    def test_prompts_differ(self):
        self.assertTrue(prompts_differ("改成夜晚", "改成白天"))
        self.assertFalse(prompts_differ("原样返回", " 原样返回 "))
        self.assertFalse(prompts_differ("", "任意"))
        self.assertFalse(prompts_differ(None, "任意"))


class HashExclusionLoopTest(unittest.TestCase):
    """_generate_attached：命中上一轮成品哈希后继续等待真结果。"""

    def _engine(self, tmp, atts_seq, data_seq):
        eng = engine_mod.MuseEngine.__new__(engine_mod.MuseEngine)
        eng.cfg = types.SimpleNamespace(media_dir=tmp, data_dir=tmp)
        eng._stable_baseline = lambda deadline, expect="image": ([], set(), 0)
        eng._agent_count = lambda: 1
        eng._agent_text = lambda: "旧回复"
        eng._send = lambda prompt: "clicked"
        eng._full_image_src = lambda a: None
        eng._close_viewer = lambda: None
        eng._debug_dump = lambda tag: None
        waits = list(atts_seq)
        eng._wait_attachment = lambda *a, **k: waits.pop(0)
        datas = list(data_seq)
        eng.extract_bytes = lambda src, expect="image": (
            datas.pop(0), "image/webp" if expect == "image" else "video/mp4", src)
        return eng

    def test_image_old_hash_skipped_then_new(self):
        import time as _t
        old, new = b"old-image-bytes", b"new-image-bytes"
        with tempfile.TemporaryDirectory() as tmp:
            eng = self._engine(tmp, [att("blob:old"), att("blob:new")],
                               [old, new])
            res = eng._generate_attached(
                "改图", "image", _t.monotonic() + 30, None, None, set(),
                exclude_hashes={hashlib.sha256(old).hexdigest()})
            with open(res["path"], "rb") as f:
                self.assertEqual(f.read(), new)
            self.assertEqual(res["_sha256"],
                             hashlib.sha256(new).hexdigest())

    def test_video_old_hash_skipped_then_new(self):
        import time as _t
        old, new = b"old-video", b"new-video"
        def vatt(src):
            a = att(src, tid="hatch-chat-attachment-presentation-video")
            a.update({"vSrc": src, "hasVideo": True})
            return a
        with tempfile.TemporaryDirectory() as tmp:
            eng = self._engine(tmp, [vatt("blob:vold"), vatt("blob:vnew")],
                               [old, new])
            res = eng._generate_attached(
                "改视频", "video", _t.monotonic() + 30, None, None, set(),
                exclude_hashes={hashlib.sha256(old).hexdigest()})
            with open(res["path"], "rb") as f:
                self.assertEqual(f.read(), new)
            self.assertEqual(res["kind"], "video")


if __name__ == "__main__":
    unittest.main()
