"""会话亲和：同一 session 优先复用同一账号的同一 Muse 对话。

状态落盘到 data/sessions.json。服务端自己记录 transcript，因此原账号额度
耗尽或失效时，可以把整段记录作为交接包发给新账号的新对话继续。

本模块只做纯状态逻辑，不碰浏览器和账号池，便于单元测试。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager

_THREAD_RE = re.compile(r"^/thread/[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# body 字段优先级（header 永远优先于 body）
_BODY_FIELDS = ("session_key", "session_id", "prompt_cache_key", "user")
_HEADER_FIELDS = ("x-session-id", "x-session-key")


def _env_int(key: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(key, "") or default))
    except ValueError:
        return default


def normalize_session_key(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or len(text) > 256 or _CONTROL_RE.search(text):
        return None
    return text


def resolve_session_key(headers=None, body=None) -> str | None:
    """header X-Session-Id 优先，其次 body 的 session_key/session_id/
    prompt_cache_key/user。headers 可为 dict 或 Starlette Headers；
    body 可为 dict 或带同名字段的对象。"""
    if headers is not None:
        lowered = {}
        try:
            items = headers.items()
        except AttributeError:
            items = []
        for name, value in items:
            lowered[str(name).lower()] = value
        for field in _HEADER_FIELDS:
            key = normalize_session_key(lowered.get(field))
            if key:
                return key
    if body is not None:
        for field in _BODY_FIELDS:
            value = body.get(field) if isinstance(body, dict) else getattr(body, field, None)
            key = normalize_session_key(value)
            if key:
                return key
    return None


def valid_thread_path(path) -> str | None:
    text = str(path or "").strip()
    if text == "/thread/new" or not _THREAD_RE.match(text):
        return None
    return text


def _norm_text(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _message_matches(stored: dict, incoming: dict) -> bool:
    if (stored.get("role") or "") != (incoming.get("role") or ""):
        return False
    a, b = _norm_text(stored.get("content")), _norm_text(incoming.get("content"))
    if a == b:
        return True
    # 客户端回放的 assistant 文本可能被截断/加了工具调用包装，容忍前缀关系
    if stored.get("role") == "assistant" and a and b:
        return a.startswith(b[:80]) or b.startswith(a[:80])
    return False


def incremental_messages(state: dict | None, messages: list[dict]):
    """与已存 chat_history 做前缀比对。

    返回 (delta, is_prefix)：is_prefix 为 True 时 delta 是新增消息；
    历史对不上时 delta 为全部 messages、is_prefix 为 False。
    """
    stored = (state or {}).get("chat_history") or []
    if not stored:
        return list(messages), False
    if len(messages) < len(stored):
        return list(messages), False
    for old, new in zip(stored, messages):
        if not _message_matches(old, new):
            return list(messages), False
    return list(messages[len(stored):]), True


def _format_entry(entry: dict) -> str:
    role = entry.get("role") or "user"
    kind = entry.get("kind") or "chat"
    label = {"user": "用户", "assistant": "助手", "system": "设定"}.get(role, role)
    if kind in ("image", "video"):
        label = "生图" if kind == "image" else "生视频"
        if role == "assistant":
            label += "结果"
        else:
            label += "提示词"
    text = str(entry.get("content") or "").strip()
    assets = entry.get("assets") or []
    lines = [f"【{label}】{text}"] if text else [f"【{label}】"]
    for asset in assets[-5:]:
        if isinstance(asset, dict):
            name = asset.get("filename") or ""
            url = asset.get("url") or ""
            # url 是 muse2api 本机媒体地址，新账号的 Muse 未必能打开，如实标注
            lines.append(f"  素材文件：{name}" + (f"（本机地址 {url}，可能无法直接打开）" if url else ""))
        elif asset:
            lines.append(f"  素材：{asset}")
    return "\n".join(lines)


def truncate_transcript(entries: list[dict], limit: int) -> str:
    """把 transcript 格式化并截断到 limit 字符：保留开头设定 + 最近轮次。"""
    parts = [_format_entry(e) for e in entries]
    full = "\n\n".join(parts)
    if len(full) <= limit:
        return full
    head_budget = max(200, limit // 4)
    tail_budget = max(200, limit - head_budget - 60)
    head = full[:head_budget].rstrip()
    tail = full[-tail_budget:].lstrip()
    omitted = len(full) - len(head) - len(tail)
    return f"{head}\n\n……（中间约 {omitted} 字已省略，保留开头设定与最近记录）……\n\n{tail}"


def build_handoff(state: dict | None, current_prompt: str, reason: str = "迁移",
                  limit: int | None = None) -> str:
    """交接包 + 当前请求，拼成新对话的第一条消息。"""
    limit = limit or _env_int("MUSE2API_SESSION_HANDOFF_CHARS", 30000)
    entries = (state or {}).get("transcript") or []
    history = truncate_transcript(entries, limit) if entries else "（无历史记录）"
    return (
        f"【对话交接】这是一个从其他对话{reason}过来的会话。下面是此前完整的对话与生成记录，"
        "请把它当作我们已经发生过的真实历史，记住其中的设定、角色、风格与结论；"
        "不要重新生成历史内容，不要复述这段交接说明，直接处理最后的当前请求。\n\n"
        f"—— 历史记录开始 ——\n{history}\n—— 历史记录结束 ——\n\n"
        f"【当前请求】\n{current_prompt}"
    )


class SessionStore:
    """data/sessions.json 的读写与会话级串行锁。"""

    def __init__(self, path: str, max_turns: int | None = None,
                 max_chars: int | None = None):
        self.path = path
        self.max_turns = max_turns or _env_int("MUSE2API_SESSION_MAX_TURNS", 40)
        self.max_chars = max_chars or _env_int("MUSE2API_SESSION_MAX_CHARS", 120000)
        self._lock = threading.RLock()
        self._session_locks: dict[str, threading.Lock] = {}
        self._data = self._load()

    # ---------- 持久化 ----------
    def _load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("sessions"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"sessions": {}}

    def _save_locked(self):
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    # ---------- 串行锁 ----------
    @contextmanager
    def locked(self, key: str):
        with self._lock:
            lock = self._session_locks.setdefault(self._hash(key), threading.Lock())
        with lock:
            yield

    # ---------- 状态读写 ----------
    def get(self, key: str) -> dict | None:
        with self._lock:
            state = self._data["sessions"].get(self._hash(key))
            return copy.deepcopy(state) if state else None

    def _ensure_locked(self, key: str) -> dict:
        hashed = self._hash(key)
        state = self._data["sessions"].get(hashed)
        if state is None:
            now = int(time.time())
            state = {
                "account_id": None,
                "thread_path": None,
                "transcript": [],
                "chat_history": [],
                "turns": 0,
                "thread_turns": 0,
                "thread_chars": 0,
                "migrations": 0,
                "created_at": now,
                "updated_at": now,
            }
            self._data["sessions"][hashed] = state
        return state

    def needs_rotation(self, state: dict | None) -> bool:
        if not state or not state.get("thread_path"):
            return False
        return (int(state.get("thread_turns") or 0) >= self.max_turns
                or int(state.get("thread_chars") or 0) >= self.max_chars)

    def _append_locked(self, state: dict, entries: list[dict]):
        for entry in entries:
            if not entry:
                continue
            state["transcript"].append(entry)
            state["thread_chars"] = int(state.get("thread_chars") or 0) + len(
                str(entry.get("content") or ""))
        # 落盘体积保护：只保留最近 300 条
        if len(state["transcript"]) > 300:
            state["transcript"] = state["transcript"][-300:]

    def _finish_locked(self, state: dict, account_id, thread_path, new_thread: bool):
        if account_id:
            state["account_id"] = account_id
        state["thread_path"] = valid_thread_path(thread_path)
        state["turns"] = int(state.get("turns") or 0) + 1
        if new_thread:
            state["thread_turns"] = 1
            # 新 thread 的字符计数从本轮起算，避免刚轮换就再次触发
            state["thread_chars"] = min(int(state.get("thread_chars") or 0), self.max_chars // 4)
        else:
            state["thread_turns"] = int(state.get("thread_turns") or 0) + 1
        state["updated_at"] = int(time.time())
        self._save_locked()

    def record_chat(self, key: str, messages: list[dict], assistant_text: str,
                    account_id, thread_path, new_thread: bool = False,
                    migrated: bool = False):
        """记录一轮文本对话：transcript 只追加增量，chat_history 存全量。"""
        with self._lock:
            state = self._ensure_locked(key)
            delta, is_prefix = incremental_messages(state, messages)
            entries = []
            for msg in (delta if is_prefix else messages):
                entries.append({"role": msg.get("role") or "user", "kind": "chat",
                                "content": str(msg.get("content") or "")})
            if assistant_text:
                entries.append({"role": "assistant", "kind": "chat",
                                "content": assistant_text})
            self._append_locked(state, entries)
            history = list(messages)
            if assistant_text:
                history.append({"role": "assistant", "content": assistant_text})
            state["chat_history"] = history[-200:]
            if migrated:
                state["migrations"] = int(state.get("migrations") or 0) + 1
            self._finish_locked(state, account_id, thread_path, new_thread)
            return copy.deepcopy(state)

    def record_media(self, key: str, kind: str, prompt: str, result: dict | None,
                     account_id, thread_path, new_thread: bool = False,
                     migrated: bool = False):
        with self._lock:
            state = self._ensure_locked(key)
            entries = [{"role": "user", "kind": kind, "content": prompt}]
            if result:
                asset = {}
                if result.get("filename"):
                    asset["filename"] = result["filename"]
                if result.get("url"):
                    asset["url"] = result["url"]
                entries.append({"role": "assistant", "kind": kind,
                                "content": "已生成" + ("视频" if kind == "video" else "图片"),
                                "assets": [asset] if asset else []})
            self._append_locked(state, entries)
            if migrated:
                state["migrations"] = int(state.get("migrations") or 0) + 1
            self._finish_locked(state, account_id, thread_path, new_thread)
            return copy.deepcopy(state)

    def apply_migration(self, key: str, new_account_id, new_thread_path):
        """仅更新绑定（供迁移成功后/测试用），不记 transcript。"""
        with self._lock:
            state = self._ensure_locked(key)
            state["account_id"] = new_account_id
            state["thread_path"] = valid_thread_path(new_thread_path)
            state["thread_turns"] = 0
            state["thread_chars"] = 0
            state["migrations"] = int(state.get("migrations") or 0) + 1
            state["updated_at"] = int(time.time())
            self._save_locked()
            return copy.deepcopy(state)
