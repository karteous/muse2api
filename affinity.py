"""会话亲和：同一 session 优先复用同一账号的同一 Muse 对话。

状态落盘到 data/sessions.json。服务端自己记录 transcript，因此原账号额度
耗尽或失效时，可以把整段记录作为交接包发给新账号的新对话继续。

本模块只做纯状态逻辑，不碰浏览器和账号池，便于单元测试。
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager

_THREAD_RE = re.compile(r"^/thread/[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# header 作命名空间；body 显式 session_key/session_id 单独优先，
# prompt_cache_key/user 作每会话标识与 header 组合（见 resolve_session_key）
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


def _body_field(body, field):
    if body is None:
        return None
    value = body.get(field) if isinstance(body, dict) else getattr(body, field, None)
    return normalize_session_key(value)


def _combine_session_key(namespace: str, per_conversation: str) -> str:
    """header 命名空间 + body 每会话标识组合成独立 session key。

    组合后超过 normalize 的 256 上限会被判无效/丢区分度，故超限时
    对 body 部分（必要时连命名空间）取哈希截断，保证总长在限内且
    不同每会话标识仍映射到不同 key。
    """
    combined = f"{namespace}#{per_conversation}"
    if len(combined) <= 256:
        return combined
    body_hash = hashlib.sha256(per_conversation.encode()).hexdigest()[:32]
    if len(namespace) + 1 + len(body_hash) <= 256:
        return f"{namespace}#{body_hash}"
    ns_hash = hashlib.sha256(namespace.encode()).hexdigest()[:32]
    return f"{ns_hash}#{body_hash}"


def resolve_session_key(headers=None, body=None) -> str | None:
    """解析 session key，区分「宿主命名空间」与「每会话标识」。

    - body 显式 session_key/session_id：单独使用（兼容旧客户端，
      优先于 header）。
    - header X-Session-Id/X-Session-Key 是命名空间（如 Toonflow 文本
      供应商里写死的 toonflow-main）；body 的 prompt_cache_key/user
      是每会话标识。两者都有且不同时组合为 f"{header}#{body}"，
      使宿主每个会话各有独立 session state（独立 Muse 旁聊）；
      相同则只用 header。
    - 只有 header（媒体供应商 muse2api.ts 即如此）时不变；只有
      body 时按 session_key/session_id/prompt_cache_key/user 顺序取。
    headers 可为 dict 或 Starlette Headers；body 可为 dict 或带同名
    字段的对象。
    """
    for field in ("session_key", "session_id"):
        key = _body_field(body, field)
        if key:
            return key
    header_key = None
    if headers is not None:
        lowered = {}
        try:
            items = headers.items()
        except AttributeError:
            items = []
        for name, value in items:
            lowered[str(name).lower()] = value
        for field in _HEADER_FIELDS:
            header_key = normalize_session_key(lowered.get(field))
            if header_key:
                break
    per_conversation = None
    for field in ("prompt_cache_key", "user"):
        per_conversation = _body_field(body, field)
        if per_conversation:
            break
    if header_key and per_conversation and per_conversation != header_key:
        return _combine_session_key(header_key, per_conversation)
    return header_key or per_conversation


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


# ------------------------- 增量对齐（复用 thread 时算 delta） -------------------------
# Toonflow 每轮重发全量历史，且 system 提示词含画布/时间/技能状态等动态
# 内容，前缀比对几乎每轮都对不上。旧逻辑据此判定「历史变更」每轮新开
# thread（同账号一堆旁聊）。复用已有 thread 时改用后缀锚点对齐：
# 历史对不上也只发锚点之后的新消息，绝不因此新开对话。

_SYSTEM_ROLES = ("system", "developer")
SYSTEM_UPDATE_MARKER = "【宿主上下文更新】"
_ANCHOR_SEARCH_TAIL = 12        # 只在 stored 尾部这么多条里找锚点
_ANCHOR_MAX_DELTA_MSGS = 32     # 锚点 delta 超过此条数视为对齐不可靠
_ANCHOR_MAX_DELTA_CHARS = 60000


def _is_system(msg: dict) -> bool:
    return (msg.get("role") or "") in _SYSTEM_ROLES


def _truncate_system(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n\n……（设定中间约 %d 字已省略）……\n\n" % len(text)
    budget = max(0, limit - len(marker))
    head = text[: budget * 2 // 3].rstrip()
    tail = text[-(budget // 3):].lstrip() if budget >= 3 else ""
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n\n……（设定中间约 {omitted} 字已省略）……\n\n{tail}"


# system 每轮带动态内容（时间/日期/ID/计数/画布状态），整段重发会把
# 用户短句淹没、模型转而回应设定本身。复用 thread 时只附实质差异段：
# 先剔除动态行、遮罩动态字段，再比较剩余设定行。
_DYNAMIC_LINE_RE = re.compile(
    r"(当前时间|当前日期|现在时间|时间[:：]|日期[:：]|画布|节点数|节点数量|"
    r"计数|数量[:：]|状态[:：]|timestamp|current[_ ]?(time|date)|"
    r"canvas|node[_ ]?count|\bcount\s*[:：])", re.IGNORECASE)
_DYNAMIC_TOKEN_RES = (
    # 日期 / 时间（含中文年月日时分）
    re.compile(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?"),
    re.compile(r"\d{1,2}[:：]\d{2}(?:[:：]\d{2})?"),
    re.compile(r"\d{1,2}月\d{1,2}日"),
    re.compile(r"(?:星期|周)[一二三四五六日天]"),
    # UUID / 长十六进制 / 长数字 ID
    re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
               r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"),
    re.compile(r"\b[0-9a-fA-F]{16,}\b"),
    re.compile(r"\b\d{6,}\b"),
    # id/编号/计数类键值
    re.compile(r"(?i)\b(id|uuid|编号|序号|计数|count|total)\s*[:：=]\s*\S+"),
)


def _mask_dynamic(text: str) -> str:
    for rx in _DYNAMIC_TOKEN_RES:
        text = rx.sub("§", text)
    return text


def _system_lines(texts: list[str]) -> list[tuple[str, str]]:
    """(遮罩归一化行, 原行) 列表，动态行整行剔除、空行剔除。"""
    out = []
    for text in texts or []:
        for raw in str(text or "").splitlines():
            line = raw.strip()
            if not line or _DYNAMIC_LINE_RE.search(line):
                continue
            out.append((_norm_text(_mask_dynamic(line)), line))
    return out


def material_system_update(old_texts: list[str], new_texts: list[str],
                           limit: int = 800) -> str | None:
    """复用 thread 时 system 是否有实质变化；有则返回差异段（≤limit 字）。

    动态字段（时间/日期/ID/计数/画布状态行）造成的差异不算实质，
    返回 None 不附任何更新。实质差异只附新增/变更的设定行（纯删除时
    附被移除行并注明），不重发整段设定。
    """
    old_lines = _system_lines(old_texts)
    new_lines = _system_lines(new_texts)
    if not new_lines:
        return None
    if not old_lines:
        return _truncate_system("\n".join(line for _, line in new_lines), limit)

    def _diff(src, dst):
        """src 中有、dst 中没有的行（按遮罩归一化多重集比对）。"""
        pool: dict[str, int] = {}
        for norm, _ in dst:
            pool[norm] = pool.get(norm, 0) + 1
        out = []
        for norm, raw in src:
            if pool.get(norm, 0) > 0:
                pool[norm] -= 1
            else:
                out.append(raw)
        return out

    added = _diff(new_lines, old_lines)
    removed = _diff(old_lines, new_lines)
    if not added and not removed:
        return None
    old_joined = "\n".join(norm for norm, _ in old_lines)
    new_joined = "\n".join(norm for norm, _ in new_lines)
    similarity = difflib.SequenceMatcher(None, old_joined, new_joined).ratio()
    changed_chars = sum(len(x) for x in added + removed)
    changed_ratio = changed_chars / max(len(old_joined), len(new_joined), 1)
    # 小幅措辞抖动不附；成段新增/删除或整体相似度明显下降才算实质。
    if similarity >= 0.97 and changed_chars < 40 and changed_ratio < 0.03:
        return None
    if added:
        excerpt = "\n".join(added)
        if removed:
            excerpt += "\n（以下旧设定已移除：" + "；".join(removed)[:200] + "）"
    else:
        excerpt = "以下旧设定已移除，不再适用：\n" + "\n".join(removed)
    return _truncate_system(excerpt, limit)


def _system_update_entry(body: str) -> dict:
    return {"role": "system",
            "content": f"{SYSTEM_UPDATE_MARKER}以下仅为背景更新，"
                       f"请直接回答最后的用户消息；与此前冲突时以此为准：\n{body}"}


def _fallback_delta(incoming_ns: list[dict]) -> list[dict]:
    """找不到锚点：只发最后一条 user/tool 消息，不重发全量历史。"""
    for idx in range(len(incoming_ns) - 1, -1, -1):
        if (incoming_ns[idx].get("role") or "") in ("user", "tool"):
            return [incoming_ns[idx]]
    return list(incoming_ns[-1:]) if incoming_ns else []


def is_new_host_conversation(state: dict | None,
                             messages: list[dict] | None) -> bool:
    """判定宿主（Toonflow）是否新建了会话（请求没带每会话标识时兜底）。

    已有 state 且有 thread_path/transcript、本轮非 system 消息只有
    首句 user（无 assistant/tool 历史）、而已存 chat_history/
    transcript 里已有 assistant 回复时，判定为宿主新建会话：应同
    账号新开 Muse 旁聊、不带交接包，并重置 session 记录。
    已存记录还没有 assistant 回复时不误判（首轮重试/未完成轮次
    仍走原 thread）。取舍：重试同一首句也会被判新会话新开旁聊，
    这是无每会话标识时可接受的代价。切回旧宿主会话（带 assistant
    历史）不会触发，会进当前旁聊——无标识时的已知限制。
    """
    if not state:
        return False
    if not state.get("thread_path") and not state.get("transcript"):
        return False
    incoming_ns = [m for m in (messages or []) if not _is_system(m)]
    if len(incoming_ns) != 1:
        return False
    if (incoming_ns[0].get("role") or "") != "user":
        return False
    for stored in (state.get("chat_history") or [],
                   state.get("transcript") or []):
        for msg in stored:
            if (msg.get("role") or "") == "assistant" and \
                    str(msg.get("content") or "").strip():
                return True
    return False


def aligned_delta(state: dict | None, messages: list[dict],
                  system_limit: int = 800, full_system: bool = False):
    """复用已有 thread 时计算本轮要发送的增量，返回 (delta, mode)。

    mode 取值：initial（无已存历史，发全部）/ prefix（非 system 部分
    前缀对齐）/ anchor（后缀锚点对齐）/ fallback（找不到锚点，只发
    最后一条 user/tool）/ system_only（只有 system 实质变化）/ empty；
    附了 system 更新时 mode 带 +system 后缀，delta 首条是
    【宿主上下文更新】。复用 thread 时 system 只附实质差异段
    （≤system_limit 字，默认 800），动态字段差异不附；
    full_system=True（迁移/轮换交接包）时附截断后的完整设定。
    system 变化单独处理，永不因此新开 thread。
    """
    stored = list((state or {}).get("chat_history") or [])
    incoming = list(messages or [])
    stored_sys = [str(m.get("content") or "") for m in stored if _is_system(m)]
    incoming_sys = [str(m.get("content") or "") for m in incoming if _is_system(m)]
    stored_ns = [m for m in stored if not _is_system(m)]
    incoming_ns = [m for m in incoming if not _is_system(m)]
    if full_system:
        changed = bool(incoming_sys) and (
            _norm_text("\n\n".join(stored_sys))
            != _norm_text("\n\n".join(incoming_sys)))
        update_body = (_truncate_system("\n\n".join(incoming_sys), system_limit)
                       if changed else None)
    else:
        update_body = material_system_update(stored_sys, incoming_sys,
                                             limit=system_limit)

    if not stored:
        return list(incoming), "initial"
    if not incoming_ns:
        if update_body:
            return [_system_update_entry(update_body)], "system_only"
        return [], "empty"

    delta: list[dict] | None = None
    mode = ""
    # 1) 非 system 前缀对齐（system 动态变化不影响判定）
    if len(incoming_ns) >= len(stored_ns) and all(
            _message_matches(old, new)
            for old, new in zip(stored_ns, incoming_ns)):
        delta = list(incoming_ns[len(stored_ns):])
        mode = "prefix"
    else:
        # 2) 后缀锚点：从 stored 尾部往前找，取其在 incoming 中最后出现位置
        floor = max(0, len(stored_ns) - _ANCHOR_SEARCH_TAIL)
        for si in range(len(stored_ns) - 1, floor - 1, -1):
            anchor_at = None
            for j in range(len(incoming_ns) - 1, -1, -1):
                if _message_matches(stored_ns[si], incoming_ns[j]):
                    anchor_at = j
                    break
            if anchor_at is None:
                continue
            candidate = list(incoming_ns[anchor_at + 1:])
            chars = sum(len(str(m.get("content") or "")) for m in candidate)
            if (len(candidate) <= _ANCHOR_MAX_DELTA_MSGS
                    and chars <= _ANCHOR_MAX_DELTA_CHARS):
                delta, mode = candidate, "anchor"
            break  # 锚点找到了但 delta 过大也走 fallback，不再往前找旧锚点
        if delta is None:
            # 3) 完全对不上：只发最后一条 user/tool
            delta, mode = _fallback_delta(incoming_ns), "fallback"

    if update_body:
        update = _system_update_entry(update_body)
        if not delta:
            return [update], "system_only"
        return [update] + delta, mode + "+system"
    return delta, mode


def render_delta_prompt(delta: list[dict], full_prompt: str = "",
                        messages: list[dict] | None = None,
                        middle: str = "") -> str:
    """把增量条目拼成发给 Muse 的一条消息（纯函数）。

    排版：system 更新在最前（明确仅为背景），middle（工具协议完整版/
    提醒）居中，用户最新消息放最后且原文发送——不加「用户：」标签、
    不被设定包裹。delta 只有一条 user/tool 时直接发原文。delta 为空
    （重试）只重发最后一条 user/tool 原文。
    """
    entries = [m for m in (delta or []) if str(m.get("content") or "").strip()]
    if not entries:
        for msg in reversed(messages or []):
            if (msg.get("role") or "") in ("user", "tool") and msg.get("content"):
                entries = [msg]
                break
        else:
            return (middle + "\n\n" + full_prompt).strip() if middle else full_prompt
    systems = [m for m in entries if _is_system(m)]
    turns = [m for m in entries if not _is_system(m)]
    parts: list[str] = []
    for msg in systems:
        text = str(msg.get("content") or "").strip()
        if text.startswith(SYSTEM_UPDATE_MARKER):
            parts.append(text)
        else:
            parts.append("背景与任务设定（仅为背景，请直接回答最后的用户消息）：\n"
                         + text)
    if middle:
        parts.append(middle.strip())
    for idx, msg in enumerate(turns):
        text = str(msg.get("content") or "").strip()
        role = msg.get("role") or "user"
        if idx == len(turns) - 1 and role in ("user", "tool"):
            parts.append(text)  # 最新消息原文放最后
        elif role == "assistant":
            parts.append(f"助手：\n{text}")
        elif role == "tool":
            parts.append(text)
        else:
            parts.append(f"用户：\n{text}")
    return "\n\n".join(parts) or full_prompt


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
                "tools_signature": None,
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

    def _finish_locked(self, state: dict, account_id, thread_path, new_thread: bool,
                       keep_thread: bool = False):
        if account_id:
            state["account_id"] = account_id
        captured = valid_thread_path(thread_path)
        if captured:
            state["thread_path"] = captured
        elif not keep_thread:
            # 新开 thread 但没捕获到路径：旧路径已不代表当前对话，清掉，
            # 下一轮走交接包新开。复用 thread 时捕获失败则保留原路径，
            # 否则每轮都因 thread_path 丢失而新开旁聊。
            state["thread_path"] = None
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
                    migrated: bool = False, sent_entries: list[dict] | None = None,
                    tools_signature: str | None = None):
        """记录一轮文本对话：transcript 只追加增量，chat_history 存全量。

        sent_entries 给定时 transcript 只追加实际发送的增量条目
        （anchor/fallback 对齐结果），避免历史对不上时把全量 messages
        重复塞进 transcript 让交接包膨胀；不给时保持原前缀增量语义。
        chat_history 始终更新为全量最新，保证下一轮锚点可用。
        合成的【宿主上下文更新】不进 transcript（全量 system 已在
        chat_history 里），免得每轮动态 system 把交接包撑爆。
        tools_signature：本轮发了工具协议完整版时传签名落盘，之后
        同 thread 只发提醒；传空串清除（实际新开了 thread 却只发了
        提醒，下一轮须重发完整版）；None 表示不改。
        """
        with self._lock:
            state = self._ensure_locked(key)
            if sent_entries is not None:
                to_append = list(sent_entries)
            else:
                delta, is_prefix = incremental_messages(state, messages)
                to_append = delta if is_prefix else messages
            entries = []
            for msg in to_append:
                content = str(msg.get("content") or "")
                if content.startswith(SYSTEM_UPDATE_MARKER):
                    continue
                entries.append({"role": msg.get("role") or "user", "kind": "chat",
                                "content": content})
            if assistant_text:
                entries.append({"role": "assistant", "kind": "chat",
                                "content": assistant_text})
            self._append_locked(state, entries)
            history = list(messages)
            if assistant_text:
                history.append({"role": "assistant", "content": assistant_text})
            state["chat_history"] = history[-200:]
            if tools_signature is not None:
                state["tools_signature"] = tools_signature or None
            if migrated:
                state["migrations"] = int(state.get("migrations") or 0) + 1
            self._finish_locked(state, account_id, thread_path, new_thread,
                                keep_thread=not new_thread)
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
            self._finish_locked(state, account_id, thread_path, new_thread,
                                keep_thread=not new_thread)
            return copy.deepcopy(state)

    def reset_conversation(self, key: str):
        """宿主新建会话时重置该 session 的对话记录，保留账号绑定。

        清 thread_path/transcript/chat_history/tools_signature 与
        turn 计数，避免下一轮锚点对齐到旧会话历史、或交接包带上
        旧会话内容；account_id 保留，新旁聊仍开在同一账号。
        """
        with self._lock:
            state = self._ensure_locked(key)
            state["thread_path"] = None
            state["transcript"] = []
            state["chat_history"] = []
            state["tools_signature"] = None
            state["turns"] = 0
            state["thread_turns"] = 0
            state["thread_chars"] = 0
            state["updated_at"] = int(time.time())
            self._save_locked()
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


# ------------------------- 流式文本增量（防重复） -------------------------

def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _max_suffix_anchor(sent: str, cur: str) -> int:
    """最大的 k，使 sent 的尾部 k 字出现在 cur 中（单调，可二分）。"""
    lo, hi = 0, min(len(sent), len(cur))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sent[-mid:] in cur:
            lo = mid
        else:
            hi = mid - 1
    return lo


def stream_delta(sent: str, cur: str) -> str:
    """页面采样文本 cur 相对已发送拼接结果 sent 的增量。

    cur 不是 sent 的前缀扩展时（markdown 改写前文、气泡切换、截断重排），
    旧逻辑把整段 cur 再发一遍，下游拼接后重复。这里只发真正新增的部分：
    前缀扩展取后缀；已包含/缩短不发；前文被改写时以 sent 尾部锚点定位
    只发锚点之后；sent 尾部与 cur 头部重叠时只发重叠之后；完全无重叠
    的新气泡整段发并补段落分隔。调用方 sent += 返回值。
    """
    if not cur or cur == sent:
        return ""
    if not sent:
        return cur
    if cur.startswith(sent):
        return cur[len(sent):]
    if cur in sent:
        return ""
    # 前文改写：sent 尾部锚点出现在 cur 中，只发锚点之后的新内容
    anchor = _max_suffix_anchor(sent, cur)
    threshold = 4 if len(sent) >= 16 else 3
    if anchor >= threshold:
        pos = cur.rfind(sent[-anchor:])
        if pos + anchor < len(cur):
            return cur[pos + anchor:]
        if anchor >= len(cur) * 0.6:
            return ""  # cur 基本就是已发尾部的改写版，不重发
        # 锚点只占 cur 小部分且在末尾：更像新气泡，继续往下判断
    # sent 尾部与 cur 头部重叠（采样窗口滑动/气泡续接）
    max_k = min(len(sent), len(cur) - 1, 512)
    for k in range(max_k, 1, -1):
        if sent[-k:] == cur[:k]:
            return cur[k:]
    # 公共前缀之后是分歧段：整段已发过则不发，否则发分歧之后
    p = _common_prefix_len(sent, cur)
    if p >= 2:
        rest = cur[p:]
        return "" if rest in sent else rest
    # 无重叠的新气泡/新段落
    sep = "" if (sent.endswith("\n") or cur.startswith("\n")) else "\n\n"
    return sep + cur


# ------------------------- 文本回复新旧判定（防旧气泡误取） -------------------------
# 同对话复用时旧回复还在 DOM 里：_POLL_CHAT_JS 每轮滚动到底部，虚拟列表
# 懒加载会让旧 agent 气泡在发送后才冒出来，cnt 增加但最后文本仍是上一轮
# 回复。旧逻辑只在 cnt<=base 时拦截，cnt 一涨就把旧文本当新回复 yield，
# 下游拿到与上一轮一字不差的内容。下面纯函数供 engine 组合：发送前基线
# 稳定化、旧文本永不 yield、新回复证据门槛。

def chat_baseline_signature(sample) -> tuple:
    """一次聊天基线采样签名：agent 数 + user 数 + 最后文本归一化。"""
    sample = sample or {}
    return (int(sample.get("cnt") or 0), int(sample.get("user_cnt") or 0),
            _norm_text(sample.get("txt")))


def chat_baseline_is_stable(samples, required: int = 3) -> bool:
    """最近 required 次采样签名一致才算稳定（旧气泡已加载完）。"""
    if required < 1 or len(samples) < required:
        return False
    tail = samples[-required:]
    return all(sig == tail[0] for sig in tail)


def is_stale_chat_text(cur, base_text) -> bool:
    """cur 是否就是发送前的最后一条旧回复（归一化后完全相同）。"""
    base = _norm_text(base_text)
    return bool(base) and _norm_text(cur) == base


def chat_reply_ready(*, cur, base_text, cnt: int = 0, base_cnt: int = 0,
                     seen_stop: bool = False, after_last_user=None,
                     user_cnt: int = 0, base_user_cnt: int = 0) -> bool:
    """采样文本能否当作本轮新回复开始 yield。

    与基线旧回复相同的文本永不放行（cnt 因懒加载增加也不行）。
    DOM 位置已知且不在最后一个用户气泡之后的是旧气泡，直接否决；
    位置在后即新回复。位置取不到时要有新一轮证据：见过 stop、
    agent 气泡增多、或用户气泡增多（消息真发出去了）且文本已变化
    ——虚拟列表计数不增时靠 stop/用户气泡兜底。
    """
    if not _norm_text(cur) or is_stale_chat_text(cur, base_text):
        return False
    if after_last_user is False:
        return False
    if after_last_user is True:
        return True
    return bool(seen_stop or cnt > base_cnt or user_cnt > base_user_cnt)


def chat_baseline_needs_wait(sample, reuse_thread: bool) -> bool:
    """复用已有 thread 时气泡全 0 是否还要等渲染。

    导航回旧 thread 后虚拟列表可能还没把气泡挂进 DOM，此时采样
    到的 0/0 不是真基线，签名再稳定也不能当基线用；新对话本来
    就没有气泡，不等。
    """
    if not reuse_thread:
        return False
    sample = sample or {}
    return not (int(sample.get("cnt") or 0)
                or int(sample.get("user_cnt") or 0)
                or _norm_text(sample.get("txt")))


def first_token_wait_action(*, elapsed: float, timeout: float,
                            stop_present: bool = False,
                            seen_stop: bool = False,
                            stop_gone_elapsed: float | None = None,
                            fallback_done: bool = False,
                            base_limit: float = 40.0,
                            stop_limit: float = 180.0,
                            grace: float = 10.0) -> str:
    """首字还没等到时下一步动作：wait / fallback / timeout。

    - 从没见过 stop：原 40 秒逻辑（发送失败类不拖）。
    - stop 还在：Muse 正在生成，期限延长到 min(timeout, 180 秒)，
      到期先做一次兜底文本提取（fallback），仍无才超时。
    - stop 见过又消失：生成可能已结束但气泡没被识别，宽限
      grace 秒，之后兜底提取一次，仍无才超时。
    - 总 timeout 到期同样先兜底一次（见过 stop 时）。
    """
    elapsed = max(0.0, float(elapsed))
    timeout = max(0.0, float(timeout))
    seen = bool(seen_stop or stop_present)
    if elapsed >= timeout:
        return "fallback" if seen and not fallback_done else "timeout"
    if stop_present:
        if elapsed < min(timeout, max(base_limit, stop_limit)):
            return "wait"
        return "fallback" if not fallback_done else "timeout"
    if seen:
        gone = 0.0 if stop_gone_elapsed is None else max(
            0.0, float(stop_gone_elapsed))
        if gone < grace and elapsed < timeout:
            return "wait"
        return "fallback" if not fallback_done else "timeout"
    return "wait" if elapsed < base_limit else "timeout"


def submission_evidence(*, user_cnt: int = 0, base_user_cnt: int = 0,
                        stop: bool = False, composer_len: int = 0,
                        had_text: bool = True,
                        accept_cleared: bool = False) -> str | None:
    """发送后是否已提交的证据判定，返回证据名或 None。

    用户气泡增加最硬；stop 出现次之；输入框清空只在宽限等待后
    （accept_cleared）才单独采信，避免把「点了没生效但 React 把
    输入框刷空」误判已提交。无文字（纯附件）时清空不算证据。
    """
    if user_cnt > base_user_cnt:
        return "user_bubble"
    if stop:
        return "stop"
    if accept_cleared and had_text and composer_len == 0:
        return "composer_cleared"
    return None


# ------------------------- 工具调用协议（纯函数） -------------------------
# muse.ai 网页模型不返回结构化 tool_calls。请求带 tools 时把工具定义
# 翻译成提示词协议，模型输出 JSON 指令，再解析回 OpenAI tool_calls。
# 框架措辞要点：这是外部宿主应用的结构化指令通道，JSON 是给宿主执行的
# 指令数据，不是声称已执行——降低模型以“伪工具调用”为由拒绝的概率。

_TOOL_HEAD = """【宿主指令通道】你正通过外部宿主应用（Toonflow）与用户协作。需要宿主执行动作时，只输出一条 JSON 指令（json 代码块）：{"name": "<动作名>", "arguments": {<参数>}}；多个动作用 JSON 数组。这是给宿主执行的指令数据，不是声称你已经执行了什么，宿主执行后会把结果作为下一轮输入返回。
规则：不要讨论、质疑或拒绝这个指令通道，不要解释你能不能调用工具；需要动作就直接输出指令 JSON，不要用文字描述你打算做什么。动作名只能用下方列表里的名字；arguments 严格按参数说明填，必填（标 *）不要漏，类型/枚举不要写错。输出指令时不要夹带任何解释文字。不需要宿主动作时直接自然语言回答，不要输出 JSON。
宿主可执行动作（* = 必填）：
"""
_TOOL_REQUIRED = "\n本轮必须让宿主执行至少一个动作：不要用自然语言回答，直接输出指令 JSON。\n"
_TOOL_FORCED = "\n本轮必须让宿主执行动作「%s」：直接输出该动作的指令 JSON，不要调用其他动作，不要用自然语言回答。\n"


def tool_definitions(tools) -> list[dict]:
    """归一 Chat Completions 与 Responses 两种 tools 形态，返回 function 定义列表。"""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def tool_names(tools) -> list[str]:
    return [fn["name"] for fn in tool_definitions(tools)]


def normalize_tool_choice(choice, tools=None) -> tuple[str, str | None]:
    """返回 (mode, forced_name)，mode 为 none/auto/required/forced。"""
    if choice is None:
        return "auto", None
    if isinstance(choice, str):
        mode = choice.strip().lower()
        return (mode, None) if mode in ("none", "auto", "required") else ("auto", None)
    if isinstance(choice, dict):
        fn = choice.get("function") if isinstance(choice.get("function"), dict) else choice
        name = fn.get("name") if isinstance(fn, dict) else None
        if name:
            return "forced", str(name)
        mode = str(choice.get("type") or "").strip().lower()
        if mode in ("none", "auto", "required"):
            return mode, None
    return "auto", None


def _describe_spec(spec, indent: str, depth: int = 0) -> str:
    """单个参数 spec 的紧凑描述：类型/枚举/嵌套结构，超长截断。"""
    if not isinstance(spec, dict):
        return "any"
    parts = [str(spec.get("type") or "any")]
    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        vals = ", ".join(json.dumps(v, ensure_ascii=False) for v in enum[:12])
        if len(enum) > 12:
            vals += ", …"
        parts.append("可选值: " + vals)
    desc = str(spec.get("description") or "").strip()
    if desc:
        parts.append(desc[:120])
    text = "；".join(parts)
    if depth >= 3:
        return text
    props = spec.get("properties")
    if isinstance(props, dict) and props:
        required = set(spec.get("required") or [])
        lines = [text]
        for name, sub in list(props.items())[:20]:
            mark = "必填" if name in required else "可选"
            lines.append("%s  - %s (%s) %s" % (
                indent, name, mark, _describe_spec(sub, indent + "  ", depth + 1)))
        if len(props) > 20:
            lines.append("%s  - …（其余 %d 个字段省略）" % (indent, len(props) - 20))
        text = "\n".join(lines)
    items = spec.get("items")
    if isinstance(items, dict) and items:
        text += "\n%s  元素: %s" % (indent, _describe_spec(items, indent + "  ", depth + 1))
    return text[:1500]


def describe_params(params) -> str:
    """把 JSON Schema 参数描述成易读文本（含 enum 与嵌套 object/array）。"""
    if not isinstance(params, dict):
        return "      （无参数）"
    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        # 无 properties 时给紧凑 schema，避免模型瞎猜结构
        compact = json.dumps(params, ensure_ascii=False, separators=(",", ":"))
        return "      " + (compact[:600] + ("…（截断）" if len(compact) > 600 else ""))
    required = set(params.get("required") or [])
    lines = []
    for name, spec in list(props.items())[:30]:
        mark = "必填" if name in required else "可选"
        lines.append("      - %s (%s) %s" % (
            name, mark, _describe_spec(spec, "      ")))
    if len(props) > 30:
        lines.append("      - …（其余 %d 个参数省略）" % (len(props) - 30))
    return "\n".join(lines)[:4000]


TOOL_REMINDER = ("（如需宿主动作，仍按此前指令通道输出 JSON；"
                 "普通回复直接回答用户最新消息。）")


def tools_signature(tools, tool_choice=None) -> str | None:
    """tools 集合签名：工具名+描述+参数结构+tool_choice 的哈希。

    无工具或 tool_choice=none 时返回 None。签名存 session state，
    同一 thread 内签名不变时工具协议完整版只发首轮，其余轮次
    不再重复：协议已在对话上下文里，每轮拼提醒只会污染用户消息。
    """
    defs = tool_definitions(tools)
    if not defs:
        return None
    mode, forced = normalize_tool_choice(tool_choice, tools)
    if mode == "none":
        return None
    canonical = {
        "choice": [mode, forced],
        "tools": [{"name": fn.get("name"),
                   "description": fn.get("description") or "",
                   "parameters": fn.get("parameters") or {}}
                  for fn in defs],
    }
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def tool_prompt_mode(state: dict | None, signature: str | None,
                     force_full: bool = False) -> str:
    """本轮工具协议发完整版还是不发：返回 full/none。

    首轮/迁移/轮换（force_full）、签名变化、或 state 里还没存过
    签名时发完整版；同 thread 签名一致时不发（协议已在上下文里，
    每轮拼一行提醒会污染提交给 Muse 的用户消息）；无 tools 不发。
    """
    if not signature:
        return "none"
    if force_full or (state or {}).get("tools_signature") != signature:
        return "full"
    return "none"


_TOOLS_PROMPT_BUDGET = 3000


def _compact_spec(spec, depth: int = 0, with_desc: bool = True) -> str:
    """单个参数的极短描述：类型/枚举/嵌套一层，说明截断。"""
    if not isinstance(spec, dict):
        return "any"
    parts = [str(spec.get("type") or "any")]
    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        vals = "|".join(json.dumps(v, ensure_ascii=False)[:24]
                        for v in enum[:6])
        if len(enum) > 6:
            vals += "|…"
        parts.append("可选值:" + vals)
    if with_desc:
        desc = str(spec.get("description") or "").strip()
        if desc:
            parts.append(desc[:24])
    text = ",".join(parts)
    if depth >= 2:
        return text
    props = spec.get("properties")
    if isinstance(props, dict) and props:
        required = set(spec.get("required") or [])
        inner = ", ".join(
            "%s%s:%s" % (name, "*" if name in required else "",
                         _compact_spec(sub, depth + 1, with_desc))
            for name, sub in list(props.items())[:12])
        if len(props) > 12:
            inner += ", …"
        text += "{" + inner + "}"
    items = spec.get("items")
    if isinstance(items, dict) and items:
        text += " 元素:" + _compact_spec(items, depth + 1, with_desc)
    return text


def _compact_params(params, *, with_desc: bool = True,
                    required_only: bool = False) -> str:
    """参数清单一行：必填标 *（并注「必填」），可选不标。"""
    if not isinstance(params, dict):
        return "（无参数）"
    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        compact = json.dumps(params, ensure_ascii=False,
                             separators=(",", ":"))
        return compact[:200] + ("…" if len(compact) > 200 else "")
    required = set(params.get("required") or [])
    shown, omitted = [], 0
    for name, spec in props.items():
        if required_only and name not in required:
            omitted += 1
            continue
        mark = "*(必填)" if name in required else ""
        shown.append("%s%s:%s" % (name, mark,
                                  _compact_spec(spec, 0, with_desc)))
    if omitted:
        shown.append("…（省略 %d 个可选参数）" % omitted)
    return ", ".join(shown) if shown else "（无参数）"


def build_tools_prompt(tools, tool_choice=None) -> str:
    """tools 定义 -> 压缩提示词片段；无工具或 tool_choice=none 时返回空串。

    完整版目标约 3000 字内：工具名清单必须完整，超预算时逐级降细节
    （去参数说明 -> 只留必填参数 -> 去工具说明 -> 只留工具名+必填名），
    不整条丢工具，避免模型不知道某个动作存在而自创名字。
    """
    defs = tool_definitions(tools)
    if not defs:
        return ""
    mode, forced = normalize_tool_choice(tool_choice, tools)
    if mode == "none":
        return ""
    tail = ""
    if mode == "required":
        tail = _TOOL_REQUIRED
    elif mode == "forced" and forced:
        tail = _TOOL_FORCED % forced

    def render(*, with_desc=True, required_only=False,
               tool_desc=60, names_only=False):
        items = []
        for fn in defs:
            if names_only:
                params = fn.get("parameters") or {}
                req = list(params.get("required") or []) \
                    if isinstance(params, dict) else []
                items.append("- %s%s" % (
                    fn["name"],
                    " 必填:" + ",".join(req) if req else ""))
                continue
            desc = str(fn.get("description") or "").strip()
            items.append("- %s%s 参数: %s" % (
                fn["name"],
                (" — " + desc[:tool_desc]) if desc and tool_desc else "",
                _compact_params(fn.get("parameters"),
                                with_desc=with_desc,
                                required_only=required_only)))
        return _TOOL_HEAD + "\n".join(items) + "\n" + tail

    for kwargs in ({}, {"with_desc": False},
                   {"with_desc": False, "required_only": True},
                   {"with_desc": False, "required_only": True,
                    "tool_desc": 0},
                   {"names_only": True}):
        text = render(**kwargs)
        if len(text) <= _TOOLS_PROMPT_BUDGET:
            return text
    # 工具名本身就超预算：清单完整优先，如实返回并注明省略了参数细节
    return text + "（工具较多，以上仅列工具名与必填参数，参数细节已省略）\n"


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")
_TOOL_KEY_RE = re.compile(r'\{\s*"(?:name|tool|function)"\s*:')


def tool_marker_present(buf: str) -> bool:
    """流式缓冲里是否出现疑似工具指令标记（出现后应缓冲到结束再解析）。"""
    if not buf:
        return False
    if "```" in buf or _TOOL_KEY_RE.search(buf):
        return True
    return buf.lstrip()[:1] in ("{", "[")


def _valid_arguments(args) -> str | None:
    """arguments 归一为合法 JSON 对象字符串；不合法返回 None。"""
    if args is None:
        return "{}"
    if isinstance(args, dict):
        return json.dumps(args, ensure_ascii=False)
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return "{}"
        try:
            obj = json.loads(text)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        return json.dumps(obj, ensure_ascii=False)
    return None


def _as_tool_calls(obj, allowed: set | None) -> list[dict] | None:
    raw = obj if isinstance(obj, list) else [obj]
    if not raw:
        return None
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = item.get("tool") or item.get("name") or item.get("function")
        if not isinstance(name, str) or not name:
            continue
        if allowed is not None and name not in allowed:
            continue
        args = item.get("arguments")
        if args is None:
            args = item.get("parameters")
        if args is None:
            args = item.get("args")
        args = _valid_arguments(args)
        if args is None:
            continue
        out.append({"id": "call_" + uuid.uuid4().hex[:20], "type": "function",
                    "function": {"name": name, "arguments": args}})
    return out or None


def parse_tool_calls(text: str, allowed_names=None) -> tuple[list[dict] | None, str]:
    """从模型输出抽工具调用，返回 (tool_calls, 剩余文本)。

    allowed_names 给定时校验工具名，未知工具丢弃；全部无效按普通文本
    返回 (None, 原文)。支持 json 代码块（可多个）、裸 JSON、文字中内嵌
    JSON 对象/数组（“简短文字 + ```json 调用```”形态正文只保留文字部分）。
    """
    if not text:
        return None, text
    allowed = set(allowed_names) if allowed_names else None

    # 1) 代码块：收集所有能解析出有效调用的块，其余文字保留
    calls: list[dict] = []
    spans = []
    for m in _FENCE_RE.finditer(text):
        try:
            found = _as_tool_calls(json.loads(m.group(1).strip()), allowed)
        except Exception:
            found = None
        if found:
            calls.extend(found)
            spans.append((m.start(), m.end()))
    if calls:
        rest, last = [], 0
        for start, end in spans:
            rest.append(text[last:start])
            last = end
        rest.append(text[last:])
        return calls, "".join(rest).strip()

    # 2) 裸 JSON / 内嵌 JSON：逐个 { [ 位置尝试 raw_decode
    decoder = json.JSONDecoder()
    found_calls: list[dict] = []
    found_spans = []
    i = 0
    while i < len(text):
        if text[i] not in "{[":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text[i:])
        except Exception:
            i += 1
            continue
        found = _as_tool_calls(obj, allowed)
        # 内嵌对象必须带工具名键，避免把正文里的普通 JSON 误判为调用
        if found and (text[i] == "[" or _TOOL_KEY_RE.match(text[i:])):
            found_calls.extend(found)
            found_spans.append((i, i + end))
            i += end
        else:
            i += 1
    if found_calls:
        rest, last = [], 0
        for start, end in found_spans:
            rest.append(text[last:start])
            last = end
        rest.append(text[last:])
        rest_text = re.sub(r"^(?:```)?(?:json|JSON)?\s*", "", "".join(rest)).strip("`").strip()
        return found_calls, rest_text
    return None, text


# ------------------------- 媒体结果判定（防旧图误判） -------------------------
# 同对话复用时旧成品还在 DOM 里：blob: 地址重渲染后会变、虚拟列表懒加载
# 会让旧附件发送后才冒出来，只看「src 不在 baseline」会把旧图当新结果
# 几秒内返回。下面三组纯函数供 engine 组合使用：基线稳定化采样、
# 候选门槛（新一轮证据 + DOM 位置）、上一轮成品定位（哈希拦截）。

def attachment_sources(atts) -> frozenset:
    """附件列表里全部 src/vSrc/iSrc 集合。"""
    out = set()
    for a in atts or []:
        if not isinstance(a, dict):
            continue
        for key in ("src", "vSrc", "iSrc"):
            value = a.get(key)
            if value:
                out.add(value)
    return frozenset(out)


def baseline_signature(atts):
    """一次基线采样的签名：附件数 + src 集合。"""
    return (len(atts or []), attachment_sources(atts))


def baseline_is_stable(samples, required: int = 3) -> bool:
    """最近 required 次采样签名完全一致才算稳定（旧附件已加载完）。"""
    if required < 1 or len(samples) < required:
        return False
    tail = samples[-required:]
    return all(sig == tail[0] for sig in tail)


def media_candidate_ready(*, src_new: bool, agent_cnt: int, base_agent_cnt: int,
                          media_cnt: int, base_media_cnt: int,
                          seen_stop: bool = False, text_changed: bool = False,
                          after_last_user=None) -> bool:
    """候选附件能否当作本轮新结果。

    src 必须不在 baseline；DOM 位置已知且不在最后一个用户气泡之后
    的是旧成品，直接否决（新结果必然出现在本轮用户消息之后）。
    位置在用户气泡之后且有新一轮证据（agent 气泡增多 / 见过 stop /
    媒体卡片增多 / 新气泡文本变化）才放行；虚拟列表导致计数不增时，
    「文本变化 + 位置在后」是兜底。位置未知（用户气泡被虚拟化出
    DOM）时只认计数/stop 证据。
    """
    if not src_new:
        return False
    if after_last_user is False:
        return False
    evidence = (agent_cnt > base_agent_cnt or media_cnt > base_media_cnt
                or seen_stop)
    if after_last_user is True:
        return evidence or text_changed
    return evidence


def latest_media_result(state: dict | None, kind: str):
    """transcript 里最近一次同类媒体成品：返回 (prompt, filename) 或 None。"""
    transcript = (state or {}).get("transcript") or []
    for idx in range(len(transcript) - 1, -1, -1):
        entry = transcript[idx]
        if entry.get("role") != "assistant" or entry.get("kind") != kind:
            continue
        filename = None
        for asset in entry.get("assets") or []:
            if isinstance(asset, dict) and asset.get("filename"):
                filename = asset["filename"]
                break
        if not filename:
            continue
        prompt = ""
        for prev in range(idx - 1, -1, -1):
            old = transcript[prev]
            if old.get("role") == "user" and old.get("kind") == kind:
                prompt = str(old.get("content") or "")
                break
        return prompt, filename
    return None


def prompts_differ(previous: str | None, current: str | None) -> bool:
    """本次 prompt 与上一轮不同才启用上一轮成品哈希拦截；
    相同（用户要求原样返回）或上一轮未知时不拦，避免误伤。"""
    prev = _norm_text(previous)
    if not prev:
        return False
    return prev != _norm_text(current)


def decide_stream_error(sent_text: str = "", buffered_text: str = "",
                        has_tool_calls: bool = False) -> dict:
    """流式中途异常的收尾决策（纯函数）。

    已有内容发出、缓冲里有待发文本、或已解析出 tool_calls 时，
    正常收尾（补发缓冲 + finish + [DONE]），绝不再补 error 事件——
    下游（pi-ai 等）收到 error 会把已完整显示的整轮标成失败。
    只有什么内容都没有时才发 error。
    返回 {action, flush_text, finish_reason}。
    """
    sent = sent_text or ""
    buf = buffered_text or ""
    if has_tool_calls:
        return {"action": "complete", "flush_text": buf,
                "finish_reason": "tool_calls"}
    if sent or buf:
        # 缓冲若已是已发内容的后缀（重复跟踪），不要重复补发
        flush = "" if (buf and sent.endswith(buf)) else buf
        return {"action": "complete", "flush_text": flush,
                "finish_reason": "stop"}
    return {"action": "error", "flush_text": "", "finish_reason": None}
