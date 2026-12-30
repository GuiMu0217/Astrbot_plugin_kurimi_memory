"""跨设备同步：把记忆和状态推给电脑上的星图服务。

设计成"能推就推，推不出去也不影响聊天"：
- 只在一个地址上重试，超时就放弃，攒到下一次；
- 不发敏感内容以外的任何东西；
- 失败不抛异常，只记日志。
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Optional


def device_name() -> str:
    try:
        return socket.gethostname() or "unknown"
    except Exception:
        return "unknown"


def push(url: str, payload: dict, token: str = "", timeout: float = 8.0) -> tuple[bool, str]:
    """POST 到 star map 服务。返回 (成功?, 说明)。"""
    if not url:
        return False, "未配置同步地址"
    try:
        url.encode("ascii")
    except UnicodeEncodeError:
        return False, f"地址里有中文或全角字符：{url}"
    try:
        token.encode("ascii")
    except UnicodeEncodeError:
        token = ""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json; charset=utf-8")
    if token:
        req.add_header("X-Sync-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(400).decode("utf-8", "ignore")
            return True, data
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except UnicodeEncodeError as exc:
        return False, f"编码问题：{exc}"
    except Exception as exc:
        return False, str(exc)[:120]
