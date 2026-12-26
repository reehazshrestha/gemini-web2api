"""Gemini StreamGenerate protocol implementation with httpx streaming."""
import json
import time
import uuid
import re
import urllib.request
import urllib.parse
import ssl
import os
import hashlib
import threading
import random

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

from .config import CONFIG

_ssl_ctx = None
_cookie_cache = {"str": "", "sapisid": None, "mtime": 0, "path": None}
_httpx_client = None
_client_lock = threading.Lock()


def log(msg: str):
    if CONFIG["log_requests"]:
        import sys
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        sys.stderr.flush()


def _get_ssl_ctx():
    global _ssl_ctx
    if _ssl_ctx is None:
        _ssl_ctx = ssl.create_default_context()
    return _ssl_ctx


def _get_httpx_client():
    global _httpx_client
    if _httpx_client is None and HAS_HTTPX:
        with _client_lock:
            if _httpx_client is None:
                _httpx_client = httpx.Client(
                    proxy=CONFIG.get("proxy"), follow_redirects=True,
                    timeout=httpx.Timeout(CONFIG["request_timeout_sec"], connect=10, pool=10),
                    limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
                )
    return _httpx_client


def load_cookie() -> tuple:
    """Load cookie from file with mtime-based caching."""
    if CONFIG.get("cookie"):
        cookie_str = CONFIG["cookie"].strip()
        pairs = dict(p.strip().split("=", 1) for p in cookie_str.split(";") if "=" in p)
        return cookie_str, pairs.get("SAPISID") or pairs.get("__Secure-3PAPISID")
    cookie_file = CONFIG.get("cookie_file")
    if not cookie_file or not os.path.exists(cookie_file):
        return "", None
    try:
        mtime = os.stat(cookie_file).st_mtime_ns
        if cookie_file == _cookie_cache["path"] and mtime == _cookie_cache["mtime"] and _cookie_cache["str"]:
            return _cookie_cache["str"], _cookie_cache["sapisid"]
        with open(cookie_file, "r") as f:
            content = f.read().strip()
        if content.startswith("{"):
            data = json.loads(content)
            cookie_str = data.get("cookie", "")
            sapisid = data.get("sapisid", "")
        else:
            cookie_str = content
            pairs = dict(p.strip().split("=", 1) for p in cookie_str.split(";") if "=" in p)
            sapisid = pairs.get("SAPISID", "")
        _cookie_cache.update({"str": cookie_str, "sapisid": sapisid or None, "mtime": mtime, "path": cookie_file})
        return cookie_str, sapisid if sapisid else None
    except Exception as e:
        log(f"Cookie load error: {e}")
        return "", None


def make_sapisidhash(sapisid: str) -> str:
    ts = int(time.time())
    h = hashlib.sha1(f"{ts} {sapisid} https://gemini.google.com".encode()).hexdigest()
    return f"SAPISIDHASH {ts}_{h}"


def _account_prefix() -> str:
    """Return the Gemini account path prefix for non-default Google accounts."""
    auth_user = CONFIG.get("auth_user")
    if auth_user is None or auth_user == "":
        return ""
    return f"/u/{auth_user}"


def _build_headers() -> dict:
    account_prefix = _account_prefix()
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": "https://gemini.google.com",
        "Referer": f"https://gemini.google.com{account_prefix}/app",
        "X-Same-Domain": "1",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    if account_prefix:
        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])
    cookie_str, sapisid = load_cookie()
    if cookie_str:
        headers["Cookie"] = cookie_str
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)
    return headers


def _apply_chat_persistence_flags(inner: list) -> None:
    """Apply Gemini Web persistence flags to an outgoing request payload."""
    if CONFIG.get("temporary_chats", False):
        # Match Gemini Web temporary-chat requests.
        inner[41] = [1]
        inner[45] = 1
    else:
        inner[41] = [2]


def _build_payload(prompt: str, model_id: int, think_mode: int, file_refs: list = None, extra_fields: dict = None) -> str:
    inner = [None] * 102
    if file_refs:
        refs = [[None, None, ref] for ref in file_refs]
        inner[0] = [prompt, 0, None, refs, None, None, 0]
    else:
        inner[0] = [prompt, 0, None, None, None, None, 0]
    inner[1] = ["en"]
    inner[2] = ["", "", "", None, None, None, None, None, None, ""]
    inner[6] = [0]
    inner[7] = 1
    inner[10] = 1
    inner[11] = 0
    inner[17] = [[think_mode]]
    inner[18] = 0
    inner[27] = 1
    inner[30] = [4]
    _apply_chat_persistence_flags(inner)
    inner[53] = 0
    inner[59] = str(uuid.uuid4())
    inner[61] = []
    inner[68] = 1
    inner[79] = model_id
    if extra_fields:
        for k, v in extra_fields.items():
            inner[k] = v
    outer = [None, json.dumps(inner)]
    params = {"f.req": json.dumps(outer)}
    if CONFIG.get("xsrf_token"):
        params["at"] = CONFIG["xsrf_token"]
    return urllib.parse.urlencode(params)


def _get_url() -> str:
    reqid = int(time.time()) % 1000000
    account_prefix = _account_prefix()
    return (
        f"https://gemini.google.com{account_prefix}/_/BardChatUi/data/"
        "assistant.lamda.BardFrontendService/StreamGenerate"
        f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"
    )


def clean_text(text: str, strip: bool = True) -> str:
    text = re.sub(
        r'```(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?```\n?',
        '', text, flags=re.DOTALL
    )
    text = re.sub(r'http://googleusercontent\.com/card_content/\d+\n?', '', text)
    # Canvas/Immersive mode artifacts (e.g. immersive_entry_chip links)
    text = re.sub(r'https?://googleusercontent\.com/immersive[\w./-]*', '', text)
    # Fallback: strip any leftover line that is only a googleusercontent artifact link
    text = re.sub(r'^\s*https?://googleusercontent\.com/\S+\s*$', '', text, flags=re.MULTILINE)
    return text.strip() if strip else text


class EmptyResponseError(RuntimeError):
    """Upstream returned no usable answer (often an expired session)."""


def _extract_texts_from_line(line: str) -> list:
    """Read every RPC envelope, selecting the first candidate's text parts."""
    if '"wrb.fr"' not in line:
        return []
    try:
        rows = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(rows, list):
        return []
    texts = []
    for row in rows:
        try:
            if not isinstance(row, list) or row[0] != "wrb.fr" or not row[2]:
                continue
            inner = json.loads(row[2])
            candidate = inner[4][0]
            parts = candidate[1]
            if isinstance(parts, list):
                text = "".join(t for t in parts if isinstance(t, str))
                if text:
                    texts.append(text)
        except (json.JSONDecodeError, IndexError, KeyError, TypeError):
            continue
    return texts


def _check_upstream_error(raw: str):
    bard_err = re.search(r'BardErrorInfo\s*\[(\d+)\]', raw)
    if bard_err:
        raise RuntimeError(f"Gemini upstream rejected request: BardErrorInfo [{bard_err.group(1)}]")


def extract_response_text(raw: str) -> str:
    """Use the latest snapshot; a final correction can be shorter than a draft."""
    _check_upstream_error(raw)
    last_text = ""
    for line in raw.splitlines():
        for text in _extract_texts_from_line(line):
            last_text = text
    result = clean_text(last_text)
    if not result:
        raise EmptyResponseError("Gemini returned an empty response; check session cookies and upstream availability")
    return result


def _retryable(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in (408, 429, 500, 502, 503, 504)
    return isinstance(error, (httpx.TransportError, EmptyResponseError))


def _retry_delay(error: Exception, attempt: int) -> float:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            return min(30, max(0, float(error.response.headers["retry-after"])))
        except (KeyError, ValueError):
            pass
    return min(10, CONFIG["retry_delay_sec"] * 2 ** attempt) + random.uniform(0, 0.25)


def _response_snapshots(prompt, model_id, think_mode, file_refs, extra_fields, deadline):
    """Read one attempt using pooled connections and bounded socket waits."""
    client = _get_httpx_client()
    if client is None:
        raise RuntimeError("httpx is required; install the project dependencies")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Gemini request time budget exhausted")
    timeout = httpx.Timeout(min(CONFIG["request_timeout_sec"], remaining),
                            connect=min(10, remaining), pool=min(10, remaining))
    with client.stream(
        "POST", _get_url(),
        content=_build_payload(prompt, model_id, think_mode, file_refs, extra_fields),
        headers=_build_headers(), timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        # iter_lines handles split UTF-8, chunk boundaries and the final line
        # without a trailing newline. Keep a small tail for split error frames.
        tail = ""
        for line in resp.iter_lines():
            if time.monotonic() >= deadline:
                raise TimeoutError("Gemini request time budget exhausted")
            tail = (tail + line)[-4096:]
            _check_upstream_error(tail)
            yield from _extract_texts_from_line(line)


def _generate_snapshots(prompt, model_id, think_mode, file_refs=None, extra_fields=None, *, streaming=False):
    deadline = time.monotonic() + CONFIG["total_timeout_sec"]
    attempts = max(1, CONFIG["retry_attempts"])
    for attempt in range(attempts):
        received = False
        try:
            for snapshot in _response_snapshots(prompt, model_id, think_mode, file_refs, extra_fields, deadline):
                if clean_text(snapshot):
                    received = True
                    yield snapshot
            if not received:
                raise EmptyResponseError("Gemini returned an empty response; check session cookies and upstream availability")
            return
        except Exception as error:
            # Never replay a partially delivered stream as a new answer.
            if (streaming and received) or not _retryable(error) or attempt + 1 >= attempts:
                raise
            delay = _retry_delay(error, attempt)
            if time.monotonic() + delay >= deadline:
                raise TimeoutError("Gemini request time budget exhausted") from error
            log(f"Retry {attempt + 1}/{attempts} ({type(error).__name__})")
            time.sleep(delay)


def generate(prompt: str, model_id: int, think_mode: int, file_refs: list = None, extra_fields: dict = None) -> str:
    """Return the final snapshot, retrying only transient failures."""
    last = ""
    for snapshot in _generate_snapshots(prompt, model_id, think_mode, file_refs, extra_fields):
        last = snapshot
    return clean_text(last)


def generate_stream(prompt: str, model_id: int, think_mode: int, file_refs: list = None, extra_fields: dict = None):
    """Emit cumulative snapshot deltas without replaying failed answers."""
    emitted = ""
    for snapshot in _generate_snapshots(prompt, model_id, think_mode, file_refs, extra_fields, streaming=True):
        text = clean_text(snapshot, strip=False)
        if text == emitted:
            continue
        if not text.startswith(emitted):
            raise RuntimeError("Gemini revised previously streamed content; retry with stream=false")
        delta = text[len(emitted):]
        emitted = text
        if delta:
            yield delta
