"""Configuration management."""
import json
import os

DEFAULT_CONFIG = {
    "port": 8081,
    "host": "0.0.0.0",
    "retry_attempts": 3,
    "retry_delay_sec": 2,
    "request_timeout_sec": 60,
    "total_timeout_sec": 240,
    "cookie": None,
    "gemini_bl": "boq_assistant-bard-web-server_20260716.08_p0",
    "auth_user": None,
    "xsrf_token": None,
    "default_model": "gemini-3.6-flash",
    "log_requests": True,
    "cookie_file": None,
    "proxy": None,
    "api_keys": [],
    "temporary_chats": False,
}

CONFIG = dict(DEFAULT_CONFIG)


def load_config(path: str = None):
    """Load config from JSON file."""
    if path and os.path.exists(path):
        with open(path) as f:
            CONFIG.update(json.load(f))
    return CONFIG


def find_config():
    """Search for config file in standard locations."""
    for p in ["./config.json", os.path.expanduser("~/.config/gemini-web2api/config.json")]:
        if os.path.exists(p):
            return p
    return None


def load_runtime_config():
    """Load file settings and environment overrides, including on Vercel."""
    load_config(os.environ.get("GEMINI_WEB2API_CONFIG") or find_config())
    for key in DEFAULT_CONFIG:
        value = os.environ.get("GEMINI_" + key.upper())
        if value is None:
            continue
        default = DEFAULT_CONFIG[key]
        if key == "api_keys":
            value = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(default, bool):
            value = value.lower() in ("1", "true", "yes")
        elif isinstance(default, int):
            value = int(value)
        CONFIG[key] = value
    return CONFIG
