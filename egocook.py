"""Shared helpers for the Ego cookbooks: record once, replay anywhere.

A cookbook makes real requests once, on a machine that can reach an Ego service,
and saves every response next to the recipe. Everyone else replays those
responses: no key, no GPU, and every number on the page is a number in the file.

The mode comes from EGO_COOKBOOK_MODE:

    replay   (default) answer from the saved responses; a request that is not
             saved is an error, never a silent live call
    record   ask the service, and save the response with the time it took
    live     ask the service, save nothing

Standard library only, so a fresh Colab runtime needs no install to replay.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import sys
import threading
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Callable

__all__ = ["Session", "NotRecorded", "fetch", "table", "chat", "MODES"]

MODES = ("replay", "record", "live")
CACHE_FORMAT = 1


class NotRecorded(LookupError):
    """A replay asked for a response the cache does not hold."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def _key(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:24]


def fetch(base: str, recipe_dir: Path, names: list[str], *, recipe: str) -> None:
    """Download the files a recipe reads when they are not next to it (Colab)."""
    for name in names:
        path = recipe_dir / name
        if path.exists() or "/OWNER/" in base:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{base.rstrip('/')}/{recipe}/{name}", path)


def table(rows: list[list[Any]], headers: list[str]) -> str:
    """A plain-text table; the cookbooks print rather than plot to stay dependency-free."""
    cells = [[str(h) for h in headers]] + [[_cell(v) for v in row] for row in rows]
    widths = [max(_width(row[i]) for row in cells) for i in range(len(headers))]
    lines = []
    for index, row in enumerate(cells):
        lines.append("  ".join(
            _pad(value, widths[i], left=(i == 0 or not _numeric(value)))
            for i, value in enumerate(row)).rstrip())
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return "-" if value != value else f"{value:.3f}"
    return str(value)


def _width(text: str) -> int:
    """Columns on screen: CJK characters take two."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _numeric(text: str) -> bool:
    return bool(text) and text.lstrip("-+").replace(".", "", 1).replace("%", "").isdigit()


def _pad(text: str, width: int, *, left: bool) -> str:
    gap = " " * (width - _width(text))
    return text + gap if left else gap + text


class Session:
    """One recipe's view of the service and of its saved responses."""

    def __init__(self, recipe: str, recipe_dir: Path, *, base: str = "",
                 mode: str | None = None) -> None:
        self.recipe = recipe
        self.dir = Path(recipe_dir)
        self.base = base
        self.mode = (mode or os.environ.get("EGO_COOKBOOK_MODE") or "replay").lower()
        if self.mode not in MODES:
            raise ValueError(f"EGO_COOKBOOK_MODE must be one of {MODES}, not {self.mode!r}")
        self.path = self.dir / f"{recipe}_cache.json"
        self._lock = threading.Lock()
        self._client = None
        self._entries: dict[str, Any] = {}
        self.meta: dict[str, Any] = {}
        self._load()
        if self.mode == "record":
            atexit.register(self.save)

    # -- storage -----------------------------------------------------------

    def _load(self) -> None:
        if (not self.path.exists() and self.mode == "replay" and self.base
                and "/OWNER/" not in self.base):
            try:
                fetch(self.base, self.dir, [self.path.name], recipe=self.recipe)
            except OSError:
                pass
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.meta = saved.get("meta", {})
            self._entries = saved.get("entries", {})

    def save(self) -> None:
        if self.mode != "record":
            return
        with self._lock:
            self.meta.update({"format": CACHE_FORMAT, "recipe": self.recipe,
                              "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           time.gmtime())})
            payload = {"meta": self.meta, "entries": dict(sorted(self._entries.items()))}
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")

    @property
    def recorded(self) -> bool:
        """Whether this replay has anything to show."""
        return bool(self._entries)

    # -- the service -------------------------------------------------------

    @property
    def client(self):
        if self._client is None:
            require_sdk(self.dir, self.base)
            from ego_decision import Client  # needed only to make real calls
            self._client = Client()
        return self._client

    def call(self, op: str, request: Any, run: Callable[[], Any], *, tag: Any = "") -> Any:
        """Answer `request` from the cache, or run it and keep the result.

        `tag` separates deliberate repeats of the same request, so a replay shows
        each response that was observed rather than the first one five times.
        """
        key = f"{op}:{_key({'request': request, 'tag': tag})}"
        with self._lock:
            entry = self._entries.get(key)
        if entry is not None and self.mode != "live":
            return entry
        if self.mode == "replay":
            raise NotRecorded(
                f"{self.recipe}: no saved response for {op} (tag {tag!r}). Set "
                "EGO_URL and EGO_API_KEY and run with EGO_COOKBOOK_MODE=live to ask "
                "the service, or =record to save what it says.")
        started = time.perf_counter()
        result = run()
        entry = {"result": result,
                 "wall_ms": round((time.perf_counter() - started) * 1000, 2)}
        if self.mode == "record":
            with self._lock:
                self._entries[key] = entry
        return entry

    def decide(self, state: Any, questions: dict[str, Any], *, tag: Any = "") -> dict[str, Any]:
        """The full /v1/systemone response, plus `wall_ms` measured by the caller."""
        entry = self.call("decide", {"state": state, "questions": questions},
                          lambda: self.client.decide_full(state, **questions), tag=tag)
        return {**entry["result"], "wall_ms": entry["wall_ms"]}

    def receipt(self, decision_id: str) -> dict[str, Any]:
        return self.call("receipt", decision_id,
                         lambda: self.client.receipt(decision_id))["result"]

    def readyz(self) -> dict[str, Any]:
        """The serving configuration the responses came from."""
        return self.call("readyz", "", lambda: self.client.readyz())["result"]


def chat(model: str, messages: list[dict[str, str]], *, base_url: str | None = None,
         api_key: str | None = None, timeout: float = 120.0) -> dict[str, Any]:
    """One OpenAI-compatible chat completion at temperature 0.

    Returns the reply text and the provider's token usage. The base URL and key
    come from CASCADE_BASE_URL and CASCADE_API_KEY unless passed.
    """
    base_url = (base_url or os.environ.get("CASCADE_BASE_URL", "")).rstrip("/")
    api_key = api_key or os.environ.get("CASCADE_API_KEY", "")
    if not base_url or not api_key:
        raise RuntimeError("set CASCADE_BASE_URL and CASCADE_API_KEY to call a model")
    body = json.dumps({"model": model, "messages": messages, "temperature": 0}).encode()
    request = urllib.request.Request(
        f"{base_url}/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    return {"content": payload["choices"][0]["message"]["content"],
            "usage": payload.get("usage", {})}


def require_sdk(recipe_dir: Path, base: str = "") -> None:
    """Make `ego_decision` importable for record and live runs."""
    try:
        import ego_decision  # noqa: F401
        return
    except ImportError:
        pass
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent / "integrations" / "sdk" / "python"):
        if (candidate / "ego_decision.py").exists():
            sys.path.insert(0, str(candidate))
            return
    if not base:
        raise ImportError("ego_decision.py not found and no download base given")
    urllib.request.urlretrieve(f"{base.rstrip('/')}/ego_decision.py",
                               recipe_dir / "ego_decision.py")
    sys.path.insert(0, str(recipe_dir))
