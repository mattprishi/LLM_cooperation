"""Qwen3.5-27B native-4096 transport for the baseline game.

Adapted from repro/qwen_first/backend.py (SHA-256
8d04bfa0e665663aef966d7fb68577de267d42ac4903d839ac6d32cb401bf56e)
and runs/20261124-fast/native_source.py (SHA-256
86e703177b19ad48464ec4642666963e230627ebdca4f5102d992d21b5824237).
"""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3
from threading import Lock
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener


CHECKPOINT = "Qwen/Qwen3.5-27B"
REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
MODEL = "qwen35-27b"
CONTEXT = 32768
SAMPLING = {"temperature": 0.6, "top_p": 0.9, "top_k": -1, "repetition_penalty": 1.0}
LIMITS = {"chat": 192, "forecast": 384, "scratch": 4096, "action": 64}
TOKENIZER_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
PROBE = [
    {"role": "system", "content": "Rules."},
    {"role": "user", "content": "Probe."},
]
PROBE_PREFIX_IDS = [
    248045, 8678, 198, 25177, 13, 248046, 198, 248045, 846,
    198, 78621, 13, 248046, 198, 248045, 74455, 198, 248068,
]
CREATE_REQUESTS = """
CREATE TABLE IF NOT EXISTS requests (
    call_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    input TEXT NOT NULL,
    status TEXT NOT NULL,
    response TEXT,
    PRIMARY KEY (call_id, stage)
)
"""


def render(messages, *, thinking=False):
    """Render the pinned Qwen template for one textual system and user turn."""
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected one system turn followed by one user turn")
    prefix = "".join(
        f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n"
        for m in messages
    )
    return prefix + "<|im_start|>assistant\n<think>\n" + ("" if thinking else "\n</think>\n\n")


def _action_seed(seed):
    return int.from_bytes(sha256(f"{seed}/bounded-final".encode()).digest()[:4], "big") & 0x7fffffff


def _text(raw, accepted):
    choices = raw["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] not in accepted:
        raise ValueError("Unexpected completion finish reason")
    value = choices[0]["text"]
    if not isinstance(value, str) or not value.strip() or any(
        tag in value for tag in ("<|im_", "<think>", "</think>")
    ):
        raise ValueError("Missing text or unexpected protocol delimiters")
    return value


def _fixture_response(phase, schema, seed):
    if phase == "scratch":
        return {"choices": [{"text": "CPU fixture reasoning.", "finish_reason": "length"}]}
    generator = random.Random(seed)
    if phase == "chat":
        value = {"message": "I have read the rules."}
    elif phase == "action":
        value = {"action": generator.choice(schema["properties"]["action"]["enum"])}
    else:
        menu = list(schema["properties"]["reactions"]["properties"])

        def profile():
            return "".join(generator.choices(menu, k=5))

        value = {
            "profiles": [
                {"moves": profile(), "weight": generator.randint(1, 100)} for _ in range(2)
            ],
            "reactions": {action: profile() for action in menu},
        }
    return {"choices": [{"text": json.dumps(value), "finish_reason": "stop"}], "usage": {}}


class Backend:
    """Issue native vLLM requests and persist each physical response before it is used."""

    def __init__(self, mode, out_dir, endpoint=None, model_dir=None, *, timeout=900):
        """Configure a loopback vLLM endpoint or a deterministic CPU fixture."""
        self.mode = mode
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.timeout = timeout
        self.tokenizer = None
        self._token_lock = Lock()
        self.ready = False
        if mode not in {"live", "fixture"}:
            raise ValueError(f"Unknown backend mode: {mode}")
        if mode == "fixture" and (endpoint or model_dir):
            raise ValueError("The fixture does not use a model or endpoint")
        if mode == "live":
            url = urlparse(self.endpoint or "")
            if (
                url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                or url.path != "/v1" or url.params or url.query or url.fragment or url.username
            ):
                raise ValueError("Use a loopback HTTP endpoint ending in /v1")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.journal = self.out_dir / "requests.sqlite3"
        with closing(self._connect()) as db, db:
            db.execute(CREATE_REQUESTS)

    def _connect(self):
        return sqlite3.connect(self.journal, timeout=60)

    def _request_json(self, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        base = self.endpoint.removesuffix("/v1") if path == "/tokenize" else self.endpoint
        req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
        opener = build_opener(ProxyHandler({}))
        with opener.open(req, timeout=self.timeout) as response:
            return json.load(response)

    def check_compatibility(self):
        """Check model alias, context length, and the tokenizer on two native prompts."""
        if self.mode == "live":
            cards = [c for c in self._request_json("/models")["data"] if c.get("id") == MODEL]
            if len(cards) != 1 or cards[0].get("max_model_len") != CONTEXT:
                raise ValueError(f"Expected {MODEL} with a {CONTEXT}-token context")
            if self.model_dir:
                # The optional local check uses the tokenizer from the serving snapshot.
                from tokenizers import Tokenizer
                tokenizer = self.model_dir / "tokenizer.json"
                if sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
                    raise ValueError("Tokenizer does not match the pinned Qwen checkpoint")
                if Path(cards[0].get("root") or ".").resolve() != self.model_dir:
                    raise ValueError("Serving model directory differs from the checked tokenizer directory")
                self.tokenizer = Tokenizer.from_file(str(tokenizer))
            for thinking, suffix in ((False, [271, 248069, 271]), (True, [198])):
                prompt = render(PROBE, thinking=thinking)
                encoded = self._request_json(
                    "/tokenize", {"model": MODEL, "prompt": prompt, "add_special_tokens": False}
                )
                if encoded["tokens"] != PROBE_PREFIX_IDS + suffix:
                    raise ValueError("Server tokenizer differs from the pinned Qwen tokenizer")
        self.ready = True

    def _physical(self, call_id, stage, prompt, seed, schema=None):
        payload = {
            "model": MODEL,
            "prompt": prompt,
            **SAMPLING,
            "max_tokens": LIMITS[stage],
            "seed": seed,
            "add_special_tokens": False,
        }
        if stage == "scratch":
            payload.update(stop=["</think>"], include_stop_str_in_output=False)
        else:
            payload["structured_outputs"] = {"json": schema}
        identity = json.dumps(
            {"mode": self.mode, "revision": REVISION, "payload": payload},
            ensure_ascii=False, sort_keys=True,
        )
        key = (call_id, stage)
        if self.tokenizer is not None:
            with self._token_lock:
                size = len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
            if size + LIMITS[stage] > CONTEXT:
                raise ValueError(f"Request exceeds context: {call_id}/{stage}")

        # Claim before dispatch. A process killed between dispatch and commit
        # leaves an uncertain delivery, which cannot be retried under the same run.
        with closing(self._connect()) as db, db:
            claimed = db.execute(
                "INSERT OR IGNORE INTO requests VALUES (?, ?, ?, 'sent', NULL)",
                (*key, identity),
            ).rowcount
            if not claimed:
                recorded, status, response = db.execute(
                    "SELECT input, status, response FROM requests WHERE call_id = ? AND stage = ?", key,
                ).fetchone()
                if recorded != identity:
                    raise ValueError(f"Request changed on resume: {call_id}/{stage}")
                if status != "received":
                    raise RuntimeError(f"Uncertain delivery for {call_id}/{stage}. Start a new output directory.")
                return json.loads(response)

        try:
            if self.mode == "fixture":
                response = _fixture_response(stage, schema, seed)
            else:
                response = self._request_json("/completions", payload)
            saved = json.dumps(response, ensure_ascii=False)
        except Exception:
            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE requests SET status = 'unknown' WHERE call_id = ? AND stage = ?", key,
                )
            raise
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE requests SET status = 'received', response = ? WHERE call_id = ? AND stage = ?",
                (saved, *key),
            )
        return response

    def ask(self, *, phase, messages, schema, call_id, seed):
        """Run chat, forecast, or the two-stage private choice with the frozen sampling."""
        if not self.ready:
            raise RuntimeError("Run check_compatibility before generation")
        if phase in ("chat", "forecast"):
            raw = self._physical(call_id, phase, render(messages), seed, schema)
        elif phase == "choice":
            prefix = render(messages, thinking=True)
            scratch = self._physical(call_id, "scratch", prefix, seed)
            prompt = prefix + _text(scratch, ("stop", "length")) + "\n</think>\n\n"
            raw = self._physical(call_id, "action", prompt, _action_seed(seed), schema)
        else:
            raise ValueError(f"Unknown phase: {phase}")
        response = json.loads(_text(raw, ("stop",)))
        if phase == "choice":
            menu = schema["properties"]["action"]["enum"]
            if not isinstance(response, dict) or set(response) != {"action"} or response["action"] not in menu:
                raise ValueError("Final generation did not select one legal action")
        return response
