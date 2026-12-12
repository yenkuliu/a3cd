"""Serve the static exhibit and the frozen Ollama role scorer on loopback only."""
import argparse
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import re
from pathlib import Path
from threading import BoundedSemaphore
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request

HERE = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434"
SIGNATURE = "24904f88524a569b79d881a683e692ed7518fe934bcbfde969db8af41f38a417"
MODE = "replace-day-v1"
LIMITS = {"title": 240, "excerpt": 1200}
GATE = BoundedSemaphore(1)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


@lru_cache(maxsize=1)
def method():
    path = HERE / "scorer/method.json"
    config = json.loads(path.read_bytes())
    if digest(canonical(config)) != SIGNATURE:
        raise ValueError("Frozen Llama scoring configuration differs")
    return config


@lru_cache(maxsize=1)
def decision_dates():
    days = json.loads((HERE / "dist/assets/news.json").read_text())["days"]
    return frozenset(day for day in days if day.startswith("2026-"))


def local_api(path, payload=None):
    req = Request(OLLAMA + path, data=canonical(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=150 if payload is not None else 3) as resp:
        return json.load(resp)


def identity():
    cfg = method()
    version = local_api("/api/version")["version"]
    models = local_api("/api/tags")["models"]
    if version != cfg["ollama_version"] or not any(
        m["name"] == cfg["model"] and m["digest"] == cfg["model_digest"] for m in models
    ):
        raise RuntimeError("Ollama version or model differs from the training archive")
    return cfg


def article_input(raw):
    if not isinstance(raw, dict):
        raise ValueError("請提供有效的新聞文章。")
    if not isinstance(raw.get("date"), str) or raw["date"] not in decision_dates():
        raise ValueError("請選擇 2026 年可回放的交易日。")
    clean = {}
    for key, maximum in LIMITS.items():
        value = raw.get(key, "")
        if not isinstance(value, str) or len(value.strip()) > maximum:
            raise ValueError("標題上限 240 字，摘要上限 1,200 字。")
        clean[key] = value.strip()
    if not clean["title"]:
        raise ValueError("請先輸入標題。")
    return raw["date"], clean["title"], clean["excerpt"]


def score_roles(date, title, excerpt):
    if date not in decision_dates():
        raise ValueError("請選擇 2026 年可回放的交易日。")
    return score_article(title, excerpt)


@lru_cache(maxsize=32)
def score_article(title, excerpt):
    return score_bundle([{"title": title, "excerpt": excerpt}])


def score_bundle(items):
    """Score one decision-time group of ordered titles and excerpts."""
    if not items or any(not isinstance(item, dict) or set(item) != {"title", "excerpt"}
                        or not all(isinstance(field, str) for field in item.values()) for item in items):
        raise ValueError("Expected a nonempty group of title/excerpt records")
    cfg = identity()
    prompt = re.sub(r"\b(?:19|20)\d{2}\b", "[year]", canonical(items))
    reply = local_api("/api/chat", {
        "model": cfg["model"], "stream": False, "keep_alive": "10m", "options": cfg["options"],
        "format": cfg["schema"], "messages": [{"role":"system","content":cfg["system"]},
                                              {"role":"user","content":prompt}],
    })
    tokens = reply.get("prompt_eval_count")
    if (reply.get("model") != cfg["model"] or reply.get("done") is not True or reply.get("done_reason") != "stop"
            or type(tokens) is not int or not 0 < tokens < cfg["options"]["num_ctx"] - cfg["options"]["num_predict"]):
        raise RuntimeError("Ollama did not complete this bundle within the archived context limit")
    labels = json.loads(reply["message"]["content"])
    if not isinstance(labels,dict) or labels.keys() != cfg["labels"].keys():
        raise RuntimeError("Unrecognized Llama response")
    try:
        roles = {key: cfg["labels"][key][value] for key, value in labels.items()}
    except (TypeError, KeyError) as exc:
        raise RuntimeError("Unrecognized Llama label") from exc
    return dict(mode=MODE, articleCount=len(items), roles=roles, labels=labels, model=cfg["model"], methodSha256=SIGNATURE,
                inputSha256=digest(canonical(items)))


class Handler(SimpleHTTPRequestHandler):
    def local_host(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",
                                            f"localhost:{self.server.server_port}"}

    def reply(self, status, data):
        body = canonical(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.local_host():
            self.reply(403, {"error":"Local requests only"})
        elif urlsplit(self.path).path == "/api/capabilities":
            try:
                cfg = identity()
                self.reply(200, {"mode":MODE, "roleScorer":True, "model":cfg["model"], "methodSha256":SIGNATURE})
            except (OSError, URLError, RuntimeError, ValueError, KeyError):
                self.reply(200, {"mode":MODE, "roleScorer":False})
        else:
            super().do_GET()

    def do_POST(self):
        if not self.local_host() or self.headers.get("Origin") != "http://" + self.headers.get("Host", ""):
            return self.reply(403, {"error":"僅接受本機同來源的操作。"})
        if urlsplit(self.path).path != "/api/score":
            return self.reply(404, {"error":"Unknown endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error":"JSON required"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 12000:
                return self.reply(413, {"error":"文章過長。"})
            raw = json.loads(self.rfile.read(length))
            if not isinstance(raw, dict) or raw.get("mode") != MODE:
                raise ValueError("請重新整理網頁，以使用整日新聞替換模式。")
            args = article_input(raw)
        except (TypeError, ValueError, UnicodeError) as exc:
            return self.reply(400, {"error":str(exc)})
        if not GATE.acquire(blocking=False):
            return self.reply(429, {"error":"Ollama 正在處理另一篇新聞，請稍後再試。"})
        try:
            result = score_roles(*args)
        except (ValueError, OSError, RuntimeError, URLError, KeyError):
            return self.reply(503, {"error":"無法取得本機原始 Ollama 模型的有效回覆。"})
        finally:
            GATE.release()
        self.reply(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the demo in the default browser")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=HERE / "dist")) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Newsroom demo: {url}", flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()
