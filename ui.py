"""ModelvsModel arena: watch a debate in the browser. Run: python ui.py

Standard library only. The debate itself is still debate.debate(); this file just watches it.
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import debate

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()  # one debate at a time: local models share one GPU


def parse_winner(verdict):
    """'PRO', 'CON', or None when the judge is unclear (small models often ignore the format)."""
    labeled = re.findall(r"winner\W*(?:is\s+)?(?:the\s+)?(PRO|CON)\b(?!\W*(?:or|and)\b)", verdict, re.I)
    found = {s.upper() for s in labeled or re.findall(r"\b(PRO|CON)(?: side)? wins\b", verdict, re.I)}
    return found.pop() if len(found) == 1 else None


def parse_scores(verdict):
    """{'PRO': [evidence, logic, rebuttal], 'CON': [...]}, or None unless all six are really there."""
    num = r"\W*([0-9]+(?:\.[0-9]+)?)"
    scores = {}
    for side in ("PRO", "CON"):
        m = re.search(rf"\b{side}\W*evidence{num}[^\n]*?logic{num}[^\n]*?rebuttal(?: quality)?{num}", verdict, re.I)
        if not m or not all(1 <= float(x) <= 5 for x in m.groups()):
            return None
        scores[side] = [float(x) for x in m.groups()]
    return scores


def watch(order, models, send, ask):
    # WHY wrap ask(): the orchestrator already calls ask() once per turn in a fixed order, so the
    # UI can announce "X is thinking" and "X said" from the outside, without changing debate().
    turns = iter(order)

    def watched(system, messages, max_tokens, model=None):
        speaker, r, stage = next(turns)
        info = {"speaker": speaker, "round": r, "stage": stage, "model": models[speaker]}
        send({"type": "thinking", **info})  # raises if the browser left, which ends the debate
        text = ask(system, messages, max_tokens, model)
        send({"type": "turn", **info, "text": text})
        return text
    return watched


def run(cfg, send):
    rounds, models, demo = cfg["rounds"], cfg["models"], cfg["demo"]
    order = [(s, r, debate.stage_name(r, rounds)) for r in range(1, rounds + 1) for s in ("PRO", "CON")]
    order.append(("JUDGE", rounds, "Verdict"))

    def demo_ask(system, messages, max_tokens, model=None):
        time.sleep(0.6)
        return debate.mock_reply(system, messages)

    ask = watch(order, models, send, demo_ask if demo else debate.llm)
    t = debate.debate(cfg["topic"], cfg["pro"], cfg["con"], rounds, ask=ask, show=lambda *_: None, models=models)
    path = None if demo else debate.save(cfg["topic"], cfg["pro"], cfg["con"], t, out_dir=HERE / "transcripts")
    verdict = t[-1]["text"]
    send({"type": "done", "winner": parse_winner(verdict), "scores": parse_scores(verdict),
          "file": path.name if path else None})


def read_config(d):
    """Validate what the browser sent; ValueError carries a message to show the user."""
    if not isinstance(d, dict):
        raise ValueError("Bad request.")
    cfg = {}
    for key, label in (("topic", "question"), ("pro", "first side"), ("con", "second side")):
        cfg[key] = " ".join(str(d.get(key) or "").split())[:300]
        if not cfg[key]:
            raise ValueError(f"Please fill in the {label}.")
    cfg["rounds"], cfg["demo"] = d.get("rounds"), d.get("demo") is True
    if type(cfg["rounds"]) is not int or not 1 <= cfg["rounds"] <= 5:
        raise ValueError("Rounds must be between 1 and 5.")
    picked = d.get("models") if isinstance(d.get("models"), dict) else {}
    cfg["models"] = {s: "demo" if cfg["demo"] else str(picked.get(s) or "") for s in ("PRO", "CON", "JUDGE")}
    if not all(cfg["models"].values()):
        raise ValueError("Pick a model for both debaters and the judge.")
    return cfg


def list_models():
    req = urllib.request.Request(os.environ["LLM_BASE_URL"].rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return sorted(m["id"] for m in json.load(r)["data"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # keep the terminal quiet

    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        # Other websites open in your browser must not be able to drive this server.
        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (not origin or origin in [f"http://{h}" for h in hosts])

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Forbidden"})
        if self.path == "/":
            return self.reply(200, (HERE / "ui.html").read_bytes(), "text/html")
        if self.path == "/models":
            try:
                return self.reply(200, {"models": list_models()})
            except Exception:
                return self.reply(502, {"error": "Can't reach the model server. Is Ollama running?"})
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, {"error": "Forbidden"})
        if self.path != "/debate":
            return self.reply(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 20_000:
                raise ValueError("Bad request size.")
            cfg = read_config(json.loads(self.rfile.read(length)))
        except ValueError as e:
            return self.reply(400, {"error": str(e)})
        if not LOCK.acquire(blocking=False):
            return self.reply(409, {"error": "A debate is still finishing its current turn. Try again shortly."})
        try:
            self.stream(cfg)
        except OSError:
            pass  # browser closed or Stop pressed: the next send() failed and ended the debate
        finally:
            LOCK.release()

    def stream(self, cfg):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()  # no Content-Length: one JSON event per line until the connection closes

        def send(event):
            self.wfile.write(json.dumps(event).encode() + b"\n")
            self.wfile.flush()
        try:
            run(cfg, send)
        except ConnectionError:
            raise
        except debate.LLMError as e:
            send({"type": "error", "text": str(e)})
        except OSError as e:
            send({"type": "error", "text": f"could not save the transcript: {e}"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two servers share one port


def main():
    p = argparse.ArgumentParser(description="ModelvsModel arena in your browser.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="don't open the browser automatically")
    args = p.parse_args()
    if not os.environ.get("LLM_BASE_URL"):  # same default as debate.py: local Ollama
        os.environ["LLM_BASE_URL"] = "http://localhost:11434/v1"
        os.environ.setdefault("LLM_API_KEY", "ollama")
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except (OSError, OverflowError) as e:
        raise SystemExit(f"Error: can't use port {args.port} ({e}). Try --port 8766")
    url = f"http://127.0.0.1:{args.port}"
    print(f"Arena open at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Arena closed.")


if __name__ == "__main__":
    main()
