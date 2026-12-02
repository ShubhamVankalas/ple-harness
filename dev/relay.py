"""Local plain-HTTP relay to an OpenAI-compatible upstream (Gemini AI Studio by default).

Lets Docker containers (serve + verifier/judge) reach the model without trusting the
sandbox TLS proxy, adds a request-rate limiter and 429/5xx retries for free-tier keys,
and logs token usage per request to a JSONL file.

usage: UPSTREAM_KEY=... relay.py PORT [--upstream URL] [--rpm N] [--log FILE]
Model aliases: MODEL_MAP='{"gemini-4-neon":"gemini-x"}' rewrites the model field.
"""
import argparse, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import httpx

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("--upstream", default="https://generativelanguage.googleapis.com/v1beta/openai")
ap.add_argument("--rpm", type=float, default=float(os.environ.get("RELAY_RPM", "10")))
ap.add_argument("--log", default="relay_usage.jsonl")
ap.add_argument("--key-env", default="UPSTREAM_KEY")
A = ap.parse_args()
KEYS = [k for k in os.environ.get(A.key_env, "").split(",") if k]
MAP = json.loads(os.environ.get("MODEL_MAP", "{}"))
LOCAL_KEY = os.environ.get("RELAY_LOCAL_KEY", "")
lock = threading.Lock()
last = [0.0]
key_i = [0]
client = httpx.Client(timeout=httpx.Timeout(float(os.environ.get('RELAY_READ_TIMEOUT','300')), connect=30), verify=os.environ.get("SSL_CERT_FILE", "/root/.ccr/ca-bundle.crt"))
logf = open(A.log, "a")


def pace():
  gap = 60.0 / A.rpm
  with lock:
    now = time.time()
    wait = last[0] + gap - now
    last[0] = max(now, last[0] + gap)
  if wait > 0:
    time.sleep(wait)


def next_key():
  with lock:
    key_i[0] += 1
    return KEYS[key_i[0] % len(KEYS)]


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def auth_ok(self):
    if not LOCAL_KEY:
      return True
    return self.headers.get("Authorization", "") == f"Bearer {LOCAL_KEY}"

  def do_GET(self):
    r = client.get(A.upstream + self.path.removeprefix("/v1"), headers={"Authorization": f"Bearer {next_key()}"})
    self.send(r.status_code, r.content, r.headers.get("content-type", "application/json"))

  def send(self, code, body, ctype="application/json"):
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_POST(self):
    if not self.auth_ok():
      return self.send(401, b'{"error":"unauthorized"}')
    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
    body = json.loads(raw or b"{}")
    model = body.get("model", "")
    if model.endswith("-judge"):
      body["model"] = model = model[: -len("-judge")]
    if model in MAP:
      body["model"] = MAP[model]
    # Gemini's OpenAI endpoint names the token limit max_tokens
    if "max_completion_tokens" in body and "generativelanguage" in A.upstream:
      body["max_tokens"] = body.pop("max_completion_tokens")
    url = A.upstream + self.path.removeprefix("/v1")
    stream = bool(body.get("stream"))
    if stream:
      body.setdefault("stream_options", {"include_usage": True})
    t0 = time.time()
    print(time.strftime("%H:%M:%S"), "req", body.get("model"), len(raw), "bytes stream=%s" % stream, flush=True)
    for attempt in range(8):
      pace()
      req = client.build_request("POST", url, json=body, headers={"Authorization": f"Bearer {next_key()}"})
      try:
        r = client.send(req, stream=True)
      except httpx.HTTPError as exc:
        time.sleep(min(60, 5 * 2 ** attempt))
        last_err = str(exc) or repr(exc)
        print(time.strftime("%H:%M:%S"), "retry", attempt, body.get("model"), "exc", last_err[:200], flush=True)
        continue
      if r.status_code in (429, 500, 502, 503, 504) and attempt < 7:
        txt = r.read()[:300]; r.close()
        print(time.strftime("%H:%M:%S"), "retry", attempt, body.get("model"), r.status_code, txt, flush=True)
        time.sleep(min(90, 10 * 2 ** attempt))
        last_err = f"{r.status_code}"
        continue
      break
    else:
      return self.send(503, json.dumps({"error": {"message": f"upstream failed: {last_err}"}}).encode())
    usage = None
    try:
      if r.status_code != 200 or not stream:
        data = r.read()
        if r.status_code == 200:
          try:
            usage = json.loads(data).get("usage")
          except ValueError:
            pass
        return self.send(r.status_code, data, r.headers.get("content-type", "application/json"))
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Transfer-Encoding", "chunked")
      self.end_headers()
      buf = b""
      for chunk in r.iter_bytes():
        buf += chunk
        if b'"usage"' in chunk:
          for line in buf.split(b"\n"):
            if line.startswith(b"data: {") and b'"usage"' in line:
              try:
                u = json.loads(line[6:]).get("usage")
                usage = u or usage
              except ValueError:
                pass
          buf = buf[-4096:]
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()
      self.wfile.write(b"0\r\n\r\n")
    finally:
      r.close()
      logf.write(json.dumps({"t": t0, "dt": round(time.time() - t0, 1), "model": body.get("model"),
                             "status": r.status_code, "usage": usage}) + "\n")
      logf.flush()


ThreadingHTTPServer(("0.0.0.0", A.port), H).serve_forever()
