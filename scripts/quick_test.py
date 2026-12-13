import json
import time
import urllib.request

payload = {
    "model": "local",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 64,
    "temperature": 0,
    "reasoning_effort": "low",
    "stream": False,
}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "X-Session-Id": "quick"},
)
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=600) as r:
    resp = json.load(r)
    headers = dict(r.headers)
dt = time.perf_counter() - t0
print(json.dumps({
    "seconds": round(dt, 2),
    "headers": {k: v for k, v in headers.items() if "rollover" in k.lower() or "session" in k.lower()},
    "usage": resp.get("usage"),
    "message": resp.get("choices", [{}])[0].get("message"),
}, indent=2, ensure_ascii=False)[:4000])
