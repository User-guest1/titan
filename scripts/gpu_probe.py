import json
import subprocess
import threading
import time
import urllib.request

payload = {"model": "local", "messages": [{"role": "user", "content": "Write a long story about a robot."}],
           "max_tokens": 128, "temperature": 1.0, "reasoning_effort": "low"}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})

stop = threading.Event()
samples = []


def probe():
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        samples.append(out)
        time.sleep(0.5)


t = threading.Thread(target=probe, daemon=True)
t.start()
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=900) as r:
    resp = json.load(r)
dt = time.perf_counter() - t0
stop.set()
t.join()
print("seconds", round(dt, 2), "usage", resp.get("usage"))
print("gpu samples (first 12):")
for s in samples[:12]:
    print(" ", s)
