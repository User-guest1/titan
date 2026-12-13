import json
import urllib.request

payload = {
    "model": "local",
    "messages": [{"role": "user", "content": "Think step by step: what is 12*12? Then answer in one word."}],
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
    "max_tokens": 512, "stream": False,
    "chat_template_kwargs": {"reasoning_effort": "xhigh"},
    "thinking_budget_tokens": -1,
}
req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer local-sk-bonsai"})
with urllib.request.urlopen(req, timeout=600) as r:
    resp = json.load(r)
print(json.dumps(resp["choices"][0]["message"], indent=2, ensure_ascii=False)[:4000])
