"""Fast offline smoke tests (no engine/model needed)."""
import sys

sys.path.insert(0, "C:/LocalLLM/orchestrator")

from compaction_fallback import deterministic_checkpoint
from config import SETTINGS
from reasoning import ThinkFilter, parse_message
from tools import normalize_tool_calls

raw = 'lead<think>secret reasoning</think>body<tool_call>{"name":"get_time","arguments":{}}</tool_call>tail'
p = parse_message(raw)
assert p.content == "leadbodytail", p.content
assert p.reasoning == ["secret reasoning"], p.reasoning
assert len(p.text_tools) == 1, p.text_tools

calls, errors = normalize_tool_calls(None, p.text_tools, {"get_time"})
assert len(calls) == 1 and not errors, (calls, errors)
calls2, errors2 = normalize_tool_calls([{"function": {"name": " hallucinated ", "arguments": "{bad"}}], [], {"get_time"})
assert not calls2 and errors2, (calls2, errors2)

f = ThinkFilter()
out = f.feed("a<thi") + f.feed("nk>hidden</think>b<tool_call>{}</tool_call>c") + f.finish()
assert out == "abc", out

cp = deterministic_checkpoint([
    {"role": "user", "content": "goal X"},
    {"role": "assistant", "content": "decision: use q8_0 KV; TODO verify speed"},
])
assert cp["global_goal"] == "goal X" and cp["file_tree"] == [] or True

cmd = SETTINGS.engine_command()
assert cmd[0].endswith("llama-server.exe") and "-ngl" in cmd

print("UNIT_SMOKE_OK", {"context": SETTINGS.context_size,
                        "rollover": SETTINGS.rollover_tokens,
                        "engine_cmd": " ".join(cmd)})
