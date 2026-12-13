"""Parse/strip <think> blocks and repair text-embedded tool calls."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>((?:(?!</think>).)*)$", re.DOTALL | re.IGNORECASE)
TOOL_TAG_RE = re.compile(
    r"<tool_call(?:\s+[^>]*)?>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE
)


@dataclass
class ParsedMessage:
    content: str
    reasoning: list[str] = field(default_factory=list)
    text_tools: list[dict] = field(default_factory=list)


def parse_message(raw: str) -> ParsedMessage:
    reasoning = [m.group(1).strip() for m in THINK_RE.finditer(raw)]
    unclosed = UNCLOSED_THINK_RE.search(raw)
    if unclosed:
        reasoning.append(unclosed.group(1).strip())
    tools: list[dict] = []
    for m in TOOL_TAG_RE.finditer(raw):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                tools.append(obj)
        except json.JSONDecodeError:
            pass

    def scrub(text: str) -> str:
        text = THINK_RE.sub("", text)
        text = UNCLOSED_THINK_RE.sub("", text)
        text = TOOL_TAG_RE.sub("", text)
        return text.strip()

    return ParsedMessage(scrub(raw), reasoning, tools)


class ThinkFilter:
    """Incremental SSE filter: removes <think> and text tool tags, emits clean text."""

    PREFIXES = ("<think>", "<tool_call", "</think>")

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False
        self.in_tool = False
        self.tool_buf = ""
        self.reasoning: list[str] = []
        self.text_tools: list[str] = []

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out: list[str] = []
        while self.buf:
            if self.in_think:
                idx = self.buf.lower().find("</think>")
                if idx < 0:
                    self.reasoning.append(self.buf)
                    self.buf = ""
                    break
                self.reasoning.append(self.buf[:idx])
                self.buf = self.buf[idx + len("</think>"):]
                self.in_think = False
                continue
            if self.in_tool:
                idx = self.buf.lower().find("</tool_call>")
                if idx < 0:
                    self.tool_buf += self.buf
                    self.buf = ""
                    break
                self.tool_buf += self.buf[:idx]
                self.text_tools.append(self.tool_buf)
                self.tool_buf = ""
                self.buf = self.buf[idx + len("</tool_call>"):]
                self.in_tool = False
                continue

            idx = self.buf.find("<")
            if idx < 0:
                out.append(self.buf)
                self.buf = ""
                break
            if idx > 0:
                out.append(self.buf[:idx])
                self.buf = self.buf[idx:]

            low = self.buf.lower()
            if low.startswith("<think>"):
                self.buf = self.buf[len("<think>"):]
                self.in_think = True
                continue
            if low.startswith("</think>"):
                self.buf = self.buf[len("</think>"):]
                continue
            if low.startswith("<tool_call"):
                end = self.buf.find(">")
                if end < 0:
                    break  # wait for opening tag to complete
                self.buf = self.buf[end + 1:]
                self.in_tool = True
                continue
            if len(self.buf) < len("<tool_call") and any(
                p.startswith(low) for p in self.PREFIXES
            ):
                break  # potential partial tag — wait for more tokens
            out.append("<")
            self.buf = self.buf[1:]
        return "".join(out)

    def finish(self) -> str:
        tail = self.feed("")
        if self.in_think:
            self.reasoning.append(self.buf)
            self.buf = ""
            self.in_think = False
        if self.in_tool:
            self.text_tools.append(self.tool_buf)
            self.tool_buf = ""
            self.in_tool = False
        leftover = self.buf
        self.buf = ""
        return tail + leftover
