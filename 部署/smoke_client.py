"""Exercise one synthetic financial lookup through the chat completions API."""
import json
import sys
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

port, directory = sys.argv[1:]
run = Path(directory)
client = build_opener(ProxyHandler({}))
messages = [{"role": "user", "content": "调用 lookup_report 查询 SIM001 的营业收入，按工具回执回答，写出数值和单位。"}]
tool = {"type": "function", "function": {"name": "lookup_report",
        "description": "按虚构证券代码查询测试财报",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                       "required": ["code"]}}}


def chat(step):
    payload = {"model": "qwen38-smoke", "messages": messages, "tools": [tool],
               "temperature": 0, "max_tokens": 384,
               "chat_template_kwargs": {"enable_thinking": False}}
    body = json.dumps(payload, ensure_ascii=False).encode()
    (run / f"{step}-request.json").write_bytes(body)
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
    with client.open(request, timeout=120) as response:
        data = response.read()
    (run / f"{step}-response.json").write_bytes(data)
    return json.loads(data)["choices"][0]["message"]


first = chat("lookup")
calls = first.get("tool_calls", [])
if len(calls) != 1 or calls[0]["function"]["name"] != "lookup_report":
    raise ValueError("Expected exactly one lookup_report tool call")
code = json.loads(calls[0]["function"]["arguments"])["code"]
records = {"SIM001": {"revenue": 731, "unit": "万元"}}
receipt = records[code]
messages.extend([first, {"role": "tool", "tool_call_id": calls[0]["id"],
                         "content": json.dumps(receipt, ensure_ascii=False)}])
answer = chat("answer")
print(answer.get("content"))
if answer.get("tool_calls") or "731" not in (answer.get("content") or "") or "万元" not in (answer.get("content") or ""):
    raise ValueError("Final response did not report the synthetic value and unit")
