"""Run a financial question against a local chat model and record the conversation."""
import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from report_lookup import TOOL, lookup


def ask(port, trace, question, *, tools=None, dispatch=None, rounds=3, instruction=""):
    messages = [{"role": "system", "content": "你是财报查证助手。用工具按用户指定的截止日查证，按原值、单位和公告页码回答。若缺证据则如实说明。" + instruction},
                {"role": "user", "content": question}]
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
    client = build_opener(ProxyHandler({}))
    with trace.open("x", encoding="utf-8") as log:
        def record(event, data):
            log.write(json.dumps({"event": event, "data": data}, ensure_ascii=False) + "\n")
            log.flush()

        record("input", messages)
        for _ in range(rounds):
            payload = {"model": "qwen38-smoke", "messages": messages, "tools": tools or [TOOL],
                       "temperature": 0, "max_tokens": 384,
                       "chat_template_kwargs": {"enable_thinking": False}}
            request = Request(endpoint, data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with client.open(request, timeout=120) as response:
                reply = json.load(response)["choices"][0]["message"]
            record("assistant", reply)
            messages.append(reply)
            if not reply.get("tool_calls"):
                return reply.get("content") or ""
            for call in reply["tool_calls"]:
                fn = call["function"]
                try:
                    args = json.loads(fn["arguments"])
                    if dispatch:
                        receipt = dispatch(fn["name"], args)
                    elif fn["name"] == TOOL["function"]["name"]:
                        receipt = lookup(args)
                    else:
                        receipt = {"error": "未知工具"}
                except json.JSONDecodeError:
                    receipt = {"error": "参数必须是 JSON"}
                record("tool", {"call_id": call["id"], "receipt": receipt})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(receipt, ensure_ascii=False)})
    raise RuntimeError("达到本次调用轮数上限")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("question")
    args = parser.parse_args()
    print(ask(args.port, args.trace, args.question))
