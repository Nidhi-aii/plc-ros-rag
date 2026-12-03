"""Tool-calling agent using OpenAI: the model decides when to search the docs.
Every query is logged by CODE (not by the model) so logging can't be skipped.
Usage (PowerShell):
  $env:OPENAI_API_KEY="sk-..."
  python agent_openai.py"""
import csv
import json
import os
import pathlib
import time
from openai import OpenAI
from common import search

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CHUNK, OVERLAP = int(os.getenv("CHUNK", 500)), int(os.getenv("OVERLAP", 50))
MAX_STEPS = 5  # hard cap on tool-call rounds: prevents runaway loops

client = OpenAI()

SYSTEM = (
    "You are a technical assistant for PLC and ROS documentation. "
    "Answer ONLY from text returned by search_docs. Cite sources as [file p.N]. "
    "If the retrieved text does not contain the answer, say so plainly. "
    "Do not guess. Search again with different wording if the first results are weak."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Semantic search over the indexed PLC/ROS documents. Returns the top passages with source file and page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in plain language"},
                    "k": {"type": "integer", "description": "Number of passages (default 4)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_answer",
            "description": "Save a question and its answer to saved_answers.csv. Only call when the user asks to save.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
                "required": ["question", "answer"],
            },
        },
    },
]


def run_tool(name, args):
    if name == "search_docs":
        hits = search(args["query"], k=args.get("k", 4), chunk=CHUNK, overlap=OVERLAP)
        return "\n\n".join(f"[{h['source']} p.{h['page']}] {h['text']}" for h in hits)
    if name == "save_answer":
        with open("saved_answers.csv", "a", newline="") as f:
            csv.writer(f).writerow([args["question"], args["answer"]])
        return "saved"
    raise ValueError(f"unknown tool {name}")


def ask(question):
    t0 = time.time()
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    tool_log, in_tok, out_tok = [], 0, 0
    for _ in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, max_tokens=1024
        )
        in_tok += resp.usage.prompt_tokens
        out_tok += resp.usage.completion_tokens
        msg = resp.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or ""
            break
        messages.append(msg)
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
                tool_log.append({"tool": tc.function.name, "input": args})
                out = run_tool(tc.function.name, args)
            except Exception as e:  # return the error to the model instead of crashing
                out = f"error: {e}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    else:
        answer = "(stopped: max tool steps reached)"

    pathlib.Path("logs").mkdir(exist_ok=True)
    with open("logs/queries.jsonl", "a") as f:
        f.write(json.dumps({
            "q": question, "answer": answer, "tools": tool_log,
            "latency_s": round(time.time() - t0, 2),
            "in_tokens": in_tok, "out_tokens": out_tok, "model": MODEL,
        }) + "\n")
    return answer


if __name__ == "__main__":
    while True:
        q = input("\nask> ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        print(ask(q))
