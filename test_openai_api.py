"""Local test of the OpenAI shim: FastAPI app + a stub generate_fn.

Verifies the HTTP surface (routing, streaming, JSON shape, edge cases) without
touching torch, ZeroGPU, or the model. The Gradio mount is exercised separately
because importing gradio+torch here is slow and irrelevant to the API contract.
"""
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from openai_api import add_openai_routes


def fake_generate(messages, max_new_tokens, temperature, top_p, top_k, repetition_penalty):
    """Echoes what it received, so we can assert the params were plumbed through."""
    last = messages[-1]["content"] if messages else ""
    yield f"[n={max_new_tokens} t={temperature} p={top_p} k={top_k} r={repetition_penalty}] "
    for i in range(0, len(last), 4):
        yield last[i:i + 4]


app = FastAPI()
add_openai_routes(app, model_id="test-model", generate_fn=fake_generate)
c = TestClient(app)

fails = []


def check(label, cond, extra=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{'' if cond else '  ' + str(extra)}")
    if not cond:
        fails.append(label)


print("GET /v1/models")
r = c.get("/v1/models")
check("200", r.status_code == 200, r.status_code)
check("model id", r.json()["data"][0]["id"] == "test-model", r.json())

print("GET /health")
r = c.get("/health")
check("200", r.status_code == 200, r.status_code)

print("POST /v1/chat/completions (non-streaming)")
r = c.post("/v1/chat/completions", json={
    "model": "x",
    "messages": [{"role": "user", "content": "hello world"}],
    "max_tokens": 42,
    "temperature": 0.3,
})
check("200", r.status_code == 200, r.text[:300])
body = r.json()
check("object", body["object"] == "chat.completion", body.get("object"))
check("role", body["choices"][0]["message"]["role"] == "assistant")
check("content echoed", "hello world" in body["choices"][0]["message"]["content"], body)
check("params plumbed", "n=42" in body["choices"][0]["message"]["content"] and "t=0.3" in body["choices"][0]["message"]["content"], body)
check("finish_reason", body["choices"][0]["finish_reason"] == "stop")

print("POST streaming")
with c.stream("POST", "/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "abcd"}],
    "stream": True,
}) as r:
    check("200", r.status_code == 200, r.status_code)
    raw = "".join(r.iter_text())
check("has data: prefix", raw.startswith("data: "), raw[:80])
check("terminates with [DONE]", raw.rstrip().endswith("data: [DONE]"), raw[-80:])
chunks = [l for l in raw.splitlines() if l.startswith("data: ") and "[DONE]" not in l]
check("multiple chunks", len(chunks) >= 2, len(chunks))
parsed = [json.loads(l[6:]) for l in chunks]
check("first chunk role", parsed[0]["choices"][0]["delta"].get("role") == "assistant", parsed[0])
check("last chunk finish", parsed[-1]["choices"][0]["finish_reason"] == "stop", parsed[-1])
text = "".join(p["choices"][0]["delta"].get("content", "") for p in parsed)
check("stream reassembles", "abcd" in text, text)

print("edge cases")
r = c.post("/v1/chat/completions", json={"messages": []})
check("empty messages ok", r.status_code == 200, r.text[:200])

r = c.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": [{"type": "text", "text": "blocks"}]}]
})
check("block-list content flattened", r.status_code == 200 and "blocks" in r.json()["choices"][0]["message"]["content"], r.text[:300])

r = c.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "x"}],
    "frequency_penalty": 0.5, "presence_penalty": 0.1, "seed": 7, "n": 1, "user": "u",
})
check("ignored extras accepted", r.status_code == 200, r.text[:200])

r = c.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 11,
})
check("max_completion_tokens honored", "n=11" in r.json()["choices"][0]["message"]["content"], r.text[:200])

r = c.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "x"}],
    "content": [{"type": "image_url", "image_url": {"url": "http://x"}}],
})
check("malformed extra field tolerated", r.status_code in (200, 422), r.status_code)

print()
print("FAILURES:", fails if fails else "none")
