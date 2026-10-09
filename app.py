import spaces  # noqa: F401  -- MUST precede torch (ZeroGPU patches torch.cuda on import)

import os
import uuid
from collections.abc import Iterator
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, BatchFeature, StoppingCriteria
from transformers.generation.streamers import TextIteratorStreamer

from openai_api import add_openai_routes

MODEL_ID = os.environ.get("MODEL_ID", "huihui-ai/Huihui-gemma-4-31B-it-abliterated")

# --- Memory plan ----------------------------------------------------------
# The 31B checkpoint is 62.6 GB in bf16; ZeroGPU's default `large` slice is 48 GB,
# so bf16 does not fit. 4-bit NF4 lands the weights around 17 GB, leaving room for
# activations and KV cache. (xlarge/96 GB would fit bf16 but costs 2x quota/second,
# which exceeds a free visitor's entire daily allowance for one long turn.)
QUANT_MODE = os.environ.get("QUANT_MODE", "auto").lower()
FALLBACK_ID = os.environ.get("FALLBACK_ID", "huihui-ai/Huihui-gemma-4-12B-it-abliterated")

THINKING_START = "<|channel>"
THINKING_END = "<channel|>"


def _load_nf4(model_id: str):
    from transformers import BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return AutoModelForMultimodalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="cuda",  # safe: bnb's loader is ZeroGPU-aware
        dtype=torch.bfloat16,
    ).eval()


def _load_bf16(model_id: str):
    return AutoModelForMultimodalLM.from_pretrained(
        model_id, device_map="auto", dtype=torch.bfloat16
    ).eval()


def load_model(model_id: str, mode: str):
    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    if mode == "nf4":
        return processor, _load_nf4(model_id)
    if mode == "bf16":
        return processor, _load_bf16(model_id)

    errors = []
    for attempt in (_load_nf4, _load_bf16):
        try:
            print(f"[load] trying {attempt.__name__} for {model_id}", flush=True)
            return processor, attempt(model_id)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{attempt.__name__}: {e}")
            print(f"[load] {attempt.__name__} failed: {e}", flush=True)
    raise RuntimeError(" | ".join(errors))


try:
    processor, model = load_model(MODEL_ID, QUANT_MODE)
    ACTIVE_ID = MODEL_ID
except Exception as e:  # noqa: BLE001
    print(f"[load] {MODEL_ID} unusable ({e}); falling back to {FALLBACK_ID}", flush=True)
    processor, model = load_model(FALLBACK_ID, "bf16")
    ACTIVE_ID = FALLBACK_ID

print(f"[load] serving {ACTIVE_ID}", flush=True)

_KEEP_TOKENS = {THINKING_START, THINKING_END}
_STRIP_TOKENS = sorted(
    (t for t in processor.tokenizer.all_special_tokens if t not in _KEEP_TOKENS),
    key=len,
    reverse=True,  # longest first, so a short token can't corrupt a longer one
)


def _strip_special_tokens(text: str) -> str:
    for tok in _STRIP_TOKENS:
        text = text.replace(tok, "")
    return text


class StopOnSignal(StoppingCriteria):
    """Lets the consumer halt generation early (client disconnect, timeout)."""

    def __init__(self) -> None:
        self.stopped = False

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: object) -> bool:
        return self.stopped


@spaces.GPU(duration=120)
def _generate_on_gpu(
    inputs: BatchFeature,
    max_new_tokens: int,
    thinking: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> Iterator[str]:
    inputs = inputs.to(device=model.device)

    streamer = TextIteratorStreamer(
        processor, timeout=30.0, skip_prompt=True, skip_special_tokens=not thinking
    )
    stop_criteria = StopOnSignal()
    generate_kwargs = {
        **inputs,
        "streamer": streamer,
        "stopping_criteria": [stop_criteria],
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "disable_compile": True,
    }
    if temperature > 0:
        generate_kwargs |= {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
    else:
        generate_kwargs["do_sample"] = False

    exception_holder: list[Exception] = []

    def _generate() -> None:
        try:
            model.generate(**generate_kwargs)
        except Exception as e:  # noqa: BLE001
            exception_holder.append(e)
        finally:
            # generate() only signals the streamer on the happy path; without this a
            # failure (OOM, etc.) blocks the consumer until the streamer timeout,
            # hiding the real error behind an empty queue.
            streamer.end()

    thread = Thread(target=_generate)
    thread.start()

    accumulated = ""
    try:
        for chunk in streamer:
            # TextIteratorStreamer normally yields *deltas* (" Here are"), but on
            # this stack it yields the *cumulative* text so far ("Here are"). A
            # plain "".join(chunks) is only right for deltas -- given cumulative
            # chunks it re-appends the whole prefix every step, producing the
            # "Here Here are Here are three" looping seen in the UI. Detect which
            # contract we're getting and handle both.
            if chunk.startswith(accumulated) and len(chunk) > len(accumulated):
                accumulated = chunk
            else:
                accumulated += chunk
            yield _strip_special_tokens(accumulated) if thinking else accumulated
    finally:
        # Reclaim the worker thread on every exit path: normal completion, client
        # disconnect (GeneratorExit), or streamer timeout.
        stop_criteria.stopped = True
        thread.join()

    if exception_holder:
        raise gr.Error(f"Generation failed: {exception_holder[0]}")


def _as_text(content) -> str:
    """Flatten a Gradio message `content` to plain text.

    Gradio 6 sends a block list (``[{"type": "text", ...}]``); API clients and
    older Gradio send a bare string. Accept both.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text") or "")
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return "" if content is None else str(content)


def _build_inputs(messages: list[dict], thinking: bool):
    """Render chat messages into model inputs (no GPU work).

    Templating only -- it must NOT call the @spaces.GPU function on the caller's
    behalf, because ZeroGPU's startup scan requires each wired handler to
    reference the decorated function directly.
    """
    templated = [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in messages
    ]
    template_kwargs: dict = {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "add_generation_prompt": True,
    }
    if thinking:
        template_kwargs["enable_thinking"] = True
    return processor.apply_chat_template(templated, **template_kwargs)


def generate(
    messages: list[dict],
    max_new_tokens: int = 1000,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    repetition_penalty: float = 1.0,
    thinking: bool = False,
) -> Iterator[str]:
    """Completion entry point for the OpenAI-compatible API (yields deltas)."""
    # `_generate_on_gpu` yields cumulative snapshots, because the Gradio Chatbot
    # assigns the whole string on every update. The OpenAI contract wants
    # *deltas* instead (callers either "".join(...) the generator or forward each
    # item as a stream chunk). Feeding snapshots to a delta consumer re-appends
    # the prefix every step, producing "Here Here are Here are three" looping.
    previous = ""
    for snapshot in _generate_on_gpu(
        inputs=_build_inputs(messages, thinking),
        max_new_tokens=int(max_new_tokens),
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=int(top_k),
        repetition_penalty=repetition_penalty,
    ):
        if snapshot.startswith(previous):
            delta = snapshot[len(previous):]
        else:
            delta = snapshot  # unexpected reset; resend rather than drop text
        previous = snapshot
        if delta:
            yield delta


# --------------------------------------------------------------------------- #
# Chat history (persisted in the browser's localStorage via gr.BrowserState)
# --------------------------------------------------------------------------- #
# Shape: {"chats": [{"id", "title", "created", "messages": [{"role","content"}]}],
#         "current": "<id>"}
EMPTY_STORE: dict = {"chats": [], "current": None}


def _store(value) -> dict:
    """Coerce whatever BrowserState hands back into a usable dict."""
    if not isinstance(value, dict):
        return {"chats": [], "current": None}
    return {"chats": value.get("chats") or [], "current": value.get("current")}


def _chat_by_id(store: dict, chat_id: str | None) -> dict | None:
    for c in store["chats"]:
        if c.get("id") == chat_id:
            return c
    return None


def _derive_title(text: str, limit: int = 38) -> str:
    """First line of the opening message, trimmed -- like most chat UIs do."""
    one_line = " ".join((text or "").split())
    if not one_line:
        return "New chat"
    return one_line[:limit] + ("…" if len(one_line) > limit else "")


def _chat_choices(store: dict) -> list[tuple[str, str]]:
    """(label, id) pairs for the history dropdown, newest first."""
    out = []
    for c in reversed(store["chats"]):
        label = c.get("title") or "New chat"
        if c.get("id") == store.get("current"):
            label = f"▸ {label}"
        out.append((label, c["id"]))
    return out or [("(no saved chats)", "")]


def _strip_reasoning(text: str) -> str:
    """Drop the thinking channel from a stored assistant message.

    Reasoning is not kept in history: it is verbose, it would be re-fed to the
    model on every later turn, and the model only wants its final answer back.
    """
    if not text.startswith(THINKING_START):
        return text
    body = text[len(THINKING_START):].removeprefix("thought\n")
    if THINKING_END in body:
        return body.split(THINKING_END, 1)[1]
    return ""


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #
def new_chat(store):
    store = _store(store)
    store["current"] = None
    return (
        store,
        [],                       # chatbot
        "",                       # message box
        gr.update(choices=_chat_choices(store), value=None),
    )


def load_chat(store, chat_id):
    """Restore a saved conversation into the chatbot."""
    store = _store(store)
    if not chat_id:
        return store, [], gr.update()
    chat = _chat_by_id(store, chat_id)
    if chat is None:
        return store, [], gr.update()
    store["current"] = chat_id
    return store, list(chat.get("messages") or []), gr.update(choices=_chat_choices(store))


def delete_chat(store, chat_id):
    store = _store(store)
    if chat_id:
        store["chats"] = [c for c in store["chats"] if c.get("id") != chat_id]
        if store.get("current") == chat_id:
            store["current"] = None
    return (
        store,
        [],
        gr.update(choices=_chat_choices(store), value=None),
    )


def chat(
    message: str,
    history: list[dict],
    store,
    thinking: bool,
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> Iterator[tuple[str, list[dict], dict, object]]:
    """Stream a reply, then persist the finished turn to history."""
    if not message.strip():
        raise gr.Error("Please enter a message.")

    history = list(history or [])
    store = _store(store)

    # Build the prompt from history + the new turn. Reasoning is stripped from
    # prior assistant turns so it isn't fed back in.
    prompt_messages = []
    if system_prompt:
        prompt_messages.append({"role": "system", "content": system_prompt})
    for item in history:
        role = item.get("role")
        text = _as_text(item.get("content"))
        if role == "assistant":
            text = _strip_reasoning(text)
        if text:
            prompt_messages.append({"role": role, "content": text})
    prompt_messages.append({"role": "user", "content": message})

    history = [*history, {"role": "user", "content": message},
               {"role": "assistant", "content": ""}]

    for raw in _generate_on_gpu(
        inputs=_build_inputs(prompt_messages, thinking),
        max_new_tokens=int(max_new_tokens),
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=int(top_k),
        repetition_penalty=repetition_penalty,
    ):
        # With thinking on the stream still carries the channel delimiters;
        # Chatbot.reasoning_tags lifts that span into its own collapsible bubble.
        history[-1]["content"] = raw
        yield "", history, store, gr.update()

    # --- persist the completed turn ---
    chat_id = store.get("current")
    chat_obj = _chat_by_id(store, chat_id)
    if chat_obj is None:
        chat_id = uuid.uuid4().hex[:12]
        chat_obj = {
            "id": chat_id,
            "title": _derive_title(message),
            "created": None,
            "messages": [],
        }
        store["chats"].append(chat_obj)
        store["current"] = chat_id

    chat_obj["messages"] = [
        {"role": m["role"], "content": _as_text(m.get("content"))} for m in history
    ]

    yield "", history, store, gr.update(choices=_chat_choices(store), value=chat_id)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
CSS = """
.gradio-container { max-width: 100% !important; }
#owui-sidebar { background: var(--block-background-fill); border-right: 1px solid var(--border-color-primary); }
#owui-title { font-weight: 600; margin-bottom: 0.25rem; }
#owui-sub { color: var(--body-text-color-subdued); font-size: 0.85rem; margin-bottom: 0.75rem; }
"""

with gr.Blocks(title="Gemma 4 31B Abliterated", fill_height=True) as demo:
    # Per-browser persistence: encrypted localStorage, no server-side store.
    store = gr.BrowserState(EMPTY_STORE, storage_key="gemma31b_chats")

    with gr.Sidebar(label="Chats", open=True, width=300):
        gr.Markdown("### Chats", elem_id="owui-title")
        new_btn = gr.Button("＋  New chat", variant="primary", size="sm")
        chat_list = gr.Dropdown(
            choices=_chat_choices(EMPTY_STORE),
            label=None,
            show_label=False,
            interactive=True,
        )
        with gr.Row():
            delete_btn = gr.Button("Delete", size="sm", variant="stop")
        gr.Markdown(
            "History is saved in this browser only — it is not stored on the server.",
            elem_id="owui-sub",
        )

    gr.Markdown("## Gemma 4 31B Abliterated")
    gr.Markdown(
        f"`{ACTIVE_ID}` · 4-bit NF4 on ZeroGPU · uncensored abliteration of Google's Gemma 4 31B"
    )

    chatbot = gr.Chatbot(
        height=560,
        layout="bubble",
        buttons=["copy", "copy_all"],
        # Gradio lifts anything between these tags into its own collapsible
        # "Reasoning" bubble, so we stream raw text with the delimiters intact.
        reasoning_tags=[(THINKING_START, THINKING_END)],
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Send a message…  (Enter to send, Shift+Enter for newline)",
            show_label=False,
            container=False,
            lines=1,
            max_lines=8,
            scale=8,
            autofocus=True,
        )
        send = gr.Button("Send", variant="primary", scale=1, min_width=90)

    with gr.Row():
        clear_btn = gr.Button("Clear view", size="sm", variant="secondary")

    with gr.Accordion("Settings", open=False):
        thinking = gr.Checkbox(
            value=False,
            label="Show reasoning",
            info="Gemma 4 emits a thinking channel before its answer.",
        )
        system_prompt = gr.Textbox(
            value="", label="System prompt", placeholder="Optional", lines=2
        )
        max_new_tokens = gr.Slider(100, 3000, value=1000, step=50, label="Max new tokens")
        temperature = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Temperature")
        top_p = gr.Slider(0.0, 1.0, value=0.95, step=0.05, label="Top-p")
        top_k = gr.Slider(0, 100, value=64, step=1, label="Top-k")
        repetition_penalty = gr.Slider(1.0, 2.0, value=1.0, step=0.05, label="Repetition penalty")

    chat_inputs = [
        msg, chatbot, store, thinking, system_prompt,
        max_new_tokens, temperature, top_p, top_k, repetition_penalty,
    ]
    chat_outputs = [msg, chatbot, store, chat_list]

    msg.submit(chat, chat_inputs, chat_outputs)
    send.click(chat, chat_inputs, chat_outputs)

    new_btn.click(new_chat, [store], [store, chatbot, msg, chat_list])
    chat_list.change(load_chat, [store, chat_list], [store, chatbot, chat_list])
    delete_btn.click(delete_chat, [store, chat_list], [store, chatbot, chat_list])
    clear_btn.click(lambda: ([], ""), None, [chatbot, msg], queue=False)

    # Restore the last-opened conversation on page load.
    demo.load(
        lambda s: load_chat(s, _store(s).get("current")),
        [store],
        [store, chatbot, chat_list],
    )


# --------------------------------------------------------------------------- #
# Serve: OpenAI-compatible API + the Gradio UI on ONE server
# --------------------------------------------------------------------------- #
# Two Gradio 6 behaviours make the obvious approaches fail:
#  1. A separate FastAPI app on uvicorn :7860 dies with "address already in use"
#     -- Gradio's runtime already binds it. ZeroGPU then reports the misleading
#     "No @spaces.GPU function detected during startup".
#  2. Registering routes on demo.app and calling demo.launch() also loses them:
#     launch() builds a fresh app via App.create_app() and discards the old one.
# So: register on the app object, then pass that same object back via _app=.
# ssr_mode=False is required -- Gradio 6 otherwise starts a second Node front-end
# that proxies unknown paths and would swallow /v1.
add_openai_routes(demo.app, model_id=MODEL_ID, generate_fn=generate)

if __name__ == "__main__":
    demo.launch(
        _app=demo.app,
        theme=gr.themes.Soft(),
        css=CSS,           # Gradio 6 moved css off the Blocks constructor
        ssr_mode=False,
    )
