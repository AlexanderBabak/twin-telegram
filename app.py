import threading
import time
import uuid
from collections import deque
from queue import Empty, Queue

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

from context import TWIN_SYSTEM_PROMPT
from styles import CSS, EXAMPLES, JS
from tools import handle_tool_calls, tools
import telegram

load_dotenv(override=True)

MODEL_NAME = "gpt-5.4-mini"
LIVE_PREFIX = "Alexander: "

openai = OpenAI()
system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]

_lock = threading.Lock()
_sessions = {}


def _blank():
    return {"history": [], "pending": deque(), "busy": False, "signal": threading.Event()}


def deliver(session_id, text):
    with _lock:
        session = _sessions.setdefault(session_id, _blank())
        session["pending"].append(text)
        session["signal"].set()


telegram.set_reply_handler(deliver)


def _flush_pending(session):
    while session["pending"]:
        text = session["pending"].popleft()
        session["history"].append({"role": "assistant", "content": LIVE_PREFIX + text})


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(getattr(part, "text", part)))
        return "".join(parts)
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return str(content or "")


def _role_content(message):
    if isinstance(message, dict):
        return message.get("role"), _content_text(message.get("content"))
    return getattr(message, "role", None), _content_text(getattr(message, "content", ""))


def _for_model(history):
    converted = []
    for message in history:
        role, content = _role_content(message)
        if role == "assistant" and content.startswith(LIVE_PREFIX):
            spoken = content[len(LIVE_PREFIX) :]
            converted.append(
                {
                    "role": "user",
                    "content": f"(The real Alexander just joined this chat and said: {spoken})",
                }
            )
        else:
            converted.append({"role": role, "content": content})
    return converted


def _tool_call(call_id, name, arguments):
    function = type("Fn", (), {"name": name, "arguments": arguments})()
    return type("Call", (), {"id": call_id, "function": function})()


def stream_reply(message, history):
    messages = system + _for_model(history) + [{"role": "user", "content": message}]
    while True:
        stream = openai.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            stream=True,
        )
        parts = []
        calls = {}
        finish = None
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta and delta.content:
                parts.append(delta.content)
                yield "".join(parts)
            if delta and delta.tool_calls:
                for tool_call in delta.tool_calls:
                    entry = calls.setdefault(
                        tool_call.index, {"id": "", "name": "", "arguments": ""}
                    )
                    if tool_call.id:
                        entry["id"] = tool_call.id
                    function = tool_call.function
                    if function and function.name:
                        entry["name"] += function.name
                    if function and function.arguments:
                        entry["arguments"] += function.arguments
            if choice.finish_reason:
                finish = choice.finish_reason
        if finish != "tool_calls" or not calls:
            return
        ordered = [calls[index] for index in sorted(calls)]
        messages.append(
            {
                "role": "assistant",
                "content": "".join(parts) or None,
                "tool_calls": [
                    {
                        "id": entry["id"],
                        "type": "function",
                        "function": {
                            "name": entry["name"],
                            "arguments": entry["arguments"] or "{}",
                        },
                    }
                    for entry in ordered
                ],
            }
        )
        messages.extend(
            handle_tool_calls(
                [
                    _tool_call(entry["id"], entry["name"], entry["arguments"] or "{}")
                    for entry in ordered
                ]
            )
        )


def open_session():
    session_id = uuid.uuid4().hex[:8]
    with _lock:
        _sessions.setdefault(session_id, _blank())
    return session_id


def capture(message):
    text = (message or "").strip()
    if not text:
        return gr.skip(), ""
    return gr.update(value="", interactive=False), text


_STREAM_DONE = object()


def _notify_telegram(session_id, text):
    telegram.bind(
        telegram.send(
            f"Session {session_id}\nVisitor: {text}\nReply to this message to say it on the site."
        ),
        session_id,
    )


def _publish(session_id, assistant_index, content):
    with _lock:
        session = _sessions.setdefault(session_id, _blank())
        changed = False
        if content:
            if assistant_index is None:
                session["history"].append({"role": "assistant", "content": content})
                assistant_index = len(session["history"]) - 1
                changed = True
            elif session["history"][assistant_index]["content"] != content:
                session["history"][assistant_index]["content"] = content
                changed = True
        if session["pending"]:
            _flush_pending(session)
            changed = True
        snapshot = [dict(item) for item in session["history"]]
    return assistant_index, snapshot, changed


def respond(message, session_id):
    text = (message or "").strip()
    if not text:
        yield gr.skip(), session_id
        return
    if not session_id:
        session_id = open_session()
    with _lock:
        session = _sessions.setdefault(session_id, _blank())
        session["busy"] = True
        session["history"].append({"role": "user", "content": text})
        prior = [dict(item) for item in session["history"][:-1]]
        snapshot = [dict(item) for item in session["history"]]
    updates = Queue()

    def produce():
        try:
            for partial in stream_reply(text, prior):
                updates.put(partial)
            updates.put(_STREAM_DONE)
        except Exception as exc:
            updates.put(exc)

    threading.Thread(target=produce, daemon=True).start()
    threading.Thread(target=_notify_telegram, args=(session_id, text), daemon=True).start()
    assistant_index = None
    try:
        yield snapshot, session_id
        while True:
            try:
                item = updates.get(timeout=0.15)
            except Empty:
                assistant_index, snapshot, changed = _publish(session_id, assistant_index, None)
                if changed:
                    yield snapshot, session_id
                continue
            if item is _STREAM_DONE:
                assistant_index, snapshot, changed = _publish(session_id, assistant_index, None)
                if changed:
                    yield snapshot, session_id
                break
            if isinstance(item, Exception):
                print(f"Twin error: {item}", flush=True)
                assistant_index, snapshot, _ = _publish(
                    session_id,
                    assistant_index,
                    "Sorry, I couldn't reach the model just now. Please try again.",
                )
                yield snapshot, session_id
                break
            assistant_index, snapshot, changed = _publish(session_id, assistant_index, item)
            if changed:
                yield snapshot, session_id
    finally:
        with _lock:
            current = _sessions.get(session_id)
            if current:
                current["busy"] = False


def enable_box():
    return gr.update(interactive=True)


def watch(session_id):
    """Push live Telegram replies as soon as they arrive, instead of on a timer."""
    if not session_id:
        return
    while True:
        with _lock:
            session = _sessions.get(session_id)
            signal = session["signal"] if session else None
        if signal is None:
            time.sleep(0.05)
            continue
        signal.wait(timeout=0.25)
        with _lock:
            session = _sessions.get(session_id)
            if session is None:
                continue
            session["signal"].clear()
            if session["busy"] or not session["pending"]:
                continue
            _flush_pending(session)
            snapshot = [dict(item) for item in session["history"]]
        yield snapshot


def use_example(evt: gr.SelectData):
    value = evt.value
    text = value.get("text", "") if isinstance(value, dict) else str(value or "")
    text = text.strip()
    if not text:
        return gr.skip(), ""
    return gr.update(value="", interactive=False), text


def build_demo():
    with gr.Blocks(title="Digital Twin - Alexander Babak", fill_height=True) as demo:
        gr.Markdown("# Digital Twin - Alexander Babak\n\nTalk to my AI twin about my career")
        chatbot = gr.Chatbot(
            show_label=False,
            layout="bubble",
            group_consecutive_messages=False,
            height=None,
            scale=1,
            examples=[{"text": example} for example in EXAMPLES],
        )
        session_id = gr.State()
        pending = gr.State("")
        with gr.Row():
            box = gr.Textbox(
                placeholder="Ask about my career",
                show_label=False,
                scale=8,
                autofocus=True,
            )
            send_btn = gr.Button("Send", variant="primary", scale=0, min_width=120)
        demo.load(open_session, outputs=session_id).then(
            watch,
            session_id,
            chatbot,
            show_progress="hidden",
            stream_every=0.05,
            concurrency_id="watch",
            concurrency_limit=8,
        )
        for trigger in (box.submit, send_btn.click):
            trigger(capture, box, [box, pending]).then(
                respond,
                [pending, session_id],
                [chatbot, session_id],
                show_progress="hidden",
                stream_every=0.05,
                concurrency_id="reply",
                concurrency_limit=8,
            ).then(enable_box, outputs=box)
        chatbot.example_select(use_example, None, [box, pending]).then(
            respond,
            [pending, session_id],
            [chatbot, session_id],
            show_progress="hidden",
            stream_every=0.05,
            concurrency_id="reply",
            concurrency_limit=8,
        ).then(enable_box, outputs=box)
    return demo


if __name__ == "__main__":
    telegram.start_polling()
    build_demo().queue(default_concurrency_limit=16).launch(css=CSS, js=JS, theme=gr.themes.Base())
