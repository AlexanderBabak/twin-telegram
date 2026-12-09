import json
import os
import socket
import threading
import time

import requests
import urllib3.util.connection as urllib3_connection
from dotenv import load_dotenv

# Telegram's IPv6 address does not connect from this network. requests tries it
# first and sits on that attempt until the timeout, so each sendMessage was
# delayed by many seconds before the working IPv4 address was used.
urllib3_connection.allowed_gai_family = lambda: socket.AF_INET

load_dotenv(override=True)

_lock = threading.Lock()
_start_lock = threading.Lock()
_message_to_session: dict[int, str] = {}
_early: dict[int, str] = {}
_handler = None
_offset = None
_started = False
_http = requests.Session()


def _credentials():
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    return token, chat_id


def set_reply_handler(handler):
    """Register fn(session_id, text) for replies to a bound bot message."""
    global _handler
    with _lock:
        _handler = handler


def send(text):
    """Post text to the owner. Returns the Telegram message id, or None."""
    token, chat_id = _credentials()
    if not token or not chat_id:
        print("Telegram send skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing", flush=True)
        return None
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        response = _http.post(
            url,
            json={"chat_id": chat_id, "text": text[:4000]},
            timeout=(5, 15),
        )
        response.raise_for_status()
        return response.json()["result"]["message_id"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(f"Telegram send failed: {exc}", flush=True)
        return None


def bind(message_id, session_id):
    """Remember which site session a bot message belongs to."""
    if message_id is None:
        return
    message_id = int(message_id)
    early_text = None
    handler = None
    with _lock:
        _message_to_session[message_id] = session_id
        early_text = _early.pop(message_id, None)
        handler = _handler
    if early_text and handler:
        handler(session_id, early_text)


def _dispatch(session_id, text):
    with _lock:
        handler = _handler
    if handler:
        handler(session_id, text)


def ingest(update):
    """Route one getUpdates result. Replies from other chats are ignored."""
    _, owner = _credentials()
    message = update.get("message") or {}
    chat = message.get("chat") or {}
    if not owner or str(chat.get("id")) != owner:
        return
    reply = message.get("reply_to_message") or {}
    reply_id = reply.get("message_id")
    text = (message.get("text") or "").strip()
    if reply_id is None or not text:
        return
    reply_id = int(reply_id)
    with _lock:
        session_id = _message_to_session.get(reply_id)
        if session_id is None:
            _early[reply_id] = text
            return
    _dispatch(session_id, text)


def _poll():
    global _offset
    token, _ = _credentials()
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    while True:
        # Short poll. A 25s long poll was reset by the network, and the next
        # retry waited another 3s, so a reply could sit unseen for a long time.
        params = {"timeout": 0, "allowed_updates": json.dumps(["message"])}
        if _offset is not None:
            params["offset"] = _offset
        try:
            response = _http.get(url, params=params, timeout=8)
            response.raise_for_status()
            updates = response.json().get("result", [])
            for update in updates:
                _offset = update["update_id"] + 1
                ingest(update)
            if not updates:
                time.sleep(0.25)
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"Telegram poll failed: {exc}", flush=True)
            time.sleep(0.4)


def start_polling():
    """Start the single long-poll thread. A second call does nothing."""
    global _started
    token, chat_id = _credentials()
    with _start_lock:
        if _started:
            return
        if not token or not chat_id:
            print(
                "Telegram polling skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing",
                flush=True,
            )
            return
        _started = True
        threading.Thread(target=_poll, name="telegram-poll", daemon=True).start()
        print("Telegram polling started", flush=True)
