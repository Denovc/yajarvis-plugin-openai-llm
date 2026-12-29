#!/usr/bin/env python3
"""Тест своих адресов STT/TTS: заглушки на 127.0.0.1 принимают запросы, основной ключ
на чужой адрес не уходит."""
import base64
import json
import os
import struct
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN = os.environ.get(
    "OPENAI_LLM_PLUGIN", os.path.join(ROOT, "target/x86_64-unknown-linux-gnu/release/plugin")
)
MAIN_KEY = "sk-main-key-0001"
STT_KEY = "sk-stt-key-0002"
TTS_KEY = "sk-tts-key-0003"
MAIN_URL = "http://127.0.0.1:4000/v1"

seen = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        seen.append((self.path, self.headers.get("Authorization"), body[:200]))
        if self.path.endswith("/audio/transcriptions"):
            out = json.dumps({"text": "тест своего STT"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        elif self.path.endswith("/audio/speech"):
            pcm = b"\x00\x00" * 4000
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        seen.append((self.path, self.headers.get("Authorization"), b""))
        out = json.dumps({"data": [{"id": "my-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def read_exact(p, n):
    buf = b""
    while len(buf) < n:
        c = p.stdout.read(n - len(buf))
        if not c:
            raise EOFError("closed")
        buf += c
    return buf


def read_frame(p):
    n = struct.unpack("<I", read_exact(p, 4))[0]
    return json.loads(read_exact(p, n))


def write_frame(p, obj):
    d = json.dumps(obj, ensure_ascii=False).encode()
    p.stdin.write(struct.pack("<I", len(d)) + d)
    p.stdin.flush()


def main():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/v1"

    workdir = tempfile.mkdtemp(prefix="openai-llm-custom-")
    p = subprocess.Popen([PLUGIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd=workdir)
    write_frame(p, {"method": "init", "params": {"api": 1, "id": "openai-llm",
        "info": {"version": "0.11.9"},
        "settings": {"base_url": MAIN_URL, "api_key": MAIN_KEY}}})
    assert read_frame(p)["result"]["api"] == 1

    def configure(settings):
        write_frame(p, {"method": "configure", "params": settings})
        return read_frame(p)

    # 1) свой адрес STT без своего ключа — основной ключ на чужой адрес не уходит
    configure({"base_url": MAIN_URL, "api_key": MAIN_KEY,
               "stt_base_url": base, "stt_api_key": "", "tts_base_url": base, "tts_api_key": ""})
    write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": base64.b64encode(b"RIFF").decode(), "format": "wav"}})
    r = read_frame(p)
    print("stt without own key:", r)
    assert "error" in r and "отдельный" in r["error"], r
    assert not seen, f"запрос ушёл, хотя ключа нет: {seen}"

    # 2) свой адрес и свой ключ — запрос идёт на заглушку с её ключом
    configure({"base_url": MAIN_URL, "api_key": MAIN_KEY,
               "stt_base_url": base, "stt_api_key": STT_KEY,
               "tts_base_url": base, "tts_api_key": TTS_KEY})
    write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": base64.b64encode(b"RIFFxxxx").decode(), "format": "wav"}})
    r = read_frame(p)
    print("stt with own key:", r)
    assert r["result"]["text"] == "тест своего STT", r
    assert seen[-1][0].endswith("/audio/transcriptions"), seen[-1]
    assert seen[-1][1] == "Bearer " + STT_KEY, seen[-1]

    write_frame(p, {"method": "tts.speak", "params": {"text": "привет"}})
    r = read_frame(p)["result"]
    print("tts with own key: rate", r["rate"], "bytes", len(base64.b64decode(r["audio"])))
    assert seen[-1][0].endswith("/audio/speech"), seen[-1]
    assert seen[-1][1] == "Bearer " + TTS_KEY, seen[-1]

    # 3) пустое поле = «не менять»: свой ключ STT сохраняется, если адрес тот же
    configure({"base_url": base, "api_key": MAIN_KEY,
               "stt_base_url": base, "stt_api_key": "",
               "tts_base_url": "", "tts_api_key": ""})
    write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": base64.b64encode(b"RIFFxxxx").decode(), "format": "wav"}})
    r = read_frame(p)
    print("own key persists:", r)
    assert r["result"]["text"] == "тест своего STT", r
    assert seen[-1][1] == "Bearer " + STT_KEY, "ключ STT не должен подменяться"

    # 4) test-connection проверяет все три роли, ключи в ответ не попадают
    configure({"base_url": base, "api_key": MAIN_KEY,
               "stt_base_url": base, "stt_api_key": STT_KEY,
               "tts_base_url": base, "tts_api_key": TTS_KEY})
    write_frame(p, {"method": "panel.action", "params": {"action": "test-connection", "step": "", "value": ""}})
    r = read_frame(p)
    print("test-connection:", r.get("result") or r)
    msg = r["result"]["message"]
    assert msg.count("STT ") >= 1 and msg.count("TTS ") >= 1 and "LLM " in msg, msg
    assert MAIN_KEY not in msg and STT_KEY not in msg and TTS_KEY not in msg, msg

    # 5) битый адрес STT отклоняется целиком, прежние настройки остаются
    configure({"base_url": MAIN_URL, "api_key": MAIN_KEY,
               "stt_base_url": "ftp://bad", "stt_api_key": STT_KEY,
               "tts_base_url": base, "tts_api_key": TTS_KEY})
    write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": base64.b64encode(b"RIFFxxxx").decode(), "format": "wav"}})
    r = read_frame(p)
    print("after bad stt url (old settings kept):", r)
    assert r["result"]["text"] == "тест своего STT", r

    write_frame(p, {"method": "shutdown", "params": None})
    p.wait(timeout=10)
    srv.shutdown()
    print("OK")


if __name__ == "__main__":
    main()
