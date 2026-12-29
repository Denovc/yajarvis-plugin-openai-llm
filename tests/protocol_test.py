#!/usr/bin/env python3
"""Протокольный тест плагина OpenAI-LLM: чат, STT, TTS, действия, смена настроек."""
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN = os.environ.get(
    "OPENAI_LLM_PLUGIN", os.path.join(ROOT, "target/x86_64-unknown-linux-gnu/release/plugin")
)
BASE = os.environ.get("OPENAI_LLM_BASE_URL", "")
KEY = os.environ.get("OPENAI_LLM_API_KEY", "")
AUDIO = os.environ.get("OPENAI_LLM_TEST_WAV", "")
EXTRA = ("llm_model", "stt_model", "stt_base_url", "stt_api_key", "tts_model", "tts_voice", "tts_base_url", "tts_api_key")


def mask(key):
    return key[:3] + "*" * min(len(key) - 3, 8)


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


def start(settings, cwd):
    p = subprocess.Popen(
        [PLUGIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd
    )
    write_frame(p, {
        "method": "init",
        "params": {"api": 1, "id": "openai-llm", "info": {"version": "0.11.9"}, "settings": settings},
    })
    return p


def main():
    if not BASE or not KEY:
        print("пропуск: задайте OPENAI_LLM_BASE_URL и OPENAI_LLM_API_KEY")
        return
    if not os.path.exists(PLUGIN):
        print("пропуск: нет бинарника", PLUGIN)
        return

    settings = {"base_url": BASE, "api_key": KEY}
    for k in EXTRA:
        v = os.environ.get("OPENAI_LLM_" + k.upper(), "")
        if v:
            settings[k] = v
    workdir = tempfile.mkdtemp(prefix="openai-llm-test-")
    p = start(settings, workdir)
    init = read_frame(p)
    print("init:", init)
    assert init["result"]["api"] == 1

    # живая страница: под полем ключа маска, полного ключа нет
    write_frame(p, {"method": "panel.page.render", "params": {"values": {}}})
    page = read_frame(p)
    hint = page["result"]["fields"]["api_key"]["hint"]
    print("page hint:", hint)
    assert KEY not in hint and mask(KEY) in hint, hint

    write_frame(p, {"method": "llm.chat", "params": {"messages": [{"role": "user", "content": "Скажи ровно одно слово: ок"}]}})
    r = read_frame(p)
    print("chat:", str(r)[:200])
    assert r.get("result"), r

    if AUDIO and os.path.exists(AUDIO):
        audio_b64 = base64.b64encode(open(AUDIO, "rb").read()).decode()
        write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": audio_b64, "format": "wav", "rate": 16000, "language": "ru"}})
        r = read_frame(p)
        print("stt:", json.dumps(r, ensure_ascii=False)[:300])
        assert r.get("result", {}).get("text"), r
    else:
        print("stt: пропуск (нет OPENAI_LLM_TEST_WAV)")

    write_frame(p, {"method": "tts.voices", "params": None})
    r = read_frame(p)
    print("voices:", len(r.get("result") or []))
    assert len(r["result"]) == 6

    write_frame(p, {"method": "tts.speak", "params": {"text": "Проверка озвучки. Всё работает."}})
    r = read_frame(p)
    if "result" not in r:
        print("tts error frame:", r)
        raise SystemExit(1)
    res = r["result"]
    pcm = base64.b64decode(res["audio"])
    print("tts: rate", res["rate"], "pcm bytes", len(pcm))
    assert res["rate"] == 24000 and len(pcm) > 8000 and len(pcm) % 2 == 0

    write_frame(p, {"method": "panel.action", "params": {"action": "test-connection", "step": "", "value": ""}})
    msg = read_frame(p)["result"]["message"]
    print("test-connection:", msg)
    assert "Ключ " in msg and "*" in msg and KEY not in msg, msg
    shown = msg.split(":")[0].split()[1]
    assert shown == mask(KEY), shown

    write_frame(p, {"method": "panel.action", "params": {"action": "show-key", "step": "", "value": ""}})
    r = read_frame(p)
    print("show-key:", r["result"]["message"])
    assert KEY not in r["result"]["message"]

    write_frame(p, {"method": "stt.transcribe", "params": {"audio_b64": "!!!bad"}})
    r = read_frame(p)
    assert "error" in r, r

    def configure_and_key(settings):
        write_frame(p, {"method": "configure", "params": settings})
        read_frame(p)
        write_frame(p, {"method": "panel.action", "params": {"action": "show-key", "step": "", "value": ""}})
        return read_frame(p)["result"]["message"]

    # Та же адрес — ключ остаётся.
    msg = configure_and_key(settings)
    print("key kept same origin:", msg)
    assert msg == "Ключ: " + mask(KEY), msg

    # Сменился адрес, ключ пустой — ключ очищается.
    msg = configure_and_key({"base_url": "http://127.0.0.2:4000/v1", "api_key": ""})
    print("key after origin change:", repr(msg))
    assert msg == "Ключ: ", msg

    # Битый адрес — настройки не меняются.
    msg = configure_and_key({"base_url": "ftp://bad", "api_key": KEY})
    print("key after bad url:", repr(msg))
    assert msg == "Ключ: ", msg

    # Старый ключ, присланный ядром на новый адрес, не принимается.
    msg = configure_and_key({"base_url": BASE + "/", "api_key": "  " + KEY + "  "})
    print("old key echo rejected:", repr(msg))
    assert msg == "Ключ: ", msg

    # Перезапуск на том же адресе: отвергнутый ключ из настроек снова не принимается.
    p_stale = start({"base_url": BASE, "api_key": KEY}, workdir)
    read_frame(p_stale)
    write_frame(p_stale, {"method": "panel.action", "params": {"action": "show-key", "step": "", "value": ""}})
    msg = read_frame(p_stale)["result"]["message"]
    print("stale key after restart:", repr(msg))
    assert msg == "Ключ: ", msg
    write_frame(p_stale, {"method": "shutdown", "params": None})
    p_stale.wait(timeout=10)

    # Новый ключ с пробелами по краям — принимается и обрезается.
    fresh = "sk-test-0123456789abcdef"
    msg = configure_and_key({"base_url": BASE, "api_key": "  " + fresh + "  "})
    print("fresh key applied:", msg)
    assert msg == "Ключ: " + mask(fresh), msg

    write_frame(p, {"method": "shutdown", "params": None})
    p.wait(timeout=10)

    # Перезапуск: ядро присылает старый ключ и новый адрес — ключ не принимается.
    p2 = start({"base_url": "http://127.0.0.77:4000/v1", "api_key": fresh}, workdir)
    print("restart init:", read_frame(p2))
    write_frame(p2, {"method": "panel.action", "params": {"action": "show-key", "step": "", "value": ""}})
    msg = read_frame(p2)["result"]["message"]
    print("restart key with old key + new url:", repr(msg))
    assert msg == "Ключ: ", msg
    write_frame(p2, {"method": "llm.chat", "params": {"messages": [{"role": "user", "content": "ок"}]}})
    r = read_frame(p2)
    assert "error" in r, r
    write_frame(p2, {"method": "shutdown", "params": None})
    p2.wait(timeout=10)
    print("OK")


if __name__ == "__main__":
    main()
