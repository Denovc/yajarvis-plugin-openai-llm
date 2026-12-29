//! Плагин для YaJarvis: чат, распознавание речи и озвучка через OpenAI-совместимый сервер.
//!
//! Процесс общается с ядром по stdin/stdout кадрами u32 LE + JSON (jarvis-plugin-sdk::process).
//! Методы: init, configure, llm.chat, stt.transcribe, tts.speak, tts.voices, panel.action,
//! panel.page.render, shutdown.

use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use std::sync::Mutex;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:4000/v1";
const DEFAULT_LLM_MODEL: &str = "gpt-4o-mini";
const DEFAULT_STT_MODEL: &str = "whisper-1";
const DEFAULT_TTS_MODEL: &str = "tts-1";
const DEFAULT_TTS_VOICE: &str = "alloy";
/// Серверы отдают pcm в 24 кГц, эту частоту и сообщаем ядру.
const PCM_RATE: u32 = 24000;

// Ядро ждёт ответа не дольше: llm.chat 30 с, stt.transcribe 45 с, tts.speak 60 с, panel.action 21 с.
const LLM_TIMEOUT: Duration = Duration::from_secs(27);
const STT_TIMEOUT: Duration = Duration::from_secs(41);
const TTS_TIMEOUT: Duration = Duration::from_secs(55);
const MAX_RESPONSE: usize = 12 * 1024 * 1024;
const MAX_AUDIO: usize = 24 * 1024 * 1024;
const MAX_TEXT: usize = 8000;
const MAX_REPLY_BYTES: usize = 32 * 1024;
const MAX_ARGS_BYTES: usize = 32 * 1024;
const MAX_TOOL_CALLS: usize = 16;
const MAX_HEADER: usize = 64 * 1024;

const VOICES: &[(&str, &str)] = &[
    ("alloy", "ровный, нейтральный"),
    ("echo", "мягкий мужской"),
    ("fable", "выразительный"),
    ("onyx", "низкий мужской"),
    ("nova", "тёплый женский"),
    ("shimmer", "светлый женский"),
];

/// Первые 3 символа ключа и звёздочки вместо остального.
fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= 3 {
        return "***".to_string();
    }
    let head: String = chars[..3].iter().collect();
    format!("{head}{}", "*".repeat((chars.len() - 3).min(8)))
}

fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

// Что уходит наружу (статус, ошибки): ключи заменяем маской, управляющие символы
// убираем, длину ограничиваем.
fn sanitize_keys_max(s: &str, keys: &[&str], max: usize) -> String {
    let mut out = s.to_string();
    for key in keys {
        if key.len() >= 3 && out.contains(key) {
            out = out.replace(key, &mask_key(key));
        }
    }
    clip(&clean(&out), max)
}

fn sanitize_keys(s: &str, keys: &[&str]) -> String {
    sanitize_keys_max(s, keys, 200)
}

fn sanitize(s: &str, key: &str) -> String {
    sanitize_keys(s, &[key])
}

fn ok_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 200
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-' | b':'))
}

fn ok_language(s: &str) -> bool {
    s.is_empty()
        || s.eq_ignore_ascii_case("auto")
        || (s.len() == 2 && s.bytes().all(|b| b.is_ascii_lowercase()))
}

#[derive(Clone)]
struct Config {
    base_url: String,
    api_key: String,
    /// Свой адрес и ключ для STT (пусто — общий адрес и ключ).
    stt_base_url: String,
    stt_api_key: String,
    /// Свой адрес и ключ для TTS.
    tts_base_url: String,
    tts_api_key: String,
    llm_model: String,
    stt_model: String,
    tts_model: String,
    tts_voice: String,
    language: String,
    max_tokens: Option<u64>,
    /// Добавлять в запрос {"type":"web_search"} — поиск делает сервер.
    web_search: bool,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &origin(&self.base_url))
            .field("api_key", &mask_key(&self.api_key))
            .field("stt_base_url", &origin(&self.stt_base_url))
            .field("stt_api_key", &mask_key(&self.stt_api_key))
            .field("tts_base_url", &origin(&self.tts_base_url))
            .field("tts_api_key", &mask_key(&self.tts_api_key))
            .field("llm_model", &self.llm_model)
            .field("stt_model", &self.stt_model)
            .field("tts_model", &self.tts_model)
            .field("tts_voice", &self.tts_voice)
            .field("language", &self.language)
            .field("max_tokens", &self.max_tokens)
            .field("web_search", &self.web_search)
            .finish()
    }
}

impl Config {
    fn from_settings(s: &Map<String, Value>) -> Self {
        let text = |key: &str| {
            s.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("")
                .to_string()
        };
        let pick = |key: &str, fallback: &str| {
            let v = text(key);
            if v.is_empty() { fallback.to_string() } else { v }
        };
        let mut base_url = text("base_url");
        if base_url.is_empty() {
            base_url = DEFAULT_BASE_URL.into();
        }
        let base_url = base_url.trim_end_matches('/').to_string();
        let max_tokens = s
            .get("max_tokens")
            .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|x| x.trim().parse().ok())))
            .filter(|n| *n > 0);
        Config {
            base_url,
            api_key: text("api_key").trim().to_string(),
            stt_base_url: text("stt_base_url").trim_end_matches('/').to_string(),
            stt_api_key: text("stt_api_key").trim().to_string(),
            tts_base_url: text("tts_base_url").trim_end_matches('/').to_string(),
            tts_api_key: text("tts_api_key").trim().to_string(),
            llm_model: pick("llm_model", DEFAULT_LLM_MODEL),
            stt_model: pick("stt_model", DEFAULT_STT_MODEL),
            tts_model: pick("tts_model", DEFAULT_TTS_MODEL),
            tts_voice: pick("tts_voice", DEFAULT_TTS_VOICE),
            language: text("language").to_ascii_lowercase(),
            max_tokens,
            web_search: s.get("web_search").is_some_and(|v| match v {
                Value::Bool(b) => *b,
                Value::String(t) => matches!(t.trim().to_lowercase().as_str(), "true" | "1" | "on" | "да"),
                Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
                _ => false,
            }),
        }
    }
}

struct Litellm {
    config: Mutex<Config>,
}

/// Привязка ключа к адресу сервера, файл в каталоге данных плагина.
/// Ядро хранит ключи и после перезапуска снова присылает их вместе с (возможно) новым
/// адресом, поэтому плагин сам следит, чтобы старый ключ не ушёл на чужой сервер.
const BINDING_FILE: &str = "key_origin";

fn fingerprint(key: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// origin — адрес, к которому привязан ключ; fp — отпечаток принятого ключа;
/// stale — отпечаток уже отвергнутого здесь ключа, чтобы ядро не прислало его снова.
#[derive(Clone, Default)]
struct KeyBinding {
    origin: String,
    fp: String,
    stale: String,
}

impl KeyBinding {
    fn is_empty(&self) -> bool {
        self.origin.is_empty()
    }
    fn line(&self, role: &str) -> String {
        format!(
            "{role}\t{}\t{}\t{}",
            if self.origin.is_empty() { "-" } else { &self.origin },
            if self.fp.is_empty() { "-" } else { &self.fp },
            if self.stale.is_empty() { "-" } else { &self.stale }
        )
    }
}

#[derive(Default)]
struct Bindings {
    main: KeyBinding,
    stt: KeyBinding,
    tts: KeyBinding,
}

fn parse_line(line: &str) -> Option<(&str, KeyBinding)> {
    let mut parts = line.split('\t');
    let role = parts.next()?;
    let origin = parts.next()?;
    let fp = parts.next().unwrap_or("-");
    let stale = parts.next().unwrap_or("-");
    let dash = |v: &str| if v == "-" { String::new() } else { v.to_string() };
    Some((role, KeyBinding { origin: dash(origin), fp: dash(fp), stale: dash(stale) }))
}

// Любая ошибка чтения — не «первый запуск»: возвращаем Err, чтобы не принять ключ вслепую.
fn load_bindings() -> Result<Bindings, String> {
    let mut out = Bindings::default();
    let text = match std::fs::read_to_string(BINDING_FILE) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(format!("файл привязки ключей недоступен: {e}")),
    };
    if !text.contains('\t') && text.trim().is_empty() {
        return Ok(out);
    }
    for line in text.lines() {
        if let Some((role, binding)) = parse_line(line) {
            match role {
                "main" => out.main = binding,
                "stt" => out.stt = binding,
                "tts" => out.tts = binding,
                _ => {}
            }
            continue;
        }
        // Старый формат (2.0.x): одна строка «origin stale» для основного ключа.
        let mut parts = line.split_whitespace();
        if let Some(origin) = parts.next() {
            let dash = |v: Option<&str>| match v {
                Some("-") | None => String::new(),
                Some(v) => v.to_string(),
            };
            if origin != "-" && out.main.is_empty() {
                out.main = KeyBinding {
                    origin: origin.to_string(),
                    fp: String::new(),
                    stale: dash(parts.next()),
                };
            }
        }
    }
    Ok(out)
}

// Пишем через временный файл: при сбое старая привязка остаётся.
fn save_bindings(b: &Bindings) -> bool {
    let text = format!("{}\n{}\n{}\n", b.main.line("main"), b.stt.line("stt"), b.tts.line("tts"));
    let tmp = format!("{BINDING_FILE}.tmp");
    if std::fs::write(&tmp, &text).is_err() {
        return false;
    }
    std::fs::rename(&tmp, BINDING_FILE).is_ok()
}

fn origin(url: &str) -> &str {
    match url.find("://") {
        Some(i) => {
            let rest = &url[i + 3..];
            match rest.find('/') {
                Some(j) => &url[..i + 3 + j],
                None => url,
            }
        }
        None => url,
    }
}

fn norm_origin(url: &str) -> String {
    match parse_url(url) {
        Ok(u) => {
            let host = match u.host.parse::<std::net::Ipv6Addr>() {
                Ok(v6) => format!("[{}]", v6),
                Err(_) => u.host.to_ascii_lowercase(),
            };
            if u.port == 80 {
                format!("http://{host}")
            } else {
                format!("http://{host}:{}", u.port)
            }
        }
        Err(_) => String::new(),
    }
}

// Сравнение адресов по origin: схема, хост без учёта регистра, порт по умолчанию 80.
fn same_origin(a: &str, b: &str) -> bool {
    match (parse_url(a), parse_url(b)) {
        (Ok(_), Ok(_)) => norm_origin(a) == norm_origin(b),
        _ => false,
    }
}

/// Адрес и ключ для STT или TTS. Свой ключ берётся, только если задан свой адрес;
/// без него основной ключ уходит лишь на тот же origin, что и основной сервер.
fn pick_endpoint(
    main_url: &str,
    main_key: &str,
    own_url: &str,
    own_key: &str,
    label: &str,
) -> Result<(String, String), String> {
    if own_url.is_empty() {
        if main_key.is_empty() {
            return Err("Укажите API-ключ в настройках плагина".into());
        }
        return Ok((main_url.to_string(), main_key.to_string()));
    }
    if !own_key.is_empty() {
        return Ok((own_url.to_string(), own_key.to_string()));
    }
    if same_origin(own_url, main_url) {
        if main_key.is_empty() {
            return Err("Укажите API-ключ в настройках плагина".into());
        }
        return Ok((own_url.to_string(), main_key.to_string()));
    }
    Err(format!(
        "Для {label} указан отдельный адрес — введите отдельный API-ключ {label} в настройках плагина"
    ))
}

impl Litellm {
    fn set(&self, settings: &Map<String, Value>) {
        let next = Config::from_settings(settings);
        let raw_main = settings.get("api_key").and_then(Value::as_str).unwrap_or("").trim();
        if let Err(e) = parse_url(&next.base_url) {
            eprintln!("[openai-llm] адрес сервера отклонён: {e}");
            return;
        }
        if !ok_name(&next.llm_model) || !ok_name(&next.stt_model) || !ok_name(&next.tts_model) {
            eprintln!("[openai-llm] названия моделей отклонены: недопустимые символы");
            return;
        }
        if !ok_name(&next.tts_voice) {
            eprintln!("[openai-llm] голос озвучки отклонён: недопустимые символы");
            return;
        }
        if !ok_language(&next.language) {
            eprintln!("[openai-llm] язык распознавания отклонён: нужен код из двух букв или auto");
            return;
        }
        for (name, url) in [("STT", &next.stt_base_url), ("TTS", &next.tts_base_url)] {
            if !url.is_empty() {
                if let Err(e) = parse_url(url) {
                    eprintln!("[openai-llm] адрес {name} отклонён: {e}");
                    return;
                }
            }
        }
        for (name, key) in [("STT", &next.stt_api_key), ("TTS", &next.tts_api_key)] {
            if !key.is_empty() {
                if let Err(e) = check_key(key) {
                    eprintln!("[openai-llm] отдельный API-ключ {name} отклонён: {e}");
                    return;
                }
            }
        }
        if check_key(raw_main).is_err() && !raw_main.is_empty() {
            eprintln!("[openai-llm] новый API-ключ отклонён: недопустимые символы");
            return;
        }

        let mut b = match load_bindings() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[openai-llm] настройки не применены: {e}");
                return;
            }
        };
        let o_main = norm_origin(&next.base_url);
        let o_stt = if next.stt_base_url.is_empty() { o_main.clone() } else { norm_origin(&next.stt_base_url) };
        let o_tts = if next.tts_base_url.is_empty() { o_main.clone() } else { norm_origin(&next.tts_base_url) };

        let mut cfg = self.config.lock().unwrap();

        // Ядро присылает сохранённые ключи и после смены адреса. Ключ от старого адреса
        // не отдаём новому ни в configure, ни после перезапуска. Возвращает (ключ, привязка).
        let resolve = |cand: &str, origin: &str, old: &KeyBinding, label: &str, current: &str| -> (String, KeyBinding) {
            if cand.is_empty() {
                if !old.is_empty() && old.origin != origin {
                    let stale = if old.fp.is_empty() { old.stale.clone() } else { old.fp.clone() };
                    eprintln!("[openai-llm] адрес {label} сменился — прежний ключ очищен, введите ключ заново");
                    return (String::new(), KeyBinding { origin: origin.to_string(), fp: String::new(), stale });
                }
                return (current.to_string(), old.clone());
            }
            let fp = fingerprint(cand);
            if !old.is_empty() && old.origin != origin && (old.fp == fp || old.stale == fp) {
                eprintln!("[openai-llm] ключ {label} от прежнего адреса не отправлен на новый адрес");
                return (String::new(), KeyBinding { origin: origin.to_string(), fp: String::new(), stale: fp });
            }
            if old.origin == origin && old.stale == fp {
                eprintln!("[openai-llm] ключ {label} уже отвергли на этом адресе — введите другой");
                return (String::new(), KeyBinding { origin: origin.to_string(), fp: String::new(), stale: fp });
            }
            (cand.to_string(), KeyBinding { origin: origin.to_string(), fp, stale: String::new() })
        };

        let (main_key, bm) = resolve(raw_main, &o_main, &b.main, "сервера", &cfg.api_key);
        // Отдельный ключ действует, только когда задан свой адрес. Привязку при этом
        // не стираем, иначе старый ключ из настроек привяжется к следующему адресу.
        let (stt_key, bs) = if next.stt_base_url.is_empty() {
            (String::new(), b.stt.clone())
        } else {
            resolve(&next.stt_api_key, &o_stt, &b.stt, "STT", &cfg.stt_api_key)
        };
        let (tts_key, bt) = if next.tts_base_url.is_empty() {
            (String::new(), b.tts.clone())
        } else {
            resolve(&next.tts_api_key, &o_tts, &b.tts, "TTS", &cfg.tts_api_key)
        };
        b.main = bm;
        b.stt = bs;
        b.tts = bt;
        if !save_bindings(&b) {
            eprintln!("[openai-llm] не удалось сохранить привязку ключей — настройки не применены");
            return;
        }
        *cfg = Config { api_key: main_key, stt_api_key: stt_key, tts_api_key: tts_key, ..next };
    }

    fn status(&self) -> String {
        let (text, keys) = {
            let cfg = self.config.lock().unwrap();
            let host_of = |url: &str| origin(url).split("://").nth(1).unwrap_or("").to_string();
            let has_any = !cfg.api_key.is_empty() || !cfg.stt_api_key.is_empty() || !cfg.tts_api_key.is_empty();
            if !has_any {
                return "Укажите API-ключ в настройках плагина".into();
            }
            let mut t = format!(
                "Ключ {}: LLM {}; STT {}; TTS {} · {}",
                if cfg.api_key.is_empty() { "нет".to_string() } else { mask_key(&cfg.api_key) },
                clean(&cfg.llm_model),
                clean(&cfg.stt_model),
                clean(&cfg.tts_model),
                clean(&host_of(&cfg.base_url))
            );
            if !cfg.stt_api_key.is_empty() || !cfg.stt_base_url.is_empty() {
                t.push_str(&format!("; STT свой адрес {}", clean(&host_of(&cfg.stt_base_url))));
            }
            if !cfg.tts_api_key.is_empty() || !cfg.tts_base_url.is_empty() {
                t.push_str(&format!("; TTS свой адрес {}", clean(&host_of(&cfg.tts_base_url))));
            }
            (t, [cfg.api_key.clone(), cfg.stt_api_key.clone(), cfg.tts_api_key.clone()])
        };
        let ks: Vec<&str> = keys.iter().map(|k| k.as_str()).filter(|k| !k.is_empty()).collect();
        sanitize_keys(&text, &ks)
    }

    async fn chat(&self, input: &Value) -> Result<Value, String> {
        let cfg = self.config.lock().unwrap().clone();
        if cfg.api_key.is_empty() {
            return Err("Укажите API-ключ в настройках плагина".into());
        }
        let messages = input
            .get("messages")
            .and_then(Value::as_array)
            .ok_or("Плагин получил запрос без сообщений")?;
        let model = match input.get("model").and_then(Value::as_str).map(str::trim) {
            Some(m) if !m.is_empty() => m.to_string(),
            _ => cfg.llm_model.clone(),
        };
        let mut payload = json!({ "model": model, "messages": messages, "stream": false });
        if let Some(tools) = input.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty()) {
            payload["tools"] = json!(tools);
            payload["tool_choice"] = json!("auto");
        }
        // Поиск делает сервер, ядро флаг web_search плагину не передаёт.
        if cfg.web_search {
            match payload.get_mut("tools").and_then(Value::as_array_mut) {
                Some(tools) => tools.push(json!({ "type": "web_search" })),
                None => payload["tools"] = json!([{ "type": "web_search" }]),
            }
            payload["tool_choice"] = json!("auto");
        }
        if let Some(n) = cfg.max_tokens {
            payload["max_tokens"] = json!(n);
        }
        let body = serde_json::to_vec(&payload).map_err(|e| format!("Не удалось собрать запрос: {e}"))?;
        let url = format!("{}/chat/completions", cfg.base_url);
        let (status, _headers, raw) =
            self.request("POST", &url, &cfg.api_key, "application/json", Some(body), LLM_TIMEOUT).await?;
        if !(200..300).contains(&status) {
            return Err(format!("Сервер ответил HTTP {status}{}", error_note(&raw, &cfg.api_key)));
        }
        let reply: Value = serde_json::from_slice(&raw).map_err(|_| "Сервер вернул не JSON".to_string())?;
        parse_completion(&reply, &cfg.api_key)
    }

    async fn transcribe(&self, req: &Value) -> Result<Value, String> {
        let cfg = self.config.lock().unwrap().clone();
        let (stt_url, stt_key) = pick_endpoint(
            &cfg.base_url,
            &cfg.api_key,
            &cfg.stt_base_url,
            &cfg.stt_api_key,
            "STT",
        )?;
        let audio_b64 = req
            .get("audio_b64")
            .and_then(Value::as_str)
            .ok_or("Плагин получил запрос без аудио")?;
        if audio_b64.len() > MAX_AUDIO {
            return Err("Аудио слишком большое для распознавания".into());
        }
        let raw_format = req
            .get("format")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("wav")
            .to_ascii_lowercase();
        let (format, mime) = match raw_format.as_str() {
            "wav" => ("wav", "audio/wav"),
            "mp3" => ("mp3", "audio/mpeg"),
            "ogg" | "opus" => ("ogg", "audio/ogg"),
            "m4a" => ("m4a", "audio/mp4"),
            "webm" => ("webm", "audio/webm"),
            _ => return Err("Неизвестный формат аудио".into()),
        };
        let model = req
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cfg.stt_model.clone());
        let language = req
            .get("language")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cfg.language.clone());
        let language = if language.eq_ignore_ascii_case("auto") { String::new() } else { language };
        if !language.is_empty() && !ok_language(&language) {
            return Err("Некорректный код языка распознавания".into());
        }
        let mut fields: Vec<(String, String)> =
            vec![("model".into(), model), ("response_format".into(), "json".into())];
        if !language.is_empty() && language != "auto" {
            fields.push(("language".into(), language));
        }
        // base64 и multipart собираем в отдельном потоке, чтобы не блокировать приём запросов.
        let audio_src = audio_b64.to_string();
        let body = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
            let audio = base64_decode(&audio_src).map_err(str::to_string)?;
            if audio.is_empty() {
                return Err("Пустое аудио".into());
            }
            if audio.len() > MAX_AUDIO {
                return Err("Аудио слишком большое для распознавания".into());
            }
            let refs: Vec<(&str, String)> = fields.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            Ok(multipart(&refs, "file", &format!("audio.{format}"), mime, &audio))
        })
        .await
        .map_err(|_| "Не удалось подготовить аудио".to_string())??;
        let url = format!("{}/audio/transcriptions", stt_url);
        let (status, _headers, raw) = self
            .request("POST", &url, &stt_key, &format!("multipart/form-data; boundary={BOUNDARY}"), Some(body), STT_TIMEOUT)
            .await?;
        if !(200..300).contains(&status) {
            return Err(format!("Сервер ответил HTTP {status}{}", error_note(&raw, &stt_key)));
        }
        let data: Value = serde_json::from_slice(&raw).map_err(|_| "Сервер вернул не JSON".to_string())?;
        if let Some(error) = data.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| error.as_str())
                .unwrap_or("ошибка");
            return Err(format!("Сервер: {}", sanitize(message, &stt_key)));
        }
        let text = match data.get("text") {
            Some(Value::String(s)) => s.trim().to_string(),
            _ => match data {
                Value::String(s) => s.trim().to_string(),
                _ => return Err("Сервер вернул ответ без text".into()),
            },
        };
        Ok(json!({ "text": text }))
    }

    async fn speak(&self, req: &Value) -> Result<Value, String> {
        let cfg = self.config.lock().unwrap().clone();
        let (tts_url, tts_key) = pick_endpoint(
            &cfg.base_url,
            &cfg.api_key,
            &cfg.tts_base_url,
            &cfg.tts_api_key,
            "TTS",
        )?;
        let text = req.get("text").and_then(Value::as_str).map(str::trim).unwrap_or("");
        if text.is_empty() {
            return Err("Плагин получил запрос без текста".into());
        }
        if text.len() > MAX_TEXT {
            return Err("Текст для озвучки слишком длинный".into());
        }
        let model = req
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cfg.tts_model.clone());
        let voice = req
            .get("voice")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cfg.tts_voice.clone());
        let payload = json!({
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
        });
        let body = serde_json::to_vec(&payload).map_err(|e| format!("Не удалось собрать запрос: {e}"))?;
        let url = format!("{}/audio/speech", tts_url);
        let (status, headers, raw) =
            self.request("POST", &url, &tts_key, "application/json", Some(body), TTS_TIMEOUT).await?;
        if !(200..300).contains(&status) {
            return Err(format!("Сервер ответил HTTP {status}{}", error_note(&raw, &tts_key)));
        }
        let ct_raw = header(&headers, "content-type").unwrap_or("");
        let ct = ct_raw.to_ascii_lowercase();
        if !(ct.starts_with("audio/") || ct.starts_with("application/octet-stream")) {
            return Err(format!("Сервер вернул не аудио ({})", sanitize(ct_raw, &tts_key)));
        }
        if raw.is_empty() {
            return Err("Сервер вернул пустое аудио".into());
        }
        if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
            return Err("Сервер вернул WAV-контейнер вместо чистого PCM".into());
        }
        if raw.len() % 2 != 0 {
            return Err("Сервер вернул PCM нечётной длины".into());
        }
        Ok(json!({ "audio": base64_encode(&raw), "rate": PCM_RATE }))
    }

    async fn check(&self) -> Result<Value, String> {
        let cfg = self.config.lock().unwrap().clone();
        // Три проверки параллельно, с запасом до 21 с — столько ядро ждёт panel.action.
        let all = tokio::time::timeout(Duration::from_secs(18), async {
            let main = self.models(&cfg.base_url, &cfg.api_key);
            let stt = async {
                if cfg.stt_base_url.is_empty() && cfg.stt_api_key.is_empty() {
                    return None;
                }
                match pick_endpoint(&cfg.base_url, &cfg.api_key, &cfg.stt_base_url, &cfg.stt_api_key, "STT") {
                    Ok((u, k)) => Some(self.models(&u, &k).await),
                    Err(e) => Some(Err(e)),
                }
            };
            let tts = async {
                if cfg.tts_base_url.is_empty() && cfg.tts_api_key.is_empty() {
                    return None;
                }
                match pick_endpoint(&cfg.base_url, &cfg.api_key, &cfg.tts_base_url, &cfg.tts_api_key, "TTS") {
                    Ok((u, k)) => Some(self.models(&u, &k).await),
                    Err(e) => Some(Err(e)),
                }
            };
            let (main, stt, tts) = tokio::join!(main, stt, tts);
            (main, stt, tts)
        })
        .await
        .map_err(|_| "Проверка связи не уложилась в 18 с".to_string())?;

        let (main, stt, tts) = all;
        let all_keys: Vec<&str> = [cfg.api_key.as_str(), cfg.stt_api_key.as_str(), cfg.tts_api_key.as_str()]
            .into_iter()
            .filter(|k| !k.is_empty())
            .collect();
        let mut parts: Vec<String> = Vec::new();
        let mut push = |label: &str, model: &str, res: Result<Vec<String>, String>, own: bool, host: &str| {
            let mark = |ids: &[String]| if ids.iter().any(|id| id == model) { "да" } else { "НЕТ" };
            let text = match res {
                Ok(ids) => format!("{label} {} — {} (моделей {})", clean(model), mark(&ids), ids.len()),
                Err(e) => format!("{label} {} — ошибка: {}", clean(model), sanitize_keys(&e, &all_keys)),
            };
            let where_ = if own { format!(" @ {host}") } else { String::new() };
            parts.push(format!("{text}{where_}"));
        };
        let host_of = |u: &str| origin(u).split("://").nth(1).unwrap_or("").to_string();
        let main_res = main;
        let stt = stt.unwrap_or_else(|| main_res.clone());
        let tts = tts.unwrap_or_else(|| main_res.clone());
        push("LLM", &cfg.llm_model, main_res, false, "");
        push("STT", &cfg.stt_model, stt, !cfg.stt_base_url.is_empty(), &host_of(&cfg.stt_base_url));
        push("TTS", &cfg.tts_model, tts, !cfg.tts_base_url.is_empty(), &host_of(&cfg.tts_base_url));
        let head = if cfg.api_key.is_empty() {
            "Основного ключа нет".to_string()
        } else {
            format!("Ключ {}", mask_key(&cfg.api_key))
        };
        Ok(json!({ "message": sanitize_keys_max(&format!("{head}: {}", parts.join("; ")), &all_keys, 600) }))
    }

    /// GET /models — список моделей сервера, для проверки связи.
    async fn models(&self, base: &str, key: &str) -> Result<Vec<String>, String> {
        if key.is_empty() {
            return Err("не задан API-ключ".into());
        }
        let url = format!("{base}/models");
        let (status, _h, raw) = self.request("GET", &url, key, "application/json", None, Duration::from_secs(12)).await?;
        if status != 200 {
            return Err(format!("HTTP {status}{}", error_note(&raw, key)));
        }
        let data: Value = serde_json::from_slice(&raw).map_err(|_| "ответ не JSON".to_string())?;
        let list = data
            .get("data")
            .and_then(Value::as_array)
            .ok_or("нет поля data в списке моделей")?;
        Ok(list.iter().filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string)).collect())
    }

    async fn request(
        &self,
        method: &str,
        url: &str,
        key: &str,
        content_type: &str,
        body: Option<Vec<u8>>,
        timeout: Duration,
    ) -> Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
        let key = key.to_string();
        let parsed = parse_url(url)?;
        check_key(&key)?;
        let host_header = if parsed.port == 80 {
            parsed.header_host.clone()
        } else {
            format!("{}:{}", parsed.header_host, parsed.port)
        };
        let mut head = String::new();
        head.push_str(method);
        head.push(' ');
        head.push_str(&parsed.path);
        head.push_str(" HTTP/1.1\r\nHost: ");
        head.push_str(&host_header);
        head.push_str("\r\nAuthorization: Bearer ");
        head.push_str(&key);
        let accept = if parsed.path.ends_with("/audio/speech") {
            "audio/*, */*"
        } else if method == "GET" || content_type.starts_with("application/json") {
            "application/json"
        } else {
            "*/*"
        };
        head.push_str("\r\nAccept: ");
        head.push_str(accept);
        head.push_str("\r\nUser-Agent: yajarvis-openai-llm\r\nConnection: close\r\n");
        if let Some(b) = &body {
            head.push_str("Content-Type: ");
            head.push_str(content_type);
            head.push_str("\r\nContent-Length: ");
            head.push_str(&b.len().to_string());
            head.push_str("\r\n\r\n");
        } else {
            head.push_str("\r\n");
        }
        let work = async {
            let mut stream = TcpStream::connect((parsed.host.as_str(), parsed.port))
                .await
                .map_err(|e| format!("Нет связи с сервером ({}:{}): {e}", parsed.host, parsed.port))?;
            let _ = stream.set_nodelay(true);
            stream
                .write_all(head.as_bytes())
                .await
                .map_err(|e| format!("Не удалось отправить запрос: {e}"))?;
            if let Some(b) = &body {
                stream
                    .write_all(b)
                    .await
                    .map_err(|e| format!("Не удалось отправить запрос: {e}"))?;
            }
            read_response(&mut stream).await
        };
        tokio::time::timeout(timeout, work)
            .await
            .map_err(|_| "Сервер не ответил вовремя".to_string())?
    }
}

/// Выдержка из JSON-ошибки сервера без ключа и сырого тела.
fn error_note(body: &[u8], key: &str) -> String {
    let Ok(value) = serde_json::from_slice::<Value>(body) else { return String::new() };
    let message = value
        .get("error")
        .and_then(|e| e.get("message").and_then(Value::as_str).or_else(|| e.as_str()))
        .or_else(|| value.get("detail").and_then(Value::as_str));
    match message {
        Some(m) => format!(": {}", sanitize(m, key)),
        None => String::new(),
    }
}

impl Litellm {
    /// Живая страница: под полем ключа показываем маску, если ключ уже задан.
    fn page(&self) -> Value {
        let cfg = self.config.lock().unwrap();
        let mut fields = Map::new();
        for (key, key_value) in [
            ("api_key", &cfg.api_key),
            ("stt_api_key", &cfg.stt_api_key),
            ("tts_api_key", &cfg.tts_api_key),
        ] {
            if key_value.is_empty() {
                continue;
            }
            fields.insert(
                key.to_string(),
                json!({ "hint": format!("Ключ: {} — оставьте поле пустым, чтобы не менять.", mask_key(key_value)) }),
            );
        }
        json!({ "fields": fields })
    }

}

impl Plugin for Litellm {
    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_string();
        Box::pin(async move {
            match method.as_str() {
                "llm.chat" => self.chat(&params).await,
                "stt.transcribe" => self.transcribe(&params).await,
                "tts.speak" => self.speak(&params).await,
                "tts.voices" => Ok(json!(VOICES
                    .iter()
                    .map(|(id, note)| json!({ "id": id, "name": *id, "note": note }))
                    .collect::<Vec<_>>())),
                "panel.action" => match params.get("action").and_then(Value::as_str) {
                    Some("test-connection") => self.check().await,
                    Some("show-key") => Ok(json!({
                        "message": format!("Ключ: {}", mask_key(&self.config.lock().unwrap().api_key))
                    })),
                    _ => Err("Неизвестное действие".into()),
                },
                "panel.page.render" => Ok(self.page()),
                _ => Err(format!("Неизвестный метод плагина: {method}")),
            }
        })
    }

    fn tools(&self) -> Vec<Value> {
        Vec::new()
    }

    fn configure(&self, settings: Map<String, Value>) {
        self.set(&settings);
        eprintln!("[openai-llm] {}", self.status());
    }
}

struct Url {
    host: String,
    header_host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<Url, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or("Нужен адрес http:// (TLS не поддерживается)")?;
    if rest.contains('?') || rest.contains('#') {
        return Err("В адресе не должно быть query или fragment".into());
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err("В адресе нет хоста".into());
    }
    if authority.contains('@') {
        return Err("В адресе не должно быть логина и пароля".into());
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped.find(']').ok_or("Некорректный IPv6 адрес")?;
        let host = &stripped[..end];
        let tail = &stripped[end + 1..];
        let port = match tail.strip_prefix(':') {
            Some(p) if !p.is_empty() => p.parse().map_err(|_| "Некорректный порт")?,
            Some(_) => return Err("Некорректный порт".into()),
            None if tail.is_empty() => 80,
            None => return Err("Некорректный IPv6 адрес".into()),
        };
        if host.parse::<std::net::Ipv6Addr>().is_err() {
            return Err("Некорректный IPv6 адрес".into());
        }
        (host.to_string(), port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        (host.to_string(), port.parse::<u16>().map_err(|_| "Некорректный порт".to_string())?)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() || host.bytes().any(|b| b.is_ascii_whitespace() || b == b'\r' || b == b'\n') {
        return Err("Некорректный хост в адресе".into());
    }
    let header_host = if host.contains(':') { format!("[{host}]") } else { host.clone() };
    if path.bytes().any(|b| b.is_ascii_whitespace() || b == b'\r' || b == b'\n' || b < 0x20) {
        return Err("Некорректный путь в адресе".into());
    }
    Ok(Url { host, header_host, port, path: path.to_string() })
}

fn check_key(key: &str) -> Result<(), String> {
    if key.is_empty() {
        return Err("Пустой API-ключ".into());
    }
    if key.len() > 4096 || key.bytes().any(|b| b < 0x21 || b == 0x7f) {
        return Err("API-ключ содержит недопустимые символы".into());
    }
    Ok(())
}

const BOUNDARY: &str = "----yajarvisopenai";

fn multipart(fields: &[(&str, String)], file_field: &str, filename: &str, mime: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 512);
    for (name, value) in fields {
        out.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(data);
    out.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    out
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
}

/// Разбор HTTP-ответа. Тело читаем по Content-Length, chunked (декодируем один раз)
/// или до закрытия соединения. Промежуточные 1xx (кроме 101) пропускаем.
async fn read_response(stream: &mut TcpStream) -> Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 8192];

    let (status, headers, body_start) = loop {
        let pos = loop {
            if let Some(pos) = find(&buf, b"\r\n\r\n") {
                if pos > MAX_HEADER {
                    return Err("Заголовки ответа слишком большие".into());
                }
                break pos;
            }
            if buf.len() > MAX_HEADER {
                return Err("Заголовки ответа слишком большие".into());
            }
            let n = stream
                .read(&mut chunk)
                .await
                .map_err(|e| format!("Обрыв связи с сервером: {e}"))?;
            if n == 0 {
                return Err("Сервер закрыл соединение, не прислав ответ".into());
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..pos]).to_string();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap_or("");
        let mut parts = status_line.split_whitespace();
        let version = parts.next().unwrap_or("");
        if !version.starts_with("HTTP/1.") {
            return Err("Некорректный ответ".into());
        }
        let status: u16 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or("Некорректный ответ")?;
        let headers: Vec<(String, String)> = lines
            .filter_map(|line| {
                let (name, value) = line.split_once(':')?;
                Some((name.trim().to_ascii_lowercase(), value.trim().to_string()))
            })
            .collect();
        if (100..200).contains(&status) && status != 101 {
            buf.drain(..pos + 4);
            continue;
        }
        break (status, headers, pos + 4);
    };

    let mut body: Vec<u8> = buf[body_start..].to_vec();
    let chunked = header(&headers, "transfer-encoding")
        .map(|v| v.split(',').any(|p| p.trim().eq_ignore_ascii_case("chunked")))
        .unwrap_or(false);
    let mut length: Option<usize> = None;
    if let Some(v) = header(&headers, "content-length") {
        let parsed: usize = v.parse().map_err(|_| "Некорректный Content-Length".to_string())?;
        if parsed > MAX_RESPONSE {
            return Err("Ответ сервера больше 12 МБ".into());
        }
        length = Some(parsed);
    }

    if chunked {
        // Разбираем чанки по мере поступления, с позиции последнего разобранного байта.
        let mut reader = ChunkedReader::default();
        let mut pos = 0usize;
        loop {
            if reader.parse(&body, &mut pos)? {
                return Ok((status, headers, reader.out));
            }
            if body.len() > MAX_RESPONSE * 2 {
                return Err("Ответ сервера больше 12 МБ".into());
            }
            let n = stream
                .read(&mut chunk)
                .await
                .map_err(|e| format!("Обрыв связи с сервером: {e}"))?;
            if n == 0 {
                return Err("Обрыв связи с сервером: chunked-ответ не завершён".into());
            }
            body.extend_from_slice(&chunk[..n]);
        }
    }
    if let Some(len) = length {
        if body.len() > len {
            body.truncate(len);
        }
        while body.len() < len {
            let n = stream
                .read(&mut chunk)
                .await
                .map_err(|e| format!("Обрыв связи с сервером: {e}"))?;
            if n == 0 {
                return Err("Сервер закрыл соединение, не дослав тело ответа".into());
            }
            body.extend_from_slice(&chunk[..n]);
        }
        body.truncate(len);
        return Ok((status, headers, body));
    }
    loop {
        if body.len() > MAX_RESPONSE {
            return Err("Ответ сервера больше 12 МБ".into());
        }
        let n = stream
            .read(&mut chunk)
            .await
            .map_err(|e| format!("Обрыв связи с сервером: {e}"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    if body.len() > MAX_RESPONSE {
        return Err("Ответ сервера больше 12 МБ".into());
    }
    Ok((status, headers, body))
}

/// Пошаговый разбор chunked-ответа: каждый байт буфера разбирается один раз.
#[derive(Default)]
struct ChunkedReader {
    out: Vec<u8>,
    remaining: usize,
    need_crlf: bool,
    trailers: bool,
    done: bool,
}

impl ChunkedReader {
    /// Разбирает buf начиная с pos; true — ответ получен целиком.
    fn parse(&mut self, buf: &[u8], pos: &mut usize) -> Result<bool, String> {
        loop {
            if self.done {
                return Ok(true);
            }
            if self.trailers {
                // Трейлеры после нулевого чанка заканчиваются пустой строкой.
                let tail = &buf[*pos..];
                if tail.starts_with(b"\r\n") || find(tail, b"\r\n\r\n").is_some() {
                    self.done = true;
                    return Ok(true);
                }
                if tail.len() > 4096 {
                    return Err("Некорректный chunked-ответ".into());
                }
                return Ok(false);
            }
            if self.remaining > 0 {
                let avail = buf.len() - *pos;
                if avail == 0 {
                    return Ok(false);
                }
                let take = avail.min(self.remaining);
                if self.out.len().saturating_add(take) > MAX_RESPONSE {
                    return Err("Ответ сервера больше 12 МБ".into());
                }
                self.out.extend_from_slice(&buf[*pos..*pos + take]);
                *pos += take;
                self.remaining -= take;
                if self.remaining == 0 {
                    self.need_crlf = true;
                }
                continue;
            }
            if self.need_crlf {
                if buf.len() - *pos < 2 {
                    return Ok(false);
                }
                if &buf[*pos..*pos + 2] != b"\r\n" {
                    return Err("Некорректный chunked-ответ".into());
                }
                *pos += 2;
                self.need_crlf = false;
                continue;
            }
            let rest = &buf[*pos..];
            let Some(eol) = find(rest, b"\r\n") else {
                if rest.len() > 1024 {
                    return Err("Некорректный chunked-ответ".into());
                }
                return Ok(false);
            };
            let line = String::from_utf8_lossy(&rest[..eol]);
            let size_text = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_text, 16)
                .map_err(|_| "Некорректный chunked-ответ".to_string())?;
            *pos += eol + 2;
            if size == 0 {
                self.trailers = true;
                continue;
            }
            self.remaining = size;
        }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect::<String>() + "…"
    }
}

/// Текст ответа ассистента: строка или массив частей.
fn content_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_completion(reply: &Value, key: &str) -> Result<Value, String> {
    if let Some(error) = reply.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.as_str())
            .unwrap_or("неизвестная ошибка");
        return Err(format!("Сервер: {}", sanitize(message, key)));
    }
    let Some(message) = reply
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
    else {
        return Err("Сервер вернул ответ без choices[0].message".into());
    };
    let text = content_text(message.get("content")).trim().to_string();
    if text.len() > MAX_REPLY_BYTES {
        return Err("Сервер вернул ответ длиннее 32 КБ".into());
    }
    let raw_calls = match message.get("tool_calls") {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => {
            if text.is_empty() {
                return Err("Сервер вернул пустой ответ".into());
            }
            return Ok(Value::String(text));
        }
    };
    if raw_calls.len() > MAX_TOOL_CALLS {
        return Err("Сервер вернул слишком много вызовов инструментов".into());
    }
    let mut calls = Vec::with_capacity(raw_calls.len());
    let mut ids = std::collections::HashSet::new();
    for call in raw_calls.iter() {
        let func = call
            .get("function")
            .ok_or("Сервер вернул вызов инструмента без function")?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .ok_or("Сервер вернул вызов инструмента без имени")?;
        let arguments = match func.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => "{}".to_string(),
            Some(other) => serde_json::to_string(other)
                .map_err(|_| "Сервер вернул несериализуемые аргументы инструмента".to_string())?,
        };
        if arguments.len() > MAX_ARGS_BYTES {
            return Err("Сервер вернул слишком длинные аргументы инструмента".into());
        }
        if !serde_json::from_str::<Value>(&arguments).is_ok_and(|v| v.is_object()) {
            return Err("Сервер вернул аргументы инструмента не в виде JSON-объекта".into());
        }
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Сервер вернул вызов инструмента без id")?;
        // Ядро отклоняет ход, если id длиннее 128 символов.
        if id.chars().count() > 128 {
            return Err("Сервер вернул слишком длинный id вызова инструмента".into());
        }
        if !ids.insert(id.to_string()) {
            return Err("Сервер вернул повторяющиеся id вызовов инструментов".into());
        }
        calls.push(json!({ "id": id, "name": name, "arguments": arguments }));
    }
    Ok(json!({ "text": text, "tool_calls": calls }))
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len() * 4 / 3 + 4);
    let mut i = 0;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | data[i + 2] as u32;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(TABLE[(n >> 6) as usize & 63] as char);
        out.push(TABLE[n as usize & 63] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = (data[i] as u32) << 16;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(TABLE[(n >> 6) as usize & 63] as char);
        out.push('=');
    }
    out
}

fn base64_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    let clean: Vec<u8> = input.bytes().filter(|b| !matches!(b, b'\r' | b'\n' | b' ' | b'\t')).collect();
    if clean.len() % 4 != 0 {
        return Err("Аудио пришло не в base64 (неверная длина)");
    }
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    let mut padding = 0usize;
    for b in clean.iter() {
        if *b == b'=' {
            padding += 1;
            continue;
        }
        if padding > 0 {
            return Err("Аудио пришло не в base64 (символ после =)");
        }
        let value = match *b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("Аудио пришло не в base64"),
        };
        buf = (buf << 6) | value as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    if padding > 2 {
        return Err("Аудио пришло не в base64 (лишние =)");
    }
    Ok(out)
}

fn make(init: process::Init) -> Result<Box<dyn Plugin>, String> {
    let mut settings = init.settings.clone();
    let cfg = Config::from_settings(&settings);

    // Первый запуск: привязок ещё нет, запоминаем текущие настройки как есть.
    let mut b = match load_bindings() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[openai-llm] {e}; ключи из настроек не приняты");
            settings.insert("api_key".into(), Value::String(String::new()));
            settings.insert("stt_api_key".into(), Value::String(String::new()));
            settings.insert("tts_api_key".into(), Value::String(String::new()));
            Bindings::default()
        }
    };

    let has_stt = !cfg.stt_base_url.is_empty();
    let has_tts = !cfg.tts_base_url.is_empty();
    let o_main = norm_origin(&cfg.base_url);
    let o_stt = if has_stt { norm_origin(&cfg.stt_base_url) } else { String::new() };
    let o_tts = if has_tts { norm_origin(&cfg.tts_base_url) } else { String::new() };

    // Ядро присылает ключ и после смены адреса: если привязка указывает на другой origin
    // или это уже отвергнутый здесь ключ, из настроек его не принимаем.
    let mut reject = |cand: &str, origin: &str, old: &KeyBinding, label: &str, field: &str| {
        if cand.is_empty() || old.is_empty() {
            return;
        }
        if old.origin != origin {
            eprintln!("[openai-llm] ключ {label} от прежнего адреса сервера не принят — введите ключ заново");
            settings.insert(field.to_string(), Value::String(String::new()));
        } else if old.stale == fingerprint(cand) {
            eprintln!("[openai-llm] ключ {label} уже отвергли на этом адресе — введите другой");
            settings.insert(field.to_string(), Value::String(String::new()));
        }
    };
    reject(&cfg.api_key, &o_main, &b.main, "сервера", "api_key");
    if has_stt {
        reject(&cfg.stt_api_key, &o_stt, &b.stt, "STT", "stt_api_key");
    }
    if has_tts {
        reject(&cfg.tts_api_key, &o_tts, &b.tts, "TTS", "tts_api_key");
    }
    // При смене адреса запоминаем отпечаток отвергнутого ключа.
    let mark = |cand: &str, origin: &str, old: &mut KeyBinding| -> bool {
        if !cand.is_empty() && !old.is_empty() && old.origin != origin {
            *old = KeyBinding { origin: origin.to_string(), fp: String::new(), stale: fingerprint(cand) };
            return true;
        }
        false
    };
    let mut changed = mark(&cfg.api_key, &o_main, &mut b.main);
    if has_stt {
        changed |= mark(&cfg.stt_api_key, &o_stt, &mut b.stt);
    }
    if has_tts {
        changed |= mark(&cfg.tts_api_key, &o_tts, &mut b.tts);
    }
    // Без своего адреса отдельный ключ не используется, привязку не трогаем.
    if !has_stt {
        settings.insert("stt_api_key".into(), Value::String(String::new()));
    }
    if !has_tts {
        settings.insert("tts_api_key".into(), Value::String(String::new()));
    }

    // Привязку заполняем для новой роли или обновляем, если ключ на том же адресе сменился.
    let fresh = Config::from_settings(&settings);
    let adopt = |cand: &str, origin: &str, old: &mut KeyBinding| -> bool {
        if cand.is_empty() {
            return false;
        }
        let fp = fingerprint(cand);
        if old.is_empty() {
            *old = KeyBinding { origin: origin.to_string(), fp, stale: String::new() };
            return true;
        }
        if old.origin == origin && old.fp != fp && old.stale != fp {
            *old = KeyBinding { origin: origin.to_string(), fp, stale: String::new() };
            return true;
        }
        false
    };
    changed |= adopt(&fresh.api_key, &o_main, &mut b.main);
    if has_stt {
        changed |= adopt(&fresh.stt_api_key, &o_stt, &mut b.stt);
    }
    if has_tts {
        changed |= adopt(&fresh.tts_api_key, &o_tts, &mut b.tts);
    }
    let touched = changed
        || b.main.stale != "" && load_bindings().map(|x| x.main.stale != b.main.stale).unwrap_or(true)
        || b.stt.stale != "" && load_bindings().map(|x| x.stt.stale != b.stt.stale).unwrap_or(true)
        || b.tts.stale != "" && load_bindings().map(|x| x.tts.stale != b.tts.stale).unwrap_or(true);
    if touched && !save_bindings(&b) {
        eprintln!("[openai-llm] не удалось сохранить привязку ключей — ключи из настроек не приняты");
        // Без записи привязки ключ нельзя считать проверенным.
        settings.insert("api_key".into(), Value::String(String::new()));
        settings.insert("stt_api_key".into(), Value::String(String::new()));
        settings.insert("tts_api_key".into(), Value::String(String::new()));
    }

    let plugin = Litellm {
        config: Mutex::new(Config::from_settings(&settings)),
    };
    eprintln!("[openai-llm] {}", plugin.status());
    Ok(Box::new(plugin))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::io::Result<()> {
    process::serve(make).await
}
