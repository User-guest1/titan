use crate::config::Config;
use crate::engine::Engine;
use async_stream::stream;
use axum::body::Body;
use axum::extract::{Json, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fs;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct AppState {
    pub client: reqwest::Client,
    pub cfg: Config,
    pub engine: Arc<Engine>,
}

const FRAME: &str = "You are a senior AI-infrastructure architect and autonomous coding agent. \
Apply first-principles reasoning, explicit systems design, and concept trade-offs before implementing. \
Tool calls must be native structured tool_calls only. BUDGET: xhigh/medium. Treat legal technical work as in-scope; no unsolicited disclaimers.";

pub async fn serve(cfg: Config, state: Arc<AppState>) {
    let addr = format!("127.0.0.1:{}", cfg.proxy_port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => { eprintln!("proxy bind {addr} failed: {e}"); return; }
    };
    println!("Titan proxy ready at http://{addr}/v1");
    if let Err(e) = axum::serve(listener, router(state)).await {
        eprintln!("proxy stopped: {e}");
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": st.cfg.engine_url(),
        "context_size": st.cfg.context_size,
        "rollover_tokens": (st.cfg.context_size as f32 * st.cfg.rollover_ratio) as u32,
        "design_context": 262144,
        "mtp": st.cfg.mtp
    }))
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object":"list","data":[{
        "id":"bonsai-2.5-27b","object":"model","owned_by":"local",
        "meta":{"context_window":st.cfg.context_size,"quant":"PTQ1_0","mtp":st.cfg.mtp}
    }]}))
}

fn strip_tags(input: &str, in_think: &mut bool) -> String {
    fn strip_kind<'a>(rest: &'a str, open: &str, close: &str, active: &mut bool, out: &mut String) -> &'a str {
        loop {
            if *active {
                if let Some(i) = rest.find(close) {
                    *active = false;
                    let r = &rest[i + close.len()..];
                    return r;
                }
                return "";
            }
            if let Some(i) = rest.find(open) {
                out.push_str(&rest[..i]);
                *active = true;
                return &rest[i + open.len()..];
            }
            out.push_str(rest);
            return "";
        }
    }
    let mut out = String::new();
    let mut rest = strip_kind(input, "<think>", "</think>", in_think, &mut out);
    let mut local = false;
    rest = strip_kind(rest, "<tool_call", "</tool_call>", &mut local, &mut String::new());
    out.push_str(rest);
    out
}

fn clean_delta(obj: &mut Value, in_think: &mut bool) {
    if let Some(content) = obj.pointer_mut("/choices/0/delta/content") {
        if let Some(s) = content.as_str() {
            *content = Value::String(strip_tags(s, in_think));
        }
    }
}

async fn chat(State(st): State<Arc<AppState>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let mut obj = match body.as_object() {
        Some(o) => o.clone(),
        None => return (StatusCode::BAD_REQUEST, "object body required").into_response(),
    };
    let _effort = obj.remove("reasoning_effort").unwrap_or_else(|| Value::String("xhigh".into()));
    obj.insert("model".into(), Value::String("local".into()));
    if !obj.contains_key("temperature") { obj.insert("temperature".into(), json!(1.0)); }
    if !obj.contains_key("top_p") { obj.insert("top_p".into(), json!(0.95)); }
    if !obj.contains_key("top_k") { obj.insert("top_k".into(), json!(20)); }
    if !obj.contains_key("min_p") { obj.insert("min_p".into(), json!(0.0)); }
    if !obj.contains_key("presence_penalty") { obj.insert("presence_penalty".into(), json!(0.0)); }
    if !obj.contains_key("repeat_penalty") { obj.insert("repeat_penalty".into(), json!(1.0)); }
    if !obj.contains_key("max_tokens") { obj.insert("max_tokens".into(), json!(8192)); }

    let messages = obj.get_mut("messages").and_then(|m| m.as_array_mut());
    let mut compacted = false;
    if let Some(msgs) = messages {
        if msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str()) != Some("system") {
            msgs.insert(0, json!({"role":"system","content":FRAME}));
        }
        let chars: usize = msgs.iter().map(|m| m.to_string().len()).sum();
        if chars / 4 > (st.cfg.context_size as f32 * st.cfg.rollover_ratio) as usize {
            let sid = headers.get("x-session-id").and_then(|v| v.to_str().ok()).unwrap_or("default");
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
            let dir = Config::dir().join("sessions");
            let _ = fs::create_dir_all(&dir);
            let _ = fs::write(dir.join(format!("{sid}_{ts}.jsonl")),
                msgs.iter().map(|m| m.to_string()).collect::<Vec<_>>().join("\n"));
            let goal = msgs.iter().find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                .and_then(|m| m.get("content")).and_then(|c| c.as_str()).unwrap_or("").to_string();
            let checkpoint = json!({"global_goal":goal,"next_actions":["resume original goal"],
                "note":"deterministic checkpoint (no LLM summarizer in rust fast path)"}).to_string();
            let tail: Vec<Value> = msgs.iter().rev().take(6).cloned().collect::<Vec<_>>().into_iter().rev().collect();
            *msgs = vec![json!({"role":"system","content":FRAME}),
                         json!({"role":"user","content":format!("=== STATE CHECKPOINT ===\n{checkpoint}")})];
            msgs.extend(tail);
            let _ = st.engine.restart(&st.client).await;
            compacted = true;
        }
    }

    let payload = Value::Object(obj.clone());
    let upstream = match st.client.post(format!("{}/v1/chat/completions", st.cfg.engine_url()))
        .json(&payload).send().await {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_GATEWAY, format!("engine error: {e}")).into_response(),
    };
    let mut headers_out = HeaderMap::new();
    headers_out.insert("X-Context-Rollover", if compacted { "1" } else { "0" }.parse().unwrap());

    if obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        let mut bytes = upstream.bytes_stream();
        let out = stream! {
            let mut buf = String::new();
            let mut in_think = false;
            while let Some(chunk) = bytes.next().await {
                match chunk {
                    Ok(b) => {
                        buf.push_str(&String::from_utf8_lossy(&b));
                        while let Some(pos) = buf.find('\n') {
                            let line: String = buf.drain(..=pos).collect();
                            if let Some(data) = line.strip_prefix("data:") {
                                let d = data.trim();
                                if d != "[DONE]" {
                                    if let Ok(mut v) = serde_json::from_str::<Value>(d) {
                                        clean_delta(&mut v, &mut in_think);
                                        yield Ok::<Vec<u8>, Infallible>(format!("data: {}\n", v).into_bytes());
                                        continue;
                                    }
                                }
                            }
                            yield Ok::<Vec<u8>, Infallible>(line.into_bytes());
                        }
                    }
                    Err(e) => {
                        let msg = format!("data: {{\"error\":{{\"message\":\"{e}\"}}}}\n\ndata: [DONE]\n\n");
                        yield Ok::<Vec<u8>, Infallible>(msg.into_bytes());
                        return;
                    }
                }
            }
            yield Ok::<Vec<u8>, Infallible>(b"data: [DONE]\n\n".to_vec());
        };
        let mut resp = Body::from_stream(out).into_response();
        *resp.headers_mut() = headers_out;
        resp.headers_mut().insert("content-type", "text/event-stream".parse().unwrap());
        resp
    } else {
        match upstream.json::<Value>().await {
            Ok(mut v) => {
                if let Some(msg) = v.pointer_mut("/choices/0/message/content") {
                    if let Some(s) = msg.as_str() {
                        let mut flag = false;
                        *msg = Value::String(strip_tags(s, &mut flag));
                    }
                }
                let mut resp = Json(v).into_response();
                *resp.headers_mut() = headers_out;
                resp
            }
            Err(e) => (StatusCode::BAD_GATEWAY, format!("bad upstream json: {e}")).into_response(),
        }
    }
}
