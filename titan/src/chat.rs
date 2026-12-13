use serde_json::{json, Value};
use std::io::{self, Write};

pub fn run(client: &reqwest::blocking::Client, url: &str) {
    println!("Titan chat. Type /exit to quit. Session: titan-terminal");
    let mut messages: Vec<Value> = vec![json!({"role":"user","content":"hello"})];
    messages.clear();
    loop {
        print!("> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        match io::stdin().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => { eprintln!("input error: {e}"); break; }
        }
        let text = line.trim();
        if text.is_empty() { continue; }
        if text == "/exit" || text == "/quit" { break; }
        if text == "/clear" { messages.clear(); continue; }
        messages.push(json!({"role":"user","content":text}));
        let payload = json!({
            "model":"local","messages":messages,"stream":false,
            "temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,
            "reasoning_effort":"xhigh","max_tokens":8192
        });
        match client.post(format!("{url}/v1/chat/completions"))
            .header("X-Session-Id", "titan-terminal")
            .json(&payload).send() {
            Ok(r) => match r.json::<Value>() {
                Ok(v) => {
                    let answer = v.pointer("/choices/0/message/content")
                        .and_then(|c| c.as_str()).unwrap_or("(empty)");
                    println!("{answer}\n");
                    messages.push(json!({"role":"assistant","content":answer}));
                }
                Err(e) => eprintln!("bad response: {e}"),
            },
            Err(e) => eprintln!("proxy unavailable: {e}"),
        }
    }
}
