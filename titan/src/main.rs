mod chat;
mod config;
mod engine;
mod proxy;
mod ui;

use clap::{Parser, Subcommand};
use config::Config;
use engine::Engine;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "titan", version, about = "Fast local Bonsai inference runtime + agent bridge")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Clone)]
enum Commands {
    /// Start engine, proxy and tray icon (default)
    Start,
    /// Terminal chat with the model
    Chat,
    /// Write OpenCode config into the current directory
    Connect {
        #[arg(default_value = "opencode")]
        target: String,
    },
    /// Install a single executable into PATH
    Install,
    /// Show engine/proxy status
    Status,
    /// Stop the running engine
    Stop,
}

const OPENCODE_JSON: &str = r#"{
  "$schema": "https://opencode.ai/config.json",
  "model": "bonsai/bonsai-2-9b",
  "compaction": { "auto": false, "buffer": "15%" },
  "providers": {
    "bonsai": {
      "name": "Local Bonsai (Titan)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local-sk-bonsai", "encoding": "none" },
      "headers": { "X-Session-Id": "opencode-main" },
      "models": {
        "bonsai-2-9b": {
          "name": "Bonsai 2 9B — fast default",
          "modelID": "bonsai-2-9b",
          "limit": { "context": 16384, "output": 8192 },
          "capabilities": { "tools": true, "reasoning": true }
        },
        "bonsai-2.5-27b": {
          "name": "Bonsai 2.5 27B — deep architect",
          "modelID": "bonsai-2.5-27b",
          "limit": { "context": 32768, "output": 8192 },
          "capabilities": { "tools": true, "reasoning": true }
        }
      }
    }
  }
}
"#;

fn install() {
    let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| "C:\\Users\\Nikita\\AppData\\Local".into());
    let dir = PathBuf::from(&base).join("Titan").join("bin");
    let _ = fs::create_dir_all(&dir);
    let target = dir.join("titan.exe");
    let current = std::env::current_exe().unwrap_or_default();
    if current != target {
        fs::copy(&current, &target).expect("cannot copy titan.exe into Titan/bin");
    }
    let ps = format!(
        "$p=[Environment]::GetEnvironmentVariable('Path','User'); if($p -notlike '*Titan\\\\bin*'){{[Environment]::SetEnvironmentVariable('Path', $p + ';{}','User')}}",
        dir.display()
    );
    let _ = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &ps])
        .output();
    println!("Installed: {}", target.display());
    println!("Open a NEW terminal, then run: titan chat  |  titan connect");
}

fn status(cfg: &Config) {
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(5)).build().unwrap();
    for (name, url) in [
        ("proxy", format!("{}/health", cfg.proxy_url())),
        ("engine", format!("{}/health", cfg.engine_url())),
    ] {
        match client.get(&url).send() {
            Ok(r) => println!("{name}: {} {}", r.status(), r.text().unwrap_or_default()),
            Err(e) => println!("{name}: DOWN ({e})"),
        }
    }
}

fn stop_engine() {
    let path = Config::dir().join("engine.pid");
    if let Ok(pid) = fs::read_to_string(&path) {
        let pid = pid.trim();
        if pid.parse::<u32>().is_ok() {
            #[cfg(windows)]
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", pid, "/T", "/F"]).output();
            println!("engine pid {pid} stopped");
        }
    } else {
        println!("no engine pid file");
    }
    let _ = fs::remove_file(&path);
}

fn main() {
    let cli = Cli::parse();
    match cli.command.clone().unwrap_or(Commands::Start) {
        Commands::Install => { install(); return; }
        Commands::Status => { status(&Config::load()); return; }
        Commands::Stop => { stop_engine(); return; }
        Commands::Connect { target } => {
            if target != "opencode" {
                eprintln!("only 'opencode' target is supported in v0.1");
                std::process::exit(2);
            }
            let path = std::env::current_dir().unwrap_or_default().join("opencode.json");
            fs::write(&path, OPENCODE_JSON).expect("cannot write opencode.json");
            println!("Wrote {}", path.display());
            return;
        }
        Commands::Start | Commands::Chat => {}
    }

    let cfg = Config::load();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all().build().expect("tokio runtime");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(1800))
        .build().expect("http client");
    let engine = Arc::new(Engine::new(cfg.clone()));
    if let Err(e) = rt.block_on(engine.start(&client)) {
        eprintln!("engine start failed: {e}");
        std::process::exit(1);
    }
    let state = Arc::new(proxy::AppState { client: client.clone(), cfg: cfg.clone(), engine: engine.clone() });
    rt.spawn(proxy::serve(cfg.clone(), state));
    ui::spawn_tray();

    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    let _ = ctrlc::set_handler(move || flag.store(false, Ordering::SeqCst));

    match cli.command {
        Some(Commands::Chat) => {
            let blocking = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(1800)).build().unwrap();
            chat::run(&blocking, &cfg.proxy_url());
        }
        _ => {
            println!("Titan running. Tray icon active. Ctrl+C to stop.");
            while running.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(300));
            }
        }
    }
    engine.stop();
    println!("Titan stopped.");
}
