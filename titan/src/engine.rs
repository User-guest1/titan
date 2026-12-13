use crate::config::Config;
use std::fs;
use std::io::Error as IoError;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub struct Engine {
    cfg: Config,
    child: Mutex<Option<Child>>,
}

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self { cfg, child: Mutex::new(None) }
    }

    fn pid_path() -> PathBuf {
        Config::dir().join("engine.pid")
    }

    fn args(&self) -> Vec<String> {
        let mut a = vec![
            "-m".into(), self.cfg.model.clone(),
            "--host".into(), "127.0.0.1".into(),
            "--port".into(), self.cfg.engine_port.to_string(),
            "-c".into(), self.cfg.context_size.to_string(),
            "-ngl".into(), "99".into(),
            "--cache-type-k".into(), "q8_0".into(),
            "--cache-type-v".into(), "q8_0".into(),
            "--flash-attn".into(), "on".into(),
            "--parallel".into(), "1".into(),
            "--jinja".into(),
            "--api-key".into(), self.cfg.api_key.clone(),
        ];
        if self.cfg.mtp {
            a.extend([
                "--spec-type".into(), "draft-mtp".into(),
                "--spec-draft-n-min".into(), "0".into(),
                "--spec-draft-n-max".into(), "3".into(),
                "--spec-draft-p-min".into(), "0.1".into(),
            ]);
        }
        a.extend(self.cfg.extra_args.clone());
        a
    }

    pub async fn start(&self, client: &reqwest::Client) -> Result<(), String> {
        if self.healthy(client).await {
            return Ok(());
        }
        let mut cmd = Command::new(&self.cfg.engine_bin);
        cmd.args(self.args())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let child = cmd.spawn().map_err(|e| format!("cannot start llama-server: {e}"))?;
        let pid = child.id();
        let _ = fs::write(Self::pid_path(), pid.to_string());
        *self.child.lock().unwrap() = Some(child);
        self.wait_health(client).await
    }

    pub async fn healthy(&self, client: &reqwest::Client) -> bool {
        match client.get(format!("{}/health", self.cfg.engine_url())).send().await {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    async fn wait_health(&self, client: &reqwest::Client) -> Result<(), String> {
        for _ in 0..480 {
            if self.healthy(client).await {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        Err("engine did not become healthy within 240s (check model path/VRAM)".into())
    }

    pub fn stop(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        Self::kill_pid_file();
    }

    fn kill_pid_file() {
        if let Ok(pid) = fs::read_to_string(Self::pid_path()) {
            let pid = pid.trim();
            if !pid.is_empty() && pid.parse::<u32>().is_ok() {
                #[cfg(windows)]
                let _ = Command::new("taskkill").args(["/PID", pid, "/T", "/F"]).output();
            }
        }
        let _ = fs::remove_file(Self::pid_path());
    }

    /// Atomic KV-cache reset: process restart discards every slot.
    pub async fn restart(&self, client: &reqwest::Client) -> Result<(), String> {
        self.stop();
        self.start(client).await
    }
}

pub fn ensure_dir() -> Result<(), IoError> {
    fs::create_dir_all(Config::dir())
}
