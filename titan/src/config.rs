use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub engine_bin: String,
    pub model: String,
    pub engine_port: u16,
    pub proxy_port: u16,
    pub context_size: u32,
    pub rollover_ratio: f32,
    pub mtp: bool,
    pub extra_args: Vec<String>,
    pub api_key: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            engine_bin: r"C:\LocalLLM\engine\bin\llama-server.exe".into(),
            model: r"C:\LocalLLM\engine\models\Ternary-Bonsai-2-9B-PTQ1_0.gguf".into(),
            engine_port: 8081,
            proxy_port: 8080,
            context_size: 32768,
            rollover_ratio: 0.85,
            mtp: false,
            extra_args: vec![],
            api_key: "local-sk-bonsai".into(),
        }
    }
}

impl Config {
    pub fn dir() -> PathBuf {
        let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| "C:\\Users\\Nikita\\AppData\\Local".into());
        PathBuf::from(base).join("Titan")
    }

    pub fn path() -> PathBuf {
        Self::dir().join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::path();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str(&text) {
                return cfg;
            }
        }
        let cfg = Self::default();
        let _ = fs::create_dir_all(Self::dir());
        let _ = fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap_or_default());
        cfg
    }

    pub fn save(&self) -> std::io::Result<()> {
        fs::create_dir_all(Self::dir())?;
        fs::write(Self::path(), serde_json::to_string_pretty(self).unwrap_or_default())
    }

    pub fn engine_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.engine_port)
    }

    pub fn proxy_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.proxy_port)
    }
}
