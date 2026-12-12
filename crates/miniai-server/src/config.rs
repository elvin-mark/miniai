use miniai::arch::{
    CAP_AUDIO_IN, CAP_AUDIO_OUT, CAP_DECIDE, CAP_EMBED_TEXT, CAP_VISION, arch_info,
};
use miniai::error::{Error, Result};
use miniai::format::{ArchId, MINIAI_MAGIC};
use miniai::log::LogLevel;
use miniai::miniai_log;
use miniai::model::Model;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub file_size: u64,
    pub arch: &'static str,
    pub task: &'static str,
    pub model: Mutex<Option<Model>>,
    pub last_accessed_ms: AtomicU64,
    pub active_requests: AtomicUsize,
}

impl ModelEntry {
    pub fn touch(&self) {
        self.last_accessed_ms.store(now_ms(), Ordering::Relaxed);
    }

    pub fn is_loaded(&self) -> bool {
        self.model.lock().map(|g| g.is_some()).unwrap_or(false)
    }
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub threads: usize,
    pub http_workers: usize,
    pub max_ram_bytes: u64,
    pub model_paths: Vec<PathBuf>,
    pub web_dir: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let web_dir = std::env::var_os("MINIAI_WEB_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .or_else(|| {
                let local = PathBuf::from("web");
                local.is_dir().then_some(local)
            })
            .or_else(|| {
                let sys = PathBuf::from("/usr/local/share/miniai/web");
                sys.is_dir().then_some(sys)
            });
        Self {
            host: "127.0.0.1".to_string(),
            port: 3141,
            threads: 0,
            http_workers: 8,
            max_ram_bytes: 0,
            model_paths: Vec::new(),
            web_dir,
        }
    }
}

pub struct ServerState {
    pub config: ServerConfig,
    pub entries: RwLock<Vec<Arc<ModelEntry>>>,
}

impl ServerState {
    pub fn new(config: ServerConfig) -> Result<Self> {
        let mut discovered = Vec::new();
        for p in &config.model_paths {
            collect_models(p, &mut discovered)?;
        }

        // Eagerly load the first model if specified directly
        if discovered.len() == 1 {
            let entry = &discovered[0];
            let t0 = std::time::Instant::now();
            let m = Model::load(&entry.path, config.threads)?;
            miniai_log!(
                LogLevel::Info,
                "Loaded model '{}' (arch={}, size={:.1} MB) in {} ms",
                entry.id,
                m.arch_info().slug,
                entry.file_size as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_millis()
            );
            *entry.model.lock().unwrap() = Some(m);
            entry.touch();
        }

        Ok(Self {
            config,
            entries: RwLock::new(discovered),
        })
    }

    pub fn find_entry(&self, model_id: Option<&str>) -> Option<Arc<ModelEntry>> {
        let guard = self.entries.read().ok()?;
        if let Some(id) = model_id
            && !id.is_empty()
            && let Some(e) = guard.iter().find(|e| e.id == id)
        {
            return Some(Arc::clone(e));
        }
        guard.first().map(Arc::clone)
    }

    pub fn ensure_loaded(&self, entry: &Arc<ModelEntry>) -> Result<()> {
        {
            let guard = entry
                .model
                .lock()
                .map_err(|_| Error::InvalidInput("Model lock poisoned".into()))?;
            if guard.is_some() {
                entry.touch();
                return Ok(());
            }
        }

        // Evict LRU unloaded-safe models if max_ram_bytes is configured
        if self.config.max_ram_bytes > 0 {
            self.evict_if_needed(entry.file_size);
        }

        let t0 = std::time::Instant::now();
        let loaded = Model::load(&entry.path, self.config.threads)?;
        miniai_log!(
            LogLevel::Info,
            "Loaded model '{}' (arch={}, size={:.1} MB) in {} ms",
            entry.id,
            loaded.arch_info().slug,
            entry.file_size as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_millis()
        );
        let mut guard = entry
            .model
            .lock()
            .map_err(|_| Error::InvalidInput("Model lock poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(loaded);
        }
        entry.touch();
        Ok(())
    }

    fn evict_if_needed(&self, incoming_bytes: u64) {
        let Ok(guard) = self.entries.read() else {
            return;
        };
        let mut loaded_bytes: u64 = guard
            .iter()
            .filter(|e| e.is_loaded())
            .map(|e| e.file_size)
            .sum();

        if loaded_bytes + incoming_bytes <= self.config.max_ram_bytes {
            return;
        }

        let mut candidates: Vec<Arc<ModelEntry>> = guard
            .iter()
            .filter(|e| e.is_loaded() && e.active_requests.load(Ordering::Acquire) == 0)
            .cloned()
            .collect();
        candidates.sort_by_key(|e| e.last_accessed_ms.load(Ordering::Relaxed));

        for c in candidates {
            if loaded_bytes + incoming_bytes <= self.config.max_ram_bytes {
                break;
            }
            if let Ok(mut mg) = c.model.lock()
                && mg.is_some()
            {
                *mg = None;
                loaded_bytes = loaded_bytes.saturating_sub(c.file_size);
                miniai_log!(
                    LogLevel::Info,
                    "Evicted model '{}' from RAM (freed {:.1} MB)",
                    c.id,
                    c.file_size as f64 / (1024.0 * 1024.0)
                );
            }
        }
    }
}

fn collect_models(path: &Path, out: &mut Vec<Arc<ModelEntry>>) -> Result<()> {
    if path.is_dir() {
        let mut dir_entries: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(Error::Io)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        dir_entries.sort();
        for p in dir_entries {
            if p.extension().and_then(|s| s.to_str()) == Some("miniai") {
                push_model_file(&p, out);
            }
        }
    } else if path.exists() {
        push_model_file(path, out);
    } else {
        return Err(Error::InvalidInput(format!(
            "Model path does not exist: {}",
            path.display()
        )));
    }
    Ok(())
}

fn probe_model_arch(path: &Path) -> (&'static str, &'static str) {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return ("unknown", "generate");
    };
    let mut hdr = [0u8; 12];
    if f.read_exact(&mut hdr).is_err() {
        return ("unknown", "generate");
    }
    let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    if magic != MINIAI_MAGIC {
        return ("unknown", "generate");
    }
    let arch_raw = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let Ok(arch_id) = ArchId::try_from(arch_raw) else {
        return ("unknown", "generate");
    };
    let info = arch_info(arch_id);
    let task = if (info.caps & CAP_AUDIO_OUT) != 0 {
        "tts"
    } else if (info.caps & CAP_AUDIO_IN) != 0 {
        "asr"
    } else if (info.caps & CAP_VISION) != 0 {
        "vision"
    } else if (info.caps & CAP_DECIDE) != 0 {
        "decide"
    } else if (info.caps & CAP_EMBED_TEXT) != 0 {
        "embed"
    } else {
        "generate"
    };
    (info.slug, task)
}

fn push_model_file(path: &Path, out: &mut Vec<Arc<ModelEntry>>) {
    let id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    if out.iter().any(|e| e.id == id) {
        return;
    }
    let file_size = std::fs::metadata(path).map_or(0, |m| m.len());
    let (arch, task) = probe_model_arch(path);
    out.push(Arc::new(ModelEntry {
        id,
        path: path.to_path_buf(),
        file_size,
        arch,
        task,
        model: Mutex::new(None),
        last_accessed_ms: AtomicU64::new(0),
        active_requests: AtomicUsize::new(0),
    }));
}
