use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
}

type LogCallback = fn(LogLevel, &str);

static LOG_CALLBACK: RwLock<Option<LogCallback>> = RwLock::new(None);

pub fn set_callback(cb: Option<LogCallback>) {
    if let Ok(mut guard) = LOG_CALLBACK.write() {
        *guard = cb;
    }
}

fn configured_level() -> Option<LogLevel> {
    let val = std::env::var("MINIAI_LOG_LEVEL")
        .or_else(|_| std::env::var("MINIAI_LOG"))
        .ok();
    match val.as_deref().map(str::trim) {
        Some("off") | Some("OFF") | Some("none") | Some("NONE") => None,
        Some("0") | Some("error") | Some("ERROR") => Some(LogLevel::Error),
        Some("1") | Some("warn") | Some("WARN") => Some(LogLevel::Warn),
        Some("3") | Some("debug") | Some("DEBUG") => Some(LogLevel::Debug),
        _ => Some(LogLevel::Info),
    }
}

pub fn max_level() -> LogLevel {
    configured_level().unwrap_or(LogLevel::Error)
}

pub fn enabled(level: LogLevel) -> bool {
    if let Ok(guard) = LOG_CALLBACK.read()
        && guard.is_some()
    {
        return true;
    }
    configured_level().is_some_and(|max| level <= max)
}

fn level_tag(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Error => "ERROR",
        LogLevel::Warn => "WARN ",
        LogLevel::Info => "INFO ",
        LogLevel::Debug => "DEBUG",
    }
}

fn format_hms_ms() -> (u64, u64, u64, u64) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let ms = u64::from(dur.subsec_millis());
    let secs_of_day = total_secs % 86_400;
    let h = secs_of_day / 3600;
    let m = (secs_of_day % 3600) / 60;
    let s = secs_of_day % 60;
    (h, m, s, ms)
}

pub fn log(level: LogLevel, msg: &str) {
    if let Ok(guard) = LOG_CALLBACK.read()
        && let Some(cb) = *guard
    {
        cb(level, msg);
        return;
    }
    if configured_level().is_some_and(|max| level <= max) {
        let (h, m, s, ms) = format_hms_ms();
        let clean = msg.trim_end_matches(['\r', '\n']);
        eprintln!("[{h:02}:{m:02}:{s:02}.{ms:03} {}] {clean}", level_tag(level));
    }
}

#[macro_export]
macro_rules! miniai_log {
    ($level:expr, $($arg:tt)*) => {{
        if $crate::log::enabled($level) {
            $crate::log::log($level, &format!($($arg)*));
        }
    }};
}
