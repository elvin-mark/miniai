pub fn env_int(name: &str, default_val: i32, min_val: i32, max_val: i32) -> i32 {
    let Ok(val) = std::env::var(name) else {
        return default_val;
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return default_val;
    }
    match trimmed.parse::<i64>() {
        Ok(v) => v.clamp(min_val as i64, max_val as i64) as i32,
        Err(_) => default_val,
    }
}

pub fn env_bool(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("yes")
    )
}
