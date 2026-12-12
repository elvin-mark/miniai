use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy)]
struct Cand {
    id: u32,
    prob: f32,
}

thread_local! {
    static RNG_STATE: RefCell<u64> = const { RefCell::new(0) };
    static CANDS_BUF: RefCell<Vec<Cand>> = const { RefCell::new(Vec::new()) };
}

static SEED_SEQ: AtomicU64 = AtomicU64::new(1);

fn sample_rand_unit() -> f32 {
    RNG_STATE.with(|cell| {
        let mut s = *cell.borrow();
        if s == 0 {
            if let Ok(seed_str) = std::env::var("MINIAI_SEED")
                && let Ok(seed) = seed_str.trim().parse::<u64>()
            {
                s = if seed == 0 { 0x2545_f491_4f6c_dd1d } else { seed };
            } else {
                let seq = SEED_SEQ.fetch_add(1, Ordering::Relaxed);
                let t = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(123456789);
                s = t ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if s == 0 {
                    s = 0x2545_f491_4f6c_dd1d;
                }
            }
        }
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        *cell.borrow_mut() = s;
        let r = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((r >> 40) as f32) * (1.0 / 16_777_216.0)
    })
}

pub fn apply_penalties(
    logits: &mut [f32],
    tokens: &[u32],
    repeat_last_n: usize,
    repeat_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
) {
    if logits.is_empty() || tokens.is_empty() {
        return;
    }
    if (repeat_penalty - 1.0).abs() < 1e-6 && frequency_penalty == 0.0 && presence_penalty == 0.0 {
        return;
    }

    let window = if repeat_last_n == 0 {
        tokens.len()
    } else {
        repeat_last_n.min(tokens.len())
    };
    let recent = &tokens[tokens.len() - window..];

    // Count occurrences in recent window using a small stack/thread-local map or direct scan
    // For typical windows (64 tokens), linear scan per unique token is faster than allocating a HashMap
    for i in 0..recent.len() {
        let tok = recent[i] as usize;
        if tok >= logits.len() {
            continue;
        }
        // Only process each unique token once (on its first occurrence in `recent`)
        if recent[..i].contains(&(tok as u32)) {
            continue;
        }
        let count = recent[i..].iter().filter(|&&t| t as usize == tok).count() as f32;

        if repeat_penalty > 1.0 {
            if logits[tok] > 0.0 {
                logits[tok] /= repeat_penalty;
            } else {
                logits[tok] *= repeat_penalty;
            }
        }
        if frequency_penalty != 0.0 {
            logits[tok] -= frequency_penalty * count;
        }
        if presence_penalty != 0.0 {
            logits[tok] -= presence_penalty;
        }
    }
}

pub fn sample_token_ex(
    logits: &mut [f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> u32 {
    let vocab_size = logits.len();
    if vocab_size == 0 {
        return 0;
    }

    // 1. Greedy argmax
    if temperature <= 0.0 || (top_p <= 0.0 && top_k <= 1) {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        let mut found = false;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if !found || v > best_val {
                best_val = v;
                best_id = i as u32;
                found = true;
            }
        }
        return best_id;
    }

    // 2. Softmax with temperature
    let inv_temp = 1.0 / temperature;
    let mut max_logit = f32::NEG_INFINITY;
    let mut found_max = false;
    for &v in logits.iter() {
        if v.is_nan() {
            continue;
        }
        if !found_max || v > max_logit {
            max_logit = v;
            found_max = true;
        }
    }
    if !found_max {
        max_logit = 0.0;
    }

    let mut sum_exp = 0.0f64;
    let mut max_prob = 0.0f32;
    for v in logits.iter_mut() {
        let val = (*v - max_logit) * inv_temp;
        let p = if val > -20.0 { val.exp() } else { 0.0 };
        *v = p;
        sum_exp += p as f64;
        if p > max_prob {
            max_prob = p;
        }
    }
    let inv_sum = if sum_exp > 0.0 {
        (1.0 / sum_exp) as f32
    } else {
        0.0
    };
    for v in logits.iter_mut() {
        *v *= inv_sum;
    }
    max_prob *= inv_sum;

    // Fast path: direct multinomial
    if top_p >= 1.0 && top_k == 0 && min_p <= 0.0 {
        let r = sample_rand_unit();
        let mut cdf = 0.0f32;
        let mut last_nonzero = 0u32;
        for (i, &p) in logits.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = i as u32;
            }
            cdf += p;
            if r < cdf {
                return i as u32;
            }
        }
        return last_nonzero;
    }

    CANDS_BUF.with(|buf_cell| {
        let mut cands = buf_cell.borrow_mut();
        cands.clear();

        let min_p_thresh = if min_p > 0.0 { min_p * max_prob } else { 0.0 };
        let base_thresh = min_p_thresh.max(1e-5);

        let mut cand_sum = 0.0f32;
        for (i, &p) in logits.iter().enumerate() {
            if p >= base_thresh {
                cands.push(Cand {
                    id: i as u32,
                    prob: p,
                });
                cand_sum += p;
            }
        }

        if (top_p > 0.0 && top_p < 1.0 && cand_sum < top_p)
            || (top_k > 0 && cands.len() < top_k)
            || cands.is_empty()
        {
            cands.clear();
            for (i, &p) in logits.iter().enumerate() {
                if p >= min_p_thresh {
                    cands.push(Cand {
                        id: i as u32,
                        prob: p,
                    });
                }
            }
            if cands.is_empty() {
                let mut best_id = 0u32;
                let mut best_val = logits[0];
                for (i, &p) in logits.iter().enumerate().skip(1) {
                    if p > best_val {
                        best_val = p;
                        best_id = i as u32;
                    }
                }
                return best_id;
            }
        }

        if top_k > 0 && cands.len() > top_k {
            cands.select_nth_unstable_by(top_k - 1, |a, b| b.prob.total_cmp(&a.prob));
            cands.truncate(top_k);
        }
        cands.sort_unstable_by(|a, b| b.prob.total_cmp(&a.prob));

        let mut cum_sum = 0.0f32;
        let mut cutoff = 0usize;
        for (i, c) in cands.iter().enumerate() {
            cum_sum += c.prob;
            cutoff = i + 1;
            if top_p > 0.0 && top_p < 1.0 && cum_sum >= top_p {
                break;
            }
        }

        if cum_sum <= 0.0 || cutoff == 0 {
            return cands[0].id;
        }

        let r = sample_rand_unit() * cum_sum;
        let mut running = 0.0f32;
        let mut chosen = cands[0].id;
        for c in &cands[..cutoff] {
            running += c.prob;
            if r <= running {
                chosen = c.id;
                break;
            }
        }
        chosen
    })
}
