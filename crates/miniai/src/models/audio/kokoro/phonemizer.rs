use crate::error::{Error, Result};
use crate::model_file::ModelFile;
use std::collections::HashMap;

pub struct KokoroPhonemizer {
    phoneme_to_id: HashMap<String, u32>,
    lexicon: HashMap<String, String>,
    max_phoneme_bytes: usize,
}

impl KokoroPhonemizer {
    pub fn from_model_file(file: &ModelFile) -> Result<Self> {
        let mut phoneme_to_id = HashMap::new();
        let mut lexicon = HashMap::new();
        let mut max_phoneme_bytes = 1usize;

        if let Some(tok_bytes) = file.vocab_bytes() {
            let text = std::str::from_utf8(tok_bytes).unwrap_or("");
            #[derive(Copy, Clone, PartialEq, Eq)]
            enum Section {
                None,
                Phonemes,
                Lexicon,
            }
            let mut section = Section::None;
            for raw_line in text.lines() {
                let line = raw_line.trim_end_matches('\r');
                if line == "#PHONEMES" {
                    section = Section::Phonemes;
                    continue;
                }
                if line == "#LEXICON" {
                    section = Section::Lexicon;
                    continue;
                }
                if line.is_empty() {
                    continue;
                }
                match section {
                    Section::Phonemes => {
                        if let Some((id_str, sym)) = line.split_once('\t')
                            && let Ok(id) = id_str.parse::<u32>()
                            && !sym.is_empty()
                        {
                            max_phoneme_bytes = max_phoneme_bytes.max(sym.len());
                            phoneme_to_id.insert(sym.to_string(), id);
                        }
                    }
                    Section::Lexicon => {
                        if let Some((word, phon)) = line.split_once('\t')
                            && !word.is_empty()
                            && !phon.is_empty()
                        {
                            lexicon.insert(word.to_string(), phon.to_string());
                        }
                    }
                    Section::None => {}
                }
            }
        }

        Ok(Self {
            phoneme_to_id,
            lexicon,
            max_phoneme_bytes,
        })
    }

    pub fn phonemize(&self, text: &str) -> String {
        let norm = normalize_tts_text(text);
        let bytes = norm.as_bytes();
        let mut out = String::with_capacity(norm.len() * 2);
        let mut i = 0;

        while i < bytes.len() {
            let b = bytes[i];
            if b == b' ' {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                i += 1;
                continue;
            }
            if b.is_ascii_punctuation() && b != b'\'' {
                out.push(b as char);
                i += 1;
                continue;
            }

            let start = i;
            let mut word = String::new();
            while i < bytes.len()
                && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'\'')
                && word.len() < 127
            {
                word.push((bytes[i] as char).to_ascii_lowercase());
                i += 1;
            }

            if !word.is_empty() {
                if let Some(phon) = self.lookup_with_contractions(&word) {
                    out.push_str(&phon);
                } else {
                    out.push_str(&word);
                }
            } else if i == start {
                i += 1;
            }
        }

        out
    }

    pub fn tokenize_phonemes(&self, phonemes: &str) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(phonemes.len() + 2);
        tokens.push(0); // Start pad

        let bytes = phonemes.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'g' && !self.phoneme_to_id.contains_key("g") {
                if let Some(&id) = self.phoneme_to_id.get("ɡ") {
                    tokens.push(id);
                }
                i += 1;
                continue;
            }

            let mut matched = false;
            let max_try = self.max_phoneme_bytes.min(bytes.len() - i);
            for len in (1..=max_try).rev() {
                if let Ok(sub) = std::str::from_utf8(&bytes[i..i + len])
                    && let Some(&id) = self.phoneme_to_id.get(sub)
                {
                    tokens.push(id);
                    i += len;
                    matched = true;
                    break;
                }
            }

            if !matched {
                if (bytes[i] & 0x80) == 0 {
                    i += 1;
                } else {
                    let mut utf_len = 1usize;
                    if (bytes[i] & 0xe0) == 0xc0 {
                        utf_len = 2;
                    } else if (bytes[i] & 0xf0) == 0xe0 {
                        utf_len = 3;
                    } else if (bytes[i] & 0xf8) == 0xf0 {
                        utf_len = 4;
                    }
                    i += utf_len.min(bytes.len() - i);
                }
            }
        }

        tokens.push(0); // End pad
        tokens
    }

    fn lookup_with_contractions(&self, word: &str) -> Option<String> {
        if let Some(p) = self.lexicon.get(word) {
            return Some(p.clone());
        }

        if let Some(base) = word.strip_suffix("'s")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            let mut res = p.clone();
            let pb = p.as_bytes();
            let last_char = pb.last().copied().unwrap_or(0);
            let mut is_sibilant = last_char == b's' || last_char == b'z';
            if pb.len() >= 2 && pb[pb.len() - 2] == 0xca {
                let c2 = pb[pb.len() - 1];
                if c2 == 0x83 || c2 == 0x92 || c2 == 0xa7 || c2 == 0xa4 {
                    is_sibilant = true;
                }
            }
            let mut is_voiceless =
                last_char == b'p' || last_char == b't' || last_char == b'k' || last_char == b'f';
            if pb.len() >= 2 && pb[pb.len() - 2] == 0xce && pb[pb.len() - 1] == 0xb8 {
                is_voiceless = true;
            }
            if is_sibilant {
                res.push_str("ɪz");
            } else if is_voiceless {
                res.push('s');
            } else {
                res.push('z');
            }
            return Some(res);
        }

        if let Some(base) = word.strip_suffix("'ve")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}v"));
        }
        if let Some(base) = word.strip_suffix("'ll")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}l"));
        }
        if let Some(base) = word.strip_suffix("'d")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}d"));
        }
        if let Some(base) = word.strip_suffix("'re")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}ɹ"));
        }
        if let Some(base) = word.strip_suffix("'m")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}m"));
        }
        if let Some(base) = word.strip_suffix("n't")
            && !base.is_empty()
            && let Some(p) = self.lexicon.get(base)
        {
            return Some(format!("{p}nt"));
        }

        None
    }
}

pub fn get_voice_style(file: &ModelFile, voice_name: &str, num_tokens: usize) -> Result<Vec<f32>> {
    let voice = if voice_name.is_empty() {
        "af_bella"
    } else {
        voice_name
    };
    let name = format!("voices.{voice}");
    let w = file
        .tensor(&name)
        .or_else(|| file.tensor("voices.af_bella"))
        .ok_or_else(|| Error::Format(format!("Missing voice style tensor: {name}")))?;

    let row_idx = num_tokens.saturating_sub(1).min(509);
    let data = w.as_f32()?;
    let start = row_idx * 256;
    if start + 256 > data.len() {
        return Err(Error::Format(format!(
            "Voice style tensor {name} too small for row {row_idx}"
        )));
    }
    Ok(data[start..start + 256].to_vec())
}

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn append_word(out: &mut String, word: &str) {
    if word.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with(' ') {
        out.push(' ');
    }
    out.push_str(word);
}

fn int_to_words(mut n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    let mut out = String::new();
    if n >= 1_000_000_000 {
        let b = int_to_words(n / 1_000_000_000);
        append_word(&mut out, &b);
        append_word(&mut out, "billion");
        n %= 1_000_000_000;
    }
    if n >= 1_000_000 {
        let m = int_to_words(n / 1_000_000);
        append_word(&mut out, &m);
        append_word(&mut out, "million");
        n %= 1_000_000;
    }
    if n >= 1_000 {
        let k = int_to_words(n / 1_000);
        append_word(&mut out, &k);
        append_word(&mut out, "thousand");
        n %= 1_000;
    }
    if n >= 100 {
        append_word(&mut out, ONES[(n / 100) as usize]);
        append_word(&mut out, "hundred");
        n %= 100;
    }
    if n >= 20 {
        append_word(&mut out, TENS[(n / 10) as usize]);
        n %= 10;
    }
    if n > 0 {
        append_word(&mut out, ONES[n as usize]);
    }
    out
}

fn normalize_tts_text(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() * 2);
    let mut i = 0;

    while i < bytes.len() {
        let c = bytes[i];

        if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            i += 1;
            continue;
        }

        if c == 0xe2 && i + 2 < bytes.len() {
            let c1 = bytes[i + 1];
            let c2 = bytes[i + 2];
            if c1 == 0x80 && (c2 == 0x99 || c2 == 0x98 || c2 == 0xb2) {
                out.push('\'');
                i += 3;
                continue;
            }
            if c1 == 0x80 && (c2 == 0x9c || c2 == 0x9d || c2 == 0x9e) {
                out.push('"');
                i += 3;
                continue;
            }
            if c1 == 0x80 && (c2 == 0x94 || c2 == 0x93 || c2 == 0xa2) {
                out.push_str(", ");
                i += 3;
                continue;
            }
            if c1 == 0x80 && c2 == 0xa6 {
                out.push_str("...");
                i += 3;
                continue;
            }
        } else if c == 0xc2 && i + 1 < bytes.len() {
            let c1 = bytes[i + 1];
            if c1 == 0xa0 {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                i += 2;
                continue;
            }
            if c1 == 0xab || c1 == 0xbb {
                out.push('"');
                i += 2;
                continue;
            }
        } else if c == 0xca && i + 1 < bytes.len() && bytes[i + 1] == 0xbc {
            out.push('\'');
            i += 2;
            continue;
        }

        if c == b'`' {
            out.push('\'');
            i += 1;
            continue;
        }
        if c == b'&' {
            append_word(&mut out, "and");
            i += 1;
            continue;
        }
        if c == b'%' {
            append_word(&mut out, "percent");
            i += 1;
            continue;
        }
        if c == b'+' {
            append_word(&mut out, "plus");
            i += 1;
            continue;
        }

        if c.is_ascii_digit() {
            if c == b'0' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                append_word(&mut out, "zero");
                i += 1;
                continue;
            }
            let mut val = 0u64;
            let mut digits = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() && digits < 12 {
                val = val * 10 + u64::from(bytes[i] - b'0');
                digits += 1;
                i += 1;
            }
            let words = int_to_words(val);
            append_word(&mut out, &words);

            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                append_word(&mut out, "point");
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    append_word(&mut out, ONES[(bytes[i] - b'0') as usize]);
                    i += 1;
                }
            }
            continue;
        }

        if c >= 0x80 {
            let mut utf_len = 1usize;
            if (c & 0xe0) == 0xc0 {
                utf_len = 2;
            } else if (c & 0xf0) == 0xe0 {
                utf_len = 3;
            } else if (c & 0xf8) == 0xf0 {
                utf_len = 4;
            }
            i += utf_len.min(bytes.len() - i);
            continue;
        }

        out.push(c as char);
        i += 1;
    }

    out
}
