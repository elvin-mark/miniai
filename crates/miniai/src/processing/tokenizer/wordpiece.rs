use super::TextTokenizer;
use std::collections::HashMap;

pub struct WordPieceTokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    pub pad_id: u32,
    pub unk_id: u32,
    pub cls_id: u32,
    pub sep_id: u32,
    pub mask_id: u32,
}

impl WordPieceTokenizer {
    pub fn from_vocab_bytes(buf: &[u8]) -> Self {
        let mut id_to_token = Vec::new();
        let mut token_to_id = HashMap::new();
        let mut pad_id = 0u32;
        let mut unk_id = 100u32;
        let mut cls_id = 101u32;
        let mut sep_id = 102u32;
        let mut mask_id = 103u32;

        let text = String::from_utf8_lossy(buf);
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let id = id_to_token.len() as u32;
            match line {
                "[PAD]" => pad_id = id,
                "[UNK]" => unk_id = id,
                "[CLS]" => cls_id = id,
                "[SEP]" => sep_id = id,
                "[MASK]" => mask_id = id,
                _ => {}
            }
            let s = line.to_owned();
            token_to_id.insert(s.clone(), id);
            id_to_token.push(s);
        }

        Self {
            id_to_token,
            token_to_id,
            pad_id,
            unk_id,
            cls_id,
            sep_id,
            mask_id,
        }
    }

    pub fn set_special_tokens(
        &mut self,
        pad: Option<u32>,
        unk: Option<u32>,
        cls: Option<u32>,
        sep: Option<u32>,
        mask: Option<u32>,
    ) {
        if let Some(v) = pad {
            self.pad_id = v;
        }
        if let Some(v) = unk {
            self.unk_id = v;
        }
        if let Some(v) = cls {
            self.cls_id = v;
        }
        if let Some(v) = sep {
            self.sep_id = v;
        }
        if let Some(v) = mask {
            self.mask_id = v;
        }
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>, max_tokens: usize, add_special: bool) {
        if max_tokens == 0 {
            return;
        }
        if add_special && out.len() < max_tokens {
            out.push(self.cls_id);
        }
        let limit = if add_special {
            max_tokens.saturating_sub(1)
        } else {
            max_tokens
        };

        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut word_buf = String::with_capacity(64);
        let mut sub_buf = String::with_capacity(68);

        while i < bytes.len() && out.len() < limit {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            if bytes[i].is_ascii_punctuation() {
                let s = std::str::from_utf8(&bytes[i..i + 1]).unwrap_or("");
                let pid = self.token_to_id.get(s).copied().unwrap_or(self.unk_id);
                out.push(pid);
                i += 1;
                continue;
            }

            word_buf.clear();
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !bytes[i].is_ascii_punctuation()
            {
                let b = bytes[i];
                if b.is_ascii() {
                    word_buf.push((b.to_ascii_lowercase()) as char);
                    i += 1;
                } else {
                    let rest = &text[i..];
                    if let Some(ch) = rest.chars().next() {
                        for lc in ch.to_lowercase() {
                            word_buf.push(lc);
                        }
                        i += ch.len_utf8();
                    } else {
                        i += 1;
                    }
                }
            }
            if word_buf.is_empty() {
                continue;
            }

            let word_start_len = out.len();
            let mut start = 0usize;
            let mut failed = false;
            while start < word_buf.len() {
                let mut end = word_buf.len();
                let mut matched = None;
                while end > start {
                    if !word_buf.is_char_boundary(end) {
                        end -= 1;
                        continue;
                    }
                    sub_buf.clear();
                    if start > 0 {
                        sub_buf.push_str("##");
                    }
                    sub_buf.push_str(&word_buf[start..end]);
                    if let Some(&tid) = self.token_to_id.get(&sub_buf) {
                        matched = Some(tid);
                        break;
                    }
                    end -= 1;
                }
                match matched {
                    Some(tid) => {
                        if out.len() < limit {
                            out.push(tid);
                        }
                        start = end;
                    }
                    None => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                out.truncate(word_start_len);
                if out.len() < limit {
                    out.push(self.unk_id);
                }
            }
        }

        if add_special && out.len() < max_tokens {
            out.push(self.sep_id);
        }
    }
}

impl TextTokenizer for WordPieceTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_into(text, &mut out, usize::MAX, add_special);
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == self.cls_id || id == self.sep_id || id == self.pad_id {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                if let Some(rest) = tok.strip_prefix("##") {
                    out.push_str(rest);
                } else {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(tok);
                }
            }
        }
        out
    }

    fn decode_piece(&self, id: u32) -> String {
        self.id_to_token
            .get(id as usize)
            .cloned()
            .unwrap_or_default()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
}
