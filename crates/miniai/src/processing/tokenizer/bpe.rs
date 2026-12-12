use super::TextTokenizer;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const BYTE_TO_UNICODE: [u16; 256] = [
    256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271,
    272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287,
    288,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
     64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,
     80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,
     96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 289,
    290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305,
    306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321,
    322, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 323, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
];

const fn build_unicode_to_byte() -> [i16; 324] {
    let mut table = [-1i16; 324];
    let mut b = 0usize;
    while b < 256 {
        table[BYTE_TO_UNICODE[b] as usize] = b as i16;
        b += 1;
    }
    table
}

const UNICODE_TO_BYTE: [i16; 324] = build_unicode_to_byte();

fn unescape_token(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub struct BpeTokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<String, u32>,
    is_sentencepiece: bool,
}

#[derive(Clone)]
struct BpeNode {
    piece: String,
    prev: isize,
    next: isize,
    generation: u32,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct HeapItem {
    rank: u32,
    left: usize,
    right: usize,
    left_gen: u32,
    right_gen: u32,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank
            .cmp(&other.rank)
            .then_with(|| self.left.cmp(&other.left))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl BpeTokenizer {
    pub fn from_buffers(vocab_buf: &[u8], merges_buf: Option<&[u8]>) -> Self {
        let mut id_to_token = Vec::new();
        let mut token_to_id = HashMap::new();
        let mut sp_space_count = 0usize;
        let mut bl_space_count = 0usize;

        let vocab_str = String::from_utf8_lossy(vocab_buf);
        for line in vocab_str.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let tok = unescape_token(line);
            if !tok.starts_with('<') {
                if tok.starts_with('\u{2581}') {
                    sp_space_count += 1;
                } else if tok.starts_with('\u{0120}') {
                    bl_space_count += 1;
                }
            }
            let id = id_to_token.len() as u32;
            token_to_id.insert(tok.clone(), id);
            id_to_token.push(tok);
        }

        let mut merge_ranks = HashMap::new();
        if let Some(mbuf) = merges_buf {
            let merges_str = String::from_utf8_lossy(mbuf);
            let mut rank = 0u32;
            for line in merges_str.lines() {
                let line = line.trim_end_matches('\r');
                if line.is_empty() || (rank == 0 && line.starts_with("#version:")) {
                    continue;
                }
                let m = unescape_token(line);
                merge_ranks.insert(m, rank);
                rank += 1;
            }
        }

        Self {
            id_to_token,
            token_to_id,
            merge_ranks,
            is_sentencepiece: sp_space_count > bl_space_count,
        }
    }

    pub fn is_sentencepiece(&self) -> bool {
        self.is_sentencepiece
    }

    pub fn encode_clip(&self, text: &str, max_tokens: usize) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(&bos) = self.token_to_id.get("<|startoftext|>") {
            out.push(bos);
        }
        let eos_id = self.token_to_id.get("<|endoftext|>").copied();
        let lower = text.to_lowercase();
        let bytes = lower.as_bytes();
        let mut p = 0usize;

        while p < bytes.len() && out.len() + 1 < max_tokens {
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p >= bytes.len() {
                break;
            }
            if bytes[p..].starts_with(b"<|startoftext|>") {
                p += 15;
                continue;
            }
            if bytes[p..].starts_with(b"<|endoftext|>") {
                p += 13;
                continue;
            }
            let word_start = p;
            let mut word_end = p;
            if bytes[p] == b'\'' {
                if bytes[p..].starts_with(b"'s")
                    || bytes[p..].starts_with(b"'t")
                    || bytes[p..].starts_with(b"'m")
                    || bytes[p..].starts_with(b"'d")
                {
                    word_end = p + 2;
                } else if bytes[p..].starts_with(b"'re")
                    || bytes[p..].starts_with(b"'ve")
                    || bytes[p..].starts_with(b"'ll")
                {
                    word_end = p + 3;
                } else {
                    word_end = p + 1;
                }
            } else if bytes[p].is_ascii_alphanumeric() || bytes[p] >= 0x80 {
                while word_end < bytes.len()
                    && (bytes[word_end].is_ascii_alphanumeric() || bytes[word_end] >= 0x80)
                {
                    word_end += 1;
                }
            } else {
                while word_end < bytes.len()
                    && !bytes[word_end].is_ascii_alphanumeric()
                    && !bytes[word_end].is_ascii_whitespace()
                    && bytes[word_end] != b'\''
                    && bytes[word_end] < 0x80
                {
                    word_end += 1;
                }
            }
            p = word_end;
            let word = String::from_utf8_lossy(&bytes[word_start..word_end]);
            let mut pieces: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            if let Some(last) = pieces.last_mut() {
                last.push_str("</w>");
            }
            while pieces.len() > 1 {
                let mut best_idx = None;
                let mut best_rank = u32::MAX;
                for i in 0..pieces.len() - 1 {
                    let pair = format!("{} {}", pieces[i], pieces[i + 1]);
                    if let Some(&rank) = self.merge_ranks.get(&pair)
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", pieces[idx], pieces[idx + 1]);
                pieces[idx] = merged;
                pieces.remove(idx + 1);
            }
            for piece in pieces {
                if out.len() + 1 >= max_tokens {
                    break;
                }
                if let Some(&tid) = self.token_to_id.get(&piece) {
                    out.push(tid);
                }
            }
        }
        if let Some(eos) = eos_id
            && out.len() < max_tokens
        {
            out.push(eos);
        }
        out
    }

    fn encode_bpe_piece(&self, chunk: &[u8], out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut nodes: Vec<BpeNode> = Vec::new();
        if self.is_sentencepiece {
            let s = String::from_utf8_lossy(chunk);
            for ch in s.chars() {
                let mut piece = String::new();
                piece.push(ch);
                let idx = nodes.len();
                nodes.push(BpeNode {
                    piece,
                    prev: idx as isize - 1,
                    next: (idx + 1) as isize,
                    generation: 0,
                    alive: true,
                });
            }
        } else {
            for (idx, &b) in chunk.iter().enumerate() {
                let cp = BYTE_TO_UNICODE[b as usize] as u32;
                let mut piece = String::new();
                if let Some(ch) = char::from_u32(cp) {
                    piece.push(ch);
                }
                nodes.push(BpeNode {
                    piece,
                    prev: idx as isize - 1,
                    next: (idx + 1) as isize,
                    generation: 0,
                    alive: true,
                });
            }
        }

        if nodes.is_empty() {
            return;
        }
        nodes.last_mut().unwrap().next = -1;

        if !self.merge_ranks.is_empty() && nodes.len() > 1 {
            let mut heap: BinaryHeap<Reverse<HeapItem>> = BinaryHeap::new();
            let mut pair_buf = String::with_capacity(64);

            let maybe_push = |left: isize,
                              right: isize,
                              nodes: &[BpeNode],
                              pair_buf: &mut String,
                              heap: &mut BinaryHeap<Reverse<HeapItem>>| {
                if left < 0 || right < 0 {
                    return;
                }
                let l = left as usize;
                let r = right as usize;
                if !nodes[l].alive || !nodes[r].alive {
                    return;
                }
                pair_buf.clear();
                pair_buf.push_str(&nodes[l].piece);
                pair_buf.push(' ');
                pair_buf.push_str(&nodes[r].piece);
                if let Some(&rank) = self.merge_ranks.get(pair_buf.as_str()) {
                    heap.push(Reverse(HeapItem {
                        rank,
                        left: l,
                        right: r,
                        left_gen: nodes[l].generation,
                        right_gen: nodes[r].generation,
                    }));
                }
            };

            for i in 0..nodes.len() - 1 {
                maybe_push(i as isize, (i + 1) as isize, &nodes, &mut pair_buf, &mut heap);
            }

            while let Some(Reverse(top)) = heap.pop() {
                let l = top.left;
                let r = top.right;
                if !nodes[l].alive || !nodes[r].alive {
                    continue;
                }
                if nodes[l].next != r as isize || nodes[r].prev != l as isize {
                    continue;
                }
                if nodes[l].generation != top.left_gen || nodes[r].generation != top.right_gen {
                    continue;
                }
                let r_piece = nodes[r].piece.clone();
                let next_r = nodes[r].next;
                nodes[l].piece.push_str(&r_piece);
                nodes[l].generation += 1;
                nodes[l].next = next_r;
                if next_r >= 0 {
                    nodes[next_r as usize].prev = l as isize;
                }
                nodes[r].alive = false;
                nodes[r].prev = -1;
                nodes[r].next = -1;
                nodes[r].generation += 1;

                let prev_l = nodes[l].prev;
                maybe_push(prev_l, l as isize, &nodes, &mut pair_buf, &mut heap);
                maybe_push(l as isize, next_r, &nodes, &mut pair_buf, &mut heap);
            }
        }

        let mut curr = 0isize;
        while curr >= 0 {
            let idx = curr as usize;
            if nodes[idx].alive
                && let Some(&tid) = self.token_to_id.get(&nodes[idx].piece)
            {
                out.push(tid);
            }
            curr = nodes[idx].next;
        }
    }

    fn encode_chunk_with_mode(&self, chunk: &[u8], out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }

        if self.is_sentencepiece {
            let mut pos = 0usize;
            while pos < chunk.len() {
                let sub_start = pos;
                if chunk[pos] == b'\n' || chunk[pos] == b'\r' {
                    while pos < chunk.len()
                        && (chunk[pos] == b'\n' || chunk[pos] == b'\r')
                        && (pos - sub_start) < 64
                    {
                        pos += 1;
                    }
                    self.encode_bpe_piece(&chunk[sub_start..pos], out);
                    continue;
                }
                if chunk[pos] == b' ' {
                    if pos + 1 < chunk.len() && chunk[pos + 1] == b' ' {
                        while pos < chunk.len() && chunk[pos] == b' ' && (pos - sub_start) < 32 {
                            pos += 1;
                        }
                    } else {
                        pos += 1;
                        while pos < chunk.len()
                            && chunk[pos] != b' '
                            && chunk[pos] != b'\n'
                            && chunk[pos] != b'\r'
                            && (pos - sub_start) < 128
                        {
                            pos += 1;
                        }
                        if pos < chunk.len() && (pos - sub_start) >= 128 {
                            let mut bt = pos;
                            while bt > sub_start + 1 && (chunk[bt] & 0xC0) == 0x80 {
                                bt -= 1;
                            }
                            if bt > sub_start {
                                pos = bt;
                            }
                        }
                    }
                } else {
                    while pos < chunk.len()
                        && chunk[pos] != b' '
                        && chunk[pos] != b'\n'
                        && chunk[pos] != b'\r'
                        && (pos - sub_start) < 128
                    {
                        pos += 1;
                    }
                    if pos < chunk.len() && (pos - sub_start) >= 128 {
                        let mut bt = pos;
                        while bt > sub_start + 1 && (chunk[bt] & 0xC0) == 0x80 {
                            bt -= 1;
                        }
                        if bt > sub_start {
                            pos = bt;
                        }
                    }
                }
                let sub = &chunk[sub_start..pos];
                if sub.is_empty() {
                    break;
                }
                let mut sp_buf = Vec::with_capacity(sub.len() * 3);
                for &b in sub {
                    if b == b' ' {
                        sp_buf.extend_from_slice(&[0xE2, 0x96, 0x81]);
                    } else {
                        sp_buf.push(b);
                    }
                }
                self.encode_bpe_piece(&sp_buf, out);
            }
            return;
        }

        // Standard GPT-2 pre-tokenization
        let mut pos = 0usize;
        while pos < chunk.len() {
            let sub_start = pos;
            let mut sub_len = 0usize;

            let apo_len = if chunk[pos] == b'\'' {
                1
            } else if chunk[pos] == 0xE2
                && pos + 2 < chunk.len()
                && chunk[pos + 1] == 0x80
                && chunk[pos + 2] == 0x99
            {
                3
            } else {
                0
            };

            if apo_len > 0 && pos + apo_len < chunk.len() {
                let c1 = chunk[pos + apo_len].to_ascii_lowercase();
                if matches!(c1, b's' | b't' | b'm' | b'd')
                    && (pos + apo_len + 1 == chunk.len()
                        || !chunk[pos + apo_len + 1].is_ascii_alphabetic())
                {
                    sub_len = apo_len + 1;
                } else if pos + apo_len + 1 < chunk.len() {
                    let c2 = chunk[pos + apo_len + 1].to_ascii_lowercase();
                    if (matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')))
                        && (pos + apo_len + 2 == chunk.len()
                            || !chunk[pos + apo_len + 2].is_ascii_alphabetic())
                    {
                        sub_len = apo_len + 2;
                    }
                }
            }

            if sub_len == 0 {
                if chunk[pos] == b' ' {
                    if pos + 1 < chunk.len()
                        && !matches!(chunk[pos + 1], b' ' | b'\n' | b'\r' | b'\t')
                    {
                        let mut i = pos + 1;
                        if chunk[i].is_ascii_alphabetic() || chunk[i] >= 128 {
                            while i < chunk.len()
                                && (chunk[i].is_ascii_alphabetic() || chunk[i] >= 128)
                                && (i - pos) < 128
                            {
                                i += 1;
                            }
                            if i < chunk.len() && (i - pos) >= 128 {
                                let mut bt = i;
                                while bt > pos + 1 && (chunk[bt] & 0xC0) == 0x80 {
                                    bt -= 1;
                                }
                                if bt > pos + 1 {
                                    i = bt;
                                }
                            }
                        } else if chunk[i].is_ascii_digit() {
                            while i < chunk.len() && chunk[i].is_ascii_digit() && (i - pos) < 64 {
                                i += 1;
                            }
                        } else {
                            while i < chunk.len()
                                && !chunk[i].is_ascii_whitespace()
                                && !chunk[i].is_ascii_alphanumeric()
                                && chunk[i] < 128
                                && chunk[i] != b'\''
                                && (i - pos) < 64
                            {
                                i += 1;
                            }
                        }
                        sub_len = i - pos;
                    } else {
                        let mut i = pos;
                        while i < chunk.len() && chunk[i].is_ascii_whitespace() && (i - pos) < 64
                        {
                            i += 1;
                        }
                        sub_len = i - pos;
                    }
                } else if chunk[pos] == b'\n' || chunk[pos] == b'\r' {
                    let mut i = pos;
                    while i < chunk.len()
                        && (chunk[i] == b'\n' || chunk[i] == b'\r')
                        && (i - pos) < 64
                    {
                        i += 1;
                    }
                    sub_len = i - pos;
                } else if chunk[pos].is_ascii_alphabetic() || chunk[pos] >= 128 {
                    let mut i = pos;
                    while i < chunk.len()
                        && (chunk[i].is_ascii_alphabetic() || chunk[i] >= 128)
                        && (i - pos) < 128
                    {
                        i += 1;
                    }
                    if i < chunk.len() && (i - pos) >= 128 {
                        let mut bt = i;
                        while bt > pos && (chunk[bt] & 0xC0) == 0x80 {
                            bt -= 1;
                        }
                        if bt > pos {
                            i = bt;
                        }
                    }
                    sub_len = i - pos;
                } else if chunk[pos].is_ascii_digit() {
                    let mut i = pos;
                    while i < chunk.len() && chunk[i].is_ascii_digit() && (i - pos) < 64 {
                        i += 1;
                    }
                    sub_len = i - pos;
                } else {
                    let mut i = pos;
                    while i < chunk.len()
                        && !chunk[i].is_ascii_whitespace()
                        && !chunk[i].is_ascii_alphanumeric()
                        && chunk[i] < 128
                        && chunk[i] != b'\''
                        && (i - pos) < 64
                    {
                        i += 1;
                    }
                    sub_len = i - pos;
                }
            }

            if sub_len == 0 {
                sub_len = 1;
            }
            self.encode_bpe_piece(&chunk[sub_start..sub_start + sub_len], out);
            pos += sub_len;
        }
    }

    pub fn encode_with_options(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let bos_id = ["<|startoftranscript|>", "<|endoftext|>", "<bos>", "<s>"]
            .iter()
            .find_map(|s| self.token_to_id.get(*s).copied());
        let eos_id = ["<|endoftext|>", "<eos>", "</s>"]
            .iter()
            .find_map(|s| self.token_to_id.get(*s).copied());

        if add_bos && let Some(id) = bos_id {
            out.push(id);
        }

        let bytes = text.as_bytes();
        let mut p = 0usize;
        let mut chunk_start = 0usize;
        while p < bytes.len() {
            if bytes[p] == b'<'
                && let Some(rel_end) = bytes[p..].iter().position(|&b| b == b'>')
                && rel_end + 1 < 64
                && let Ok(spec) = std::str::from_utf8(&bytes[p..p + rel_end + 1])
                && let Some(&tid) = self.token_to_id.get(spec)
            {
                if p > chunk_start {
                    self.encode_chunk_with_mode(&bytes[chunk_start..p], &mut out);
                }
                out.push(tid);
                p += rel_end + 1;
                chunk_start = p;
                continue;
            }
            p += 1;
        }
        if p > chunk_start {
            self.encode_chunk_with_mode(&bytes[chunk_start..p], &mut out);
        }

        if add_eos && let Some(id) = eos_id {
            out.push(id);
        }
        out
    }

    pub fn decode_piece_bytes(&self, piece: &str) -> Vec<u8> {
        if piece.starts_with('<') && piece.ends_with('>') && piece.len() >= 2 {
            if piece.len() == 6
                && (piece.starts_with("<0x") || piece.starts_with("<0X"))
                && let Ok(byte_val) = u8::from_str_radix(&piece[3..5], 16)
            {
                return if byte_val == 0 {
                    Vec::new()
                } else {
                    vec![byte_val]
                };
            }
            let is_pipe_special =
                piece.len() >= 4 && piece.as_bytes()[1] == b'|' && piece.as_bytes()[piece.len() - 2] == b'|';
            let is_std_special = matches!(
                piece,
                "<s>" | "</s>" | "<unk>" | "<pad>" | "<bos>" | "<eos>" | "<mask>" | "<|turn>" | "<turn|>"
            );
            if is_pipe_special || is_std_special {
                return Vec::new();
            }
        }

        let use_byte_map = !self.is_sentencepiece;
        let mut out = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            let cp = ch as u32;
            if cp == 0x2581 {
                out.push(b' ');
            } else if use_byte_map && (cp as usize) < UNICODE_TO_BYTE.len() {
                let b = UNICODE_TO_BYTE[cp as usize];
                if b >= 0 {
                    out.push(b as u8);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }
}

impl TextTokenizer for BpeTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        self.encode_with_options(text, add_special, false)
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(piece) = self.id_to_token.get(id as usize) {
                bytes.extend_from_slice(&self.decode_piece_bytes(piece));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_piece(&self, id: u32) -> String {
        let Some(piece) = self.id_to_token.get(id as usize) else {
            return String::new();
        };
        let bytes = self.decode_piece_bytes(piece);
        String::from_utf8_lossy(&bytes).into_owned()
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
