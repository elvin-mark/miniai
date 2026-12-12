pub mod bpe;
pub mod wordpiece;

pub trait TextTokenizer: Send + Sync {
    fn encode(&self, text: &str, add_special: bool) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn decode_piece(&self, id: u32) -> String;
    fn token_to_id(&self, token: &str) -> Option<u32>;
    fn id_to_token(&self, id: u32) -> Option<&str>;
    fn vocab_size(&self) -> usize;
}
