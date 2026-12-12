use miniai::processing::json::{Value, parse};
use miniai::processing::tokenizer::TextTokenizer;
use miniai::processing::tokenizer::bpe::BpeTokenizer;
use miniai::processing::tokenizer::wordpiece::WordPieceTokenizer;

#[test]
fn test_json_roundtrip() {
    let raw = r#"{"name":"miniai","version":1,"ok":true,"arr":[1,2.5,"hi\n",null]}"#;
    let val = parse(raw).expect("valid json");
    assert_eq!(val.get("name").and_then(Value::as_str), Some("miniai"));
    assert_eq!(val.get("version").and_then(Value::as_i64), Some(1));
    assert_eq!(val.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(val.get("arr").and_then(Value::as_array).map(|a| a.len()), Some(4));

    let serialized = val.to_json_string();
    let reparsed = parse(&serialized).expect("reparsed json");
    assert_eq!(val, reparsed);

    assert!(parse("{\"a\": ").is_err());
    assert!(parse("[1, 2] extra").is_err());
}

#[test]
fn test_wordpiece() {
    let vocab = b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n##s\n!\n";
    let wp = WordPieceTokenizer::from_vocab_bytes(vocab);
    let ids = wp.encode("Hello worlds!", true);
    assert_eq!(ids, vec![2, 5, 6, 7, 8, 3]);
    assert_eq!(wp.decode(&ids), "hello worlds !");
}

#[test]
fn test_bpe_gpt2_and_sentencepiece() {
    let vocab = b"<|endoftext|>\nh\ne\nl\no\nhe\nll\nhello\n\xc4\xa0w\n\xc4\xa0world\n";
    let merges = b"h e\nl l\nhe ll\nhello o\n";
    let bpe = BpeTokenizer::from_buffers(vocab, Some(merges));
    assert!(!bpe.is_sentencepiece());
    assert_eq!(bpe.token_to_id("<|endoftext|>"), Some(0));
    let ids = bpe.encode("h e", false);
    assert!(!ids.is_empty());

    let sp_vocab = b"<s>\n</s>\n\xe2\x96\x81hello\n\xe2\x96\x81world\n";
    let sp = BpeTokenizer::from_buffers(sp_vocab, None);
    assert!(sp.is_sentencepiece());
    let decoded = sp.decode(&[2, 3]);
    assert_eq!(decoded, " hello world");
}
