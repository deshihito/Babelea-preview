#![no_main]

use babelea::tokenizer::bvocab::{BvocabCodec, BvocabView};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(view) = BvocabView::from_bytes(data) {
        let _ = view.num_pieces();
        let _ = view.num_merges();
        let _ = view.pre_tokenizer_mode();
        let _ = view.merge_rule(0);
        let ids = view.encode_text("Babelea fuzz 日本語 12345!");
        let _ = view.decode_tokens(&ids);
        let _ = view.to_owned_codec();
    }
    if let Ok(codec) = BvocabCodec::from_bvocab_bytes(data) {
        let ids = codec.encode_text("Babelea fuzz");
        let _ = codec.decode_tokens(&ids);
    }
});
