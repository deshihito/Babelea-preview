#![no_main]

use babelea::tokenizer::bvocab::{BvocabCodec, BvocabView};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(view) = BvocabView::from_bytes(data) {
        let _ = view.num_pieces();
        let _ = view.num_merges();
        let _ = view.pre_tokenizer_mode();
        let _ = view.merge_rule(0);
        let mut ids = view.encode_text("Babelea fuzz 日本語 12345!");
        ids.extend_from_slice(&[
            0x00F0_0000,
            0x0010_0042,
            0x0020_1234,
            0x0040_5678,
            0x0050_0001,
            0x0070_00FF,
            0x0090_8888,
            0x00A0_0007,
            0x00F0_0001,
            0x00FF_FFFF,
        ]);
        let _ = view.decode_tokens(&ids);
        let mut stack_buf = [0u8; 64];
        for &t in &ids {
            let _ = view.decode_token_zero_alloc(t, &mut stack_buf);
        }
        let _ = view.to_owned_codec();
    }
    if let Ok(codec) = BvocabCodec::from_bvocab_bytes(data) {
        let ids = codec.encode_text("Babelea fuzz");
        let _ = codec.decode_tokens(&ids);
    }
});
