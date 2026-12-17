#![no_main]

use babelea::atomize::span_scope::{decode_scope_record_at, decode_scope_section, encode_scope_section};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(records) = decode_scope_section(data) {
        let _ = encode_scope_section(&records);
        let _ = decode_scope_record_at(data, 0);
        if !records.is_empty() {
            let _ = decode_scope_record_at(data, (records.len() - 1) as u32);
        }
        let _ = decode_scope_record_at(data, u32::MAX);
    } else {
        let _ = decode_scope_record_at(data, 0);
        let _ = decode_scope_record_at(data, u32::MAX);
    }
});
