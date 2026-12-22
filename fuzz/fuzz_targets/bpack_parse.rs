#![no_main]

use babelea::bpack::Bpack;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(bp) = Bpack::from_bytes(data.to_vec()) {
        let _ = bp.verify_integrity();
        let n = bp.num_facts().min(16);
        for d in 0..n {
            let _ = bp.fact_tokens(d);
            let _ = bp.fact_title(d);
            let _ = bp.fact_pack_name(d);
        }
    }
});
