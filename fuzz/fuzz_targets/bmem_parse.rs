#![no_main]

use babelea::memory::MappedMemoryPack;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(mp) = MappedMemoryPack::from_bytes(data.to_vec()) {
        let _ = mp.verify_integrity();
        let n = mp.num_turns().min(16);
        for ti in 0..n {
            let _ = mp.turn_view(ti);
        }
        let _ = mp.search_bm25("query test", 4);
    }
});
