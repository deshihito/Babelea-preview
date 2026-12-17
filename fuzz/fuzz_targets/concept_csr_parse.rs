#![no_main]

use babelea::reasoning::concept_csr::{ConceptCsrIndex, ConceptPivotFst};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(fst) = ConceptPivotFst::from_bytes(data) {
        let _ = fst.lookup_exact("babelea");
        let _ = fst.resolve_text_concepts("Babelea concept csr fuzz 日本語");
        let _ = fst.to_bytes();
    }
    if let Ok(idx) = ConceptCsrIndex::from_bytes(data) {
        let _ = idx.num_facts();
        let _ = idx.to_bytes();
    }
});
