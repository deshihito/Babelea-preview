#![no_main]

use babelea::serve::bproof::{BproofCertificate, BproofHeader, BproofSpanDescriptor};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = BproofHeader::from_bytes(data);
    let _ = BproofSpanDescriptor::from_bytes(data);
    if let Ok(cert) = BproofCertificate::from_bytes(data) {
        let _ = cert.to_bytes();
    }
});
