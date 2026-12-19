//! Phase 22 (`v0.7.0`, Epic `#179`): Zero-dependency Pure-Rust integration of
//! [`RNA4219/uketori`](https://github.com/RNA4219/uketori) into Babelea.
//!
//! Unifies Babelea's upstream `.bvocab` v1 tokenizer, `.bsrc` 4 KiB Merkle
//! `BproofCertificate`, and `KvMonotonicSessionLedger` with Uketori's bi-temporal
//! authoritative WAL, `CrossScopeWithholdBase`, `Closure(S) ⊆ S` dependency-closed
//! adaptive rendering, Iterative Dinkelbach `JCA` ordering, `L0..L4` HMAC-attested
//! Two-Phase Delivery receipts, and `L4_CONTEXT_PRESENT` multi-turn survival verification.

#![forbid(unsafe_code)]

pub mod bench8;
pub mod closure_render;
pub mod consumer_adapter;
pub mod context_l4;
pub mod crypto_digest;
pub mod dinkelbach_planner;
pub mod factlog;
pub mod receipt_store;
pub mod scope_governance;
pub mod types;

pub use types::*;
