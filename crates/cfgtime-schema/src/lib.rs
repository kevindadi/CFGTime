//! Shared data model for CFG-first binary analysis.
//!
//! This crate defines the stable IDs, cost/timing records, diagnostics, runtime
//! context records and relation types used by the analyzer and the CFG JSON
//! document. Program analysis metadata is owned by `cfgtime::cfg::ProgramCfg`.

pub mod addr;
pub mod id;
pub mod model;
pub mod timing;

pub use addr::Addr;
pub use id::{
    BlockId, ContextId, EdgeId, FrequencyDomainId, FunctionId, LockEventId, RuntimeId,
    TimingModelId,
};
pub use model::*;
pub use timing::*;
