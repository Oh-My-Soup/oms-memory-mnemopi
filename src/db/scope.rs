//! Scope keys and the prompt regions that memory may use.

use oms_contracts::{ExecutionContextScope, PromptRegion};

/// Canonical deterministic scope key string for [`ExecutionContextScope`].
pub fn scope_key(scope: &ExecutionContextScope) -> String {
    scope.scope_key()
}

/// Enforce RFC-0001 §4.4 Slot 2 placement invariant: memory contributions may ONLY target
/// `TurnLocalRecall` or `SessionStartMemory`, NEVER `SystemInstructions` or `ToolDefs`.
pub const fn sanitize_memory_placement(region: PromptRegion) -> PromptRegion {
    match region {
        PromptRegion::SessionStartMemory => PromptRegion::SessionStartMemory,
        PromptRegion::TurnLocalRecall
        | PromptRegion::SystemInstructions
        | PromptRegion::ToolDefs
        | PromptRegion::HistoricalExchanges
        | PromptRegion::VolatileTail
        | PromptRegion::CompactionEpoch => PromptRegion::TurnLocalRecall,
    }
}

pub(crate) fn region_to_db(region: PromptRegion) -> &'static str {
    match sanitize_memory_placement(region) {
        PromptRegion::SessionStartMemory => "session_start_memory",
        _ => "turn_local_recall",
    }
}

pub(crate) fn region_from_db(raw: &str) -> PromptRegion {
    match raw {
        "session_start_memory" => PromptRegion::SessionStartMemory,
        _ => PromptRegion::TurnLocalRecall,
    }
}
