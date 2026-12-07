//! Runtime API recognition rules.
//!
//! Rules match resolved callee functions by demangled Rust path (or raw runtime
//! hook symbol). Rust symbols are normalized by removing `[crate-hash]`
//! segments so a rule can say `embassy_executor::...` regardless of the
//! toolchain hash.
//!
//! Rust's monomorphized spawn symbols carry the future type as their first
//! generic argument, e.g.
//!
//! ```text
//! <embassy_executor::spawner::Spawner>::spawn::<app::sensor_task::{closure#0}>
//! ```
//!
//! [`extract_first_generic_arg`] recovers that type, which can then be matched
//! to the task poll function emitted by the compiler.

use cfgtime_schema::{AwaitKind, Confidence, Function, LockKind, LockOperation, SpawnKind};

/// Runtime operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuleOp {
    /// Creates a new thread/task/context.
    Spawn,
    /// Async await.
    Await,
    /// Lock/semaphore operation.
    Lock,
}

/// Lock metadata attached to a [`RuleOp::Lock`] rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockSpec {
    /// Lock class.
    pub kind: LockKind,
    /// Acquire/try-acquire/release operation.
    pub operation: LockOperation,
}

/// How a rule matches a callee function.
#[derive(Debug, Clone, Copy)]
pub enum Matcher {
    /// Exact raw symbol name.
    RawExact(&'static str),
    /// Raw symbol name contains the pattern.
    RawContains(&'static str),
    /// Normalized demangled name contains the pattern.
    DemangledContains(&'static str),
    /// Normalized demangled name contains every pattern.
    DemangledContainsAll(&'static [&'static str]),
}

/// One runtime API rule.
#[derive(Debug, Clone, Copy)]
pub struct Rule {
    /// Runtime identifier, for example `rust-embassy`.
    pub runtime: &'static str,
    /// Human-readable API name.
    pub api: &'static str,
    /// Operation kind.
    pub op: RuleOp,
    /// Spawn kind for `Spawn` rules.
    pub spawn_kind: SpawnKind,
    /// Await kind for `Await` rules.
    pub await_kind: AwaitKind,
    /// Matcher.
    pub matcher: Matcher,
    /// Confidence in the classification.
    pub confidence: Confidence,
    /// Whether the callee's first generic argument is a closure/future type
    /// that may name the spawned body.
    pub closure_generic: bool,
    /// Ignore calls made from inside the runtime implementation itself. This
    /// prevents double-reporting a public spawn API and its internal
    /// implementation layer.
    pub filter_runtime_caller: bool,
    /// Lock/semaphore classification for [`RuleOp::Lock`].
    pub lock: Option<LockSpec>,
}

const fn spawn(
    runtime: &'static str,
    api: &'static str,
    spawn_kind: SpawnKind,
    matcher: Matcher,
    confidence: Confidence,
    closure_generic: bool,
    filter_runtime_caller: bool,
) -> Rule {
    Rule {
        runtime,
        api,
        op: RuleOp::Spawn,
        spawn_kind,
        await_kind: AwaitKind::Unknown,
        matcher,
        confidence,
        closure_generic,
        filter_runtime_caller,
        lock: None,
    }
}

const fn await_rule(
    runtime: &'static str,
    api: &'static str,
    await_kind: AwaitKind,
    matcher: Matcher,
    confidence: Confidence,
    filter_runtime_caller: bool,
) -> Rule {
    Rule {
        runtime,
        api,
        op: RuleOp::Await,
        spawn_kind: SpawnKind::Unknown,
        await_kind,
        matcher,
        confidence,
        closure_generic: false,
        filter_runtime_caller,
        lock: None,
    }
}

const fn lock(
    runtime: &'static str,
    api: &'static str,
    kind: LockKind,
    operation: LockOperation,
    matcher: Matcher,
    confidence: Confidence,
    filter_runtime_caller: bool,
) -> Rule {
    Rule {
        runtime,
        api,
        op: RuleOp::Lock,
        spawn_kind: SpawnKind::Unknown,
        await_kind: AwaitKind::Unknown,
        matcher,
        confidence,
        closure_generic: false,
        filter_runtime_caller,
        lock: Some(LockSpec { kind, operation }),
    }
}

static RULES: &[Rule] = &[
    // ---- Rust embedded runtimes (no_std) --------------------------------
    spawn(
        "rust-embassy",
        "embassy::Spawner::spawn",
        SpawnKind::AsyncTask,
        Matcher::DemangledContains("embassy_executor::Spawner>::spawn::<"),
        Confidence::Medium,
        true,
        false,
    ),
    spawn(
        "rust-embassy",
        "embassy::Spawner::spawn",
        SpawnKind::AsyncTask,
        Matcher::DemangledContainsAll(&["embassy_executor::", "Spawner>::spawn::<"]),
        Confidence::Medium,
        true,
        false,
    ),
    await_rule(
        "rust-embassy",
        "embassy::Task::poll",
        AwaitKind::JoinHandle,
        Matcher::DemangledContainsAll(&["embassy_executor::task::Task", "::poll"]),
        Confidence::Low,
        true,
    ),
    spawn(
        "rust-rtic",
        "rtic::spawn",
        SpawnKind::ExecutorTask,
        Matcher::DemangledContainsAll(&["rtic::", "spawn"]),
        Confidence::Medium,
        true,
        true,
    ),
    // ---- Rust no_std synchronization primitives -------------------------
    lock(
        "rust-critical-section",
        "critical_section::acquire",
        LockKind::Other,
        LockOperation::Acquire,
        Matcher::DemangledContains("critical_section::acquire"),
        Confidence::High,
        true,
    ),
    lock(
        "rust-critical-section",
        "critical_section::acquire",
        LockKind::Other,
        LockOperation::Acquire,
        Matcher::RawExact("_critical_section_1_0_acquire"),
        Confidence::High,
        true,
    ),
    lock(
        "rust-critical-section",
        "critical_section::release",
        LockKind::Other,
        LockOperation::Release,
        Matcher::DemangledContains("critical_section::release"),
        Confidence::High,
        true,
    ),
    lock(
        "rust-critical-section",
        "critical_section::release",
        LockKind::Other,
        LockOperation::Release,
        Matcher::RawExact("_critical_section_1_0_release"),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::Mutex::try_lock",
        LockKind::Mutex,
        LockOperation::TryAcquire,
        Matcher::DemangledContainsAll(&["embassy_sync::mutex::Mutex", ">::try_lock"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::Mutex::lock",
        LockKind::Mutex,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["embassy_sync::mutex::Mutex", ">::lock"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::MutexGuard::drop",
        LockKind::Mutex,
        LockOperation::Release,
        Matcher::DemangledContainsAll(&["embassy_sync::mutex::MutexGuard", "Drop>::drop"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::BlockingMutex::lock",
        LockKind::Mutex,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["embassy_sync::blocking_mutex::BlockingMutex", ">::lock"]),
        Confidence::Medium,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::Semaphore::try_acquire",
        LockKind::Semaphore,
        LockOperation::TryAcquire,
        Matcher::DemangledContainsAll(&["embassy_sync::semaphore::", "::try_acquire"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::Semaphore::acquire",
        LockKind::Semaphore,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["embassy_sync::semaphore::", "::acquire"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-embassy-sync",
        "embassy_sync::Semaphore::release",
        LockKind::Semaphore,
        LockOperation::Release,
        Matcher::DemangledContainsAll(&["embassy_sync::semaphore::", "::release"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::Mutex::try_lock",
        LockKind::SpinLock,
        LockOperation::TryAcquire,
        Matcher::DemangledContainsAll(&["spin::mutex::", "Mutex", ">::try_lock"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::Mutex::lock",
        LockKind::SpinLock,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["spin::mutex::", "Mutex", ">::lock"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::MutexGuard::drop",
        LockKind::SpinLock,
        LockOperation::Release,
        Matcher::DemangledContainsAll(&["spin::mutex::", "MutexGuard", "Drop>::drop"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::RwLock::try_read",
        LockKind::RwLockRead,
        LockOperation::TryAcquire,
        Matcher::DemangledContainsAll(&["spin::rwlock::RwLock", ">::try_read"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::RwLock::read",
        LockKind::RwLockRead,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["spin::rwlock::RwLock", ">::read"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::RwLock::try_write",
        LockKind::RwLockWrite,
        LockOperation::TryAcquire,
        Matcher::DemangledContainsAll(&["spin::rwlock::RwLock", ">::try_write"]),
        Confidence::High,
        true,
    ),
    lock(
        "rust-spin",
        "spin::RwLock::write",
        LockKind::RwLockWrite,
        LockOperation::Acquire,
        Matcher::DemangledContainsAll(&["spin::rwlock::RwLock", ">::write"]),
        Confidence::High,
        true,
    ),
];

/// Matches a callee function against the rule database.
#[must_use]
pub fn match_function(function: &Function) -> Option<&'static Rule> {
    let primary = normalize_crate_hashes(&function.primary_name);
    let demangled = function
        .demangled_name
        .as_deref()
        .map(normalize_crate_hashes);
    RULES
        .iter()
        .find(|rule| rule.matches(function, &primary, demangled.as_deref()))
}

impl Rule {
    fn matches(&self, function: &Function, primary: &str, demangled: Option<&str>) -> bool {
        match self.matcher {
            Matcher::RawExact(name) => {
                primary == name || function.symbols.iter().any(|symbol| symbol == name)
            }
            Matcher::RawContains(needle) => {
                primary.contains(needle)
                    || function
                        .symbols
                        .iter()
                        .any(|symbol| symbol.contains(needle))
            }
            _ => {
                self.matches_demangled(primary)
                    || demangled.is_some_and(|name| self.matches_demangled(name))
            }
        }
    }

    fn matches_demangled(&self, name: &str) -> bool {
        match self.matcher {
            Matcher::DemangledContains(needle) => name.contains(needle),
            Matcher::DemangledContainsAll(needles) => {
                needles.iter().all(|needle| name.contains(needle))
            }
            Matcher::RawExact(_) | Matcher::RawContains(_) => false,
        }
    }
}

/// Matches an already-demangled function name against the rule database.
#[must_use]
pub fn match_demangled_name(name: &str) -> Option<&'static Rule> {
    let normalized = normalize_crate_hashes(name);
    RULES
        .iter()
        .find(|rule| rule.matches_demangled(&normalized))
}

/// Matches an inlined subroutine by its demangled name and raw linkage name.
///
/// Demangled rules are tried first. Raw matchers are needed for C++ inline
/// frames whose Itanium symbol is not demangled by the lightweight display
/// name path.
#[must_use]
pub fn match_inline_names(name: &str, raw_linkage: Option<&str>) -> Option<&'static Rule> {
    let normalized = normalize_crate_hashes(name);
    RULES.iter().find(|rule| {
        rule.matches_demangled(&normalized)
            || raw_linkage.is_some_and(|raw| match rule.matcher {
                Matcher::RawExact(expected) => raw == expected,
                Matcher::RawContains(needle) => raw.contains(needle),
                Matcher::DemangledContains(_) | Matcher::DemangledContainsAll(_) => false,
            })
    })
}

/// Removes rustc-demangle crate-hash segments such as `[f9fb83b88fa27b65]`.
#[must_use]
pub fn normalize_crate_hashes(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut chars = name.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        if character == '['
            && let Some(close) = name[index + 1..].find(']')
        {
            let content = &name[index + 1..index + 1 + close];
            if content.len() >= 8 && content.chars().all(|c| c.is_ascii_hexdigit()) {
                let end = index + 1 + close;
                while let Some(&(next_index, _)) = chars.peek() {
                    if next_index <= end {
                        chars.next();
                    } else {
                        break;
                    }
                }
                continue;
            }
        }
        out.push(character);
    }
    out
}

/// Returns true when a function is known by Rust `no_std` or LLVM runtime
/// convention not to return to its caller.
///
/// This is deliberately a name-based classification: it covers Rust panic entry
/// points, allocation error hooks, and compiler runtime abort hooks. Functions
/// that merely contain a halt loop are classified from their recovered
/// control-flow graph instead.
#[must_use]
pub fn is_noreturn_name(name: &str) -> bool {
    let normalized = normalize_crate_hashes(name);
    // Rust monomorphized names end in `::<...>`; drop that suffix before
    // taking the final path component so `begin_panic::<&str>` still matches.
    let path = normalized
        .split("::<")
        .next()
        .unwrap_or(normalized.as_str());
    let bare = path
        .rsplit("::")
        .next()
        .unwrap_or(path)
        .split('<')
        .next()
        .unwrap_or(path)
        .split('(')
        .next()
        .unwrap_or(path)
        .trim();
    let namespaced = normalized.contains("::");

    if !namespaced
        && matches!(
            bare,
            "abort"
                | "_abort"
                | "__rust_start_panic"
                | "rust_begin_unwind"
                | "rust_panic"
                | "__rust_alloc_error_handler"
                | "__rg_oom"
        )
    {
        return true;
    }

    if normalized.contains("::panicking::")
        && (bare.starts_with("panic")
            || bare.starts_with("begin_panic")
            || bare.starts_with("rust_panic")
            || bare == "assert_failed")
    {
        return true;
    }
    if normalized.contains("::intrinsics::") && matches!(bare, "abort" | "unreachable") {
        return true;
    }
    if normalized.contains("::hint::") && bare == "unreachable_unchecked" {
        return true;
    }
    if normalized.contains("::alloc::")
        && matches!(bare, "handle_alloc_error" | "capacity_overflow")
    {
        return true;
    }
    if (normalized.contains("::option::") || normalized.contains("::result::"))
        && bare == "unwrap_failed"
    {
        return true;
    }
    if normalized.contains("::slice::index::")
        && bare.starts_with("slice_")
        && bare.ends_with("_fail")
    {
        return true;
    }
    if normalized.contains("::str::") && bare == "slice_error_fail" {
        return true;
    }
    false
}

/// Extracts the first generic argument from a demangled Rust function symbol.
///
/// For `<embassy_executor::spawner::Spawner>::spawn::<app::sensor_task>`
/// this returns `app::sensor_task`.
#[must_use]
pub fn extract_first_generic_arg(name: &str) -> Option<String> {
    let normalized = normalize_crate_hashes(name);
    let start = normalized.rfind("::<")? + 3;
    let mut depth = 1usize;
    let mut end = None;
    for (offset, character) in normalized[start..].char_indices() {
        match character {
            '<' => depth += 1,
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end = Some(start + offset);
                    break;
                }
            }
            ',' if depth == 1 => {
                end = Some(start + offset);
                break;
            }
            _ => {}
        }
    }
    let candidate = normalized[start..end?].trim();
    if candidate.is_empty() || candidate == "()" {
        None
    } else {
        Some(candidate.to_owned())
    }
}

/// Whether a function belongs to the Rust runtime implementation.
///
/// Calls originating inside these crates are ignored so a public runtime API
/// is not also reported as its internal implementation layer. User Embassy tasks
/// stored inside `embassy_executor::raw::TaskStorage<user_crate::...>` are not
/// treated as runtime-internal unless their generic future type is runtime-internal.
#[must_use]
pub fn is_runtime_internal(name: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "core::",
        "alloc::",
        "embassy_executor::",
        "rtic::",
        "futures_",
        "critical_section::",
        "embassy_sync::",
        "spin::",
    ];
    let normalized = normalize_crate_hashes(name);
    let mut normalized = normalized.trim();
    loop {
        let trimmed = normalized
            .trim_start_matches(|character: char| {
                character == '<' || character == '&' || character.is_whitespace()
            })
            .trim();
        let trimmed = trimmed.strip_prefix("mut ").unwrap_or(trimmed).trim();
        if trimmed == normalized {
            break;
        }
        normalized = trimmed;
    }
    if let Some(rest) = normalized.strip_prefix("embassy_executor::raw::TaskStorage<")
        && let Some(end) = matching_angle_bracket_end(rest)
    {
        let inner = rest[..end].trim();
        if inner != "..." && !is_runtime_internal(inner) {
            return false;
        }
    }
    PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
}

fn matching_angle_bracket_end(rest: &str) -> Option<usize> {
    let mut depth = 1usize;
    for (offset, ch) in rest.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(offset);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        RuleOp, extract_first_generic_arg, is_noreturn_name, is_runtime_internal, match_function,
        normalize_crate_hashes,
    };
    use cfgtime_schema::{
        Addr, Function, FunctionId, FunctionKind, Language, LockKind, LockOperation, SpawnKind,
    };
    use std::collections::BTreeMap;

    fn function(primary: &str, symbols: &[&str], language: Language) -> Function {
        Function {
            id: FunctionId::new("fn:0x1000"),
            primary_name: primary.to_owned(),
            demangled_name: Some(primary.to_owned()),
            symbols: symbols.iter().map(|symbol| (*symbol).to_owned()).collect(),
            language,
            address: Addr::new(0x1000),
            size: 0,
            section: Some(".text".to_owned()),
            kind: FunctionKind::Normal,
            blocks: Vec::new(),
            timing: None,
            source: None,
            inline_sites: Vec::new(),
            ext: BTreeMap::new(),
        }
    }

    #[test]
    fn normalizes_crate_hashes() {
        assert_eq!(
            normalize_crate_hashes(
                "<embassy_executor[3333333333333333]::spawner::Spawner>::spawn::<app[0123456789abcdef]::sensor_task::{closure#0}>"
            ),
            "<embassy_executor::spawner::Spawner>::spawn::<app::sensor_task::{closure#0}>"
        );
    }

    #[test]
    fn extracts_closure_type() {
        assert_eq!(
            extract_first_generic_arg(
                "<embassy_executor::spawner::Spawner>::spawn::<app::sensor_task::{closure#0}>"
            )
            .as_deref(),
            Some("app::sensor_task::{closure#0}")
        );
        assert_eq!(
            extract_first_generic_arg(
                "<embassy_executor::spawner::Spawner>::spawn::<app::monitor_task>"
            )
            .as_deref(),
            Some("app::monitor_task")
        );
    }

    #[test]
    fn matches_embedded_rust_spawns_only() {
        let embassy = function(
            "<embassy_executor[3333333333333333]::spawner::Spawner>::spawn::<app::sensor_task::{closure#0}>",
            &["_R..."],
            Language::Rust,
        );
        let rule = match_function(&embassy).expect("Embassy spawner rule");
        assert_eq!(rule.runtime, "rust-embassy");
        assert_eq!(rule.op, RuleOp::Spawn);
        assert_eq!(rule.spawn_kind, SpawnKind::AsyncTask);

        let rtic = function(
            "rtic[4444444444444444]::spawn::<app::sensor_task>",
            &["_R..."],
            Language::Rust,
        );
        let rule = match_function(&rtic).expect("RTIC spawn rule");
        assert_eq!(rule.runtime, "rust-rtic");
        assert_eq!(rule.op, RuleOp::Spawn);

        let std_thread = function(
            "std[f9fb83b88fa27b65]::thread::functions::spawn::<app[0123456789abcdef]::main::{closure#0}, ()>",
            &["_RINvNtNtNtCslsElW4ClnEv_3std6thread...E"],
            Language::Rust,
        );
        assert!(
            match_function(&std_thread).is_none(),
            "std::thread is outside the supported no_std Rust profile"
        );
        let tokio = function(
            "tokio[2222222222222222]::task::spawn::<app::main::{closure#0}>",
            &["_R..."],
            Language::Rust,
        );
        assert!(
            match_function(&tokio).is_none(),
            "tokio is outside the supported no_std Rust profile"
        );
    }

    #[test]
    fn matches_rust_no_std_lock_rules() {
        let cs_acq = function(
            "critical_section[1234abcd]::acquire",
            &["_critical_section_1_0_acquire"],
            Language::Rust,
        );
        let rule = match_function(&cs_acq).expect("critical-section acquire rule");
        assert_eq!(rule.runtime, "rust-critical-section");
        assert_eq!(rule.op, RuleOp::Lock);
        assert_eq!(rule.lock.map(|lock| lock.kind), Some(LockKind::Other));
        assert_eq!(
            rule.lock.map(|lock| lock.operation),
            Some(LockOperation::Acquire)
        );

        let cs_raw = function(
            "_critical_section_1_0_release",
            &["_critical_section_1_0_release"],
            Language::Unknown,
        );
        let rule = match_function(&cs_raw).expect("critical-section release rule");
        assert_eq!(rule.op, RuleOp::Lock);
        assert_eq!(
            rule.lock.map(|lock| lock.operation),
            Some(LockOperation::Release)
        );

        let embassy_mutex = function(
            "<embassy_sync[1122334455667788]::mutex::Mutex<embassy_sync::blocking_mutex::raw::NoopRawMutex, u32>>::lock",
            &["_R..."],
            Language::Rust,
        );
        let rule = match_function(&embassy_mutex).expect("embassy-sync Mutex::lock rule");
        assert_eq!(rule.runtime, "rust-embassy-sync");
        assert_eq!(rule.lock.map(|lock| lock.kind), Some(LockKind::Mutex));
        assert_eq!(
            rule.lock.map(|lock| lock.operation),
            Some(LockOperation::Acquire)
        );

        let spin_lock = function(
            "<spin[aaaa11112222bbbb]::mutex::Mutex<u32>>::lock",
            &["_R..."],
            Language::Rust,
        );
        let rule = match_function(&spin_lock).expect("spin Mutex::lock rule");
        assert_eq!(rule.runtime, "rust-spin");
        assert_eq!(rule.lock.map(|lock| lock.kind), Some(LockKind::SpinLock));
        assert_eq!(
            rule.lock.map(|lock| lock.operation),
            Some(LockOperation::Acquire)
        );

        let std_mutex = function(
            "<std[f9fb83b88fa27b65]::sync::poison::mutex::Mutex<u64>>::lock",
            &["_R..."],
            Language::Rust,
        );
        assert!(
            match_function(&std_mutex).is_none(),
            "std Mutex is outside the supported no_std Rust profile"
        );
    }

    #[test]
    fn detects_runtime_internal_callers() {
        assert!(is_runtime_internal(
            "<embassy_executor[3333333333333333]::raw::TaskStorage<...>>::poll"
        ));
        assert!(!is_runtime_internal(
            "<embassy_executor[3333333333333333]::raw::TaskStorage<app::__sensor_task_task::{closure#0}>>::poll"
        ));
        assert!(is_runtime_internal(
            "core[581b33c2f4131567]::future::poll_fn"
        ));
        assert!(is_runtime_internal("alloc[51c8835889e4393a]::vec::Vec<u8>"));
        assert!(is_runtime_internal(
            "embassy_sync[abcdef0123456789]::mutex::Mutex::lock"
        ));
        assert!(is_runtime_internal(
            "spin[1234567890abcdef]::mutex::Mutex::lock"
        ));
        assert!(!is_runtime_internal("app::main"));
        assert!(!is_runtime_internal("<app::Worker>::run"));
        assert!(!is_runtime_internal("<&mut app::Worker>::call_mut"));
    }

    #[test]
    fn rejects_legacy_host_and_c_rtos_apis() {
        for name in [
            "pthread_create",
            "pthread_join",
            "pthread_mutex_lock",
            "xTaskCreate",
            "xSemaphoreTake",
            "k_thread_create",
            "k_mutex_lock",
            "tx_thread_create",
            "_ZNSt6thread4joinEv",
        ] {
            let function = function(name, &[name], Language::Unknown);
            assert!(
                match_function(&function).is_none(),
                "{name} is outside the supported Rust no_std profile"
            );
        }
    }

    #[test]
    fn classifies_noreturn_api_names() {
        for name in [
            "abort",
            "_abort",
            "rust_begin_unwind",
            "rust_panic",
            "__rg_oom",
            "core[581b33c2f4131567]::panicking::panic_fmt",
            "core::panicking::panic_const::panic_const_async_fn_resumed",
            "core::panicking::begin_panic::<&str>",
            "core::panicking::assert_failed::<u32>",
            "core::option::Option<T>::unwrap_failed",
            "alloc::alloc::handle_alloc_error",
            "core::slice::index::slice_end_index_len_fail",
        ] {
            assert!(is_noreturn_name(name), "{name} should be noreturn");
        }
        for name in [
            "main",
            "app::abort",
            "app::halt_forever",
            "core::panicking::panic_count::increase",
            "core::fmt::write",
            "DefaultHandler",
            "Default_Handler",
            "malloc",
        ] {
            assert!(!is_noreturn_name(name), "{name} should not be noreturn");
        }
    }
}
