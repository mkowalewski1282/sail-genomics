//! What this build of the module is: checked by the benchmark harness before a measurement
//! (a release build, the same COITree variant as ballista-genomics, the kernels of the pinned
//! commit).

/// Where the kernels of this build come from: `git:<rev>` (the commit pinned in Cargo.lock,
/// compiled from cargo's checkout of it) or `path:<dir>` (a local copy, e.g. through
/// `cargo --config` with a `[patch]`; the benchmark harness rejects such builds).
pub fn kernels_source() -> String {
    let dir = genomics_interval_kernels::SOURCE_DIR;
    let rev = env!("KERNELS_LOCK_SOURCE")
        .strip_prefix("git+")
        .and_then(|url| url.rsplit_once('#'))
        .map(|(_, rev)| rev);
    match rev {
        Some(rev) if dir.contains("/git/checkouts/") => format!("git:{rev}"),
        _ => format!("path:{dir}"),
    }
}

/// `(version, release, coitree_variant, kernels_source)` of this build.
pub fn build_info() -> (&'static str, bool, &'static str, String) {
    (
        env!("CARGO_PKG_VERSION"),
        !cfg!(debug_assertions),
        genomics_interval_kernels::COITREE_VARIANT,
        kernels_source(),
    )
}
