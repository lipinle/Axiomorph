# Security audit — foundation gate

Review baseline: `143cce2e52c6a88cb076ce64969af1a8ca67cdef` on `hardening/feature-freeze`. Scope: dependency inventory, advisory scan and targeted native archive boundaries. Feature freeze; no release, merge, new runtime dependency or suppressed lint/advisory.

## Evidence

- Linux Batch Validation #50 passed 18 of 20 shards; #51 passed clippy-core after test-only lint/format changes; #52 passed rustfmt after a test-only line split. This is carried evidence, not 20 fresh passes on one SHA. Builds, tensor tests, numerical regressions and benchmarks passed on #50, including the ZIP64 fixture and opt-in NPZ header validation. See [#50](https://github.com/lipinle/Axiomorph/actions/runs/46923731120), [#51](https://github.com/lipinle/Axiomorph/actions/runs/46927499127), [#52](https://github.com/lipinle/Axiomorph/actions/runs/46929157659).
- Lockfile remains 853 package records: 768 registry, 66 Git, 19 local (three unused patches excluded). Prior targeted advisory evidence is in [dependency security review](dependency-security-review.md).
- The environment reviewing the source has no Cargo executable and no direct network access to GitHub. A dedicated explicit marker job in the existing batch workflow installs cargo-audit 0.23.0 with its published locked dependency graph, scans the exact project lockfile against RustSec/advisory-db commit `9f3c50ad6a9b0dd1c74c5a15e16df52c7e29604c` (the observed default-branch tip at review), checks yanked packages and treats warnings as failures. It runs outside the workspace, with read-only repository permissions and no advisory ignores or stale-database override. It prints the lockfile SHA-256, source revision, database revision/date and auditor version. Registry installation and the runner remain supply-chain trust inputs. No build/test shard is selected by this marker. The outcome is pending; a scanner/setup failure is not a clean scan.

## Open source findings

1. **Archive consistency / denial of service (unresolved).** NPZ uses the zip 9.8.2 header consistency method. XLSX instead uses two inherited `craft_opc::LazyPackage` readers through `crates/xlsx/src/package.rs`, each with its own 200,000-entry, 512 MiB per-part and 1 GiB aggregate limit. The pinned craft-libs revision `8fa4db64a9bb943520259ea95331a303ba788f21` initializes a separate total for each LazyPackage; its craft-zip Archive::open_input checks entry count and detects duplicate names but does not call zip's opt-in `validate_header_consistency`. This leaves aggregate decompression accounting and the local/central-header consistency boundary to be hardened. Neither confirmed exploitability nor a bypass of all archive checks is established. Review shared accounting and ZIP compatibility in the pinned library or a bounded adapter, rather than unconditionally adding another unbounded archive parse.
2. **Native persistence (residual).** Destination metadata checks are not an atomic filesystem compare-and-swap; hostile concurrent parent changes and power-loss guarantees remain outside the current contract.
3. **Resource isolation (residual).** Existing numerical and document limits do not establish a global RSS ceiling or comprehensive fuzz coverage. Long expression trees, macro-preserving save peaks and cancellation/history retention still require verification.

## Acceptance

Review every reported advisory (including warnings), verify exact version/source and applicability, and make narrowly scoped updates with affected-shard validation only. A clean RustSec report would cover known lockfile advisories, not the safety of all pinned Git sources, scripts, native host bridges, sandbox policy, or all platforms. Remaining source findings and manual Mint acceptance are release gates; do not declare the audit complete before reviewing the actual report.

## First audit result and targeted remediation

[Run 46931372695](https://github.com/lipinle/Axiomorph/actions/runs/46931372695) completed with failure on `de74cbf48e5856af2d370d8a7c535658917be47f`. The scanner reported one vulnerability (url 2.5.8, RUSTSEC-2026-0592), one unsound warning (tokio 1.53.2, RUSTSEC-2026-0386), one yanked warning (pin-project-lite 0.2.17) and six unmaintained warnings: chrono 0.4.45 (RUSTSEC-2026-0543), paste 1.0.15 (RUSTSEC-2024-0436), proc-macro-error 1.0.4 (RUSTSEC-2024-0370), zbus_names 4.3.4 (RUSTSEC-2026-0371), zvariant 5.15.0 (RUSTSEC-2026-0370), zvariant_derive 5.15.0 (RUSTSEC-2026-0372). Several registry entries could not be checked for yanking: the audit tool's no-fetch setting also prevents updating its registry cache. The first report is incomplete for yanks.

Targeted lockfile changes, checked against the crates.io index:
- url: 2.5.8 -> 2.5.9; checksum `f00cd2407bb42c0ef17be88d4cf020f5cceffd121665bac9b8b9493a369b3b1a`; non-yanked at review.
- form_urlencoded: 1.2.2 -> 1.2.3; checksum `afa489199eaffb1211795df1c6236ce1ad0d41a6fa45250add73e3b02420f06e`; non-yanked at review.
- tokio: 1.53.2 -> 1.53.3; checksum `ce3335fa71841cda333a58d7615b03901380ecf09d59b3296d21f8bbac0dde4e`; non-yanked at review.
- pin-project-lite: 0.2.17 -> 0.2.19; checksum `f120c8d5021b34abd2f2ffd7ee96687cbcd6c54a3e68d86b6169f4a5cd480ffe`; non-yanked at review.

url 2.5.9 raises form_urlencoded's minimum to 1.2.3; that release requires percent-encoding ^2.3.2, already locked at 2.3.2. Normal dependency names, optionality, target selection and feature definitions match the previous releases. tokio 1.53.3 is the smallest patched release in the existing minor line; pin-project-lite 0.2.18 is also yanked, so choose 0.2.19. No manifest or app code changes. These are targeted manual lockfile edits pending Cargo resolution and affected runtime regression checks.

The follow-up security job populates the registry index via `cargo fetch --locked` (no project build), retains the exact advisory database revision, and rejects incomplete yanked lookups in addition to the strict audit exit status. Do not suppress the six maintenance warnings: they are not confirmed exploitable vulnerabilities, and replacing these shared dependencies requires reviewing their direct and transitive owners and compatibility. Record dispositions before release. The next report and all archive/source findings remain pending.

## Second audit and remaining registry yanks

[Run 46932574872](https://github.com/lipinle/Axiomorph/actions/runs/46932574872) on `2c1328c88767fd74e272636694ab334ab2bbaab0` successfully completed locked fetch and scanned 853 packages against 1,596 advisories, with no missing-index lookup diagnostics in the retrieved report. No vulnerability or unsound finding remained. The strict gate failed on six unmaintained warnings and two newly visible yanks. The previous url, tokio and pin-project-lite findings did not recur. This is known-advisory evidence, not proof of vulnerability absence.

Narrow follow-up updates, checked against crates.io metadata:
- async-executor: 1.14.0 -> 1.14.1; checksum `f426a31126c735126297bc5ea7a521263c9faff4f63ca415267ee625651c4f37`; non-yanked at review.
- clipboard-win: 5.4.1 -> 5.4.2; checksum `39ed3668f121a65e4ce95efeba22ad1f8ad6c6628397a5dd773118514a5e1804`; non-yanked at review.
Both preserve normal/build dependency requirements and feature definitions. async-executor is selected by accesskit_unix 0.24.0 (^1.5.0) and zbus 5.19.0 (^1.11.0). clipboard-win is selected by arboard 3.7.0 (^5.3.1, Windows only). No manifest change; full locked fetch and audit are pending. Windows clipboard runtime validation remains separate.

### Unmaintained dependency ownership (not an exception or waiver)

| Package | Direct reverse dependencies / boundary | Disposition |
| --- | --- | --- |
| chrono | gridcraft and gridcraft-core; craft-drawingml, craft-i18n, craft-update; sigstore components | Core date/time semantics and pinned upstream compatibility. Replacement is a cross-layer migration, not a lockfile patch. Preserve Excel/date round trips, leap-year and timezone behavior in any migration. |
| paste | gemm family and pulp, through faer/faer-traits/qd | Compile-time macro dependency in numerical backend. Do not replace the CPU linear algebra backend merely to silence a maintenance warning; evaluate maintained upstream versions and numerical/performance parity. |
| proc-macro-error | fmt-derive-proc -> fmt-derive -> winprint | Compile-time dependency in printing chain. Review both pinned winprint revisions and maintained macro alternatives before touching Windows packaging. |
| zbus_names | atspi-common, zbus, zbus_macros, zbus_xml | Linux desktop IPC/accessibility dependency family. |
| zvariant | accesskit_atspi_common, atspi-common, zbus, zbus-lockstep, zbus-lockstep-macros, zbus_macros, zbus_names, zbus_xml | Shared serialization/IPC family. |
| zvariant_derive | zvariant | Proc macro coupled to runtime version. |

The zbus family is used by accesskit, atspi, craft-platform, gridcraft-ui-egui and xcap. These entries have no patched upgrade in the recorded advisory report; the exact locked reverse-dependency inventory is not a target-specific runtime call graph. Do not invent a replacement, disable accessibility/clipboard, remove numerical support or silently ignore warnings. All six are open maintenance risks; a maintainer-approved migration or documented risk acceptance is required before stable release. No acceptance or advisory ignore is recorded here. Affected validation after the combined registry patches must cover native desktop startup, IPC/accessibility, network/update boundaries, and Windows clipboard where supported; earlier build/benchmark evidence predates these dependency changes. Archive and source findings above remain open.

## Third audit and maintainer risk acceptance

[Run 46933218325](https://github.com/lipinle/Axiomorph/actions/runs/46933218325) on `5446d62b3512fceda5a1996dbc4b6118c39e03da`: locked fetch succeeded, 853 package records scanned against 1,596 advisories, no vulnerability, unsound or yanked finding; six unmaintained warnings remain. Strict audit exits 1 on those warnings. This is a known-advisory scan of the exact lockfile, not a security certification.

The repository maintainer explicitly accepted the six named maintenance risks after reviewing the ownership and approximate risk assessment. This decision is limited to the listed locked versions and advisories (chrono 0.4.45 / RUSTSEC-2026-0543, paste 1.0.15 / RUSTSEC-2024-0436, proc-macro-error 1.0.4 / RUSTSEC-2024-0370, zbus_names 4.3.4 / RUSTSEC-2026-0371, zvariant 5.15.0 / RUSTSEC-2026-0370, zvariant_derive 5.15.0 / RUSTSEC-2026-0372). Preserve warnings and the strict audit outcome; no scanner ignore, blanket waiver, or acceptance of future advisories. Reopen when a maintained compatible replacement becomes available, a new vulnerability/unsound/yanked warning appears, the dependency version or exposure changes, or before a subsequent supported release. Track migration as maintenance work rather than destabilize the frozen foundation. This decision supersedes the earlier statement that no acceptance had been recorded. Other source findings and validation gates are not waived.

## Archive follow-up (source changes; validation pending)

- The XLSX and XLSB full import entry points now validate ZIP local/central header consistency before opening the inherited readers, with the existing craft-opc entry count precheck and post-index count cap. The temporary index is dropped before opening either package reader; no extra decompressed copy. Header mismatch fails the import rather than tolerating it. Regression tests cover a valid generated workbook and a mismatched local filename. Existing NPZ checks remain unchanged.
- The two XLSX readers cannot dynamically share a counter at the pinned upstream API. Each receives half the existing 1 GiB combined decompression allowance (512 MiB each); the 512 MiB individual part limit is unchanged. This is a conservative fixed partition, not a shared allocator, global RSS cap or guarantee on CPU time. A single reader may hit its quota earlier on a legitimate very large workbook. Existing optional-part warning/recovery semantics are retained. XLSB uses its existing single-reader budget. Format sniffing, other inherited archive formats, total process memory and broad fuzzing remain review boundaries.
- No registry or manifest changes in this source pass. Validate formatting, strict engine lint, XLSX import regressions and impacted application paths against the post-advisory lockfile. Linux validation does not exercise Windows clipboard or all browser paths.

## Post-audit batch and regression fixture correction

[Run 46934655349](https://github.com/lipinle/Axiomorph/actions/runs/46934655349) on `c209678ba7483ddfd5f3ca8d1de59fb29283a09e` passed 10/12 shards including both builds, all three strict Clippy shards, rustfmt, desktop/UI/CLI/tools regressions, and icon verification. XLSX and engine failed three tests because their synthetic oversized-entry fixtures edited only the central directory size, creating precisely the header inconsistency now rejected. The new actual header-mismatch rejection test passed. Correct the test-only fixtures to update both ordinary ZIP32 local and central size fields without allocating large payloads; preserve the original oversized optional-part and diagnostic assertions. No weakening of production header validation or resource budgets. Targeted revalidation pending.
