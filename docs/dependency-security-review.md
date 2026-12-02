# Foundation dependency and supply-chain review

Review date: 2026-12-02. Baseline: `b4906f66d542168bb3ebc2434da5ef9b61c6acee` on `hardening/feature-freeze`.

This is a targeted source and lockfile review, not a complete vulnerability scan, third-party source audit, or certification. Feature freeze remains in effect.

## Lockfile inventory

- 853 package records: 768 registry, 66 Git and 19 local. Every registry record has a checksum; all registry records use the crates.io index. Git records resolve to explicit commits.
- Git sources: craft-libs at `8fa4db64a9bb943520259ea95331a303ba788f21` and the separate craft-nightly revision `1f6c3a21f85ed96f8fd4ddd5a959d4e1edbedb24`; egui at `b9770908e0f304896f9658d239a7b29cf8af1564`; winit at `a517b3846ee8457d84ee4975110bfda6797c44dc`; vectorcraft at `6b3a6b8788ebcb420d69449199cbdf323888d27e`; winprint.rs at `64e7afd4d1483512385012c340ecaaaf0f3beb7f` and `8ae097ef941b432b0e7671b1ec3a506800e65e57`. Multiple revisions are inherited; do not consolidate without compatibility evidence.
- Pins establish identity, not safety. Review exact Git source and build scripts separately, especially parser, native host, updater and sandbox boundaries. Workspace unsafe-code prohibition does not extend to dependency internals.

## Targeted public advisory comparison

| Advisory | Locked version at baseline | Disposition |
| --- | --- | --- |
| [RUSTSEC-2026-0383](https://rustsec.org/advisories/RUSTSEC-2026-0383.html) | webpki-root-certs 1.0.9 | Update to 1.0.10 in this batch; affected bundled trust-store entry removed upstream. |
| [RUSTSEC-2026-0382](https://rustsec.org/advisories/RUSTSEC-2026-0382.html) | rustls-webpki 0.103.16 | Within listed patched range. |
| [RUSTSEC-2026-0195](https://rustsec.org/advisories/RUSTSEC-2026-0195.html) | quick-xml 0.41.0 and 0.42.0 | Both meet listed patched minimum; still review XML aggregate resource limits. |
| [RUSTSEC-2026-0367](https://rustsec.org/advisories/RUSTSEC-2026-0367.html), [0368](https://rustsec.org/advisories/RUSTSEC-2026-0368.html), [0545](https://rustsec.org/advisories/RUSTSEC-2026-0545.html), [0546](https://rustsec.org/advisories/RUSTSEC-2026-0546.html), [0547](https://rustsec.org/advisories/RUSTSEC-2026-0547.html) | zip 9.8.2 | Meets listed patched minimum 9.0.0. |
| [RUSTSEC-2026-0548](https://rustsec.org/advisories/RUSTSEC-2026-0548.html) | zip 9.8.2 | Contains opt-in header consistency check; version alone does not guarantee enforcement. Review NPZ/OPC use and extraction boundaries in parser hardening. |

Registry evidence: [crates.io index entry](https://github.com/rust-lang/crates.io-index/blob/master/we/bp/webpki-root-certs) lists 1.0.10, not yanked, SHA-256 `58ec80e73fd8baf57bf0d9615554c75348bda990d6d5bbeab964dd068319fecb`, unchanged dependency list and Rust 1.71 minimum (workspace requires 1.95). The locked rustls-pki-types 1.15.1 satisfies its ^1.8 normal dependency. The [rustls-platform-verifier index entry](https://github.com/rust-lang/crates.io-index/blob/master/ru/st/rustls-platform-verifier) for 0.7.1 specifies ^1 for webpki-root-certs on wasm and for development; therefore the targeted lockfile change meets the inspected requirements. Native runtime reachability is not established by the lockfile. Existing distributed binaries are unchanged.

## Build and CI trust boundaries

- Batch workflow has read-only contents permissions, SHA-pinned checkout/cache/upload actions and font checkout; checkout credentials are not persisted. AppImage tool and runtime downloads are versioned, HTTPS-only and verified against recorded SHA-256 before use. OS package repositories, runner images and compiler availability are additional trust inputs.
- Independent Linux packager requires caller-provided trusted local tool/runtime and performs no publishing. Stable updater is explicitly disabled in ui-egui until independent infrastructure is reviewed; inherited update identity remains in the source.
- Inherited release, nightly signing/dispatch and notification jobs inspected have upstream repository guards. Mutable reusable workflow references and the inherited packaging-lint and lockfile workflows remain separate review items. Do not invoke upstream workflows, credentials or publishing endpoints. No workflow edits or dispatch in this batch.
- Local build scripts for desktop resources, UI fonts/credits and PDF font inputs were inspected. Font bundle is a trusted build input; UI checks path containment for embedded font files; PDF checks individual font hashes. Do not use an untrusted checkout. Transitive build scripts and actual target-specific feature graph have not been fully audited.

## Remaining gates (not passed)

Before maintenance/release, run a full current RustSec audit on the exact lockfile using a trusted installed cargo-audit, for example `cargo audit --file Cargo.lock` from the reviewed checkout. Record advisory database revision, date, complete findings and any target-specific applicability; use `cargo tree --locked -i webpki-root-certs` and the relevant target/feature flags. Verify `cargo metadata --locked`, build and regressions, including wasm if applicable, before accepting this hand-edited targeted lockfile update. No Cargo toolchain is available in the reviewing environment. Do not suppress advisories or blindly run broad dependency updates.

Continue malformed-input/resource testing, native persistence and cancellation review. Audit remaining Git source, scripting/host bridges, licenses, action pins and independent packaging identity before any supported release. This review does not assert absence of other advisories, yanked packages, unsafe dependency code or supply-chain issues.
