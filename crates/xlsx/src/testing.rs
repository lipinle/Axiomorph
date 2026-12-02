//! Test support: builds password-encrypted workbooks in code, so tests here and in the crates
//! above (engine, UI) never need an encrypted file on disk. Compiled for this crate's tests and,
//! elsewhere, only with the `test-support` feature (a dev-dependency feature, never shipped).
//! The encryption is `craft-offcrypto`'s and the compound file `craft-cfb`'s.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

/// The spin count `encrypt_workbook` uses: Excel's default.
pub const SPIN_COUNT: u32 = 100_000;

/// `package` (normally an `.xlsx` zip) as Excel stores it with a password: Agile encryption
/// (AES-256, SHA-512) inside a compound file.
pub fn encrypt_workbook(package: &[u8], password: &str) -> Vec<u8> {
    craft_offcrypto::encrypt_with_spin_count(package, password, SPIN_COUNT).unwrap()
}

/// The same with Standard encryption (AES-128, SHA-1), as Excel 2007 wrote it.
pub fn encrypt_workbook_standard(package: &[u8], password: &str) -> Vec<u8> {
    craft_offcrypto::encrypt_standard(package, password, 128).unwrap()
}

/// A version 3 compound file (512-byte sectors) holding `streams` under the root: streams under
/// 4096 bytes in the mini stream, larger ones in regular sectors.
pub fn compound_file(streams: &[(&str, &[u8])]) -> Vec<u8> {
    craft_cfb::write_streams(craft_cfb::Version::V3, streams).unwrap()
}

/// Test-only: advertise an oversized entry without building a large payload. Keep the local
/// and central ZIP headers consistent; the size-limit check must refuse the entry before
/// touching its intentionally undersized payload. Only ordinary seekable ZIP32 fixtures
/// written by the test writers are accepted here.
pub fn declare_zip_size(mut package: Vec<u8>, name: &str, size: u32) -> Vec<u8> {
    let at = (0..package.len().saturating_sub(46))
        .find(|&i| {
            package[i..i + 4] == *b"PK\x01\x02" && {
                let len = usize::from(u16::from_le_bytes(package[i + 28..i + 30].try_into().unwrap()));
                package.get(i + 46..i + 46 + len) == Some(name.as_bytes())
            }
        })
        .expect("fixture central entry");
    let local = u32::from_le_bytes(package[at + 42..at + 46].try_into().unwrap()) as usize;
    assert_eq!(&package[local..local + 4], b"PK\x03\x04");
    assert_eq!(package[local + 6] & 8, 0, "fixture must not use a data descriptor");
    assert_eq!(&package[local + 30..local + 30 + name.len()], name.as_bytes());
    assert_ne!(&package[local + 22..local + 26], &u32::MAX.to_le_bytes(), "fixture must not use ZIP64");
    package[at + 24..at + 28].copy_from_slice(&size.to_le_bytes());
    package[local + 22..local + 26].copy_from_slice(&size.to_le_bytes());
    package
}
