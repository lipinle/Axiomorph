//! Bounded NumPy NPY interchange. No file-system access or Python evaluation.
//! Supports v1/v2/v3 headers, C-order finite float64 and scalar tensors.
use crate::{Result, Tensor, TensorError, shape};
use std::io::Read;

const MAGIC: &[u8] = b"\x93NUMPY";
const MAX_HEADER: usize = 16 * 1024;

fn invalid() -> TensorError {
    TensorError::Shape("invalid or unsupported NPY format".into())
}

// Parse the restricted Python-literal dictionary, never execute it.
fn quoted(s: &str) -> Result<(&str, &str)> {
    let quote = *s.as_bytes().first().ok_or_else(invalid)?;
    if !matches!(quote, b'\'' | b'"') {
        return Err(invalid());
    }
    let end = s.as_bytes()[1..].iter().position(|&b| b == quote).ok_or_else(invalid)? + 1;
    Ok((&s[1..end], &s[end + 1..]))
}

fn header_fields(mut s: &str) -> Result<(bool, Vec<usize>)> {
    s = s.trim().strip_prefix('{').ok_or_else(invalid)?;
    let mut little = None;
    let mut order = None;
    let mut dims = None;
    loop {
        s = s.trim_start();
        if let Some(tail) = s.strip_prefix('}') {
            if !tail.trim().is_empty() {
                return Err(invalid());
            }
            break;
        }
        let (key, rest) = quoted(s)?;
        s = rest.trim_start().strip_prefix(':').ok_or_else(invalid)?.trim_start();
        match key {
            "descr" if little.is_none() => {
                let (dtype, rest) = quoted(s)?;
                little = Some(match dtype {
                    "<f8" => true,
                    ">f8" => false,
                    _ => return Err(TensorError::Shape("NPY dtype must be little- or big-endian Float64; convert explicitly in NumPy".into())),
                });
                s = rest;
            }
            "fortran_order" if order.is_none() => {
                s = s.strip_prefix("False").ok_or_else(|| TensorError::Shape("NPY requires C-order data; Fortran order is unsupported".into()))?;
                order = Some(());
            }
            "shape" if dims.is_none() => {
                let rest = s.strip_prefix('(').ok_or_else(invalid)?;
                let (tuple, rest) = rest.split_once(')').ok_or_else(invalid)?;
                let mut axes = Vec::new();
                let tuple = tuple.trim();
                if !tuple.is_empty() {
                    let body = tuple.strip_suffix(',').unwrap_or(tuple);
                    for field in body.split(',') {
                        if axes.len() == crate::MAX_RANK {
                            return Err(TensorError::Budget);
                        }
                        let field = field.trim();
                        if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
                            return Err(invalid());
                        }
                        axes.push(field.parse::<usize>().map_err(|_| invalid())?);
                    }
                    if axes.len() == 1 && !tuple.ends_with(',') {
                        return Err(invalid());
                    }
                }
                dims = Some(axes);
                s = rest;
            }
            _ => return Err(invalid()),
        }
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
        } else if !s.starts_with('}') {
            return Err(invalid());
        }
    }
    order.ok_or_else(invalid)?;
    Ok((little.ok_or_else(invalid)?, dims.ok_or_else(invalid)?))
}

/// Parse a complete NPY object. Reject trailing data, object dtypes, unsupported
/// order, oversized tensors, malformed headers and non-finite values.
pub fn decode_npy(bytes: &[u8]) -> Result<Tensor> {
    decode_npy_limited(bytes, crate::MAX_ELEMENTS)
}

fn decode_npy_limited(bytes: &[u8], remaining: usize) -> Result<Tensor> {
    let mut reader = bytes;
    decode_npy_reader(&mut reader, bytes.len(), remaining)
}

fn read_header(reader: &mut impl Read, declared: usize) -> Result<(bool, Vec<usize>, usize)> {
    let mut prefix = [0_u8; 8];
    reader.read_exact(&mut prefix).map_err(|_| invalid())?;
    if !prefix.starts_with(MAGIC) {
        return Err(invalid());
    }
    let (start, length) = match &prefix[6..] {
        [1, 0] => {
            let mut raw = [0_u8; 2];
            reader.read_exact(&mut raw).map_err(|_| invalid())?;
            (10_usize, usize::from(u16::from_le_bytes(raw)))
        }
        [2 | 3, 0] => {
            let mut raw = [0_u8; 4];
            reader.read_exact(&mut raw).map_err(|_| invalid())?;
            (12_usize, usize::try_from(u32::from_le_bytes(raw)).map_err(|_| invalid())?)
        }
        _ => return Err(invalid()),
    };
    if length > MAX_HEADER {
        return Err(TensorError::Budget);
    }
    let end = start.checked_add(length).ok_or(TensorError::Budget)?;
    if end > declared || !end.is_multiple_of(16) {
        return Err(invalid());
    }
    let mut header = vec![0_u8; length];
    reader.read_exact(&mut header).map_err(|_| invalid())?;
    if !header.is_ascii() || !header.ends_with(b"\n") {
        return Err(invalid());
    }
    let (little, dims) = header_fields(std::str::from_utf8(&header).map_err(|_| invalid())?)?;
    Ok((little, dims, end))
}

// Parse and preflight the complete header before allocating numerical data.
// NPZ uses this same decoder directly on the ZIP entry, avoiding a second
// full-size uncompressed byte buffer. Read to EOF to force its CRC check.
fn decode_npy_reader(reader: &mut impl Read, declared: usize, remaining: usize) -> Result<Tensor> {
    let (little, dims, end) = read_header(reader, declared)?;
    let count = shape::size(&dims)?;
    if count > remaining {
        return Err(TensorError::Budget);
    }
    if count.checked_mul(8).and_then(|n| n.checked_add(end)) != Some(declared) {
        return Err(invalid());
    }
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| TensorError::Budget)?;
    let mut buf = [0_u8; 8192];
    while values.len() < count {
        let n = (count - values.len()).min(buf.len() / 8) * 8;
        reader.read_exact(&mut buf[..n]).map_err(|_| invalid())?;
        for &raw in buf[..n].as_chunks::<8>().0 {
            let v = if little { f64::from_le_bytes(raw) } else { f64::from_be_bytes(raw) };
            if !v.is_finite() {
                return Err(TensorError::NonFinite);
            }
            values.push(v);
        }
    }
    if reader.read(&mut [0_u8; 1]).map_err(|_| invalid())? != 0 {
        return Err(invalid());
    }
    Tensor::from_values(&dims, values)
}

/// Encode C-order little-endian float64 as NPY v1 without copying the tensor values.
pub fn encode_npy(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut axes = tensor.shape().iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
    if tensor.rank() == 1 {
        axes.push(',');
    }
    let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({axes}), }}");
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', pad));
    header.push('\n');
    let length = u16::try_from(header.len()).map_err(|_| TensorError::Budget)?;
    let size = 10 + header.len() + tensor.len() * 8;
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|_| TensorError::Budget)?;
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in tensor.buffer().values() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

const MAX_ARCHIVE_ENTRIES: usize = 32;
const MAX_ARCHIVE_BYTES: usize = crate::MAX_ELEMENTS * 8 + MAX_ARCHIVE_ENTRIES * (MAX_HEADER + 12);
const MAX_PACKED_BYTES: usize = MAX_ARCHIVE_BYTES + 1024 * 1024;
const MAX_CENTRAL_BYTES: usize = 1024 * 1024;

fn archive_error(e: craft_opc::Error) -> TensorError {
    if e.is_limit() { TensorError::Budget } else { TensorError::Shape("invalid NPZ archive".into()) }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Load a bounded archive of named NPY tensors. Never extract files or evaluate Python.
/// Names are restricted to simple ASCII identifiers. All entries must be supported.
pub fn decode_npz(bytes: &[u8]) -> Result<Vec<(String, Tensor)>> {
    decode_npz_limited(bytes, crate::MAX_ELEMENTS)
}

fn decode_npz_limited(bytes: &[u8], mut remaining: usize) -> Result<Vec<(String, Tensor)>> {
    use std::io::Cursor;
    if bytes.len() > MAX_PACKED_BYTES {
        return Err(TensorError::Budget);
    }
    // Reject oversized or ZIP64 central directories before constructing the ZIP index.
    // Small NumPy archives may still use ZIP64 local headers; those are handled by zip.
    let (entries, _) = central_directory_bounds(bytes)?;
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| invalid())?;
    if archive.len() != entries {
        return Err(invalid());
    }
    // Require matching local and central headers before decoding any payload.
    // See RUSTSEC-2026-0548.
    archive.validate_header_consistency().map_err(|_| invalid())?;
    let mut tensors: Vec<(String, Tensor)> = Vec::with_capacity(entries);
    for i in 0..entries {
        let mut entry = archive.by_index(i).map_err(|_| invalid())?;
        let raw = std::str::from_utf8(entry.name_raw()).map_err(|_| invalid())?;
        let name = raw.strip_suffix(".npy").filter(|name| valid_name(name)).ok_or_else(invalid)?.to_owned();
        if entry.is_dir() || tensors.iter().any(|(existing, _)| existing.eq_ignore_ascii_case(&name)) {
            return Err(invalid());
        }
        let limit = remaining * 8 + MAX_HEADER + 12;
        let declared = usize::try_from(entry.size()).map_err(|_| TensorError::Budget)?;
        if declared > limit {
            return Err(TensorError::Budget);
        }
        let tensor = decode_npy_reader(&mut entry, declared, remaining)?;
        remaining -= tensor.len();
        tensors.push((name, tensor));
    }
    Ok(tensors)
}

// ZIP end-of-central-directory: bounded search for the record with its exact comment length.
// Reject split archives, ZIP64 directories, mismatched entry counts, and invalid offsets.
fn central_directory_bounds(bytes: &[u8]) -> Result<(usize, usize)> {
    if bytes.len() < 22 {
        return Err(invalid());
    }
    let start = bytes.len().saturating_sub(22 + usize::from(u16::MAX));
    for i in (start..=bytes.len() - 22).rev() {
        let h = &bytes[i..i + 22];
        if &h[..4] != b"PK\x05\x06" {
            continue;
        }
        let word = |n| usize::from(u16::from_le_bytes([h[n], h[n + 1]]));
        let dword = |n| u32::from_le_bytes([h[n], h[n + 1], h[n + 2], h[n + 3]]) as usize;
        if word(20) != bytes.len() - i - 22 {
            continue;
        }
        let count = word(10);
        let size = dword(12);
        let offset = dword(16);
        if word(4) != 0 || word(6) != 0 || word(8) != count || count == 0 || offset.checked_add(size) != Some(i) {
            return Err(invalid());
        }
        if count > MAX_ARCHIVE_ENTRIES || size > MAX_CENTRAL_BYTES {
            return Err(TensorError::Budget);
        }
        validate_central_records(bytes, offset, i, count)?;
        return Ok((count, size));
    }
    Err(invalid())
}

// Count and validate raw central records before the ZIP library builds its index.
fn validate_central_records(bytes: &[u8], mut pos: usize, end: usize, count: usize) -> Result<()> {
    let mut seen: Vec<String> = Vec::with_capacity(count);
    for _ in 0..count {
        let fixed_end = pos.checked_add(46).filter(|&n| n <= end).ok_or_else(invalid)?;
        let record = bytes.get(pos..fixed_end).ok_or_else(invalid)?;
        if &record[..4] != b"PK\x01\x02" {
            return Err(invalid());
        }
        let word = |n| usize::from(u16::from_le_bytes([record[n], record[n + 1]]));
        // Only unencrypted stored and deflated entries, on this disk.
        if word(8) & 1 != 0 || !matches!(word(10), 0 | 8) || word(34) != 0 {
            return Err(invalid());
        }
        let name_end = fixed_end.checked_add(word(28)).filter(|&n| n <= end).ok_or_else(invalid)?;
        let raw = std::str::from_utf8(&bytes[fixed_end..name_end]).map_err(|_| invalid())?;
        let name = raw.strip_suffix(".npy").filter(|name| valid_name(name)).ok_or_else(invalid)?;
        if seen.iter().any(|previous| previous.eq_ignore_ascii_case(name)) {
            return Err(invalid());
        }
        seen.push(name.to_owned());
        pos = name_end.checked_add(word(30) + word(32)).filter(|&n| n <= end).ok_or_else(invalid)?;
    }
    if pos != end {
        return Err(invalid());
    }
    Ok(())
}

/// Encode a bounded named collection as a deflated NPZ archive.
pub fn encode_npz(tensors: &[(&str, &Tensor)]) -> Result<Vec<u8>> {
    if tensors.is_empty() || tensors.len() > MAX_ARCHIVE_ENTRIES {
        return Err(invalid());
    }
    let mut total = 0_usize;
    for (i, &(name, tensor)) in tensors.iter().enumerate() {
        if !valid_name(name) || tensors[..i].iter().any(|&(previous, _)| previous.eq_ignore_ascii_case(name)) {
            return Err(invalid());
        }
        total = total.checked_add(tensor.len()).filter(|&n| n <= crate::MAX_ELEMENTS).ok_or(TensorError::Budget)?;
    }
    let mut archive = craft_opc::ZipOut::new();
    for &(name, tensor) in tensors {
        archive.add(&format!("{name}.npy"), &encode_npy(tensor)?, craft_opc::Compression::Deflate).map_err(archive_error)?;
    }
    let bytes = archive.finish().map_err(archive_error)?;
    if bytes.len() > MAX_PACKED_BYTES {
        return Err(TensorError::Budget);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::{
        central_directory_bounds, decode_npy, decode_npy_limited, decode_npy_reader, decode_npz, decode_npz_limited, encode_npy, encode_npz,
        header_fields,
    };
    use crate::{Tensor, TensorError};

    #[test]
    fn numpy_round_trip_preserves_bits_and_shape() {
        for (dims, values) in [(vec![], vec![-0.0]), (vec![1], vec![f64::MIN_POSITIVE]), (vec![2, 2], vec![1., -0., f64::MAX, -2.])] {
            let original = Tensor::from_values(&dims, values).unwrap();
            let decoded = decode_npy(&encode_npy(&original).unwrap()).unwrap();
            assert_eq!(decoded.shape(), original.shape());
            assert_eq!(
                decoded.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                original.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn malformed_or_oversized_inputs_fail_closed() {
        let tensor = Tensor::scalar(1.).unwrap();
        let mut encoded = encode_npy(&tensor).unwrap();
        for n in 0..encoded.len() {
            assert!(decode_npy(&encoded[..n]).is_err());
        }
        encoded.push(0);
        assert!(decode_npy(&encoded).is_err());
        assert!(header_fields("{'descr': '|O', 'fortran_order': False, 'shape': (), }").is_err());
        assert!(header_fields("{'descr': '<f8', 'fortran_order': True, 'shape': (), }").is_err());
        assert!(header_fields("{'descr': '<f8', 'descr': '<f8', 'fortran_order': False, 'shape': (), }").is_err());
    }

    #[test]
    fn npz_named_tensors_round_trip() {
        let scalar = Tensor::scalar(-0.0).unwrap();
        let vector = Tensor::from_values(&[2], vec![1., 2.]).unwrap();
        let bytes = encode_npz(&[("scalar", &scalar), ("vector", &vector)]).unwrap();
        let tensors = decode_npz(&bytes).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].0, "scalar");
        assert_eq!(tensors[0].1.values()[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(tensors[1].0, "vector");
        assert_eq!(tensors[1].1.values(), vec![1., 2.]);
        assert!(encode_npz(&[("../escape", &scalar)]).is_err());
        assert!(encode_npz(&[("same", &scalar), ("same", &vector)]).is_err());
    }

    #[test]
    fn archive_directory_and_remaining_budget_are_checked() {
        let t = Tensor::from_values(&[2], vec![1., 2.]).unwrap();
        let npy = encode_npy(&t).unwrap();
        assert_eq!(decode_npy_limited(&npy, 1).unwrap_err(), TensorError::Budget);
        let mut bytes = encode_npz(&[("array", &t)]).unwrap();
        assert_eq!(central_directory_bounds(&bytes).unwrap().0, 1);
        let eocd = bytes.len() - 22;
        bytes[eocd + 8] = 2;
        bytes[eocd + 10] = 2;
        assert!(decode_npz(&bytes).is_err());
        assert!(encode_npz(&[("array", &t), ("ARRAY", &t)]).is_err());
        let mut bytes = encode_npz(&[("array", &t)]).unwrap();
        let end = bytes.len() - 22;
        let start = u32::from_le_bytes(bytes[end + 16..end + 20].try_into().unwrap()) as usize;
        bytes[start + 8] |= 1; // encrypted central-directory entry
        assert!(decode_npz(&bytes).is_err());
    }

    #[test]
    fn streaming_decoder_checks_shape_and_budget_before_reading_payload() {
        let t = Tensor::from_values(&[2], vec![1., 2.]).unwrap();
        let encoded = encode_npy(&t).unwrap();
        let header_end = encoded.len() - t.len() * 8;
        for (declared, remaining) in [(encoded.len() + 8, 2), (encoded.len(), 1), (encoded.len() - 8, 2)] {
            let mut reader = std::io::Cursor::new(&encoded);
            assert!(decode_npy_reader(&mut reader, declared, remaining).is_err());
            assert_eq!(reader.position(), header_end as u64);
        }
        let mut reader = std::io::Cursor::new(&encoded[..encoded.len() - 1]);
        assert!(decode_npy_reader(&mut reader, encoded.len(), 2).is_err());
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(decode_npy_reader(&mut extra.as_slice(), encoded.len(), 2).is_err());
    }

    #[test]
    fn streaming_npz_checks_cumulative_budget_and_multiple_chunks() {
        let a = Tensor::full(&[1025], -0.0).unwrap();
        let b = Tensor::from_values(&[2], vec![1., f64::from_bits(1)]).unwrap();
        let bytes = encode_npz(&[("a", &a), ("b", &b)]).unwrap();
        assert_eq!(decode_npz_limited(&bytes, 1026).unwrap_err(), TensorError::Budget);
        let decoded = decode_npz_limited(&bytes, 1027).unwrap();
        assert_eq!(decoded[0].1.buffer().values()[1024].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(decoded[1].1.buffer().values()[1].to_bits(), 1);
    }

    #[test]
    fn numpy_zip64_local_header_golden_and_mutations() {
        // NumPy 2.3.5: np.savez(BytesIO(), sample=np.array([[-0., 1.5]], dtype='>f8')).
        // Even this small stored entry uses ZIP64 local sizes.
        let hex = concat!(
            "504b03042d000000000000002100771866f5ffffffffffffffff0a00140073616d706c652e6e7079",
            "0100100090000000000000009000000000000000934e554d5059010076007b276465736372273a20",
            "273e6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a20",
            "28312c2032292c207d20202020202020202020202020202020202020202020202020202020202020",
            "2020202020202020202020202020202020202020202020202020200a80000000000000003ff80000",
            "00000000504b01022d032d000000000000002100771866f590000000900000000a00000000000000",
            "0000000080010000000073616d706c652e6e7079504b0506000000000100010038000000cc000000",
            "0000",
        );
        let pairs = hex.as_bytes().as_chunks::<2>().0;
        let bytes: Vec<u8> = pairs.iter().map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()).collect();
        let decoded = decode_npz(&bytes).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].0, "sample");
        assert_eq!(decoded[0].1.shape(), &[1, 2]);
        assert_eq!(decoded[0].1.values()[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(decoded[0].1.values()[1], 1.5);
        for end in 0..bytes.len() {
            assert!(decode_npz(&bytes[..end]).is_err());
        }
        // Change only the local name, only the local CRC, or only the stored payload.
        for offset in [30, 14, 203] {
            let mut changed = bytes.clone();
            changed[offset] ^= 1;
            assert!(decode_npz(&changed).is_err());
        }
    }

    #[test]
    fn big_endian_and_nonfinite() {
        let mut encoded = encode_npy(&Tensor::scalar(2.).unwrap()).unwrap();
        let dtype = encoded.iter().position(|&b| b == b'<').unwrap();
        encoded[dtype] = b'>';
        let end = encoded.len();
        encoded[end - 8..].copy_from_slice(&2_f64.to_be_bytes());
        assert_eq!(decode_npy(&encoded).unwrap().values(), vec![2.]);
        encoded[end - 8..].copy_from_slice(&f64::NAN.to_be_bytes());
        assert_eq!(decode_npy(&encoded).unwrap_err(), TensorError::NonFinite);
    }
}
