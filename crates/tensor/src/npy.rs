//! Bounded NumPy NPY interchange. No file-system access or Python evaluation.
//! Supports v1/v2/v3 headers, C-order finite float64 and scalar tensors.
use crate::{Result, Tensor, TensorError, shape};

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
                    _ => return Err(invalid()),
                });
                s = rest;
            }
            "fortran_order" if order.is_none() => {
                s = s.strip_prefix("False").ok_or_else(invalid)?;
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
    if !bytes.starts_with(MAGIC) {
        return Err(invalid());
    }
    let (start, length) = match bytes.get(6..8) {
        Some([1, 0]) => {
            let raw = bytes.get(8..10).ok_or_else(invalid)?;
            (10_usize, usize::from(u16::from_le_bytes(raw.try_into().map_err(|_| invalid())?)))
        }
        Some([2 | 3, 0]) => {
            let raw = bytes.get(8..12).ok_or_else(invalid)?;
            (12_usize, usize::try_from(u32::from_le_bytes(raw.try_into().map_err(|_| invalid())?)).map_err(|_| invalid())?)
        }
        _ => return Err(invalid()),
    };
    if length > MAX_HEADER {
        return Err(TensorError::Budget);
    }
    let end = start.checked_add(length).ok_or(TensorError::Budget)?;
    let header = bytes.get(start..end).ok_or_else(invalid)?;
    if !header.is_ascii() || !header.ends_with(b"\n") || !end.is_multiple_of(16) {
        return Err(invalid());
    }
    let (little, dims) = header_fields(std::str::from_utf8(header).map_err(|_| invalid())?)?;
    let count = shape::size(&dims)?;
    let data = bytes.get(end..).ok_or_else(invalid)?;
    if count.checked_mul(8) != Some(data.len()) {
        return Err(invalid());
    }
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| TensorError::Budget)?;
    for raw in data.chunks_exact(8) {
        let raw: [u8; 8] = raw.try_into().map_err(|_| invalid())?;
        let v = if little { f64::from_le_bytes(raw) } else { f64::from_be_bytes(raw) };
        if !v.is_finite() {
            return Err(TensorError::NonFinite);
        }
        values.push(v);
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
const ARCHIVE_LIMITS: craft_opc::Limits = craft_opc::Limits::new(MAX_ARCHIVE_ENTRIES, MAX_ARCHIVE_BYTES as u64, MAX_ARCHIVE_BYTES as u64);

fn archive_error(e: craft_opc::Error) -> TensorError {
    if e.is_limit() { TensorError::Budget } else { TensorError::Shape("invalid NPZ archive".into()) }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Load a bounded archive of named NPY tensors. Never extract files or evaluate Python.
/// Names are restricted to simple ASCII identifiers. All entries must be supported.
pub fn decode_npz(bytes: &[u8]) -> Result<Vec<(String, Tensor)>> {
    if bytes.len() > MAX_ARCHIVE_BYTES {
        return Err(TensorError::Budget);
    }
    let mut archive = craft_opc::LazyPackage::open(bytes, &ARCHIVE_LIMITS).map_err(archive_error)?;
    let names: Vec<String> = archive.names().into_iter().map(str::to_owned).collect();
    if names.is_empty() || names.len() > MAX_ARCHIVE_ENTRIES {
        return Err(invalid());
    }
    let mut total = 0_usize;
    let mut tensors = Vec::new();
    for path in names {
        let name = path.strip_suffix(".npy").filter(|name| valid_name(name)).ok_or_else(invalid)?;
        if tensors.iter().any(|(existing, _)| existing == name) {
            return Err(invalid());
        }
        let data = archive.read(&path).map_err(archive_error)?.ok_or_else(invalid)?;
        let tensor = decode_npy(&data)?;
        total = total.checked_add(tensor.len()).filter(|&n| n <= crate::MAX_ELEMENTS).ok_or(TensorError::Budget)?;
        tensors.push((name.to_owned(), tensor));
    }
    Ok(tensors)
}

/// Encode a bounded named collection as a deflated NPZ archive.
pub fn encode_npz(tensors: &[(&str, &Tensor)]) -> Result<Vec<u8>> {
    if tensors.is_empty() || tensors.len() > MAX_ARCHIVE_ENTRIES {
        return Err(invalid());
    }
    let mut total = 0_usize;
    for (i, &(name, tensor)) in tensors.iter().enumerate() {
        if !valid_name(name) || tensors[..i].iter().any(|&(previous, _)| previous == name) {
            return Err(invalid());
        }
        total = total.checked_add(tensor.len()).filter(|&n| n <= crate::MAX_ELEMENTS).ok_or(TensorError::Budget)?;
    }
    let mut archive = craft_opc::ZipOut::new();
    for &(name, tensor) in tensors {
        archive.add(&format!("{name}.npy"), &encode_npy(tensor)?, craft_opc::Compression::Deflate).map_err(archive_error)?;
    }
    let bytes = archive.finish().map_err(archive_error)?;
    if bytes.len() > MAX_ARCHIVE_BYTES {
        return Err(TensorError::Budget);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_round_trip_preserves_bits_and_shape() {
        for (dims, values) in [(vec![], vec![-0.0]), (vec![1], vec![f64::MIN_POSITIVE]), (vec![2, 2], vec![1., -0., f64::MAX, -2.])] {
            let original = Tensor::from_values(&dims, values).unwrap();
            let decoded = decode_npy(&encode_npy(&original).unwrap()).unwrap();
            assert_eq!(decoded.shape(), original.shape());
            assert_eq!(decoded.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), original.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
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
