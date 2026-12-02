//! Workbook-owned, content-addressed tensor pool with explicit reachability-based reclamation.
//! Cloning a workbook clones the index but shares immutable payloads. No global registry.
use gridcraft_core::{CellError, MAX_TENSOR_ELEMENTS, MAX_TENSOR_RANK, TENSOR_REFERENCE_PREFIX, TensorBuffer};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
    ser::{SerializeMap, SerializeSeq, SerializeStruct},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

pub const MAX_STORE_ELEMENTS: usize = 4 * MAX_TENSOR_ELEMENTS;
pub const MAX_STORE_OBJECTS: usize = 256;
type Entries = BTreeMap<String, Arc<TensorBuffer>>;

// Keep the logical charge and its index under one lock. The charge counts
// every shape separately, even when reshape shares the same allocation.
#[derive(Clone, Default)]
struct Pool {
    entries: Entries,
    elements: usize,
}

impl Pool {
    fn recount(&mut self) {
        self.elements = self.entries.values().map(|data| data.len()).sum();
    }
}

#[derive(Default)]
pub struct TensorStore {
    pool: Mutex<Pool>,
}

impl TensorStore {
    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(|e| {
            let mut pool = e.into_inner();
            // Recover the derived counter before trusting it after a panic.
            pool.recount();
            self.pool.clear_poison();
            pool
        })
    }
    pub fn is_empty(&self) -> bool {
        self.lock().entries.is_empty()
    }
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }
    pub fn get(&self, key: &str) -> Option<Arc<TensorBuffer>> {
        if key.len() != 69 || !key.starts_with(TENSOR_REFERENCE_PREFIX) {
            return None;
        }
        self.lock().entries.get(key).cloned()
    }
    pub(crate) fn keys(&self) -> BTreeSet<String> {
        self.lock().entries.keys().cloned().collect()
    }

    /// Copy immutable payloads referenced by serialized content, including nested values and
    /// formula literals. A failed scan or budget check refuses the enclosing edit.
    pub fn import_referenced<T: Serialize>(&self, source: &Self, content: &T) -> Result<(), CellError> {
        if source.is_empty() {
            return Ok(());
        }
        let keys = crate::tensor_gc::referenced_keys(source, content).ok_or(CellError::Num)?;
        let incoming = keys
            .into_iter()
            .map(|key| {
                let data = source.get(&key).ok_or(CellError::Ref)?;
                Ok((key, data))
            })
            .collect::<Result<Vec<_>, CellError>>()?;
        // Preflight the complete import under the destination lock. Never leave a
        // partial set of new entries if a later tensor exceeds the pool budget.
        let mut pool = self.lock();
        let mut count = pool.entries.len();
        let mut total = pool.elements;
        for (key, data) in &incoming {
            if !pool.entries.contains_key(key) {
                count = count.checked_add(1).ok_or(CellError::Num)?;
                total = total.checked_add(data.len()).ok_or(CellError::Num)?;
            }
        }
        if count > MAX_STORE_OBJECTS || total > MAX_STORE_ELEMENTS {
            return Err(CellError::Num);
        }
        for (key, data) in incoming {
            pool.entries.entry(key).or_insert(data);
        }
        pool.elements = total;
        Ok(())
    }

    /// Logical payload bytes, including separate shapes that share an allocation.
    pub fn logical_payload_bytes(&self) -> usize {
        self.lock().elements * std::mem::size_of::<f64>()
    }

    /// Payload bytes uniquely retained by this index compared with another snapshot.
    /// Shared reshape buffers count once; metadata and spare allocation capacity are excluded.
    /// Clone the Arc handles separately so opposing comparisons never hold both locks.
    pub fn retained_payload_bytes_against(&self, other: &Self) -> usize {
        if std::ptr::eq(self, other) {
            return 0;
        }
        let older: Vec<_> = self.lock().entries.values().cloned().collect();
        let newer: Vec<_> = other.lock().entries.values().cloned().collect();
        let mut counted: Vec<&TensorBuffer> = Vec::new();
        let mut bytes = 0usize;
        for data in &older {
            if newer.iter().any(|next| data.shares_values(next)) || counted.iter().any(|prev| data.shares_values(prev)) {
                continue;
            }
            counted.push(data.as_ref());
            bytes = bytes.saturating_add(data.len() * std::mem::size_of::<f64>());
        }
        bytes
    }

    /// Low-level sweep of a single snapshot, only at a quiescent boundary.
    /// The caller must supply ALL live AXT2 keys, including indirect and runtime references;
    /// this method does not discover roots. Other workbook snapshots retain their own indexes.
    /// An unknown root fails closed before any entry is removed.
    pub fn retain_reachable(&mut self, live: &BTreeSet<String>) -> Result<usize, CellError> {
        let mut pool = self.lock();
        if live.iter().any(|key| !pool.entries.contains_key(key)) {
            return Err(CellError::Ref);
        }
        let before = pool.entries.len();
        pool.entries.retain(|key, _| live.contains(key));
        pool.recount();
        Ok(before - pool.entries.len())
    }

    pub fn insert(&self, data: Arc<TensorBuffer>) -> Result<String, CellError> {
        let key = data.content_key().to_owned();
        let mut pool = self.lock();
        if pool.entries.contains_key(&key) {
            return Ok(key);
        }
        let total = pool.elements.checked_add(data.len()).ok_or(CellError::Num)?;
        if pool.entries.len() >= MAX_STORE_OBJECTS || total > MAX_STORE_ELEMENTS {
            return Err(CellError::Num);
        }
        pool.entries.insert(key.clone(), data);
        pool.elements = total;
        Ok(key)
    }
}

impl Clone for TensorStore {
    fn clone(&self) -> Self {
        Self { pool: Mutex::new(self.lock().clone()) }
    }
}
impl fmt::Debug for TensorStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorStore").field("objects", &self.len()).finish()
    }
}
impl PartialEq for TensorStore {
    fn eq(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        let keys: Vec<_> = self.lock().entries.keys().cloned().collect();
        keys.iter().eq(other.lock().entries.keys())
    }
}

// Serialize exact IEEE-754 bits as JSON integers; avoid decimal conversion and any precision loss.
struct Bits<'a>(&'a [f64]);
impl Serialize for Bits<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(self.0.len()))?;
        for x in self.0 {
            seq.serialize_element(&x.to_bits())?;
        }
        seq.end()
    }
}
struct Stored<'a>(&'a TensorBuffer);
impl Serialize for Stored<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut st = s.serialize_struct("Tensor", 2)?;
        st.serialize_field("shape", self.0.shape())?;
        st.serialize_field("bits", &Bits(self.0.values()))?;
        st.end()
    }
}
impl Serialize for TensorStore {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let entries = self.lock().entries.clone();
        let mut map = s.serialize_map(Some(entries.len()))?;
        for (key, value) in &entries {
            map.serialize_entry(key, &Stored(value))?;
        }
        map.end()
    }
}
struct BoundedValues(Vec<f64>);
struct ValuesSeed(usize);
impl<'de> DeserializeSeed<'de> for ValuesSeed {
    type Value = BoundedValues;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        struct V(usize);
        impl<'de> Visitor<'de> for V {
            type Value = BoundedValues;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("bounded sequence of finite f64 bit patterns")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(bits) = seq.next_element::<u64>()? {
                    if values.len() >= self.0 {
                        return Err(de::Error::custom("tensor element limit"));
                    }
                    let value = f64::from_bits(bits);
                    if !value.is_finite() {
                        return Err(de::Error::custom("nonfinite tensor"));
                    }
                    if values.len() == values.capacity() {
                        values.try_reserve(1).map_err(de::Error::custom)?;
                    }
                    values.push(value);
                }
                Ok(BoundedValues(values))
            }
        }
        d.deserialize_seq(V(self.0.min(MAX_TENSOR_ELEMENTS)))
    }
}
struct BoundedShape(Vec<usize>);
impl<'de> Deserialize<'de> for BoundedShape {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = BoundedShape;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("bounded nonempty-axis tensor shape")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut shape = Vec::new();
                while let Some(axis) = seq.next_element::<usize>()? {
                    if shape.len() >= MAX_TENSOR_RANK || axis == 0 {
                        return Err(de::Error::custom("invalid tensor axis or rank"));
                    }
                    shape.push(axis);
                }
                TensorBuffer::element_count(&shape).map_err(de::Error::custom)?;
                Ok(BoundedShape(shape))
            }
        }
        d.deserialize_seq(V)
    }
}

struct Wire {
    shape: BoundedShape,
    bits: BoundedValues,
}

// Apply the remaining workbook budget while decoding, not after allocating a
// complete additional tensor. JSON field order is not significant.
struct WireSeed(usize);
impl<'de> DeserializeSeed<'de> for WireSeed {
    type Value = Wire;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Wire, D::Error> {
        struct V(usize);
        impl<'de> Visitor<'de> for V {
            type Value = Wire;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("tensor shape and bounded exact-bit payload")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Wire, A::Error> {
                let mut shape: Option<BoundedShape> = None;
                let mut bits: Option<BoundedValues> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "shape" => {
                            if shape.is_some() {
                                return Err(de::Error::duplicate_field("shape"));
                            }
                            let parsed: BoundedShape = map.next_value()?;
                            let count = TensorBuffer::element_count(&parsed.0).map_err(de::Error::custom)?;
                            if count > self.0 || bits.as_ref().is_some_and(|b| b.0.len() != count) {
                                return Err(de::Error::custom("tensor shape or remaining pool budget"));
                            }
                            shape = Some(parsed);
                        }
                        "bits" => {
                            if bits.is_some() {
                                return Err(de::Error::duplicate_field("bits"));
                            }
                            let limit = match &shape {
                                Some(shape) => TensorBuffer::element_count(&shape.0).map_err(de::Error::custom)?.min(self.0),
                                None => self.0,
                            };
                            bits = Some(map.next_value_seed(ValuesSeed(limit))?);
                        }
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                let shape = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
                let bits = bits.ok_or_else(|| de::Error::missing_field("bits"))?;
                if TensorBuffer::element_count(&shape.0).map_err(de::Error::custom)? != bits.0.len() {
                    return Err(de::Error::custom("tensor shape does not match payload"));
                }
                Ok(Wire { shape, bits })
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Wire, A::Error> {
                let shape: BoundedShape = seq.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let count = TensorBuffer::element_count(&shape.0).map_err(de::Error::custom)?;
                if count > self.0 {
                    return Err(de::Error::custom("remaining tensor pool budget"));
                }
                let bits = seq.next_element_seed(ValuesSeed(count))?.ok_or_else(|| de::Error::invalid_length(1, &self))?;
                if bits.0.len() != count {
                    return Err(de::Error::custom("tensor shape does not match payload"));
                }
                Ok(Wire { shape, bits })
            }
        }
        d.deserialize_struct("Wire", &["shape", "bits"], V(self.0.min(MAX_TENSOR_ELEMENTS)))
    }
}
impl<'de> Deserialize<'de> for TensorStore {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = TensorStore;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("bounded content-addressed tensor map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let store = TensorStore::default();
                let mut remaining = MAX_STORE_ELEMENTS;
                while let Some(key) = map.next_key::<String>()? {
                    let valid_key = key
                        .strip_prefix(TENSOR_REFERENCE_PREFIX)
                        .is_some_and(|digest| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
                    if !valid_key || store.len() >= MAX_STORE_OBJECTS || store.get(&key).is_some() {
                        return Err(de::Error::custom("invalid, duplicate or excessive tensor entries"));
                    }
                    let wire = map.next_value_seed(WireSeed(remaining))?;
                    let value = TensorBuffer::new(wire.shape.0, wire.bits.0).map_err(de::Error::custom)?;
                    remaining = remaining.checked_sub(value.len()).ok_or_else(|| de::Error::custom("tensor pool budget"))?;
                    let actual = store.insert(Arc::new(value)).map_err(de::Error::custom)?;
                    if actual != key {
                        return Err(de::Error::custom("tensor content hash mismatch"));
                    }
                }
                Ok(store)
            }
        }
        d.deserialize_map(V)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dedup_clone_and_roundtrip() {
        let s = TensorStore::default();
        let t = Arc::new(TensorBuffer::new(vec![100_000], vec![1.25; 100_000]).unwrap());
        let key = s.insert(t.clone()).unwrap();
        assert_eq!(s.insert(t.clone()).unwrap(), key);
        assert_eq!(s.len(), 1);
        let clone = s.clone();
        assert!(Arc::ptr_eq(&clone.get(&key).unwrap(), &t));
        let bytes = serde_json::to_vec(&s).unwrap();
        let reopened: TensorStore = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reopened.get(&key).unwrap().values(), t.values());
        assert_eq!(s, reopened);
    }
    #[test]
    fn logical_charge_matches_index_after_import_clone_and_sweep() {
        let mut dest = TensorStore::default();
        let source = TensorStore::default();
        let data = Arc::new(TensorBuffer::new(vec![6], vec![1.; 6]).unwrap());
        let first = source.insert(data.clone()).unwrap();
        let second = source.insert(Arc::new(data.reshape(vec![2, 3]).unwrap())).unwrap();
        dest.import_referenced(&source, &[&first, &second]).unwrap();
        dest.import_referenced(&source, &first).unwrap();
        assert_eq!(dest.logical_payload_bytes(), 12 * 8);
        assert_eq!(dest.retained_payload_bytes_against(&TensorStore::default()), 6 * 8);
        let snapshot = dest.clone();
        assert!(dest.retain_reachable(&BTreeSet::from(["missing".to_owned()])).is_err());
        assert_eq!(dest.logical_payload_bytes(), 12 * 8);
        assert_eq!(dest.retain_reachable(&BTreeSet::from([first])).unwrap(), 1);
        assert_eq!(dest.logical_payload_bytes(), 6 * 8);
        assert_eq!(snapshot.logical_payload_bytes(), 12 * 8);
        let reopened: TensorStore = serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
        assert_eq!(reopened.logical_payload_bytes(), snapshot.logical_payload_bytes());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn concurrent_insert_deduplicates_and_charges_under_one_lock() {
        let store = TensorStore::default();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let store = &store;
                scope.spawn(move || {
                    for i in 0..32 {
                        let data = Arc::new(TensorBuffer::new(vec![2], vec![f64::from(i); 2]).unwrap());
                        store.insert(data).unwrap();
                    }
                });
            }
        });
        assert_eq!(store.len(), 32);
        assert_eq!(store.logical_payload_bytes(), 32 * 2 * 8);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn poisoned_pool_recounts_before_admitting_more_data() {
        let store = TensorStore::default();
        let data = Arc::new(TensorBuffer::new(vec![2], vec![1.; 2]).unwrap());
        store.insert(data).unwrap();
        let result = std::panic::catch_unwind(|| {
            let mut pool = store.pool.lock().unwrap();
            pool.elements = 0;
            panic!("simulated interruption before updating logical charge");
        });
        assert!(result.is_err());
        assert_eq!(store.logical_payload_bytes(), 16);
        assert!(!store.pool.is_poisoned());
    }

    #[test]
    fn retained_bytes_count_shared_reshape_payload_once() {
        let older = TensorStore::default();
        let newer = TensorStore::default();
        let data = Arc::new(TensorBuffer::new(vec![4], vec![1.; 4]).unwrap());
        older.insert(data.clone()).unwrap();
        older.insert(Arc::new(data.reshape(vec![2, 2]).unwrap())).unwrap();
        assert_eq!(older.logical_payload_bytes(), 64);
        assert_eq!(older.retained_payload_bytes_against(&newer), 32);
        newer.insert(data).unwrap();
        assert_eq!(older.retained_payload_bytes_against(&newer), 0);
        assert_eq!(older.retained_payload_bytes_against(&older), 0);
    }

    #[test]
    fn sweep_is_atomic_and_other_snapshots_keep_payloads_alive() {
        let mut store = TensorStore::default();
        let data = Arc::new(TensorBuffer::new(vec![2], vec![1., 2.]).unwrap());
        let weak = Arc::downgrade(&data);
        let dead = store.insert(data).unwrap();
        let live = store.insert(Arc::new(TensorBuffer::new(vec![1], vec![3.]).unwrap())).unwrap();
        let snapshot = store.clone();
        assert!(store.retain_reachable(&BTreeSet::from([String::from("missing")])).is_err());
        assert_eq!(store.len(), 2);
        assert_eq!(store.retain_reachable(&BTreeSet::from([live.clone()])).unwrap(), 1);
        assert!(store.get(&dead).is_none());
        assert!(store.get(&live).is_some());
        assert!(weak.upgrade().is_some());
        assert!(snapshot.get(&dead).is_some());
        assert_eq!(snapshot.retained_payload_bytes_against(&store), 16);
        drop(snapshot);
        assert!(weak.upgrade().is_none());
        let reopened: TensorStore = serde_json::from_slice(&serde_json::to_vec(&store).unwrap()).unwrap();
        assert_eq!(reopened, store);
        assert_eq!(store.retain_reachable(&BTreeSet::from([live])).unwrap(), 0);
    }

    #[test]
    fn shared_clipboard_and_history_indexes_release_only_after_last_owner() {
        let mut current = TensorStore::default();
        let data = Arc::new(TensorBuffer::new(vec![4], vec![2.; 4]).unwrap());
        let weak = Arc::downgrade(&data);
        let key = current.insert(data).unwrap();
        let history = current.clone();
        let clipboard = TensorStore::default();
        clipboard.import_referenced(&current, &key).unwrap();
        let dest = TensorStore::default();
        dest.import_referenced(&clipboard, &key).unwrap();
        assert_eq!(current.retain_reachable(&BTreeSet::new()).unwrap(), 1);
        assert_eq!(current.logical_payload_bytes(), 0);
        drop(history);
        drop(clipboard);
        assert!(weak.upgrade().is_some());
        assert_eq!(dest.logical_payload_bytes(), 32);
        drop(dest);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn referenced_import_is_atomic_at_object_budget() {
        let source = TensorStore::default();
        let dest = TensorStore::default();
        for i in 0..MAX_STORE_OBJECTS - 1 {
            dest.insert(Arc::new(TensorBuffer::new(vec![1], vec![i as f64]).unwrap())).unwrap();
        }
        let a = source.insert(Arc::new(TensorBuffer::new(vec![1], vec![-1.]).unwrap())).unwrap();
        let b = source.insert(Arc::new(TensorBuffer::new(vec![1], vec![-2.]).unwrap())).unwrap();
        let before = dest.clone();
        assert_eq!(dest.import_referenced(&source, &[&a, &b]), Err(CellError::Num));
        assert_eq!(dest, before);
        assert!(dest.get(&a).is_none());
        assert!(dest.get(&b).is_none());
        dest.import_referenced(&source, &a).unwrap();
        dest.import_referenced(&source, &a).unwrap();
        assert_eq!(dest.len(), MAX_STORE_OBJECTS);
        assert!(Arc::ptr_eq(&dest.get(&a).unwrap(), &source.get(&a).unwrap()));
    }

    #[test]
    fn wire_enforces_remaining_budget_in_both_field_orders() {
        for raw in [
            r#"{"shape":[3],"bits":[0,0,0]}"#,
            r#"{"bits":[0,0,0],"shape":[3]}"#,
            r#"{"shape":[2],"bits":[0,0,0]}"#,
            r#"{"bits":[0],"shape":[2]}"#,
            r#"{"shape":[1],"shape":[1],"bits":[0]}"#,
            r#"{"shape":[1],"bits":[0],"bits":[0]}"#,
        ] {
            assert!(WireSeed(2).deserialize(&mut serde_json::Deserializer::from_str(raw)).is_err(), "{raw}");
        }
        for raw in [r#"{"shape":[2],"bits":[0,9223372036854775808]}"#, r#"{"bits":[0,9223372036854775808],"shape":[2]}"#] {
            let wire = WireSeed(2).deserialize(&mut serde_json::Deserializer::from_str(raw)).unwrap();
            assert_eq!(wire.shape.0, vec![2]);
            assert_eq!(wire.bits.0[0].to_bits(), 0);
            assert_eq!(wire.bits.0[1].to_bits(), (-0_f64).to_bits());
        }
        assert!(WireSeed(0).deserialize(&mut serde_json::Deserializer::from_str(r#"{"shape":[],"bits":[0]}"#)).is_err());
    }

    #[test]
    fn wire_rejects_invalid_rank_and_zero_axis() {
        let data = TensorBuffer::new(vec![1], vec![1.]).unwrap();
        for shape in [vec![1; MAX_TENSOR_RANK + 1], vec![0], vec![MAX_TENSOR_ELEMENTS, 2]] {
            let wire = serde_json::json!({ (data.content_key()): { "shape": shape, "bits": [1_f64.to_bits()] } });
            assert!(serde_json::from_value::<TensorStore>(wire).is_err());
        }
    }

    #[test]
    fn wrong_hash_and_nonfinite_refused() {
        let bad = r#"{"AXT2|wrong":{"shape":[1],"bits":[4607182418800017408]}}"#;
        assert!(serde_json::from_str::<TensorStore>(bad).is_err());
        assert!(TensorBuffer::new(vec![1], vec![f64::NAN]).is_err());
        assert!(TensorBuffer::element_count(&[MAX_TENSOR_ELEMENTS, 2]).is_err());
    }
}

#[cfg(test)]
#[test]
fn full_engine_capacity_can_be_stored_and_shared() {
    let s = TensorStore::default();
    let data = Arc::new(TensorBuffer::new(vec![256, 256, 128], vec![0.5; MAX_TENSOR_ELEMENTS]).unwrap());
    let key = s.insert(data.clone()).unwrap();
    assert_eq!(s.get(&key).unwrap().len(), 8_388_608);
    assert!(Arc::ptr_eq(&s.clone().get(&key).unwrap(), &data));
    assert_eq!(s.len(), 1);
}
