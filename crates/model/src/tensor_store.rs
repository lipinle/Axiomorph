//! Workbook-owned, append-only, content-addressed tensor pool.
//! Cloning a workbook clones the index but shares immutable payloads. No global registry.
use std::{collections::BTreeMap, fmt, sync::{Arc, Mutex, MutexGuard}};
use gridcraft_core::{CellError, TensorBuffer, MAX_TENSOR_ELEMENTS, TENSOR_REFERENCE_PREFIX};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::{self, MapAccess, SeqAccess, Visitor}, ser::{SerializeMap, SerializeSeq, SerializeStruct}};
use sha2::{Digest, Sha256};

pub const MAX_STORE_ELEMENTS: usize = 4 * MAX_TENSOR_ELEMENTS;
pub const MAX_STORE_OBJECTS: usize = 256;
type Entries = BTreeMap<String, Arc<TensorBuffer>>;

#[derive(Default)]
pub struct TensorStore { entries: Mutex<Entries> }

impl TensorStore {
    fn lock(&self)->MutexGuard<'_,Entries>{
        self.entries.lock().unwrap_or_else(|e|e.into_inner())
    }
    pub fn is_empty(&self)->bool{self.lock().is_empty()}
    pub fn len(&self)->usize{self.lock().len()}
    pub fn get(&self,key:&str)->Option<Arc<TensorBuffer>>{
        if key.len()!=69 || !key.starts_with(TENSOR_REFERENCE_PREFIX){return None;}
        self.lock().get(key).cloned()
    }
    pub fn insert(&self, data:Arc<TensorBuffer>)->Result<String,CellError>{
        let key=content_key(&data);
        let mut entries=self.lock();
        if entries.contains_key(&key){return Ok(key);}
        let total:usize=entries.values().map(|v|v.len()).sum();
        if entries.len()>=MAX_STORE_OBJECTS || total.checked_add(data.len()).is_none_or(|n|n>MAX_STORE_ELEMENTS){
            return Err(CellError::Num);
        }
        entries.insert(key.clone(),data);
        Ok(key)
    }
}

fn content_key(data:&TensorBuffer)->String{
    let mut h=Sha256::new();
    h.update(b"Axiomorph tensor f64 row-major v2");
    h.update((data.shape().len() as u64).to_le_bytes());
    for &d in data.shape(){h.update((d as u64).to_le_bytes());}
    // Hash chunks rather than invoking the digest once per scalar.
    let mut buf=[0_u8;8192];
    for chunk in data.values().chunks(1024){
        for (x,out) in chunk.iter().zip(buf.chunks_exact_mut(8)){out.copy_from_slice(&x.to_bits().to_le_bytes());}
        h.update(&buf[..chunk.len()*8]);
    }
    let mut key=String::from(TENSOR_REFERENCE_PREFIX);
    use std::fmt::Write;
    for b in h.finalize(){let _=write!(&mut key,"{b:02x}");}
    key
}
impl Clone for TensorStore{
    fn clone(&self)->Self{Self{entries:Mutex::new(self.lock().clone())}}
}
impl fmt::Debug for TensorStore{
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{
        f.debug_struct("TensorStore").field("objects",&self.len()).finish()
    }
}
impl PartialEq for TensorStore{
    fn eq(&self,other:&Self)->bool{
        if std::ptr::eq(self,other){return true;}
        let keys:Vec<_>=self.lock().keys().cloned().collect();
        keys.iter().eq(other.lock().keys())
    }
}

// Serialize exact IEEE-754 bits as JSON integers; avoid decimal conversion and any precision loss.
struct Bits<'a>(&'a [f64]);
impl Serialize for Bits<'_>{
    fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
        let mut seq=s.serialize_seq(Some(self.0.len()))?;
        for x in self.0{seq.serialize_element(&x.to_bits())?;}
        seq.end()
    }
}
struct Stored<'a>(&'a TensorBuffer);
impl Serialize for Stored<'_>{
    fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
        let mut st=s.serialize_struct("Tensor",2)?;
        st.serialize_field("shape",self.0.shape())?;
        st.serialize_field("bits",&Bits(self.0.values()))?;
        st.end()
    }
}
impl Serialize for TensorStore{
    fn serialize<S:Serializer>(&self,s:S)->Result<S::Ok,S::Error>{
        let entries=self.lock().clone();
        let mut map=s.serialize_map(Some(entries.len()))?;
        for (key,value) in &entries{map.serialize_entry(key,&Stored(value))?;}
        map.end()
    }
}
struct BoundedValues(Vec<f64>);
impl<'de> Deserialize<'de> for BoundedValues{
    fn deserialize<D:Deserializer<'de>>(d:D)->Result<Self,D::Error>{
        struct V;
        impl<'de> Visitor<'de> for V{
            type Value=BoundedValues;
            fn expecting(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{f.write_str("bounded sequence of finite f64 bit patterns")}
            fn visit_seq<A:SeqAccess<'de>>(self,mut seq:A)->Result<Self::Value,A::Error>{
                let mut values=Vec::new();
                while let Some(bits)=seq.next_element::<u64>()?{
                    if values.len()>=MAX_TENSOR_ELEMENTS{return Err(de::Error::custom("tensor element limit"));}
                    let value=f64::from_bits(bits);
                    if !value.is_finite(){return Err(de::Error::custom("nonfinite tensor"));}
                    values.push(value);
                }
                Ok(BoundedValues(values))
            }
        }
        d.deserialize_seq(V)
    }
}
#[derive(Deserialize)]
struct Wire{shape:Vec<usize>,bits:BoundedValues}
impl<'de> Deserialize<'de> for TensorStore{
    fn deserialize<D:Deserializer<'de>>(d:D)->Result<Self,D::Error>{
        struct V;
        impl<'de> Visitor<'de> for V{
            type Value=TensorStore;
            fn expecting(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{f.write_str("bounded content-addressed tensor map")}
            fn visit_map<A:MapAccess<'de>>(self,mut map:A)->Result<Self::Value,A::Error>{
                let store=TensorStore::default();
                while let Some(key)=map.next_key::<String>()?{
                    if store.len()>=MAX_STORE_OBJECTS || store.get(&key).is_some(){return Err(de::Error::custom("duplicate or excessive tensor entries"));}
                    let wire:Wire=map.next_value()?;
                    let value=TensorBuffer::new(wire.shape,wire.bits.0).map_err(de::Error::custom)?;
                    let actual=store.insert(Arc::new(value)).map_err(de::Error::custom)?;
                    if actual!=key{return Err(de::Error::custom("tensor content hash mismatch"));}
                }
                Ok(store)
            }
        }
        d.deserialize_map(V)
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn dedup_clone_and_roundtrip(){
        let s=TensorStore::default();
        let t=Arc::new(TensorBuffer::new(vec![100_000],vec![1.25;100_000]).unwrap());
        let key=s.insert(t.clone()).unwrap();
        assert_eq!(s.insert(t.clone()).unwrap(),key);
        assert_eq!(s.len(),1);
        let clone=s.clone();
        assert!(Arc::ptr_eq(&clone.get(&key).unwrap(),&t));
        let bytes=serde_json::to_vec(&s).unwrap();
        let reopened:TensorStore=serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reopened.get(&key).unwrap().values(),t.values());
        assert_eq!(s,reopened);
    }
    #[test]
    fn wrong_hash_and_nonfinite_refused(){
        let bad=r#"{"AXT2|wrong":{"shape":[1],"bits":[4607182418800017408]}}"#;
        assert!(serde_json::from_str::<TensorStore>(bad).is_err());
        assert!(TensorBuffer::new(vec![1],vec![f64::NAN]).is_err());
        assert!(TensorBuffer::element_count(&[MAX_TENSOR_ELEMENTS,2]).is_err());
    }
}

#[cfg(test)]
#[test]
fn full_engine_capacity_can_be_stored_and_shared(){
    let s=TensorStore::default();
    let data=Arc::new(TensorBuffer::new(vec![256,256,128],vec![0.5;MAX_TENSOR_ELEMENTS]).unwrap());
    let key=s.insert(data.clone()).unwrap();
    assert_eq!(s.get(&key).unwrap().len(),8_388_608);
    assert!(Arc::ptr_eq(&s.clone().get(&key).unwrap(),&data));
    assert_eq!(s.len(),1);
}
