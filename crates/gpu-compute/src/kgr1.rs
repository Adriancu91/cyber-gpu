//! C-183 G1 (lipsa L5) — writing and reading a KGR1 file of **F32** weights: the trained model read back from the
//! board goes to disk in Kronos's own format, and Kronos's start weights (L3) come in the same way.
//!
//! The format is Kronos's (hub `integrare/kronos/format_greutati.md`, read as a specification; the writer there is
//! `cyberspace/unelte/exporta_greutati.py`); this code is ours. Little-endian; the header, the key-values, the tensor
//! list, zeros up to a multiple of 32, then every tensor's numbers followed by zeros up to a multiple of 32. The tensors
//! are written in [`Arch::tensors`] order (`state_dict` order without `cap.weight`: the head is tied).
//!
//! Built in pieces ([`header_f32`], then [`tensor_bytes`] per tensor) so the OS never holds a second copy of the
//! 392 MB of #513. Pure functions, no I/O, no panics on any input.

use alloc::string::String;
use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::card::KeyValue;
use crate::train::{Arch, TensorSpec};

/// Alignment of the data area and of every tensor in it.
pub const ALIGN: usize = 32;
/// Tensor kinds of the tensor list.
pub const KIND_F32: u32 = 0;
pub const KIND_Q8_0: u32 = 1;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

fn pad(n: usize) -> usize {
    (ALIGN - n % ALIGN) % ALIGN
}

fn text(b: &mut Vec<u8>, t: &[u8]) {
    b.extend_from_slice(&(t.len() as u64).to_le_bytes());
    b.extend_from_slice(t);
}

/// The keys of a Kronos F32 file for `arch` (what `exporta_greutati.py --fel f32` writes): `kronos_gpt`, `f32`,
/// `sursa`, the shape, `ln_eps` 1e-5, tied head, and the tokenizer text when given.
pub fn kronos_f32_keys<'a>(
    arch: &Arch,
    sursa: &'a str,
    tokenizer: Option<&'a str>,
) -> Vec<(&'static str, KeyValue<'a>)> {
    let mut k = alloc::vec![
        ("arhitectura", KeyValue::Text("kronos_gpt")),
        ("fel", KeyValue::Text("f32")),
        ("sursa", KeyValue::Text(sursa)),
        ("n_straturi", KeyValue::Int(arch.layers as i64)),
        ("n_capete", KeyValue::Int(arch.heads as i64)),
        ("n_emb", KeyValue::Int(arch.n_emb as i64)),
        ("context", KeyValue::Int(arch.ctx as i64)),
        ("vocabular", KeyValue::Int(arch.vocab as i64)),
        ("ln_eps", KeyValue::Float(1e-5)),
        ("cap_legat", KeyValue::Int(1)),
    ];
    if let Some(t) = tokenizer {
        k.push(("tokenizer.bpe", KeyValue::Text(t)));
    }
    k
}

/// The bytes before the data area: header, key-values, tensor list (all F32, offsets in order), zeros up to 32.
pub fn header_f32(keys: &[(&str, KeyValue<'_>)], specs: &[TensorSpec]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"KGR1");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&(keys.len() as u64).to_le_bytes());
    b.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    for (k, v) in keys {
        text(&mut b, k.as_bytes());
        match v {
            KeyValue::Int(i) => {
                b.extend_from_slice(&1u32.to_le_bytes());
                b.extend_from_slice(&i.to_le_bytes());
            }
            KeyValue::Float(f) => {
                b.extend_from_slice(&2u32.to_le_bytes());
                b.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            KeyValue::Text(t) => {
                b.extend_from_slice(&3u32.to_le_bytes());
                text(&mut b, t.as_bytes());
            }
        }
    }
    let mut at = 0u64;
    for s in specs {
        text(&mut b, s.name.as_bytes());
        b.extend_from_slice(&(s.shape.len() as u32).to_le_bytes());
        for d in &s.shape {
            b.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        b.extend_from_slice(&KIND_F32.to_le_bytes());
        b.extend_from_slice(&at.to_le_bytes());
        let n = 4 * s.elements();
        at += (n + pad(n)) as u64;
    }
    b.resize(b.len() + pad(b.len()), 0);
    b
}

/// One tensor's piece of the data area: its f32 numbers, then zeros up to a multiple of 32.
pub fn tensor_bytes(data: &[f32]) -> Vec<u8> {
    let n = 4 * data.len();
    let mut b = Vec::with_capacity(n + pad(n));
    for x in data {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.resize(n + pad(n), 0);
    b
}

/// Bytes of the data area for these tensors.
pub fn data_bytes(specs: &[TensorSpec]) -> u64 {
    specs
        .iter()
        .map(|s| {
            let n = 4 * s.elements();
            (n + pad(n)) as u64
        })
        .sum()
}

/// The whole file in memory (for tests and small models; the OS writes [`header_f32`] and [`tensor_bytes`] in turn).
pub fn write_f32(
    arch: &Arch,
    keys: &[(&str, KeyValue<'_>)],
    params: &[Vec<f32>],
) -> GpuResult<Vec<u8>> {
    arch.check_params(params)?;
    let specs = arch.tensors();
    let mut f = header_f32(keys, &specs);
    f.reserve(data_bytes(&specs) as usize);
    for p in params {
        f.extend_from_slice(&tensor_bytes(p));
    }
    Ok(f)
}

/// One F32 tensor read from a file.
#[derive(Clone, Debug, PartialEq)]
pub struct F32Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

struct Cursor<'a> {
    f: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> GpuResult<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or(bad("kgr1: fisier taiat"))?;
        let s = self.f.get(self.at..end).ok_or(bad("kgr1: fisier taiat"))?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> GpuResult<u32> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }
    fn u64(&mut self) -> GpuResult<u64> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }
    fn len(&mut self) -> GpuResult<usize> {
        usize::try_from(self.u64()?).map_err(|_| bad("kgr1: marime prea mare"))
    }
    fn text(&mut self) -> GpuResult<&'a [u8]> {
        let n = self.len()?;
        self.take(n)
    }
}

/// Reads every tensor of a file whose tensors are all F32 (the key-values are skipped; [`crate::card::ModelCard`]
/// reads them). A Q8_0 tensor, an unknown kind or value kind, a tensor outside the file: an error.
pub fn read_f32(f: &[u8]) -> GpuResult<Vec<F32Tensor>> {
    let mut c = Cursor { f, at: 0 };
    if c.take(4)? != b"KGR1" {
        return Err(bad("kgr1: nu incepe cu KGR1"));
    }
    if c.u32()? != 1 {
        return Err(bad("kgr1: alta versiune decat 1"));
    }
    let n_kv = c.u64()?;
    let n_t = c.u64()?;
    for _ in 0..n_kv {
        c.text()?;
        match c.u32()? {
            1 | 2 => {
                c.u64()?;
            }
            3 => {
                c.text()?;
            }
            _ => return Err(bad("kgr1: felul unei valori necunoscut")),
        }
    }
    let mut list = Vec::new();
    for _ in 0..n_t {
        let name =
            core::str::from_utf8(c.text()?).map_err(|_| bad("kgr1: nume care nu e UTF-8"))?;
        let dims = c.u32()? as usize;
        if dims > 8 {
            return Err(bad("kgr1: prea multe dimensiuni"));
        }
        let mut shape = Vec::with_capacity(dims);
        let mut n = 1usize;
        for _ in 0..dims {
            let d = c.len()?;
            n = n.checked_mul(d).ok_or(bad("kgr1: marime prea mare"))?;
            shape.push(d);
        }
        match c.u32()? {
            KIND_F32 => {}
            KIND_Q8_0 => return Err(bad("kgr1: tensor Q8_0 (aici doar F32)")),
            _ => return Err(bad("kgr1: felul unui tensor necunoscut")),
        }
        let at = c.len()?;
        list.push((name, shape, n, at));
    }
    let start = c.at + pad(c.at);
    let mut out = Vec::with_capacity(list.len());
    for (name, shape, n, at) in list {
        let bytes = n.checked_mul(4).ok_or(bad("kgr1: marime prea mare"))?;
        let from = start.checked_add(at).ok_or(bad("kgr1: fisier taiat"))?;
        let end = from.checked_add(bytes).ok_or(bad("kgr1: fisier taiat"))?;
        let raw = f.get(from..end).ok_or(bad("kgr1: fisier taiat"))?;
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| f32::from_le_bytes(*q))
            .collect();
        out.push(F32Tensor {
            name: name.into(),
            shape,
            data,
        });
    }
    Ok(out)
}

/// The tensors of `arch` from a file's tensors: the same names and shapes, in [`Arch::tensors`] order (an extra
/// `cap.weight` is refused: the head is tied).
pub fn params_for(arch: &Arch, tensors: Vec<F32Tensor>) -> GpuResult<Vec<Vec<f32>>> {
    let specs = arch.tensors();
    if tensors.len() != specs.len() {
        return Err(bad("kgr1: alt numar de tensori decat modelul"));
    }
    let mut out = Vec::with_capacity(specs.len());
    for (t, s) in tensors.into_iter().zip(&specs) {
        if t.name != s.name || t.shape != s.shape {
            return Err(bad("kgr1: alt nume sau alta forma decat modelul"));
        }
        out.push(t.data);
    }
    Ok(out)
}

/// One key-value read from a file (owned: the start file is dropped before the trained model is written).
#[derive(Clone, Debug, PartialEq)]
pub enum OwnedValue {
    Int(i64),
    Float(f64),
    Text(String),
}

/// The keys Kronos's way back (`unelte/kgr1_in_model_pt.py`) needs besides the usual ones: without them a model
/// trained in the OS cannot become a `model.pt` for the exams (C-183 L10). `kronos.metadata` is optional there.
pub const KRONOS_BACK_KEYS: [&str; 3] = ["kronos.setari", "kronos.vocabular", "kronos.ordine"];

/// C-183 A0: every key-value of a KGR1 file, in file order (texts must be UTF-8).
pub fn read_keys(f: &[u8]) -> GpuResult<Vec<(String, OwnedValue)>> {
    let mut c = Cursor { f, at: 0 };
    if c.take(4)? != b"KGR1" {
        return Err(bad("kgr1: nu incepe cu KGR1"));
    }
    if c.u32()? != 1 {
        return Err(bad("kgr1: alta versiune decat 1"));
    }
    let n_kv = c.u64()?;
    c.u64()?;
    let utf8 = |b: &[u8]| -> GpuResult<String> {
        core::str::from_utf8(b)
            .map(String::from)
            .map_err(|_| bad("kgr1: text care nu e UTF-8"))
    };
    let mut out = Vec::new();
    for _ in 0..n_kv {
        let k = utf8(c.text()?)?;
        let v = match c.u32()? {
            1 => OwnedValue::Int(c.u64()? as i64),
            2 => OwnedValue::Float(f64::from_bits(c.u64()?)),
            3 => OwnedValue::Text(utf8(c.text()?)?),
            _ => return Err(bad("kgr1: felul unei valori necunoscut")),
        };
        out.push((k, v));
    }
    Ok(out)
}

/// C-183 A0: the keys of the model trained in the OS, from the keys of the package's `start_f32.kgr`: the same keys
/// in the same order, only `sursa` replaced (the start and the trained model share architecture, settings, vocabulary
/// and tensor order, so this is exact). Refused: a missing [`KRONOS_BACK_KEYS`] key or `sursa`, `fel` ≠ `f32`,
/// `arhitectura` ≠ `kronos_gpt`, or a shape key that differs from `arch`.
pub fn carry_keys(
    start: &[(String, OwnedValue)],
    arch: &Arch,
    sursa: &str,
) -> GpuResult<Vec<(String, OwnedValue)>> {
    let get = |k: &str| start.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let text_is = |k: &str, want: &str| matches!(get(k), Some(OwnedValue::Text(t)) if t == want);
    if !text_is("arhitectura", "kronos_gpt") {
        return Err(bad("kgr1: start fara arhitectura kronos_gpt"));
    }
    if !text_is("fel", "f32") {
        return Err(bad("kgr1: startul nu e F32"));
    }
    for k in KRONOS_BACK_KEYS {
        if !matches!(get(k), Some(OwnedValue::Text(_))) {
            return Err(bad(
                "kgr1: startul n-are cheile kronos.* (nu e scris de pachet_os / kgr1_in_model_pt)",
            ));
        }
    }
    let shape = [
        ("n_straturi", arch.layers),
        ("n_capete", arch.heads),
        ("n_emb", arch.n_emb),
        ("context", arch.ctx),
        ("vocabular", arch.vocab),
    ];
    for (k, want) in shape {
        if get(k) != Some(&OwnedValue::Int(want as i64)) {
            return Err(bad("kgr1: forma din cheile startului alta decat modelul"));
        }
    }
    if get("sursa").is_none() {
        return Err(bad("kgr1: startul n-are cheia sursa"));
    }
    Ok(start
        .iter()
        .map(|(k, v)| {
            if k == "sursa" {
                (k.clone(), OwnedValue::Text(sursa.into()))
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect())
}

/// Borrowed view of owned keys, for [`header_f32`] / [`write_f32`].
pub fn key_values(keys: &[(String, OwnedValue)]) -> Vec<(&str, KeyValue<'_>)> {
    keys.iter()
        .map(|(k, v)| {
            let v = match v {
                OwnedValue::Int(i) => KeyValue::Int(*i),
                OwnedValue::Float(f) => KeyValue::Float(*f),
                OwnedValue::Text(t) => KeyValue::Text(t.as_str()),
            };
            (k.as_str(), v)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{ModelCard, Quant};
    use crate::train::{M513, MIC};

    fn params(a: &Arch) -> Vec<Vec<f32>> {
        let mut s = 0x9e37_79b9u32;
        a.tensors()
            .iter()
            .map(|t| {
                (0..t.elements())
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        f32::from_bits(s & 0xbf7f_ffff) // finite, |x| < 2
                    })
                    .collect()
            })
            .collect()
    }

    /// R7 (crate part) + R9: round trip, the card, every truncation an error, Q8_0 refused.
    #[test]
    fn r7_round_trip_card_and_truncation() {
        let p = params(&MIC);
        let keys = kronos_f32_keys(&MIC, "test G1", Some("{\"versiune\":2}"));
        let f = write_f32(&MIC, &keys, &p).unwrap();
        let back = params_for(&MIC, read_f32(&f).unwrap()).unwrap();
        let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&back), bits(&p));
        let card = ModelCard::from_kgr1(&f).unwrap();
        assert_eq!(card.quant, Quant::F32);
        assert!(card.tied_head);
        assert_eq!(card.form(), (2, 4, 64, 32, 256));
        let h = header_f32(&keys, &MIC.tensors());
        assert_eq!(h.len() % ALIGN, 0);
        assert_eq!(f.len() as u64, h.len() as u64 + data_bytes(&MIC.tensors()));
        for n in (0..f.len()).step_by(97) {
            assert!(read_f32(&f[..n]).is_err(), "taiat la {n}");
        }
        // a Q8_0 tensor: flip the kind of the first tensor (right after its name, rank and dims)
        let mut q = f.clone();
        let name = MIC.tensors()[0].name.clone();
        let pos = q
            .windows(name.len())
            .position(|w| w == name.as_bytes())
            .unwrap()
            + name.len()
            + 4
            + 16;
        q[pos..pos + 4].copy_from_slice(&KIND_Q8_0.to_le_bytes());
        assert!(read_f32(&q).is_err());
        // the wrong model
        assert!(params_for(&M513, read_f32(&f).unwrap()).is_err());
        assert!(write_f32(&MIC, &keys, &p[..3]).is_err());
    }

    /// R8, CALCUL: the size of #513's F32 file.
    #[test]
    fn r8_size_of_513() {
        let specs = M513.tensors();
        assert_eq!(specs.len(), 148);
        assert!(specs.iter().all(|s| (4 * s.elements()) % ALIGN == 0));
        assert_eq!(data_bytes(&specs), 392_128_512);
        let h = header_f32(&kronos_f32_keys(&M513, "S160 din OS", None), &specs).len();
        assert!(h < 12 * 1024, "antetul {h}");
    }
}
