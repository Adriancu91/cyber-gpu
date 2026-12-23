//! C-210, e25-revizie-motor K2 and K5 (docs/C-210_K2_K5_K3.md): the library checks the OS's #513 checkpoint needs.
//!
//! - K2: a checkpoint whose w, m or v hold a value that is not a number must not take the place of the good one, and a
//!   resume must check m and v too, not only the losses, the norms and w ([`NonFinite`], [`write_target`],
//!   [`resume_check`]).
//! - K5: the checkpoint's signature carries the SHA-256 of the package's `ferestre.bin` and `index.json`, so a run on
//!   other data with the same shape does not resume from the middle of a list that is not its own ([`with_data`],
//!   [`data_of`], [`resume_data_verdict`]). Strict: a checkpoint written before (no fingerprint) is not resumed.
//!
//! Pure functions on host memory and strings: nothing here touches the board. The OS rows (`gpu_i14.rs`) are the OS
//! session's to change.

use alloc::format;
use alloc::string::String;

/// The suffix of the path a damaged checkpoint is written to (the good one at the usual path stays as it is).
pub const DAMAGED_SUFFIX: &str = ".nefinit";

/// The marker of the data fingerprint at the end of a signature.
pub const DATA_TAG: &str = "; date ferestre ";
const INDEX_TAG: &str = " index ";

/// How many values of each region of the optimizer state are not finite numbers (NaN or ±infinity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NonFinite {
    /// In the weights.
    pub w: usize,
    /// In AdamW's first moment.
    pub m: usize,
    /// In AdamW's second moment.
    pub v: usize,
    /// The first one met (region name as the checkpoint names its tensor, index), in the order w, m, v.
    pub first: Option<(&'static str, usize)>,
}

fn count(x: &[f32], name: &'static str, first: &mut Option<(&'static str, usize)>) -> usize {
    let mut n = 0;
    for (i, v) in x.iter().enumerate() {
        if !v.is_finite() {
            if first.is_none() {
                *first = Some((name, i));
            }
            n += 1;
        }
    }
    n
}

impl NonFinite {
    /// Counts the values that are not numbers in w, m and v (the tensor names of the #513 checkpoint).
    pub fn scan(w: &[f32], m: &[f32], v: &[f32]) -> Self {
        let mut first = None;
        let w = count(w, "greutati", &mut first);
        let m = count(m, "adam.m", &mut first);
        let v = count(v, "adam.v", &mut first);
        NonFinite { w, m, v, first }
    }

    /// All three regions together.
    pub fn total(&self) -> usize {
        self.w + self.m + self.v
    }

    /// No value that is not a number.
    pub fn clean(&self) -> bool {
        self.total() == 0
    }

    /// The row text the OS can put after the checkpoint row (empty when clean).
    pub fn row(&self) -> String {
        match self.first {
            None => String::new(),
            Some((name, i)) => format!(
                "valori care nu sunt numere: greutati {}, adam.m {}, adam.v {} (prima: {} [{}])",
                self.w, self.m, self.v, name, i
            ),
        }
    }
}

/// Where a checkpoint with `nf` is written: the usual `path` when clean; otherwise `path` + [`DAMAGED_SUFFIX`], so the
/// good checkpoint at `path` is not replaced and the damaged one stays for whoever wants to look at it.
pub fn write_target(path: &str, nf: &NonFinite) -> String {
    if nf.clean() {
        String::from(path)
    } else {
        format!("{}{}", path, DAMAGED_SUFFIX)
    }
}

/// The resume check on all five regions of a #513 checkpoint (losses, norms, w, m, v): `Err` names the first region
/// with a value that is not a number and how many it has.
pub fn resume_check(
    w: &[f32],
    m: &[f32],
    v: &[f32],
    losses: &[f32],
    norms: &[f32],
) -> Result<(), String> {
    let regions: [(&str, &[f32]); 5] = [
        ("pierderi", losses),
        ("norme", norms),
        ("greutati", w),
        ("adam.m", m),
        ("adam.v", v),
    ];
    for (name, x) in regions {
        let n = x.iter().filter(|v| !v.is_finite()).count();
        if n > 0 {
            return Err(format!(
                "punctul de pe disc are {} valori care nu sunt numere in {}",
                n, name
            ));
        }
    }
    Ok(())
}

fn is_sha_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// The SHA-256 of `bytes` as 64 lowercase hex digits (the fingerprint form [`with_data`] takes).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = crate::sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

/// `sig` with the data fingerprint appended: `; date ferestre <sha256 of ferestre.bin> index <sha256 of index.json>`
/// (64 lowercase hex digits each). Refuses a malformed fingerprint and a signature that already carries one.
pub fn with_data(sig: &str, windows_sha: &str, index_sha: &str) -> Result<String, String> {
    if !is_sha_hex(windows_sha) || !is_sha_hex(index_sha) {
        return Err(String::from(
            "amprenta datelor: trebuie 64 de cifre hexazecimale mici",
        ));
    }
    if sig.contains(DATA_TAG) {
        return Err(String::from("semnatura are deja amprenta datelor"));
    }
    Ok(format!(
        "{}{}{}{}{}",
        sig, DATA_TAG, windows_sha, INDEX_TAG, index_sha
    ))
}

/// The signature without its data fingerprint and the two fingerprints (`None` = a signature written without one).
pub fn data_of(sig: &str) -> Option<(&str, &str, &str)> {
    let at = sig.find(DATA_TAG)?;
    let rest = &sig[at + DATA_TAG.len()..];
    let (w, rest) = rest.split_at_checked(64)?;
    let i = rest.strip_prefix(INDEX_TAG)?;
    if !is_sha_hex(w) || !is_sha_hex(i) {
        return None;
    }
    Some((&sig[..at], w, i))
}

/// Whether the checkpoint on the disk (`on_disk`, its signature) belongs to the run of `now` (with fingerprint):
/// the same → `Ok`; another row → `Err` "alt rand"; the same row on other data → `Err` "alte date"; a checkpoint written
/// without a fingerprint → `Err` "fara amprenta datelor" (strict: the run starts from step 1).
pub fn resume_data_verdict(on_disk: &str, now: &str) -> Result<(), String> {
    let (base_now, w_now, i_now) = data_of(now)
        .ok_or_else(|| String::from("semnatura rularii de acum nu are amprenta datelor"))?;
    if on_disk == now {
        return Ok(());
    }
    match data_of(on_disk) {
        None if on_disk == base_now => Err(String::from(
            "punctul de pe disc e fara amprenta datelor (scris inainte de K5): nu se reia, rularea porneste de la pasul 1",
        )),
        None => Err(format!("punctul de pe disc e al altui rand ({})", on_disk)),
        Some((base, w, i)) if base == base_now => Err(format!(
            "punctul de pe disc e al aceluiasi rand pe alte date (ferestre {}..., index {}...; acum {}..., {}...): nu se reia",
            &w[..16],
            &i[..16],
            &w_now[..16],
            &i_now[..16]
        )),
        Some((base, _, _)) => Err(format!("punctul de pe disc e al altui rand ({})", base)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_and_target() {
        let nf = NonFinite::scan(&[1.0, 2.0], &[0.0, f32::NAN], &[f32::INFINITY, 1.0]);
        assert_eq!((nf.w, nf.m, nf.v, nf.total()), (0, 1, 1, 2));
        assert_eq!(nf.first, Some(("adam.m", 1)));
        assert_eq!(write_target("/k/p.ck", &nf), "/k/p.ck.nefinit");
        assert_eq!(write_target("/k/p.ck", &NonFinite::default()), "/k/p.ck");
    }

    #[test]
    fn sha_hex_of_abc() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
