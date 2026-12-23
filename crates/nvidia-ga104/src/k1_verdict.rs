//! C-210 K1 (review `e25-revizie-motor`, handover `f4cc9ec`): reads the first OS run with the clip fix against the rule
//! written BEFORE it (`integration/cyber-universe/C-210_K1_taierea.md`, the OS request `36dee32`):
//!
//! - **R-K1a:** the run's header shows the clip threshold 1,0 taken from `clip_threshold`, and `check_clip` passed —
//!   Yes only if both. The journal value `kt antrenare-513 taierea normei pe medie x1000` is read and reported beside it.
//! - **R-K1b:** step 1 is identical to the same run without the fix (clipping comes after the loss) — Yes if the step-1
//!   loss and gradient norm are the same. "The same run" = the same start model (the `start_f32.kgr` SHA-256 of the
//!   report): with another start step 1 differs for a reason that has nothing to do with clipping, so the answer is
//!   `Undecided`, never `No`. The comparison is at the report's printed precision (4 decimals), not at the bit.
//!
//! Pure text on reports the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_verdict::Answer;

/// The OS header line of a #513 run with accumulation (`gpu_i14.rs`, P6-593).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipHeader {
    /// The threshold on the mean of the micro-batches, ×1000 (`1,000` → 1000).
    pub threshold_milli: u32,
    /// How many micro-batches the mean is over.
    pub micro: u32,
    /// `check_clip: DA`.
    pub check_ok: bool,
}

/// Reads `taierea normei la 1,000 pe media celor 4 micro-loturi (…); check_clip: DA`.
pub fn parse_header(text: &str) -> Option<ClipHeader> {
    let line = text.lines().find(|l| l.contains("taierea normei la "))?;
    let rest = &line[line.find("taierea normei la ")? + "taierea normei la ".len()..];
    let num = rest.split_whitespace().next()?;
    let (int, frac) = num.split_once(',')?;
    if frac.len() != 3 {
        return None;
    }
    let threshold_milli = int.parse::<u32>().ok()? * 1000 + frac.parse::<u32>().ok()?;
    let after = &rest[rest.find("pe media celor ")? + "pe media celor ".len()..];
    let micro = after.split_whitespace().next()?.parse().ok()?;
    let check_ok = line.contains("check_clip: DA");
    Some(ClipHeader {
        threshold_milli,
        micro,
        check_ok,
    })
}

/// Reads the journal value `kt antrenare-513 taierea normei pe medie x1000 = 0x…` (hex or decimal).
pub fn parse_kt(text: &str) -> Option<u32> {
    const KEY: &str = "taierea normei pe medie x1000 = ";
    let line = text.lines().find(|l| l.contains(KEY))?;
    let v = line[line.find(KEY)? + KEY.len()..]
        .split_whitespace()
        .next()?;
    match v.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => v.parse().ok(),
    }
}

/// The start model's SHA-256 as printed (a prefix, e.g. `cf929935833db115`), from the `--start-pachet` line.
pub fn parse_start(text: &str) -> Option<&str> {
    let line = text
        .lines()
        .find(|l| l.contains("start_f32.kgr") && l.contains("SHA-256 "))?;
    let at = line.find("start_f32.kgr")?;
    let rest = &line[at..];
    let sha = &rest[rest.find("SHA-256 ")? + "SHA-256 ".len()..];
    let end = sha
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(sha.len());
    (end > 0).then(|| &sha[..end])
}

/// Step 1 of the #513 run: (loss, gradient norm) as printed.
pub fn parse_step1(text: &str) -> Option<(&str, &str)> {
    let line = text
        .lines()
        .find(|l| l.contains("#513") && l.contains(": pasul 1: pierderea "))?;
    let rest = &line[line.find(": pasul 1: pierderea ")? + ": pasul 1: pierderea ".len()..];
    let loss = rest.split(',').next()?.trim();
    let n = &rest[rest.find("norma gradientului ")? + "norma gradientului ".len()..];
    let norm = n.split(',').next()?.trim();
    Some((loss, norm))
}

/// Why R-K1b is undecided (or `None` when it is decided).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoReference {
    /// No run without the fix was given.
    Missing,
    /// The run without the fix started from another model (another `start_f32.kgr`).
    OtherStart,
    /// One of the two reports lacks the start or the step-1 line.
    Unreadable,
}

/// The verdict of one run with the fix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K1Verdict {
    pub header: Option<ClipHeader>,
    /// The journal's `x1000` value, when the journal was given and carries it.
    pub kt_milli: Option<u32>,
    pub r_k1a: Answer,
    pub r_k1b: Answer,
    pub r_k1b_why: Option<NoReference>,
}

/// Judges `fixed` (the run's rows) against the rule; `journal` = the GPU journal of the same run (optional),
/// `reference` = the rows of the same run without the fix (optional).
pub fn judge(fixed: &str, journal: Option<&str>, reference: Option<&str>) -> K1Verdict {
    let header = parse_header(fixed);
    let kt_milli = journal.and_then(parse_kt);
    let r_k1a = match header {
        None => Answer::Undecided,
        Some(h) if h.threshold_milli == 1000 && h.check_ok => Answer::Yes,
        Some(_) => Answer::No,
    };
    let (r_k1b, r_k1b_why) = match reference {
        None => (Answer::Undecided, Some(NoReference::Missing)),
        Some(r) => match (
            parse_start(fixed),
            parse_start(r),
            parse_step1(fixed),
            parse_step1(r),
        ) {
            (Some(a), Some(b), Some(s1), Some(s2)) => {
                let n = a.len().min(b.len());
                if a[..n] != b[..n] {
                    (Answer::Undecided, Some(NoReference::OtherStart))
                } else if s1 == s2 {
                    (Answer::Yes, None)
                } else {
                    (Answer::No, None)
                }
            }
            _ => (Answer::Undecided, Some(NoReference::Unreadable)),
        },
    };
    K1Verdict {
        header,
        kt_milli,
        r_k1a,
        r_k1b,
        r_k1b_why,
    }
}
