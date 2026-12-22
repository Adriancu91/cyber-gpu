//! C-206 point 5, the Cyber-GPU part — what the Claude bridge may say about the video card, **read-only**.
//!
//! The bridge (OS `kernel/src/net/punte.rs`) must never touch the card: no RM command, no register, not even the RUSD
//! page. It only reads a copy in RAM ([`CardSnapshot`]) that the OS's own training loop already makes at each of its
//! dashboard readings (`EarlyDashboard::read_at`, `StepSample`). This module decides, from that copy and the clock,
//! what may honestly be said:
//!
//! - [`CardView::Live`] — the driver is polling and the copy is younger than the thermal watch's `silent_ms`
//!   (10 s): the values are shown as *measured, N s ago*, with the 80 / 85 / 70 °C band and whether a new job may start.
//! - [`CardView::Silent`] — the driver is polling but the copy is older than `silent_ms` (or its age is unknown): no
//!   value is presented as current; the text says the watch would stop the work.
//! - [`CardView::Idle`] — no job owns the card (GSP-RM is not running, so there is nothing to read without starting
//!   the card): the temperature now is *unknown*; the last copy, if any, is shown only as "the last reading, N min ago".
//! - [`CardView::Missing`] — no NVIDIA card was found on PCI at boot.
//!
//! Pure logic, checked **only in SIMULARE** (T496, synthetic dashboards). Nothing here was run on the RTX 3070 Ti.
//! The texts are ASCII (no diacritics), like the OS's other bridge lines.

use super::perf::Pstate;
use super::rusd::{Dashboard, reason};
use super::rusd_watch::{STOP_REASONS, ThermalLimits, may_start};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// The copy the OS keeps of its last dashboard reading (written by the training loop, read by the bridge).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardSnapshot {
    pub dash: Dashboard,
    /// The OS's monotonic clock (ms since boot) when the page was read.
    pub read_at_ms: u64,
    /// How old the temperature value already was at that reading (`StepSample::age_ms`: 0 = a new mark;
    /// `None` = the mark was not read, so the value's age is unknown).
    pub value_age_ms: Option<u64>,
    /// The thermal watch had stopped the work at that reading.
    pub watch_stopped: bool,
}

/// What the OS knows besides the copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardFacts {
    /// An NVIDIA display controller was found on PCI at boot.
    pub present: bool,
    /// A job holds the card and GSP-RM is polling the dashboard now.
    pub polling: bool,
}

/// The temperature band against the thermal watch's limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    /// At or below `resume_c`: a new job may start (if no stop reason is set).
    Cool,
    /// Above `resume_c`, below `warn_c`.
    Normal,
    /// At or above `warn_c`, below `stop_c`.
    Warn,
    /// At or above `stop_c`: the watch stops the work.
    Stop,
}

impl Band {
    pub fn of(limits: &ThermalLimits, temp_c: i32) -> Band {
        if temp_c >= limits.stop_c {
            Band::Stop
        } else if temp_c >= limits.warn_c {
            Band::Warn
        } else if temp_c <= limits.resume_c {
            Band::Cool
        } else {
            Band::Normal
        }
    }

    fn text(self, limits: &ThermalLimits) -> String {
        match self {
            Band::Cool => format!("la sau sub {} C, rece", limits.resume_c),
            Band::Normal => format!("sub pragul de avertizare ({} C)", limits.warn_c),
            Band::Warn => format!("AVERTIZARE: la sau peste {} C", limits.warn_c),
            Band::Stop => format!(
                "OPRIRE: la sau peste {} C, paznicul opreste lucrarea",
                limits.stop_c
            ),
        }
    }
}

/// What the bridge may say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardView {
    Missing,
    /// `last` = the last copy and how long ago it was read (ms), if there was one since boot.
    Idle {
        last: Option<(CardSnapshot, u64)>,
    },
    /// `age_ms` = how old the values are now (the copy's age plus the value's age at reading).
    Live {
        snap: CardSnapshot,
        age_ms: u64,
    },
    /// `age_ms` = as for `Live`, `None` when unknown.
    Silent {
        snap: Option<CardSnapshot>,
        age_ms: Option<u64>,
    },
}

/// How old the values of `snap` are at `now_ms`; `None` if the value's age is unknown or the clock went backwards.
pub fn value_age_ms(snap: &CardSnapshot, now_ms: u64) -> Option<u64> {
    let since = now_ms.checked_sub(snap.read_at_ms)?;
    snap.value_age_ms.map(|a| a.saturating_add(since))
}

/// Decides the view. A copy is `Live` only while polling, with a known age at most `limits.silent_ms`, and with the
/// temperature section read; anything else while polling is `Silent`. Without polling it is never `Live`.
pub fn classify(
    facts: CardFacts,
    last: Option<&CardSnapshot>,
    now_ms: u64,
    limits: &ThermalLimits,
) -> CardView {
    if !facts.present {
        return CardView::Missing;
    }
    if !facts.polling {
        let last = last.and_then(|s| now_ms.checked_sub(s.read_at_ms).map(|ago| (*s, ago)));
        return CardView::Idle { last };
    }
    match last {
        None => CardView::Silent {
            snap: None,
            age_ms: None,
        },
        Some(s) => match value_age_ms(s, now_ms) {
            Some(age) if age <= limits.silent_ms && s.dash.temp_c().is_some() => CardView::Live {
                snap: *s,
                age_ms: age,
            },
            age => CardView::Silent {
                snap: Some(*s),
                age_ms: age,
            },
        },
    }
}

/// Whether a new job may start now: `Some(true / false)` only from a `Live` view (the watch's own [`may_start`]);
/// `None` = cannot be told from here (idle, silent or missing) — the OS's own check before the job decides.
pub fn may_start_now(view: &CardView, limits: &ThermalLimits) -> Option<bool> {
    match view {
        CardView::Live { snap, .. } => Some(may_start(limits, &snap.dash) && !snap.watch_stopped),
        _ => None,
    }
}

/// The slow-down reasons by short name; the ones that stop the work are marked.
pub fn reasons_short(r: u32) -> String {
    const NAMES: [(u32, &str); 9] = [
        (reason::GPU_IDLE, "repaus"),
        (reason::APPLICATION_CLOCK_SETTING, "ceas fixat"),
        (reason::SW_POWER_CAP, "plafonul de putere"),
        (reason::HW_SLOWDOWN, "incetinire hardware"),
        (reason::SYNC_BOOST, "sync boost"),
        (reason::SW_THERMAL_SLOWDOWN, "termic (software)"),
        (reason::HW_THERMAL_SLOWDOWN, "termic (hardware)"),
        (reason::HW_POWER_BRAKES_SLOWDOWN, "franele de putere"),
        (reason::DISPLAY_CLOCK_SETTING, "ceasul ecranului"),
    ];
    if r == 0 {
        return String::from("niciunul");
    }
    let mut v: Vec<String> = NAMES
        .iter()
        .filter(|(b, _)| r & b != 0)
        .map(|(b, n)| {
            if b & STOP_REASONS != 0 {
                format!("{} (opreste)", n)
            } else {
                String::from(*n)
            }
        })
        .collect();
    let known = NAMES.iter().fold(0u32, |a, (b, _)| a | b);
    if r & !known != 0 {
        v.push(format!("alti biti {:#x}", r & !known));
    }
    format!("{:#x}: {}", r, v.join(", "))
}

fn span(ms: u64) -> String {
    if ms < 1_000 {
        format!("{} ms", ms)
    } else if ms < 120_000 {
        format!("{} s", ms / 1_000)
    } else if ms < 7_200_000 {
        format!("{} min", ms / 60_000)
    } else {
        format!("{} h {} min", ms / 3_600_000, (ms / 60_000) % 60)
    }
}

/// The values of one copy, every field; "necitit" when the section was not read.
fn values(d: &Dashboard) -> String {
    let n = || String::from("necitit");
    format!(
        "temperatura {}, puterea {} din limita {}, ceasul nucleului {}, memoria {}, stare {}, incarcarea {}, motivele incetinirii {}",
        d.temp_c().map_or_else(n, |c| format!("{} C", c)),
        d.avg_power_mw
            .map_or_else(n, |x| format!("{}.{} W", x / 1000, (x % 1000) / 100)),
        d.power_limit_mw
            .map_or_else(n, |x| format!("{} W", x / 1000)),
        d.clk_graphics_mhz.map_or_else(n, |x| format!("{} MHz", x)),
        d.clk_memory_mhz.map_or_else(n, |x| format!("{} MHz", x)),
        d.pstate().map_or_else(n, |p| match p {
            Pstate::P(k) => format!("P{}", k),
            Pstate::Odd(m) => format!("masca {:#x}", m),
            Pstate::Refused(s) => format!("refuzata ({:#x})", s),
        }),
        d.load_gpu.map_or_else(n, |x| format!("{} %", x)),
        d.reasons.map_or_else(n, reasons_short),
    )
}

/// The bridge's text: first line `placa video: <STARE>`, then what may be said, never a stale value as current.
pub fn bridge_text(view: &CardView, limits: &ThermalLimits) -> String {
    let mut s = String::from("placa video: ");
    match view {
        CardView::Missing => {
            s.push_str("LIPSESTE (nicio placa NVIDIA gasita pe PCI la pornire)");
        }
        CardView::Idle { last } => {
            s.push_str(
                "ODIHNA (nicio lucrare pe placa; driverul nu ruleaza, deci temperatura de acum nu se vede)",
            );
            match last {
                Some((snap, ago)) => s.push_str(&format!(
                    "\nultima citire (NU e de acum), acum {}: {}",
                    span(*ago),
                    values(&snap.dash)
                )),
                None => s.push_str("\nnicio citire de la pornire"),
            }
        }
        CardView::Live { snap, age_ms } => {
            s.push_str("LUCREAZA");
            s.push_str(&format!(
                "\nMASURAT acum {}: {}",
                span(*age_ms),
                values(&snap.dash)
            ));
            if let Some(t) = snap.dash.temp_c() {
                s.push_str(&format!(
                    "\npaznicul ({} / {} / {} C): {}",
                    limits.warn_c,
                    limits.stop_c,
                    limits.resume_c,
                    Band::of(limits, t).text(limits)
                ));
            }
            if snap.watch_stopped {
                s.push_str("\npaznicul a oprit lucrarea la aceasta citire");
            }
            if let Some(ok) = may_start_now(view, limits) {
                s.push_str(if ok {
                    "\no lucrare noua ar putea porni (rece, fara motiv de oprire)"
                } else {
                    "\no lucrare noua NU ar porni acum (prea cald sau motiv de oprire)"
                });
            }
        }
        CardView::Silent { snap, age_ms } => {
            s.push_str(
                "TABLOU MUT (placa lucreaza, dar citirea nu e proaspata: nicio valoare de acum)",
            );
            s.push_str(&match age_ms {
                Some(a) => format!(
                    "\nultima valoare are {} (peste {} s: paznicul opreste lucrarea)",
                    span(*a),
                    limits.silent_ms / 1_000
                ),
                None => String::from("\nvarsta ultimei valori necunoscuta"),
            });
            if let Some(snap) = snap {
                s.push_str(&format!(
                    "\nultima citire (NU e de acum): {}",
                    values(&snap.dash)
                ));
            }
        }
    }
    s
}
