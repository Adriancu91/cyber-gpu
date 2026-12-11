//! C-157 point 5 (= C-151 point 2) — the dashboard used as a **thermal watch** during long jobs, and read before
//! and after the max-speed request. Pure logic, built and checked **only in SIMULARE**: nothing here sends a
//! control or touches a register; it reads the RUSD page the OS already has (see [`super::rusd`]) and decides.
//!
//! - [`ThermalLimits::PROPOSED`]: warn at 80 °C, stop at 85 °C, start again only at or below 70 °C, a dashboard
//!   whose temperature timestamp has not moved for 10 s = stop (we can no longer see the board). Plus an immediate
//!   stop on a thermal or emergency slow-down reason in the page (0x08, 0x20, 0x40, 0x80). DEDUS proposal: NVIDIA
//!   lists 93 °C as the RTX 3070 Ti's maximum GPU temperature; Ampere boards report a "max operating" of ~87 °C.
//!   Sources and reasoning: `docs/C-157_P5_CEAS_TERMIC.md`.
//! - [`Watch`]: `due` → read the page → `observe`; the stop latches; few `kw` rows (one per verdict change, one
//!   summary), never one per reading.
//! - [`compare_boost`]: the P-state and the core clock before and after the max-speed request.

use super::perf::Pstate;
use super::rusd::{Dashboard, RusdMem, Section, off, read_section, reason};
use gpu_core::diag::{Event, Journal};

/// The warn / stop / start-again temperatures (whole °C) and how long a silent dashboard is tolerated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalLimits {
    pub warn_c: i32,
    pub stop_c: i32,
    /// A new job may start only at or below this temperature.
    pub resume_c: i32,
    /// The temperature timestamp unchanged for longer than this = stop.
    pub silent_ms: u64,
}

impl ThermalLimits {
    /// The proposal (DEDUS, `docs/C-157_P5_CEAS_TERMIC.md` §3).
    pub const PROPOSED: ThermalLimits = ThermalLimits {
        warn_c: 80,
        stop_c: 85,
        resume_c: 70,
        silent_ms: 10_000,
    };
    /// No stop limit above this is accepted (NVIDIA's 93 °C maximum minus a margin).
    pub const STOP_C_MAX: i32 = 90;

    /// Refuses limits without sense before anything is watched.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.stop_c > Self::STOP_C_MAX {
            return Err("ceas termic: oprirea peste 90 C");
        }
        if self.warn_c >= self.stop_c {
            return Err("ceas termic: avertizarea nu e sub oprire");
        }
        if self.resume_c >= self.warn_c {
            return Err("ceas termic: pornirea din nou nu e sub avertizare");
        }
        if self.silent_ms < 1_000 || self.silent_ms > 60_000 {
            return Err("ceas termic: tabloul mut in afara 1-60 s");
        }
        Ok(())
    }
}

impl Default for ThermalLimits {
    fn default() -> Self {
        Self::PROPOSED
    }
}

/// The slow-down reasons that stop the work at once (thermal, hardware slow-down, power brakes).
pub const STOP_REASONS: u32 =
    reason::HW_SLOWDOWN | reason::THERMAL | reason::HW_POWER_BRAKES_SLOWDOWN;

/// Why the watch stopped the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The temperature reached `stop_c` (the value read, whole °C).
    Hot(i32),
    /// A slow-down reason from [`STOP_REASONS`] (the bits seen).
    Slowdown(u32),
    /// The temperature timestamp did not move for this many ms.
    Silent(u64),
    /// The temperature section could not be read at all (missing or busy).
    NoTemperature,
}

impl StopReason {
    /// The code in the `kw` rows: 1 hot, 2 slow-down, 3 silent, 4 no temperature.
    pub fn code(self) -> u32 {
        match self {
            StopReason::Hot(_) => 1,
            StopReason::Slowdown(_) => 2,
            StopReason::Silent(_) => 3,
            StopReason::NoTemperature => 4,
        }
    }
}

/// One reading's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    Warn,
    Stop(StopReason),
}

impl Verdict {
    /// The code in the `kw` rows: 0 continue, 1 warn, 2 stop.
    pub fn code(self) -> u32 {
        match self {
            Verdict::Continue => 0,
            Verdict::Warn => 1,
            Verdict::Stop(_) => 2,
        }
    }
}

/// The names of the `kw` rows.
pub mod rows {
    pub const VERDICT: &str = "kw ceas termic verdict (0 continua, 1 avertizare, 2 oprire)";
    pub const AT_MS: &str = "kw ceas termic la (ms de la pornirea lucrarii)";
    pub const TEMP: &str = "kw ceas termic temperatura (grade C)";
    pub const STOP: &str = "kw ceas termic motivul opririi (1 fierbinte, 2 incetinire, 3 tablou mut, 4 fara temperatura)";
    pub const STOP_DETAIL: &str =
        "kw ceas termic detaliu oprire (grade C / masca motivelor / ms fara schimbare)";
    pub const READS: &str = "kw ceas termic rezumat: citiri";
    pub const TEMP_MIN: &str = "kw ceas termic rezumat: temperatura minima (grade C)";
    pub const TEMP_MAX: &str = "kw ceas termic rezumat: temperatura maxima (grade C)";
    pub const POWER_MAX: &str = "kw ceas termic rezumat: puterea maxima (mW)";
    pub const SILENT_READS: &str = "kw ceas termic rezumat: citiri cu tabloul neschimbat";
    /// C-174 rows.
    pub const SEEN_0X20_AT_MS: &str =
        "kw ceas termic 0x20 sub 60 C vazut la (ms de la pornirea lucrarii)";
    pub const SEEN_0X20_TEMP: &str = "kw ceas termic 0x20 sub 60 C: temperatura (grade C)";
    pub const RECHECK_0X20: &str =
        "kw ceas termic 0x20: a doua citire dupa 0,5 s (0 disparut, 1 ramas = oprire)";
    pub const SEEN_0X20: &str = "kw ceas termic rezumat: 0x20 sub 60 C vazut (ori)";
    /// C-197 rows ([`super::Watch::observe_c197`]).
    pub const C197_SEEN_AT_MS: &str =
        "kw ceas termic 0x20 notat (C-197) la (ms de la pornirea lucrarii)";
    pub const C197_SEEN_TEMP: &str = "kw ceas termic 0x20 notat (C-197): temperatura (grade C)";
    pub const C197_SEEN_CLOCK: &str = "kw ceas termic 0x20 notat (C-197): ceasul nucleului (MHz)";
    pub const C197_GUARD: &str =
        "kw ceas termic 0x20 (C-197) oprire: 1 prea lung, 2 ceasul sub prag, 3 fara temperatura";
    pub const C197_STRETCHES: &str = "kw ceas termic rezumat: 0x20 notat (C-197), intinderi";
    pub const C197_MS_TOTAL: &str = "kw ceas termic rezumat: 0x20 notat (C-197), ms in total";
    pub const C197_MS_LONGEST: &str =
        "kw ceas termic rezumat: 0x20 notat (C-197), cea mai lunga intindere (ms)";
    pub const C197_CLOCK_MIN: &str =
        "kw ceas termic rezumat: 0x20 notat (C-197), ceasul minim (la mie din maximul fara 0x20)";
    pub const BOOST: &str =
        "kw viteza maxima vazuta in tablou (0 urcata, 1 deja sus, 2 fara efect, 3 necunoscut)";
    pub const BOOST_P_BEFORE: &str = "kw viteza maxima: starea P inainte (tablou)";
    pub const BOOST_P_AFTER: &str = "kw viteza maxima: starea P dupa (tablou)";
    pub const BOOST_CLK_BEFORE: &str = "kw viteza maxima: ceasul nucleului inainte (MHz, tablou)";
    pub const BOOST_CLK_AFTER: &str = "kw viteza maxima: ceasul nucleului dupa (MHz, tablou)";
}

/// The temperature section's timestamp (the "is the page still being written?" mark), if valid.
pub fn temp_stamp(mem: &mut dyn RusdMem) -> Option<u64> {
    match read_section::<{ off::TEMP_LEN }>(mem, off::TEMP_GPU) {
        Section::Ok { ts, .. } => Some(ts),
        _ => None,
    }
}

/// The thermal watch over one long job. Times are ms from the job's start (the OS's clock).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Watch {
    pub limits: ThermalLimits,
    /// How often to read (ms).
    pub every_ms: u64,
    next_ms: u64,
    last_stamp: Option<u64>,
    stamp_since_ms: u64,
    last_verdict: Option<Verdict>,
    stopped: Option<StopReason>,
    pub reads: u32,
    pub silent_reads: u32,
    pub temp_min: Option<i32>,
    pub temp_max: Option<i32>,
    pub power_max_mw: Option<u32>,
    /// C-174: how many times 0x20 alone was seen below [`Watch::RECHECK_0X20_BELOW_C`] ([`Watch::observe_c174`]).
    pub seen_0x20: u32,
    /// C-174: when the pending 0x20 was first seen (the second reading is due 0.5 s later).
    recheck_0x20_from: Option<u64>,
    /// C-197 ([`Watch::observe_c197`]): how many stretches of 0x20 were noted (a stretch = readings in a row with 0x20).
    pub c197_stretches: u32,
    /// C-197: the ms covered by 0x20 readings (from one 0x20 reading to the next one that still shows it).
    pub c197_ms_total: u64,
    /// C-197: the longest stretch (ms).
    pub c197_ms_longest: u64,
    /// C-197: the lowest core clock read during 0x20, as per mille of the highest read without 0x20.
    pub c197_clock_min_permille: Option<u32>,
    c197_since: Option<u64>,
    c197_last: Option<u64>,
    c197_clk_ref: Option<u32>,
}

impl Watch {
    /// The default reading interval (ms): ten dashboard polls of 500 ms.
    pub const EVERY_MS_DEFAULT: u64 = 5_000;

    /// A watch; refuses limits without sense and intervals outside 1–60 s, or longer than the silent limit.
    pub fn new(limits: ThermalLimits, every_ms: u64) -> Result<Watch, &'static str> {
        limits.check()?;
        if !(1_000..=60_000).contains(&every_ms) || every_ms > limits.silent_ms {
            return Err("ceas termic: intervalul in afara 1-60 s sau peste limita tabloului mut");
        }
        Ok(Watch {
            limits,
            every_ms,
            next_ms: 0,
            last_stamp: None,
            stamp_since_ms: 0,
            last_verdict: None,
            stopped: None,
            reads: 0,
            silent_reads: 0,
            temp_min: None,
            temp_max: None,
            power_max_mw: None,
            seen_0x20: 0,
            recheck_0x20_from: None,
            c197_stretches: 0,
            c197_ms_total: 0,
            c197_ms_longest: 0,
            c197_clock_min_permille: None,
            c197_since: None,
            c197_last: None,
            c197_clk_ref: None,
        })
    }

    /// True when a reading is due at `now_ms` (the first one at once).
    pub fn due(&self, now_ms: u64) -> bool {
        now_ms >= self.next_ms
    }

    /// The latched stop, if any.
    pub fn stopped(&self) -> Option<StopReason> {
        self.stopped
    }

    /// One reading: the dashboard and the temperature timestamp read at `now_ms`. Writes the `kw` rows only when
    /// the verdict changes. Once stopped, stays stopped (whatever the next readings say).
    pub fn observe(
        &mut self,
        now_ms: u64,
        dash: &Dashboard,
        stamp: Option<u64>,
        j: &mut Journal,
    ) -> Verdict {
        self.reads = self.reads.saturating_add(1);
        self.next_ms = now_ms.saturating_add(self.every_ms);
        let temp = dash.temp_c();
        if let Some(t) = temp {
            self.temp_min = Some(self.temp_min.map_or(t, |m| m.min(t)));
            self.temp_max = Some(self.temp_max.map_or(t, |m| m.max(t)));
        }
        if let Some(p) = dash.avg_power_mw {
            self.power_max_mw = Some(self.power_max_mw.map_or(p, |m| m.max(p)));
        }
        // The page's heartbeat: a new timestamp restarts the silent clock.
        let silent_for = match (stamp, self.last_stamp) {
            (Some(s), Some(l)) if s == l => {
                self.silent_reads = self.silent_reads.saturating_add(1);
                now_ms.saturating_sub(self.stamp_since_ms)
            }
            (Some(s), _) => {
                self.last_stamp = Some(s);
                self.stamp_since_ms = now_ms;
                0
            }
            (None, _) => {
                self.silent_reads = self.silent_reads.saturating_add(1);
                if self.last_stamp.is_none() && self.reads == 1 {
                    self.stamp_since_ms = now_ms;
                }
                now_ms.saturating_sub(self.stamp_since_ms)
            }
        };
        let fresh = if let Some(r) = self.stopped {
            Verdict::Stop(r)
        } else if let Some(bits) = dash.reasons.map(|r| r & STOP_REASONS).filter(|&b| b != 0) {
            Verdict::Stop(StopReason::Slowdown(bits))
        } else if let Some(t) = temp.filter(|&t| t >= self.limits.stop_c) {
            Verdict::Stop(StopReason::Hot(t))
        } else if temp.is_none() && silent_for > self.limits.silent_ms {
            Verdict::Stop(StopReason::NoTemperature)
        } else if silent_for > self.limits.silent_ms {
            Verdict::Stop(StopReason::Silent(silent_for))
        } else if temp.is_some_and(|t| t >= self.limits.warn_c) {
            Verdict::Warn
        } else {
            Verdict::Continue
        };
        if let Verdict::Stop(r) = fresh {
            self.stopped = Some(r);
        }
        if self.last_verdict != Some(fresh) {
            self.last_verdict = Some(fresh);
            let mut row = |what: &'static str, value: u32| j.push(Event::Value { what, value });
            row(rows::VERDICT, fresh.code());
            row(rows::AT_MS, now_ms.min(u32::MAX as u64) as u32);
            if let Some(t) = temp {
                row(rows::TEMP, t as u32);
            }
            if let Verdict::Stop(r) = fresh {
                row(rows::STOP, r.code());
                let detail = match r {
                    StopReason::Hot(t) => t as u32,
                    StopReason::Slowdown(b) => b,
                    StopReason::Silent(ms) => ms.min(u32::MAX as u64) as u32,
                    StopReason::NoTemperature => 0,
                };
                row(rows::STOP_DETAIL, detail);
            }
        }
        fresh
    }

    /// C-174 (Adrian, 3 dec 2026 19:05, `docs/C-157_OS545.md` §2): below this temperature (whole °C) a 0x20 alone
    /// (software thermal slow-down) gets a second reading before the stop.
    pub const RECHECK_0X20_BELOW_C: i32 = 60;
    /// C-174: the second reading comes this many ms after the first sight.
    pub const RECHECK_0X20_AFTER_MS: u64 = 500;

    /// [`Watch::observe`] with Adrian's C-174 rule, exactly: when the page shows 0x20 (`SW_THERMAL_SLOWDOWN`) as the
    /// only stop reason and the temperature is read and below 60 °C, the work goes on and a second reading is due
    /// 0.5 s later ([`Watch::due`]); it stops only if 0x20 is still there at a reading made at least 0.5 s after the
    /// first sight. Unchanged: 0x08 / 0x40 / 0x80 (alone or with 0x20), 0x20 at 60 °C or more or with no temperature,
    /// and ≥ `stop_c` stop at once; the warn / stop / start-again limits are not raised; the silent-page and
    /// no-temperature stops are those of [`Watch::observe`]. Every 0x20 seen below 60 °C writes its `kw` rows (the
    /// temperature, the ms) and so does the second reading (0 gone, 1 still there). A page not yet rewritten at the
    /// second reading (it changes about every 0.5 s) still shows 0x20 and stops: the safe side. SIMULARE only.
    pub fn observe_c174(
        &mut self,
        now_ms: u64,
        dash: &Dashboard,
        stamp: Option<u64>,
        j: &mut Journal,
    ) -> Verdict {
        let bits = dash.reasons.map_or(0, |r| r & STOP_REASONS);
        let only_20 = bits == reason::SW_THERMAL_SLOWDOWN;
        let cool = dash
            .temp_c()
            .is_some_and(|t| t < Self::RECHECK_0X20_BELOW_C);
        let mut masked = *dash;
        masked.reasons = dash.reasons.map(|r| r & !reason::SW_THERMAL_SLOWDOWN);
        if self.stopped.is_some() {
            self.recheck_0x20_from = None;
            return self.observe(now_ms, dash, stamp, j);
        }
        if let Some(t0) = self.recheck_0x20_from {
            let at = t0.saturating_add(Self::RECHECK_0X20_AFTER_MS);
            if now_ms >= at {
                // the second reading decides
                self.recheck_0x20_from = None;
                let still = bits & reason::SW_THERMAL_SLOWDOWN != 0;
                j.push(Event::Value {
                    what: rows::RECHECK_0X20,
                    value: u32::from(still),
                });
                return self.observe(now_ms, dash, stamp, j);
            }
            // a reading before the 0.5 s: 0x20 alone below 60 °C does not decide yet
            let v = if only_20 && cool {
                self.observe(now_ms, &masked, stamp, j)
            } else {
                self.observe(now_ms, dash, stamp, j)
            };
            if matches!(v, Verdict::Stop(_)) {
                self.recheck_0x20_from = None;
            } else {
                self.next_ms = self.next_ms.min(at);
            }
            return v;
        }
        if !(only_20 && cool) {
            return self.observe(now_ms, dash, stamp, j);
        }
        // first sight of 0x20 alone below 60 °C
        self.seen_0x20 = self.seen_0x20.saturating_add(1);
        let v = self.observe(now_ms, &masked, stamp, j);
        if matches!(v, Verdict::Stop(_)) {
            return v;
        }
        self.recheck_0x20_from = Some(now_ms);
        self.next_ms = now_ms.saturating_add(Self::RECHECK_0X20_AFTER_MS);
        let mut row = |what: &'static str, value: u32| j.push(Event::Value { what, value });
        row(rows::SEEN_0X20_AT_MS, now_ms.min(u32::MAX as u64) as u32);
        row(
            rows::SEEN_0X20_TEMP,
            dash.temp_c().map_or(0, |t| t.max(0) as u32),
        );
        v
    }

    /// C-197 (centrul, 11 dec 2026 15:30; `docs/C-197_0X20.md`): a stretch of 0x20 longer than this (ms) stops the work.
    pub const C197_MAX_0X20_MS: u64 = 300_000;
    /// C-197: during 0x20, a core clock below this share (per mille) of the highest clock read without 0x20 stops the work
    /// (the firmware's own protection no longer keeps the board fast: a real slow-down).
    pub const C197_CLOCK_FLOOR_PERMILLE: u32 = 500;

    /// [`Watch::observe`] with the C-197 rule — **a proposal, OFF unless the OS calls this function** (changing the stop
    /// rule is Adrian's decision, `REGULI.md` §7 of the hub). 0x20 (`SW_THERMAL_SLOWDOWN`: NVIDIA's firmware itself lowers
    /// the clocks so that the GPU **and the memory** stay under their maximum operating temperatures) no longer stops at
    /// once when the temperature is read: it is noted (`kw` rows at the first reading of each stretch: ms, °C, MHz) and
    /// the work goes on. It still stops when (1) a stretch of 0x20 lasts at least [`Watch::C197_MAX_0X20_MS`], (2) the
    /// core clock during 0x20 falls below [`Watch::C197_CLOCK_FLOOR_PERMILLE`] of the highest one read without 0x20, or
    /// (3) the temperature is not read. Unchanged: 0x08 / 0x40 / 0x80 (alone or with 0x20) and ≥ `stop_c` stop at once;
    /// warn / stop / start-again limits, the silent page and the latch are those of [`Watch::observe`]. The stop it
    /// makes is `Slowdown(bits)` (the same enum as before: nothing renamed). SIMULARE only.
    pub fn observe_c197(
        &mut self,
        now_ms: u64,
        dash: &Dashboard,
        stamp: Option<u64>,
        j: &mut Journal,
    ) -> Verdict {
        if self.stopped.is_some() {
            return self.observe(now_ms, dash, stamp, j);
        }
        let sw = reason::SW_THERMAL_SLOWDOWN;
        let has20 = dash.reasons.is_some_and(|r| r & sw != 0);
        if !has20 {
            if let Some(c) = dash.clk_graphics_mhz {
                self.c197_clk_ref = Some(self.c197_clk_ref.map_or(c, |m| m.max(c)));
            }
            self.c197_since = None;
            self.c197_last = None;
            return self.observe(now_ms, dash, stamp, j);
        }
        // 0x20 is in the page: the time since the last 0x20 reading of this stretch counts as 0x20 time
        let since = match (self.c197_since, self.c197_last) {
            (Some(s), Some(l)) => {
                self.c197_ms_total = self.c197_ms_total.saturating_add(now_ms.saturating_sub(l));
                s
            }
            _ => {
                self.c197_stretches = self.c197_stretches.saturating_add(1);
                let mut row = |what: &'static str, value: u32| j.push(Event::Value { what, value });
                row(rows::C197_SEEN_AT_MS, now_ms.min(u32::MAX as u64) as u32);
                row(
                    rows::C197_SEEN_TEMP,
                    dash.temp_c().map_or(0, |t| t.max(0) as u32),
                );
                row(rows::C197_SEEN_CLOCK, dash.clk_graphics_mhz.unwrap_or(0));
                now_ms
            }
        };
        self.c197_since = Some(since);
        self.c197_last = Some(now_ms);
        let length = now_ms.saturating_sub(since);
        self.c197_ms_longest = self.c197_ms_longest.max(length);
        let permille = match (dash.clk_graphics_mhz, self.c197_clk_ref) {
            (Some(c), Some(r)) if r > 0 => {
                Some((u64::from(c) * 1000 / u64::from(r)).min(u32::MAX as u64) as u32)
            }
            _ => None,
        };
        if let Some(p) = permille {
            self.c197_clock_min_permille =
                Some(self.c197_clock_min_permille.map_or(p, |m| m.min(p)));
        }
        let guard = if dash.temp_c().is_none() {
            3
        } else if length >= Self::C197_MAX_0X20_MS {
            1
        } else if permille.is_some_and(|p| p < Self::C197_CLOCK_FLOOR_PERMILLE) {
            2
        } else {
            0
        };
        if guard != 0 {
            let v = self.observe(now_ms, dash, stamp, j);
            if matches!(v, Verdict::Stop(StopReason::Slowdown(_))) {
                j.push(Event::Value {
                    what: rows::C197_GUARD,
                    value: guard,
                });
            }
            return v;
        }
        // another stop reason with 0x20: the stop shows all the bits seen, as before
        if dash.reasons.is_some_and(|r| r & STOP_REASONS & !sw != 0) {
            return self.observe(now_ms, dash, stamp, j);
        }
        let mut masked = *dash;
        masked.reasons = dash.reasons.map(|r| r & !sw);
        self.observe(now_ms, &masked, stamp, j)
    }

    /// The summary rows at the end of the job.
    pub fn summary(&self, j: &mut Journal) {
        let mut row = |what: &'static str, value: u32| j.push(Event::Value { what, value });
        row(rows::READS, self.reads);
        if let Some(t) = self.temp_min {
            row(rows::TEMP_MIN, t as u32);
        }
        if let Some(t) = self.temp_max {
            row(rows::TEMP_MAX, t as u32);
        }
        if let Some(p) = self.power_max_mw {
            row(rows::POWER_MAX, p);
        }
        row(rows::SILENT_READS, self.silent_reads);
        if self.seen_0x20 > 0 {
            row(rows::SEEN_0X20, self.seen_0x20);
        }
        if self.c197_stretches > 0 {
            row(rows::C197_STRETCHES, self.c197_stretches);
            row(
                rows::C197_MS_TOTAL,
                self.c197_ms_total.min(u32::MAX as u64) as u32,
            );
            row(
                rows::C197_MS_LONGEST,
                self.c197_ms_longest.min(u32::MAX as u64) as u32,
            );
            if let Some(p) = self.c197_clock_min_permille {
                row(rows::C197_CLOCK_MIN, p);
            }
        }
    }
}

/// Whether a new job may start now: the temperature is read and at or below `resume_c`, and no stop reason is set.
pub fn may_start(limits: &ThermalLimits, dash: &Dashboard) -> bool {
    dash.temp_c().is_some_and(|t| t <= limits.resume_c)
        && dash.reasons.is_some_and(|r| r & STOP_REASONS == 0)
}

/// What the dashboard says the max-speed request did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoostSeen {
    /// Reached P0, or the core clock rose by at least 20 %.
    Raised,
    /// Already in P0 before the request (os-323).
    AlreadyUp,
    /// Neither.
    NoEffect,
    /// The P-state or the core clock is missing on one side.
    Unknown,
}

impl BoostSeen {
    pub fn code(self) -> u32 {
        match self {
            BoostSeen::Raised => 0,
            BoostSeen::AlreadyUp => 1,
            BoostSeen::NoEffect => 2,
            BoostSeen::Unknown => 3,
        }
    }
}

/// The wait between the request and the "after" reading: two dashboard polls, so the page shows the new state.
pub fn after_wait_ms(poll_ms: u32) -> u64 {
    2 * poll_ms as u64
}

/// The dashboard before and after the max-speed request; writes the `kw viteza maxima` rows.
pub fn compare_boost(before: &Dashboard, after: &Dashboard, j: &mut Journal) -> BoostSeen {
    let seen = match (
        before.pstate(),
        after.pstate(),
        before.clk_graphics_mhz,
        after.clk_graphics_mhz,
    ) {
        (Some(Pstate::P(0)), Some(_), Some(_), Some(_)) => BoostSeen::AlreadyUp,
        (Some(_), Some(pa), Some(cb), Some(ca)) => {
            if pa == Pstate::P(0) || ca as u64 * 5 >= cb as u64 * 6 {
                BoostSeen::Raised
            } else {
                BoostSeen::NoEffect
            }
        }
        _ => BoostSeen::Unknown,
    };
    let mut row = |what: &'static str, v: Option<u32>| {
        if let Some(value) = v {
            j.push(Event::Value { what, value });
        }
    };
    row(rows::BOOST, Some(seen.code()));
    row(rows::BOOST_P_BEFORE, before.pstate().map(Pstate::value));
    row(rows::BOOST_P_AFTER, after.pstate().map(Pstate::value));
    row(rows::BOOST_CLK_BEFORE, before.clk_graphics_mhz);
    row(rows::BOOST_CLK_AFTER, after.clk_graphics_mhz);
    seen
}

/// What a stick journal's `kw` rows say.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParsedKw {
    /// How many verdict rows (= verdict changes).
    pub changes: u32,
    pub last_verdict: Option<u32>,
    pub stop: Option<u32>,
    pub stop_detail: Option<u32>,
    pub reads: Option<u32>,
    pub temp_min: Option<i32>,
    pub temp_max: Option<i32>,
    pub power_max_mw: Option<u32>,
    pub silent_reads: Option<u32>,
    pub boost: Option<u32>,
    pub boost_clk_before: Option<u32>,
    pub boost_clk_after: Option<u32>,
}

fn kw_value(line: &str) -> Option<(&str, u32)> {
    let rest = line.split("valoare ").nth(1)?;
    let (name, v) = rest.rsplit_once(" = ")?;
    let v = u32::from_str_radix(v.trim().strip_prefix("0x")?, 16).ok()?;
    Some((name, v))
}

/// Reads the `kw` rows of a stick journal (the last value of each; `changes` counts the verdict rows).
pub fn parse_kw(text: &str) -> ParsedKw {
    let mut k = ParsedKw::default();
    for line in text.lines() {
        let Some((name, v)) = kw_value(line) else {
            continue;
        };
        match name {
            rows::VERDICT => {
                k.changes += 1;
                k.last_verdict = Some(v);
            }
            rows::STOP => k.stop = Some(v),
            rows::STOP_DETAIL => k.stop_detail = Some(v),
            rows::READS => k.reads = Some(v),
            rows::TEMP_MIN => k.temp_min = Some(v as i32),
            rows::TEMP_MAX => k.temp_max = Some(v as i32),
            rows::POWER_MAX => k.power_max_mw = Some(v),
            rows::SILENT_READS => k.silent_reads = Some(v),
            rows::BOOST => k.boost = Some(v),
            rows::BOOST_CLK_BEFORE => k.boost_clk_before = Some(v),
            rows::BOOST_CLK_AFTER => k.boost_clk_after = Some(v),
            _ => {}
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposed_limits_are_sane() {
        assert_eq!(ThermalLimits::PROPOSED.check(), Ok(()));
        let mut l = ThermalLimits::PROPOSED;
        l.stop_c = 91;
        assert!(l.check().is_err());
        l = ThermalLimits::PROPOSED;
        l.warn_c = 85;
        assert!(l.check().is_err());
        l = ThermalLimits::PROPOSED;
        l.resume_c = 80;
        assert!(l.check().is_err());
        assert!(Watch::new(ThermalLimits::PROPOSED, 500).is_err());
        assert!(Watch::new(ThermalLimits::PROPOSED, 20_000).is_err());
    }

    #[test]
    fn stop_reasons_are_the_header_bits() {
        assert_eq!(STOP_REASONS, 0x08 | 0x20 | 0x40 | 0x80);
        assert_eq!(STOP_REASONS & reason::GPU_IDLE, 0);
    }

    fn d(temp: Option<i32>, reasons: u32) -> Dashboard {
        Dashboard {
            temp_x256: temp.map(|t| t << 8),
            reasons: Some(reasons),
            ..Dashboard::default()
        }
    }

    fn val(j: &Journal, what: &str) -> Vec<u32> {
        j.events()
            .filter_map(|e| match e {
                Event::Value { what: w, value } if *w == what => Some(*value),
                _ => None,
            })
            .collect()
    }

    /// T369 (C-174, SIMULARE): 0x20 alone below 60 °C gets a second reading 0.5 s later and stops only if it is still
    /// there; 0x08 / 0x40 / 0x80, 0x20 at ≥ 60 °C or without a temperature, and ≥ 85 °C stop at once; the old
    /// `observe` is unchanged.
    #[test]
    fn t369_c174_second_reading_for_0x20() {
        let w0 = || Watch::new(ThermalLimits::PROPOSED, 5_000).unwrap();
        let sw = reason::SW_THERMAL_SLOWDOWN;
        // 1. seen at 54 °C, gone at +500 ms: the work goes on
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe_c174(0, &d(Some(40), 0), Some(1), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c174(5_000, &d(Some(54), sw), Some(2), &mut j),
            Verdict::Continue
        );
        assert!(!w.due(5_499) && w.due(5_500), "a doua citire peste 0,5 s");
        assert_eq!(
            w.observe_c174(5_500, &d(Some(54), 0), Some(3), &mut j),
            Verdict::Continue
        );
        assert_eq!(w.stopped(), None);
        assert_eq!(val(&j, rows::SEEN_0X20_TEMP), [54]);
        assert_eq!(val(&j, rows::SEEN_0X20_AT_MS), [5_000]);
        assert_eq!(val(&j, rows::RECHECK_0X20), [0]);
        assert!(w.due(10_500) && !w.due(10_499), "inapoi la ritmul de 5 s");
        w.summary(&mut j);
        assert_eq!(val(&j, rows::SEEN_0X20), [1]);
        // 2. still there at +500 ms: stop (slow-down 0x20), latched
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe_c174(0, &d(Some(54), sw), Some(1), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c174(500, &d(Some(55), sw), Some(2), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        assert_eq!(val(&j, rows::RECHECK_0X20), [1]);
        assert_eq!(
            w.observe_c174(5_500, &d(Some(40), 0), Some(3), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw)),
            "oprirea ramane"
        );
        // 3. a reading before the 0.5 s does not decide; the one at 0.5 s does
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe_c174(0, &d(Some(50), sw), Some(1), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c174(200, &d(Some(50), sw), Some(2), &mut j),
            Verdict::Continue
        );
        assert!(w.due(500));
        assert_eq!(
            w.observe_c174(200, &d(Some(50), 0), Some(2), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c174(600, &d(Some(50), sw), Some(3), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        // 4. at once: 0x20 at 60 °C, 0x20 without a temperature, 0x20 | 0x08, 0x40, 0x80, 85 °C
        for (t, r, want) in [
            (Some(60), sw, StopReason::Slowdown(sw)),
            (None, sw, StopReason::Slowdown(sw)),
            (Some(50), sw | 0x08, StopReason::Slowdown(sw | 0x08)),
            (Some(40), 0x08, StopReason::Slowdown(0x08)),
            (Some(40), 0x40, StopReason::Slowdown(0x40)),
            (Some(40), 0x80, StopReason::Slowdown(0x80)),
            (Some(85), 0, StopReason::Hot(85)),
        ] {
            let (mut w, mut j) = (w0(), Journal::new(64));
            assert_eq!(
                w.observe_c174(0, &d(t, r), Some(1), &mut j),
                Verdict::Stop(want),
                "{t:?} {r:#x}"
            );
            assert!(val(&j, rows::SEEN_0X20_AT_MS).is_empty());
        }
        // 5. while 0x20 waits, another stop reason or 60 °C stops at once
        let (mut w, mut j) = (w0(), Journal::new(64));
        w.observe_c174(0, &d(Some(50), sw), Some(1), &mut j);
        assert_eq!(
            w.observe_c174(100, &d(Some(61), sw), Some(2), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        let (mut w, mut j) = (w0(), Journal::new(64));
        w.observe_c174(0, &d(Some(50), sw), Some(1), &mut j);
        assert_eq!(
            w.observe_c174(100, &d(Some(50), 0x40), Some(2), &mut j),
            Verdict::Stop(StopReason::Slowdown(0x40))
        );
        // 6. the old observe is unchanged: 0x20 at 54 °C stops at once
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe(0, &d(Some(54), sw), Some(1), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        w.summary(&mut j);
        assert!(val(&j, rows::SEEN_0X20).is_empty());
    }
    fn dc(temp: Option<i32>, reasons: u32, clk: u32) -> Dashboard {
        Dashboard {
            clk_graphics_mhz: Some(clk),
            ..d(temp, reasons)
        }
    }

    /// T461 (C-197 nota 15:30, SIMULARE): 0x20 is noted, not a stop, while the temperature is read, the stretch is
    /// shorter than 5 min and the core clock stays at or above half of the highest one read without 0x20; everything
    /// else stops as before. The treapta 3A page (0x24 at 60 °C, clock steady) goes on.
    #[test]
    fn t461_c197_0x20_noted() {
        let w0 = || Watch::new(ThermalLimits::PROPOSED, 5_000).unwrap();
        let sw = reason::SW_THERMAL_SLOWDOWN;
        let pc = reason::SW_POWER_CAP;
        // 1. treapta 3A: 1 950 MHz without 0x20, then 0x24 at 60 °C at 1 905 MHz for 2 min, then gone: never a stop
        let (mut w, mut j) = (w0(), Journal::new(256));
        let mut t = 0u64;
        let mut stamp = 1u64;
        for _ in 0..10 {
            assert_eq!(
                w.observe_c197(t, &dc(Some(58), pc, 1_950), Some(stamp), &mut j),
                Verdict::Continue
            );
            t += 5_000;
            stamp += 1;
        }
        for _ in 0..25 {
            assert_eq!(
                w.observe_c197(t, &dc(Some(60), pc | sw, 1_905), Some(stamp), &mut j),
                Verdict::Continue
            );
            t += 5_000;
            stamp += 1;
        }
        assert_eq!(
            w.observe_c197(t, &dc(Some(59), pc, 1_950), Some(stamp), &mut j),
            Verdict::Continue
        );
        assert_eq!(w.stopped(), None);
        assert_eq!(val(&j, rows::C197_SEEN_AT_MS), [50_000]);
        assert_eq!(val(&j, rows::C197_SEEN_TEMP), [60]);
        assert_eq!(val(&j, rows::C197_SEEN_CLOCK), [1_905]);
        assert!(val(&j, rows::C197_GUARD).is_empty());
        assert_eq!(val(&j, rows::VERDICT), [0], "un singur rand de verdict");
        w.summary(&mut j);
        assert_eq!(val(&j, rows::C197_STRETCHES), [1]);
        assert_eq!(val(&j, rows::C197_MS_TOTAL), [120_000]);
        assert_eq!(val(&j, rows::C197_MS_LONGEST), [120_000]);
        assert_eq!(val(&j, rows::C197_CLOCK_MIN), [976]);
        // 2. a stretch of 5 min stops (guard 1); 4 min 55 s does not
        let (mut w, mut j) = (w0(), Journal::new(256));
        w.observe_c197(0, &dc(Some(55), 0, 1_950), Some(1), &mut j);
        let mut v = Verdict::Continue;
        for k in 0..=60u64 {
            v = w.observe_c197(
                5_000 + k * 5_000,
                &dc(Some(62), sw, 1_900),
                Some(2 + k),
                &mut j,
            );
            if k < 60 {
                assert_eq!(v, Verdict::Continue, "{k}");
            }
        }
        assert_eq!(v, Verdict::Stop(StopReason::Slowdown(sw)));
        assert_eq!(val(&j, rows::C197_GUARD), [1]);
        assert_eq!(
            w.observe_c197(400_000, &dc(Some(40), 0, 1_950), Some(99), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw)),
            "oprirea ramane"
        );
        // 3. a gap without 0x20 starts a new stretch: two stretches of 4 min never stop
        let (mut w, mut j) = (w0(), Journal::new(256));
        let mut t = 0;
        for round in 0..2u64 {
            for k in 0..49u64 {
                let v = w.observe_c197(t, &dc(Some(61), sw, 1_900), Some(t + 1), &mut j);
                assert_eq!(v, Verdict::Continue, "{round} {k}");
                t += 5_000;
            }
            assert_eq!(
                w.observe_c197(t, &dc(Some(61), 0, 1_950), Some(t + 1), &mut j),
                Verdict::Continue
            );
            t += 5_000;
        }
        w.summary(&mut j);
        assert_eq!(val(&j, rows::C197_STRETCHES), [2]);
        assert_eq!(val(&j, rows::C197_MS_LONGEST), [240_000]);
        assert_eq!(val(&j, rows::C197_MS_TOTAL), [480_000]);
        // 4. the clock under half of the reference during 0x20 stops (guard 2); exactly half goes on
        let (mut w, mut j) = (w0(), Journal::new(64));
        w.observe_c197(0, &dc(Some(55), 0, 1_950), Some(1), &mut j);
        assert_eq!(
            w.observe_c197(5_000, &dc(Some(60), sw, 975), Some(2), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c197(10_000, &dc(Some(60), sw, 974), Some(3), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        assert_eq!(val(&j, rows::C197_GUARD), [2]);
        // 5. at once, as before: 0x20 without a temperature (guard 3), 0x20 | 0x08, 0x40, 0x80, 85 °C, the silent page
        for (t, r, want, g) in [
            (None, sw, StopReason::Slowdown(sw), vec![3]),
            (Some(50), sw | 0x08, StopReason::Slowdown(sw | 0x08), vec![]),
            (Some(40), 0x40, StopReason::Slowdown(0x40), vec![]),
            (Some(40), 0x80 | sw, StopReason::Slowdown(0x80 | sw), vec![]),
            (Some(85), sw, StopReason::Hot(85), vec![]),
            (Some(85), 0, StopReason::Hot(85), vec![]),
        ] {
            let (mut w, mut j) = (w0(), Journal::new(64));
            assert_eq!(
                w.observe_c197(0, &dc(t, r, 1_900), Some(1), &mut j),
                Verdict::Stop(want),
                "{t:?} {r:#x}"
            );
            assert_eq!(val(&j, rows::C197_GUARD), g, "{t:?} {r:#x}");
        }
        let (mut w, mut j) = (w0(), Journal::new(64));
        w.observe_c197(0, &dc(Some(60), sw, 1_900), Some(7), &mut j);
        assert_eq!(
            w.observe_c197(10_000, &dc(Some(60), sw, 1_900), Some(7), &mut j),
            Verdict::Continue
        );
        assert_eq!(
            w.observe_c197(10_001, &dc(Some(60), sw, 1_900), Some(7), &mut j),
            Verdict::Stop(StopReason::Silent(10_001))
        );
        // 6. the warning at 80 °C still comes with 0x20
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe_c197(0, &dc(Some(80), sw, 1_900), Some(1), &mut j),
            Verdict::Warn
        );
        // 7. the old rules are unchanged: observe and observe_c174 stop on 0x20 at 60 °C
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe(0, &d(Some(60), sw), Some(1), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        let (mut w, mut j) = (w0(), Journal::new(64));
        assert_eq!(
            w.observe_c174(0, &d(Some(60), sw), Some(1), &mut j),
            Verdict::Stop(StopReason::Slowdown(sw))
        );
        w.summary(&mut j);
        assert!(val(&j, rows::C197_STRETCHES).is_empty());
    }
}
