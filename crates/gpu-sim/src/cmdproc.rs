//! # SIMULARE — a model of the Ampere command processor (C-20 D, part 1)
//!
//! Reads a GPFIFO, decodes the pushbuffer it points at, and executes the few
//! methods the first compute launch needs:
//! - channel class C56F: `SEM_ADDR_LO/HI`, `SEM_PAYLOAD_LO/HI`, `SEM_EXECUTE`
//!   (release 32/64-bit, acquire ≥ — an acquire that is not yet satisfied is
//!   an error here, since nothing else runs in parallel; I10b: `RELEASE_WFI`
//!   accepted; C-69: `RELEASE_TIMESTAMP` accepted — a 16-byte record,
//!   payload at +0, the *simulated* GPU time in ns at +8; any other bit
//!   refused);
//! - compute class C7C0: `SET_OBJECT`, `SEND_PCAS_A` (QMD address >> 8) and
//!   `SEND_SIGNALING_PCAS2_B` (launch), reading a QMD V03_00; I10b:
//!   `INVALIDATE_SHADER_CACHES_NO_WFI` (fields checked, counted);
//! - I10a: the once-per-channel compute setup — the local and shared memory
//!   windows, the local memory buffer and its per-TPC size — recorded in
//!   [`ComputeState`] (the model does not use them for anything else);
//! - I10a: a channel's ring as the GPU sees it ([`CommandProcessor::run_channel`]):
//!   `GPGet`/`GPPut` from USERD (`AmpereAControlGPFifo`), the entries between
//!   them, then `GPGet` written back.
//!
//! A launched program is *recognised by its exact bytes* (registered with
//! [`CommandProcessor::register_program`]) and "run" by a Rust function on
//! the CPU. The model does not interpret SASS. Every number comes from the
//! generated crate `nvidia-rm570` (NVIDIA open-gpu-doc, MIT), not from our
//! encoder in `nvidia-ga104::push`, so a test that drives this model with
//! that encoder checks the encoder against the headers.
//!
//! What a passing test proves: our pushbuffer, GPFIFO entries and QMD are
//! consistent with NVIDIA's published layouts *as this model reads them*.
//! It does not prove the RTX 3070 Ti accepts them.
//! Idea (not code) from tinygrad `test/mockgpu/nv/nvgpu.py` (MIT).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec::Vec;
use core::cell::RefCell;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::{clc7b5 as ce, clc7c0 as c, clc56f as h, qmd_v03_00 as q};
use nvidia_rm570::rmapi::AmpereAControlGPFifo;
use nvidia_rm570::{Field, QMD_SIZE, QmdField};

use crate::vram::{AnyTranslation, Aperture, SimVram, translate, translate_any};

const PAGE: u64 = 4096;

/// GPU memory as seen through GPU virtual addresses (identity; no MMU yet).
#[derive(Default)]
pub struct GpuMem {
    pages: BTreeMap<u64, Box<[u8; PAGE as usize]>>,
    /// C-139: the optional model of a non-coherent read cache
    /// ([`CommandProcessor::model_stale_reads`]). Off by default.
    stale: RefCell<StaleReads>,
}

/// C-139, SIMULARE of a **hypothesis** (docs/os-305_ANALIZA_I14.md), not of
/// observed hardware: the loads of a running program go through a cache that
/// nothing keeps coherent — a line read once is served again from the cache,
/// whatever was written to memory since (by a program or by the host), until
/// the caches are invalidated.
#[derive(Default)]
struct StaleReads {
    /// Bytes per cache line (a power of two up to a page); 0 = the model is
    /// off and memory is coherent, as it always was.
    line: u64,
    /// A program is running: only its loads go through the cache.
    in_program: bool,
    lines: BTreeMap<u64, Vec<u8>>,
    /// Bytes served from the cache that differed from memory at that time.
    stale_bytes: u64,
}

impl GpuMem {
    pub fn write(&mut self, va: u64, data: &[u8]) {
        // Page by page (one map lookup per page, not per byte); the same bytes land where they did.
        let mut done = 0usize;
        while done < data.len() {
            let a = va + done as u64;
            let at = (a % PAGE) as usize;
            let n = (PAGE as usize - at).min(data.len() - done);
            let page = self
                .pages
                .entry(a / PAGE)
                .or_insert_with(|| Box::new([0; PAGE as usize]));
            page[at..at + n].copy_from_slice(&data[done..done + n]);
            done += n;
        }
    }

    fn byte(&self, a: u64) -> GpuResult<u8> {
        self.pages
            .get(&(a / PAGE))
            .map(|p| p[(a % PAGE) as usize])
            .ok_or(GpuError::InvalidArgument(
                "SIM: citire din memorie GPU nemapata",
            ))
    }

    /// Reading memory that was never written is an error (a real GPU would
    /// fault on an unmapped address). With the stale-read model on and a
    /// program running, the bytes come from the model's cache lines.
    pub fn read(&self, va: u64, out: &mut [u8]) -> GpuResult<()> {
        let mut st = self.stale.borrow_mut();
        if st.line == 0 || !st.in_program {
            // Page by page; a page never written is the same error as before.
            let mut done = 0usize;
            while done < out.len() {
                let a = va + done as u64;
                let at = (a % PAGE) as usize;
                let n = (PAGE as usize - at).min(out.len() - done);
                let page = self
                    .pages
                    .get(&(a / PAGE))
                    .ok_or(GpuError::InvalidArgument(
                        "SIM: citire din memorie GPU nemapata",
                    ))?;
                out[done..done + n].copy_from_slice(&page[at..at + n]);
                done += n;
            }
            return Ok(());
        }
        let line = st.line;
        for (i, b) in out.iter_mut().enumerate() {
            let a = va + i as u64;
            let base = a - a % line;
            let now = self.byte(a)?;
            let at = (a - base) as usize;
            let cached = match st.lines.entry(base) {
                Entry::Occupied(l) => l.get()[at],
                Entry::Vacant(v) => {
                    let fetched = (0..line)
                        .map(|k| self.byte(base + k))
                        .collect::<GpuResult<Vec<u8>>>()?;
                    v.insert(fetched)[at]
                }
            };
            if cached != now {
                st.stale_bytes += 1;
            }
            *b = cached;
        }
        Ok(())
    }

    /// C-139: marks the start/end of a program run for the stale-read model;
    /// returns the previous state.
    fn set_in_program(&self, on: bool) -> bool {
        core::mem::replace(&mut self.stale.borrow_mut().in_program, on)
    }

    /// C-139: what an invalidation of the shader data caches does in the model.
    fn drop_cached_lines(&self) {
        self.stale.borrow_mut().lines.clear();
    }

    /// C-210 R-8 (session 511): does any page of `[va, va + len)` exist? (A scratch range of the model must be empty.)
    pub fn any_page(&self, va: u64, len: u64) -> bool {
        len != 0
            && self
                .pages
                .range(va / PAGE..=(va + len - 1) / PAGE)
                .next()
                .is_some()
    }

    /// C-210 R-8 (session 511): forgets every page of `[va, va + len)` (the model's own scratch range, emptied again).
    pub fn forget(&mut self, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        let keys: Vec<u64> = self
            .pages
            .range(va / PAGE..=(va + len - 1) / PAGE)
            .map(|(k, _)| *k)
            .collect();
        for k in keys {
            self.pages.remove(&k);
        }
    }

    pub fn read_u32(&self, va: u64) -> GpuResult<u32> {
        let mut b = [0; 4];
        self.read(va, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn read_u64(&self, va: u64) -> GpuResult<u64> {
        let mut b = [0; 8];
        self.read(va, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn write_u32(&mut self, va: u64, v: u32) {
        self.write(va, &v.to_le_bytes());
    }

    pub fn read_f32s(&self, va: u64, n: usize) -> GpuResult<Vec<f32>> {
        (0..n)
            .map(|i| self.read_u32(va + 4 * i as u64).map(f32::from_bits))
            .collect()
    }

    pub fn write_f32s(&mut self, va: u64, v: &[f32]) {
        for (i, x) in v.iter().enumerate() {
            self.write_u32(va + 4 * i as u64, x.to_bits());
        }
    }

    /// I10a: copies `len` bytes at GPU VA `va` (8-byte aligned) out of a
    /// simulated VRAM, through the page tables at `root`, read by the
    /// independent walker [`translate`] — what the GPU would fetch.
    pub fn load_from_vram(
        &mut self,
        vram: &SimVram,
        root: u64,
        va: u64,
        len: u64,
    ) -> GpuResult<()> {
        if !va.is_multiple_of(8) || !len.is_multiple_of(8) {
            return Err(bad("SIM: copiere din VRAM nealiniata"));
        }
        for off in (0..len).step_by(8) {
            let pa = translate(vram, root, va + off)
                .map_err(|_| bad("SIM: adresa GPU fara traducere"))?
                .pa;
            let v = vram.read_u64(pa).map_err(bad)?;
            self.write(va + off, &v.to_le_bytes());
        }
        Ok(())
    }

    /// I10a: the reverse — what the GPU wrote (e.g. `GPGet`) back into the
    /// simulated VRAM, through the same page tables.
    pub fn store_to_vram(&self, vram: &mut SimVram, root: u64, va: u64, len: u64) -> GpuResult<()> {
        if !va.is_multiple_of(8) || !len.is_multiple_of(8) {
            return Err(bad("SIM: copiere in VRAM nealiniata"));
        }
        for off in (0..len).step_by(8) {
            let pa = translate(vram, root, va + off)
                .map_err(|_| bad("SIM: adresa GPU fara traducere"))?
                .pa;
            vram.write_u64(pa, self.read_u64(va + off)?).map_err(bad)?;
        }
        Ok(())
    }
}

impl GpuMem {
    /// C-83 (I11): like [`Self::load_from_vram`], but a page may also be in
    /// host RAM (`sys`, a second [`SimVram`] used as the model of the
    /// OS's DMA memory, indexed by bus address), found by [`translate_any`].
    pub fn load_from(
        &mut self,
        vram: &SimVram,
        sys: &SimVram,
        root: u64,
        va: u64,
        len: u64,
    ) -> GpuResult<()> {
        if !va.is_multiple_of(8) || !len.is_multiple_of(8) {
            return Err(bad("SIM: copiere nealiniata"));
        }
        let mut tlb = Tlb::default();
        for off in (0..len).step_by(8) {
            let t = tlb.get(vram, root, va + off)?;
            let v = match t.aperture {
                Aperture::Vram => vram.read_u64(t.addr),
                _ => sys.read_u64(t.addr),
            }
            .map_err(bad)?;
            self.write(va + off, &v.to_le_bytes());
        }
        Ok(())
    }

    /// C-83 (I11): the reverse of [`Self::load_from`]; a read-only page is
    /// refused (the GPU would fault).
    pub fn store_to(
        &self,
        vram: &mut SimVram,
        sys: &mut SimVram,
        root: u64,
        va: u64,
        len: u64,
    ) -> GpuResult<()> {
        if !va.is_multiple_of(8) || !len.is_multiple_of(8) {
            return Err(bad("SIM: copiere nealiniata"));
        }
        let mut tlb = Tlb::default();
        for off in (0..len).step_by(8) {
            let t = tlb.get(vram, root, va + off)?;
            if t.read_only {
                return Err(bad("SIM: scriere GPU intr-o pagina doar-citire"));
            }
            let v = self.read_u64(va + off)?;
            match t.aperture {
                Aperture::Vram => vram.write_u64(t.addr, v),
                _ => sys.write_u64(t.addr, v),
            }
            .map_err(bad)?;
        }
        Ok(())
    }
}

/// The last 4 KiB page [`translate_any`] walked, reused for the next addresses of the same page (every page size
/// the MMU maps is a multiple of 4 KiB, so the page's bytes are contiguous at the other end too). Only within one
/// `load_from` / `store_to`: the page tables cannot change in between.
#[derive(Default)]
struct Tlb {
    last: Option<(u64, AnyTranslation)>,
}

impl Tlb {
    fn get(&mut self, vram: &SimVram, root: u64, va: u64) -> GpuResult<AnyTranslation> {
        let page = va & !(PAGE - 1);
        if let Some((p, t)) = self.last
            && p == page
        {
            return Ok(AnyTranslation {
                addr: t.addr + (va - page),
                ..t
            });
        }
        let t = translate_any(vram, root, va).map_err(|_| bad("SIM: adresa GPU fara traducere"))?;
        self.last = Some((
            page,
            AnyTranslation {
                addr: t.addr - (va - page),
                ..t
            },
        ));
        Ok(t)
    }
}

/// I10a: what the compute setup methods left in the model (`None` = never
/// set). Addresses are whole 64-bit values: `_A` (upper) then `_B` (lower).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeState {
    pub local_window: Option<u64>,
    pub shared_window: Option<u64>,
    pub local_memory: Option<u64>,
    /// `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B` and `_C` (max SM count).
    pub local_per_tpc: Option<u64>,
    pub local_max_sm: Option<u32>,
}

/// `USERD` offsets, from the generated `AmpereAControlGPFifo`.
pub const USERD_GP_GET: u64 = core::mem::offset_of!(AmpereAControlGPFifo, GPGet) as u64;
pub const USERD_GP_PUT: u64 = core::mem::offset_of!(AmpereAControlGPFifo, GPPut) as u64;

/// What a recognised program sees when "launched".
pub struct Launch<'a> {
    pub mem: &'a mut GpuMem,
    /// Constant buffer 0 address (from the QMD).
    pub cbuf0: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

pub type ProgramFn = fn(&mut Launch<'_>) -> GpuResult<()>;

/// What a program needs from its QMD besides the code (session 8). The model
/// refuses a launch whose QMD gives less, as a real SM would misbehave.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    pub shared_bytes: u32,
    pub barriers: u32,
}

/// Events the model records, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    SetObject {
        subch: u8,
        class: u32,
    },
    Release {
        addr: u64,
        payload: u64,
    },
    Acquire {
        addr: u64,
        at_least: u64,
    },
    Launch {
        qmd: u64,
        program: usize,
    },
    /// C-157 (RAM ↔ VRAM): one copy of the copy engine (`AMPERE_DMA_COPY_B`).
    CeCopy {
        src: u64,
        dst: u64,
        bytes: u64,
        pipelined: bool,
    },
}

/// C-157 (RAM ↔ VRAM), SIMULARE: the methods of the copy engine object seen so far (`clc7b5.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CeState {
    pub offset_in: u64,
    pub offset_out: u64,
    pub line_length: u32,
    pub sem_addr: u64,
    pub sem_payload: u32,
}

pub struct CommandProcessor {
    pub mem: GpuMem,
    programs: Vec<(Vec<u8>, ProgramFn, Needs)>,
    objects: [u32; 8],
    sem_addr: u64,
    sem_payload: u64,
    pcas_qmd: Option<u64>,
    pub events: Vec<Event>,
    /// I10a: the compute setup seen so far.
    pub compute: ComputeState,
    /// I10a: an `_A` (upper half) waiting for its `_B`, by method.
    upper: Option<(u32, u32)>,
    /// I10a: GPFIFO entries taken from rings by [`Self::run_channel`].
    pub entries_taken: u32,
    /// I10b: `INVALIDATE_SHADER_CACHES_NO_WFI` seen (the model has no
    /// caches; it only checks the fields).
    pub cache_invalidations: u32,
    /// C-69, SIMULARE: the model's GPU clock (ns), written by a timestamp
    /// release. It is *not* a measurement: it advances only by the costs
    /// below, which the test chooses.
    pub gpu_time_ns: u64,
    /// C-69, SIMULARE: simulated cost of one launch (added at each launch).
    pub sim_launch_ns: u64,
    /// C-69, SIMULARE: simulated cost of one method (added at each method).
    pub sim_method_ns: u64,
    /// C-69: `(addr, payload, time_ns)` of every timestamp release.
    pub timestamps: Vec<(u64, u64, u64)>,
    /// C-157, SIMULARE: the copy engine's method state.
    pub ce: CeState,
    /// C-157, SIMULARE: the copy engine's simulated speed (MB/s = bytes per µs; 0 = copies take no time). Pipelined
    /// copies are NOT overlapped by the model: it runs one copy after the other.
    pub sim_ce_mb_s: u64,
    /// C-157, SIMULARE: simulated fixed cost of one copy (ns).
    pub sim_ce_copy_ns: u64,
    /// C-165 (`docs/C-165_OCUPAREA.md`), SIMULARE: `[MIN, TARGET, MAX]` of the QMD's SM shared-memory step, one entry
    /// per launch that set a step (QMD units: KiB / 4 + 1). The model has no occupancy: it only checks and records.
    pub sm_configs: Vec<[u32; 3]>,
}

impl Default for CommandProcessor {
    fn default() -> Self {
        Self::new()
    }
}

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

impl CommandProcessor {
    pub fn new() -> Self {
        CommandProcessor {
            mem: GpuMem::default(),
            programs: Vec::new(),
            objects: [0; 8],
            sem_addr: 0,
            sem_payload: 0,
            pcas_qmd: None,
            events: Vec::new(),
            compute: ComputeState::default(),
            upper: None,
            entries_taken: 0,
            cache_invalidations: 0,
            gpu_time_ns: 0,
            sim_launch_ns: 0,
            sim_method_ns: 0,
            timestamps: Vec::new(),
            ce: CeState::default(),
            sim_ce_mb_s: 0,
            sim_ce_copy_ns: 0,
            sm_configs: Vec::new(),
        }
    }

    /// The model will "run" `run` when a QMD points at exactly `code`.
    /// Returns the program index used in [`Event::Launch`].
    pub fn register_program(&mut self, code: &[u8], run: ProgramFn) -> usize {
        self.register_program_with_needs(code, run, Needs::default())
    }

    /// Like [`Self::register_program`], for a program that uses shared memory
    /// and barriers: the QMD must declare at least `needs`.
    pub fn register_program_with_needs(
        &mut self,
        code: &[u8],
        run: ProgramFn,
        needs: Needs,
    ) -> usize {
        self.programs.push((code.to_vec(), run, needs));
        self.programs.len() - 1
    }

    /// C-210 VITEZA nr. 5 step (4b) (session 494): gives the program already registered with exactly `code` another
    /// stand-in (the first registration of a code is the one a launch finds). Returns how many entries changed (0:
    /// `code` was never registered — nothing changes). For a board where the same program is used in a new way (e.g.
    /// `mm_s8_v9n_nt_rs_res` with `res = C`, whose model also accepts that case).
    pub fn replace_program(&mut self, code: &[u8], run: ProgramFn, needs: Needs) -> usize {
        let mut n = 0;
        for p in self.programs.iter_mut().filter(|p| p.0 == code) {
            p.1 = run;
            p.2 = needs;
            n += 1;
        }
        n
    }

    /// C-139, SIMULARE of a **hypothesis** raised by os-305 (I13 passed on the
    /// board, I14 did not): the loads of a program go through a read cache of
    /// `line_bytes`-byte lines that is **not coherent** with later writes and
    /// is emptied only by `INVALIDATE_SHADER_CACHES_NO_WFI` (global data or
    /// constant) or by a QMD that asks for it
    /// (`INVALIDATE_SHADER_DATA_CACHE`). `0` turns the model off (the
    /// default: coherent memory). It is our reading of why every working
    /// stack invalidates before each launch; nothing here was observed on
    /// the board.
    pub fn model_stale_reads(&mut self, line_bytes: u64) -> GpuResult<()> {
        if line_bytes != 0 && (!line_bytes.is_power_of_two() || line_bytes > PAGE) {
            return Err(bad(
                "SIM: linia de cache trebuie sa fie putere a lui 2, cel mult o pagina",
            ));
        }
        let mut st = self.mem.stale.borrow_mut();
        // The same size again keeps the lines: only an invalidation empties
        // the cache, not a new doorbell.
        if st.line != line_bytes {
            st.line = line_bytes;
            st.lines.clear();
        }
        Ok(())
    }

    /// C-139: bytes the stale-read model served that differed from memory
    /// (0 = the model changed nothing, or is off).
    pub fn stale_bytes_served(&self) -> u64 {
        self.mem.stale.borrow().stale_bytes
    }

    /// I10a: a channel as the GPU sees it after the doorbell: reads `GPGet`
    /// and `GPPut` from USERD at `userd_va`, runs the ring entries from GET
    /// up to PUT (wrapping), then writes `GPGet = GPPut` back. A PUT outside
    /// the ring is an error (the host broke the protocol). Returns the
    /// number of entries taken.
    pub fn run_channel(&mut self, ring_va: u64, entries: u32, userd_va: u64) -> GpuResult<u32> {
        if entries < 2 || !entries.is_power_of_two() {
            return Err(bad("SIM: inel GPFIFO cu numar de intrari invalid"));
        }
        let get = self.mem.read_u32(userd_va + USERD_GP_GET)?;
        let put = self.mem.read_u32(userd_va + USERD_GP_PUT)?;
        if get >= entries || put >= entries {
            return Err(bad("SIM: GPGet/GPPut in afara inelului"));
        }
        let mut list = Vec::new();
        let mut i = get;
        while i != put {
            let a = ring_va + 8 * i as u64;
            list.push((self.mem.read_u32(a)?, self.mem.read_u32(a + 4)?));
            i = (i + 1) & (entries - 1);
        }
        self.run_gpfifo(&list)?;
        self.mem.write_u32(userd_va + USERD_GP_GET, put);
        self.entries_taken += list.len() as u32;
        Ok(list.len() as u32)
    }

    /// Processes GPFIFO entries (pairs of u32 as in clc56f `GP_ENTRY0/1`).
    pub fn run_gpfifo(&mut self, entries: &[(u32, u32)]) -> GpuResult<()> {
        for &(e0, e1) in entries {
            if h::NVC56F_GP_ENTRY0_FETCH.get(e0) != 0 {
                return Err(bad("SIM: GPFIFO cu FETCH conditional (nemodelat)"));
            }
            let va = ((h::NVC56F_GP_ENTRY1_GET_HI.get(e1) as u64) << 32)
                | ((h::NVC56F_GP_ENTRY0_GET.get(e0) as u64) << 2);
            let len = h::NVC56F_GP_ENTRY1_LENGTH.get(e1) as usize;
            if len == 0 {
                return Err(bad("SIM: GPFIFO cu lungime 0"));
            }
            let words: Vec<u32> = (0..len)
                .map(|i| self.mem.read_u32(va + 4 * i as u64))
                .collect::<GpuResult<_>>()?;
            self.run_pushbuffer(&words)?;
        }
        Ok(())
    }

    fn run_pushbuffer(&mut self, w: &[u32]) -> GpuResult<()> {
        let mut i = 0;
        while i < w.len() {
            let hdr = w[i];
            i += 1;
            let op = h::NVC56F_DMA_SEC_OP.get(hdr);
            let subch = h::NVC56F_DMA_METHOD_SUBCHANNEL.get(hdr) as u8;
            let method = h::NVC56F_DMA_METHOD_ADDRESS.get(hdr) << 2;
            if op == h::NVC56F_DMA_SEC_OP_IMMD_DATA_METHOD {
                self.method(subch, method, h::NVC56F_DMA_IMMD_DATA.get(hdr))?;
                continue;
            }
            let n = h::NVC56F_DMA_METHOD_COUNT.get(hdr) as usize;
            let data = w.get(i..i + n).ok_or(bad("SIM: pushbuffer trunchiat"))?;
            i += n;
            for (k, &d) in data.iter().enumerate() {
                let m = match op {
                    h::NVC56F_DMA_SEC_OP_INC_METHOD => method + 4 * k as u32,
                    h::NVC56F_DMA_SEC_OP_NON_INC_METHOD => method,
                    h::NVC56F_DMA_SEC_OP_ONE_INC => method + if k == 0 { 0 } else { 4 },
                    _ => return Err(bad("SIM: SEC_OP nemodelat")),
                };
                self.method(subch, m, d)?;
            }
        }
        Ok(())
    }

    fn method(&mut self, subch: u8, m: u32, d: u32) -> GpuResult<()> {
        self.gpu_time_ns += self.sim_method_ns;
        // Host (channel) methods are below 0x100 on every subchannel.
        if m < 0x100 && m != c::NVC7C0_SET_OBJECT {
            return self.host_method(m, d);
        }
        if m == c::NVC7C0_SET_OBJECT {
            let class = c::NVC7C0_SET_OBJECT_CLASS_ID.get(d);
            self.objects[subch as usize] = class;
            self.events.push(Event::SetObject { subch, class });
            return Ok(());
        }
        if self.objects[subch as usize] == ce::AMPERE_DMA_COPY_B {
            return self.ce_method(m, d);
        }
        if self.objects[subch as usize] != c::AMPERE_COMPUTE_B {
            return Err(bad(
                "SIM: metoda de calcul pe un subcanal fara AMPERE_COMPUTE_B",
            ));
        }
        match m {
            c::NVC7C0_SEND_PCAS_A => {
                self.pcas_qmd =
                    Some((c::NVC7C0_SEND_PCAS_A_QMD_ADDRESS_SHIFTED8.get(d) as u64) << 8);
                Ok(())
            }
            c::NVC7C0_SEND_SIGNALING_PCAS2_B => {
                let a = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION.get(d);
                if a != c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE
                    && a != c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE
                {
                    return Err(bad("SIM: actiune PCAS nemodelata"));
                }
                let qmd = self
                    .pcas_qmd
                    .take()
                    .ok_or(bad("SIM: lansare fara SEND_PCAS_A"))?;
                self.launch(qmd)
            }
            c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI => {
                let known = [
                    c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_INSTRUCTION,
                    c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA,
                    c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT,
                ];
                if known.iter().fold(d, |r, f| f.set(r, 0)) != 0 {
                    return Err(bad("SIM: biti nemodelati in INVALIDATE_SHADER_CACHES"));
                }
                self.cache_invalidations += 1;
                // C-139: the stale-read model (if on) forgets its lines.
                if c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA.get(d) != 0
                    || c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT.get(d) != 0
                {
                    self.mem.drop_cached_lines();
                }
                Ok(())
            }
            m => self.setup_method(m, d),
        }
    }

    /// I10a: the `_A`/`_B` address pairs of the compute setup. An `_A` is
    /// kept until its `_B`; bits outside a field are refused (the hardware
    /// would drop them and the address would be wrong).
    fn setup_method(&mut self, m: u32, d: u32) -> GpuResult<()> {
        let pairs: [(u32, Field, u32); 4] = [
            (
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A_BASE_ADDRESS_UPPER,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B,
            ),
            (
                c::NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
                c::NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A_BASE_ADDRESS_UPPER,
                c::NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_B,
            ),
            (
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_A,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_A_ADDRESS_UPPER,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_B,
            ),
            (
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A_SIZE_UPPER,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B,
            ),
        ];
        if let Some(&(a, f, _)) = pairs.iter().find(|p| p.0 == m) {
            if f.get(d) << f.lo != d {
                return Err(bad("SIM: biti in afara campului _A"));
            }
            self.upper = Some((a, f.get(d)));
            return Ok(());
        }
        if let Some(&(a, _, _)) = pairs.iter().find(|p| p.2 == m) {
            let hi = match self.upper.take() {
                Some((pa, hi)) if pa == a => hi,
                _ => return Err(bad("SIM: _B fara _A-ul lui")),
            };
            let v = Some(((hi as u64) << 32) | d as u64);
            let st = &mut self.compute;
            match a {
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A => st.local_window = v,
                c::NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A => st.shared_window = v,
                c::NVC7C0_SET_SHADER_LOCAL_MEMORY_A => st.local_memory = v,
                _ => st.local_per_tpc = v,
            }
            return Ok(());
        }
        if m == c::NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C {
            let f = c::NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C_MAX_SM_COUNT;
            if f.get(d) << f.lo != d {
                return Err(bad("SIM: biti in afara campului MAX_SM_COUNT"));
            }
            self.compute.local_max_sm = Some(f.get(d));
            return Ok(());
        }
        Err(bad("SIM: metoda de calcul nemodelata"))
    }

    /// C-157 (RAM ↔ VRAM): the copy engine methods a one-line copy needs (`clc7b5.h`, tinygrad's copy as the
    /// specification): source / destination VAs, the length, the semaphore, `LAUNCH_DMA`. Any bit of `LAUNCH_DMA`
    /// the model does not know is refused (block-linear layouts, several lines, remap, physical addresses,
    /// interrupts, reductions).
    fn ce_method(&mut self, m: u32, d: u32) -> GpuResult<()> {
        let upper = |f: Field| -> GpuResult<u64> {
            if f.get(d) << f.lo != d {
                return Err(bad("SIM: biti in afara campului UPPER (copiere)"));
            }
            Ok((f.get(d) as u64) << 32)
        };
        let st = &mut self.ce;
        match m {
            ce::NVC7B5_OFFSET_IN_UPPER => {
                st.offset_in =
                    upper(ce::NVC7B5_OFFSET_IN_UPPER_UPPER)? | (st.offset_in & 0xffff_ffff)
            }
            ce::NVC7B5_OFFSET_IN_LOWER => st.offset_in = (st.offset_in & !0xffff_ffff) | d as u64,
            ce::NVC7B5_OFFSET_OUT_UPPER => {
                st.offset_out =
                    upper(ce::NVC7B5_OFFSET_OUT_UPPER_UPPER)? | (st.offset_out & 0xffff_ffff)
            }
            ce::NVC7B5_OFFSET_OUT_LOWER => {
                st.offset_out = (st.offset_out & !0xffff_ffff) | d as u64
            }
            ce::NVC7B5_LINE_LENGTH_IN => st.line_length = d,
            ce::NVC7B5_SET_SEMAPHORE_A => {
                st.sem_addr = upper(ce::NVC7B5_SET_SEMAPHORE_A_UPPER)? | (st.sem_addr & 0xffff_ffff)
            }
            ce::NVC7B5_SET_SEMAPHORE_B => st.sem_addr = (st.sem_addr & !0xffff_ffff) | d as u64,
            ce::NVC7B5_SET_SEMAPHORE_PAYLOAD => st.sem_payload = d,
            ce::NVC7B5_LAUNCH_DMA => return self.ce_launch(d),
            _ => return Err(bad("SIM: metoda de copiere nemodelata")),
        }
        Ok(())
    }

    fn ce_launch(&mut self, d: u32) -> GpuResult<()> {
        let known = [
            ce::NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE,
            ce::NVC7B5_LAUNCH_DMA_FLUSH_ENABLE,
            ce::NVC7B5_LAUNCH_DMA_SEMAPHORE_TYPE,
            ce::NVC7B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT,
            ce::NVC7B5_LAUNCH_DMA_DST_MEMORY_LAYOUT,
        ];
        if known.iter().fold(d, |r, f| f.set(r, 0)) != 0 {
            return Err(bad("SIM: biti nemodelati in LAUNCH_DMA"));
        }
        let pitch = ce::NVC7B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH;
        if ce::NVC7B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT.get(d) != pitch
            || ce::NVC7B5_LAUNCH_DMA_DST_MEMORY_LAYOUT.get(d)
                != ce::NVC7B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH
        {
            return Err(bad("SIM: copiere block-linear nemodelata"));
        }
        let sem = ce::NVC7B5_LAUNCH_DMA_SEMAPHORE_TYPE.get(d);
        let four = ce::NVC7B5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_FOUR_WORD_SEMAPHORE;
        if sem != ce::NVC7B5_LAUNCH_DMA_SEMAPHORE_TYPE_NONE && sem != four {
            return Err(bad("SIM: semafor de copiere nemodelat"));
        }
        let st = self.ce;
        let pipelined = match ce::NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE.get(d) {
            ce::NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED => true,
            ce::NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED => false,
            _ => return Err(bad("SIM: LAUNCH_DMA fara copiere (nemodelat)")),
        };
        let bytes = st.line_length as u64;
        if bytes == 0 {
            return Err(bad("SIM: copiere de 0 octeti"));
        }
        let (se, de) = (st.offset_in + bytes, st.offset_out + bytes);
        if st.offset_in < de && st.offset_out < se {
            return Err(bad("SIM: copiere cu sursa si destinatia suprapuse"));
        }
        let mut buf = alloc::vec![0u8; bytes as usize];
        self.mem.read(st.offset_in, &mut buf)?;
        self.mem.write(st.offset_out, &buf);
        self.events.push(Event::CeCopy {
            src: st.offset_in,
            dst: st.offset_out,
            bytes,
            pipelined,
        });
        self.gpu_time_ns += self.sim_ce_copy_ns;
        if self.sim_ce_mb_s != 0 {
            self.gpu_time_ns += (bytes as u128 * 1000 / self.sim_ce_mb_s as u128) as u64;
        }
        if sem == four {
            // DEDUS: the four-word release = payload at +0, the GPU time at +8 (as the channel's timestamp record).
            if ce::NVC7B5_LAUNCH_DMA_FLUSH_ENABLE.get(d) != ce::NVC7B5_LAUNCH_DMA_FLUSH_ENABLE_TRUE
            {
                return Err(bad(
                    "SIM: semafor de copiere fara FLUSH_ENABLE (datele pot sosi dupa el)",
                ));
            }
            if !st.sem_addr.is_multiple_of(16) {
                return Err(bad("SIM: semafor de copiere nealiniat la 16"));
            }
            let mut rec = [0u8; 16];
            rec[..4].copy_from_slice(&st.sem_payload.to_le_bytes());
            rec[8..].copy_from_slice(&self.gpu_time_ns.to_le_bytes());
            self.mem.write(st.sem_addr, &rec);
            self.timestamps
                .push((st.sem_addr, st.sem_payload as u64, self.gpu_time_ns));
            self.events.push(Event::Release {
                addr: st.sem_addr,
                payload: st.sem_payload as u64,
            });
        }
        Ok(())
    }

    fn host_method(&mut self, m: u32, d: u32) -> GpuResult<()> {
        match m {
            h::NVC56F_SEM_ADDR_LO => {
                self.sem_addr = (self.sem_addr & !0xffff_ffff) | (d & !3) as u64
            }
            h::NVC56F_SEM_ADDR_HI => {
                self.sem_addr = (self.sem_addr & 0xffff_ffff) | ((d & 0x1ff_ffff) as u64) << 32
            }
            h::NVC56F_SEM_PAYLOAD_LO => {
                self.sem_payload = (self.sem_payload & !0xffff_ffff) | d as u64
            }
            h::NVC56F_SEM_PAYLOAD_HI => {
                self.sem_payload = (self.sem_payload & 0xffff_ffff) | (d as u64) << 32
            }
            h::NVC56F_SEM_EXECUTE => {
                // I10b: only the fields the model knows; a timestamp release
                // (16-byte record) is not modelled. `RELEASE_WFI` needs
                // nothing here: the model runs one method at a time.
                let known = [
                    h::NVC56F_SEM_EXECUTE_OPERATION,
                    h::NVC56F_SEM_EXECUTE_ACQUIRE_SWITCH_TSG,
                    h::NVC56F_SEM_EXECUTE_RELEASE_WFI,
                    h::NVC56F_SEM_EXECUTE_PAYLOAD_SIZE,
                    h::NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP,
                ];
                if known.iter().fold(d, |r, f| f.set(r, 0)) != 0 {
                    return Err(bad("SIM: biti nemodelati in SEM_EXECUTE"));
                }
                let wide = h::NVC56F_SEM_EXECUTE_PAYLOAD_SIZE.get(d)
                    == h::NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT;
                if wide && !self.sem_addr.is_multiple_of(8) {
                    return Err(bad("SIM: semafor pe 64 de biti nealiniat la 8"));
                }
                // C-69: the 16-byte record (payload, then the time at +8;
                // layout DEDUS, to be confirmed on the board: value at 0,
                // timestamp at 8, as tinygrad's signal). Only on a release,
                // aligned to 16.
                let stamp = h::NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP.get(d)
                    == h::NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP_EN;
                if stamp {
                    if h::NVC56F_SEM_EXECUTE_OPERATION.get(d)
                        != h::NVC56F_SEM_EXECUTE_OPERATION_RELEASE
                    {
                        return Err(bad("SIM: marca de timp doar la eliberare"));
                    }
                    if !self.sem_addr.is_multiple_of(16) {
                        return Err(bad("SIM: semafor cu marca de timp nealiniat la 16"));
                    }
                    self.mem
                        .write(self.sem_addr + 8, &self.gpu_time_ns.to_le_bytes());
                    let p = if wide {
                        self.sem_payload
                    } else {
                        self.sem_payload & 0xffff_ffff
                    };
                    self.timestamps.push((self.sem_addr, p, self.gpu_time_ns));
                }
                match h::NVC56F_SEM_EXECUTE_OPERATION.get(d) {
                    h::NVC56F_SEM_EXECUTE_OPERATION_RELEASE => {
                        let p = if wide {
                            self.sem_payload
                        } else {
                            self.sem_payload & 0xffff_ffff
                        };
                        let bytes = p.to_le_bytes();
                        self.mem
                            .write(self.sem_addr, &bytes[..if wide { 8 } else { 4 }]);
                        self.events.push(Event::Release {
                            addr: self.sem_addr,
                            payload: p,
                        });
                    }
                    h::NVC56F_SEM_EXECUTE_OPERATION_ACQ_STRICT_GEQ => {
                        let cur = if wide {
                            self.mem.read_u64(self.sem_addr)?
                        } else {
                            self.mem.read_u32(self.sem_addr)? as u64
                        };
                        if cur < self.sem_payload {
                            return Err(bad("SIM: semaforul asteptat nu vine niciodata"));
                        }
                        self.events.push(Event::Acquire {
                            addr: self.sem_addr,
                            at_least: self.sem_payload,
                        });
                    }
                    _ => return Err(bad("SIM: operatie de semafor nemodelata")),
                }
            }
            _ => return Err(bad("SIM: metoda de canal nemodelata")),
        }
        Ok(())
    }

    fn launch(&mut self, qmd_va: u64) -> GpuResult<()> {
        let mut raw = [0u8; QMD_SIZE];
        self.mem.read(qmd_va, &mut raw)?;
        let mut qmd = [0u32; QMD_SIZE / 4];
        for (i, w) in qmd.iter_mut().enumerate() {
            *w = u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        }
        let g = |f: QmdField| f.get(&qmd);
        if g(q::NVC6C0_QMDV03_00_QMD_MAJOR_VERSION) != 3 || g(q::NVC6C0_QMDV03_00_QMD_VERSION) != 0
        {
            return Err(bad("SIM: QMD nu e V03_00"));
        }
        let prog = ((g(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER) as u64) << 32)
            | g(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER) as u64;
        let index = self
            .programs
            .iter()
            .position(|(code, _, _)| {
                let mut buf = alloc::vec![0u8; code.len()];
                self.mem.read(prog, &mut buf).is_ok() && &buf == code
            })
            .ok_or(bad("SIM: program necunoscut la adresa din QMD"))?;
        if g(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_VALID(0)) != 1 {
            return Err(bad("SIM: bufferul constant 0 nu e valid in QMD"));
        }
        let cbuf0 = ((g(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0)) as u64) << 32)
            | g(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0)) as u64;
        let grid = [
            g(q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH),
            g(q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT),
            g(q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH),
        ];
        let block = [
            g(q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION0),
            g(q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION1),
            g(q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION2),
        ];
        if grid.contains(&0) || block.contains(&0) {
            return Err(bad("SIM: dimensiune 0 in QMD"));
        }
        let (run, needs) = (self.programs[index].1, self.programs[index].2);
        if g(q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE) < needs.shared_bytes {
            return Err(bad(
                "SIM: QMD da mai putina memorie partajata decat cere programul",
            ));
        }
        // C-165: the SM shared-memory step. 0 everywhere = a QMD without shared memory (`ComputeQmd::encode`).
        let sm = [
            g(q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE),
            g(q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE),
            g(q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE),
        ];
        if sm != [0, 0, 0] {
            if sm[0] > sm[1] || sm[1] > sm[2] {
                return Err(bad(
                    "SIM: QMD cu MIN > TARGET sau TARGET > MAX la treapta SM",
                ));
            }
            // C-168 p.3 (Z3): only the steps a QMD of ours can name — 8/16/32/64/96 KiB (Mesa NAK) and 100 KiB
            // (GA10x, `qmd::encode_with_sm_config_ga10x`) — in units 3/5/9/17/25/26; anything else is refused.
            if sm.iter().any(|u| !SM_CONFIG_UNITS_KNOWN.contains(u)) {
                return Err(bad("SIM: treapta SM necunoscuta in QMD"));
            }
            // Units are KiB / 4 + 1 (Mesa NAK `gv100_sm_config_smem_size`).
            let target_bytes = sm[1].saturating_sub(1) * 4096;
            if target_bytes < g(q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE) {
                return Err(bad(
                    "SIM: treapta SM e mai mica decat memoria comuna a blocului",
                ));
            }
        }
        if g(q::NVC6C0_QMDV03_00_BARRIER_COUNT) < needs.barriers {
            return Err(bad(
                "SIM: QMD declara mai putine bariere decat foloseste programul",
            ));
        }
        // C-139: a QMD may ask for the shader data cache to be invalidated
        // before its launch (tinygrad's QMDs do; ours do not set it yet).
        if g(q::NVC6C0_QMDV03_00_INVALIDATE_SHADER_DATA_CACHE)
            == q::NVC6C0_QMDV03_00_INVALIDATE_SHADER_DATA_CACHE_TRUE
        {
            self.mem.drop_cached_lines();
        }
        let was = self.mem.set_in_program(true);
        let ran = run(&mut Launch {
            mem: &mut self.mem,
            cbuf0,
            grid,
            block,
        });
        self.mem.set_in_program(was);
        ran?;
        if sm != [0, 0, 0] {
            self.sm_configs.push(sm);
        }
        self.gpu_time_ns += self.sim_launch_ns;
        self.events.push(Event::Launch {
            qmd: qmd_va,
            program: index,
        });
        if g(q::NVC6C0_QMDV03_00_RELEASE0_ENABLE) == q::NVC6C0_QMDV03_00_RELEASE0_ENABLE_TRUE {
            let addr = ((g(q::NVC6C0_QMDV03_00_RELEASE0_ADDRESS_UPPER) as u64) << 32)
                | g(q::NVC6C0_QMDV03_00_RELEASE0_ADDRESS_LOWER) as u64;
            let p = g(q::NVC6C0_QMDV03_00_RELEASE0_PAYLOAD_LOWER);
            self.mem.write_u32(addr, p);
            self.events.push(Event::Release {
                addr,
                payload: p as u64,
            });
        }
        Ok(())
    }
}

/// The CPU stand-in for `tools/nak/out/add64.sm86.sass`: reads the three
/// addresses from cbuf0 at 0x28/0x30/0x38 (tools/nak/README.md) and does
/// c[i] = a[i] + b[i] for every thread of a 64×1×1 block, through
/// `gpu-compute::reference::add_ftz` — NAK compiled the sum to `FADD.FTZ`
/// (subnormals flushed), so that is the oracle, not `reference::add`.
pub fn add64_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.grid != [1, 1, 1] || l.block != [64, 1, 1] {
        return Err(bad("SIM: add64 cere un bloc de 64x1x1"));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let (x, y) = (l.mem.read_f32s(a, 64)?, l.mem.read_f32s(b, 64)?);
    let mut out = alloc::vec![0.0f32; 64];
    gpu_compute::reference::add_ftz(&x, &y, &mut out)?;
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// The CPU stand-in for `tools/nak/out/matmul_naive.sm86.sass` (C-20 E,
/// step 1). Layout read from the NAK dump (`matmul_naive.sm86.txt`): the
/// workgroup base at cbuf0 0x0/0x4 (NVK's dispatch base; added to the block
/// index), a/b/c at 0x28/0x30/0x38, m/n/k at 0x40/0x44/0x48; thread x → row,
/// y → column; 16×16 threads per block; threads outside C return. Each
/// element is `reference::matmul_fma_ftz` (the dump shows `ffma.ftz`).
pub fn matmul_naive_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    matmul_on_cpu(l, false)
}

/// Step 2 (`matmul_coalesced.sm86.sass`): the same, with thread x → column
/// and y → row (the grid's x covers the columns).
pub fn matmul_coalesced_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    matmul_on_cpu(l, true)
}

fn matmul_on_cpu(l: &mut Launch<'_>, x_is_col: bool) -> GpuResult<()> {
    if l.block != [16, 16, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: matmul_naive cere blocuri de 16x16x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let mut out = alloc::vec![0.0f32; m * n];
    gpu_compute::reference::matmul_fma_ftz(&x, &y, &mut out, m, k, n)?;
    let (gx, gy) = ((l.grid[0] * 16) as usize, (l.grid[1] * 16) as usize);
    let (rows, cols) = if x_is_col { (gy, gx) } else { (gx, gy) };
    // Only the elements some thread owns are written (a grid that is too
    // small leaves the rest of C untouched, as the real kernel would).
    for r in 0..m.min(rows) {
        for col in 0..n.min(cols) {
            l.mem
                .write_u32(c + 4 * (r * n + col) as u64, out[r * n + col].to_bits());
        }
    }
    Ok(())
}

/// What `tools/nak/out/matmul_smem.sm86.sass` (step 3) needs: two 16×16 f32
/// tiles (`as_` at 0, `bs_` at 0x400 in the dump) and one `bar.sync` barrier.
pub const MATMUL_SMEM_NEEDS: Needs = Needs {
    shared_bytes: 2 * 16 * 16 * 4,
    barriers: 1,
};

/// The CPU stand-in for step 3 (`matmul_smem.sm86.sass`, shared-memory
/// tiles). Unlike steps 1–2 it follows the kernel's own algorithm: for each
/// workgroup, tile by tile, it fills the two 16×16 "shared" arrays exactly as
/// the threads would (zeros outside A/B), then every "thread" does its
/// `ffma.ftz` chain over min(16, K − t) entries, then the next tile. So the
/// test checks the tiling index arithmetic and the edge handling, and that
/// the result equals the plain FMA+FTZ oracle bit for bit. Thread x → column,
/// y → row; cbuf0 layout as steps 1–2.
pub fn matmul_smem_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const T: usize = 16;
    if l.block != [16, 16, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: matmul_smem cere blocuri de 16x16x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let fma_f32_ftz = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let mut acc = [[0.0f32; T]; T]; // [ty][tx]
            let mut t = 0;
            while t < k {
                let (mut as_, mut bs_) = ([[0.0f32; T]; T], [[0.0f32; T]; T]);
                for ty in 0..T {
                    for tx in 0..T {
                        let (row, col) = (gy * T + ty, gx * T + tx);
                        if row < m && t + tx < k {
                            as_[ty][tx] = x[row * k + t + tx];
                        }
                        if t + ty < k && col < n {
                            bs_[ty][tx] = y[(t + ty) * n + col];
                        }
                    }
                }
                // barrier()
                let len = T.min(k - t);
                for (ty, acc_row) in acc.iter_mut().enumerate() {
                    for (tx, acc_el) in acc_row.iter_mut().enumerate() {
                        for p in 0..len {
                            *acc_el = fma_f32_ftz(as_[ty][p], bs_[p][tx], *acc_el);
                        }
                    }
                }
                // barrier()
                t += T;
            }
            for (ty, acc_row) in acc.iter().enumerate() {
                for (tx, &v) in acc_row.iter().enumerate() {
                    let (row, col) = (gy * T + ty, gx * T + tx);
                    if row < m && col < n {
                        l.mem.write_u32(c + 4 * (row * n + col) as u64, v.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

/// C-160 point 4: what `tools/nak/out/mm_train.sm86.sass` needs — the same two
/// 16×16 f32 tiles and one barrier as step 3.
pub const MM_TRAIN_NEEDS: Needs = MATMUL_SMEM_NEEDS;

/// `mm_train` flags (cbuf0 0x54): A stored transposed, B stored transposed, add bias.
pub const MM_TRAIN_TA: u32 = 1;
pub const MM_TRAIN_TB: u32 = 2;
pub const MM_TRAIN_BIAS: u32 = 4;

/// The CPU stand-in for C-160 point 4's training matmul (`mm_train.sm86.sass`):
/// `C = op(A)·op(B) (+ bias)`, the three products of a `Linear` layer
/// (forward NT + bias, dX = NN, dW = TN). It follows the kernel's algorithm
/// like [`matmul_smem_on_cpu`] (tiles of op(A) and op(B) filled as the
/// threads would, zeros outside, `ffma.ftz` chain over min(16, K − t)
/// entries), then `fadd.ftz` of `bias[col]`. cbuf0: a/b/c/bias at
/// 0x28/0x30/0x38/0x40, m/n/k/flags at 0x48/0x4c/0x50/0x54 (NAK dump).
/// Unknown flag bits are refused: the program would ignore them, a caller
/// that sets them has a bug.
pub fn mm_train_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_blocks(l, MmEpilogue::Bias)
}

/// Order 20:11 step 3, second part: what `tools/nak/out/mm_train_gelu.sm86.sass` needs — `mm_train`'s two tiles and
/// one barrier.
pub const MM_TRAIN_GELU_NEEDS: Needs = MM_TRAIN_NEEDS;

/// The CPU stand-in for `mm_train_gelu.sm86.sass` (order 20:11 step 3, `docs/C-160_P7_LIPIRE_GELU.md`): the loop of
/// [`mm_train_on_cpu`] unchanged, then, instead of the bias, each element of C is
/// `gpu_compute::layer::gelu_tr_gpu`(u[row, col], Some(acc)) — `gelu_tr` mode 1 with acc in place of g. cbuf0 as
/// `mm_train` with `u` in the bias slot (0x40); the BIAS flag is refused (the program has no bias). A launch whose C
/// overlaps u is refused (other blocks would read u already overwritten).
pub fn mm_train_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_blocks(
        l,
        MmEpilogue::GeluBack(gpu_compute::layer::gelu_tr_gpu_back),
    )
}

/// [`mm_train_gelu_on_cpu`] with `gpu_compute::layer::gelu_tr_back_unfused_gpu` (Φ + u·φ with two roundings, no
/// FFMA): what the program would do if NAK had compiled its epilogue unlike `gelu_tr`'s. Not a model of our program —
/// T201 registers it to show the bit-for-bit comparison catches that difference.
pub fn mm_train_gelu_unfused_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_blocks(
        l,
        MmEpilogue::GeluBack(gpu_compute::layer::gelu_tr_back_unfused_gpu),
    )
}

/// C-157 p.2x (`docs/C-157_P2x_MM_TRAIN_TILE.md`): what `tools/nak/out/mm_train_tile.sm86.sass` needs — the 16×64
/// tile of op(A) and the 16×64 tile of op(B) (8 KiB) and one barrier.
pub const MM_TRAIN_TILE_NEEDS: Needs = Needs {
    shared_bytes: 2 * 16 * 64 * 4,
    barriers: 1,
};

/// The CPU stand-in for `mm_train_tile.sm86.sass`: `mm_train`'s job and cbuf0 (a/b/c/bias at 0x28/0x30/0x38/0x40,
/// m/n/k/flags at 0x48/0x4c/0x50/0x54) on blocks of 256 threads, each block a 64×64 piece of C; thread
/// (tx = tid % 16, ty = tid / 16) owns rows `ty + 16i`, columns `tx + 16j`. Per K-tile of 16 the "shared" tiles
/// `as_[p][r]` / `bs_[p][c]` hold op(A) / op(B) (zeros outside), then for p < min(16, K − t) the thread copies 4 + 4
/// values to "registers" and does its 16 `ffma.ftz`; finally `fadd.ftz` of `bias[col]` with BIAS. Same chains as
/// [`mm_train_on_cpu`], so the same bits; oracle `reference::matmul_t_fma_ftz`.
pub fn mm_train_tile_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tile_blocks(l, MmEpilogue::Bias)
}

/// C-165 follow-up (`docs/C-165_MM_TILE_GELU.md`): what `tools/nak/out/mm_train_tile_gelu.sm86.sass` needs — as
/// `mm_train_tile` (the two 16×64 tiles, 8 KiB, one barrier).
pub const MM_TRAIN_TILE_GELU_NEEDS: Needs = MM_TRAIN_TILE_NEEDS;

/// The CPU stand-in for `mm_train_tile_gelu.sm86.sass`: the loads, tiles and `ffma.ftz` chains of
/// [`mm_train_tile_on_cpu`] unchanged, then each element of C is `gpu_compute::layer::gelu_tr_gpu_back`(u[row, col],
/// acc) — the epilogue of [`mm_train_gelu_on_cpu`]. cbuf0 as `mm_train` with `u` at the bias slot (0x40); the BIAS
/// flag is refused, and so is a C overlapping u. Same bits as [`mm_train_gelu_on_cpu`].
pub fn mm_train_tile_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tile_blocks(
        l,
        MmEpilogue::GeluBack(gpu_compute::layer::gelu_tr_gpu_back),
    )
}

fn mm_train_tile_blocks(l: &mut Launch<'_>, epi: MmEpilogue) -> GpuResult<()> {
    const B: usize = 64;
    const BK: usize = 16;
    const TM: usize = 4;
    const THREADS: usize = 256;
    if l.block != [THREADS as u32, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_train_tile cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let bias_va = l.mem.read_u64(l.cbuf0 + 0x40)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let flags = l.mem.read_u32(l.cbuf0 + 0x54)?;
    if flags & !(MM_TRAIN_TA | MM_TRAIN_TB | MM_TRAIN_BIAS) != 0 {
        return Err(bad("SIM: mm_train_tile: biti de optiuni necunoscuti"));
    }
    let (ta, tb) = (flags & MM_TRAIN_TA != 0, flags & MM_TRAIN_TB != 0);
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let gelu = match epi {
        MmEpilogue::Bias => None,
        MmEpilogue::GeluBack(f) => {
            if flags & MM_TRAIN_BIAS != 0 {
                return Err(bad("SIM: mm_train_tile_gelu nu are bias"));
            }
            let bytes = 4 * (m * n) as u64;
            if c < bias_va + bytes && bias_va < c + bytes {
                return Err(bad("SIM: mm_train_tile_gelu: C se suprapune cu u"));
            }
            Some((f, l.mem.read_f32s(bias_va, m * n)?))
        }
    };
    let bias = if gelu.is_none() && flags & MM_TRAIN_BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let op_a = |r: usize, p: usize| if ta { x[p * m + r] } else { x[r * k + p] };
    let op_b = |p: usize, col: usize| if tb { y[col * k + p] } else { y[p * n + col] };
    let fma = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let (row0, col0) = (gy * B, gx * B);
            let mut acc = alloc::vec![[0.0f32; TM * TM]; THREADS];
            let mut t = 0;
            while t < k {
                let mut as_ = [0.0f32; BK * B];
                let mut bs_ = [0.0f32; BK * B];
                for p in 0..BK {
                    for r in 0..B {
                        if row0 + r < m && t + p < k {
                            as_[p * B + r] = op_a(row0 + r, t + p);
                        }
                        if t + p < k && col0 + r < n {
                            bs_[p * B + r] = op_b(t + p, col0 + r);
                        }
                    }
                }
                // barrier()
                let len = BK.min(k - t);
                for (tid, acc_t) in acc.iter_mut().enumerate() {
                    let (tx, ty) = (tid % 16, tid / 16);
                    for p in 0..len {
                        let reg_m: [f32; TM] = core::array::from_fn(|i| as_[p * B + ty + 16 * i]);
                        let reg_n: [f32; TM] = core::array::from_fn(|j| bs_[p * B + tx + 16 * j]);
                        for i in 0..TM {
                            for j in 0..TM {
                                acc_t[i * TM + j] = fma(reg_m[i], reg_n[j], acc_t[i * TM + j]);
                            }
                        }
                    }
                }
                // barrier()
                t += BK;
            }
            for (tid, acc_t) in acc.iter().enumerate() {
                let (tx, ty) = (tid % 16, tid / 16);
                for i in 0..TM {
                    for j in 0..TM {
                        let (row, col) = (row0 + ty + 16 * i, col0 + tx + 16 * j);
                        if row < m && col < n {
                            let v = acc_t[i * TM + j];
                            let v = match (&bias, &gelu) {
                                (Some(bv), _) => gpu_compute::math::add_f32_ftz(v, bv[col]),
                                (None, Some((f, u))) => f(u[row * n + col], v),
                                (None, None) => v,
                            };
                            l.mem.write_u32(c + 4 * (row * n + col) as u64, v.to_bits());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// C-165 (`docs/C-165_CURSA_MM.md`): the tile geometry of one race variant of `mm_train_tile`
/// (`tools/nak/mm_tv_<name>.comp` over `tools/nak/mm_train_tv.glsl`). A block of `(bm/tm)·(bn/tn)` threads computes a
/// `bm × bn` piece of C, `tm × tn` results per thread, K in slices of `bk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmTileGeometry {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub tm: u32,
    pub tn: u32,
}

impl MmTileGeometry {
    /// Threads per block (x only).
    pub const fn threads(&self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }
    /// What the program needs from its QMD: the two shared tiles and one barrier.
    pub const fn needs(&self) -> Needs {
        Needs {
            shared_bytes: 4 * self.bk * (self.bm + self.bn),
            barriers: 1,
        }
    }
}

/// C-165: `mm_tv_128x64` — 128 × 64 of C per block, BK 16, 8 × 4 per thread.
pub const MM_TV_128X64: MmTileGeometry = MmTileGeometry {
    bm: 128,
    bn: 64,
    bk: 16,
    tm: 8,
    tn: 4,
};
/// C-165: `mm_tv_64x128` — 64 × 128 of C per block, BK 16, 4 × 8 per thread.
pub const MM_TV_64X128: MmTileGeometry = MmTileGeometry {
    bm: 64,
    bn: 128,
    bk: 16,
    tm: 4,
    tn: 8,
};
/// C-165: `mm_tv_128x128` — 128 × 128 of C per block, BK 8, 8 × 8 per thread.
pub const MM_TV_128X128: MmTileGeometry = MmTileGeometry {
    bm: 128,
    bn: 128,
    bk: 8,
    tm: 8,
    tn: 8,
};
/// C-165: `mm_tv_64x64k8` — 64 × 64 of C per block, BK 8, 4 × 4 per thread.
pub const MM_TV_64X64K8: MmTileGeometry = MmTileGeometry {
    bm: 64,
    bn: 64,
    bk: 8,
    tm: 4,
    tn: 4,
};

/// C-165 (`docs/C-165_DIETA_128.md`): `mm_tv_128x128t512` — the register diet of `mm_tv_128x128`: 128 × 128 of C per
/// block, BK 8, but 512 threads with 8 × 4 results each.
pub const MM_TV_128X128T512: MmTileGeometry = MmTileGeometry {
    bm: 128,
    bn: 128,
    bk: 8,
    tm: 8,
    tn: 4,
};

/// CPU stand-in for `mm_tv_128x64.sm86.sass` (see [`mm_train_tv_on_cpu`]).
pub fn mm_tv_128x64_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tv_on_cpu(l, MM_TV_128X64)
}
/// CPU stand-in for `mm_tv_64x128.sm86.sass` (see [`mm_train_tv_on_cpu`]).
pub fn mm_tv_64x128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tv_on_cpu(l, MM_TV_64X128)
}
/// CPU stand-in for `mm_tv_128x128.sm86.sass` (see [`mm_train_tv_on_cpu`]).
pub fn mm_tv_128x128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tv_on_cpu(l, MM_TV_128X128)
}
/// CPU stand-in for `mm_tv_64x64k8.sm86.sass` (see [`mm_train_tv_on_cpu`]).
pub fn mm_tv_64x64k8_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tv_on_cpu(l, MM_TV_64X64K8)
}

/// CPU stand-in for `mm_tv_128x128t512.sm86.sass` (see [`mm_train_tv_on_cpu`]).
pub fn mm_tv_128x128t512_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_train_tv_on_cpu(l, MM_TV_128X128T512)
}

/// C-165: the CPU model of `tools/nak/mm_train_tv.glsl` for geometry `g`: `mm_train`'s job and cbuf0 on blocks of
/// `g.threads()` threads; thread (tx = tid % TX, ty = tid / TX), TX = bn/tn, TY = bm/tm, owns rows `ty + TY·i` and
/// columns `tx + TX·j`. Per K-slice the "shared" tiles hold op(A) / op(B) (zeros outside C), filled element by element
/// as the threads do (`idx = tid + threads·e`, the same mapping as the GLSL); then for p < min(bk, K − t) each thread
/// copies tm + tn values to "registers" and does its tm·tn `ffma.ftz`; finally `fadd.ftz` of `bias[col]` with BIAS.
/// Same chains as [`mm_train_on_cpu`], so the same bits; oracle `reference::matmul_t_fma_ftz`.
pub fn mm_train_tv_on_cpu(l: &mut Launch<'_>, g: MmTileGeometry) -> GpuResult<()> {
    let (bm, bn, bk, tm, tn) = (
        g.bm as usize,
        g.bn as usize,
        g.bk as usize,
        g.tm as usize,
        g.tn as usize,
    );
    let threads = g.threads() as usize;
    let (tx_n, ty_n) = (bn / tn, bm / tm);
    if l.block != [threads as u32, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_train_tv: blocuri gresite pentru varianta"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let bias_va = l.mem.read_u64(l.cbuf0 + 0x40)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let flags = l.mem.read_u32(l.cbuf0 + 0x54)?;
    if flags & !(MM_TRAIN_TA | MM_TRAIN_TB | MM_TRAIN_BIAS) != 0 {
        return Err(bad("SIM: mm_train_tv: biti de optiuni necunoscuti"));
    }
    let (ta, tb) = (flags & MM_TRAIN_TA != 0, flags & MM_TRAIN_TB != 0);
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let bias = if flags & MM_TRAIN_BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let fma = gpu_compute::math::fma_f32_ftz;
    let mut as_ = alloc::vec![0.0f32; bk * bm];
    let mut bs_ = alloc::vec![0.0f32; bk * bn];
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let (row0, col0) = (gy * bm, gx * bn);
            let mut acc = alloc::vec![0.0f32; threads * tm * tn];
            let mut t = 0;
            while t < k {
                // The loads, thread by thread, as in the GLSL (each element written exactly once).
                for tid in 0..threads {
                    for e in 0..bk * bm / threads {
                        let idx = tid + threads * e;
                        let (r, p) = if ta {
                            (idx % bm, idx / bm)
                        } else {
                            (idx / bk, idx % bk)
                        };
                        let (ar, ak) = (row0 + r, t + p);
                        as_[p * bm + r] = if ar < m && ak < k {
                            if ta { x[ak * m + ar] } else { x[ar * k + ak] }
                        } else {
                            0.0
                        };
                    }
                    for e in 0..bk * bn / threads {
                        let idx = tid + threads * e;
                        let (q, cc) = if tb {
                            (idx % bk, idx / bk)
                        } else {
                            (idx / bn, idx % bn)
                        };
                        let (bkk, bc) = (t + q, col0 + cc);
                        bs_[q * bn + cc] = if bkk < k && bc < n {
                            if tb { y[bc * k + bkk] } else { y[bkk * n + bc] }
                        } else {
                            0.0
                        };
                    }
                }
                // barrier()
                let len = bk.min(k - t);
                for (tid, acc_t) in acc.chunks_mut(tm * tn).enumerate() {
                    let (tx, ty) = (tid % tx_n, tid / tx_n);
                    for p in 0..len {
                        for i in 0..tm {
                            let am = as_[p * bm + ty + ty_n * i];
                            for j in 0..tn {
                                let bv = bs_[p * bn + tx + tx_n * j];
                                acc_t[i * tn + j] = fma(am, bv, acc_t[i * tn + j]);
                            }
                        }
                    }
                }
                // barrier()
                t += bk;
            }
            for (tid, acc_t) in acc.chunks(tm * tn).enumerate() {
                let (tx, ty) = (tid % tx_n, tid / tx_n);
                for i in 0..tm {
                    for j in 0..tn {
                        let (row, col) = (row0 + ty + ty_n * i, col0 + tx + tx_n * j);
                        if row < m && col < n {
                            let mut v = acc_t[i * tn + j];
                            if let Some(bv) = &bias {
                                v = gpu_compute::math::add_f32_ftz(v, bv[col]);
                            }
                            l.mem.write_u32(c + 4 * (row * n + col) as u64, v.to_bits());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// What `mm_train` / `mm_train_gelu` do with a finished sum.
#[derive(Clone, Copy)]
enum MmEpilogue {
    /// `mm_train`: `fadd.ftz` of bias[col] with the BIAS flag, nothing otherwise.
    Bias,
    /// `mm_train_gelu`: `f(u[row, col], acc)`, u at the bias slot.
    GeluBack(fn(f32, f32) -> f32),
}

fn mm_train_blocks(l: &mut Launch<'_>, epi: MmEpilogue) -> GpuResult<()> {
    const T: usize = 16;
    if l.block != [16, 16, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_train cere blocuri de 16x16x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let bias_va = l.mem.read_u64(l.cbuf0 + 0x40)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let flags = l.mem.read_u32(l.cbuf0 + 0x54)?;
    if flags & !(MM_TRAIN_TA | MM_TRAIN_TB | MM_TRAIN_BIAS) != 0 {
        return Err(bad("SIM: mm_train: biti de optiuni necunoscuti"));
    }
    let (ta, tb) = (flags & MM_TRAIN_TA != 0, flags & MM_TRAIN_TB != 0);
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let gelu = match epi {
        MmEpilogue::Bias => None,
        MmEpilogue::GeluBack(f) => {
            if flags & MM_TRAIN_BIAS != 0 {
                return Err(bad("SIM: mm_train_gelu nu are bias"));
            }
            let bytes = 4 * (m * n) as u64;
            if c < bias_va + bytes && bias_va < c + bytes {
                return Err(bad("SIM: mm_train_gelu: C se suprapune cu u"));
            }
            Some((f, l.mem.read_f32s(bias_va, m * n)?))
        }
    };
    let bias = if gelu.is_none() && flags & MM_TRAIN_BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let op_a = |r: usize, p: usize| if ta { x[p * m + r] } else { x[r * k + p] };
    let op_b = |p: usize, col: usize| if tb { y[col * k + p] } else { y[p * n + col] };
    let fma_f32_ftz = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let mut acc = [[0.0f32; T]; T]; // [ty][tx]
            let mut t = 0;
            while t < k {
                let (mut as_, mut bs_) = ([[0.0f32; T]; T], [[0.0f32; T]; T]);
                for ty in 0..T {
                    for tx in 0..T {
                        let (row, col) = (gy * T + ty, gx * T + tx);
                        if row < m && t + tx < k {
                            as_[ty][tx] = op_a(row, t + tx);
                        }
                        if t + ty < k && col < n {
                            bs_[ty][tx] = op_b(t + ty, col);
                        }
                    }
                }
                // barrier()
                let len = T.min(k - t);
                for (ty, acc_row) in acc.iter_mut().enumerate() {
                    for (tx, acc_el) in acc_row.iter_mut().enumerate() {
                        for p in 0..len {
                            *acc_el = fma_f32_ftz(as_[ty][p], bs_[p][tx], *acc_el);
                        }
                    }
                }
                // barrier()
                t += T;
            }
            for (ty, acc_row) in acc.iter().enumerate() {
                for (tx, &v) in acc_row.iter().enumerate() {
                    let (row, col) = (gy * T + ty, gx * T + tx);
                    if row < m && col < n {
                        let v = match (&bias, &gelu) {
                            (Some(bv), _) => gpu_compute::math::add_f32_ftz(v, bv[col]),
                            (None, Some((f, u))) => f(u[row * n + col], v),
                            (None, None) => v,
                        };
                        l.mem.write_u32(c + 4 * (row * n + col) as u64, v.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

/// C-160 point 4, program 7: what `tools/nak/out/xent.sm86.sass` needs — 32 bytes of shared memory (8 warp
/// results) and one barrier.
pub const XENT_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};

/// The CPU stand-in for C-160 point 4's loss program (`xent.sm86.sass`): one block of 256 per row (grid x = rows);
/// cbuf0 logits/targets/dlogits/loss at 0x28/0x30/0x38/0x40, v at 0x48, scale at 0x4c (NAK dump). Each row is
/// `gpu_compute::layer::xent_gpu256` (the program's order of the sums; `exp`/`ln`/`1/s` correctly rounded, the
/// board's `MUFU` approximate). A target outside the row gives a NaN loss and no one-hot, as the program.
pub fn xent_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: xent cere blocuri de 256x1x1, grila = randuri"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (z, tg, d, loss) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let v = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let scale = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    if v == 0 {
        return Ok(()); // the program returns at once
    }
    for row in 0..l.grid[0] as usize {
        let zr = l.mem.read_f32s(z + 4 * (row * v) as u64, v)?;
        let tgt = l.mem.read_u32(tg + 4 * row as u64)?;
        let (dr, lr) = gpu_compute::layer::xent_gpu256(&zr, tgt, scale);
        l.mem.write_f32s(d + 4 * (row * v) as u64, &dr);
        l.mem.write_u32(loss + 4 * row as u64, lr.to_bits());
    }
    Ok(())
}

/// C-183 G2 step (b): the CPU stand-in for the patch phase's loss (`xent_k.sm86.sass`): one block of 256 per row, grid
/// [n, B] (row b·n + i, i = the block's x, b = its y); cbuf0 logits/windows/dlogits/loss at 0x28/0x30/0x38/0x40, v at
/// 0x48, scale at 0x4c, n at 0x50, K at 0x54, inv_k at 0x58 (NAK dump). The K targets of block (i, b) are read at
/// `windows + 4·((b·(n+1) + i + 1)·K + j)`; each row is `gpu_compute::layer::xent_k_gpu256`. v = 0, K = 0 or K > 4:
/// the program returns at once (nothing written). Needs = [`XENT_NEEDS`].
pub fn xent_k_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: xent_k cere blocuri de 256x1x1, grila [n, B]"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (z, win, d, loss) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let v = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let scale = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    let n = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x54)? as usize;
    let inv_k = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x58)?);
    if v == 0 || k == 0 || k > 4 {
        return Ok(());
    }
    for b in 0..l.grid[1] as usize {
        for i in 0..l.grid[0] as usize {
            let row = b * n + i;
            let tb = (b * (n + 1) + i + 1) * k;
            let mut tg = [0u32; 4];
            for (j, t) in tg.iter_mut().enumerate().take(k) {
                *t = l.mem.read_u32(win + 4 * (tb + j) as u64)?;
            }
            let zr = l.mem.read_f32s(z + 4 * (row * v) as u64, v)?;
            let (dr, lr) = gpu_compute::layer::xent_k_gpu256(&zr, &tg[..k], inv_k, scale)
                .ok_or_else(|| bad("SIM: xent_k tinte"))?;
            l.mem.write_f32s(d + 4 * (row * v) as u64, &dr);
            l.mem.write_u32(loss + 4 * row as u64, lr.to_bits());
        }
    }
    Ok(())
}

/// C-183 G2, the `--pas-q8` chain on patches: the CPU stand-in for `xent_ko16.sm86.sass` (`tools/nak/xent_k.comp`
/// with `-DH16 -DO16`): [`xent_k_on_cpu`]'s rows (the same cbuf up to 0x5c) **without** the f32 `dlogits` write — only
/// the loss and the binary16 copy (`gpu_compute::mma::f32_to_f16` of `xent_k`'s d, to nearest, ties to even) at
/// `dl16 + 2·(row·v + k)`, dl16 at cbuf0 0x60 (NAK dump). The `dlogits` field at 0x38 stays in the cbuf, its memory
/// untouched. `dl16` missing, odd, or over logits / windows / dlogits / loss: REFUSED before anything is written.
/// v = 0, K = 0 or K > 4: the program returns at once. Needs = [`XENT_NEEDS`].
pub fn xent_ko16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: xent_ko16 cere blocuri de 256x1x1, grila [n, B]"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (z, win, d, loss, h) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x60)?,
    );
    let v = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let scale = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    let n = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x54)? as usize;
    let inv_k = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x58)?);
    if v == 0 || k == 0 || k > 4 {
        return Ok(());
    }
    let batch = l.grid[1] as usize;
    let rows = (batch * n) as u64;
    let nv = rows * v as u64;
    let wb = 4 * (batch * (n + 1) * k) as u64;
    if h == 0
        || !h.is_multiple_of(2)
        || ranges_overlap(z, 4 * nv, h, 2 * nv)
        || ranges_overlap(win, wb, h, 2 * nv)
        || ranges_overlap(d, 4 * nv, h, 2 * nv)
        || ranges_overlap(loss, 4 * rows, h, 2 * nv)
    {
        return Err(bad(
            "SIM: xent_ko16: copia lipsa, impara sau peste logits / ferestre / dY / pierdere",
        ));
    }
    for b in 0..batch {
        for i in 0..l.grid[0] as usize {
            let row = b * n + i;
            let tb = (b * (n + 1) + i + 1) * k;
            let mut tg = [0u32; 4];
            for (j, t) in tg.iter_mut().enumerate().take(k) {
                *t = l.mem.read_u32(win + 4 * (tb + j) as u64)?;
            }
            let zr = l.mem.read_f32s(z + 4 * (row * v) as u64, v)?;
            let (dr, lr) = gpu_compute::layer::xent_k_gpu256(&zr, &tg[..k], inv_k, scale)
                .ok_or_else(|| bad("SIM: xent_ko16 tinte"))?;
            let hb: Vec<u8> = dr
                .iter()
                .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
                .collect();
            l.mem.write(h + 2 * (row * v) as u64, &hb);
            l.mem.write_u32(loss + 4 * row as u64, lr.to_bits());
        }
    }
    Ok(())
}

/// C-168 v10 F4d: the CPU stand-in for `xent_h16.sm86.sass` (`tools/nak/xent.comp` with `-DH16`, first NAK tool):
/// [`xent_on_cpu`] (the same cbuf up to 0x50) + every `dlogits` number also written as binary16 (to nearest, ties to
/// even, `gpu_compute::mma::f32_to_f16`) at `dl16 + 2·(row·v + k)`, dl16 at cbuf0 0x50 (NAK dump). Needs = [`XENT_NEEDS`].
/// `dl16` missing, odd, or over logits / targets / dlogits / loss: REFUSED before anything is written.
pub fn xent_h16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: xent_h16 cere blocuri de 256x1x1, grila = randuri",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (z, tg, d, loss, h) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x50)?,
    );
    let v = u64::from(l.mem.read_u32(l.cbuf0 + 0x48)?);
    if v == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = u64::from(l.grid[0]);
    let n = rows * v;
    if h == 0
        || !h.is_multiple_of(2)
        || ranges_overlap(z, 4 * n, h, 2 * n)
        || ranges_overlap(tg, 4 * rows, h, 2 * n)
        || ranges_overlap(d, 4 * n, h, 2 * n)
        || ranges_overlap(loss, 4 * rows, h, 2 * n)
    {
        return Err(bad(
            "SIM: xent_h16: copia lipsa, impara sau peste logits / tinte / dY / pierdere",
        ));
    }
    xent_on_cpu(l)?;
    let dv = l.mem.read_f32s(d, n as usize)?;
    let hb: Vec<u8> = dv
        .iter()
        .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
        .collect();
    l.mem.write(h, &hb);
    Ok(())
}

/// C-168 v10 F4e: the CPU stand-in for `xent_o16.sm86.sass` (`tools/nak/xent.comp` with `-DH16 -DO16`, first NAK
/// tool): [`xent_h16_on_cpu`] **without** the f32 `dlogits` write — only the loss and the binary16 copy at `dl16` are
/// written; the `dlogits` field at 0x38 is still in the cbuf (the constants are `xent_h16`'s) and its memory is left
/// untouched. The same refusals as [`xent_h16_on_cpu`], before anything is written. Needs = [`XENT_NEEDS`].
pub fn xent_o16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: xent_o16 cere blocuri de 256x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (z, tg, d, loss, h) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x50)?,
    );
    let v = u64::from(l.mem.read_u32(l.cbuf0 + 0x48)?);
    let scale = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    if v == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = u64::from(l.grid[0]);
    let n = rows * v;
    if h == 0
        || !h.is_multiple_of(2)
        || ranges_overlap(z, 4 * n, h, 2 * n)
        || ranges_overlap(tg, 4 * rows, h, 2 * n)
        || ranges_overlap(d, 4 * n, h, 2 * n)
        || ranges_overlap(loss, 4 * rows, h, 2 * n)
    {
        return Err(bad(
            "SIM: xent_o16: copia lipsa, impara sau peste logits / tinte / dY / pierdere",
        ));
    }
    let vu = v as usize;
    for row in 0..rows {
        let zr = l.mem.read_f32s(z + 4 * row * v, vu)?;
        let tgt = l.mem.read_u32(tg + 4 * row)?;
        let (dr, lr) = gpu_compute::layer::xent_gpu256(&zr, tgt, scale);
        let hb: Vec<u8> = dr
            .iter()
            .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
            .collect();
        l.mem.write(h + 2 * row * v, &hb);
        l.mem.write_u32(loss + 4 * row, lr.to_bits());
    }
    Ok(())
}

/// C-168 v10 F4f: the longest row `xent_r.sm86.sass` takes — 64 values per thread in registers, 256 threads.
pub const XENT_R_MAX_V: u64 = 64 * 256;

/// C-168 v10 F4f: the CPU stand-in for `xent_r.sm86.sass` (`tools/nak/xent.comp` with `-DH16 -DO16 -DR64`, first NAK
/// tool): the row is read once into registers, then the same max / sum / f16 write as `xent_o16` in the same order →
/// the same bits as [`xent_o16_on_cpu`]. The program has no room for a row longer than [`XENT_R_MAX_V`]: such a launch
/// is refused here before anything is written (the launcher refuses it before building the cbuf). Otherwise the same
/// refusals as [`xent_o16_on_cpu`]. Needs = [`XENT_NEEDS`].
pub fn xent_r_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let v = u64::from(l.mem.read_u32(l.cbuf0 + 0x48)?);
    if v > XENT_R_MAX_V {
        return Err(bad("SIM: xent_r: randul are peste 16 384 de valori"));
    }
    xent_o16_on_cpu(l)
}

/// C-168 v10 F4h: what `xent_r3.sm86.sass` needs — the 8 warp results + the row maximum (36 bytes of shared memory)
/// and one barrier.
pub const XENT_R3_NEEDS: Needs = Needs {
    shared_bytes: 36,
    barriers: 1,
};

/// C-168 v10 F4h: the CPU stand-in for `xent_r3.sm86.sass` (`tools/nak/xent.comp` with `-DH16 -DO16 -DR64 -DRX
/// -DRFULL`, first NAK tool). A row of exactly [`XENT_R_MAX_V`] values takes the register path without per-value
/// conditions, any shorter row the `xent_o16` loop; both do `xent_o16`'s arithmetic in its order (max exact; each
/// thread's sum in k order from 0.0; `exp` of the same value with the same maximum) → the same bits as
/// [`xent_o16_on_cpu`]. The model follows the result, not the registers: which path the board takes is seen only in
/// its listing. Longer rows refused before anything is written, as [`xent_r_on_cpu`]. Needs = [`XENT_R3_NEEDS`].
pub fn xent_r3_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let v = u64::from(l.mem.read_u32(l.cbuf0 + 0x48)?);
    if v > XENT_R_MAX_V {
        return Err(bad("SIM: xent_r3: randul are peste 16 384 de valori"));
    }
    xent_o16_on_cpu(l)
}

/// C-160 point 4, program 4 (`dx` half): what `tools/nak/out/ln_back.sm86.sass` needs — 64 bytes of shared memory
/// (the 8 warp results of both sums) and one barrier.
pub const LN_BACK_NEEDS: Needs = Needs {
    shared_bytes: 64,
    barriers: 1,
};

/// The CPU stand-in for C-160 point 4's LayerNorm-backward program (`ln_back.sm86.sass`): one block of 256 per row
/// (grid x = rows); cbuf0 x/dy/γ/μ/rstd/dx at 0x28/0x30/0x38/0x40/0x48/0x50, c at 0x58, 1/c at 0x5c (NAK dump). Each
/// row is `gpu_compute::layer::ln_back_gpu256` (the program's order; only add / mul / fma).
pub fn ln_back_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: ln_back cere blocuri de 256x1x1, grila = randuri"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, dy, gm, mu, rs, dx) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
    );
    let c = l.mem.read_u32(l.cbuf0 + 0x58)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x5c)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    for row in 0..l.grid[0] as usize {
        let off = 4 * (row * c) as u64;
        let xr = l.mem.read_f32s(x + off, c)?;
        let dyr = l.mem.read_f32s(dy + off, c)?;
        let m = f32::from_bits(l.mem.read_u32(mu + 4 * row as u64)?);
        let s = f32::from_bits(l.mem.read_u32(rs + 4 * row as u64)?);
        let out = gpu_compute::layer::ln_back_gpu256(&xr, &dyr, &gamma, m, s, inv_c);
        l.mem.write_f32s(dx + off, &out);
    }
    Ok(())
}

/// Order 20:11 step 3: what `tools/nak/out/ln_back_res.sm86.sass` needs — the same as [`LN_BACK_NEEDS`].
pub const LN_BACK_RES_NEEDS: Needs = LN_BACK_NEEDS;

/// The CPU stand-in for `ln_back_res.sm86.sass` (order 20:11 step 3, `docs/C-160_P7_LIPIRE_INAPOI.md`): as
/// [`ln_back_on_cpu`], with `dres` at 0x58, c at 0x60, 1/c at 0x64 (NAK dump); each row is
/// `gpu_compute::layer::ln_back_res_gpu256`. All the rows' `dres` are read before any row is written: a launch whose
/// `dx` overlaps `dres` is refused (the board's threads would race), as is one where `dx` overlaps `dy`.
pub fn ln_back_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    ln_back_res_rows(l, gpu_compute::layer::ln_back_res_gpu256)
}

/// [`ln_back_res_on_cpu`] with `gpu_compute::layer::ln_back_res_contracted_gpu256` (the last multiplication and the
/// residual addition as one FFMA): what the program would do without `add_exact`. Not a model of our program —
/// T200 registers it to show the bit-for-bit comparison catches that contraction.
pub fn ln_back_res_contracted_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    ln_back_res_rows(l, gpu_compute::layer::ln_back_res_contracted_gpu256)
}

type LnBackResRow = fn(&[f32], &[f32], &[f32], f32, f32, f32, &[f32]) -> Vec<f32>;

fn ln_back_res_rows(l: &mut Launch<'_>, row_fn: LnBackResRow) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: ln_back_res cere blocuri de 256x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, dy, gm, mu, rs, dx, dres) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
        r(l, 0x58)?,
    );
    let c = l.mem.read_u32(l.cbuf0 + 0x60)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x64)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = l.grid[0] as usize;
    let bytes = 4 * (rows * c) as u64;
    let overlap = |a: u64, b: u64| a < b + bytes && b < a + bytes;
    if overlap(dx, dres) || overlap(dx, dy) {
        return Err(bad("SIM: ln_back_res: dx se suprapune cu dres sau dy"));
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    for row in 0..rows {
        let off = 4 * (row * c) as u64;
        let xr = l.mem.read_f32s(x + off, c)?;
        let dyr = l.mem.read_f32s(dy + off, c)?;
        let dr = l.mem.read_f32s(dres + off, c)?;
        let m = f32::from_bits(l.mem.read_u32(mu + 4 * row as u64)?);
        let s = f32::from_bits(l.mem.read_u32(rs + 4 * row as u64)?);
        let out = row_fn(&xr, &dyr, &gamma, m, s, inv_c, &dr);
        l.mem.write_f32s(dx + off, &out);
    }
    Ok(())
}

/// C-169 §67: what `tools/nak/out/ln_back_res_cs.sm86.sass` needs — the same as [`LN_BACK_NEEDS`] (the 16 warp sums;
/// one barrier id, used twice per row).
pub const LN_BACK_RES_CS_NEEDS: Needs = LN_BACK_NEEDS;

/// The CPU stand-in for `ln_back_res_cs.sm86.sass` (C-169 §67, `docs/C-169_PAS_8BITI_PLAN.md`): `ln_back_res` walking
/// a chunk of rows per block, with the LayerNorm column sums made on the way. cbuf0 as [`ln_back_res_on_cpu`]
/// (x/dy/γ/μ/rstd/dx/dres at 0x28..0x58, c at 0x60, 1/c at 0x64) plus p0 / p1 at 0x68 / 0x70, rows at 0x78, chunk at
/// 0x7c; grid x = number of chunks. Block g: rows g·chunk .. min((g+1)·chunk, rows) - 1; each row is
/// `gpu_compute::layer::ln_back_res_gpu256` (dx), and p0[g, ·] / p1[g, ·] are `colsum_part_gpu` (LayerNorm, the same
/// chunk) over those rows — the operations the program makes (NAK listing: one FFMA and one FADD per element, in row
/// order). Refused like the program's launcher: c > 768, chunk 0, dx overlapping dres / dy / p0 / p1. All rows' inputs
/// are read before any output is written.
pub fn ln_back_res_cs_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: ln_back_res_cs cere blocuri de 256x1x1, grila = bucati",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, dy, gm, mu, rs, dx, dres, p0, p1) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
        r(l, 0x58)?,
        r(l, 0x68)?,
        r(l, 0x70)?,
    );
    let c = l.mem.read_u32(l.cbuf0 + 0x60)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x64)?);
    let rows = l.mem.read_u32(l.cbuf0 + 0x78)? as usize;
    let chunk = l.mem.read_u32(l.cbuf0 + 0x7c)? as usize;
    if c == 0 || c > 768 {
        return Ok(()); // the program returns at once
    }
    if chunk == 0 {
        return Err(bad("SIM: ln_back_res_cs cu bucata 0, nemodelat"));
    }
    let groups = l.grid[0] as usize;
    let bytes = 4 * (rows * c) as u64;
    let pbytes = 4 * (groups * c) as u64;
    let overlap = |a: u64, la: u64, b: u64, lb: u64| a < b + lb && b < a + la;
    if overlap(dx, bytes, dres, bytes)
        || overlap(dx, bytes, dy, bytes)
        || overlap(dx, bytes, p0, pbytes)
        || overlap(dx, bytes, p1, pbytes)
        || overlap(p0, pbytes, p1, pbytes)
    {
        return Err(bad(
            "SIM: ln_back_res_cs: dx / p0 / p1 se suprapun cu intrari sau intre ele",
        ));
    }
    let done = rows.min(groups * chunk);
    let gamma = l.mem.read_f32s(gm, c)?;
    let xv = l.mem.read_f32s(x, done * c)?;
    let dyv = l.mem.read_f32s(dy, done * c)?;
    let drv = l.mem.read_f32s(dres, done * c)?;
    let mv = l.mem.read_f32s(mu, done)?;
    let rv = l.mem.read_f32s(rs, done)?;
    let st = gpu_compute::layer::LnStats {
        x: &xv,
        mean: &mv,
        rstd: &rv,
    };
    let (a, b) = gpu_compute::layer::colsum_part_gpu(&dyv, done, c, Some(st), chunk);
    let mut outs = alloc::vec::Vec::with_capacity(done);
    for row in 0..done {
        let o = row * c;
        outs.push(gpu_compute::layer::ln_back_res_gpu256(
            &xv[o..o + c],
            &dyv[o..o + c],
            &gamma,
            mv[row],
            rv[row],
            inv_c,
            &drv[o..o + c],
        ));
    }
    for (row, out) in outs.iter().enumerate() {
        l.mem.write_f32s(dx + 4 * (row * c) as u64, out);
    }
    let real = done.div_ceil(chunk);
    let zeros = alloc::vec![0.0f32; c];
    for g in 0..groups {
        let off = 4 * (g * c) as u64;
        if g < real {
            l.mem.write_f32s(p0 + off, &a[g * c..(g + 1) * c]);
            l.mem.write_f32s(p1 + off, &b[g * c..(g + 1) * c]);
        } else {
            l.mem.write_f32s(p0 + off, &zeros);
            l.mem.write_f32s(p1 + off, &zeros);
        }
    }
    Ok(())
}

/// C-160 point 4, program 3: what `tools/nak/out/ln_fwd.sm86.sass` needs — 32 bytes of shared memory (the 8 warp
/// results, reused by both sums) and one barrier.
pub const LN_FWD_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};

/// The CPU stand-in for C-160 point 4's training LayerNorm-forward program (`ln_fwd.sm86.sass`): one block of 256
/// per row (grid x = rows); cbuf0 x/γ/β/y/μ/rstd at 0x28/0x30/0x38/0x40/0x48/0x50, c at 0x58, 1/c at 0x5c, ε at 0x60
/// (NAK dump). Each row is `gpu_compute::layer::ln_fwd_gpu256` (the program's order; `MUFU.RSQ` modelled correctly
/// rounded); y of the row, then μ and rstd of the row.
pub fn ln_fwd_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: ln_fwd cere blocuri de 256x1x1, grila = randuri"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, gm, bt, y, mu, rs) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
    );
    let c = l.mem.read_u32(l.cbuf0 + 0x58)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x5c)?);
    let eps = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x60)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    let beta = l.mem.read_f32s(bt, c)?;
    for row in 0..l.grid[0] as usize {
        let off = 4 * (row * c) as u64;
        let xr = l.mem.read_f32s(x + off, c)?;
        let (out, m, s) = gpu_compute::layer::ln_fwd_gpu256(&xr, &gamma, &beta, inv_c, eps);
        l.mem.write_f32s(y + off, &out);
        l.mem.write_u32(mu + 4 * row as u64, m.to_bits());
        l.mem.write_u32(rs + 4 * row as u64, s.to_bits());
    }
    Ok(())
}

/// C-169 S3c: what `tools/nak/out2/ln_fwd_q8.sm86.sass` needs — `int qv[1024]` + the 8 warp results, one barrier.
pub const LN_FWD_Q8_NEEDS: Needs = Needs {
    shared_bytes: 4096 + 32,
    barriers: 1,
};

fn ranges_overlap(a: u64, la: u64, b: u64, lb: u64) -> bool {
    a < b.saturating_add(lb) && b < a.saturating_add(la)
}

/// The CPU stand-in for C-169 S3c's `ln_fwd_q8.sm86.sass` (`tools/nak/ln_fwd.comp` with `-DQ8`): one block of 256 per
/// row; cbuf0 + 0x700: x/γ/β/y/μ/rstd/q/s at 0x700 … 0x738, c at 0x740, 1/c at 0x744, ε at 0x748 (NAK dump). Every row
/// is [`ln_fwd_on_cpu`]'s (`gpu_compute::layer::ln_fwd_gpu256`), then its y is rounded as [`q8_rows_on_cpu`] does it
/// (`gpu_compute::q8_step::quantize_rows_gpu_order`, reciprocal correctly rounded). c % 4, c ≤ 1024, every address at
/// 4 bytes, q / s apart from each other and from the other buffers; otherwise REFUSED before anything is written.
pub fn ln_fwd_q8_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: ln_fwd_q8 cere blocuri de 256x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let mut va = [0u64; 8];
    for (i, v) in va.iter_mut().enumerate() {
        *v = l.mem.read_u64(base + 8 * i as u64)?;
    }
    let [x, gm, bt, y, mu, rs, q, s] = va;
    let c = l.mem.read_u32(base + 0x40)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(base + 0x44)?);
    let eps = f32::from_bits(l.mem.read_u32(base + 0x48)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = l.grid[0] as usize;
    let (r64, c64) = (rows as u64, c as u64);
    let others = [
        (x, 4 * r64 * c64),
        (gm, 4 * c64),
        (bt, 4 * c64),
        (y, 4 * r64 * c64),
        (mu, 4 * r64),
        (rs, 4 * r64),
    ];
    let (qr, sr) = ((q, r64 * c64), (s, 4 * r64));
    if rows == 0
        || !c.is_multiple_of(4)
        || c > 1024
        || va.iter().any(|a| *a == 0 || !a.is_multiple_of(4))
        || ranges_overlap(qr.0, qr.1, sr.0, sr.1)
        || others
            .iter()
            .any(|o| ranges_overlap(qr.0, qr.1, o.0, o.1) || ranges_overlap(sr.0, sr.1, o.0, o.1))
    {
        return Err(bad(
            "SIM: ln_fwd_q8: c > 1024 / nemultiplu de 4, adrese nealiniate sau suprapuse",
        ));
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    let beta = l.mem.read_f32s(bt, c)?;
    let mut ys = Vec::with_capacity(rows * c);
    let mut stats = Vec::with_capacity(rows);
    for row in 0..rows {
        let xr = l.mem.read_f32s(x + 4 * (row * c) as u64, c)?;
        let (out, m, sd) = gpu_compute::layer::ln_fwd_gpu256(&xr, &gamma, &beta, inv_c, eps);
        ys.extend_from_slice(&out);
        stats.push((m, sd));
    }
    let r = gpu_compute::q8_step::quantize_rows_gpu_order(&ys, rows, c, 0)?;
    l.mem.write_f32s(y, &ys);
    for (row, (m, sd)) in stats.iter().enumerate() {
        l.mem.write_u32(mu + 4 * row as u64, m.to_bits());
        l.mem.write_u32(rs + 4 * row as u64, sd.to_bits());
    }
    let qb: Vec<u8> = r.q.iter().map(|v| *v as u8).collect();
    l.mem.write(q, &qb);
    q8_write_f32s(l, s, &r.s);
    Ok(())
}

/// C-168 v10 F3a: what `tools/nak/out2/ln_fwd_h16.sm86.sass` needs — the 8 warp results, one barrier (as `ln_fwd`).
pub const LN_FWD_H16_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};

/// The CPU stand-in for C-168 v10 F3a's `ln_fwd_h16.sm86.sass` (`tools/nak/ln_fwd.comp` with `-DH16`): one block of 256
/// per row; cbuf0 + 0x700: x/γ/β/y/μ/rstd/yh at 0x700 … 0x730, c at 0x738, 1/c at 0x73c, ε at 0x740 (NAK dump). Every
/// row is [`ln_fwd_on_cpu`]'s (`gpu_compute::layer::ln_fwd_gpu256`); in addition yh = y converted to binary16 to
/// nearest, ties to even (`gpu_compute::mma::f32_to_f16`, the conversion `mm_tc` / v9 apply to their operands).
/// x…rstd at 4 bytes, yh at 2, yh apart from every other buffer; otherwise REFUSED before anything is written.
pub fn ln_fwd_h16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: ln_fwd_h16 cere blocuri de 256x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let mut va = [0u64; 7];
    for (i, v) in va.iter_mut().enumerate() {
        *v = l.mem.read_u64(base + 8 * i as u64)?;
    }
    let [x, gm, bt, y, mu, rs, yh] = va;
    let c = l.mem.read_u32(base + 0x38)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(base + 0x3c)?);
    let eps = f32::from_bits(l.mem.read_u32(base + 0x40)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = l.grid[0] as usize;
    let (r64, c64) = (rows as u64, c as u64);
    let others = [
        (x, 4 * r64 * c64),
        (gm, 4 * c64),
        (bt, 4 * c64),
        (y, 4 * r64 * c64),
        (mu, 4 * r64),
        (rs, 4 * r64),
    ];
    let hr = (yh, 2 * r64 * c64);
    if rows == 0
        || others.iter().any(|o| o.0 == 0 || !o.0.is_multiple_of(4))
        || yh == 0
        || !yh.is_multiple_of(2)
        || others.iter().any(|o| ranges_overlap(hr.0, hr.1, o.0, o.1))
    {
        return Err(bad(
            "SIM: ln_fwd_h16: adrese lipsa, nealiniate sau copia peste alt buffer",
        ));
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    let beta = l.mem.read_f32s(bt, c)?;
    let mut ys = Vec::with_capacity(rows * c);
    let mut stats = Vec::with_capacity(rows);
    for row in 0..rows {
        let xr = l.mem.read_f32s(x + 4 * (row * c) as u64, c)?;
        let (out, m, sd) = gpu_compute::layer::ln_fwd_gpu256(&xr, &gamma, &beta, inv_c, eps);
        ys.extend_from_slice(&out);
        stats.push((m, sd));
    }
    l.mem.write_f32s(y, &ys);
    for (row, (m, sd)) in stats.iter().enumerate() {
        l.mem.write_u32(mu + 4 * row as u64, m.to_bits());
        l.mem.write_u32(rs + 4 * row as u64, sd.to_bits());
    }
    let hb: Vec<u8> = ys
        .iter()
        .flat_map(|v| gpu_compute::mma::f32_to_f16(*v).to_le_bytes())
        .collect();
    l.mem.write(yh, &hb);
    Ok(())
}

/// C-168 v10 F3a: what `tools/nak/out2/f16_copy.sm86.sass` needs — nothing (no shared memory, no barrier).
pub const F16_COPY_NEEDS: Needs = Needs {
    shared_bytes: 0,
    barriers: 0,
};

/// The CPU stand-in for C-168 v10 F3a's `f16_copy.sm86.sass` (`tools/nak/f16_copy.comp`): blocks of 256, thread i < n8
/// converts the 8 numbers `src[8i .. 8i+8]` to binary16 (to nearest, ties to even, `gpu_compute::mma::f32_to_f16`) and
/// writes them at `dst + 16·i`; cbuf0 + 0x700: src 0x700, dst 0x708, n8 0x710 (NAK dump). Only the threads the grid
/// launches run (min(n8, 256·grid x) groups), as on the board. src and dst at 16 bytes and apart; otherwise REFUSED
/// before anything is written.
pub fn f16_copy_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: f16_copy cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let src = l.mem.read_u64(base)?;
    let dst = l.mem.read_u64(base + 8)?;
    let n8 = l.mem.read_u32(base + 0x10)? as u64;
    let groups = n8.min(256 * u64::from(l.grid[0]));
    if groups == 0 {
        return Ok(()); // every thread returns
    }
    if src == 0
        || dst == 0
        || !src.is_multiple_of(16)
        || !dst.is_multiple_of(16)
        || ranges_overlap(src, 32 * groups, dst, 16 * groups)
    {
        return Err(bad(
            "SIM: f16_copy: adrese lipsa, nealiniate la 16 sau suprapuse",
        ));
    }
    let v = l.mem.read_f32s(src, 8 * groups as usize)?;
    let hb: Vec<u8> = v
        .iter()
        .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
        .collect();
    l.mem.write(dst, &hb);
    Ok(())
}

/// The CPU stand-in for C-160 point 4's training GELU program (`gelu_tr.sm86.sass`, program 5): blocks of 256, one
/// element per thread (grid x = ⌈n/256⌉); cbuf0 u/g/y at 0x28/0x30/0x38, n at 0x40, the mode at 0x44 (0 = forward,
/// anything else = backward, as the program's `isetp.eq`) (NAK dump). Each element is
/// `gpu_compute::layer::gelu_tr_gpu` (the program's order; `MUFU.RCP` / `MUFU.EX2` modelled correctly rounded);
/// threads with i ≥ n write nothing; g is read only in the backward mode.
pub fn gelu_tr_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: gelu_tr cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (u, g, y) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?);
    let n = (l.mem.read_u32(l.cbuf0 + 0x40)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let back = l.mem.read_u32(l.cbuf0 + 0x44)? != 0;
    if n == 0 {
        return Ok(());
    }
    let us = l.mem.read_f32s(u, n)?;
    let out: Vec<f32> = if back {
        let gs = l.mem.read_f32s(g, n)?;
        us.iter()
            .zip(&gs)
            .map(|(&ui, &gi)| gpu_compute::layer::gelu_tr_gpu(ui, Some(gi)))
            .collect()
    } else {
        us.iter()
            .map(|&ui| gpu_compute::layer::gelu_tr_gpu(ui, None))
            .collect()
    };
    l.mem.write_f32s(y, &out);
    Ok(())
}

/// The CPU stand-in for C-160 point 4's attention backward (`attn_back.sm86.sass`, program 6): blocks of 32; cbuf0
/// qkv/p/dout/ds/dqkv at 0x28/0x30/0x38/0x40/0x48, T at 0x50, C at 0x54, H at 0x58, d at 0x5c, the mode at 0x60
/// (0 = rows, anything else = columns, as the program's `isetp`), the scale at 0x64 (NAK dump). The batch is the
/// grid's z (the program never reads it). Mode 0, grid [⌈T/32⌉, ≤ H, ≤ B]: every row (b, h, i < min(T, 32·x)) of dS
/// is `gpu_compute::layer::attn_back_row_gpu`; mode 1, grid [≤ H, ≤ T, ≤ B]: every element is `attn_back_col_gpu`.
/// A grid past H / T / B (the program does not guard those) or a d ≠ C / H is refused as not modelled.
pub fn attn_back_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_blocks(l, 32)
}

/// The CPU stand-in for C-160 point 7's `attn_back128.sm86.sass` (`docs/C-160_P7_FIR_LIMITAT.md`): the program of
/// [`attn_back_on_cpu`] with blocks of 128 — the same code per thread, so every element is the same
/// `attn_back_row_gpu` / `attn_back_col_gpu`. Mode 0, grid [⌈T/128⌉, ≤ H, ≤ B]: rows i < min(T, 128·x). Mode 1,
/// grid [≤ ⌈H/4⌉, ≤ T, ≤ B]: warp w of block x takes head 4x + w; heads ≥ H leave (the program guards them), so the
/// heads written are h < min(H, 4·x).
pub fn attn_back128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_blocks(l, 128)
}

fn attn_back_blocks(l: &mut Launch<'_>, block: u32) -> GpuResult<()> {
    use gpu_compute::layer::{AttnShape, attn_back_col_gpu, attn_back_row_gpu};
    if l.block != [block, 1, 1] {
        return Err(bad(if block == 32 {
            "SIM: attn_back cere blocuri de 32x1x1"
        } else {
            "SIM: attn_back128 cere blocuri de 128x1x1"
        }));
    }
    let warps = (block / 32) as usize;
    let rows_per_block = block as usize;
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    let (qkv, p, dout, ds, dqkv) = (
        r64(l, 0x28)?,
        r64(l, 0x30)?,
        r64(l, 0x38)?,
        r64(l, 0x40)?,
        r64(l, 0x48)?,
    );
    let (t, c, heads, d) = (
        r32(l, 0x50)? as usize,
        r32(l, 0x54)? as usize,
        r32(l, 0x58)? as usize,
        r32(l, 0x5c)? as usize,
    );
    let cols = r32(l, 0x60)? != 0;
    let scale = f32::from_bits(r32(l, 0x64)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad("SIM: attn_back: d != C/H sau forma goala, nemodelat"));
    }
    let (h_n, b_n) = if cols {
        (heads.min(warps * gx), gz)
    } else {
        (gy, gz)
    };
    let h_grid_bad = if cols {
        gx > heads.div_ceil(warps)
    } else {
        gy > heads
    };
    if h_grid_bad || (cols && gy > t) || (!cols && gx > t.div_ceil(rows_per_block)) {
        return Err(bad("SIM: attn_back: grila trece de H / T, nemodelata"));
    }
    if b_n == 0 || h_n == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: b_n,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    if !cols {
        let rows = t.min(rows_per_block * gx);
        for b in 0..b_n {
            for h in 0..h_n {
                for i in 0..rows {
                    let row = attn_back_row_gpu(&s, &qkv_v, &p_v, &dout_v, scale, b, h, i);
                    let at = (((b * heads + h) * t + i) * t) as u64;
                    l.mem.write_f32s(ds + 4 * at, &row);
                }
            }
        }
    } else {
        let ds_v = l.mem.read_f32s(ds, np)?;
        for b in 0..b_n {
            for h in 0..h_n {
                for tp in 0..gy {
                    let r = b * t + tp;
                    for e in 0..d {
                        let (q, k, v) =
                            attn_back_col_gpu(&s, &qkv_v, &p_v, &dout_v, &ds_v, b, h, tp, e);
                        let col = h * d + e;
                        for (part, x) in [q, k, v].into_iter().enumerate() {
                            let at = (r * 3 * c + part * c + col) as u64;
                            l.mem.write_f32s(dqkv + 4 * at, &[x]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 7's `attn_back_tile.sm86.sass` (`docs/C-160_P7_ATENTIA_INAPOI_PE_PLACI.md`): mode 1
/// (columns) of the attention backward on 64-position tiles, blocks of 256; the cbuf0 of `attn_back` (qkv/p/dout/ds/dqkv
/// at 0x28/0x30/0x38/0x40/0x48, T 0x50, C 0x54, H 0x58, d 0x5c, mode 0x60). A mode other than 1 makes the program exit
/// at once: nothing is written. Grid [⌈T/64⌉, ≤ H, ≤ B]: every element (b, h, position tp < min(T, 64·x), e) of dQ |
/// dK | dV is `gpu_compute::layer::attn_back_col_gpu` (the program sums the very same chains). d > 64 (the shared
/// tiles), a grid past H or past ⌈T/64⌉, or d ≠ C / H are refused as not modelled.
pub fn attn_back_tile_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape, attn_back_col_gpu};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_back_tile cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    if r32(l, 0x60)? != 1 {
        return Ok(());
    }
    let (qkv, p, dout, ds, dqkv) = (
        r64(l, 0x28)?,
        r64(l, 0x30)?,
        r64(l, 0x38)?,
        r64(l, 0x40)?,
        r64(l, 0x48)?,
    );
    let (t, c, heads, d) = (
        r32(l, 0x50)? as usize,
        r32(l, 0x54)? as usize,
        r32(l, 0x58)? as usize,
        r32(l, 0x5c)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad(
            "SIM: attn_back_tile: d != C/H sau forma goala, nemodelat",
        ));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_back_tile: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad("SIM: attn_back_tile: grila trece de H / T, nemodelata"));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let ds_v = l.mem.read_f32s(ds, np)?;
    let positions = t.min(64 * gx);
    for b in 0..gz {
        for h in 0..gy {
            for tp in 0..positions {
                let r = b * t + tp;
                for e in 0..d {
                    let (q, k, v) =
                        attn_back_col_gpu(&s, &qkv_v, &p_v, &dout_v, &ds_v, b, h, tp, e);
                    let col = h * d + e;
                    for (part, x) in [q, k, v].into_iter().enumerate() {
                        let at = (r * 3 * c + part * c + col) as u64;
                        l.mem.write_f32s(dqkv + 4 * at, &[x]);
                    }
                }
            }
        }
    }
    Ok(())
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5): what `tools/nak/out2/attn_back_tile_tc.sm86.sass` needs —
/// two f16 tiles 64 × 64 and the f32 result tile 64 × 64 (32 768 bytes, the dump's `Shared size`) and one barrier.
pub const ATTN_BACK_TILE_TC_NEEDS: Needs = Needs {
    shared_bytes: 2 * 64 * 64 * 2 + 64 * 64 * 4,
    barriers: 1,
};

/// Where NVK 26.3.1 puts the push constants of the second-tool programs in cbuf 0 (`attn_back_tile_tc` dump:
/// `c[0x0][+0x700]` … `c[0x0][+0x738]`).
const ATTN_TC_PUSH_BASE: u64 = 0x700;

/// C-157 (session 244): the CPU stand-in for `tools/nak/out2/attn_back_tile_tc.sm86.sass` — mode 1 of the attention
/// backward (dQ = dS·K, dK = dSᵀ·Q, dV = Pᵀ·dO) on the tensor cores, blocks of 256. **cbuf0 is NOT `attn_back`'s:**
/// the second NAK tool (Mesa 26.3.1) reads the arguments at 0x700 — qkv/p/dout/ds/dqkv at 0x700/0x708/0x710/0x718/0x720,
/// T 0x728, C 0x72c, H 0x730, d 0x734, mode 0x738 (the dump). A mode other than 1 makes the program exit at once:
/// nothing is written. Grid [⌈T/64⌉, ≤ H, ≤ B]: every element (b, h, position < min(T, 64·x), e) of dQ | dK | dV is
/// `gpu_compute::attn_tc::model` — the inputs rounded to binary16, the tensor-core adder fitted on os-335 (a
/// HYPOTHESIS, not a fact). d > 64, a grid past H or past ⌈T/64⌉, d ≠ C / H, or an input the program would read that is
/// not a finite binary16 (on the board it would become ±inf / NaN) are refused (no write) instead of guessed.
pub fn attn_back_tile_tc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile_tc_core(l, false)
}

/// [`attn_back_tile_tc_on_cpu`]'s body; `h16` = dS read as the f16 half rows of `attn_back_tile0_tc_h16`
/// ([`ds_half_rows_to_f32`]) instead of f32.
fn attn_back_tile_tc_core(l: &mut Launch<'_>, h16: bool) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_back_tile_tc cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    if r32(l, 0x38)? != 1 {
        return Ok(());
    }
    let (qkv, p, dout, ds, dqkv) = (
        r64(l, 0x00)?,
        r64(l, 0x08)?,
        r64(l, 0x10)?,
        r64(l, 0x18)?,
        r64(l, 0x20)?,
    );
    let (t, c, heads, d) = (
        r32(l, 0x28)? as usize,
        r32(l, 0x2c)? as usize,
        r32(l, 0x30)? as usize,
        r32(l, 0x34)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad(
            "SIM: attn_back_tile_tc: d != C/H sau forma goala, nemodelat",
        ));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_back_tile_tc: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad(
            "SIM: attn_back_tile_tc: grila trece de H / T, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile_tc: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let ds_v = if h16 {
        ds_half_rows_to_f32(l, ds, &s)?
    } else {
        l.mem.read_f32s(ds, np)?
    };
    let out = gpu_compute::attn_tc::model(&s, &qkv_v, &p_v, &dout_v, &ds_v).ok_or_else(|| {
        bad("SIM: attn_back_tile_tc: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
    })?;
    let positions = t.min(64 * gx);
    for b in 0..gz {
        for tp in 0..positions {
            let r = b * t + tp;
            for part in 0..3 {
                for h in 0..gy {
                    let at = r * 3 * c + part * c + h * d;
                    l.mem.write_f32s(dqkv + 4 * at as u64, &out[at..at + d]);
                }
            }
        }
    }
    Ok(())
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §6): what `tools/nak/out2/attn_back_tile_tc16.sm86.sass` needs —
/// one array of 4 096 words (16 384 bytes) and one barrier.
pub const ATTN_BACK_TILE_TC16_NEEDS: Needs = Needs {
    shared_bytes: 64 * 64 * 4,
    barriers: 1,
};

/// C-157 (session 244): the CPU stand-in for `tools/nak/out2/attn_back_tile_tc16.sm86.sass` — the same arithmetic as
/// `attn_back_tile_tc` in 16 KiB of shared memory (only where the tiles live changes), so the stand-in is
/// [`attn_back_tile_tc_on_cpu`]: the same cbuf (arguments at 0x700), the same `gpu_compute::attn_tc::model` — a
/// HYPOTHESIS. That the board gives the same words for both programs is what the board test checks.
pub fn attn_back_tile_tc16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile_tc_on_cpu(l)
}

/// C-157 (session 248, `docs/C-157_ATTN_BACK_TC16_V4.md`): what `tools/nak/out2/attn_back_tile_tc16_v4.sm86.sass`
/// needs — exactly `attn_back_tile_tc16`'s 16 KiB and one barrier (the 128-bit loads read ahead land in registers).
pub const ATTN_BACK_TILE_TC16_V4_NEEDS: Needs = ATTN_BACK_TILE_TC16_NEEDS;

/// C-157 (session 248): the CPU stand-in for `tools/nak/out2/attn_back_tile_tc16_v4.sm86.sass` — `attn_back_tile_tc16`
/// with 128-bit global loads and the next tile read ahead. Valid only for aligned shapes: T and d multiples of 4 and
/// qkv / p / dout / dS at multiples of 16 bytes (read from cbuf0 at 0x700, as the board would see them); anything else
/// would be a misaligned 128-bit load on the board, so the model REFUSES it (no write) instead of guessing. For
/// aligned shapes the values put in shared memory are tc16's (T258), so the stand-in is [`attn_back_tile_tc_on_cpu`]
/// (a mode other than 1 still exits at once, before any load).
pub fn attn_back_tile_tc16_v4_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? == 1 {
        let mut aligned = true;
        for o in [0x00, 0x08, 0x10, 0x18] {
            aligned &= l.mem.read_u64(base + o)?.is_multiple_of(16);
        }
        let t = l.mem.read_u32(base + 0x28)?;
        let d = l.mem.read_u32(base + 0x34)?;
        if !aligned || !t.is_multiple_of(4) || !d.is_multiple_of(4) {
            return Err(bad(
                "SIM: attn_back_tile_tc16_v4: forma nealiniata (T, d multiplu de 4, adrese multiplu de 16)",
            ));
        }
    }
    attn_back_tile_tc_on_cpu(l)
}

/// C-157 (session 248): what `tools/nak/out2/attn_back_tile_tc16_v4pf.sm86.sass` needs — tc16's 16 KiB, one barrier.
pub const ATTN_BACK_TILE_TC16_V4PF_NEEDS: Needs = ATTN_BACK_TILE_TC16_NEEDS;

/// C-157 (session 248): the CPU stand-in for `tools/nak/out2/attn_back_tile_tc16_v4pf.sm86.sass` —
/// `attn_back_tile_tc16_v4` with the next tile read ahead of the products: the same loads (only issued earlier), the
/// same alignment rule and refusals, the same values, so the stand-in is [`attn_back_tile_tc16_v4_on_cpu`].
pub fn attn_back_tile_tc16_v4pf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile_tc16_v4_on_cpu(l)
}

/// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): what `tools/nak/out2/attn_back_tile0_tc.sm86.sass` needs —
/// the dump's `Shared size: 33792` (the f16 dO / V tiles, then the f32 dP tile 64 × 68; os-467: rows of 65 = 33 024 B
/// stopped the board, `docs/C-157_OS467_ATTN0_TC_BLOCAJ.md`) and one barrier.
pub const ATTN_BACK_TILE0_TC_NEEDS: Needs = Needs {
    shared_bytes: 33_792,
    barriers: 1,
};

/// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): the CPU stand-in for
/// `tools/nak/out2/attn_back_tile0_tc.sm86.sass` — mode 0 of the attention backward (dP = dO·Vᵀ on the tensor cores,
/// dot and dS in F32), blocks of 256. **cbuf0 is NOT `attn_back`'s:** the arguments sit at 0x700 (qkv / p / dout / ds at
/// 0x700 / 0x708 / 0x710 / 0x718, T 0x728, C 0x72c, H 0x730, d 0x734, mode 0x738, scale 0x73c; the dump). A mode
/// other than 0 makes the program exit at once: nothing is written. Grid [⌈T/64⌉, ≤ H, ≤ B]: every row
/// (b, h, i < min(T, 64·x)) of dS is `gpu_compute::attn_tc::back0_model` — dO and V rounded to binary16, the
/// tensor-core adder fitted on os-335 (a HYPOTHESIS, not a fact). d > 64, a grid past H or past ⌈T/64⌉, d ≠ C / H, or a
/// dO / V value that is not a finite binary16 are refused (no write) instead of guessed.
pub fn attn_back_tile0_tc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile0_tc_body(l, false)
}

/// [`attn_back_tile0_tc_on_cpu`]'s checks and reads; `recompute` = `attn_back_tile0_tc_v6`'s order
/// ([`gpu_compute::attn_tc::back0_model_recompute`]) and only the words up to the end of the diagonal tile written.
fn attn_back_tile0_tc_body(l: &mut Launch<'_>, recompute: bool) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_back_tile0_tc cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    if r32(l, 0x38)? != 0 {
        return Ok(());
    }
    let (qkv, p, dout, ds) = (r64(l, 0x00)?, r64(l, 0x08)?, r64(l, 0x10)?, r64(l, 0x18)?);
    let (t, c, heads, d) = (
        r32(l, 0x28)? as usize,
        r32(l, 0x2c)? as usize,
        r32(l, 0x30)? as usize,
        r32(l, 0x34)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x3c)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad(
            "SIM: attn_back_tile0_tc: d != C/H sau forma goala, nemodelat",
        ));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_back_tile0_tc: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad(
            "SIM: attn_back_tile0_tc: grila trece de H / T, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile0_tc: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let out = if recompute {
        gpu_compute::attn_tc::back0_model_recompute(
            &s,
            &qkv_v,
            &p_v,
            &dout_v,
            scale,
            gpu_compute::mma::GA104_OS335,
        )
    } else {
        gpu_compute::attn_tc::back0_model(&s, &qkv_v, &p_v, &dout_v, scale)
    }
    .ok_or_else(|| {
        bad("SIM: attn_back_tile0_tc: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
    })?;
    let rows = t.min(64 * gx);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..rows {
                let at = ((b * heads + h) * t + i) * t;
                let n = if recompute {
                    (64 * (i / 64 + 1)).min(t)
                } else {
                    t
                };
                l.mem.write_f32s(ds + 4 * at as u64, &out[at..at + n]);
            }
        }
    }
    Ok(())
}

/// C-157 (session 251, `docs/C-157_ATTN_BACK0_TC_V4.md`): what `tools/nak/out2/attn_back_tile0_tc_v4.sm86.sass` needs —
/// exactly `attn_back_tile0_tc`'s 33 792 bytes and one barrier (the 128-bit loads land in registers).
pub const ATTN_BACK_TILE0_TC_V4_NEEDS: Needs = ATTN_BACK_TILE0_TC_NEEDS;

/// C-157 (session 251, `docs/C-157_ATTN_BACK0_TC_V4.md`): the CPU stand-in for
/// `tools/nak/out2/attn_back_tile0_tc_v4.sm86.sass` — `attn_back_tile0_tc` with 128-bit global loads and stores. Valid
/// only for aligned shapes: T and d multiples of 4 and qkv / p / dout / dS at multiples of 16 bytes (read from cbuf0 at
/// 0x700, as the board would see them); anything else would be a misaligned 128-bit access on the board, so the model
/// REFUSES it (no write) instead of guessing. For aligned shapes the values in shared memory and the final dS are
/// `attn_back_tile0_tc`'s (T261), so the stand-in is [`attn_back_tile0_tc_on_cpu`] (a mode other than 0 still exits at
/// once, before any load).
pub fn attn_back_tile0_tc_v4_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? == 0 {
        let mut aligned = true;
        for o in [0x00, 0x08, 0x10, 0x18] {
            aligned &= l.mem.read_u64(base + o)?.is_multiple_of(16);
        }
        let t = l.mem.read_u32(base + 0x28)?;
        let d = l.mem.read_u32(base + 0x34)?;
        if !aligned || !t.is_multiple_of(4) || !d.is_multiple_of(4) {
            return Err(bad(
                "SIM: attn_back_tile0_tc_v4: forma nealiniata (T, d multiplu de 4, adrese multiplu de 16)",
            ));
        }
    }
    attn_back_tile0_tc_on_cpu(l)
}

/// C-173 (2) step A1 (session 353, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`): what
/// `tools/nak/out2/attn_back_tile0_tc_v5.sm86.sass` needs — v4's 33 792 bytes and one barrier (only a store loop less).
pub const ATTN_BACK_TILE0_TC_V5_NEEDS: Needs = ATTN_BACK_TILE0_TC_V4_NEEDS;

/// C-173 (2) step A1 (session 353, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`): the CPU stand-in for
/// `tools/nak/out2/attn_back_tile0_tc_v5.sm86.sass` — `attn_back_tile0_tc_v4` without its last loop (the zeros of the
/// tiles right of the diagonal tile). The block `x` writes its rows `64·x ..` only at columns
/// `j < min(T, 64·(x + 1))`: the words of every tile `jt > x` are LEFT AS THEY WERE (whatever was there: the program
/// neither reads nor writes them). Everything else, including the refusals (unaligned shapes, no write), is
/// [`attn_back_tile0_tc_v4_on_cpu`]: the model keeps those words, runs v4's model and puts them back.
pub fn attn_back_tile0_tc_v5_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    // What v4's model would write past the diagonal tile: rows i < min(T, 64 gx) of every (b < gz, h < gy), columns
    // from 64 (i / 64 + 1) to T. Read before, written back after (only when v4's model accepted the launch).
    let mut kept: Vec<(u64, Vec<f32>)> = Vec::new();
    if l.mem.read_u32(base + 0x38)? == 0 {
        let ds = l.mem.read_u64(base + 0x18)?;
        let t = l.mem.read_u32(base + 0x28)? as usize;
        let heads = l.mem.read_u32(base + 0x30)? as usize;
        let [gx, gy, gz] = l.grid.map(|g| g as usize);
        if gy <= heads && gx <= t.div_ceil(64) {
            for b in 0..gz {
                for h in 0..gy {
                    for i in 0..t.min(64 * gx) {
                        let from = (64 * (i / 64 + 1)).min(t);
                        if from < t {
                            let at = (((b * heads + h) * t + i) * t + from) as u64;
                            let a = ds + 4 * at;
                            kept.push((a, l.mem.read_f32s(a, t - from)?));
                        }
                    }
                }
            }
        }
    }
    attn_back_tile0_tc_v4_on_cpu(l)?;
    for (a, v) in &kept {
        l.mem.write_f32s(*a, v);
    }
    Ok(())
}

/// C-173 (2) step A2 (session 354, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`): what
/// `tools/nak/out2/attn_back_tile0_tc_v6.sm86.sass` needs — v4's 33 792 bytes (the same `sm` and `cs`) and one barrier.
pub const ATTN_BACK_TILE0_TC_V6_NEEDS: Needs = ATTN_BACK_TILE0_TC_V4_NEEDS;

/// C-173 (2) step A2 (session 354, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`): the CPU stand-in for
/// `tools/nak/out2/attn_back_tile0_tc_v6.sm86.sass` — v5 with dP never written: pass 1 keeps only the dot chain, pass
/// 2 computes every dP tile again. Modelled in the PROGRAM'S order ([`gpu_compute::attn_tc::back0_model_recompute`]:
/// each tile computed twice, nothing kept between the passes), not through v4's model; it writes the rows of its
/// blocks only at `j < min(T, 64·(x + 1))` (as v5) and never reads dS. The same alignment rule and refusals (no write)
/// as [`attn_back_tile0_tc_v4_on_cpu`].
pub fn attn_back_tile0_tc_v6_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? == 0 {
        let mut aligned = true;
        for o in [0x00, 0x08, 0x10, 0x18] {
            aligned &= l.mem.read_u64(base + o)?.is_multiple_of(16);
        }
        let t = l.mem.read_u32(base + 0x28)?;
        let d = l.mem.read_u32(base + 0x34)?;
        if !aligned || !t.is_multiple_of(4) || !d.is_multiple_of(4) {
            return Err(bad(
                "SIM: attn_back_tile0_tc_v6: forma nealiniata (T, d multiplu de 4, adrese multiplu de 16)",
            ));
        }
    }
    attn_back_tile0_tc_body(l, true)
}

/// The CPU stand-in for C-160 point 7's `attn_back_tile0.sm86.sass` (`docs/C-160_P7_ATENTIA_INAPOI_MOD0_PE_PLACI.md`):
/// mode 0 (the rows of dS) of the attention backward on 64-row tiles, blocks of 256; the cbuf0 of `attn_back`
/// (qkv/p/dout/ds at 0x28/0x30/0x38/0x40, T 0x50, C 0x54, H 0x58, d 0x5c, mode 0x60, scale 0x64). A mode other than 0
/// makes the program exit at once: nothing is written. Grid [⌈T/64⌉, ≤ H, ≤ B]: every row (b, h, i < min(T, 64·x)) of
/// dS is `gpu_compute::layer::attn_back_row_gpu` (the program sums the very same chains). d > 64 (the shared tiles), a
/// grid past H or past ⌈T/64⌉, or d ≠ C / H are refused as not modelled.
pub fn attn_back_tile0_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape, attn_back_row_gpu};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_back_tile0 cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    if r32(l, 0x60)? != 0 {
        return Ok(());
    }
    let (qkv, p, dout, ds) = (r64(l, 0x28)?, r64(l, 0x30)?, r64(l, 0x38)?, r64(l, 0x40)?);
    let (t, c, heads, d) = (
        r32(l, 0x50)? as usize,
        r32(l, 0x54)? as usize,
        r32(l, 0x58)? as usize,
        r32(l, 0x5c)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x64)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad(
            "SIM: attn_back_tile0: d != C/H sau forma goala, nemodelat",
        ));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_back_tile0: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad(
            "SIM: attn_back_tile0: grila trece de H / T, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile0: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let rows = t.min(64 * gx);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..rows {
                let row = attn_back_row_gpu(&s, &qkv_v, &p_v, &dout_v, scale, b, h, i);
                let at = (((b * heads + h) * t + i) * t) as u64;
                l.mem.write_f32s(ds + 4 * at, &row);
            }
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 4's attention forward (`attn_fwd.sm86.sass`, program 6, forward half): blocks of
/// 32; cbuf0 qkv/p/att at 0x28/0x30/0x38, T at 0x40, C at 0x44, H at 0x48, d at 0x4c, the scale at 0x50 (NAK dump).
/// The batch is the grid's z (the program never reads it). Grid [⌈T/32⌉, ≤ H, ≤ B]: every row (b, h, i < min(T, 32·x))
/// is `gpu_compute::layer::attn_fwd_row_gpu` (row i of P, all T values, and the d values of att). A grid past H / B or
/// past ⌈T/32⌉ (the program does not guard those) or a d ≠ C / H is refused as not modelled.
pub fn attn_fwd_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_fwd_blocks(l, 32)
}

/// The CPU stand-in for C-160 point 7's `attn_p.sm86.sass` (`docs/C-160_P7_ATTN_P.md`): `attn_fwd` without P·V —
/// the same cbuf0 (att at 0x38 is read by nobody, nothing is written there), blocks of 32, grid [⌈T/32⌉, ≤ H, ≤ B];
/// every row (b, h, i < min(T, 32·x)) of P is `gpu_compute::layer::attn_p_row_gpu` (the P part of
/// `attn_fwd_row_gpu`, operation for operation).
pub fn attn_p_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_fwd_blocks_with(l, 32, false)
}

/// The CPU stand-in for C-160 point 7's `attn_fwd128.sm86.sass` (`docs/C-160_P7_FIR_LIMITAT.md`): the program of
/// [`attn_fwd_on_cpu`] with blocks of 128 — the same code per thread, so every row is the same `attn_fwd_row_gpu`.
/// Grid [⌈T/128⌉, ≤ H, ≤ B]: rows i < min(T, 128·x).
pub fn attn_fwd128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_fwd_blocks(l, 128)
}

/// The CPU stand-in for C-160 point 7's `attn_fwd_tile.sm86.sass` (`docs/C-160_P7_ATENTIA_PE_PLACI.md`): blocks of 256
/// threads, each owning 64 rows; the cbuf0 of `attn_fwd` (qkv/p/att at 0x28/0x30/0x38, T 0x40, C 0x44, H 0x48, d 0x4c,
/// scale 0x50). Grid [⌈T/64⌉, ≤ H, ≤ B]: every row (b, h, i < min(T, 64·x)) is
/// `gpu_compute::layer::attn_fwd_tile_row_gpu`. d > 64 (the shared tiles), a grid past H or past ⌈T/64⌉, or d ≠ C / H
/// are refused as not modelled.
pub fn attn_fwd_tile_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape, attn_fwd_tile_row_gpu};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_fwd_tile cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    let (qkv, p, att) = (r64(l, 0x28)?, r64(l, 0x30)?, r64(l, 0x38)?);
    let (t, c, heads, d) = (
        r32(l, 0x40)? as usize,
        r32(l, 0x44)? as usize,
        r32(l, 0x48)? as usize,
        r32(l, 0x4c)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x50)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad(
            "SIM: attn_fwd_tile: d != C/H sau forma goala, nemodelat",
        ));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_fwd_tile: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad("SIM: attn_fwd_tile: grila trece de H / T, nemodelata"));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, _, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_fwd_tile: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let rows = t.min(64 * gx);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..rows {
                let (row, a) = attn_fwd_tile_row_gpu(&s, &qkv_v, scale, b, h, i);
                let at = (((b * heads + h) * t + i) * t) as u64;
                l.mem.write_f32s(p + 4 * at, &row);
                let o = ((b * t + i) * c + h * d) as u64;
                l.mem.write_f32s(att + 4 * o, &a);
            }
        }
    }
    Ok(())
}

/// C-168 point 4, step 2 (`docs/C-168_ATTN_FWD_TC_PLAN.md` §8): what `tools/nak/out2/attn_fwd_tc.sm86.sass` needs —
/// the dump's `Shared size: 27648` (three areas of 64 rows × 144 B) and one barrier.
pub const ATTN_FWD_TC_NEEDS: Needs = Needs {
    shared_bytes: 27_648,
    barriers: 1,
};

/// C-168 point 4, step 2: the CPU stand-in for `tools/nak/out2/attn_fwd_tc.sm86.sass` — the causal attention forward
/// on the tensor cores (two passes, P written once), blocks of 256. **cbuf0 is NOT `attn_fwd_tile3`'s:** the
/// arguments sit at 0x700 (qkv / p / att at 0x700 / 0x708 / 0x710, T 0x718, C 0x71c, H 0x720, d 0x724, scale 0x728;
/// the dump). Grid in pairs [≤ ⌈T/64 / 2⌉, ≤ H, ≤ B]: block x does row tiles x and T/64 − 1 − x (one of them when they
/// coincide); every row tile is `gpu_compute::attn_fwd_tc::fwd_tile` (a HYPOTHESIS: the tensor-core adder fitted on
/// os-335, `MUFU` correctly rounded). Written: for each row tile rt, the P keys of tiles 0 … rt and the head's 64
/// columns of att; the tiles of P above the diagonal tile are NOT written (the program does not write them). Only the
/// aligned shapes the program takes (d = 64 = C / H, T a multiple of 64, qkv / p / att multiples of 16 bytes);
/// anything else, a grid past the pairs or past H, or a Q / K / V value that is not a finite binary16 is refused (no
/// write) instead of guessed.
pub fn attn_fwd_tc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::attn_fwd_tc::{TILE, fwd_tile};
    use gpu_compute::layer::AttnShape;
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_fwd_tc cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    let (qkv, p, att) = (r64(l, 0x00)?, r64(l, 0x08)?, r64(l, 0x10)?);
    let (t, c, heads, d) = (
        r32(l, 0x18)? as usize,
        r32(l, 0x1c)? as usize,
        r32(l, 0x20)? as usize,
        r32(l, 0x24)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x28)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if d != TILE || heads == 0 || c != TILE * heads || t == 0 || !t.is_multiple_of(TILE) {
        return Err(bad(
            "SIM: attn_fwd_tc: doar d = 64 = C/H si T multiplu de 64 (altfel attn_fwd_tile3)",
        ));
    }
    if [qkv, p, att]
        .iter()
        .any(|&a| a == 0 || !a.is_multiple_of(16))
    {
        return Err(bad(
            "SIM: attn_fwd_tc: adresa nealiniata la 16 octeti (citiri / scrieri de 128 de biti)",
        ));
    }
    let nt = t / TILE;
    if gy > heads || gx > nt.div_ceil(2) {
        return Err(bad(
            "SIM: attn_fwd_tc: grila trece de perechi / H, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, _, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_fwd_tc: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    // Every tile first (a refusal writes nothing), then the writes.
    let mut tiles = alloc::vec::Vec::new();
    for b in 0..gz {
        for h in 0..gy {
            for bx in 0..gx {
                let second = nt - 1 - bx;
                let rts: &[usize] = if second > bx { &[bx, second] } else { &[bx] };
                for &rt in rts {
                    let tile = fwd_tile(&s, &qkv_v, scale, (b, h, rt)).ok_or_else(|| {
                        bad("SIM: attn_fwd_tc: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
                    })?;
                    tiles.push(((b, h, rt), tile));
                }
            }
        }
    }
    for ((b, h, rt), tile) in tiles {
        let wcols = (rt + 1) * TILE;
        for r in 0..TILE {
            let i = rt * TILE + r;
            let at = (((b * heads + h) * t + i) * t) as u64;
            l.mem
                .write_f32s(p + 4 * at, &tile.p[r * wcols..(r + 1) * wcols]);
            let o = ((b * t + i) * c + h * TILE) as u64;
            l.mem
                .write_f32s(att + 4 * o, &tile.att[r * TILE..(r + 1) * TILE]);
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 7's `attn_p_tile.sm86.sass` (`docs/C-160_P7_ATTN_P_TILE.md`): `attn_fwd_tile2`
/// without P·V — the cbuf0, blocks and grid of [`attn_fwd_tile_on_cpu`], but only P is written: every row
/// (b, h, i < min(T, 64·x)) is `gpu_compute::layer::attn_p_tile_row_gpu`; `att` (0x38) is never touched. d > 64, a grid
/// past H or past ⌈T/64⌉, or d ≠ C / H are refused as not modelled.
pub fn attn_p_tile_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape, attn_p_tile_row_gpu};
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_p_tile cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    let (qkv, p) = (r64(l, 0x28)?, r64(l, 0x30)?);
    let (t, c, heads, d) = (
        r32(l, 0x40)? as usize,
        r32(l, 0x44)? as usize,
        r32(l, 0x48)? as usize,
        r32(l, 0x4c)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x50)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad("SIM: attn_p_tile: d != C/H sau forma goala, nemodelat"));
    }
    if d > ATTN_TILE_MAX_D {
        return Err(bad(
            "SIM: attn_p_tile: d > 64 (placile partajate), nemodelat",
        ));
    }
    if gy > heads || gx > t.div_ceil(64) {
        return Err(bad("SIM: attn_p_tile: grila trece de H / T, nemodelata"));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, _, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_p_tile: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let rows = t.min(64 * gx);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..rows {
                let row = attn_p_tile_row_gpu(&s, &qkv_v, scale, b, h, i);
                let at = (((b * heads + h) * t + i) * t) as u64;
                l.mem.write_f32s(p + 4 * at, &row);
            }
        }
    }
    Ok(())
}

fn attn_fwd_blocks(l: &mut Launch<'_>, block: u32) -> GpuResult<()> {
    attn_fwd_blocks_with(l, block, true)
}

fn attn_fwd_blocks_with(l: &mut Launch<'_>, block: u32, with_att: bool) -> GpuResult<()> {
    use gpu_compute::layer::{AttnShape, attn_fwd_row_gpu, attn_p_row_gpu};
    if l.block != [block, 1, 1] {
        return Err(bad(if !with_att {
            "SIM: attn_p cere blocuri de 32x1x1"
        } else if block == 32 {
            "SIM: attn_fwd cere blocuri de 32x1x1"
        } else {
            "SIM: attn_fwd128 cere blocuri de 128x1x1"
        }));
    }
    let rows_per_block = block as usize;
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(l.cbuf0 + o);
    let (qkv, p, att) = (r64(l, 0x28)?, r64(l, 0x30)?, r64(l, 0x38)?);
    let (t, c, heads, d) = (
        r32(l, 0x40)? as usize,
        r32(l, 0x44)? as usize,
        r32(l, 0x48)? as usize,
        r32(l, 0x4c)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x50)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || d == 0 || d * heads != c || t == 0 {
        return Err(bad("SIM: attn_fwd: d != C/H sau forma goala, nemodelat"));
    }
    if gy > heads || gx > t.div_ceil(rows_per_block) {
        return Err(bad("SIM: attn_fwd: grila trece de H / T, nemodelata"));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, _, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_fwd: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let rows = t.min(rows_per_block * gx);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..rows {
                let at = (((b * heads + h) * t + i) * t) as u64;
                if !with_att {
                    l.mem
                        .write_f32s(p + 4 * at, &attn_p_row_gpu(&s, &qkv_v, scale, b, h, i));
                    continue;
                }
                let (row, a) = attn_fwd_row_gpu(&s, &qkv_v, scale, b, h, i);
                l.mem.write_f32s(p + 4 * at, &row);
                let o = ((b * t + i) * c + h * d) as u64;
                l.mem.write_f32s(att + 4 * o, &a);
            }
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 4's embedding forward (`emb_fwd.sm86.sass`, program 8): blocks of 64 along k, grid
/// [≤ ⌈C/64⌉, T, B] (position i = the block's y, text b = its z); cbuf0 tok/emb/pos/x at 0x28/0x30/0x38/0x40, C at 0x48,
/// T at 0x4c (NAK dump). Every block (i, b): r = b·T + i, id = tok[r], `x[r, k] = fadd.ftz(emb[id, k], pos[i, k])` for
/// k < min(C, 64·x) — the program reads the table at id·C as it is (the driver checks the ids, the program does not)
/// and does not compare i with T (a grid y past T is the driver's mistake, modelled as the program does it).
pub fn emb_fwd_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::math::add_f32_ftz;
    if l.block != [64, 1, 1] {
        return Err(bad("SIM: emb_fwd cere blocuri de 64x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (tok, emb, pos, x) = (r64(l, 0x28)?, r64(l, 0x30)?, r64(l, 0x38)?, r64(l, 0x40)?);
    let c = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let t = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let cols = c.min(64 * l.grid[0] as usize);
    if cols == 0 {
        return Ok(());
    }
    for b in 0..l.grid[2] as usize {
        for i in 0..l.grid[1] as usize {
            let r = b * t + i;
            let id = l.mem.read_u32(tok + 4 * r as u64)? as u64;
            let e = l.mem.read_f32s(emb + 4 * id * c as u64, cols)?;
            let p = l.mem.read_f32s(pos + 4 * (i * c) as u64, cols)?;
            let out: Vec<f32> = e.iter().zip(&p).map(|(&a, &b)| add_f32_ftz(a, b)).collect();
            l.mem.write_f32s(x + 4 * (r * c) as u64, &out);
        }
    }
    Ok(())
}

/// The CPU stand-in for C-183 G2's patch input (`emb_fwd_k.sm86.sass`): blocks of 64 along k, grid [≤ ⌈C/64⌉, n, B]
/// (position i = the block's y, text b = its z); cbuf0 tok/emb/pos/x at 0x28/0x30/0x38/0x40, C / n / K / inv_k at
/// 0x48/0x4c/0x50/0x54 (NAK dump). Every block (i, b): the K ids at `tok + 4·(b·(n+1) + i)·K`, `a = 0;
/// a = fadd.ftz(a, emb[id_j, k])`, `x[b·n + i, k] = ffma.ftz(a, inv_k, pos[i, k])` for k < min(C, 64·x) — ids read as
/// they are (the driver checks them), i not compared with n (a grid y past n is the driver's mistake).
pub fn emb_fwd_k_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::math::{add_f32_ftz, fma_f32_ftz};
    if l.block != [64, 1, 1] {
        return Err(bad("SIM: emb_fwd_k cere blocuri de 64x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (tok, emb, pos, x) = (r64(l, 0x28)?, r64(l, 0x30)?, r64(l, 0x38)?, r64(l, 0x40)?);
    let c = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let inv_k = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x54)?);
    let cols = c.min(64 * l.grid[0] as usize);
    if cols == 0 {
        return Ok(());
    }
    for b in 0..l.grid[2] as usize {
        for i in 0..l.grid[1] as usize {
            let base = (b * (n + 1) + i) * k;
            let mut a = alloc::vec![0.0f32; cols];
            for j in 0..k {
                let id = l.mem.read_u32(tok + 4 * (base + j) as u64)? as u64;
                let e = l.mem.read_f32s(emb + 4 * id * c as u64, cols)?;
                for (ak, &ek) in a.iter_mut().zip(&e) {
                    *ak = add_f32_ftz(*ak, ek);
                }
            }
            let p = l.mem.read_f32s(pos + 4 * (i * c) as u64, cols)?;
            let out: Vec<f32> = a
                .iter()
                .zip(&p)
                .map(|(&s, &pk)| fma_f32_ftz(s, inv_k, pk))
                .collect();
            l.mem.write_f32s(x + 4 * ((b * n + i) * c) as u64, &out);
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 4's embedding backward (`emb_back.sm86.sass`, program 8): blocks of 64 along k,
/// grid [≤ ⌈C/64⌉, S, 1] (segment s = the block's y); cbuf0 dx/off/dst/rows/g at 0x28/0x30/0x38/0x40/0x48, C at 0x50,
/// the mode at 0x54 (0 = write, anything else = add, as the program's `isetp`) (NAK dump). Every segment s < grid y,
/// k < min(C, 64·x): the chain `a = 0; a = fadd.ftz(a, dx[rows[j], k])` for j in off[s]..off[s+1], then
/// `g[dst[s], k] = a` or `fadd.ftz(g, a)` — the lists are read as they are (the driver checks them). Segments run in
/// order s = 0, 1, …: with repeated destinations (which the driver refuses) the board's result would depend on
/// timing, the model's does not. A grid z ≠ 1 is refused as not modelled.
pub fn emb_back_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    emb_back_scaled(l, false)
}

/// The CPU stand-in for C-183 G2's token gradient of the patch phase (`emb_back_k.sm86.sass` = `emb_back.comp` with
/// `-DSCALE`): [`emb_back_on_cpu`] with the scale read at 0x58 and every segment's sum turned into
/// `fmul.ftz(a, scale)` before the store / the `fadd.ftz(g, ·)` (NAK dump `emb_back_k.sm86.txt`: one `fmul.ftz` by
/// c[0x58] after the loop, then the same `fadd.ftz r_g, r_a`).
pub fn emb_back_k_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    emb_back_scaled(l, true)
}

fn emb_back_scaled(l: &mut Launch<'_>, scaled: bool) -> GpuResult<()> {
    use gpu_compute::math::{add_f32_ftz, ftz};
    if l.block != [64, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: emb_back cere blocuri de 64x1x1, grila 2D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (dx, off, dst, rows, g) = (
        r64(l, 0x28)?,
        r64(l, 0x30)?,
        r64(l, 0x38)?,
        r64(l, 0x40)?,
        r64(l, 0x48)?,
    );
    let c = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let add = l.mem.read_u32(l.cbuf0 + 0x54)? != 0;
    let scale = if scaled {
        Some(f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x58)?))
    } else {
        None
    };
    let cols = c.min(64 * l.grid[0] as usize);
    if cols == 0 {
        return Ok(());
    }
    for s in 0..l.grid[1] as u64 {
        let lo = l.mem.read_u32(off + 4 * s)? as u64;
        let hi = l.mem.read_u32(off + 4 * (s + 1))? as u64;
        let mut a = alloc::vec![0.0f32; cols];
        for j in lo..hi {
            let r = l.mem.read_u32(rows + 4 * j)? as u64;
            let v = l.mem.read_f32s(dx + 4 * r * c as u64, cols)?;
            for (ak, vk) in a.iter_mut().zip(v) {
                *ak = add_f32_ftz(*ak, vk);
            }
        }
        if let Some(sc) = scale {
            for ak in a.iter_mut() {
                *ak = ftz(ftz(*ak) * ftz(sc));
            }
        }
        let o = g + 4 * l.mem.read_u32(dst + 4 * s)? as u64 * c as u64;
        if add {
            let old = l.mem.read_f32s(o, cols)?;
            for (ak, ok) in a.iter_mut().zip(old) {
                *ak = add_f32_ftz(ok, *ak);
            }
        }
        l.mem.write_f32s(o, &a);
    }
    Ok(())
}

/// C-160 point 4, program 9: what `tools/nak/out/gnorm.sm86.sass` needs — 32 bytes of shared memory (the 8 warp sums)
/// and one barrier.
pub const GNORM_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};

/// The CPU stand-in for C-160 point 4's gradient-norm program (`gnorm.sm86.sass`, program 9): blocks of 256, grid
/// [blocks, 1, 1]; cbuf0 x/part/res at 0x28/0x30/0x38, n 0x40, chunk 0x44, the mode 0x48 (bit 0 squares, bit 1
/// finish), max_norm 0x4c (NAK dump). Block b covers `x[b·chunk .. min((b+1)·chunk, n))` (`gpu_compute::layer::
/// gnorm_block_gpu`); with bit 1, thread 0 of EVERY block writes `res[0..2]` (`gnorm_finish_gpu`; the driver
/// launches one block, a grid > 1 is refused as not modelled: on the board the blocks would race on res), else
/// `part[b]`. A chunk · grid past 32 bits is refused (the program's `b·chunk` wraps).
pub fn gnorm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{gnorm_block_gpu, gnorm_finish_gpu};
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: gnorm cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, part, res) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?);
    let n = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let chunk = l.mem.read_u32(l.cbuf0 + 0x44)? as u64;
    let mode = l.mem.read_u32(l.cbuf0 + 0x48)?;
    let max_norm = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    let finish = mode & 2 != 0;
    if finish && l.grid[0] != 1 {
        return Err(bad("SIM: gnorm cu terminare cere un singur bloc"));
    }
    if chunk * l.grid[0] as u64 > u32::MAX as u64 {
        return Err(bad("SIM: gnorm: b*chunk trece de 32 de biti, nemodelat"));
    }
    for b in 0..l.grid[0] as usize {
        let lo = (b as u64 * chunk) as usize;
        let hi = (lo + chunk as usize).min(n);
        let xs = if hi > lo {
            l.mem.read_f32s(x + 4 * lo as u64, hi - lo)?
        } else {
            alloc::vec::Vec::new()
        };
        let s = gnorm_block_gpu(&xs, 0, xs.len(), mode & 1 != 0);
        if finish {
            let (nrm, c) = gnorm_finish_gpu(s, max_norm);
            l.mem.write_u32(res, nrm.to_bits());
            l.mem.write_u32(res + 4, c.to_bits());
        } else {
            l.mem.write_u32(part + 4 * b as u64, s.to_bits());
        }
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 4's optimizer program (`opt_step.sm86.sass`, program 10): blocks of 256, one
/// element per thread (grid x = ⌈n/256⌉); cbuf0 g/coef/w/m/v at 0x28/0x30/0x38/0x40/0x48, n 0x50, the mode 0x54
/// (0 = SGD, anything else = AdamW, as the program's `isetp`), the 8 scalars from 0x58 (NAK dump). Each element is
/// `gpu_compute::layer::opt_step_gpu` (the √ and the divisions modelled correctly rounded); threads with i ≥ n do
/// nothing; m and v are neither read nor written in SGD.
pub fn opt_step_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{OptScalars, opt_step_gpu};
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: opt_step cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (g, coef, w, m, v) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x50)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let adam = l.mem.read_u32(l.cbuf0 + 0x54)? != 0;
    let f = |l: &Launch<'_>, i: u64| -> GpuResult<f32> {
        Ok(f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x58 + 4 * i)?))
    };
    let s = OptScalars {
        neg_lr: f(l, 0)?,
        decay: f(l, 1)?,
        w1: f(l, 2)?,
        b2: f(l, 3)?,
        omb2: f(l, 4)?,
        bc2_sqrt: f(l, 5)?,
        neg_step: f(l, 6)?,
        eps: f(l, 7)?,
    };
    if n == 0 {
        return Ok(());
    }
    let c = f32::from_bits(l.mem.read_u32(coef)?);
    let gs = l.mem.read_f32s(g, n)?;
    let mut ws = l.mem.read_f32s(w, n)?;
    if adam {
        let mut ms = l.mem.read_f32s(m, n)?;
        let mut vs = l.mem.read_f32s(v, n)?;
        for i in 0..n {
            (ws[i], ms[i], vs[i]) = opt_step_gpu(true, &s, c, gs[i], ws[i], ms[i], vs[i]);
        }
        l.mem.write_f32s(m, &ms);
        l.mem.write_f32s(v, &vs);
    } else {
        for i in 0..n {
            ws[i] = opt_step_gpu(false, &s, c, gs[i], ws[i], 0.0, 0.0).0;
        }
    }
    l.mem.write_f32s(w, &ws);
    Ok(())
}

/// The CPU stand-in for C-168 v10 F3c's `opt_step_h16.sm86.sass` (`tools/nak/opt_step.comp` with `-DH16`, first NAK
/// tool): [`opt_step_on_cpu`] on the same constants (up to 0x78), then the table at cbuf0 0x78 (`nr` entries at 0x80,
/// 16 bytes each: lo, hi as u32, dst as u64): thread i < n (launched) with lo ≤ i < hi writes
/// `gpu_compute::mma::f32_to_f16(w_new[i])` at `dst + 2·(i − lo)`. The program stops at the first entry with i < lo;
/// the model takes only sorted, apart entries (lo < hi), dst even, at most 64, and no copy over g / coef / w / m, v
/// (AdamW) / the table / another copy — otherwise REFUSED before anything is written.
pub fn opt_step_h16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let (w, entries) = opt_step_h16_entries(l, 64)?;
    opt_step_on_cpu(l)?;
    for (lo, end, dst) in entries {
        let ws = l.mem.read_f32s(w + 4 * lo, (end - lo) as usize)?;
        let hb: alloc::vec::Vec<u8> = ws
            .iter()
            .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
            .collect();
        l.mem.write(dst, &hb);
    }
    Ok(())
}

/// One checked piece: (lo, end ≤ launched n, dst).
type H16Piece = (u64, u64, u64);

/// The checks of [`opt_step_h16_on_cpu`] (at most `max` entries): `w` and the pieces.
fn opt_step_h16_entries(l: &Launch<'_>, max: u64) -> GpuResult<(u64, alloc::vec::Vec<H16Piece>)> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: opt_step_h16 cere blocuri de 256x1x1, grila 1D"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (g, coef, w, m, v) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x50)? as u64).min(l.grid[0] as u64 * 256);
    let adam = l.mem.read_u32(l.cbuf0 + 0x54)? != 0;
    let tab = r(l, 0x78)?;
    let nr = l.mem.read_u32(l.cbuf0 + 0x80)? as u64;
    let mut entries = alloc::vec::Vec::new();
    if n > 0 && nr > 0 {
        if nr > max || tab == 0 || !tab.is_multiple_of(16) {
            return Err(bad(
                "SIM: opt_step_h16: tabelul lipsa, nealiniat sau prea lung",
            ));
        }
        let n4 = 4 * n;
        let mut busy = alloc::vec![(g, n4), (coef, 4), (w, n4), (tab, 16 * nr)];
        if adam {
            busy.push((m, n4));
            busy.push((v, n4));
        }
        let mut prev_hi = 0u64;
        for k in 0..nr {
            let lo = l.mem.read_u32(tab + 16 * k)? as u64;
            let hi = l.mem.read_u32(tab + 16 * k + 4)? as u64;
            let dst = l.mem.read_u64(tab + 16 * k + 8)?;
            if lo >= hi || lo < prev_hi || dst == 0 || !dst.is_multiple_of(2) {
                return Err(bad(
                    "SIM: opt_step_h16: tabel nesortat, suprapus sau dst impar",
                ));
            }
            prev_hi = hi;
            // only the threads the grid launches write
            let end = hi.min(n);
            if end <= lo {
                continue;
            }
            let len = 2 * (end - lo);
            if busy.iter().any(|&(a, al)| ranges_overlap(a, al, dst, len)) {
                return Err(bad(
                    "SIM: opt_step_h16: copia peste g / w / m / v / tabel / alta copie",
                ));
            }
            busy.push((dst, len));
            entries.push((lo, end, dst));
        }
    }
    Ok((w, entries))
}

/// The CPU stand-in for C-168 v10 F3e's `opt_step_h16_v2.sm86.sass` (`tools/nak/opt_step.comp` with `-DH16 -DWARP`,
/// first NAK tool, `docs/C-168_V10_F16_PROPUNERE.md` §32). The same constants and table as [`opt_step_h16_on_cpu`]
/// (and its checks), at most 32 entries, every `lo` on a multiple of 32 and every `hi` on a multiple of 32 or = n
/// (cbuf0 0x50) — otherwise REFUSED before anything is written. Then as the program: per warp of 32 launched threads,
/// lane k < nr holds entry k (read before the step), the lanes vote `lo ≤ i0 < hi` (i0 = the warp's first thread), the
/// lowest set lane's entry goes to every lane; [`opt_step_on_cpu`]; thread i < n with `lo ≤ i < hi` of that entry
/// writes `gpu_compute::mma::f32_to_f16(w_new[i])` at `dst + 2·(i − lo)`.
pub fn opt_step_h16_v2_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    // the checks of `opt_step_h16` (32 entries at most); the pieces themselves come from the vote below
    let (w, _) = opt_step_h16_entries(l, 32)?;
    let n_arg = l.mem.read_u32(l.cbuf0 + 0x50)? as u64;
    let n = n_arg.min(l.grid[0] as u64 * 256);
    let tab = l.mem.read_u64(l.cbuf0 + 0x78)?;
    let nr = if n == 0 {
        0
    } else {
        l.mem.read_u32(l.cbuf0 + 0x80)? as u64
    };
    // lane k's entry, as read at the top (before the step writes anything)
    let mut lanes = alloc::vec::Vec::new();
    for k in 0..nr {
        let lo = l.mem.read_u32(tab + 16 * k)? as u64;
        let hi = l.mem.read_u32(tab + 16 * k + 4)? as u64;
        let dst = l.mem.read_u64(tab + 16 * k + 8)?;
        if !lo.is_multiple_of(32) || (!hi.is_multiple_of(32) && hi != n_arg) {
            return Err(bad(
                "SIM: opt_step_h16_v2: margine care nu e pe 32 (un warp ar atinge doua bucati)",
            ));
        }
        lanes.push((lo, hi, dst));
    }
    opt_step_on_cpu(l)?;
    if lanes.is_empty() || n == 0 {
        return Ok(());
    }
    let ws = l.mem.read_f32s(w, n as usize)?;
    let mut i0 = 0u64;
    while i0 < n {
        // the vote: the lowest lane whose entry holds i0
        if let Some(&(lo, hi, dst)) = lanes.iter().find(|(lo, hi, _)| *lo <= i0 && i0 < *hi) {
            let end = (i0 + 32).min(n).min(hi);
            if lo <= i0 && i0 < end {
                let hb: alloc::vec::Vec<u8> = ws[i0 as usize..end as usize]
                    .iter()
                    .flat_map(|x| gpu_compute::mma::f32_to_f16(*x).to_le_bytes())
                    .collect();
                l.mem.write(dst + 2 * (i0 - lo), &hb);
            }
        }
        i0 += 32;
    }
    Ok(())
}

/// The CPU stand-in for C-160 point 4's column-sum program (`colsum.sm86.sass`): blocks of 256 (one thread per
/// column, grid x = ⌈c/256⌉); cbuf0 dy/x/μ/rstd/s0/s1 at 0x28/0x30/0x38/0x40/0x48/0x50, rows at 0x58, c at 0x5c, the
/// mode at 0x60 (0 = bias, else LayerNorm: dγ in s0, dβ in s1) (NAK dump). The columns are
/// `gpu_compute::layer::colsum_gpu`; threads past `c` (and blocks past the grid) do nothing, as the program.
pub fn colsum_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: colsum cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (dy, x, mu, rs, s0, s1) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
    );
    let rows = l.mem.read_u32(l.cbuf0 + 0x58)? as usize;
    let c = l.mem.read_u32(l.cbuf0 + 0x5c)? as usize;
    let hat = l.mem.read_u32(l.cbuf0 + 0x60)? != 0;
    // Only the columns the launched threads reach.
    let cols = c.min(256 * l.grid[0] as usize);
    if cols == 0 {
        return Ok(());
    }
    let dyv = l.mem.read_f32s(dy, rows * c)?;
    let (a, b) = if hat {
        let xv = l.mem.read_f32s(x, rows * c)?;
        let mv = l.mem.read_f32s(mu, rows)?;
        let rv = l.mem.read_f32s(rs, rows)?;
        let st = gpu_compute::layer::LnStats {
            x: &xv,
            mean: &mv,
            rstd: &rv,
        };
        gpu_compute::layer::colsum_gpu(&dyv, rows, c, Some(st))
    } else {
        gpu_compute::layer::colsum_gpu(&dyv, rows, c, None)
    };
    l.mem.write_f32s(s0, &a[..cols]);
    if hat {
        l.mem.write_f32s(s1, &b[..cols]);
    }
    Ok(())
}

/// Bytes of one entry of `colsum_tab`'s table (C-173 (1a) step 2).
pub const COLSUM_TAB_ENTRY_BYTES: u64 = 32;

/// One entry of `colsum_tab`'s table, read back: the [G, c] f32 partials at `src`, the [c] f32 sum at `dst`, the first
/// block of the entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColsumTabEntry {
    pub src: u64,
    pub dst: u64,
    pub rows: u32,
    pub c: u32,
    pub first: u32,
}

/// The CPU stand-in for `colsum_tab.sm86.sass` (C-173 (1a) step 2, `docs/C-169_PAS_8BITI_PLAN.md` §59): the second pass
/// of every split column sum of the step in one launch. Push constants `{ tab, count, blocks }` at 0x700 / 0x708 /
/// 0x70c; blocks of 256, grid x = `blocks` = Σ ⌈c/256⌉ over the entries, each entry's first block = the sum before it
/// (the program's binary search needs it), src / dst at 4 bytes, the table at 16; REFUSED otherwise, nothing written.
/// Each entry is `colsum`'s bias mode over its G rows (`gpu_compute::layer::colsum_gpu`, the same additions in the
/// same order): the same bits as one `colsum` launch per entry.
pub fn colsum_tab_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    colsum_tab_run(l, false)
}

/// C-210 VITEZA nr. 5 step (1) (session 488): the CPU stand-in for `colsum_tab_add.sm86.sass` (`colsum_tab.comp` with
/// `-DADD`). The same table, checks and refusals as [`colsum_tab_on_cpu`], except word 7 of an entry is its mode: 0
/// writes the sum, 1 adds it to what is at `dst` (`gpu_compute::math::add_f32_ftz(dst, s)`, `vadd`'s add); any other
/// value is REFUSED, nothing written.
pub fn colsum_tab_add_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    colsum_tab_run(l, true)
}

fn colsum_tab_run(l: &mut Launch<'_>, with_add: bool) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let tab = l.mem.read_u64(base)?;
    let count = l.mem.read_u32(base + 8)? as usize;
    let blocks = l.mem.read_u32(base + 12)?;
    q8_check(l, [blocks, 1, 1], "SIM: colsum_tab cere blocuri de 256x1x1")?;
    if count == 0 || blocks == 0 || tab == 0 || !tab.is_multiple_of(16) {
        return Err(bad("SIM: colsum_tab: tabel gol sau nealiniat"));
    }
    let mut v = Vec::with_capacity(count);
    let mut adds = Vec::with_capacity(count);
    let mut sum = 0u32;
    for e in 0..count as u64 {
        let at = tab + COLSUM_TAB_ENTRY_BYTES * e;
        let x = ColsumTabEntry {
            src: l.mem.read_u64(at)?,
            dst: l.mem.read_u64(at + 8)?,
            rows: l.mem.read_u32(at + 16)?,
            c: l.mem.read_u32(at + 20)?,
            first: l.mem.read_u32(at + 24)?,
        };
        let mode = l.mem.read_u32(at + 28)?;
        let mode_ok = mode == 0 || (with_add && mode == 1);
        if x.rows == 0
            || x.c == 0
            || x.src == 0
            || x.dst == 0
            || !x.src.is_multiple_of(4)
            || !x.dst.is_multiple_of(4)
            || !mode_ok
        {
            return Err(bad("SIM: colsum_tab: o intrare goala sau nealiniata"));
        }
        if x.first != sum {
            return Err(bad("SIM: colsum_tab: primul bloc nu e suma celor dinainte"));
        }
        sum = sum
            .checked_add(x.c.div_ceil(256))
            .ok_or(bad("SIM: colsum_tab: prea multe blocuri"))?;
        v.push(x);
        adds.push(mode == 1);
    }
    if sum != blocks {
        return Err(bad("SIM: colsum_tab: grila nu e suma blocurilor din tabel"));
    }
    // All blocks run at once on the board: no sum may land on partials another entry reads, nor on another sum.
    let span = |a: u64, n: u64| (a, a + 4 * n);
    let meets = |(a0, a1): (u64, u64), (b0, b1): (u64, u64)| a0 < b1 && b0 < a1;
    for (i, x) in v.iter().enumerate() {
        let d = span(x.dst, u64::from(x.c));
        for (j, y) in v.iter().enumerate() {
            let srcs = span(y.src, u64::from(y.rows) * u64::from(y.c));
            if meets(d, srcs) || (i != j && meets(d, span(y.dst, u64::from(y.c)))) {
                return Err(bad(
                    "SIM: colsum_tab: o suma se suprapune peste partialele sau suma altei intrari",
                ));
            }
        }
    }
    for (x, add) in v.into_iter().zip(adds) {
        let (rows, c) = (x.rows as usize, x.c as usize);
        let p = l.mem.read_f32s(x.src, rows * c)?;
        let (mut s, _) = gpu_compute::layer::colsum_gpu(&p, rows, c, None);
        if add {
            let old = l.mem.read_f32s(x.dst, c)?;
            for (a, o) in s.iter_mut().zip(old) {
                *a = gpu_compute::math::add_f32_ftz(o, *a);
            }
        }
        l.mem.write_f32s(x.dst, &s);
    }
    Ok(())
}

/// The CPU stand-in for the first pass of the split column sum (`colsum_part.sm86.sass`, C-160 point 7): blocks of 256
/// (one thread per column), grid ⌈c/256⌉ × G; cbuf0 as `colsum` (dy/x/μ/rstd/p0/p1 at 0x28…0x50, rows 0x58, c 0x5c,
/// mode 0x60) plus the rows per chunk at 0x64. Block row g writes `p0[g·c + k]` (and `p1`) for the columns its
/// threads reach (`gpu_compute::layer::colsum_part_gpu`); block rows past ⌈rows/chunk⌉ add nothing and write 0.0, as
/// the program (its loop is empty, the store still happens).
pub fn colsum_part_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: colsum_part cere blocuri de 256x1x1, grila 2D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (dy, x, mu, rs, p0, p1) = (
        r(l, 0x28)?,
        r(l, 0x30)?,
        r(l, 0x38)?,
        r(l, 0x40)?,
        r(l, 0x48)?,
        r(l, 0x50)?,
    );
    let rows = l.mem.read_u32(l.cbuf0 + 0x58)? as usize;
    let c = l.mem.read_u32(l.cbuf0 + 0x5c)? as usize;
    let hat = l.mem.read_u32(l.cbuf0 + 0x60)? != 0;
    let chunk = l.mem.read_u32(l.cbuf0 + 0x64)? as usize;
    let cols = c.min(256 * l.grid[0] as usize);
    let groups = l.grid[1] as usize;
    if cols == 0 || groups == 0 {
        return Ok(());
    }
    if chunk == 0 {
        return Err(bad(
            "SIM: colsum_part cu bucata 0 (programul ar scrie 0 peste tot), nemodelat",
        ));
    }
    let real = rows.div_ceil(chunk).min(groups);
    let dyv = l.mem.read_f32s(dy, rows * c)?;
    let (a, b) = if hat {
        let xv = l.mem.read_f32s(x, rows * c)?;
        let mv = l.mem.read_f32s(mu, rows)?;
        let rv = l.mem.read_f32s(rs, rows)?;
        let st = gpu_compute::layer::LnStats {
            x: &xv,
            mean: &mv,
            rstd: &rv,
        };
        gpu_compute::layer::colsum_part_gpu(&dyv, rows, c, Some(st), chunk)
    } else {
        gpu_compute::layer::colsum_part_gpu(&dyv, rows, c, None, chunk)
    };
    for g in 0..groups {
        let off = (g * c * 4) as u64;
        if g < real {
            l.mem.write_f32s(p0 + off, &a[g * c..g * c + cols]);
            if hat {
                l.mem.write_f32s(p1 + off, &b[g * c..g * c + cols]);
            }
        } else {
            let zeros = alloc::vec![0.0f32; cols];
            l.mem.write_f32s(p0 + off, &zeros);
            if hat {
                l.mem.write_f32s(p1 + off, &zeros);
            }
        }
    }
    Ok(())
}

/// What `tools/nak/out/matmul_1d.sm86.sass` (step 4) needs: the 64×8 tile of
/// A at 0 and the 8×64 tile of B at 0x800 (4 KiB) and one barrier.
pub const MATMUL_1D_NEEDS: Needs = Needs {
    shared_bytes: (64 * 8 + 8 * 64) * 4,
    barriers: 1,
};

/// The CPU stand-in for step 4 (`matmul_1d.sm86.sass`, siboehm "1D
/// blocktiling"): workgroups of 512 threads, each owning a 64×64 block of C;
/// thread `tid` owns column `tid % 64` and the 8 rows `(tid / 64) * 8 ..+8`.
/// It follows the kernel's own algorithm: per K-tile of 8, the 64×8 and 8×64
/// "shared" tiles are filled exactly as the 512 threads load them (zeros
/// outside A/B), then each thread reuses one B value for its 8 accumulators,
/// over min(8, K − t) entries only. Grid x → column blocks, y → row blocks;
/// cbuf0 layout as steps 1–3. Oracle: `reference::matmul_fma_ftz`.
pub fn matmul_1d_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const BM: usize = 64;
    const BN: usize = 64;
    const BK: usize = 8;
    const TM: usize = 8;
    const THREADS: usize = BM * BN / TM;
    if l.block != [THREADS as u32, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: matmul_1d cere blocuri de 512x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let fma_f32_ftz = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let (row0, col0) = (gy * BM, gx * BN);
            let mut acc = alloc::vec![[0.0f32; TM]; THREADS];
            let mut t = 0;
            while t < k {
                let mut as_ = [0.0f32; BM * BK];
                let mut bs_ = [0.0f32; BK * BN];
                for tid in 0..THREADS {
                    let (ar, ac) = (tid / BK, tid % BK);
                    if row0 + ar < m && t + ac < k {
                        as_[ar * BK + ac] = x[(row0 + ar) * k + t + ac];
                    }
                    let (br, bc) = (tid / BN, tid % BN);
                    if t + br < k && col0 + bc < n {
                        bs_[br * BN + bc] = y[(t + br) * n + col0 + bc];
                    }
                }
                // barrier()
                let len = BK.min(k - t);
                for (tid, acc_t) in acc.iter_mut().enumerate() {
                    let (tcol, trow) = (tid % BN, tid / BN);
                    for p in 0..len {
                        let bv = bs_[p * BN + tcol];
                        for (i, acc_el) in acc_t.iter_mut().enumerate() {
                            *acc_el = fma_f32_ftz(as_[(trow * TM + i) * BK + p], bv, *acc_el);
                        }
                    }
                }
                // barrier()
                t += BK;
            }
            for (tid, acc_t) in acc.iter().enumerate() {
                let col = col0 + tid % BN;
                for (i, &v) in acc_t.iter().enumerate() {
                    let row = row0 + (tid / BN) * TM + i;
                    if row < m && col < n {
                        l.mem.write_u32(c + 4 * (row * n + col) as u64, v.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

/// What `tools/nak/out/matmul_2d.sm86.sass` (step 5) needs: the 64×8 tile of
/// A and the 8×64 tile of B (4 KiB) and one barrier.
pub const MATMUL_2D_NEEDS: Needs = Needs {
    shared_bytes: (64 * 8 + 8 * 64) * 4,
    barriers: 1,
};

/// The CPU stand-in for step 5 (`matmul_2d.sm86.sass`, siboehm "2D
/// blocktiling"): workgroups of 64 threads, each owning a 64×64 block of C;
/// thread `tid` owns the 8×8 cells at rows `(tid / 8) * 8 ..+8`, columns
/// `(tid % 8) * 8 ..+8`. It follows the kernel's own algorithm: per K-tile of
/// 8, the "shared" tiles are filled exactly as the 64 threads load them (A:
/// rows `tid / 8 + 8r`, column `tid % 8`; B: rows `r`, column `tid`; zeros
/// outside A/B), then for each p ≤ min(8, K − t) the thread copies 8 values of
/// A and 8 of B to "registers" and accumulates the 64 products. Grid x →
/// column blocks, y → row blocks; cbuf0 as steps 1–4. Oracle:
/// `reference::matmul_fma_ftz`.
pub fn matmul_2d_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const BM: usize = 64;
    const BN: usize = 64;
    const BK: usize = 8;
    const TM: usize = 8;
    const TN: usize = 8;
    const THREADS: usize = (BM / TM) * (BN / TN);
    if l.block != [THREADS as u32, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: matmul_2d cere blocuri de 64x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let fma_f32_ftz = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let (row0, col0) = (gy * BM, gx * BN);
            let mut acc = alloc::vec![[0.0f32; TM * TN]; THREADS];
            let mut t = 0;
            while t < k {
                let mut as_ = [0.0f32; BM * BK];
                let mut bs_ = [0.0f32; BK * BN];
                for tid in 0..THREADS {
                    let (ar, ac) = (tid / BK, tid % BK);
                    for off in (0..BM).step_by(THREADS / BK) {
                        if row0 + ar + off < m && t + ac < k {
                            as_[(ar + off) * BK + ac] = x[(row0 + ar + off) * k + t + ac];
                        }
                    }
                    let bc = tid % BN;
                    for r in 0..BK {
                        if t + r < k && col0 + bc < n {
                            bs_[r * BN + bc] = y[(t + r) * n + col0 + bc];
                        }
                    }
                }
                // barrier()
                let len = BK.min(k - t);
                for (tid, acc_t) in acc.iter_mut().enumerate() {
                    let (trow, tcol) = (tid / (BN / TN), tid % (BN / TN));
                    for p in 0..len {
                        let reg_m: [f32; TM] =
                            core::array::from_fn(|i| as_[(trow * TM + i) * BK + p]);
                        let reg_n: [f32; TN] =
                            core::array::from_fn(|j| bs_[p * BN + tcol * TN + j]);
                        for i in 0..TM {
                            for j in 0..TN {
                                acc_t[i * TN + j] =
                                    fma_f32_ftz(reg_m[i], reg_n[j], acc_t[i * TN + j]);
                            }
                        }
                    }
                }
                // barrier()
                t += BK;
            }
            for (tid, acc_t) in acc.iter().enumerate() {
                let (trow, tcol) = (tid / (BN / TN), tid % (BN / TN));
                for i in 0..TM {
                    for j in 0..TN {
                        let (row, col) = (row0 + trow * TM + i, col0 + tcol * TN + j);
                        if row < m && col < n {
                            l.mem.write_u32(
                                c + 4 * (row * n + col) as u64,
                                acc_t[i * TN + j].to_bits(),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// What `tools/nak/out/matmul_vec4.sm86.sass` (step 6) needs: the same 4 KiB
/// of shared memory as step 5 (A transposed + B) and one barrier.
pub const MATMUL_VEC4_NEEDS: Needs = Needs {
    shared_bytes: (64 * 8 + 8 * 64) * 4,
    barriers: 1,
};

/// The CPU stand-in for step 6 (`matmul_vec4.sm86.sass`, siboehm
/// "vectorize"): step 5's blocking (64 threads, a 64×64 block of C, 8×8
/// cells per thread, K-tiles of 8) with 128-bit accesses. It follows the
/// kernel: per K-tile, vector `q = tid + 64s` (s = 0, 1) of A is row `q / 2`,
/// columns `(q % 2) * 4 ..+4`, stored **transposed** (`as_[p * 64 + row]`);
/// vector `q` of B is row `q / 16`, columns `(q % 16) * 4 ..+4`; vectors
/// outside A/B are zeros; then for each p ≤ min(8, K − t) the thread reads
/// 8 values of A and 8 of B (two vec4 each) and accumulates the 64 products;
/// C is written as vec4. The kernel itself does not check its requirements,
/// so the model refuses (no write) what it cannot run correctly: K or N not
/// a multiple of 4, or a/b/c not aligned to 16 bytes (on the card a
/// misaligned 128-bit access faults). Oracle: `reference::matmul_fma_ftz`.
pub fn matmul_vec4_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const BM: usize = 64;
    const BN: usize = 64;
    const BK: usize = 8;
    const TM: usize = 8;
    const TN: usize = 8;
    const THREADS: usize = (BM / TM) * (BN / TN);
    if l.block != [THREADS as u32, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: matmul_vec4 cere blocuri de 64x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let a = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let b = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let c = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let m = l.mem.read_u32(l.cbuf0 + 0x40)? as usize;
    let n = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    let k = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    if !k.is_multiple_of(4) || !n.is_multiple_of(4) {
        return Err(bad("SIM: matmul_vec4 cere K si N multipli de 4"));
    }
    if !(a | b | c).is_multiple_of(16) {
        return Err(bad("SIM: matmul_vec4 cere a/b/c aliniate la 16 octeti"));
    }
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let fma_f32_ftz = gpu_compute::math::fma_f32_ftz;
    for gy in 0..l.grid[1] as usize {
        for gx in 0..l.grid[0] as usize {
            let (row0, col0) = (gy * BM, gx * BN);
            let mut acc = alloc::vec![[0.0f32; TM * TN]; THREADS];
            let mut t = 0;
            while t < k {
                let mut as_ = [0.0f32; BK * BM]; // transposed
                let mut bs_ = [0.0f32; BK * BN];
                for tid in 0..THREADS {
                    for s in 0..2 {
                        let q = tid + s * THREADS;
                        let (r, kq) = (q / (BK / 4), q % (BK / 4));
                        let (ar, ak) = (row0 + r, t + kq * 4);
                        if ar < m && ak < k {
                            for e in 0..4 {
                                as_[(kq * 4 + e) * BM + r] = x[ar * k + ak + e];
                            }
                        }
                        let (r, cq) = (q / (BN / 4), q % (BN / 4));
                        let (bk, bc) = (t + r, col0 + cq * 4);
                        if bk < k && bc < n {
                            for e in 0..4 {
                                bs_[r * BN + cq * 4 + e] = y[bk * n + bc + e];
                            }
                        }
                    }
                }
                // barrier()
                let len = BK.min(k - t);
                for (tid, acc_t) in acc.iter_mut().enumerate() {
                    let (trow, tcol) = (tid / (BN / TN), tid % (BN / TN));
                    for p in 0..len {
                        let reg_m: [f32; TM] =
                            core::array::from_fn(|i| as_[p * BM + trow * TM + i]);
                        let reg_n: [f32; TN] =
                            core::array::from_fn(|j| bs_[p * BN + tcol * TN + j]);
                        for i in 0..TM {
                            for j in 0..TN {
                                acc_t[i * TN + j] =
                                    fma_f32_ftz(reg_m[i], reg_n[j], acc_t[i * TN + j]);
                            }
                        }
                    }
                }
                // barrier()
                t += BK;
            }
            for (tid, acc_t) in acc.iter().enumerate() {
                let (trow, tcol) = (tid / (BN / TN), tid % (BN / TN));
                for i in 0..TM {
                    let row = row0 + trow * TM + i;
                    for j in (0..TN).step_by(4) {
                        let col = col0 + tcol * TN + j;
                        if row < m && col < n {
                            for e in 0..4 {
                                l.mem.write_u32(
                                    c + 4 * (row * n + col + e) as u64,
                                    acc_t[i * TN + j + e].to_bits(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// C-83 I11: the CPU stand-in for `tools/nak/out/copy_b128.sm86.sass`.
/// Arguments in cbuf0 as NVK places the push constants (source 0x28,
/// destination 0x30, count of 16-byte units 0x38); blocks of 256×1×1; thread
/// `i` (block × 256 + lane) copies unit `i` if `i < n` — so, like the program,
/// a grid too small copies only what its threads cover. Bytes are copied as
/// they are (the program moves `uvec4` integers).
pub fn copy_b128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: copy_b128 cere blocuri de 256x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: baza grupurilor (cbuf0 0x0) trebuie sa fie 0"));
    }
    let src = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let dst = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let n = l.mem.read_u32(l.cbuf0 + 0x38)? as u64;
    if !src.is_multiple_of(16) || !dst.is_multiple_of(16) {
        return Err(bad("SIM: copy_b128 cu adrese nealiniate la 16"));
    }
    let units = n.min(l.grid[0] as u64 * 256);
    let mut buf = [0u8; 16];
    for i in 0..units {
        l.mem.read(src + 16 * i, &mut buf)?;
        l.mem.write(dst + 16 * i, &buf);
    }
    Ok(())
}

/// C-83 I12: what `q8_matvec` needs from its QMD: 128 bytes of shared memory
/// (32 partial sums). No hardware barrier: with a workgroup of 32 threads (one
/// warp) NAK compiled `barrier()` to `MEMBAR` only — the dump has no
/// `BAR.SYNC` (`q8_matvec.sm86.txt`).
pub const Q8_MATVEC_NEEDS: Needs = Needs {
    shared_bytes: 128,
    barriers: 0,
};

/// C-83 I12: the CPU stand-in for `tools/nak/out/q8_matvec.sm86.sass`:
/// cbuf0 0x28 = W (Q8_0 rows), 0x30 = x, 0x38 = y, 0x40 = rows,
/// 0x44 = blocks per row; one block of 32×1×1 per row (grid x = rows);
/// each row through `gpu_compute::q8::row_gpu_order` (the program's exact
/// order and operations). Blocks past `rows` write nothing, like the program.
pub fn q8_matvec_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: q8_matvec cere blocuri de 32x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: baza grupurilor (cbuf0 0x0) trebuie sa fie 0"));
    }
    let w = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let x = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let y = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let rows = l.mem.read_u32(l.cbuf0 + 0x40)? as u64;
    let blocks = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    if !(w | x | y).is_multiple_of(4) {
        return Err(bad("SIM: q8_matvec cu adrese nealiniate la 4"));
    }
    let row_bytes = blocks * gpu_compute::q8::BLOCK_BYTES;
    let xs = l.mem.read_f32s(x, blocks * gpu_compute::q8::BLOCK)?;
    let mut row = alloc::vec![0u8; row_bytes];
    for r in 0..rows.min(l.grid[0] as u64) {
        l.mem.read(w + r * row_bytes as u64, &mut row)?;
        let v = gpu_compute::q8::row_gpu_order(&row, &xs);
        l.mem.write_u32(y + 4 * r, v.to_bits());
    }
    Ok(())
}

/// C-147 step 3: what `q8_matvec32` needs: the same 32 partial sums as `q8_matvec` (128 B), no hardware
/// barrier (one warp; `q8_matvec32.sm86.txt` has no `BAR.SYNC`).
pub const Q8_MATVEC32_NEEDS: Needs = Needs {
    shared_bytes: 128,
    barriers: 0,
};

/// C-147 step 3: the CPU stand-in for `tools/nak/out/q8_matvec32.sm86.sass` — the cbuf0 of `q8_matvec`
/// (W 0x28, x 0x30, y 0x38, rows 0x40, blocks 0x44), x 16-aligned (vec4 loads); every row through
/// `gpu_compute::q8::row_gpu_order_w32` (quarter blocks, all 32 threads; the program's exact order).
pub fn q8_matvec32_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad("SIM: q8_matvec32 cere blocuri de 32x1x1, grila 1D"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: baza grupurilor (cbuf0 0x0) trebuie sa fie 0"));
    }
    let w = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let x = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let y = l.mem.read_u64(l.cbuf0 + 0x38)?;
    let rows = l.mem.read_u32(l.cbuf0 + 0x40)? as u64;
    let blocks = l.mem.read_u32(l.cbuf0 + 0x44)? as usize;
    if !(w | y).is_multiple_of(4) || !x.is_multiple_of(16) {
        return Err(bad("SIM: q8_matvec32 cere W, y aliniate la 4 si x la 16"));
    }
    let row_bytes = blocks * gpu_compute::q8::BLOCK_BYTES;
    let xs = l.mem.read_f32s(x, blocks * gpu_compute::q8::BLOCK)?;
    let mut row = alloc::vec![0u8; row_bytes];
    for r in 0..rows.min(l.grid[0] as u64) {
        l.mem.read(w + r * row_bytes as u64, &mut row)?;
        let v = gpu_compute::q8::row_gpu_order_w32(&row, &xs);
        l.mem.write_u32(y + 4 * r, v.to_bits());
    }
    Ok(())
}

/// C-147 point 5: where NVK 26.3.1 puts the push constants of `mma16_f16` in cbuf 0 (`c[0x0][0x700]` in
/// `tools/nak/out2/mma16_f16.sm86.txt`; the first NAK tool, Mesa 25.0.7, put them at 0x28).
pub const MMA16_PUSH_BASE: u64 = 0x700;

/// C-147 point 5: what `mma16_f16` needs: no shared memory, no barrier (one warp; the dump says
/// `Shared size: 0`, no `BAR.SYNC`).
pub const MMA16_F16_NEEDS: Needs = Needs {
    shared_bytes: 0,
    barriers: 0,
};

/// C-147 point 5: the CPU stand-in for `tools/nak/out2/mma16_f16.sm86.sass` (second NAK tool, Mesa
/// 26.3.1; two `hmma.m16n8k16.f32`): cbuf0 a 0x700, b 0x708, c 0x710, d 0x718 (all 16-aligned); one
/// block of 32×1×1; D = A·B + C (16×16, A/B binary16, C/D f32, row-major). The arithmetic is
/// `gpu_compute::mma::mma16_block8_trunc` — a HYPOTHESIS of how the tensor core adds, not a fact.
pub fn mma16_f16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::mma;
    if l.block != [32, 1, 1] || l.grid != [1, 1, 1] {
        return Err(bad("SIM: mma16_f16 cere un bloc de 32x1x1"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + o);
    let (a, b, c, d) = (r(l, 0)?, r(l, 8)?, r(l, 0x10)?, r(l, 0x18)?);
    if !(a | b | c | d).is_multiple_of(16) {
        return Err(bad("SIM: mma16_f16 cere a, b, c, d aliniate la 16"));
    }
    let halves = |l: &Launch<'_>, va: u64| -> GpuResult<Vec<u16>> {
        let mut raw = alloc::vec![0u8; 2 * mma::M * mma::K];
        l.mem.read(va, &mut raw)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| u16::from_le_bytes(*h))
            .collect())
    };
    let (ha, hb) = (halves(l, a)?, halves(l, b)?);
    let fc = l.mem.read_f32s(c, mma::M * mma::N)?;
    let out =
        mma::mma16_block8_trunc(&ha, &hb, &fc).ok_or_else(|| bad("SIM: mma16_f16 dimensiuni"))?;
    l.mem.write_f32s(d, &out);
    Ok(())
}

/// B1: what `tools/nak/out2/mma16_s8.sm86.sass` needs: no shared memory, no barrier (one warp; the dump
/// says `Shared size: 0`, no `BAR.SYNC`).
pub const MMA16_S8_NEEDS: Needs = Needs {
    shared_bytes: 0,
    barriers: 0,
};

/// B1: the CPU stand-in for `tools/nak/out2/mma16_s8.sm86.sass` (second NAK tool, Mesa 26.3.1; two
/// `imma.m16n8k32.i8.i8`): cbuf0 a 0x700, b 0x708, c 0x710, d 0x718 (all 16-aligned); one block of 32×1×1;
/// D = A·B + C (A 16×32 and B 32×16 in i8, C/D 16×16 in i32, row-major). The arithmetic is
/// `gpu_compute::mma_s8::mma16_s8_wrap`: exact whenever the result fits in i32; the wrap on overflow is a
/// HYPOTHESIS, not a fact.
pub fn mma16_s8_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::mma_s8 as s8;
    if l.block != [32, 1, 1] || l.grid != [1, 1, 1] {
        return Err(bad("SIM: mma16_s8 cere un bloc de 32x1x1"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + o);
    let (a, b, c, d) = (r(l, 0)?, r(l, 8)?, r(l, 0x10)?, r(l, 0x18)?);
    if [a, b, c, d].contains(&0) || !(a | b | c | d).is_multiple_of(16) {
        return Err(bad(
            "SIM: mma16_s8 cere a, b, c, d nenule si aliniate la 16",
        ));
    }
    let bytes = |l: &Launch<'_>, va: u64, n: usize| -> GpuResult<Vec<u8>> {
        let mut raw = alloc::vec![0u8; n];
        l.mem.read(va, &mut raw)?;
        Ok(raw)
    };
    let ia: Vec<i8> = bytes(l, a, s8::M * s8::K)?
        .into_iter()
        .map(|v| v as i8)
        .collect();
    let ib: Vec<i8> = bytes(l, b, s8::K * s8::N)?
        .into_iter()
        .map(|v| v as i8)
        .collect();
    let ic: Vec<i32> = bytes(l, c, 4 * s8::M * s8::N)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w))
        .collect();
    let out = s8::mma16_s8_wrap(&ia, &ib, &ic).ok_or_else(|| bad("SIM: mma16_s8 dimensiuni"))?;
    let raw: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    l.mem.write(d, &raw);
    Ok(())
}

/// C-160 point 7: what `tools/nak/out2/mm_tc.sm86.sass` needs — the f16 slices of op(A) (64×32) and op(B)
/// (32×64) plus the 64×64 f32 block for the end: 4 + 4 + 16 KiB of shared memory, one barrier.
pub const MM_TC_NEEDS: Needs = Needs {
    shared_bytes: (64 * 32 + 32 * 64) * 2 + 64 * 64 * 4,
    barriers: 1,
};

/// C-160 point 7: the CPU stand-in for `tools/nak/out2/mm_tc.sm86.sass` (second NAK tool, Mesa 26.3.1): the
/// training matmul on the tensor cores, `C = op(A)·op(B) (+ bias)` with op(A), op(B) rounded to f16. cbuf0 (NVK
/// 26.3.1 puts the push constants at 0x700): a/b/c/bias at 0x700/0x708/0x710/0x718, m/n/k/flags at
/// 0x720/0x724/0x728/0x72c. Blocks of 128×1×1, grid (⌈n/64⌉, ⌈m/64⌉, 1). The arithmetic is
/// `gpu_compute::mm_tc::model` — the tensor-core adder fitted on os-335, a HYPOTHESIS, not a fact. Unknown flags,
/// a bias flag without a bias, or inputs outside the f16 range are refused (no write).
pub fn mm_tc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc cere blocuri de 128x1x1"));
    }
    mm_tc_tiles_on_cpu(l, 64)
}

/// C-157 p.2 after os-423 (session 229): what `tools/nak/out2/mm_tc_pf.sm86.sass` needs — exactly `mm_tc`'s shared
/// memory (the f16 slices + the 64×64 f32 tile, 24 KiB) and one barrier; the loads read ahead live in registers.
pub const MM_TC_PF_NEEDS: Needs = MM_TC_NEEDS;

/// C-157 p.2 after os-423 (session 229): the CPU stand-in for `tools/nak/out2/mm_tc_pf.sm86.sass` — `mm_tc` with the
/// global loads issued ahead (branch-free, clamped index, zero chosen after the load; the next K-slice read while the
/// tensor cores work on the current one). The values copied to shared memory, the f16 rounding, the K order and the
/// bias add are `mm_tc`'s, so the stand-in is [`mm_tc_on_cpu`] (blocks of 128×1×1, 64×64 tiles) — the same
/// `gpu_compute::mm_tc::model`, a HYPOTHESIS fitted on os-335 and matched bit for bit by `mm_tc` on the board (os-423).
pub fn mm_tc_pf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_on_cpu(l)
}

/// C-157 p.2 (session 230, `docs/C-157_P2_CITIRI_128.md`): what `tools/nak/out2/mm_tc_v4.sm86.sass` needs — exactly
/// `mm_tc`'s shared memory and one barrier (the 128-bit loads land in registers).
pub const MM_TC_V4_NEEDS: Needs = MM_TC_NEEDS;

/// C-157 p.2 (session 230): the CPU stand-in for `tools/nak/out2/mm_tc_v4.sm86.sass` — `mm_tc_pf` with 128-bit global
/// loads (4 neighbouring floats per load). Valid only for aligned products: the stored row length of A (k, or m with
/// TA) and of B (n, or k with TB) a multiple of 4, and A / B at multiples of 16 bytes; anything else would be a
/// misaligned or straddling 128-bit load on the board, so the model REFUSES it (no write) instead of guessing. For
/// aligned products the values copied to shared memory are `mm_tc`'s (T236), so the stand-in is [`mm_tc_on_cpu`].
pub fn mm_tc_v4_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let k = l.mem.read_u32(base + 0x28)?;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let a_row = if flags & 1 != 0 { m } else { k };
    let b_row = if flags & 2 != 0 { k } else { n };
    if !a_row.is_multiple_of(4)
        || !b_row.is_multiple_of(4)
        || !a.is_multiple_of(16)
        || !b.is_multiple_of(16)
    {
        return Err(bad(
            "SIM: mm_tc_v4: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_on_cpu(l)
}

/// C-157 p.2 after os-468 (session 258, `docs/C-157_MM_TC_V5_PLAN.md`): what `tools/nak/out2/mm_tc_v5.sm86.sass`
/// needs — the f16 slices of op(A) (64×32) and op(B) (32×64) plus one 16×16 f32 scratch per subgroup (4 of them)
/// instead of `mm_tc_v4`'s 64×64 f32 block: 4 + 4 + 4 KiB, one barrier.
pub const MM_TC_V5_NEEDS: Needs = Needs {
    shared_bytes: (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4,
    barriers: 1,
};

/// C-157 p.2 after os-468 (session 258): the CPU stand-in for `tools/nak/out2/mm_tc_v5.sm86.sass` — `mm_tc_v4`'s K
/// loop unchanged, the result written through a 16×16 f32 scratch per subgroup (`mm_tc128`'s ending) so the block
/// needs 12 KiB. The values stored and the single f32 bias add are `mm_tc_v4`'s, so the stand-in is
/// [`mm_tc_v4_on_cpu`]: blocks of 128×1×1, aligned products only (anything else REFUSED, no write).
pub fn mm_tc_v5_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v5 cere blocuri de 128x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v5: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_v4_on_cpu(l)
}

/// C-157 p.2 after os-476 (session 263, `docs/C-157_MM_TC_V6_PLAN.md`): what `tools/nak/out2/mm_tc_v6.sm86.sass`
/// needs — exactly [`MM_TC_V5_NEEDS`] (the same slices, written four f16 at a time, and the same scratch).
pub const MM_TC_V6_NEEDS: Needs = MM_TC_V5_NEEDS;

/// C-157 p.2 after os-476 (session 263): the CPU stand-in for `tools/nak/out2/mm_tc_v6.sm86.sass` — `mm_tc_v5` with
/// each vector of a slice converted by the same f32 → f16 rounding and written in one store, the transposed operands
/// kept column-major and read `ColumnMajor`: the same matrices reach the same `coopMatMulAdd` chain, so the stand-in
/// is [`mm_tc_v5_on_cpu`]: blocks of 128×1×1, aligned products only (anything else REFUSED, no write).
pub fn mm_tc_v6_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v6 cere blocuri de 128x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v6: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_v5_on_cpu(l)
}

/// C-157 p.2 after session 265 (`docs/C-157_CITIRI_CONFLICTE.md`): what `tools/nak/out2/mm_tc_v7.sm86.sass` needs —
/// `mm_tc_v6`'s slices with 16 bytes of padding on every row (5 120 + 5 120 B, the larger of each operand's two
/// layouts) and the same 4 KiB scratch: 14 336 B, one barrier.
pub const MM_TC_V7_NEEDS: Needs = Needs {
    shared_bytes: 640 * 8 + 640 * 8 + 4 * 16 * 16 * 4,
    barriers: 1,
};

/// C-157 p.2 after session 265: the CPU stand-in for `tools/nak/out2/mm_tc_v7.sm86.sass` — `mm_tc_v6` with padded
/// slice rows (80 / 144 bytes). The padding is never written nor read and every fragment gets the same halves (T280),
/// so the same matrices reach the same `coopMatMulAdd` chain: the stand-in is [`mm_tc_v6_on_cpu`] (blocks of
/// 128×1×1, aligned products only, anything else REFUSED, no write).
pub fn mm_tc_v7_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v7 cere blocuri de 128x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v7: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_v6_on_cpu(l)
}

/// C-168 p.3 (session 279, `docs/C-168_V8_PLAN.md`): what `tools/nak/out2/mm_tc_v8.sm86.sass` needs — two stages of
/// the f16 slices (op(A) 128 rows and op(B) 128 rows, 16 values + 8 of padding = 48 B each): 2 × 256 × 48 = 24 576 B,
/// the per-warp output scratch reusing the stages; one barrier.
pub const MM_TC_V8_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 128) * 48,
    barriers: 1,
};

/// C-168 p.3 (session 279): what `tools/nak/out2/mm_tc_v8n.sm86.sass` needs — as [`MM_TC_V8_NEEDS`] with op(B) 64 rows:
/// 2 × 192 × 48 = 18 432 B, one barrier.
pub const MM_TC_V8N_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 64) * 48,
    barriers: 1,
};

/// C-168 p.3 (session 279): the CPU stand-in for `tools/nak/out2/mm_tc_v8.sm86.sass` — `mm_tc`'s job on 128×128 tiles
/// (blocks of 256×1×1, grid (⌈n/128⌉, ⌈m/128⌉, 1)): op(A) kept by rows and op(B) by columns in shared memory (the
/// turn done in registers), two stages, K slices of 16 in order from 0, the bias added once in f32. Every element gets
/// the same f16 values and the same chain of tensor-core steps as in `mm_tc`, so the arithmetic is
/// `gpu_compute::mm_tc::model` (a HYPOTHESIS fitted on os-335 and matched by `mm_tc` on the board). Aligned products
/// only (the 128-bit loads, [`tc_aligned`]); anything else is REFUSED (no write).
pub fn mm_tc_v8_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v8 cere blocuri de 256x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v8: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_tiles_mn_on_cpu(l, 128, 128)
}

/// C-168 p.3 (session 279): the CPU stand-in for `tools/nak/out2/mm_tc_v8n.sm86.sass` — [`mm_tc_v8_on_cpu`] on 128×64
/// tiles (128 rows, 64 columns of C): blocks of 128×1×1, grid (⌈n/64⌉, ⌈m/128⌉, 1). Same arithmetic, same refusals.
pub fn mm_tc_v8n_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v8n cere blocuri de 128x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v8n: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_tiles_mn_on_cpu(l, 128, 64)
}

/// C-168 p.3 follow-up (session 287, `docs/C-168_V8R.md`): what `tools/nak/out2/mm_tc_v8r.sm86.sass` needs — exactly
/// [`MM_TC_V8_NEEDS`] (only the order of the fragment reads inside a slice changed): 24 576 B, one barrier.
pub const MM_TC_V8R_NEEDS: Needs = MM_TC_V8_NEEDS;

/// C-168 p.3 follow-up (session 287): the CPU stand-in for `tools/nak/out2/mm_tc_v8r.sm86.sass` — `mm_tc_v8` with the
/// 4 B fragments of a slice read first and then one A fragment at a time with its 4 `hmma`. Every accumulator still
/// gets one `hmma` per slice on the same f16 values, in the same order along K, so the arithmetic is
/// [`mm_tc_v8_on_cpu`]'s (blocks of 256×1×1, 128×128 tiles, aligned products only; anything else REFUSED, no write).
pub fn mm_tc_v8r_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_v8r cere blocuri de 256x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v8r: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc_tiles_mn_on_cpu(l, 128, 128)
}

/// C-168 p.3 (session 296, `docs/C-168_P3_V9_LISTARE.md`): what the 128×128 programs `tools/nak/out2/mm_tc_v9_*.sm86.sass`
/// need — two stages of (128 + 128) rows × 80 B (32 f16 + 8 of padding), one barrier.
/// C-168 p.3 (Z3): the SM shared-memory step units the model accepts in `MIN` / `TARGET` / `MAX` (KiB / 4 + 1 of
/// 8, 16, 32, 64, 96 and 100 KiB). Which of them the board accepts is not modelled: 100 KiB (26) is NOT TESTED on it.
pub const SM_CONFIG_UNITS_KNOWN: [u32; 6] = [3, 5, 9, 17, 25, 26];

pub const MM_TC_V9_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 128) * 80,
    barriers: 1,
};

/// C-168 p.3 (session 296): what the 128×64 programs `tools/nak/out2/mm_tc_v9n_*.sm86.sass` need — two stages of
/// (128 + 64) rows × 80 B, one barrier.
pub const MM_TC_V9N_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 64) * 80,
    barriers: 1,
};

/// The checks every `mm_tc_v9*` stand-in makes before the arithmetic: the block size, the program's own TA / TB bits
/// (the program ignores the flags but BIAS — another bit pattern would be another product, so it is REFUSED, not
/// guessed), m % 128, n % `tile_n`, k % 32, the `mm_tc_v4` alignment, and a grid that covers C exactly.
fn mm_tc_v9_check(l: &Launch<'_>, threads: u32, tile_n: u32, trans: u32) -> GpuResult<()> {
    if l.block != [threads, 1, 1] || l.grid[2] != 1 {
        return Err(bad(
            "SIM: mm_tc_v9: dimensiunea blocului nu e a programului",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let k = l.mem.read_u32(base + 0x28)?;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let c = l.mem.read_u64(base + 0x10)?;
    if flags & 3 != trans || flags & !7 != 0 {
        return Err(bad(
            "SIM: mm_tc_v9: bitii TA / TB nu sunt ai programului (transpunerile sunt fixate in program)",
        ));
    }
    if m == 0 || n == 0 || k == 0 || m % 128 != 0 || n % tile_n != 0 || k % 32 != 0 || c % 4 != 0 {
        return Err(bad(
            "SIM: mm_tc_v9: produs nealiniat (m % 128, n % latimea blocului, k % 32)",
        ));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc_v9: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    if l.grid[0] != n / tile_n || l.grid[1] != m / 128 {
        return Err(bad("SIM: mm_tc_v9: grila nu e exact C (nemodelat)"));
    }
    Ok(())
}

/// C-168 p.3 (session 296): the CPU stand-ins for the six `mm_tc_v9*` programs — `mm_tc`'s job on 128×128 (v9) /
/// 128×64 (v9n) tiles after [`mm_tc_v9_check`]. Every accumulator gets the same f16 products in the same order along K
/// (the slice of 32 = two pieces of 16 in order), one f32 bias add at the end, so the arithmetic is the same
/// `gpu_compute::mm_tc::model` as [`mm_tc_v8r_on_cpu`] — a HYPOTHESIS fitted on the board for mm_tc, not a fact for v9.
pub fn mm_tc_v9_nn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 256, 128, 0)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 128)
}
/// See [`mm_tc_v9_nn_on_cpu`]; op(B) = Bᵀ.
pub fn mm_tc_v9_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 256, 128, 2)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 128)
}
/// See [`mm_tc_v9_nn_on_cpu`]; op(A) = Aᵀ.
pub fn mm_tc_v9_tn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 256, 128, 1)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 128)
}
/// See [`mm_tc_v9_nn_on_cpu`]; 128×64 blocks of 128 threads.
pub fn mm_tc_v9n_nn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 128, 64, 0)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 64)
}
/// See [`mm_tc_v9n_nn_on_cpu`]; op(B) = Bᵀ.
pub fn mm_tc_v9n_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 128, 64, 2)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 64)
}
/// See [`mm_tc_v9n_nn_on_cpu`]; op(A) = Aᵀ.
pub fn mm_tc_v9n_tn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v9_check(l, 128, 64, 1)?;
    mm_tc_tiles_mn_on_cpu(l, 128, 64)
}

/// C-168 p.3 v10, phase F1 (session 313, `docs/C-168_V10_F16_PROPUNERE.md`): what `tools/nak/out2/mm_tc_v10_nt.sm86.sass`
/// needs — exactly `mm_tc_v9_nt`'s (the shared stages were already f16): two stages of (128 + 128) rows × 80 B.
pub const MM_TC_V10_NEEDS: Needs = MM_TC_V9_NEEDS;
/// C-168 p.3 v10 (session 313): what `tools/nak/out2/mm_tc_v10n_nt.sm86.sass` needs — exactly `mm_tc_v9n_nt`'s.
pub const MM_TC_V10N_NEEDS: Needs = MM_TC_V9N_NEEDS;

/// The checks of the `mm_tc_v10*_nt` stand-ins: the block size, flags exactly TB (+ BIAS), m % 128, n % `tile_n`,
/// k % 32 (so every K-major row of A and B is a whole number of 16-byte groups of halves), A and B addresses multiples
/// of 16, C a multiple of 4, and a grid that covers C exactly. Anything else is REFUSED (no write).
fn mm_tc_v10_check(l: &Launch<'_>, threads: u32, tile_n: u32) -> GpuResult<()> {
    mm_tc_v10_check_as(l, threads, tile_n, 2)
}

/// C-168 v10 F4a (session 320): [`mm_tc_v10_check`] for the program whose transposes are `layout` (TB = `_nt`, 0 =
/// `_nn`, TA = `_tn`): the flags must be exactly `layout` (+ BIAS). Every other check is the same (m % 128 and
/// n % `tile_n` also make every stored row of a transposed operand whole 16-byte groups of halves).
fn mm_tc_v10_check_as(l: &Launch<'_>, threads: u32, tile_n: u32, layout: u32) -> GpuResult<()> {
    if l.block != [threads, 1, 1] || l.grid[2] != 1 {
        return Err(bad(
            "SIM: mm_tc_v10: dimensiunea blocului nu e a programului",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let k = l.mem.read_u32(base + 0x28)?;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & !4 != layout {
        return Err(bad(
            "SIM: mm_tc_v10: optiunile trebuie sa fie exact ale programului (+ BIAS): un singur tipar in program",
        ));
    }
    if m == 0 || n == 0 || k == 0 || m % 128 != 0 || n % tile_n != 0 || k % 32 != 0 || c % 4 != 0 {
        return Err(bad(
            "SIM: mm_tc_v10: produs nealiniat (m % 128, n % latimea blocului, k % 32)",
        ));
    }
    if a % 16 != 0 || b % 16 != 0 {
        return Err(bad("SIM: mm_tc_v10: adresele A, B nu sunt multiplu de 16"));
    }
    if l.grid[0] != n / tile_n || l.grid[1] != m / 128 {
        return Err(bad("SIM: mm_tc_v10: grila nu e exact C (nemodelat)"));
    }
    Ok(())
}

/// `n` binary16 values at `va` (little-endian), widened to f32 (exact).
fn read_f16s_as_f32(l: &Launch<'_>, va: u64, n: usize) -> GpuResult<Vec<f32>> {
    let mut raw = alloc::vec![0u8; 2 * n];
    l.mem.read(va, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|h| gpu_compute::mma::f16_to_f32(u16::from_le_bytes(*h)))
        .collect())
}

/// C-168 p.3 v10, phase F1 (session 313): the CPU stand-in for `mm_tc_v10_nt` (`tile_n` 128, 256 threads) /
/// `mm_tc_v10n_nt` (64, 128 threads) — `mm_tc_v9*_nt`'s job with A (m × k) and B (n × k) stored as **binary16**.
/// After [`mm_tc_v10_check`], the halves are widened to f32 (exact) and given to `gpu_compute::mm_tc::model` with
/// TB: its f16 rounding of an f16 value is the value itself, so every accumulator gets the same f16 products in the
/// same order as `mm_tc_v9*_nt` on the f32 operands the halves were rounded from. A half that is ∞ / NaN is REFUSED
/// (the model's range check), as `mm_tc` refuses an f32 outside ±65 504. The same HYPOTHESIS of the adder as
/// [`mm_tc_v9_nt_on_cpu`] (fitted on the board for mm_tc), not a fact for v10. SIMULARE only.
fn mm_tc_v10_arith_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::mm_tc;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let x = read_f16s_as_f32(l, a, m * k)?;
    let y = read_f16s_as_f32(l, b, n * k)?;
    let bias = if flags & mm_tc::BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let p = mm_tc::Product {
        a: &x,
        b: &y,
        bias: bias.as_deref(),
        m,
        n,
        k,
        flags,
    };
    let out = mm_tc::model(&p)
        .ok_or_else(|| bad("SIM: mm_tc_v10: intrari invalide (f16 infinit / NaN)"))?;
    l.mem.write_f32s(c, &out);
    Ok(())
}
/// See [`mm_tc_v10_arith_on_cpu`]: `mm_tc_v10_nt`, 128×128 blocks of 256 threads.
pub fn mm_tc_v10_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check(l, 256, 128)?;
    mm_tc_v10_arith_on_cpu(l)
}
/// See [`mm_tc_v10_arith_on_cpu`]: `mm_tc_v10n_nt`, 128×64 blocks of 128 threads.
pub fn mm_tc_v10n_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check(l, 128, 64)?;
    mm_tc_v10_arith_on_cpu(l)
}

/// C-168 p.3 v10 F4a (session 320): what `tools/nak/out2/mm_tc_v10{,n}_{nn,tn}.sm86.sass` need — exactly the v9
/// programs' (the transposed slices sit in the same two stages, `docs/C-168_V10_F16_PROPUNERE.md` §15).
pub const MM_TC_V10_DXDW_NEEDS: Needs = MM_TC_V9_NEEDS;
/// See [`MM_TC_V10_DXDW_NEEDS`]: the 128×64 programs.
pub const MM_TC_V10N_DXDW_NEEDS: Needs = MM_TC_V9N_NEEDS;
/// C-168 p.3 v10 F4a (session 320): the CPU stand-in for `mm_tc_v10_nn` (dX: A m × k, B stored k × n, both
/// **binary16**), 128×128 blocks of 256 threads. The same widening + `gpu_compute::mm_tc::model` as
/// [`mm_tc_v10_arith_on_cpu`] (the model reads the operands by the flags); the same HYPOTHESIS of the adder. SIMULARE.
pub fn mm_tc_v10_nn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check_as(l, 256, 128, 0)?;
    mm_tc_v10_arith_on_cpu(l)
}
/// See [`mm_tc_v10_nn_on_cpu`]: `mm_tc_v10n_nn`, 128×64 blocks of 128 threads.
pub fn mm_tc_v10n_nn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check_as(l, 128, 64, 0)?;
    mm_tc_v10_arith_on_cpu(l)
}
/// See [`mm_tc_v10_nn_on_cpu`]: `mm_tc_v10_tn` (dW: A stored k × m, B stored k × n, op(A) = Aᵀ), 128×128.
pub fn mm_tc_v10_tn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check_as(l, 256, 128, 1)?;
    mm_tc_v10_arith_on_cpu(l)
}
/// See [`mm_tc_v10_tn_on_cpu`]: `mm_tc_v10n_tn`, 128×64 blocks of 128 threads.
pub fn mm_tc_v10n_tn_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_v10_check_as(l, 128, 64, 1)?;
    mm_tc_v10_arith_on_cpu(l)
}

/// C-210 VITEZA nr. 5 step (3) (session 490, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §3): what
/// `tools/nak/out2/mm_tc_v10_tn_add.sm86.sass` needs — exactly `mm_tc_v10_tn`'s (only the ending changed).
pub const MM_TC_V10_TN_ADD_NEEDS: Needs = MM_TC_V10_DXDW_NEEDS;

/// C-210 VITEZA nr. 5 step (3) (session 490): the CPU stand-in for `mm_tc_v10_tn_add` = `mm_tc_v10_tn` whose ending
/// reads C and writes `fadd.ftz(C, v)` (the tied head's dW added straight into the accumulator). The checks of
/// `mm_tc_v10_tn` ([`mm_tc_v10_tn_on_cpu`]), plus: BIAS is REFUSED (dW has no bias); C (m · n f32) overlapping A
/// (k · m halves) or B (k · n halves) in any byte is REFUSED (a thread would read an operand another block already
/// overwrote) — nothing written. The product is [`mm_tc_v10_arith_on_cpu`]'s, then one `add_f32_ftz(old, v)` per
/// element (each thread reads only the elements it writes, before writing them). SIMULARE only.
pub fn mm_tc_v10_tn_add_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::math::add_f32_ftz;
    mm_tc_v10_check_as(l, 256, 128, 1)?;
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let m = l.mem.read_u32(base + 0x20)? as u64;
    let n = l.mem.read_u32(base + 0x24)? as u64;
    let k = l.mem.read_u32(base + 0x28)? as u64;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & 4 != 0 {
        return Err(bad("SIM: mm_tc_v10_tn_add: BIAS refuzat (dW nu are bias)"));
    }
    let hit = |x: u64, xl: u64| c < x + xl && x < c + 4 * m * n;
    if hit(a, 2 * k * m) || hit(b, 2 * k * n) {
        return Err(bad("SIM: mm_tc_v10_tn_add: C suprapus peste A sau B"));
    }
    let len = (m * n) as usize;
    let old = l.mem.read_f32s(c, len)?;
    mm_tc_v10_arith_on_cpu(l)?;
    let v = l.mem.read_f32s(c, len)?;
    let sum: Vec<f32> = old
        .iter()
        .zip(&v)
        .map(|(o, x)| add_f32_ftz(*o, *x))
        .collect();
    l.mem.write_f32s(c, &sum);
    Ok(())
}

/// C-168 p.3 (session 301, `docs/C-168_P3_DIAG_TIMP.md`): what the three diagnostic programs
/// `tools/nak/out2/mm_tc_d{1_l1,2_nosts,3_noldg}.sm86.sass` need — exactly `mm_tc_v9n_nt`'s.
pub const MM_TC_DIAG_NEEDS: Needs = MM_TC_V9N_NEEDS;

/// C-168 p.3 (session 301): the CPU stand-in for the three diagnostic programs (time-only variants of `mm_tc_v9n_nt`).
/// The checks of [`mm_tc_v9n_nt_on_cpu`]; then what the programs compute when their K step is 0 / their stores and
/// loads are skipped: every slice is the FIRST K slice, so C = `mm_tc` on A' (m × k) and B' (n × k, op(B) = Bᵀ) with
/// column 32 j + c = column c (`nvidia_ga104::mm_tc_diag::tiled_operands` makes the same operands), one f32 bias add
/// at the end. The same `gpu_compute::mm_tc::model` — a HYPOTHESIS fitted on the board for mm_tc, not a fact here.
pub fn mm_tc_diag_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::mm_tc;
    mm_tc_v9_check(l, 128, 64, 2)?;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, n * k)?;
    let tile = |v: &[f32], rows: usize| {
        let mut out = alloc::vec![0.0f32; rows * k];
        for r in 0..rows {
            for col in 0..k {
                out[r * k + col] = v[r * k + col % 32];
            }
        }
        out
    };
    let (x, y) = (tile(&x, m), tile(&y, n));
    let bias = if flags & mm_tc::BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let p = mm_tc::Product {
        a: &x,
        b: &y,
        bias: bias.as_deref(),
        m,
        n,
        k,
        flags,
    };
    let out =
        mm_tc::model(&p).ok_or_else(|| bad("SIM: mm_tc: intrari invalide (f16 sau dimensiuni)"))?;
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// C-180 step 1 (session 378, `docs/C-180_D3H_PLAN.md`): what `mm_tc_d3h` / `mm_tc_d3p` need — the same as `d3`
/// (`mm_tc_v9n_nt`'s shared memory and barrier).
pub const MM_TC_D3H_NEEDS: Needs = MM_TC_DIAG_NEEDS;

/// The C-180 stand-ins: the checks of [`mm_tc_diag_on_cpu`], the same tiled operands (every slice is the first K
/// slice), then `gpu_compute::f16sum::f16_sum_model` with `kind` (+ the f32 bias at the end). A HYPOTHESIS about the
/// tensor cores' f16 sums; a board run is judged by the bound `nvidia_ga104::mm_tc_diag::loop_ran`, not by these bits.
fn mm_tc_d3_f16_on_cpu(l: &mut Launch<'_>, kind: gpu_compute::f16sum::SumF16) -> GpuResult<()> {
    use gpu_compute::mm_tc;
    mm_tc_v9_check(l, 128, 64, 2)?;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & !(mm_tc::BIAS | mm_tc::TB) != 0 || flags & mm_tc::TB == 0 {
        return Err(bad(
            "SIM: mm_tc_d3h/d3p: doar op(B) = B transpus, fara alte fanioane",
        ));
    }
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, n * k)?;
    let tile = |v: &[f32], rows: usize| {
        let mut out = alloc::vec![0.0f32; rows * k];
        for r in 0..rows {
            for col in 0..k {
                out[r * k + col] = v[r * k + col % 32];
            }
        }
        out
    };
    let (x, y) = (tile(&x, m), tile(&y, n));
    let bias = if flags & mm_tc::BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let out = gpu_compute::f16sum::f16_sum_model(&x, &y, bias.as_deref(), m, n, k, kind)
        .ok_or_else(|| bad("SIM: mm_tc_d3h/d3p: dimensiuni invalide"))?;
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// `mm_tc_d3h` (C-180): f16 accumulators for the whole K loop. See [`mm_tc_d3_f16_on_cpu`].
pub fn mm_tc_d3h_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_d3_f16_on_cpu(l, gpu_compute::f16sum::SumF16::Whole)
}

/// `mm_tc_d3p` (C-180): f16 sums per K slice of 32, promoted into f32. See [`mm_tc_d3_f16_on_cpu`].
pub fn mm_tc_d3p_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_d3_f16_on_cpu(l, gpu_compute::f16sum::SumF16::PerSlice32)
}

/// `mm_tc_d3q128` (C-180 step 1b, session 387): f16 sums promoted into f32 once every 128 of K. See
/// [`mm_tc_d3_f16_on_cpu`]; needs [`MM_TC_D3H_NEEDS`] (the same as `d3`).
pub fn mm_tc_d3q128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_d3_f16_on_cpu(l, gpu_compute::f16sum::SumF16::Promoted(128))
}

/// `mm_tc_d3q256` (C-180 step 1b, session 387): f16 sums promoted into f32 once every 256 of K. See
/// [`mm_tc_d3_f16_on_cpu`].
pub fn mm_tc_d3q256_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_d3_f16_on_cpu(l, gpu_compute::f16sum::SumF16::Promoted(256))
}

/// C-165 after os-416 (session 220): what `tools/nak/out2/mm_tc128.sm86.sass` needs — the f16 slices of op(A)
/// (128×32) and op(B) (32×128) plus one 16×16 f32 scratch per subgroup (8 of them): 8 + 8 + 8 KiB, one barrier.
pub const MM_TC128_NEEDS: Needs = Needs {
    shared_bytes: (128 * 32 + 32 * 128) * 2 + 8 * 16 * 16 * 4,
    barriers: 1,
};

/// C-165 after os-416 (session 220): the CPU stand-in for `tools/nak/out2/mm_tc128.sm86.sass` — `mm_tc`'s job,
/// cbuf0 and arithmetic (every element: the same chain of tensor-core steps, K in steps of 16 in order from 0, then
/// one f32 add of the bias) on 128×128 tiles: blocks of 256×1×1, grid (⌈n/128⌉, ⌈m/128⌉, 1). The arithmetic is the
/// same `gpu_compute::mm_tc::model` as [`mm_tc_on_cpu`] — a HYPOTHESIS fitted on os-335, not a fact.
pub fn mm_tc128_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc128 cere blocuri de 256x1x1"));
    }
    mm_tc_tiles_on_cpu(l, 128)
}

/// C-157 p.2 (session 231, `docs/C-157_P2_MM_TC128_V4.md`): what `tools/nak/out2/mm_tc128_v4.sm86.sass` needs —
/// exactly `mm_tc128`'s shared memory and one barrier (the 128-bit loads read ahead land in registers).
pub const MM_TC128_V4_NEEDS: Needs = MM_TC128_NEEDS;

/// C-157 p.2 (session 231): the CPU stand-in for `tools/nak/out2/mm_tc128_v4.sm86.sass` — `mm_tc128` with the next
/// K-slice read ahead in 128-bit global loads (as `mm_tc_v4`). Valid only for aligned products (the same rule as
/// [`mm_tc_v4_on_cpu`]); anything else is REFUSED (no write) instead of guessed. For aligned products the values
/// copied to shared memory are `mm_tc128`'s (T237), so the stand-in is [`mm_tc128_on_cpu`].
pub fn mm_tc128_v4_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc128_v4 cere blocuri de 256x1x1"));
    }
    if !tc_aligned(l)? {
        return Err(bad(
            "SIM: mm_tc128_v4: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ));
    }
    mm_tc128_on_cpu(l)
}

/// The alignment rule of the 128-bit programs (`mm_tc_v4`, `mm_tc128_v4`), read from cbuf0 as the board would see it.
fn tc_aligned(l: &Launch<'_>) -> GpuResult<bool> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let k = l.mem.read_u32(base + 0x28)?;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let a_row = if flags & 1 != 0 { m } else { k };
    let b_row = if flags & 2 != 0 { k } else { n };
    Ok(a_row.is_multiple_of(4)
        && b_row.is_multiple_of(4)
        && a.is_multiple_of(16)
        && b.is_multiple_of(16))
}

/// B1 step 3 (session 225, `docs/B1_MM_S8.md`): what `tools/nak/out2/mm_s8.sm86.sass` needs — the i8 slices of
/// op(A) (128×32) and op(B) (32×128) plus one 16×16 i32 scratch per subgroup (8 of them): 4 + 4 + 8 KiB, one barrier.
pub const MM_S8_NEEDS: Needs = Needs {
    shared_bytes: 128 * 32 + 32 * 128 + 8 * 16 * 16 * 4,
    barriers: 1,
};

/// B1 step 3 (session 225): the CPU stand-in for `tools/nak/out2/mm_s8.sm86.sass` (second NAK tool, Mesa 26.3.1;
/// `imma.m16n8k32.i8.i8`): `C = op(A)·op(B) (+ bias)` with A, B in i8 and C, bias in i32. cbuf0 as `mm_tc`
/// (a/b/c/bias at 0x700/0x708/0x710/0x718, m/n/k/flags at 0x720/0x724/0x728/0x72c, flags TA/TB/BIAS); blocks of
/// 256×1×1, grid (⌈n/128⌉, ⌈m/128⌉, 1). The arithmetic is `gpu_compute::mma_s8::mm_s8_wrap`: exact whenever the
/// result fits in i32, in any order (integers); the wrap on overflow is a HYPOTHESIS, not a fact.
pub fn mm_s8_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_s8 cere blocuri de 256x1x1"));
    }
    mm_s8_arith_on_cpu(l)
}

/// C-169 I3 (session 309, `docs/C-169_I3_MM_S8_V9.md`): what `tools/nak/out2/mm_s8_v9_nt.sm86.sass` needs — two stages
/// of (128 + 128) rows × 80 B (64 int8 + 16 of padding), one barrier (v9's geometry).
pub const MM_S8_V9_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 128) * 80,
    barriers: 1,
};

/// C-169 I3: what `tools/nak/out2/mm_s8_v9n_nt.sm86.sass` needs — two stages of (128 + 64) rows × 80 B, one barrier.
pub const MM_S8_V9N_NEEDS: Needs = Needs {
    shared_bytes: 2 * (128 + 64) * 80,
    barriers: 1,
};

/// The checks of the `mm_s8_v9*_nt` stand-ins before the arithmetic: the block size, flags exactly TB (+ BIAS) — the
/// program has one layout, both operands K-major, so any other bit pattern would be another product and is REFUSED —,
/// m % 128, n % `tile_n`, k % 64 (all non-zero), A / B / C (and the bias when used) at multiples of 16, a grid that
/// covers C exactly.
fn mm_s8_v9_check(l: &Launch<'_>, threads: u32, tile_n: u32) -> GpuResult<()> {
    mm_s8_v9_check_grid(l, threads, tile_n, true)
}

/// [`mm_s8_v9_check`]; `exact_grid = false` leaves the grid to the caller (the persistent program, §70).
fn mm_s8_v9_check_grid(
    l: &Launch<'_>,
    threads: u32,
    tile_n: u32,
    exact_grid: bool,
) -> GpuResult<()> {
    if l.block != [threads, 1, 1] || l.grid[2] != 1 {
        return Err(bad(
            "SIM: mm_s8_v9: dimensiunea blocului nu e a programului",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let k = l.mem.read_u32(base + 0x28)?;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & 3 != 2 || flags & !7 != 0 {
        return Err(bad(
            "SIM: mm_s8_v9: optiunile trebuie sa fie exact TB (+ BIAS): un singur tipar in program",
        ));
    }
    if m == 0 || n == 0 || k == 0 || m % 128 != 0 || n % tile_n != 0 || k % 64 != 0 {
        return Err(bad(
            "SIM: mm_s8_v9: produs nealiniat (m % 128, n % latimea blocului, k % 64)",
        ));
    }
    if a % 16 != 0 || b % 16 != 0 || c % 16 != 0 || (flags & 4 != 0 && bias % 16 != 0) {
        return Err(bad("SIM: mm_s8_v9: adrese nealiniate (multiplu de 16)"));
    }
    if exact_grid && (l.grid[0] != n / tile_n || l.grid[1] != m / 128) {
        return Err(bad("SIM: mm_s8_v9: grila nu e exact C (nemodelat)"));
    }
    Ok(())
}

/// C-169 I3 (session 309): the CPU stand-in for `mm_s8_v9_nt` (128×128 blocks of 256 threads): after
/// [`mm_s8_v9_check`], `mm_s8`'s arithmetic (`gpu_compute::mma_s8::mm_s8_wrap`, TB): integer sums do not depend on how
/// K is split or ordered, so the program's slices of 64 give the oracle's bits while the result fits in i32.
pub fn mm_s8_v9_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_s8_v9_check(l, 256, 128)?;
    mm_s8_arith_on_cpu(l)
}

/// See [`mm_s8_v9_nt_on_cpu`]; 128×64 blocks of 128 threads.
pub fn mm_s8_v9n_nt_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_s8_v9_check(l, 128, 64)?;
    mm_s8_arith_on_cpu(l)
}

// --- C-169 leg I, "8 bits in the step" (session 312, `docs/C-169_PAS_8BITI_PLAN.md`) ---------------------------

/// What `q8_rows` needs: 8 floats of shared memory (the per-warp maxima), one barrier.
pub const Q8_ROWS_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};
/// What `q8_cols_t` needs: 64 floats of shared memory (the column scales), one barrier.
pub const Q8_COLS_T_NEEDS: Needs = Needs {
    shared_bytes: 256,
    barriers: 1,
};
/// What `q8_cols_t_v2` (C-169 S2b) needs: the 64 scales + the 64 × 64 int8 block (17 words per column), one
/// barrier. Its CPU stand-in is [`q8_cols_t_on_cpu`]: the same arithmetic, the same bits.
pub const Q8_COLS_T_V2_NEEDS: Needs = Needs {
    shared_bytes: 4608,
    barriers: 1,
};

fn q8_f32s(l: &Launch<'_>, va: u64, len: usize) -> GpuResult<Vec<f32>> {
    let mut raw = alloc::vec![0u8; 4 * len];
    l.mem.read(va, &mut raw)?;
    Ok(raw
        .chunks(4)
        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

fn q8_write_f32s(l: &mut Launch<'_>, va: u64, v: &[f32]) {
    let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    l.mem.write(va, &raw);
}

/// The common checks: 256×1×1 blocks, the group base (cbuf0 0x0) at 0, the exact grid, no refused size.
fn q8_check(l: &Launch<'_>, grid: [u32; 3], what: &'static str) -> GpuResult<u64> {
    if l.block != [256, 1, 1] {
        return Err(bad(what));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    if l.grid != grid {
        return Err(bad("SIM: q8: grila nu e exact cea a programului"));
    }
    Ok(l.cbuf0 + MMA16_PUSH_BASE)
}

/// The CPU stand-in for `tools/nak/out2/q8_rows.sm86.sass`: one block per row, `q [rows, cols]` int8 and `s [rows]`
/// = `gpu_compute::q8_step::quantize_rows_gpu_order` with the reciprocal correctly rounded (`ulps` = 0; the tests of
/// that module show the same bits for ±2 ulps). cols % 4, x at 16 bytes, q and s at 4; otherwise REFUSED.
pub fn q8_rows_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let (x, q, s) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 8)?,
        l.mem.read_u64(base + 16)?,
    );
    let cols = l.mem.read_u32(base + 24)? as usize;
    let rows = l.grid[0] as usize;
    q8_check(
        l,
        [rows as u32, 1, 1],
        "SIM: q8_rows cere blocuri de 256x1x1",
    )?;
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(4)
        || !x.is_multiple_of(16)
        || !q.is_multiple_of(4)
        || !s.is_multiple_of(4)
    {
        return Err(bad("SIM: q8_rows: marimi sau adrese nealiniate"));
    }
    let xv = q8_f32s(l, x, rows * cols)?;
    let r = gpu_compute::q8_step::quantize_rows_gpu_order(&xv, rows, cols, 0)?;
    let qb: Vec<u8> = r.q.iter().map(|v| *v as u8).collect();
    l.mem.write(q, &qb);
    q8_write_f32s(l, s, &r.s);
    Ok(())
}

// --- C-169 §75 (session 370): the row programs with ONE WARP PER ROW (`ln_fwd_q8_w`, `q8_rows_w`) ---

use gpu_compute::math::{add_f32_ftz, ftz};

/// C-169 §75: what `ln_fwd_q8_w.sm86.sass` / `q8_rows_w.sm86.sass` need — no shared memory, no barrier.
pub const ROWS_W_NEEDS: Needs = Needs {
    shared_bytes: 0,
    barriers: 0,
};

fn warp_add_bfly(v: &mut [f32; 32]) {
    for m in [16usize, 8, 4, 2, 1] {
        let b = *v;
        for (l, vl) in v.iter_mut().enumerate() {
            *vl = add_f32_ftz(b[l], b[l ^ m]);
        }
    }
}

fn warp_max_bfly(v: &mut [f32; 32]) {
    for m in [16usize, 8, 4, 2, 1] {
        let b = *v;
        for (l, vl) in v.iter_mut().enumerate() {
            *vl = b[l].max(b[l ^ m]);
        }
    }
}

/// One row of `tools/nak/ln_fwd_q8_w.comp` modelled LANE BY LANE (C-169 §75): lane l holds x[l + 32i]
/// (i < n = c / 32), makes the 8 chains i = w, w + 8, w + 16, w + 24 from 0.0, the 5 butterfly steps on each chain,
/// then W0 + … + W7 in order; every lane keeps its own μ / rstd / scale (they come out equal, the model does not
/// assume it). The rounded row is packed as the program packs it: word 32r + l takes, for byte b, the value lane
/// (4l + b) % 32 holds in its register 4r + l / 8. Returns (y, μ, rstd, q bytes in memory order, s) — lane 0's
/// μ / rstd / s, as lane 0 writes them. Needs c % 128 == 0, 0 < c ≤ 1024 (checked by the caller).
pub fn ln_fwd_q8_w_row(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    inv_c: f32,
    eps: f32,
) -> (Vec<f32>, f32, f32, Vec<u8>, f32) {
    let c = x.len();
    let n = c / 32;
    let mul = |a: f32, b: f32| ftz(ftz(a) * ftz(b));
    let v = |l: usize, i: usize| x[l + 32 * i];
    // first sum
    let mut chains = [[0.0f32; 32]; 8];
    for (w, ch) in chains.iter_mut().enumerate() {
        for (l, s) in ch.iter_mut().enumerate() {
            *s = (0..4)
                .map(|j| w + 8 * j)
                .filter(|i| *i < n)
                .fold(0.0f32, |s, i| add_f32_ftz(s, v(l, i)));
        }
        warp_add_bfly(ch);
    }
    let mu: [f32; 32] = core::array::from_fn(|l| {
        let r = (1..8).fold(chains[0][l], |r, w| add_f32_ftz(r, chains[w][l]));
        mul(r, inv_c)
    });
    // second sum
    for (w, ch) in chains.iter_mut().enumerate() {
        for (l, s) in ch.iter_mut().enumerate() {
            *s = (0..4)
                .map(|j| w + 8 * j)
                .filter(|i| *i < n)
                .fold(0.0f32, |q, i| {
                    let d = add_f32_ftz(v(l, i), -mu[l]);
                    gpu_compute::math::fma_f32_ftz(d, d, q)
                });
        }
        warp_add_bfly(ch);
    }
    let rs: [f32; 32] = core::array::from_fn(|l| {
        let r = (1..8).fold(chains[0][l], |r, w| add_f32_ftz(r, chains[w][l]));
        ftz(1.0 / gpu_compute::math::sqrt(gpu_compute::math::fma_f32_ftz(r, inv_c, eps)))
    });
    // y and its maximum
    let mut y = alloc::vec![0.0f32; c];
    let mut m = [0.0f32; 32];
    for (l, ml) in m.iter_mut().enumerate() {
        for i in 0..n {
            let k = l + 32 * i;
            let yk = gpu_compute::math::fma_f32_ftz(
                mul(add_f32_ftz(v(l, i), -mu[l]), rs[l]),
                gamma[k],
                beta[k],
            );
            y[k] = yk;
            *ml = ml.max(yk.abs());
        }
    }
    warp_max_bfly(&mut m);
    let sc: [f32; 32] = core::array::from_fn(|l| gpu_compute::q8_step::scale_gpu_order(m[l], 0));
    let qi = |l: usize, i: usize| {
        gpu_compute::q8_step::round_q(gpu_compute::q8_step::div_gpu(y[l + 32 * i], sc[l], 0))
    };
    // the packing through shuffles
    let mut q = alloc::vec![0u8; c];
    for r in 0..n / 4 {
        for l in 0..32 {
            let g = l >> 3;
            for b in 0..4 {
                let src = (4 * l + b) & 31;
                q[4 * (32 * r + l) + b] = qi(src, 4 * r + g) as u8;
            }
        }
    }
    (y, mu[0], rs[0], q, sc[0])
}

/// The CPU stand-in for C-169 §75's `ln_fwd_q8_w.sm86.sass` (`tools/nak/ln_fwd_q8_w.comp`): blocks of 32×1×1 (one warp
/// per row), grid = rows, the cbuf of `ln_fwd_q8` (cbuf0 + 0x700: x/γ/β/y/μ/rstd/q/s, c at 0x740, 1/c at 0x744, ε at
/// 0x748). Every row is [`ln_fwd_q8_w_row`] (lane by lane). c % 128, c ≤ 1024, every address at 4 bytes, q / s apart
/// from each other and from the other buffers; otherwise REFUSED before anything is written.
pub fn ln_fwd_q8_w_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: ln_fwd_q8_w cere blocuri de 32x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let mut va = [0u64; 8];
    for (i, v) in va.iter_mut().enumerate() {
        *v = l.mem.read_u64(base + 8 * i as u64)?;
    }
    let [x, gm, bt, y, mu, rs, q, s] = va;
    let c = l.mem.read_u32(base + 0x40)? as usize;
    let inv_c = f32::from_bits(l.mem.read_u32(base + 0x44)?);
    let eps = f32::from_bits(l.mem.read_u32(base + 0x48)?);
    if c == 0 {
        return Ok(()); // the program returns at once
    }
    let rows = l.grid[0] as usize;
    let (r64, c64) = (rows as u64, c as u64);
    let others = [
        (x, 4 * r64 * c64),
        (gm, 4 * c64),
        (bt, 4 * c64),
        (y, 4 * r64 * c64),
        (mu, 4 * r64),
        (rs, 4 * r64),
    ];
    let (qr, sr) = ((q, r64 * c64), (s, 4 * r64));
    if rows == 0
        || !c.is_multiple_of(128)
        || c > 1024
        || va.iter().any(|a| *a == 0 || !a.is_multiple_of(4))
        || ranges_overlap(qr.0, qr.1, sr.0, sr.1)
        || others
            .iter()
            .any(|o| ranges_overlap(qr.0, qr.1, o.0, o.1) || ranges_overlap(sr.0, sr.1, o.0, o.1))
    {
        return Err(bad(
            "SIM: ln_fwd_q8_w: c > 1024 / nemultiplu de 128, adrese nealiniate sau suprapuse",
        ));
    }
    let gamma = l.mem.read_f32s(gm, c)?;
    let beta = l.mem.read_f32s(bt, c)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let xr = l.mem.read_f32s(x + 4 * (row * c) as u64, c)?;
        out.push(ln_fwd_q8_w_row(&xr, &gamma, &beta, inv_c, eps));
    }
    for (row, (yr, m, sd, qb, sc)) in out.iter().enumerate() {
        let off = (row * c) as u64;
        l.mem.write_f32s(y + 4 * off, yr);
        l.mem.write_u32(mu + 4 * row as u64, m.to_bits());
        l.mem.write_u32(rs + 4 * row as u64, sd.to_bits());
        l.mem.write(q + off, qb);
        l.mem.write_u32(s + 4 * row as u64, sc.to_bits());
    }
    Ok(())
}

/// The CPU stand-in for C-169 §75's `q8_rows_w.sm86.sass` (`tools/nak/q8_rows_w.comp`): blocks of 32×1×1 (one warp per
/// row), grid = rows, the cbuf of `q8_rows` (x, q, s, cols). Modelled lane by lane: lane l takes the vec4s
/// l + 32r of its row, its own maximum, then the maximum over the warp (any order), the scale and the words as
/// `q8_rows`. cols % 4, cols ≤ 3 072, x at 16 bytes, q / s at 4; otherwise REFUSED before anything is written.
pub fn q8_rows_w_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 {
        return Err(bad(
            "SIM: q8_rows_w cere blocuri de 32x1x1, grila = randuri",
        ));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let (x, q, s) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 8)?,
        l.mem.read_u64(base + 16)?,
    );
    let cols = l.mem.read_u32(base + 24)? as usize;
    let rows = l.grid[0] as usize;
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(4)
        || cols > 3072
        || !x.is_multiple_of(16)
        || !q.is_multiple_of(4)
        || !s.is_multiple_of(4)
    {
        return Err(bad(
            "SIM: q8_rows_w: marimi sau adrese nealiniate, cols > 3072",
        ));
    }
    let xv = q8_f32s(l, x, rows * cols)?;
    let w = cols / 4;
    let mut qb = alloc::vec![0u8; rows * cols];
    let mut sv = alloc::vec![0f32; rows];
    for row in 0..rows {
        let xr = &xv[row * cols..(row + 1) * cols];
        let mut m = [0.0f32; 32];
        for (lane, ml) in m.iter_mut().enumerate() {
            for i in (lane..w).step_by(32) {
                let a = |j: usize| ftz(xr[4 * i + j]).abs();
                *ml = ml.max(a(0).max(a(1)).max(a(2).max(a(3))));
            }
        }
        let mx = m.iter().fold(0.0f32, |a, b| a.max(*b));
        let sc = gpu_compute::q8_step::scale_gpu_order(mx, 0);
        for (o, v) in qb[row * cols..(row + 1) * cols].iter_mut().zip(xr) {
            *o = gpu_compute::q8_step::round_q(gpu_compute::q8_step::div_gpu(*v, sc, 0)) as u8;
        }
        sv[row] = sc;
    }
    l.mem.write(q, &qb);
    q8_write_f32s(l, s, &sv);
    Ok(())
}

/// The CPU stand-in for `q8_colmax.sm86.sass`: `part[g, c] = max |x[r, c]|` (flushed) over rows 64g … 64g + 63.
pub fn q8_colmax_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let (x, part) = (l.mem.read_u64(base)?, l.mem.read_u64(base + 8)?);
    let rows = l.mem.read_u32(base + 16)? as usize;
    let cols = l.mem.read_u32(base + 20)? as usize;
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(64)
        || !x.is_multiple_of(4)
        || !part.is_multiple_of(4)
    {
        return Err(bad("SIM: q8_colmax: marimi sau adrese nealiniate"));
    }
    q8_check(
        l,
        [cols.div_ceil(256) as u32, (rows / 64) as u32, 1],
        "SIM: q8_colmax cere blocuri de 256x1x1",
    )?;
    let xv = q8_f32s(l, x, rows * cols)?;
    let mut p = alloc::vec![0f32; rows / 64 * cols];
    for (g, chunk) in xv.chunks(64 * cols).enumerate() {
        for c in 0..cols {
            p[g * cols + c] = (0..64).fold(0f32, |m, r| {
                m.max(gpu_compute::math::ftz(chunk[r * cols + c]).abs())
            });
        }
    }
    q8_write_f32s(l, part, &p);
    Ok(())
}

/// What `q8_rows_cm` (C-169 S5-B) needs: the 3 072 column maxima (as bits) in shared memory, one barrier.
pub const Q8_ROWS_CM_NEEDS: Needs = Needs {
    shared_bytes: 12_288,
    barriers: 1,
};

/// The CPU stand-in for `q8_rows_cm.sm86.sass` (C-169 S5-B, `docs/C-169_PAS_8BITI_PLAN.md` §43): one block per 64
/// rows of x [rows, cols]; writes what [`q8_rows_on_cpu`] writes (`q`, `s`: `quantize_rows_gpu_order`, `ulps` = 0) AND
/// what [`q8_colmax_on_cpu`] writes (`part[g, c]` = max |x[r, c]|, flushed, over rows 64g … 64g + 63). The program
/// takes the column maximum with `atomicMax` on the bits of |x| (0 below the smallest normal): for values ≥ +0 that are
/// not NaN the bit order is the number order, so the maximum is the same. Push constants: x, q, s, part (u64), cols
/// (u32 at 0x20). cols % 128, cols ≤ 3 072, x at 16 bytes, q / s / part at 4; otherwise REFUSED.
pub fn q8_rows_cm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let (x, q, s, part) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 8)?,
        l.mem.read_u64(base + 16)?,
        l.mem.read_u64(base + 24)?,
    );
    let cols = l.mem.read_u32(base + 32)? as usize;
    let rows = 64 * l.grid[0] as usize;
    q8_check(
        l,
        [(rows / 64) as u32, 1, 1],
        "SIM: q8_rows_cm cere blocuri de 256x1x1",
    )?;
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(128)
        || cols > 3072
        || !x.is_multiple_of(16)
        || !q.is_multiple_of(4)
        || !s.is_multiple_of(4)
        || !part.is_multiple_of(4)
    {
        return Err(bad("SIM: q8_rows_cm: marimi sau adrese nealiniate"));
    }
    let xv = q8_f32s(l, x, rows * cols)?;
    let r = gpu_compute::q8_step::quantize_rows_gpu_order(&xv, rows, cols, 0)?;
    let mut p = alloc::vec![0f32; rows / 64 * cols];
    for (g, chunk) in xv.chunks(64 * cols).enumerate() {
        for c in 0..cols {
            let m = (0..64)
                .map(|r| {
                    let b = chunk[r * cols + c].to_bits() & 0x7fff_ffff;
                    if b < 0x0080_0000 { 0 } else { b }
                })
                .max()
                .unwrap_or(0);
            p[g * cols + c] = f32::from_bits(m);
        }
    }
    let qb: Vec<u8> = r.q.iter().map(|v| *v as u8).collect();
    l.mem.write(q, &qb);
    q8_write_f32s(l, s, &r.s);
    q8_write_f32s(l, part, &p);
    Ok(())
}

/// The CPU stand-in for `q8_cols_t.sm86.sass`: the column scales from the partial maxima (`scale_gpu_order`, `ulps` =
/// 0), `q [cols, rows]` = round(x[r, c] / s[c]) with the GPU division, `s [cols]`.
pub fn q8_cols_t_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_cols_t_with(l, |pv, cols, ng, c| {
        (0..ng).fold(0f32, |m, g| m.max(pv[g * cols + c]))
    })
}

/// What `q8_cols_t_v3` (C-169 S2c) needs: the same 4 608 B as v2 (the 256 group maxima reuse the first 256 words of
/// the int8 block), one barrier resource. Its CPU stand-in is [`q8_cols_t_v3_on_cpu`].
pub const Q8_COLS_T_V3_NEEDS: Needs = Needs {
    shared_bytes: 4608,
    barriers: 1,
};

/// The maximum of the `ng` partial maxima of column `c` (`pv[g * cols + c]`) in the order of `q8_cols_t_v3.comp`
/// (C-169 S2c): group `j` (0..3) takes `g = j, j + 4, …`, four loads per turn (`max(m, max(max(a, b), max(d, e)))`)
/// and then one at a time, starting from 0; then `max(max(m0, m1), max(m2, m3))`. The partials are all >= +0 and
/// never NaN (`q8_colmax`), so this equals the running maximum of v1 / v2 bit for bit; T355 checks it.
pub fn q8_colmax_v3_order(pv: &[f32], cols: usize, ng: usize, c: usize) -> f32 {
    let mut gm = [0f32; 4];
    for (j, gmj) in gm.iter_mut().enumerate() {
        let mut m = 0f32;
        let mut g = j;
        while g + 12 < ng {
            let (a, b, d, e) = (
                pv[g * cols + c],
                pv[(g + 4) * cols + c],
                pv[(g + 8) * cols + c],
                pv[(g + 12) * cols + c],
            );
            m = m.max(a.max(b).max(d.max(e)));
            g += 16;
        }
        while g < ng {
            m = m.max(pv[g * cols + c]);
            g += 4;
        }
        *gmj = m;
    }
    gm[0].max(gm[1]).max(gm[2].max(gm[3]))
}

/// The CPU stand-in for `q8_cols_t_v3.sm86.sass` (C-169 S2c): [`q8_cols_t_on_cpu`] with the column maximum taken in
/// v3's order ([`q8_colmax_v3_order`]); the rounding and the transposed copy are the same arithmetic.
pub fn q8_cols_t_v3_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_cols_t_with(l, q8_colmax_v3_order)
}

// --- C-173 (1b), `docs/C-169_PAS_8BITI_PLAN.md` §51-§52 (session 351): the int8 copies of ALL the weight matrices in
// three launches (`q8_wmax`, `q8_wscale`, `q8_wq`) driven by one table of 64-byte entries -----------------------------

/// What `q8_wmax` needs: the 8 × 128 column maxima of the warps (4 KiB), one barrier.
pub const Q8_WMAX_NEEDS: Needs = Needs {
    shared_bytes: 4096,
    barriers: 1,
};
/// What `q8_wq` needs: the 64 × 17 words of the transposed block (4 352 B), one barrier.
pub const Q8_WQ_NEEDS: Needs = Needs {
    shared_bytes: 4352,
    barriers: 1,
};

/// One entry of the table of `q8_wtab.glsl`, read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8WEntry {
    pub w: u64,
    pub q_rows: u64,
    pub s_rows: u64,
    pub q_cols: u64,
    pub s_cols: u64,
    pub n: u32,
    pub k: u32,
    /// First block in `q8_wmax`, `q8_wscale`, `q8_wq`.
    pub first: [u32; 3],
    /// Where its partial maxima start in `part` (floats).
    pub pofs: u32,
}

/// The blocks of one matrix in each of the three programs (`q8_wmax`: 64 × 128 tiles, `q8_wscale`: 256 rows or
/// columns, `q8_wq`: 64 × 64 tiles).
pub fn q8_w_blocks(n: u32, k: u32) -> [u32; 3] {
    [
        (n / 64) * (k / 128),
        (n + k).div_ceil(256),
        (n / 64) * (k / 64),
    ]
}

/// The floats of partial maxima of one matrix: [n, k/128] for the rows, then [n/64, k] for the columns.
pub fn q8_w_part_floats(n: u32, k: u32) -> u64 {
    u64::from(n) * u64::from(k / 128) + u64::from(n / 64) * u64::from(k)
}

/// Reads the push constants `{ tab, part, count, blocks }` and the table, and checks everything the three programs
/// assume (REFUSED otherwise, nothing written): 256×1×1 blocks, grid = `blocks` = the sum of the matrices' blocks for
/// program `prog` (0 / 1 / 2), each entry's first block = the sum before it (the programs' binary search needs it),
/// n % 64, k % 128, W at 16 bytes, the copies, scales and table at 4 / 16, the partial areas one after the other.
fn q8_w_table(l: &Launch<'_>, prog: usize, what: &'static str) -> GpuResult<(u64, Vec<Q8WEntry>)> {
    q8_w_table_pm(l, prog, false, what)
}

/// Bit 31 of `pofs` (C-169 §77): the entry's partials were made by its producer (`*_pm` programs).
pub const Q8_PM_BIT: u32 = 1 << 31;

/// Floats of the partials a producer writes for an entry [n, k] (C-169 §77): [n, k/64] rows, then [n/64, k] columns.
pub fn q8_w_pm_part_floats(n: u32, k: u32) -> u64 {
    u64::from(n) * u64::from(k / 64) + u64::from(n / 64) * u64::from(k)
}

/// [`q8_w_table`]; `pm_ok` (C-169 §77): entries with [`Q8_PM_BIT`] in `pofs` are accepted — they add no `q8_wmax`
/// block, their partial area (the low 31 bits, [`q8_w_pm_part_floats`] floats) overlaps neither the others' partials
/// nor another moved area, and the others' `pofs` are numbered without them. Without `pm_ok` such an entry is REFUSED
/// (the program would misread it).
fn q8_w_table_pm(
    l: &Launch<'_>,
    prog: usize,
    pm_ok: bool,
    what: &'static str,
) -> GpuResult<(u64, Vec<Q8WEntry>)> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let tab = l.mem.read_u64(base)?;
    let part = l.mem.read_u64(base + 8)?;
    let count = l.mem.read_u32(base + 16)? as usize;
    let blocks = l.mem.read_u32(base + 20)?;
    q8_check(l, [blocks, 1, 1], what)?;
    if count == 0 || blocks == 0 || !tab.is_multiple_of(16) || !part.is_multiple_of(4) {
        return Err(bad("SIM: q8_w*: tabel gol sau adrese nealiniate"));
    }
    let mut v = Vec::with_capacity(count);
    let mut sum = [0u32; 3];
    let mut pofs = 0u64;
    let mut moved_areas: Vec<(u64, u64)> = Vec::new();
    for e in 0..count {
        let at = tab + 64 * e as u64;
        let u = |o: u64| l.mem.read_u32(at + o);
        let d = |o: u64| l.mem.read_u64(at + o);
        let x = Q8WEntry {
            w: d(0)?,
            q_rows: d(8)?,
            s_rows: d(16)?,
            q_cols: d(24)?,
            s_cols: d(32)?,
            n: u(40)?,
            k: u(44)?,
            first: [u(48)?, u(52)?, u(56)?],
            pofs: u(60)?,
        };
        if x.n == 0
            || x.k == 0
            || !x.n.is_multiple_of(64)
            || !x.k.is_multiple_of(128)
            || !x.w.is_multiple_of(16)
            || [x.q_rows, x.s_rows, x.q_cols, x.s_cols]
                .iter()
                .any(|a| !a.is_multiple_of(4))
        {
            return Err(bad("SIM: q8_w*: o matrice nealiniata in tabel"));
        }
        let moved = x.pofs & Q8_PM_BIT != 0;
        if moved && !pm_ok {
            return Err(bad(
                "SIM: q8_w*: intrare cu partialele producatorului (bitul 31) pentru un program care nu le citeste",
            ));
        }
        if x.first != sum || (!moved && u64::from(x.pofs) != pofs) {
            return Err(bad(
                "SIM: q8_w*: primul bloc sau locul partialelor nu e suma celor dinainte",
            ));
        }
        let mut b = q8_w_blocks(x.n, x.k);
        if moved {
            b[0] = 0;
            moved_areas.push((
                u64::from(x.pofs & !Q8_PM_BIT),
                q8_w_pm_part_floats(x.n, x.k),
            ));
        }
        for i in 0..3 {
            sum[i] = sum[i]
                .checked_add(b[i])
                .ok_or(bad("SIM: q8_w*: prea multe blocuri"))?;
        }
        if !moved {
            pofs += q8_w_part_floats(x.n, x.k);
        }
        if pofs > u64::from(u32::MAX) {
            return Err(bad("SIM: q8_w*: partialele trec de 2^32 valori"));
        }
        v.push(x);
    }
    if sum[prog] != blocks {
        return Err(bad("SIM: q8_w*: grila nu e suma blocurilor din tabel"));
    }
    moved_areas.push((0, pofs));
    for (i, a) in moved_areas.iter().enumerate() {
        for b in &moved_areas[i + 1..] {
            if a.1 != 0 && b.1 != 0 && a.0 < b.0 + b.1 && b.0 < a.0 + a.1 {
                return Err(bad(
                    "SIM: q8_w*: partialele producatorului peste alte partiale",
                ));
            }
        }
    }
    if moved_areas.iter().any(|a| a.0 + a.1 > u64::from(Q8_PM_BIT)) {
        return Err(bad("SIM: q8_w*: partialele producatorului trec de 2^31"));
    }
    Ok((part, v))
}

fn q8_abs_ftz(v: f32) -> f32 {
    gpu_compute::math::ftz(v).abs()
}

/// The CPU stand-in for `q8_wmax.sm86.sass` (C-173 (1b)): for every matrix of the table, the partial row maxima
/// `rp[r, j]` = max |W[r, 128 j .. 128 j + 127]| and the partial column maxima `cp[g, c]` = max |W[64 g .. 64 g + 63, c]|
/// (flushed below the smallest normal, as `q8_colmax_on_cpu`), at `part + 4 pofs`. Maxima of values ≥ +0, not NaN: the
/// order of the program (`subgroupMax`, the 8 warps in shared memory) gives the same bits.
pub fn q8_wmax_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let (part, tab) = q8_w_table_pm(l, 0, true, "SIM: q8_wmax cere blocuri de 256x1x1")?;
    // C-169 §77: an entry with Q8_PM_BIT has no block here (its producer made its partials)
    for x in tab.into_iter().filter(|x| x.pofs & Q8_PM_BIT == 0) {
        let (n, k) = (x.n as usize, x.k as usize);
        let kt = k / 128;
        let w = q8_f32s(l, x.w, n * k)?;
        let mut p = alloc::vec![0f32; n * kt + n / 64 * k];
        for r in 0..n {
            for j in 0..kt {
                p[r * kt + j] = w[r * k + 128 * j..r * k + 128 * j + 128]
                    .iter()
                    .fold(0f32, |m, v| m.max(q8_abs_ftz(*v)));
            }
        }
        for g in 0..n / 64 {
            for c in 0..k {
                p[n * kt + g * k + c] =
                    (0..64).fold(0f32, |m, r| m.max(q8_abs_ftz(w[(64 * g + r) * k + c])));
            }
        }
        q8_write_f32s(l, part + 4 * u64::from(x.pofs), &p);
    }
    Ok(())
}

/// The CPU stand-in for `q8_wscale.sm86.sass` (C-173 (1b)): `s_rows[r]` = `scale_gpu_order(max_j rp[r, j])`,
/// `s_cols[c]` = `scale_gpu_order(max_g cp[g, c])` (`ulps` = 0) for every matrix of the table.
pub fn q8_wscale_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::q8_step::scale_gpu_order;
    let (part, tab) = q8_w_table(l, 1, "SIM: q8_wscale cere blocuri de 256x1x1")?;
    for x in tab {
        let (n, k) = (x.n as usize, x.k as usize);
        let kt = k / 128;
        let p = q8_f32s(l, part + 4 * u64::from(x.pofs), n * kt + n / 64 * k)?;
        let sr: Vec<f32> = (0..n)
            .map(|r| {
                scale_gpu_order(
                    p[r * kt..r * kt + kt].iter().fold(0f32, |m, v| m.max(*v)),
                    0,
                )
            })
            .collect();
        let sc: Vec<f32> = (0..k)
            .map(|c| {
                scale_gpu_order(
                    (0..n / 64).fold(0f32, |m, g| m.max(p[n * kt + g * k + c])),
                    0,
                )
            })
            .collect();
        q8_write_f32s(l, x.s_rows, &sr);
        q8_write_f32s(l, x.s_cols, &sc);
    }
    Ok(())
}

/// C-169 §77 (session 373): the CPU stand-in for `q8_wscale_g.sm86.sass` (`q8_wscale.comp -DPMAX`): every entry as
/// [`q8_wscale_on_cpu`], except an entry with [`Q8_PM_BIT`]: its partials (at the low 31 bits) are the producer's,
/// [n, k/64] for the rows (the row scale = `scale_gpu_order` of the max of k/64), then [n/64, k] for the columns.
pub fn q8_wscale_g_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::q8_step::scale_gpu_order;
    let (part, tab) = q8_w_table_pm(l, 1, true, "SIM: q8_wscale_g cere blocuri de 256x1x1")?;
    for x in tab {
        let (n, k) = (x.n as usize, x.k as usize);
        let moved = x.pofs & Q8_PM_BIT != 0;
        let kt = if moved { k / 64 } else { k / 128 };
        let p = q8_f32s(
            l,
            part + 4 * u64::from(x.pofs & !Q8_PM_BIT),
            n * kt + n / 64 * k,
        )?;
        let sr: Vec<f32> = (0..n)
            .map(|r| {
                scale_gpu_order(
                    p[r * kt..r * kt + kt].iter().fold(0f32, |m, v| m.max(*v)),
                    0,
                )
            })
            .collect();
        let sc: Vec<f32> = (0..k)
            .map(|c| {
                scale_gpu_order(
                    (0..n / 64).fold(0f32, |m, g| m.max(p[n * kt + g * k + c])),
                    0,
                )
            })
            .collect();
        q8_write_f32s(l, x.s_rows, &sr);
        q8_write_f32s(l, x.s_cols, &sc);
    }
    Ok(())
}

/// The CPU stand-in for `q8_wq.sm86.sass` (C-173 (1b)): for every matrix of the table, `q_rows[r, c]` =
/// round(W[r, c] / s_rows[r]) and `q_cols[c, r]` = round(W[r, c] / s_cols[c]) with the GPU division (`div_gpu`, `ulps`
/// = 0) — what `q8_rows` and `q8_cols_t` write with the same scales.
pub fn q8_wq_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::q8_step::{div_gpu, round_q};
    let (_, tab) = q8_w_table_pm(l, 2, true, "SIM: q8_wq cere blocuri de 256x1x1")?;
    for x in tab {
        let (n, k) = (x.n as usize, x.k as usize);
        let w = q8_f32s(l, x.w, n * k)?;
        let sr = q8_f32s(l, x.s_rows, n)?;
        let sc = q8_f32s(l, x.s_cols, k)?;
        let mut qr = alloc::vec![0u8; n * k];
        let mut qc = alloc::vec![0u8; n * k];
        for r in 0..n {
            for c in 0..k {
                let v = w[r * k + c];
                qr[r * k + c] = round_q(div_gpu(v, sr[r], 0)) as u8;
                qc[c * n + r] = round_q(div_gpu(v, sc[c], 0)) as u8;
            }
        }
        l.mem.write(x.q_rows, &qr);
        l.mem.write(x.q_cols, &qc);
    }
    Ok(())
}

// --- C-169 §72 (F) (session 367): `q8_wmax` with the scales made by the last block of each strip (`q8_wmax_sc`, the
// tickets), so `q8_wscale` is not launched ----------------------------------------------------------------------------

/// What `q8_wmax_sc` needs: `q8_wmax`'s 4 KiB (the two answers of thread 0 travel in the same array) and barrier.
pub const Q8_WMAX_SC_NEEDS: Needs = Q8_WMAX_NEEDS;

/// The order in which the model of `q8_wmax_sc` runs the blocks: on the board it is not known, and the program must
/// not depend on it (nobody waits for anybody; the last ticket of a strip decides who makes its scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOrder {
    Forward,
    Reverse,
    /// A fixed shuffle (xorshift, Fisher–Yates) of all the blocks of the launch.
    Shuffled(u64),
}

fn q8_wmax_sc_with(l: &mut Launch<'_>, order: BlockOrder) -> GpuResult<()> {
    use gpu_compute::q8_step::scale_gpu_order;
    let (part, tab) = q8_w_table(l, 0, "SIM: q8_wmax_sc cere blocuri de 256x1x1")?;
    let cnt = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 24)?;
    if cnt == 0 || !cnt.is_multiple_of(4) {
        return Err(bad(
            "SIM: q8_wmax_sc: zona contoarelor lipsa sau nealiniata",
        ));
    }
    let count = tab.len() as u64;
    // The header the driver wrote (cofs[e]): the program trusts it; a wrong one would tick someone else's counters.
    let mut o = 0u32;
    for (e, x) in tab.iter().enumerate() {
        if l.mem.read_u32(cnt + 4 * e as u64)? != o {
            return Err(bad(
                "SIM: q8_wmax_sc: antetul contoarelor nu e suma celor dinainte",
            ));
        }
        o += x.n / 64 + x.k / 128;
    }
    let w: Vec<Vec<f32>> = tab
        .iter()
        .map(|x| q8_f32s(l, x.w, (x.n * x.k) as usize))
        .collect::<GpuResult<_>>()?;
    let total: u32 = tab.iter().map(|x| (x.n / 64) * (x.k / 128)).sum();
    let mut blocks: Vec<u32> = (0..total).collect();
    match order {
        BlockOrder::Forward => {}
        BlockOrder::Reverse => blocks.reverse(),
        BlockOrder::Shuffled(seed) => {
            let mut s = seed | 1;
            for i in (1..blocks.len()).rev() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                blocks.swap(i, (s % (i as u64 + 1)) as usize);
            }
        }
    }
    for b in blocks {
        let e = tab.iter().rposition(|x| x.first[0] <= b).unwrap_or(0);
        let x = tab[e];
        let (n, k) = (x.n as usize, x.k as usize);
        let (kt, nt) = (k / 128, n / 64);
        let lb = (b - x.first[0]) as usize;
        let (ty, tx) = (lb / kt, lb % kt);
        let pv = part + 4 * u64::from(x.pofs);
        let wm = &w[e];
        // the block's partials: 64 row partials (column tx of rp), 128 column partials (row ty of cp, columns of tx)
        for r in 64 * ty..64 * ty + 64 {
            let m = wm[r * k + 128 * tx..r * k + 128 * tx + 128]
                .iter()
                .fold(0f32, |m, v| m.max(q8_abs_ftz(*v)));
            l.mem.write_f32s(pv + 4 * (r * kt + tx) as u64, &[m]);
        }
        let cp: Vec<f32> = (128 * tx..128 * tx + 128)
            .map(|c| (64 * ty..64 * ty + 64).fold(0f32, |m, r| m.max(q8_abs_ftz(wm[r * k + c]))))
            .collect();
        q8_write_f32s(l, pv + 4 * (n * kt + ty * k + 128 * tx) as u64, &cp);
        // thread 0's two tickets
        let base = cnt + 4 * (count + u64::from(l.mem.read_u32(cnt + 4 * e as u64)?));
        let (cr, cc) = (base + 4 * ty as u64, base + 4 * (nt + tx) as u64);
        let tr = l.mem.read_u32(cr)?;
        l.mem.write_u32(cr, tr.wrapping_add(1));
        let tc = l.mem.read_u32(cc)?;
        l.mem.write_u32(cc, tc.wrapping_add(1));
        if tr as usize == kt - 1 {
            l.mem.write_u32(cr, 0);
            let p = q8_f32s(l, pv + 4 * (64 * ty * kt) as u64, 64 * kt)?;
            let sr: Vec<f32> = (0..64)
                .map(|i| {
                    scale_gpu_order(
                        p[i * kt..i * kt + kt].iter().fold(0f32, |m, v| m.max(*v)),
                        0,
                    )
                })
                .collect();
            q8_write_f32s(l, x.s_rows + 4 * (64 * ty) as u64, &sr);
        }
        if tc as usize == nt - 1 {
            l.mem.write_u32(cc, 0);
            // only this strip's 128 columns of each of the nt partial rows (what the program reads; the other
            // strips' partials may not be written yet — on a fresh area their pages are not even mapped)
            let p: Vec<Vec<f32>> = (0..nt)
                .map(|g| q8_f32s(l, pv + 4 * (n * kt + g * k + 128 * tx) as u64, 128))
                .collect::<GpuResult<_>>()?;
            let sc: Vec<f32> = (0..128)
                .map(|c| scale_gpu_order((0..nt).fold(0f32, |m, g| m.max(p[g][c])), 0))
                .collect();
            q8_write_f32s(l, x.s_cols + 4 * (128 * tx) as u64, &sc);
        }
    }
    Ok(())
}

/// The CPU stand-in for `q8_wmax_sc.sm86.sass` (C-169 §72 (F)): block by block, in launch order, what the program does
/// — the tile's partials as [`q8_wmax_on_cpu`], thread 0's two tickets on the counters of its row strip and column strip
/// (at `cnt`, push 0x718, after the header of `count` words), and, for the block that takes the last ticket of a strip,
/// the counter put back to 0 and the strip's scales as [`q8_wscale_on_cpu`] makes them. A counter that was not 0 before
/// the launch is modelled too (the strip's scales are then not made, as on the board).
pub fn q8_wmax_sc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_wmax_sc_with(l, BlockOrder::Forward)
}

/// [`q8_wmax_sc_on_cpu`] with the blocks in another order (the board's is not known; the bits must not depend on it).
pub fn q8_wmax_sc_in_order(l: &mut Launch<'_>, order: BlockOrder) -> GpuResult<()> {
    q8_wmax_sc_with(l, order)
}

// --- C-169 §65 (session 360): the -wqa pairs' `q8_wmax` on H-row tiles with the bias column sum of dY folded in
// (`q8_wmax_cs`), and its `q8_wscale` (`q8_wscale_h`) -----------------------------------------------------------------

/// What `q8_wmax_cs` needs: the same 4 KiB and barrier as `q8_wmax`.
pub const Q8_WMAX_CS_NEEDS: Needs = Q8_WMAX_NEEDS;

/// Blocks of one matrix in `q8_wmax_cs` (H × 128 tiles, the last one possibly shorter) and in `q8_wscale_h`.
pub fn q8_w_blocks_h(n: u32, k: u32, h: u32) -> [u32; 2] {
    [n.div_ceil(h) * (k / 128), (n + k).div_ceil(256)]
}

/// Floats of partial maxima of one matrix on H-row tiles: [n, k/128] for the rows, then [⌈n/H⌉, k] for the columns.
pub fn q8_w_part_floats_h(n: u32, k: u32, h: u32) -> u64 {
    u64::from(n) * u64::from(k / 128) + u64::from(n.div_ceil(h)) * u64::from(k)
}

/// [`q8_w_table`] for the H-row tiles: push constants `{ tab, part, count, blocks }` then H at `h_at` (bytes from the
/// push base); the first blocks of program `prog` (0 = `q8_wmax_cs`, 1 = `q8_wscale_h`) and the partial offsets laid
/// out with H. H % 8 == 0 and H ≥ 8; n % 64 and k % 128 as for the other programs of the table (the same table shape
/// `q8_wq` reads); otherwise REFUSED, nothing written.
fn q8_w_table_h(
    l: &Launch<'_>,
    prog: usize,
    h_at: u64,
    what: &'static str,
) -> GpuResult<(u64, u32, Vec<Q8WEntry>)> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let tab = l.mem.read_u64(base)?;
    let part = l.mem.read_u64(base + 8)?;
    let count = l.mem.read_u32(base + 16)? as usize;
    let blocks = l.mem.read_u32(base + 20)?;
    let h = l.mem.read_u32(base + h_at)?;
    q8_check(l, [blocks, 1, 1], what)?;
    if h < 8 || !h.is_multiple_of(8) {
        return Err(bad("SIM: q8_w*_h: H nu e multiplu de 8"));
    }
    if count == 0 || blocks == 0 || !tab.is_multiple_of(16) || !part.is_multiple_of(4) {
        return Err(bad("SIM: q8_w*_h: tabel gol sau adrese nealiniate"));
    }
    let mut v = Vec::with_capacity(count);
    let mut sum = 0u32;
    let mut pofs = 0u64;
    for e in 0..count {
        let at = tab + 64 * e as u64;
        let u = |o: u64| l.mem.read_u32(at + o);
        let d = |o: u64| l.mem.read_u64(at + o);
        let x = Q8WEntry {
            w: d(0)?,
            q_rows: d(8)?,
            s_rows: d(16)?,
            q_cols: d(24)?,
            s_cols: d(32)?,
            n: u(40)?,
            k: u(44)?,
            first: [u(48)?, u(52)?, u(56)?],
            pofs: u(60)?,
        };
        if x.n == 0
            || x.k == 0
            || !x.n.is_multiple_of(64)
            || !x.k.is_multiple_of(128)
            || !x.w.is_multiple_of(16)
            || [x.q_rows, x.s_rows, x.q_cols, x.s_cols]
                .iter()
                .any(|a| !a.is_multiple_of(4))
        {
            return Err(bad("SIM: q8_w*_h: o matrice nealiniata in tabel"));
        }
        if x.first[prog] != sum || u64::from(x.pofs) != pofs {
            return Err(bad(
                "SIM: q8_w*_h: primul bloc sau locul partialelor nu e suma celor dinainte",
            ));
        }
        sum = sum
            .checked_add(q8_w_blocks_h(x.n, x.k, h)[prog])
            .ok_or(bad("SIM: q8_w*_h: prea multe blocuri"))?;
        pofs += q8_w_part_floats_h(x.n, x.k, h);
        if pofs > u64::from(u32::MAX) {
            return Err(bad("SIM: q8_w*_h: partialele trec de 2^32 valori"));
        }
        v.push(x);
    }
    if sum != blocks {
        return Err(bad("SIM: q8_w*_h: grila nu e suma blocurilor din tabel"));
    }
    Ok((part, h, v))
}

/// The CPU stand-in for `q8_wmax_cs.sm86.sass` (C-169 §65): [`q8_wmax_on_cpu`] on H-row tiles — the partial row
/// maxima `rp[r, j]` as `q8_wmax`, the partial column maxima `cp[g, c]` = max |W[H g .. min(H g + H, n) − 1, c]| — and,
/// when `p0` (push 0x718) ≠ 0, for entry 0 of the table: `p0[g, c]` = the rows H g … of column c added in order from 0.0
/// (`gpu_compute::layer::colsum_part_gpu` in bias mode with chunk H, what `colsum_part` writes). H at push 0x720.
pub fn q8_wmax_cs_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let (part, h, tab) = q8_w_table_h(l, 0, 32, "SIM: q8_wmax_cs cere blocuri de 256x1x1")?;
    let p0 = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 24)?;
    if !p0.is_multiple_of(4) {
        return Err(bad("SIM: q8_wmax_cs: p0 nealiniat"));
    }
    let h = h as usize;
    let mut sums: Option<Vec<f32>> = None;
    for (e, x) in tab.iter().enumerate() {
        let (n, k) = (x.n as usize, x.k as usize);
        let kt = k / 128;
        let ng = n.div_ceil(h);
        let w = q8_f32s(l, x.w, n * k)?;
        let mut p = alloc::vec![0f32; n * kt + ng * k];
        for r in 0..n {
            for j in 0..kt {
                p[r * kt + j] = w[r * k + 128 * j..r * k + 128 * j + 128]
                    .iter()
                    .fold(0f32, |m, v| m.max(q8_abs_ftz(*v)));
            }
        }
        for g in 0..ng {
            let r1 = (h * g + h).min(n);
            for c in 0..k {
                p[n * kt + g * k + c] =
                    (h * g..r1).fold(0f32, |m, r| m.max(q8_abs_ftz(w[r * k + c])));
            }
        }
        if e == 0 && p0 != 0 {
            sums = Some(gpu_compute::layer::colsum_part_gpu(&w, n, k, None, h).0);
        }
        q8_write_f32s(l, part + 4 * u64::from(x.pofs), &p);
    }
    if let Some(s) = sums {
        q8_write_f32s(l, p0, &s);
    }
    Ok(())
}

/// The CPU stand-in for `q8_wscale_h.sm86.sass` (C-169 §65): [`q8_wscale_on_cpu`] over the partials of
/// [`q8_wmax_cs_on_cpu`] — the column maximum from ⌈n/H⌉ partials. H at push 0x718.
pub fn q8_wscale_h_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::q8_step::scale_gpu_order;
    let (part, h, tab) = q8_w_table_h(l, 1, 24, "SIM: q8_wscale_h cere blocuri de 256x1x1")?;
    for x in tab {
        let (n, k) = (x.n as usize, x.k as usize);
        let kt = k / 128;
        let ng = n.div_ceil(h as usize);
        let p = q8_f32s(l, part + 4 * u64::from(x.pofs), n * kt + ng * k)?;
        let sr: Vec<f32> = (0..n)
            .map(|r| {
                scale_gpu_order(
                    p[r * kt..r * kt + kt].iter().fold(0f32, |m, v| m.max(*v)),
                    0,
                )
            })
            .collect();
        let sc: Vec<f32> = (0..k)
            .map(|c| scale_gpu_order((0..ng).fold(0f32, |m, g| m.max(p[n * kt + g * k + c])), 0))
            .collect();
        q8_write_f32s(l, x.s_rows, &sr);
        q8_write_f32s(l, x.s_cols, &sc);
    }
    Ok(())
}

fn q8_cols_t_with(
    l: &mut Launch<'_>,
    colmax: impl Fn(&[f32], usize, usize, usize) -> f32,
) -> GpuResult<()> {
    use gpu_compute::q8_step::{div_gpu, scale_gpu_order};
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let x = l.mem.read_u64(base)?;
    let part = l.mem.read_u64(base + 8)?;
    let q = l.mem.read_u64(base + 16)?;
    let s = l.mem.read_u64(base + 24)?;
    let rows = l.mem.read_u32(base + 32)? as usize;
    let cols = l.mem.read_u32(base + 36)? as usize;
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(64)
        || !cols.is_multiple_of(64)
        || [x, part, q, s].iter().any(|a| !a.is_multiple_of(4))
    {
        return Err(bad("SIM: q8_cols_t: marimi sau adrese nealiniate"));
    }
    q8_check(
        l,
        [(cols / 64) as u32, (rows / 64) as u32, 1],
        "SIM: q8_cols_t cere blocuri de 256x1x1",
    )?;
    let pv = q8_f32s(l, part, rows / 64 * cols)?;
    let xv = q8_f32s(l, x, rows * cols)?;
    let sc: Vec<f32> = (0..cols)
        .map(|c| scale_gpu_order(colmax(&pv, cols, rows / 64, c), 0))
        .collect();
    let mut qb = alloc::vec![0u8; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            let v = div_gpu(xv[r * cols + c], sc[c], 0);
            qb[c * rows + r] = gpu_compute::q8_step::round_q(v) as u8;
        }
    }
    l.mem.write(q, &qb);
    q8_write_f32s(l, s, &sc);
    Ok(())
}

/// The CPU stand-in for `q8_rescale.sm86.sass`: in place, `y = (f32(p) · sa[r]) · sb[c] (+ bias[c])`
/// (`gpu_compute::q8_step::rescale_gpu_order`). `p` and `y` must be the same address (the program is written so).
pub fn q8_rescale_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let p = l.mem.read_u64(base)?;
    let y = l.mem.read_u64(base + 8)?;
    let sa = l.mem.read_u64(base + 16)?;
    let sb = l.mem.read_u64(base + 24)?;
    let bias = l.mem.read_u64(base + 32)?;
    let m = l.mem.read_u32(base + 40)? as usize;
    let n = l.mem.read_u32(base + 44)? as usize;
    let has_bias = l.mem.read_u32(base + 48)? != 0;
    if m == 0
        || n == 0
        || p != y
        || [p, sa, sb, bias].iter().any(|a| !a.is_multiple_of(4))
        || (has_bias && bias == 0)
    {
        return Err(bad(
            "SIM: q8_rescale: marimi sau adrese gresite (p = y, aliniate la 4)",
        ));
    }
    q8_check(
        l,
        [(m * n).div_ceil(256) as u32, 1, 1],
        "SIM: q8_rescale cere blocuri de 256x1x1",
    )?;
    let mut raw = alloc::vec![0u8; 4 * m * n];
    l.mem.read(p, &mut raw)?;
    let pv: Vec<i32> = raw
        .chunks(4)
        .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let sav = q8_f32s(l, sa, m)?;
    let sbv = q8_f32s(l, sb, n)?;
    let bv = if has_bias {
        Some(q8_f32s(l, bias, n)?)
    } else {
        None
    };
    let out = gpu_compute::q8_step::rescale_gpu_order(&pv, m, n, &sav, &sbv, bv.as_deref())?;
    q8_write_f32s(l, y, &out);
    Ok(())
}

/// C-169 S3a (session 314, `docs/C-169_PAS_8BITI_PLAN.md` §11): what `tools/nak/out2/mm_s8_v9_nt_rs.sm86.sass` needs —
/// exactly `mm_s8_v9_nt`'s shared memory and barrier (only the ending differs).
pub const MM_S8_V9_RS_NEEDS: Needs = MM_S8_V9_NEEDS;
/// C-169 S3a: what `tools/nak/out2/mm_s8_v9n_nt_rs.sm86.sass` needs — exactly `mm_s8_v9n_nt`'s.
pub const MM_S8_V9N_RS_NEEDS: Needs = MM_S8_V9N_NEEDS;

/// C-169 S3a (session 314): the CPU stand-in for `mm_s8_v9_nt_rs` (128×128 blocks of 256 threads) — `mm_s8_v9_nt` with
/// the scale back in the ending. See [`mm_s8_v9n_nt_rs_on_cpu`].
pub fn mm_s8_v9_nt_rs_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_s8_v9_rs_on_cpu(l, 256, 128)
}

/// C-169 S3a (session 314): the CPU stand-in for `mm_s8_v9n_nt_rs` (128×64 blocks of 128 threads): after
/// `mm_s8_v9`'s checks, the exact integer product `p = A·Bᵀ` (TB, no integer bias) and then, as `q8_rescale`,
/// `y = (f32(p) · sa[r]) · sb[c] (+ bias[c], f32, when BIAS is set)` (`gpu_compute::q8_step::rescale_gpu_order`),
/// written as f32 at C. cbuf0: `mm_s8`'s 48 bytes at 0x700, `sa` at 0x730 (multiple of 4), `sb` at 0x738 (multiple of
/// 16: read as vec4). Anything else is REFUSED before any write.
pub fn mm_s8_v9n_nt_rs_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_s8_v9_rs_on_cpu(l, 128, 64)
}

fn mm_s8_v9_rs_on_cpu(l: &mut Launch<'_>, threads: u32, tile_n: u32) -> GpuResult<()> {
    let r = mm_s8_v9_rs_values(l, threads, tile_n)?;
    q8_write_f32s(l, r.c, &r.out);
    Ok(())
}

/// What one `mm_s8_v9*_nt_rs*` launch reads from cbuf0 and the scaled values it would write at C (nothing written yet).
struct RsValues {
    out: Vec<f32>,
    a: u64,
    b: u64,
    c: u64,
    bias: u64,
    sa: u64,
    sb: u64,
    m: usize,
    n: usize,
    k: usize,
    has_bias: bool,
}

impl RsValues {
    /// Does `[va, va + len)` overlap A, B, C, the scales or (with BIAS) the bias?
    fn overlaps(&self, va: u64, len: u64) -> bool {
        let (m, n, k) = (self.m as u64, self.n as u64, self.k as u64);
        let over = |x: u64, xl: u64| va < x + xl && x < va + len;
        over(self.a, m * k)
            || over(self.b, n * k)
            || over(self.c, 4 * m * n)
            || over(self.sa, 4 * m)
            || over(self.sb, 4 * n)
            || (self.has_bias && over(self.bias, 4 * n))
    }

    /// [`Self::overlaps`] without C (C-210 VITEZA nr. 5 step (2): `res` exactly at C).
    fn overlaps_other_than_c(&self, va: u64, len: u64) -> bool {
        let (m, n, k) = (self.m as u64, self.n as u64, self.k as u64);
        let over = |x: u64, xl: u64| va < x + xl && x < va + len;
        over(self.a, m * k)
            || over(self.b, n * k)
            || over(self.sa, 4 * m)
            || over(self.sb, 4 * n)
            || (self.has_bias && over(self.bias, 4 * n))
    }
}

/// `mm_s8_v9_rs_on_cpu`'s checks and arithmetic, without the write (shared with the S3b tails).
fn mm_s8_v9_rs_values(l: &mut Launch<'_>, threads: u32, tile_n: u32) -> GpuResult<RsValues> {
    mm_s8_v9_rs_values_grid(l, threads, tile_n, true)
}

/// [`mm_s8_v9_rs_values`]; `exact_grid = false`: the grid is checked by the caller (§70).
fn mm_s8_v9_rs_values_grid(
    l: &mut Launch<'_>,
    threads: u32,
    tile_n: u32,
    exact_grid: bool,
) -> GpuResult<RsValues> {
    use gpu_compute::{mm_tc, mma_s8};
    mm_s8_v9_check_grid(l, threads, tile_n, exact_grid)?;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    let sa = l.mem.read_u64(base + 0x30)?;
    let sb = l.mem.read_u64(base + 0x38)?;
    let has_bias = flags & mm_tc::BIAS != 0;
    if sa == 0
        || sb == 0
        || !sa.is_multiple_of(4)
        || !sb.is_multiple_of(16)
        || (has_bias && bias_va == 0)
    {
        return Err(bad(
            "SIM: mm_s8_v9_rs: scarile lipsesc sau sunt nealiniate (sa la 4, sb la 16)",
        ));
    }
    if k > gpu_compute::q8_step::MAX_K {
        return Err(bad("SIM: mm_s8_v9_rs: K prea mare (suma iese din i32)"));
    }
    let i8s = |l: &Launch<'_>, va: u64, len: usize| -> GpuResult<Vec<i8>> {
        let mut raw = alloc::vec![0u8; len];
        l.mem.read(va, &mut raw)?;
        Ok(raw.into_iter().map(|v| v as i8).collect())
    };
    let x = i8s(l, a, m * k)?;
    let y = i8s(l, b, n * k)?;
    let p = mma_s8::ProductS8 {
        a: &x,
        b: &y,
        bias: None,
        m,
        n,
        k,
        flags: mm_tc::TB,
    };
    let pv = mma_s8::mm_s8_wrap(&p).ok_or_else(|| bad("SIM: mm_s8_v9_rs: intrari invalide"))?;
    let sav = q8_f32s(l, sa, m)?;
    let sbv = q8_f32s(l, sb, n)?;
    let bv = if has_bias {
        Some(q8_f32s(l, bias_va, n)?)
    } else {
        None
    };
    let out = gpu_compute::q8_step::rescale_gpu_order(&pv, m, n, &sav, &sbv, bv.as_deref())?;
    Ok(RsValues {
        out,
        a,
        b,
        c,
        bias: bias_va,
        sa,
        sb,
        m,
        n,
        k,
        has_bias,
    })
}

/// C-169 S3b (session 315, `docs/C-169_PAS_8BITI_PLAN.md` §13): what `tools/nak/out2/mm_s8_v9n_nt_rs_{res,geluf,gelu}`
/// need — exactly `mm_s8_v9n_nt`'s shared memory and barrier (only the ending differs).
pub const MM_S8_V9N_TAIL_NEEDS: Needs = MM_S8_V9N_NEEDS;

/// C-169 S3b (session 315): the CPU stand-in for `mm_s8_v9n_nt_rs_res` — [`mm_s8_v9n_nt_rs_on_cpu`]'s value
/// `y = (f32(p)·sa[r])·sb[c] (+ bias[c])`, then `C = y + res[r, c]` with one `FADD.FTZ` (`math::add_f32_ftz`, `vadd`'s
/// add). `res` (f32 [m, n]) at cbuf0 0x740, a multiple of 16 (read as vec4); `res` at 0, misaligned or overlapping A,
/// B, C, the scales or the bias is REFUSED with nothing written.
pub fn mm_s8_v9n_nt_rs_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    rs_res_on_cpu(l, false)
}

/// C-210 VITEZA nr. 5 step (2) (session 489): the CPU stand-in for the same program `mm_s8_v9n_nt_rs_res` as used by
/// `nvidia_ga104::mm_s8_v9::dw_into` — [`mm_s8_v9n_nt_rs_res_on_cpu`], but `res` exactly AT C (`C = y + C`, a dW
/// product added into `acc`) is also accepted: on the NAK listing each thread loads the 16 bytes of `res` it then
/// writes at C, from the same offset, before the store (T506a). A partial overlap of `res` and C (a race between
/// threads) stays REFUSED, as everything the strict model refuses. The strict model is kept as it was (T327d): it is
/// today's contract (`cbuf_tail`); register this one where the step adds dW into `acc`.
pub fn mm_s8_v9n_nt_rs_res_acc_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    rs_res_on_cpu(l, true)
}

fn rs_res_on_cpu(l: &mut Launch<'_>, at_c: bool) -> GpuResult<()> {
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let res = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 0x40)?;
    let len = 4 * (r.m * r.n) as u64;
    let overlap = if at_c && res == r.c {
        r.overlaps_other_than_c(res, len)
    } else {
        r.overlaps(res, len)
    };
    if res == 0 || !res.is_multiple_of(16) || overlap {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_res: res lipsa, nealiniat la 16 sau suprapus",
        ));
    }
    let x = q8_f32s(l, res, r.m * r.n)?;
    let y: Vec<f32> = r
        .out
        .iter()
        .zip(&x)
        .map(|(&v, &x)| gpu_compute::math::add_f32_ftz(v, x))
        .collect();
    q8_write_f32s(l, r.c, &y);
    Ok(())
}

/// C-169 S3b (session 315): the CPU stand-in for `mm_s8_v9n_nt_rs_geluf` — C = u = [`mm_s8_v9n_nt_rs_on_cpu`]'s value
/// (+ bias), and `act[r, c]` = `gelu_tr` mode 0 of u (`layer::gelu_tr_gpu(u, None)`). `act` (f32 [m, n]) at cbuf0
/// 0x740, a multiple of 16; at 0, misaligned or overlapping A, B, C, the scales or the bias is REFUSED, nothing
/// written.
pub fn mm_s8_v9n_nt_rs_geluf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let act = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 0x40)?;
    let len = 4 * (r.m * r.n) as u64;
    if act == 0 || !act.is_multiple_of(16) || r.overlaps(act, len) {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_geluf: act lipsa, nealiniat la 16 sau suprapus",
        ));
    }
    let g: Vec<f32> = r
        .out
        .iter()
        .map(|&u| gpu_compute::layer::gelu_tr_gpu(u, None))
        .collect();
    q8_write_f32s(l, r.c, &r.out);
    q8_write_f32s(l, act, &g);
    Ok(())
}

/// C-169 S3b (session 315): the CPU stand-in for `mm_s8_v9n_nt_rs_gelu` — v = [`mm_s8_v9n_nt_rs_on_cpu`]'s value
/// WITHOUT bias, then `C = v · GELU'(u)` as `mm_tc_gelu`'s store (`layer::gelu_tr_gpu_back(u, v)`), u (f32 [m, n]) read
/// at the bias slot (cbuf0 0x718), a multiple of 16. BIAS set, u at 0, misaligned or overlapping A, B, C or the scales
/// is REFUSED, nothing written.
pub fn mm_s8_v9n_nt_rs_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let flags = l.mem.read_u32(l.cbuf0 + MMA16_PUSH_BASE + 0x2c)?;
    if flags & gpu_compute::mm_tc::BIAS != 0 {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_gelu: BIAS nu se foloseste (u sta in locul lui)",
        ));
    }
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let len = 4 * (r.m * r.n) as u64;
    if r.bias == 0 || !r.bias.is_multiple_of(16) || r.overlaps(r.bias, len) {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_gelu: u lipsa, nealiniat la 16 sau suprapus",
        ));
    }
    let u = q8_f32s(l, r.bias, r.m * r.n)?;
    let y: Vec<f32> = r
        .out
        .iter()
        .zip(&u)
        .map(|(&v, &u)| gpu_compute::layer::gelu_tr_gpu_back(u, v))
        .collect();
    q8_write_f32s(l, r.c, &y);
    Ok(())
}

/// C-169 §77 (session 373): the partials `mm_s8_v9n_nt_rs_{gelu,geluf}_pm` write for the values `v` [m, n] they store:
/// `rp[r, j]` = max |v[r, 64 j .. 64 j + 63]| ([m, n/64]), then `cp[g, c]` = max |v[64 g .. 64 g + 63, c]| ([m/64, n]),
/// flushed below the smallest normal as `q8_wmax` (maxima of values ≥ +0, NaN skipped: the order does not matter).
pub fn q8_pm_partials(v: &[f32], m: usize, n: usize) -> Vec<f32> {
    let nt = n / 64;
    let mut p = alloc::vec![0f32; m * nt + m / 64 * n];
    for r in 0..m {
        for j in 0..nt {
            p[r * nt + j] = v[r * n + 64 * j..r * n + 64 * j + 64]
                .iter()
                .fold(0f32, |a, x| a.max(q8_abs_ftz(*x)));
        }
    }
    for g in 0..m / 64 {
        for c in 0..n {
            p[m * nt + g * n + c] =
                (0..64).fold(0f32, |a, r| a.max(q8_abs_ftz(v[(64 * g + r) * n + c])));
        }
    }
    p
}

/// `pm` of a `_pm` launch (cbuf0 0x748): non-zero, a multiple of 16, its partials overlapping nothing else the launch
/// touches (`extra`: the tail matrix, u or act).
fn q8_pm_area(l: &Launch<'_>, r: &RsValues, extra: u64, what: &'static str) -> GpuResult<u64> {
    let pm = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 0x48)?;
    let len = 4 * (r.m * (r.n / 64) + r.m / 64 * r.n) as u64;
    let tail_len = 4 * (r.m * r.n) as u64;
    if pm == 0
        || !pm.is_multiple_of(16)
        || r.overlaps(pm, len)
        || (pm < extra + tail_len && extra < pm + len)
    {
        return Err(bad(what));
    }
    Ok(pm)
}

/// C-169 §77 (session 373): the CPU stand-in for `mm_s8_v9n_nt_rs_gelu_pm` — [`mm_s8_v9n_nt_rs_gelu_on_cpu`] (the same
/// checks, the same C) plus the partials [`q8_pm_partials`] of C at `pm` (cbuf0 0x748). `pm` at 0, misaligned or
/// overlapping A, B, C, the scales or u is REFUSED, nothing written.
pub fn mm_s8_v9n_nt_rs_gelu_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let flags = l.mem.read_u32(l.cbuf0 + MMA16_PUSH_BASE + 0x2c)?;
    if flags & gpu_compute::mm_tc::BIAS != 0 {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_gelu_pm: BIAS nu se foloseste (u sta in locul lui)",
        ));
    }
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let len = 4 * (r.m * r.n) as u64;
    if r.bias == 0 || !r.bias.is_multiple_of(16) || r.overlaps(r.bias, len) {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_gelu_pm: u lipsa, nealiniat la 16 sau suprapus",
        ));
    }
    let pm = q8_pm_area(
        l,
        &r,
        r.bias,
        "SIM: mm_s8_v9n_nt_rs_gelu_pm: pm lipsa, nealiniat la 16 sau suprapus",
    )?;
    let u = q8_f32s(l, r.bias, r.m * r.n)?;
    let y: Vec<f32> = r
        .out
        .iter()
        .zip(&u)
        .map(|(&v, &u)| gpu_compute::layer::gelu_tr_gpu_back(u, v))
        .collect();
    let p = q8_pm_partials(&y, r.m, r.n);
    q8_write_f32s(l, r.c, &y);
    q8_write_f32s(l, pm, &p);
    Ok(())
}

/// C-169 §77 (session 373): the CPU stand-in for `mm_s8_v9n_nt_rs_geluf_pm` — [`mm_s8_v9n_nt_rs_geluf_on_cpu`] (the
/// same checks, the same C and act) plus the partials [`q8_pm_partials`] of act at `pm` (cbuf0 0x748). `pm` at 0,
/// misaligned or overlapping A, B, C, the scales, the bias or act is REFUSED, nothing written.
pub fn mm_s8_v9n_nt_rs_geluf_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let act = l.mem.read_u64(l.cbuf0 + MMA16_PUSH_BASE + 0x40)?;
    let len = 4 * (r.m * r.n) as u64;
    if act == 0 || !act.is_multiple_of(16) || r.overlaps(act, len) {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_geluf_pm: act lipsa, nealiniat la 16 sau suprapus",
        ));
    }
    let pm = q8_pm_area(
        l,
        &r,
        act,
        "SIM: mm_s8_v9n_nt_rs_geluf_pm: pm lipsa, nealiniat la 16 sau suprapus",
    )?;
    let g: Vec<f32> = r
        .out
        .iter()
        .map(|&u| gpu_compute::layer::gelu_tr_gpu(u, None))
        .collect();
    let p = q8_pm_partials(&g, r.m, r.n);
    q8_write_f32s(l, r.c, &r.out);
    q8_write_f32s(l, act, &g);
    q8_write_f32s(l, pm, &p);
    Ok(())
}

/// C-169 §81 (session 376): the partials area of an attention `_pm` launch — `pm` (u64 at `pm_at` after the
/// arguments) and `pm_rows` (u32 at `pm_at + 8`): `pm` non-zero, a multiple of 16, `pm_rows` = B·T (the grid's z
/// times T) and the `pm_rows·(n/64) + pm_rows/64·n` floats overlapping none of `others` (address, bytes).
fn attn_pm_area(
    l: &Launch<'_>,
    pm_at: u64,
    rows: usize,
    n: usize,
    others: &[(u64, u64)],
    what: &'static str,
) -> GpuResult<u64> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let pm = l.mem.read_u64(base + pm_at)?;
    let pm_rows = l.mem.read_u32(base + pm_at + 8)? as usize;
    let len = 4 * (rows * (n / 64) + rows / 64 * n) as u64;
    if pm == 0
        || !pm.is_multiple_of(16)
        || pm_rows != rows
        || others.iter().any(|&(a, al)| pm < a + al && a < pm + len)
    {
        return Err(bad(what));
    }
    Ok(pm)
}

/// C-169 §81 (session 376): what `tools/nak/out2/attn_fwd_tc_pm.sm86.sass` needs — `attn_fwd_tc`'s 27 648 bytes
/// and one barrier (the 2 KiB of column maxima live in the Y area, free at the end of a row tile).
pub const ATTN_FWD_TC_PM_NEEDS: Needs = ATTN_FWD_TC_NEEDS;

/// C-169 §81 step 2a (session 376): the CPU stand-in for `attn_fwd_tc_pm` (`attn_fwd_tc.comp -DPMAX`) —
/// [`attn_fwd_tc_on_cpu`] (the same checks, the same p and att) plus the partial maxima [`q8_pm_partials`] of att
/// [B·T, C] at `pm` (cbuf0 0x730; `pm_rows` = B·T at 0x738). Only the whole grid (⌈T/64 / 2⌉ pairs × H × B: then
/// every partial has its writer); a partial grid, `pm` at 0, misaligned, overlapping qkv / p / att, or `pm_rows` ≠
/// B·T is REFUSED, nothing written.
pub fn attn_fwd_tc_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const WHAT: &str =
        "SIM: attn_fwd_tc_pm: pm lipsa / nealiniat / suprapus, pm_rows != B*T sau grila partiala";
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let (qkv, p, att) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 0x08)?,
        l.mem.read_u64(base + 0x10)?,
    );
    let (t, c, heads) = (
        l.mem.read_u32(base + 0x18)? as usize,
        l.mem.read_u32(base + 0x1c)? as usize,
        l.mem.read_u32(base + 0x20)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if t == 0
        || !t.is_multiple_of(64)
        || c != 64 * heads
        || gx != (t / 64).div_ceil(2)
        || gy != heads
        || gz == 0
    {
        return Err(bad(WHAT));
    }
    let rows = gz * t;
    let pm = attn_pm_area(
        l,
        0x30,
        rows,
        c,
        &[
            (qkv, 4 * (rows * 3 * c) as u64),
            (p, 4 * (gz * heads * t * t) as u64),
            (att, 4 * (rows * c) as u64),
        ],
        WHAT,
    )?;
    attn_fwd_tc_on_cpu(l)?;
    let a = q8_f32s(l, att, rows * c)?;
    let parts = q8_pm_partials(&a, rows, c);
    q8_write_f32s(l, pm, &parts);
    Ok(())
}

/// C-169 §81 (session 376): what `tools/nak/out2/attn_back_tile_tc16_v4_pm.sm86.sass` needs — tc16's 16 KiB plus
/// 1 536 bytes of maxima (`pms`), one barrier.
pub const ATTN_BACK_TILE_TC16_V4_PM_NEEDS: Needs = Needs {
    shared_bytes: 64 * 64 * 4 + 384 * 4,
    barriers: 1,
};

/// C-169 §81 step 2a (session 376): the CPU stand-in for `attn_back_tile_tc16_v4_pm`
/// (`attn_back_tile_tc16_v4.comp -DPMAX`) — [`attn_back_tile_tc16_v4_on_cpu`] (the same checks, the same dqkv) plus
/// the partial maxima [`q8_pm_partials`] of dqkv [B·T, 3C] at `pm` (cbuf0 0x740; `pm_rows` = B·T at 0x748). A mode
/// other than 1 exits at once (nothing written, as the program). Only d = 64, T a multiple of 64 and the whole grid
/// (T/64 × H × B: every element of dqkv stored, every partial has its writer); anything else, `pm` at 0, misaligned,
/// overlapping qkv / p / dout / dS / dqkv, or `pm_rows` ≠ B·T is REFUSED, nothing written.
pub fn attn_back_tile_tc16_v4_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile_tc16_pm_body(l, attn_back_tile_tc16_v4_on_cpu)
}

/// C-210 R-8 (`docs/C-210_R8_TRIUNGHI.md`, session 511): the model's scratch range for P unfolded (a stand-in of a
/// `_fold` program runs today's stand-in on it). Never a real address: the model refuses a launch if any page of it
/// exists, and forgets it again before it returns.
const FOLD_SCRATCH: u64 = 0x7f00_0000_0000;

/// The folded P zone `[p, p + zone)` must not overlap any other buffer of the launch (`(address, bytes)`).
fn fold_disjoint(p: u64, zone: u64, others: &[(u64, u64)]) -> bool {
    others
        .iter()
        .all(|&(a, n)| n == 0 || p.saturating_add(zone) <= a || a.saturating_add(n) <= p)
}

/// The partial-maxima area of a `-DPMAX` launch: `rows · n / 64 + rows / 64 · n` floats at `pm`.
fn fold_pm_bytes(rows: usize, n: usize) -> u64 {
    4 * (rows * (n / 64) + (rows / 64) * n) as u64
}

/// Runs `inner` (today's stand-in) with cbuf0's `p` (at `base + 8`) pointing at the scratch range, puts the address
/// back whatever happened, and returns `inner`'s result.
fn fold_with_scratch_p(
    l: &mut Launch<'_>,
    base: u64,
    inner: fn(&mut Launch<'_>) -> GpuResult<()>,
) -> GpuResult<()> {
    let p = l.mem.read_u64(base + 0x08)?;
    l.mem.write(base + 0x08, &FOLD_SCRATCH.to_le_bytes());
    let r = inner(l);
    l.mem.write(base + 0x08, &p.to_le_bytes());
    r
}

/// C-210 R-8 (session 511): what `tools/nak/out2/attn_fwd_tc_pm_fold.sm86.sass` needs — `attn_fwd_tc_pm`'s (only the
/// address of P's store changes).
pub const ATTN_FWD_TC_PM_FOLD_NEEDS: Needs = ATTN_FWD_TC_PM_NEEDS;

/// C-210 R-8 (`docs/C-210_R8_TRIUNGHI.md`, session 511): the CPU stand-in for `attn_fwd_tc_pm_fold`
/// (`attn_fwd_tc.comp -DPMAX -DFOLD`) — [`attn_fwd_tc_pm_on_cpu`] (the same att, the same partial maxima, the same
/// refusals) with P written FOLDED at `p` ([`gpu_compute::p_fold`]): every tile `kt ≤ rt` of the row tiles the grid
/// covers, nothing else of the zone (the empty tiles of an odd `nt` are left as they were). Today's stand-in writes P
/// unfolded into the model's scratch range; the tiles are then copied. Refused, nothing written: T not a positive
/// multiple of 64, `p` not 16-byte aligned, the folded zone overlapping qkv / att / pm, or the scratch range in use.
pub fn attn_fwd_tc_pm_fold_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_fwd_fold_body(
        l,
        true,
        attn_fwd_tc_pm_on_cpu,
        "SIM: attn_fwd_tc_pm_fold: T nemultiplu de 64, p nealiniat sau zona impaturita suprapusa",
    )
}

/// C-210 R-8 pasul 1b (session 512): what `tools/nak/out2/attn_fwd_tc_fold.sm86.sass` needs — `attn_fwd_tc`'s (only
/// the address of P's store changes).
pub const ATTN_FWD_TC_FOLD_NEEDS: Needs = ATTN_FWD_TC_NEEDS;

/// C-210 R-8 pasul 1b (`docs/C-210_R8_TRIUNGHI.md` §5, session 512): the CPU stand-in for `attn_fwd_tc_fold`
/// (`attn_fwd_tc.comp -DFOLD`, the night chain's program, no partial maxima) — [`attn_fwd_tc_on_cpu`] (the same att,
/// the same refusals) with P written FOLDED at `p`, as [`attn_fwd_tc_pm_fold_on_cpu`]. Refused, nothing written: T
/// not a positive multiple of 64, `p` not 16-byte aligned, the folded zone overlapping qkv / att, or the scratch range
/// in use.
pub fn attn_fwd_tc_fold_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_fwd_fold_body(
        l,
        false,
        attn_fwd_tc_on_cpu,
        "SIM: attn_fwd_tc_fold: T nemultiplu de 64, p nealiniat sau zona impaturita suprapusa",
    )
}

/// The common part of the two forward `_fold` stand-ins (with and without the partial maxima at cbuf + 0x30).
fn attn_fwd_fold_body(
    l: &mut Launch<'_>,
    with_pm: bool,
    inner: fn(&mut Launch<'_>) -> GpuResult<()>,
    what: &'static str,
) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let (qkv, p, att) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 0x08)?,
        l.mem.read_u64(base + 0x10)?,
    );
    let pm = if with_pm {
        l.mem.read_u64(base + 0x30)?
    } else {
        0
    };
    let (t, c, heads) = (
        l.mem.read_u32(base + 0x18)? as usize,
        l.mem.read_u32(base + 0x1c)? as usize,
        l.mem.read_u32(base + 0x20)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    let zone = gpu_compute::p_fold::zone_bytes(gz, heads, t).ok_or(bad(what))?;
    let rows = gz * t;
    let full = gpu_compute::p_fold::full_bytes(gz, heads, t);
    if !p.is_multiple_of(16)
        || !fold_disjoint(
            p,
            zone,
            &[
                (qkv, 4 * (rows * 3 * c) as u64),
                (att, 4 * (rows * c) as u64),
                (pm, if with_pm { fold_pm_bytes(rows, c) } else { 0 }),
            ],
        )
        || l.mem.any_page(FOLD_SCRATCH, full)
    {
        return Err(bad(what));
    }
    let r = fold_with_scratch_p(l, base, inner);
    if r.is_ok() {
        let nt = t / 64;
        for b in 0..gz {
            for h in 0..gy.min(heads) {
                for x in 0..gx {
                    for rt in [x, nt - 1 - x] {
                        if rt < x {
                            continue;
                        }
                        for i in 64 * rt..64 * (rt + 1) {
                            let n = 64 * (rt + 1);
                            let from = FOLD_SCRATCH + 4 * (((b * heads + h) * t + i) * t) as u64;
                            let to = gpu_compute::p_fold::index(t, heads, b, h, i, 0)
                                .ok_or(bad(what))?;
                            let v = l.mem.read_f32s(from, n)?;
                            l.mem.write_f32s(p + 4 * to as u64, &v);
                        }
                    }
                }
            }
        }
    }
    l.mem.forget(FOLD_SCRATCH, full);
    r
}

/// The common part of the two backward `_fold` stand-ins: P read FOLDED at `p` and unfolded into the scratch range
/// (every float of a tile above the diagonal tile = NaN: the programs never read those), today's stand-in run on it.
/// `writes` = the buffers the program writes besides nothing else; the folded zone must not overlap them nor qkv /
/// dout. A launch whose mode is not `mode` exits at once (nothing read or written, as the program).
fn attn_back_fold_body(
    l: &mut Launch<'_>,
    mode: u32,
    with_pm: bool,
    inner: fn(&mut Launch<'_>) -> GpuResult<()>,
    what: &'static str,
) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? != mode {
        return Ok(());
    }
    let (qkv, p, dout, ds, dqkv) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 0x08)?,
        l.mem.read_u64(base + 0x10)?,
        l.mem.read_u64(base + 0x18)?,
        l.mem.read_u64(base + 0x20)?,
    );
    let (t, c, heads) = (
        l.mem.read_u32(base + 0x28)? as usize,
        l.mem.read_u32(base + 0x2c)? as usize,
        l.mem.read_u32(base + 0x30)? as usize,
    );
    let [_, gy, gz] = l.grid.map(|g| g as usize);
    let zone = gpu_compute::p_fold::zone_bytes(gz, heads, t).ok_or(bad(what))?;
    let rows = gz * t;
    let full = gpu_compute::p_fold::full_bytes(gz, heads, t);
    let pm = if with_pm {
        l.mem.read_u64(base + 0x40)?
    } else {
        0
    };
    if !p.is_multiple_of(16)
        || gy > heads
        || !fold_disjoint(
            p,
            zone,
            &[
                (qkv, 4 * (rows * 3 * c) as u64),
                (dout, 4 * (rows * c) as u64),
                (ds, full),
                (dqkv, 4 * (rows * 3 * c) as u64),
                (
                    pm,
                    if with_pm {
                        fold_pm_bytes(rows, 3 * c)
                    } else {
                        0
                    },
                ),
            ],
        )
        || l.mem.any_page(FOLD_SCRATCH, full)
    {
        return Err(bad(what));
    }
    let z = l.mem.read_f32s(p, (zone / 4) as usize)?;
    let un = gpu_compute::p_fold::unfold(&z, gz, heads, t, f32::NAN).ok_or(bad(what))?;
    l.mem.write_f32s(FOLD_SCRATCH, &un);
    let r = fold_with_scratch_p(l, base, inner);
    l.mem.forget(FOLD_SCRATCH, full);
    r
}

/// C-210 R-8 (session 511): what `tools/nak/out2/attn_back_tile_tc16_v4_pm_fold.sm86.sass` needs — `_v4_pm`'s.
pub const ATTN_BACK_TILE_TC16_V4_PM_FOLD_NEEDS: Needs = ATTN_BACK_TILE_TC16_V4_PM_NEEDS;

/// C-210 R-8 (`docs/C-210_R8_TRIUNGHI.md`, session 511): the CPU stand-in for `attn_back_tile_tc16_v4_pm_fold`
/// (`attn_back_tile_tc16_v4.comp -DPMAX -DFOLD`) — [`attn_back_tile_tc16_v4_pm_on_cpu`] with P (pass 2) read FOLDED
/// at `p`; dS as today. Mode ≠ 1: exits at once. Refused, nothing written: T not a positive multiple of 64, `p` not
/// 16-byte aligned, the folded zone overlapping qkv / dout / dS / dqkv / pm, or the scratch range in use; and all of
/// today's refusals.
pub fn attn_back_tile_tc16_v4_pm_fold_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_fold_body(
        l,
        1,
        true,
        attn_back_tile_tc16_v4_pm_on_cpu,
        "SIM: attn_back_tile_tc16_v4_pm_fold: T nemultiplu de 64, p nealiniat sau zona impaturita suprapusa",
    )
}

/// C-210 R-8 pasul 1b (session 512): what `tools/nak/out2/attn_back_tile_tc16_v4_fold.sm86.sass` needs — `_v4`'s.
pub const ATTN_BACK_TILE_TC16_V4_FOLD_NEEDS: Needs = ATTN_BACK_TILE_TC16_V4_NEEDS;

/// C-210 R-8 pasul 1b (`docs/C-210_R8_TRIUNGHI.md` §5, session 512): the CPU stand-in for `attn_back_tile_tc16_v4_fold`
/// (`attn_back_tile_tc16_v4.comp -DFOLD`, the night chain's program, no partial maxima) —
/// [`attn_back_tile_tc16_v4_on_cpu`] with P (pass 2) read FOLDED at `p`; dS as today. Mode ≠ 1: exits at once.
/// Refused, nothing written: T not a positive multiple of 64, `p` not 16-byte aligned, the folded zone overlapping
/// qkv / dout / dS / dqkv, or the scratch range in use; and all of today's refusals.
pub fn attn_back_tile_tc16_v4_fold_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_fold_body(
        l,
        1,
        false,
        attn_back_tile_tc16_v4_on_cpu,
        "SIM: attn_back_tile_tc16_v4_fold: T nemultiplu de 64, p nealiniat sau zona impaturita suprapusa",
    )
}

/// C-210 R-8 (session 511): what `tools/nak/out2/attn_back_tile0_tc_v5_fold.sm86.sass` needs — v5's.
pub const ATTN_BACK_TILE0_TC_V5_FOLD_NEEDS: Needs = ATTN_BACK_TILE0_TC_V5_NEEDS;

/// C-210 R-8 (`docs/C-210_R8_TRIUNGHI.md`, session 511): the CPU stand-in for `attn_back_tile0_tc_v5_fold`
/// (`attn_back_tile0_tc_v4.comp -DV5 -DFOLD`) — [`attn_back_tile0_tc_v5_on_cpu`] with P read FOLDED at `p`; dP / dS
/// [B, H, T, T] as today (v5: the tiles right of the diagonal tile left as they were). Mode ≠ 0: exits at once.
/// Refused, nothing written: as [`attn_back_tile_tc16_v4_pm_fold_on_cpu`] (no pm), and all of v5's refusals.
pub fn attn_back_tile0_tc_v5_fold_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_fold_body(
        l,
        0,
        false,
        attn_back_tile0_tc_v5_on_cpu,
        "SIM: attn_back_tile0_tc_v5_fold: T nemultiplu de 64, p nealiniat sau zona impaturita suprapusa",
    )
}

/// [`attn_back_tile_tc16_v4_pm_on_cpu`]'s checks, then `inner` (the dqkv program), then the partials of dqkv.
fn attn_back_tile_tc16_pm_body(
    l: &mut Launch<'_>,
    inner: fn(&mut Launch<'_>) -> GpuResult<()>,
) -> GpuResult<()> {
    const WHAT: &str = "SIM: attn_back_tile_tc16_v4_pm: d != 64, T nu e multiplu de 64, grila partiala, pm lipsa / nealiniat / suprapus sau pm_rows != B*T";
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? != 1 {
        return Ok(());
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let (qkv, p, dout, ds, dqkv) = (
        r64(l, 0x00)?,
        r64(l, 0x08)?,
        r64(l, 0x10)?,
        r64(l, 0x18)?,
        r64(l, 0x20)?,
    );
    let (t, c, heads, d) = (
        l.mem.read_u32(base + 0x28)? as usize,
        l.mem.read_u32(base + 0x2c)? as usize,
        l.mem.read_u32(base + 0x30)? as usize,
        l.mem.read_u32(base + 0x34)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if d != 64
        || c != 64 * heads
        || t == 0
        || !t.is_multiple_of(64)
        || gx != t / 64
        || gy != heads
        || gz == 0
    {
        return Err(bad(WHAT));
    }
    let rows = gz * t;
    let pp = 4 * (gz * heads * t * t) as u64;
    let pm = attn_pm_area(
        l,
        0x40,
        rows,
        3 * c,
        &[
            (qkv, 4 * (rows * 3 * c) as u64),
            (p, pp),
            (dout, 4 * (rows * c) as u64),
            (ds, pp),
            (dqkv, 4 * (rows * 3 * c) as u64),
        ],
        WHAT,
    )?;
    inner(l)?;
    let g = q8_f32s(l, dqkv, rows * 3 * c)?;
    let parts = q8_pm_partials(&g, rows, 3 * c);
    q8_write_f32s(l, pm, &parts);
    Ok(())
}

/// C-169 §63 (session 359, `docs/C-169_PAS_8BITI_PLAN.md` §63): what `tools/nak/out2/mm_s8_v9n_nt_rs_ns.sm86.sass`
/// needs — exactly `mm_s8_v9n_nt`'s shared memory and barrier (only the ending differs).
pub const MM_S8_V9N_RS_NS_NEEDS: Needs = MM_S8_V9N_NEEDS;

/// C-169 §63 (session 359): the CPU stand-in for the MEASURING program `mm_s8_v9n_nt_rs_ns` (`-DNOSTORE`, proba
/// `--mm-s8-desparte` D2) — [`mm_s8_v9n_nt_rs_on_cpu`]'s checks and value y, but element `i` of C is written (4 bytes)
/// ONLY when `y[i].to_bits()` equals the sentinel at cbuf0 0x740 (u32); every other element of C keeps what it held.
/// Anything `mm_s8_v9n_nt_rs` refuses is REFUSED here too, before any write.
pub fn mm_s8_v9n_nt_rs_ns_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let r = mm_s8_v9_rs_values(l, 128, 64)?;
    let sentinel = l.mem.read_u32(l.cbuf0 + MMA16_PUSH_BASE + 0x40)?;
    for (i, v) in r.out.iter().enumerate() {
        if v.to_bits() == sentinel {
            l.mem.write(r.c + 4 * i as u64, &v.to_le_bytes());
        }
    }
    Ok(())
}

/// C-169 §70 (session 365, `docs/C-169_PAS_8BITI_PLAN.md` §70): what `tools/nak/out2/mm_s8_v9n_nt_rs_pp.sm86.sass`
/// needs — exactly `mm_s8_v9n_nt`'s shared memory and barrier (the same two stages; only the order of the tiles differs).
pub const MM_S8_V9N_RS_PP_NEEDS: Needs = MM_S8_V9N_NEEDS;

/// C-169 §70: the most blocks the persistent program is launched with (`PP_GRID` in `mm_s8_v9.comp`): 48 SM × 3.
pub const MM_S8_PP_GRID: u32 = 144;

/// C-169 §70 (session 365): the CPU stand-in for the persistent `mm_s8_v9n_nt_rs_pp` (`-DPERSIST`). cbuf0 as
/// [`mm_s8_v9n_nt_rs_on_cpu`] plus `tiles_x` (u32) at 0x740 and `tiles` (u32) at 0x744; they must be exactly
/// n / 64 and n / 64 · m / 128 (at most 6 × 144: the program has 6 rounds), and the grid exactly
/// `[min(tiles, 144), 1, 1]` (else REFUSED before any write: the program would read and write outside A, B, C, or
/// leave tiles unwritten). Then block b writes tiles b, b + 144, …
/// (tile t = rows 128 · (t / tiles_x), columns 64 · (t % tiles_x)), each with `mm_s8_v9n_nt_rs`'s values: every tile
/// runs the same K loop and ending, so C gets the same bits.
pub fn mm_s8_v9n_nt_rs_pp_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let m = l.mem.read_u32(base + 0x20)?;
    let n = l.mem.read_u32(base + 0x24)?;
    let tiles_x = l.mem.read_u32(base + 0x40)?;
    let tiles = l.mem.read_u32(base + 0x44)?;
    if m == 0 || n == 0 || m % 128 != 0 || n % 64 != 0 {
        return Err(bad("SIM: mm_s8_v9n_nt_rs_pp: produs nealiniat"));
    }
    let want = (n / 64).checked_mul(m / 128);
    if tiles_x != n / 64 || Some(tiles) != want {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_pp: tiles_x / tiles nu sunt ale lui C",
        ));
    }
    if tiles > 6 * MM_S8_PP_GRID {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_pp: mai mult de 6 x 144 placi (programul are 6 runde)",
        ));
    }
    if l.grid != [tiles.min(MM_S8_PP_GRID), 1, 1] {
        return Err(bad(
            "SIM: mm_s8_v9n_nt_rs_pp: grila trebuie sa fie min(placi, 144) x 1 x 1",
        ));
    }
    let r = mm_s8_v9_rs_values_grid(l, 128, 64, false)?;
    let mut seen = alloc::vec![false; tiles as usize];
    let mut order = Vec::with_capacity(tiles as usize);
    for b in 0..l.grid[0] {
        let mut t = b;
        while t < tiles {
            if core::mem::replace(&mut seen[t as usize], true) {
                return Err(bad("SIM: mm_s8_v9n_nt_rs_pp: placa lucrata de doua ori"));
            }
            order.push(t);
            t += MM_S8_PP_GRID;
        }
    }
    if seen.iter().any(|s| !s) {
        return Err(bad("SIM: mm_s8_v9n_nt_rs_pp: placa nelucrata"));
    }
    for t in order {
        let (r0, c0) = (128 * (t / tiles_x) as usize, 64 * (t % tiles_x) as usize);
        for row in r0..r0 + 128 {
            let at = row * r.n + c0;
            q8_write_f32s(l, r.c + 4 * at as u64, &r.out[at..at + 64]);
        }
    }
    Ok(())
}

/// `mm_s8`'s cbuf0 reading, refusals and product after the block check (shared by `mm_s8` and `mm_s8_v9*`).
fn mm_s8_arith_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::{mm_tc, mma_s8};
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & !(mm_tc::TA | mm_tc::TB | mm_tc::BIAS) != 0 {
        return Err(bad("SIM: mm_s8: biti de optiuni necunoscuti"));
    }
    if (l.grid[0] as usize) < n.div_ceil(128) || (l.grid[1] as usize) < m.div_ceil(128) {
        return Err(bad("SIM: mm_s8: grila nu acopera C (nemodelat)"));
    }
    let i8s = |l: &Launch<'_>, va: u64, len: usize| -> GpuResult<Vec<i8>> {
        let mut raw = alloc::vec![0u8; len];
        l.mem.read(va, &mut raw)?;
        Ok(raw.into_iter().map(|v| v as i8).collect())
    };
    let x = i8s(l, a, m * k)?;
    let y = i8s(l, b, k * n)?;
    let bias = if flags & mm_tc::BIAS != 0 {
        let mut raw = alloc::vec![0u8; 4 * n];
        l.mem.read(bias_va, &mut raw)?;
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|w| i32::from_le_bytes(*w))
                .collect::<Vec<i32>>(),
        )
    } else {
        None
    };
    let p = mma_s8::ProductS8 {
        a: &x,
        b: &y,
        bias: bias.as_deref(),
        m,
        n,
        k,
        flags,
    };
    let out = mma_s8::mm_s8_wrap(&p).ok_or_else(|| bad("SIM: mm_s8: intrari invalide"))?;
    let raw: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    l.mem.write(c, &raw);
    Ok(())
}

/// `mm_tc` / `mm_tc128` after the block check: cbuf0, refusals and the product, for C tiles of `tile`×`tile`.
fn mm_tc_tiles_on_cpu(l: &mut Launch<'_>, tile: usize) -> GpuResult<()> {
    mm_tc_tiles_mn_on_cpu(l, tile, tile)
}

/// [`mm_tc_tiles_on_cpu`] with tiles of `tile_m` rows × `tile_n` columns of C (the grid must cover C).
fn mm_tc_tiles_mn_on_cpu(l: &mut Launch<'_>, tile_m: usize, tile_n: usize) -> GpuResult<()> {
    use gpu_compute::mm_tc;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & !(mm_tc::TA | mm_tc::TB | mm_tc::BIAS) != 0 {
        return Err(bad("SIM: mm_tc: biti de optiuni necunoscuti"));
    }
    if (l.grid[0] as usize) < n.div_ceil(tile_n) || (l.grid[1] as usize) < m.div_ceil(tile_m) {
        return Err(bad("SIM: mm_tc: grila nu acopera C (nemodelat)"));
    }
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let bias = if flags & mm_tc::BIAS != 0 {
        Some(l.mem.read_f32s(bias_va, n)?)
    } else {
        None
    };
    let p = mm_tc::Product {
        a: &x,
        b: &y,
        bias: bias.as_deref(),
        m,
        n,
        k,
        flags,
    };
    let out =
        mm_tc::model(&p).ok_or_else(|| bad("SIM: mm_tc: intrari invalide (f16 sau dimensiuni)"))?;
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// C-157 p.2 (`docs/C-160_P7_LIPIRE_GELU_TC.md`): what `tools/nak/out2/mm_tc_gelu.sm86.sass` needs — `mm_tc`'s.
pub const MM_TC_GELU_NEEDS: Needs = MM_TC_NEEDS;

/// C-157 p.2: the CPU stand-in for `tools/nak/out2/mm_tc_gelu.sm86.sass` (session 199): [`mm_tc_on_cpu`]'s product
/// unchanged, then each element of C is `gpu_compute::layer::gelu_tr_gpu_back`(u[row, col], v) — `gelu_tr` mode 1
/// with the tensor-core sum v in place of g. cbuf0 as `mm_tc` with `u` in the bias slot (0x718); the BIAS flag is
/// refused (the program has no bias), and so is a C overlapping u (other blocks would read u already overwritten).
pub fn mm_tc_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_gelu_with(l, gpu_compute::layer::gelu_tr_gpu_back)
}

/// [`mm_tc_gelu_on_cpu`] with `gpu_compute::layer::gelu_tr_back_unfused_gpu` (Φ + u·φ in two roundings): what the
/// program would do if NAK had compiled its epilogue unlike `gelu_tr`'s. Not a model of our program — T207 registers
/// it to show the bit-for-bit comparison catches that difference.
pub fn mm_tc_gelu_unfused_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    mm_tc_gelu_with(l, gpu_compute::layer::gelu_tr_back_unfused_gpu)
}

fn mm_tc_gelu_with(l: &mut Launch<'_>, f: fn(f32, f32) -> f32) -> GpuResult<()> {
    if l.block != [128, 1, 1] || l.grid[2] != 1 {
        return Err(bad("SIM: mm_tc_gelu cere blocuri de 128x1x1"));
    }
    mm_tc_gelu_tiles(l, f, 64, 64)
}

/// C-168 p.5 P5b (session 291, `docs/C-168_P5_LIPIRE_PLAN.md` §7): what `tools/nak/out2/mm_tc_v7_gelu.sm86.sass`
/// needs — `mm_tc_v7`'s (only the store differs).
pub const MM_TC_V7_GELU_NEEDS: Needs = MM_TC_V7_NEEDS;
/// C-168 p.5 P5b: what `tools/nak/out2/mm_tc_v8_gelu.sm86.sass` needs — `mm_tc_v8`'s.
pub const MM_TC_V8_GELU_NEEDS: Needs = MM_TC_V8_NEEDS;
/// C-168 p.5 P5b: what `tools/nak/out2/mm_tc_v8n_gelu.sm86.sass` needs — `mm_tc_v8n`'s.
pub const MM_TC_V8N_GELU_NEEDS: Needs = MM_TC_V8N_NEEDS;

/// C-168 p.5 P5b (session 291): the CPU stand-in for `tools/nak/out2/mm_tc_v7_gelu.sm86.sass` — `mm_tc_v7`'s K loop
/// (the same f16 values through the same `hmma` chain as `mm_tc`, os-490) with `mm_tc_gelu`'s store, so the
/// arithmetic is [`mm_tc_gelu_on_cpu`]'s: blocks of 128×1×1, 64×64 tiles, aligned products only (anything else
/// REFUSED, no write), BIAS and a C overlapping u refused.
pub fn mm_tc_v7_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_gelu(
        l,
        [128, 1, 1],
        64,
        64,
        [
            "SIM: mm_tc_v7_gelu cere blocuri de 128x1x1",
            "SIM: mm_tc_v7_gelu: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5b (session 291): the CPU stand-in for `tools/nak/out2/mm_tc_v8_gelu.sm86.sass` — [`mm_tc_v8_on_cpu`]'s
/// product with `mm_tc_gelu`'s store: blocks of 256×1×1, 128×128 tiles, aligned only; the rest as
/// [`mm_tc_v7_gelu_on_cpu`].
pub fn mm_tc_v8_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_gelu(
        l,
        [256, 1, 1],
        128,
        128,
        [
            "SIM: mm_tc_v8_gelu cere blocuri de 256x1x1",
            "SIM: mm_tc_v8_gelu: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5b (session 291): the CPU stand-in for `tools/nak/out2/mm_tc_v8n_gelu.sm86.sass` —
/// [`mm_tc_v8n_on_cpu`]'s product with `mm_tc_gelu`'s store: blocks of 128×1×1, 128×64 tiles, aligned only.
pub fn mm_tc_v8n_gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_gelu(
        l,
        [128, 1, 1],
        128,
        64,
        [
            "SIM: mm_tc_v8n_gelu cere blocuri de 128x1x1",
            "SIM: mm_tc_v8n_gelu: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

fn fast_gelu(
    l: &mut Launch<'_>,
    block: [u32; 3],
    tile_m: usize,
    tile_n: usize,
    why: [&'static str; 2],
) -> GpuResult<()> {
    if l.block != block || l.grid[2] != 1 {
        return Err(bad(why[0]));
    }
    if !tc_aligned(l)? {
        return Err(bad(why[1]));
    }
    mm_tc_gelu_tiles(l, gpu_compute::layer::gelu_tr_gpu_back, tile_m, tile_n)
}

/// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): what `tools/nak/out2/mm_tc_v7_geluf.sm86.sass`
/// needs — `mm_tc_v7`'s (only the store differs: one more write per element).
pub const MM_TC_V7_GELUF_NEEDS: Needs = MM_TC_V7_NEEDS;
/// C-168 p.5 P5c: what `tools/nak/out2/mm_tc_v8_geluf.sm86.sass` needs — `mm_tc_v8`'s.
pub const MM_TC_V8_GELUF_NEEDS: Needs = MM_TC_V8_NEEDS;
/// C-168 p.5 P5c: what `tools/nak/out2/mm_tc_v8n_geluf.sm86.sass` needs — `mm_tc_v8n`'s.
pub const MM_TC_V8N_GELUF_NEEDS: Needs = MM_TC_V8N_NEEDS;

/// C-168 p.5 P5c (session 293): the CPU stand-in for `tools/nak/out2/mm_tc_v7_geluf.sm86.sass` — [`mm_tc_v7_on_cpu`]
/// unchanged (C = u = op(A)·op(B) (+ bias), the same bits as `mm_tc`), then `act[i]` = `gelu_tr` mode 0 of the value
/// just written (`gpu_compute::layer::gelu_tr_gpu(u, None)`), `act` read at cbuf0 0x730. Blocks of 128×1×1, 64×64 tiles,
/// aligned products only; `act` at 0, unaligned (4) or overlapping A, B, C or the bias is REFUSED with nothing written.
pub fn mm_tc_v7_geluf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_geluf(
        l,
        [128, 1, 1],
        64,
        64,
        [
            "SIM: mm_tc_v7_geluf cere blocuri de 128x1x1",
            "SIM: mm_tc_v7_geluf: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5c (session 293): the CPU stand-in for `tools/nak/out2/mm_tc_v8_geluf.sm86.sass` — [`mm_tc_v8_on_cpu`]
/// then act = GELU(C): blocks of 256×1×1, 128×128 tiles; the rest as [`mm_tc_v7_geluf_on_cpu`].
pub fn mm_tc_v8_geluf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_geluf(
        l,
        [256, 1, 1],
        128,
        128,
        [
            "SIM: mm_tc_v8_geluf cere blocuri de 256x1x1",
            "SIM: mm_tc_v8_geluf: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5c (session 293): the CPU stand-in for `tools/nak/out2/mm_tc_v8n_geluf.sm86.sass` —
/// [`mm_tc_v8n_on_cpu`] then act = GELU(C): blocks of 128×1×1, 128×64 tiles; the rest as [`mm_tc_v7_geluf_on_cpu`].
pub fn mm_tc_v8n_geluf_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_geluf(
        l,
        [128, 1, 1],
        128,
        64,
        [
            "SIM: mm_tc_v8n_geluf cere blocuri de 128x1x1",
            "SIM: mm_tc_v8n_geluf: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

fn fast_geluf(
    l: &mut Launch<'_>,
    block: [u32; 3],
    tile_m: usize,
    tile_n: usize,
    why: [&'static str; 2],
) -> GpuResult<()> {
    if l.block != block || l.grid[2] != 1 {
        return Err(bad(why[0]));
    }
    if !tc_aligned(l)? {
        return Err(bad(why[1]));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias = l.mem.read_u64(base + 0x18)?;
    let m = u64::from(l.mem.read_u32(base + 0x20)?);
    let n = u64::from(l.mem.read_u32(base + 0x24)?);
    let k = u64::from(l.mem.read_u32(base + 0x28)?);
    let flags = l.mem.read_u32(base + 0x2c)?;
    let act = l.mem.read_u64(base + 0x30)?;
    if act == 0 || !act.is_multiple_of(4) {
        return Err(bad("SIM: mm_tc_geluf: act la 0 sau nealiniat"));
    }
    let over = |va: u64, len: u64| va < act + 4 * m * n && act < va + len;
    if over(c, 4 * m * n)
        || over(a, 4 * m * k)
        || over(b, 4 * k * n)
        || (flags & 4 != 0 && over(bias, 4 * n))
    {
        return Err(bad(
            "SIM: mm_tc_geluf: act se suprapune cu A, B, C sau bias",
        ));
    }
    mm_tc_tiles_mn_on_cpu(l, tile_m, tile_n)?;
    let u = l.mem.read_f32s(c, (m * n) as usize)?;
    let y: Vec<f32> = u
        .iter()
        .map(|&u| gpu_compute::layer::gelu_tr_gpu(u, None))
        .collect();
    l.mem.write_f32s(act, &y);
    Ok(())
}

/// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): what `tools/nak/out2/mm_tc_v7_res.sm86.sass` needs —
/// `mm_tc_v7`'s (only the store differs: one more read and one f32 add per element).
pub const MM_TC_V7_RES_NEEDS: Needs = MM_TC_V7_NEEDS;
/// C-168 p.5 P5d: what `tools/nak/out2/mm_tc_v8_res.sm86.sass` needs — `mm_tc_v8`'s.
pub const MM_TC_V8_RES_NEEDS: Needs = MM_TC_V8_NEEDS;
/// C-168 p.5 P5d: what `tools/nak/out2/mm_tc_v8n_res.sm86.sass` needs — `mm_tc_v8n`'s.
pub const MM_TC_V8N_RES_NEEDS: Needs = MM_TC_V8N_NEEDS;
/// C-168 p.5 P5d: what `tools/nak/out2/mm_tc_v8r_res.sm86.sass` needs — `mm_tc_v8r`'s (= `mm_tc_v8`'s).
pub const MM_TC_V8R_RES_NEEDS: Needs = MM_TC_V8R_NEEDS;

/// C-168 p.5 P5d (session 294): the CPU stand-in for `tools/nak/out2/mm_tc_v7_res.sm86.sass` — [`mm_tc_v7_on_cpu`]'s
/// value (op(A)·op(B) (+ bias), the same bits as `mm_tc`), then `C[i] = res[i] + that value` with one `FADD.FTZ`
/// (`gpu_compute::math::add_f32_ftz`, the add of `vadd`), `res` read at cbuf0 0x730. Blocks of 128×1×1, 64×64 tiles,
/// aligned products only; `res` at 0, unaligned (4) or overlapping A, B, C or the bias is REFUSED with nothing written.
pub fn mm_tc_v7_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_res(
        l,
        [128, 1, 1],
        64,
        64,
        [
            "SIM: mm_tc_v7_res cere blocuri de 128x1x1",
            "SIM: mm_tc_v7_res: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5d (session 294): the CPU stand-in for `tools/nak/out2/mm_tc_v8_res.sm86.sass` — blocks of 256×1×1,
/// 128×128 tiles; the rest as [`mm_tc_v7_res_on_cpu`].
pub fn mm_tc_v8_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_res(
        l,
        [256, 1, 1],
        128,
        128,
        [
            "SIM: mm_tc_v8_res cere blocuri de 256x1x1",
            "SIM: mm_tc_v8_res: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5d (session 294): the CPU stand-in for `tools/nak/out2/mm_tc_v8n_res.sm86.sass` — blocks of 128×1×1,
/// 128×64 tiles; the rest as [`mm_tc_v7_res_on_cpu`].
pub fn mm_tc_v8n_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_res(
        l,
        [128, 1, 1],
        128,
        64,
        [
            "SIM: mm_tc_v8n_res cere blocuri de 128x1x1",
            "SIM: mm_tc_v8n_res: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

/// C-168 p.5 P5d (session 294): the CPU stand-in for `tools/nak/out2/mm_tc_v8r_res.sm86.sass` — `mm_tc_v8r`'s arithmetic
/// (= `mm_tc_v8`'s, [`mm_tc_v8r_on_cpu`]) with the residual add; blocks of 256×1×1, 128×128 tiles.
pub fn mm_tc_v8r_res_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    fast_res(
        l,
        [256, 1, 1],
        128,
        128,
        [
            "SIM: mm_tc_v8r_res cere blocuri de 256x1x1",
            "SIM: mm_tc_v8r_res: produs nealiniat (randuri multiplu de 4, adrese multiplu de 16)",
        ],
    )
}

fn fast_res(
    l: &mut Launch<'_>,
    block: [u32; 3],
    tile_m: usize,
    tile_n: usize,
    why: [&'static str; 2],
) -> GpuResult<()> {
    if l.block != block || l.grid[2] != 1 {
        return Err(bad(why[0]));
    }
    if !tc_aligned(l)? {
        return Err(bad(why[1]));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let bias = l.mem.read_u64(base + 0x18)?;
    let m = u64::from(l.mem.read_u32(base + 0x20)?);
    let n = u64::from(l.mem.read_u32(base + 0x24)?);
    let k = u64::from(l.mem.read_u32(base + 0x28)?);
    let flags = l.mem.read_u32(base + 0x2c)?;
    let res = l.mem.read_u64(base + 0x30)?;
    if res == 0 || !res.is_multiple_of(4) {
        return Err(bad("SIM: mm_tc_res: res la 0 sau nealiniat"));
    }
    let over = |va: u64, len: u64| va < res + 4 * m * n && res < va + len;
    if over(c, 4 * m * n)
        || over(a, 4 * m * k)
        || over(b, 4 * k * n)
        || (flags & 4 != 0 && over(bias, 4 * n))
    {
        return Err(bad("SIM: mm_tc_res: res se suprapune cu A, B, C sau bias"));
    }
    let x = l.mem.read_f32s(res, (m * n) as usize)?;
    mm_tc_tiles_mn_on_cpu(l, tile_m, tile_n)?;
    let v = l.mem.read_f32s(c, (m * n) as usize)?;
    let y: Vec<f32> = x
        .iter()
        .zip(&v)
        .map(|(&x, &v)| gpu_compute::math::add_f32_ftz(x, v))
        .collect();
    l.mem.write_f32s(c, &y);
    Ok(())
}

fn mm_tc_gelu_tiles(
    l: &mut Launch<'_>,
    f: fn(f32, f32) -> f32,
    tile_m: usize,
    tile_n: usize,
) -> GpuResult<()> {
    use gpu_compute::mm_tc;
    if l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + MMA16_PUSH_BASE;
    let a = l.mem.read_u64(base)?;
    let b = l.mem.read_u64(base + 0x08)?;
    let c = l.mem.read_u64(base + 0x10)?;
    let u_va = l.mem.read_u64(base + 0x18)?;
    let m = l.mem.read_u32(base + 0x20)? as usize;
    let n = l.mem.read_u32(base + 0x24)? as usize;
    let k = l.mem.read_u32(base + 0x28)? as usize;
    let flags = l.mem.read_u32(base + 0x2c)?;
    if flags & !(mm_tc::TA | mm_tc::TB) != 0 {
        return Err(bad("SIM: mm_tc_gelu: biti de optiuni necunoscuti sau BIAS"));
    }
    if (l.grid[0] as usize) < n.div_ceil(tile_n) || (l.grid[1] as usize) < m.div_ceil(tile_m) {
        return Err(bad("SIM: mm_tc_gelu: grila nu acopera C (nemodelat)"));
    }
    let bytes = 4 * (m * n) as u64;
    if c < u_va + bytes && u_va < c + bytes {
        return Err(bad("SIM: mm_tc_gelu: C se suprapune cu u"));
    }
    let x = l.mem.read_f32s(a, m * k)?;
    let y = l.mem.read_f32s(b, k * n)?;
    let u = l.mem.read_f32s(u_va, m * n)?;
    let p = mm_tc::Product {
        a: &x,
        b: &y,
        bias: None,
        m,
        n,
        k,
        flags,
    };
    let v = mm_tc::model(&p)
        .ok_or_else(|| bad("SIM: mm_tc_gelu: intrari invalide (f16 sau dimensiuni)"))?;
    let out: Vec<f32> = v.iter().zip(&u).map(|(&v, &u)| f(u, v)).collect();
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// C-83 I13: `vadd.comp` — cbuf0 a 0x28, b 0x30, c 0x38, n 0x40; blocks of 256.
pub fn vadd_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: vadd cere blocuri de 256x1x1, grila 1D, baza 0"));
    }
    let (a, b, c) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
        l.mem.read_u64(l.cbuf0 + 0x38)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x40)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let out = gpu_compute::layer::vadd_gpu(&l.mem.read_f32s(a, n)?, &l.mem.read_f32s(b, n)?);
    l.mem.write_f32s(c, &out);
    Ok(())
}

/// C-83 I13: what `layernorm` / `attention` need: shared memory (128 B / 2 176 B), no hardware barrier (one warp).
pub const LAYERNORM_NEEDS: Needs = Needs {
    shared_bytes: 128,
    barriers: 0,
};
pub const ATTENTION_NEEDS: Needs = Needs {
    shared_bytes: 4 * (512 + 32),
    barriers: 0,
};

/// C-155 point 2: what `layernorm256` needs: 32 bytes of shared memory (8 warp sums) and one hardware barrier.
pub const LAYERNORM256_NEEDS: Needs = Needs {
    shared_bytes: 32,
    barriers: 1,
};

/// C-155 point 2: `layernorm256.comp` — the same cbuf as `layernorm.comp` (x 0x28, g 0x30, b 0x38, y 0x40, n 0x48,
/// inv_n 0x4c, eps 0x50); one block of 256; n at most 1024.
pub fn layernorm256_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid != [1, 1, 1] {
        return Err(bad("SIM: layernorm256 cere un bloc de 256x1x1"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, g, b, y) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let n = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let inv_n = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    let eps = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x50)?);
    if n == 0 || n > gpu_compute::layer::LN256_MAX_N {
        return Err(bad("SIM: layernorm256 cu n in afara 1..1024"));
    }
    if inv_n.to_bits() != (1.0 / n as f32).to_bits() {
        return Err(bad("SIM: layernorm256 cu inv_n diferit de 1/n"));
    }
    let out = gpu_compute::layer::layernorm_gpu256(
        &l.mem.read_f32s(x, n)?,
        &l.mem.read_f32s(g, n)?,
        &l.mem.read_f32s(b, n)?,
        eps,
    )?;
    l.mem.write_f32s(y, &out);
    Ok(())
}

/// C-155 point 3: what `argmax` needs: 96 bytes of shared memory (8 warp picks) and one hardware barrier.
pub const ARGMAX_NEEDS: Needs = Needs {
    shared_bytes: 96,
    barriers: 1,
};

/// C-155 point 3: `argmax.comp` — logits 0x28, result 0x30 (16-aligned), n 0x38; one block of 256. Writes the 4
/// words of `gpu_compute::model::argmax_result` (the program's result for any split of the elements: a maximum
/// with the lower index on ties needs no arithmetic) at the result address.
pub fn argmax_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid != [1, 1, 1] {
        return Err(bad("SIM: argmax cere un bloc de 256x1x1"));
    }
    let logits = l.mem.read_u64(l.cbuf0 + 0x28)?;
    let res = l.mem.read_u64(l.cbuf0 + 0x30)?;
    let n = l.mem.read_u32(l.cbuf0 + 0x38)? as usize;
    if !logits.is_multiple_of(4) || !res.is_multiple_of(16) {
        return Err(bad("SIM: argmax cu adrese nealiniate"));
    }
    let words = gpu_compute::model::argmax_result(&l.mem.read_f32s(logits, n)?);
    for (i, w) in words.iter().enumerate() {
        l.mem.write_u32(res + 4 * i as u64, *w);
    }
    Ok(())
}

/// C-83 I13: `layernorm.comp` — x 0x28, g 0x30, b 0x38, y 0x40, n 0x48, inv_n 0x4c, eps 0x50; one block of 32.
pub fn layernorm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid != [1, 1, 1] {
        return Err(bad("SIM: layernorm cere un bloc de 32x1x1"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (x, g, b, y) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let n = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let inv_n = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x4c)?);
    let eps = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x50)?);
    if n == 0 || inv_n.to_bits() != (1.0 / n as f32).to_bits() {
        return Err(bad("SIM: layernorm cu inv_n diferit de 1/n"));
    }
    let out = gpu_compute::layer::layernorm_gpu(
        &l.mem.read_f32s(x, n)?,
        &l.mem.read_f32s(g, n)?,
        &l.mem.read_f32s(b, n)?,
        eps,
    );
    l.mem.write_f32s(y, &out);
    Ok(())
}

/// C-83 I13: `attention.comp` — q 0x28, kc 0x30, vc 0x38, o 0x40, n_pos 0x48, n_emb 0x4c, d 0x50, scale 0x54; one
/// block of 32 per head (grid x = heads).
pub fn attention_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: attention cere blocuri de 32x1x1, grila = capete"));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (q, kc, vc, o) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let n_pos = l.mem.read_u32(l.cbuf0 + 0x48)? as usize;
    let e = l.mem.read_u32(l.cbuf0 + 0x4c)? as usize;
    let d = l.mem.read_u32(l.cbuf0 + 0x50)? as usize;
    let scale = f32::from_bits(l.mem.read_u32(l.cbuf0 + 0x54)?);
    let heads = l.grid[0] as usize;
    if n_pos == 0 || n_pos > 512 || d == 0 || d > 128 || heads * d > e {
        return Err(bad("SIM: attention cu forme in afara programului"));
    }
    let qs = l.mem.read_f32s(q, e)?;
    let ks = l.mem.read_f32s(kc, n_pos * e)?;
    let vs = l.mem.read_f32s(vc, n_pos * e)?;
    let args = gpu_compute::layer::AttnArgs { n_pos, e, d, scale };
    for h in 0..heads {
        let out = gpu_compute::layer::attention_head_gpu(&qs, &ks, &vs, &args, h);
        l.mem.write_f32s(o + 4 * (h * d) as u64, &out);
    }
    Ok(())
}

/// C-83 I13: `gelu.comp` — x 0x28, y 0x30, n 0x38; blocks of 256.
pub fn gelu_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: gelu cere blocuri de 256x1x1, grila 1D, baza 0"));
    }
    let (x, y) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x38)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let out: Vec<f32> = l
        .mem
        .read_f32s(x, n)?
        .into_iter()
        .map(gpu_compute::layer::gelu_gpu)
        .collect();
    l.mem.write_f32s(y, &out);
    Ok(())
}

/// C-147 step 2: what `q8_fused` needs: the 32 partial sums of `q8_matvec` (128 B), no hardware barrier (one warp).
pub const Q8_FUSED_NEEDS: Needs = Needs {
    shared_bytes: 128,
    barriers: 0,
};

/// C-147 step 2: the CPU stand-in for `tools/nak/out/q8_fused.sm86.sass` — W 0x28, x 0x30, bias 0x38, res 0x40,
/// y 0x48, k 0x50, v 0x58, rows 0x60, blocks 0x64, flags 0x68 (1 residual, 2 GELU, 4 K/V), split 0x6c; one block of
/// 32 per row. Every row: `q8::row_gpu_order` (as `q8_matvec`), `+ bias` and `res +` with `FADD.FTZ` (as `vadd`),
/// `gelu_gpu` (as `gelu`): the composition of the separate launches' models, in their order. Blocks past `rows`
/// write nothing; a pointer the flags do not use is never read.
pub fn q8_fused_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_fused_with(l, false)
}

/// C-155 point 4: what `q8_fused32` needs: the same 32 partial sums (128 B), no hardware barrier (one warp).
pub const Q8_FUSED32_NEEDS: Needs = Needs {
    shared_bytes: 128,
    barriers: 0,
};

/// C-155 point 4: the CPU stand-in for `tools/nak/out/q8_fused32.sm86.sass` — the cbuf of `q8_fused`, byte for byte;
/// x must be 16-aligned (the 128-bit loads: otherwise the launch is refused, as an unaligned `LDG.128` would fault).
/// Every row: `q8::row_gpu_order_w32` (as `q8_matvec32`), then the tail of `q8_fused`.
pub fn q8_fused32_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_fused_with(l, true)
}

fn q8_fused_with(l: &mut Launch<'_>, w32: bool) -> GpuResult<()> {
    use gpu_compute::math::add_f32_ftz;
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: q8_fused cere blocuri de 32x1x1, grila 1D, baza 0",
        ));
    }
    let r = |l: &Launch<'_>, o: u64| l.mem.read_u64(l.cbuf0 + o);
    let (w, x, bias, res) = (r(l, 0x28)?, r(l, 0x30)?, r(l, 0x38)?, r(l, 0x40)?);
    let (y, k, v) = (r(l, 0x48)?, r(l, 0x50)?, r(l, 0x58)?);
    let rows = l.mem.read_u32(l.cbuf0 + 0x60)? as u64;
    let blocks = l.mem.read_u32(l.cbuf0 + 0x64)? as usize;
    let flags = l.mem.read_u32(l.cbuf0 + 0x68)?;
    let split = l.mem.read_u32(l.cbuf0 + 0x6c)? as u64;
    if !(w | x | bias | res | y | k | v).is_multiple_of(4) {
        return Err(bad("SIM: q8_fused cu adrese nealiniate la 4"));
    }
    if w32 && !x.is_multiple_of(16) {
        return Err(bad("SIM: q8_fused32 cere x aliniat la 16"));
    }
    let row_bytes = blocks * gpu_compute::q8::BLOCK_BYTES;
    let xs = l.mem.read_f32s(x, blocks * gpu_compute::q8::BLOCK)?;
    let mut row = alloc::vec![0u8; row_bytes];
    for i in 0..rows.min(l.grid[0] as u64) {
        l.mem.read(w + i * row_bytes as u64, &mut row)?;
        let dot = if w32 {
            gpu_compute::q8::row_gpu_order_w32(&row, &xs)
        } else {
            gpu_compute::q8::row_gpu_order(&row, &xs)
        };
        let mut val = add_f32_ftz(dot, f32::from_bits(l.mem.read_u32(bias + 4 * i)?));
        if flags & 1 != 0 {
            val = add_f32_ftz(f32::from_bits(l.mem.read_u32(res + 4 * i)?), val);
        }
        if flags & 2 != 0 {
            val = gpu_compute::layer::gelu_gpu(val);
        }
        l.mem.write_u32(y + 4 * i, val.to_bits());
        if flags & 4 != 0 && i >= split {
            if i < 2 * split {
                l.mem.write_u32(k + 4 * (i - split), val.to_bits());
            } else if i < 3 * split {
                l.mem.write_u32(v + 4 * (i - 2 * split), val.to_bits());
            }
        }
    }
    Ok(())
}

/// C-83 I14: `embed.comp` — token row 0x28, position row 0x30 (both Q8_0), x 0x38, n 0x40; blocks of 256.
pub fn embed_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: embed cere blocuri de 256x1x1, grila 1D, baza 0"));
    }
    let (t, p, x) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
        l.mem.read_u64(l.cbuf0 + 0x38)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x40)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let bytes = n.div_ceil(gpu_compute::q8::BLOCK) * gpu_compute::q8::BLOCK_BYTES;
    let (mut tr, mut pr) = (alloc::vec![0u8; bytes], alloc::vec![0u8; bytes]);
    l.mem.read(t, &mut tr)?;
    l.mem.read(p, &mut pr)?;
    l.mem
        .write_f32s(x, &gpu_compute::model::embed_gpu(&tr, &pr, n));
    Ok(())
}

/// C-157 point 7: `embed_dev.comp` — token table 0x28, argmax result 0x30 (its word 0 = the token), position row 0x38,
/// x 0x40, n 0x48, vocab 0x4c, row stride in bytes 0x50; blocks of 256. The token row is `table + idx * stride`, read
/// only when `idx < vocab`; otherwise x[0..n] = NaN (0x7fc00000) and the table is not touched. The value is the same
/// `embed_gpu` as [`embed_on_cpu`] (the program keeps embed.comp's expression).
pub fn embed_dev_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [256, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad(
            "SIM: embed_dev cere blocuri de 256x1x1, grila 1D, baza 0",
        ));
    }
    let (t, r, p, x) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
        l.mem.read_u64(l.cbuf0 + 0x38)?,
        l.mem.read_u64(l.cbuf0 + 0x40)?,
    );
    let n = (l.mem.read_u32(l.cbuf0 + 0x48)? as u64).min(l.grid[0] as u64 * 256) as usize;
    let vocab = l.mem.read_u32(l.cbuf0 + 0x4c)?;
    let stride = l.mem.read_u32(l.cbuf0 + 0x50)? as u64;
    let idx = l.mem.read_u32(r)?;
    if idx >= vocab {
        l.mem
            .write_f32s(x, &alloc::vec![f32::from_bits(0x7fc0_0000); n]);
        return Ok(());
    }
    let bytes = n.div_ceil(gpu_compute::q8::BLOCK) * gpu_compute::q8::BLOCK_BYTES;
    let (mut tr, mut pr) = (alloc::vec![0u8; bytes], alloc::vec![0u8; bytes]);
    l.mem.read(t + idx as u64 * stride, &mut tr)?;
    l.mem.read(p, &mut pr)?;
    l.mem
        .write_f32s(x, &gpu_compute::model::embed_gpu(&tr, &pr, n));
    Ok(())
}

/// C-87 step 2: what `token.comp` (one program per token) needs: the attention's 2 176 B of shared memory.
pub const TOKEN_NEEDS: Needs = Needs {
    shared_bytes: 4 * (512 + 32),
    barriers: 0,
};

/// C-87 step 2: `token.comp` — list 0x28, sync 0x30, n 0x38; G workgroups of 32. The model walks the work list (256 B
/// per operation: operation at 0x20, grid at 0x24, arguments from 0x28) and runs each operation through the SAME model
/// as its separate launch, with the separate launch's block size; between operations it adds G to the barrier
/// counter, as the G workgroups would. It shows the list and its arguments are right; it does NOT model the grid
/// barrier's timing or coherence on a real SM (one operation is finished before the next starts, by construction).
pub fn token_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    // C-139: `token.comp` reads its work data with coherent loads
    // (`ld.global.strong.sys`, tools/nak/README.md) and its weights never
    // change, so the stale-read model does not apply inside it.
    let was = l.mem.set_in_program(false);
    let ran = token_ops(l);
    l.mem.set_in_program(was);
    ran
}

/// C-157 (session 239, `docs/C-157_TOKEN32.md`): `token32.comp` — the same list, constant buffer and checks as
/// `token.comp`, with the 13 operations of `kronos_token::op_number`; each runs through its separate program's model
/// with that program's block size (256 for `layernorm256`, `argmax`, `embed_dev`). What it shows and does not show is
/// what [`token_on_cpu`] says: the list and the arguments, not the grid barrier on a real SM; and that the 32-thread
/// bodies of `layernorm256` / `argmax` give the bits of the 256-thread programs is DEDUS from the source and the
/// listing (`docs/C-157_TOKEN32.md`), not modelled here.
pub fn token32_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let was = l.mem.set_in_program(false);
    let ran = token_ops_with(l, &TOKEN32_OPS);
    l.mem.set_in_program(was);
    ran
}

const TOKEN32_OPS: [(ProgramFn, u32); 13] = [
    (copy_b128_on_cpu, 256),
    (q8_matvec_on_cpu, 32),
    (vadd_on_cpu, 256),
    (layernorm_on_cpu, 32),
    (attention_on_cpu, 32),
    (gelu_on_cpu, 256),
    (embed_on_cpu, 256),
    (q8_fused_on_cpu, 32),
    (layernorm256_on_cpu, 256),
    (argmax_on_cpu, 256),
    (q8_fused32_on_cpu, 32),
    (q8_matvec32_on_cpu, 32),
    (embed_dev_on_cpu, 256),
];

/// What `token32.comp` needs: the attention's 2 176 B of shared memory, as `token.comp`.
pub const TOKEN32_NEEDS: Needs = TOKEN_NEEDS;

/// C-157 p.2 (session 277, `docs/C-157_TOKEN32_V3_LN.md`): `token32_v3.comp` — the operations of [`token32_on_cpu`]
/// plus 13 / 14: a `layernorm256` folded into the `q8_fused32` / `q8_matvec32` that reads its output. The folded
/// entry is the product's (arguments from 0x28) with the layernorm's arguments at 0xa0; the model runs the layernorm's
/// model on them (its constant buffer seen at entry + 0x78, so its 0x28 is the entry's 0xa0) and then the product's
/// model on the entry, refusing n > 768 or n ≠ 32 × blocks (the program keeps 24 values per lane). It shows the list
/// and the arguments; that the SASS gives the bits of the separate programs is DEDUS from the listing.
pub fn token32v3_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let was = l.mem.set_in_program(false);
    let ran = token_ops_with(l, &TOKEN32_V3_OPS);
    l.mem.set_in_program(was);
    ran
}

fn ln_folded(l: &mut Launch<'_>, blocks_at: u64, product: ProgramFn) -> GpuResult<()> {
    let e = l.cbuf0;
    let n = l.mem.read_u32(e + 0xa0 + 0x20)?;
    let blocks = l.mem.read_u32(e + blocks_at)?;
    if n == 0 || n > 768 || blocks.checked_mul(32) != Some(n) {
        return Err(bad(
            "SIM: token32_v3: layernorm lipit cu n > 768 sau n != 32 x blocuri",
        ));
    }
    layernorm256_on_cpu(&mut Launch {
        mem: l.mem,
        cbuf0: e + 0x78,
        grid: [1, 1, 1],
        block: [256, 1, 1],
    })?;
    product(l)
}

fn ln_fused32_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    ln_folded(l, 0x64, q8_fused32_on_cpu)
}

fn ln_matvec32_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    ln_folded(l, 0x44, q8_matvec32_on_cpu)
}

const TOKEN32_V3_OPS: [(ProgramFn, u32); 15] = [
    (copy_b128_on_cpu, 256),
    (q8_matvec_on_cpu, 32),
    (vadd_on_cpu, 256),
    (layernorm_on_cpu, 32),
    (attention_on_cpu, 32),
    (gelu_on_cpu, 256),
    (embed_on_cpu, 256),
    (q8_fused_on_cpu, 32),
    (layernorm256_on_cpu, 256),
    (argmax_on_cpu, 256),
    (q8_fused32_on_cpu, 32),
    (q8_matvec32_on_cpu, 32),
    (embed_dev_on_cpu, 256),
    (ln_fused32_on_cpu, 32),
    (ln_matvec32_on_cpu, 32),
];

/// C-157 p.2 (session 274, `docs/C-157_TOKEN32_CEAS.md`): `token32_v2c.comp` — [`token32_on_cpu`] (the same list and
/// results) plus the clock area at cbuf 0x40 (n·G + n + 1 + G words, `nvidia_ga104::token_clock`). The numbers written
/// there are INVENTED (SIMULARE): workgroup g's work on operation k = 1 000 + 37·op + (g mod 5)·3 cycles, a barrier of
/// 400 cycles after the slowest, workgroup 0's clock starting at 0xffff_f000 (so the wrap is exercised), and n − 1 + (g
/// mod 3) counter reads per workgroup. They only let the driver's reading of the area be checked; they say nothing
/// about the board.
pub fn token32c_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let clock = l.mem.read_u64(l.cbuf0 + 0x40)?;
    if clock == 0 || !clock.is_multiple_of(4) {
        return Err(bad("SIM: token32_v2c: zona ceasului lipsa sau nealiniata"));
    }
    token32_on_cpu(l)?;
    let (list, n, g) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u32(l.cbuf0 + 0x38)? as u64,
        l.grid[0] as u64,
    );
    let mut start = 0xffff_f000u32;
    for k in 0..n {
        let op = l.mem.read_u32(list + 256 * k + 0x20)?;
        l.mem.write_u32(clock + 4 * (n * g + k), start);
        let mut slowest = 0u32;
        for i in 0..g {
            let w = 1_000 + 37 * op + (i % 5) as u32 * 3;
            slowest = slowest.max(w);
            l.mem.write_u32(clock + 4 * (k * g + i), w);
        }
        start = start.wrapping_add(slowest + 400);
    }
    l.mem.write_u32(clock + 4 * (n * g + n), start);
    for i in 0..g {
        l.mem
            .write_u32(clock + 4 * (n * g + n + 1 + i), (n - 1 + i % 3) as u32);
    }
    Ok(())
}

fn token_ops(l: &mut Launch<'_>) -> GpuResult<()> {
    const OPS: [(ProgramFn, u32); 7] = [
        (copy_b128_on_cpu, 256),
        (q8_matvec_on_cpu, 32),
        (vadd_on_cpu, 256),
        (layernorm_on_cpu, 32),
        (attention_on_cpu, 32),
        (gelu_on_cpu, 256),
        (embed_on_cpu, 256),
    ];
    token_ops_with(l, &OPS)
}

fn token_ops_with(l: &mut Launch<'_>, ops: &[(ProgramFn, u32)]) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: token cere blocuri de 32x1x1, grila 1D, baza 0"));
    }
    let (list, sync) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
    );
    let n = l.mem.read_u32(l.cbuf0 + 0x38)? as u64;
    if n == 0 {
        return Err(bad("SIM: token fara operatii"));
    }
    // Session 237: `token.comp` reads gl_NumWorkGroups.x from NVK's root table at 0x0c (listing lines 3188 / 3226:
    // c[0x0][0xc]) for its block stride and the barrier target; 0 there = `vb += 0` (a hang) on the board.
    if l.mem.read_u32(l.cbuf0 + 0x0c)? != l.grid[0] {
        return Err(bad(
            "SIM: token: numarul grupurilor de la 0x0c difera de grila (programul il citeste de acolo)",
        ));
    }
    if l.mem.read_u32(sync)? != 0 {
        return Err(bad(
            "SIM: token: contorul barierei nu a fost golit inainte de lansare",
        ));
    }
    let g = l.grid[0];
    for k in 0..n {
        let e = list + 256 * k;
        let op = l.mem.read_u32(e + 0x20)? as usize;
        let grid = l.mem.read_u32(e + 0x24)?;
        let &(run, block) = ops
            .get(op)
            .ok_or(bad("SIM: token: operatie necunoscuta in lista"))?;
        if grid == 0 {
            return Err(bad("SIM: token: operatie cu grila 0"));
        }
        run(&mut Launch {
            mem: l.mem,
            cbuf0: e,
            grid: [grid, 1, 1],
            block: [block, 1, 1],
        })?;
        if k + 1 < n {
            l.mem.write_u32(sync, (k as u32 + 1) * g);
        }
    }
    Ok(())
}

/// C-157 (docs/C-157_PROBA_BARIERA.md): what `grid_barrier.comp` needs — no shared memory, no hardware barrier
/// beyond the workgroup's own.
pub const GRID_BARRIER_NEEDS: Needs = Needs {
    shared_bytes: 0,
    barriers: 0,
};

/// C-157: the grid-barrier probe — sync 0x28, data 0x30, out 0x38, rounds 0x40; G workgroups of 32. The model plays
/// the G workgroups round by round as a CORRECT grid barrier would order them: every workgroup writes its word, the
/// counter reaches k·G, then every workgroup reads its neighbour's word (in a rotated order each round, so no single
/// order is baked in). It shows the arguments, the two halves and the expected results (counter R·G, out = 0); it says
/// NOTHING about whether the barrier holds on a real SM (residency, L1 coherence, hangs) — that is the board's job.
pub fn grid_barrier_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    if l.block != [32, 1, 1] || l.grid[1] != 1 || l.grid[2] != 1 || l.mem.read_u64(l.cbuf0)? != 0 {
        return Err(bad("SIM: bariera cere blocuri de 32x1x1, grila 1D, baza 0"));
    }
    let (sync, data, out) = (
        l.mem.read_u64(l.cbuf0 + 0x28)?,
        l.mem.read_u64(l.cbuf0 + 0x30)?,
        l.mem.read_u64(l.cbuf0 + 0x38)?,
    );
    let rounds = l.mem.read_u32(l.cbuf0 + 0x40)?;
    let g = l.grid[0] as u64;
    if g == 0 || rounds == 0 {
        return Err(bad("SIM: bariera fara grupuri sau fara runde"));
    }
    // the program reads gl_NumWorkGroups.x from NVK's root table at 0x0c (listing: c[0x0][0xc])
    if l.mem.read_u32(l.cbuf0 + 0x0c)? as u64 != g {
        return Err(bad(
            "SIM: bariera: numarul grupurilor de la 0x0c difera de grila (programul il citeste de acolo)",
        ));
    }
    if l.mem.read_u32(sync)? != 0 {
        return Err(bad(
            "SIM: bariera: contorul nu a fost golit inainte de lansare",
        ));
    }
    // the buffers must exist (a real program would fault on them)
    l.mem.read_u32(data + 4 * (2 * g - 1))?;
    l.mem.read_u32(out + 4 * (g - 1))?;
    let mut wrong = alloc::vec![0u32; g as usize];
    for k in 1..=rounds {
        let half = (k as u64 & 1) * g;
        for w in 0..g {
            l.mem.write_u32(data + 4 * (half + w), k);
            let c = l.mem.read_u32(sync)?;
            l.mem.write_u32(sync, c.wrapping_add(1));
        }
        if l.mem.read_u32(sync)? != k.wrapping_mul(g as u32) {
            return Err(bad("SIM: bariera: contorul nu a ajuns la k*G"));
        }
        for i in 0..g {
            let w = (i + k as u64) % g;
            if l.mem.read_u32(data + 4 * (half + (w + 1) % g))? != k {
                wrong[w as usize] += 1;
            }
        }
    }
    for (w, &n) in wrong.iter().enumerate() {
        l.mem.write_u32(out + 4 * w as u64, n);
    }
    Ok(())
}

// ---- C-173 point 3, step D1 (session 427, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §12): dS stored as f16 half rows

/// Reads dS `[B, H, T, T]` as `attn_back_tile_tc16_h16` sees it: for every row i and key tile kt ≤ i / 64, the 64
/// halves at bytes `ds + 4 (base + i T + 64 kt) + 2 c` widened to f32 (exact); every other element 0 (the program never
/// reads it: its per-element selects keep only j ≤ i). T must be a multiple of 64.
fn ds_half_rows_to_f32(
    l: &Launch<'_>,
    ds: u64,
    s: &gpu_compute::layer::AttnShape,
) -> GpuResult<Vec<f32>> {
    let t = s.t;
    let mut out = alloc::vec![0.0f32; s.batch * s.heads * t * t];
    for bh in 0..s.batch * s.heads {
        for i in 0..t {
            for kt in 0..=i / 64 {
                let at = (bh * t + i) * t + 64 * kt;
                let words = l.mem.read_f32s(ds + 4 * at as u64, 32)?;
                for (k, w) in words.iter().enumerate() {
                    let u = w.to_bits();
                    out[at + 2 * k] = gpu_compute::mma::f16_to_f32((u & 0xffff) as u16);
                    out[at + 2 * k + 1] = gpu_compute::mma::f16_to_f32((u >> 16) as u16);
                }
            }
        }
    }
    Ok(out)
}

/// C-173 p.3 D1 (session 427): what `tools/nak/out2/attn_back_tile0_tc_h16.sm86.sass` needs — v4's 33 792 bytes and
/// one barrier (the dump's `Shared size`).
pub const ATTN_BACK_TILE0_TC_H16_NEEDS: Needs = ATTN_BACK_TILE0_TC_V4_NEEDS;

/// C-173 p.3 D1 (session 427): the CPU stand-in for `attn_back_tile0_tc_h16` (`attn_back_tile0_tc_v4.comp -DH16`) —
/// v5's dS rounded to f16 (`f32_to_f16`, RNE with subnormals: `F2FP.PACK_AB` as in `attn_back_tile_tc16_v4`) and
/// written as **half rows**: for block x, every row i of its row tile and every key tile jt ≤ x, the 32 words at
/// `ds + 4 (base + i T + 64 jt)` = the 64 halves of dS (low half first; 0 above the diagonal), and the next 32 words =
/// pass 1's dP (f32, `back0_dp_with`: the program stores dP whole and pass 2 overwrites only the first half). Tiles
/// jt > x are left as they were. Only aligned shapes with **T a multiple of 64**, d = C / H ≤ 64, a mode of 0
/// (another mode: nothing written); anything else is REFUSED (no write).
pub fn attn_back_tile0_tc_h16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape};
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? != 0 {
        return Ok(());
    }
    if l.block != [256, 1, 1]
        || l.mem.read_u64(l.cbuf0)? != 0
        || l.mem.read_u32(l.cbuf0 + 0x8)? != 0
    {
        return Err(bad(
            "SIM: attn_back_tile0_tc_h16: bloc / baza grupurilor nemodelate",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    let (qkv, p, dout, ds) = (r64(l, 0x00)?, r64(l, 0x08)?, r64(l, 0x10)?, r64(l, 0x18)?);
    let (t, c, heads, d) = (
        r32(l, 0x28)? as usize,
        r32(l, 0x2c)? as usize,
        r32(l, 0x30)? as usize,
        r32(l, 0x34)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x3c)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    let aligned = [qkv, p, dout, ds].iter().all(|a| a.is_multiple_of(16));
    if !aligned
        || heads == 0
        || d == 0
        || d * heads != c
        || d > ATTN_TILE_MAX_D
        || !d.is_multiple_of(4)
        || t == 0
        || !t.is_multiple_of(64)
        || gy > heads
        || gx > t / 64
    {
        return Err(bad(
            "SIM: attn_back_tile0_tc_h16: forma nealiniata, T nu e multiplu de 64, d != C/H sau grila prea mare",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile0_tc_h16: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let p_v = l.mem.read_f32s(p, np)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let v = gpu_compute::attn_tc::Back0Variant::PROGRAM;
    let dp = gpu_compute::attn_tc::back0_dp_with(&s, &qkv_v, &dout_v, gpu_compute::mma::GA104_OS335, v)
        .ok_or_else(|| {
            bad("SIM: attn_back_tile0_tc_h16: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
        })?;
    let dsv = gpu_compute::attn_tc::back0_tail(&s, &p_v, &dp, scale, v);
    for b in 0..gz {
        for h in 0..gy {
            for i in 0..(64 * gx).min(t) {
                for jt in 0..=i / 64 {
                    let at = ((b * heads + h) * t + i) * t + 64 * jt;
                    let mut words = [0.0f32; 64];
                    for k in 0..32 {
                        let lo = u32::from(gpu_compute::mma::f32_to_f16(dsv[at + 2 * k]));
                        let hi = u32::from(gpu_compute::mma::f32_to_f16(dsv[at + 2 * k + 1]));
                        words[k] = f32::from_bits(lo | hi << 16);
                    }
                    words[32..].copy_from_slice(&dp[at + 32..at + 64]);
                    l.mem.write_f32s(ds + 4 * at as u64, &words);
                }
            }
        }
    }
    Ok(())
}

/// C-173 p.3 D1 (session 427): what `tools/nak/out2/attn_back_tile_tc16_h16.sm86.sass` needs — tc16's 16 KiB, one barrier.
pub const ATTN_BACK_TILE_TC16_H16_NEEDS: Needs = ATTN_BACK_TILE_TC16_V4_NEEDS;

/// C-173 p.3 D1 (session 427): the CPU stand-in for `attn_back_tile_tc16_h16` (`attn_back_tile_tc16_v4.comp -DH16`) —
/// [`attn_back_tile_tc16_v4_on_cpu`] with dS read as the f16 half rows of `attn_back_tile0_tc_h16`
/// ([`ds_half_rows_to_f32`]; widened to f32 and rounded back to the same halves at the load, so the values in shared
/// memory are tc16_v4's for the dS that was rounded). Only aligned shapes with T a multiple of 64; anything else is
/// REFUSED (no write); a mode other than 1 exits at once.
pub fn attn_back_tile_tc16_h16_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? != 1 {
        return Ok(());
    }
    let mut aligned = true;
    for o in [0x00, 0x08, 0x10, 0x18] {
        aligned &= l.mem.read_u64(base + o)?.is_multiple_of(16);
    }
    let t = l.mem.read_u32(base + 0x28)?;
    let d = l.mem.read_u32(base + 0x34)?;
    if !aligned || t == 0 || !t.is_multiple_of(64) || !d.is_multiple_of(4) {
        return Err(bad(
            "SIM: attn_back_tile_tc16_h16: forma nealiniata (T multiplu de 64, d de 4, adrese de 16)",
        ));
    }
    attn_back_tile_tc_core(l, true)
}

/// C-173 F step F-d (session 433): what `tools/nak/out2/attn_back_tile_tc16_h16_dq.sm86.sass` needs — tc16's 16 KiB,
/// one barrier (the same source as `attn_back_tile_tc16_h16`, pass 0 only).
pub const ATTN_BACK_TILE_TC16_H16_DQ_NEEDS: Needs = ATTN_BACK_TILE_TC16_V4_NEEDS;

/// C-173 F step F-d (session 433): the CPU stand-in for `attn_back_tile_tc16_h16_dq` (`attn_back_tile_tc16_v4.comp
/// -DH16 -DDQ_ONLY`) — pass 0 of [`attn_back_tile_tc16_h16_on_cpu`] alone: dQ = dS·K from the f16 half rows
/// ([`ds_half_rows_to_f32`]), written to the dQ columns of dqkv for the row tiles of the grid; p and dout are **not
/// read** (the program never loads them) and the dK / dV columns are **not written**. The same checks as
/// `attn_back_tile_tc16_h16` (aligned, T a multiple of 64, d = C / H ≤ 64, the grid inside H and T / 64), anything else
/// REFUSED (no write); a mode other than 1 exits at once. dQ comes from `gpu_compute::attn_tc::model` (its pass 0
/// reads only dS and K) with P and dO given as zeros.
pub fn attn_back_tile_tc16_h16_dq_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::{ATTN_TILE_MAX_D, AttnShape};
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    if l.mem.read_u32(base + 0x38)? != 1 {
        return Ok(());
    }
    if l.block != [256, 1, 1]
        || l.mem.read_u64(l.cbuf0)? != 0
        || l.mem.read_u32(l.cbuf0 + 0x8)? != 0
    {
        return Err(bad(
            "SIM: attn_back_tile_tc16_h16_dq: bloc / baza grupurilor nemodelate",
        ));
    }
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    let (qkv, ds, dqkv) = (r64(l, 0x00)?, r64(l, 0x18)?, r64(l, 0x20)?);
    let (t, c, heads, d) = (
        r32(l, 0x28)? as usize,
        r32(l, 0x2c)? as usize,
        r32(l, 0x30)? as usize,
        r32(l, 0x34)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if !qkv.is_multiple_of(16)
        || !ds.is_multiple_of(16)
        || !dqkv.is_multiple_of(4)
        || heads == 0
        || d == 0
        || d * heads != c
        || d > ATTN_TILE_MAX_D
        || !d.is_multiple_of(4)
        || t == 0
        || !t.is_multiple_of(64)
        || gy > heads
        || gx > t / 64
    {
        return Err(bad(
            "SIM: attn_back_tile_tc16_h16_dq: forma nealiniata, T nu e multiplu de 64, d != C/H sau grila prea mare",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, np) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_tile_tc16_h16_dq: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let ds_v = ds_half_rows_to_f32(l, ds, &s)?;
    let zeros_p = alloc::vec![0.0f32; np];
    let zeros_o = alloc::vec![0.0f32; no];
    let out = gpu_compute::attn_tc::model(&s, &qkv_v, &zeros_p, &zeros_o, &ds_v).ok_or_else(|| {
        bad("SIM: attn_back_tile_tc16_h16_dq: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
    })?;
    for b in 0..gz {
        for tp in 0..64 * gx {
            let r = b * t + tp;
            for h in 0..gy {
                let at = r * 3 * c + h * d;
                l.mem.write_f32s(dqkv + 4 * at as u64, &out[at..at + d]);
            }
        }
    }
    Ok(())
}

/// C-173 p.3 D1 (session 427): what `tools/nak/out2/attn_back_tile_tc16_h16_pm.sm86.sass` needs — `_v4_pm`'s.
pub const ATTN_BACK_TILE_TC16_H16_PM_NEEDS: Needs = ATTN_BACK_TILE_TC16_V4_PM_NEEDS;

/// C-173 p.3 D1 (session 427): the CPU stand-in for `attn_back_tile_tc16_h16_pm` (`-DH16 -DPMAX`) —
/// [`attn_back_tile_tc16_v4_pm_on_cpu`]'s checks and partials around [`attn_back_tile_tc16_h16_on_cpu`].
pub fn attn_back_tile_tc16_h16_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    attn_back_tile_tc16_pm_body(l, attn_back_tile_tc16_h16_on_cpu)
}

/// C-173 F step F-b (session 430; `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, §15): what
/// `tools/nak/out2/attn_fwd_fa.sm86.sass` needs — `attn_fwd_tc`'s three areas (27 648 bytes) plus the row-factor
/// table (64 rows × 8 words = 2 048 bytes), one barrier.
pub const ATTN_FWD_FA_NEEDS: Needs = Needs {
    shared_bytes: 27_648 + 2_048,
    barriers: 1,
};

/// C-173 F step F-b (session 430): the CPU stand-in for `tools/nak/out2/attn_fwd_fa.sm86.sass` — the causal attention
/// forward in ONE pass (FlashAttention: running maximum, O rescaled, P never stored), blocks of 256. cbuf0 =
/// `attn_fwd_tc`'s (arguments at 0x700), except that the second address (0x708) is **lse** [B, H, T] f32, not p.
/// Grid in pairs as `attn_fwd_tc`; every row tile is `gpu_compute::attn_flash::fwd_tile` (the oracle F7, quarter sums;
/// a HYPOTHESIS for the board: the tensor-core adder fitted on os-335, `MUFU` correctly rounded). Written: per row
/// tile the head's 64 columns of att and the 64 lse floats; nothing else. The same refusals as `attn_fwd_tc` (shape,
/// 16-byte alignment, grid, a non-finite binary16 input), nothing written.
pub fn attn_fwd_fa_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::attn_flash::{TILE, fwd_tile};
    use gpu_compute::layer::AttnShape;
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_fwd_fa cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    let (qkv, lse, att) = (r64(l, 0x00)?, r64(l, 0x08)?, r64(l, 0x10)?);
    let (t, c, heads, d) = (
        r32(l, 0x18)? as usize,
        r32(l, 0x1c)? as usize,
        r32(l, 0x20)? as usize,
        r32(l, 0x24)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x28)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if d != TILE || heads == 0 || c != TILE * heads || t == 0 || !t.is_multiple_of(TILE) {
        return Err(bad(
            "SIM: attn_fwd_fa: doar d = 64 = C/H si T multiplu de 64",
        ));
    }
    if [qkv, lse, att]
        .iter()
        .any(|&a| a == 0 || !a.is_multiple_of(16))
    {
        return Err(bad("SIM: attn_fwd_fa: adresa nealiniata la 16 octeti"));
    }
    let nt = t / TILE;
    if gy > heads || gx > nt.div_ceil(2) {
        return Err(bad(
            "SIM: attn_fwd_fa: grila trece de perechi / H, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, _, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_fwd_fa: forma prea mare"))?;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    // Every tile first (a refusal writes nothing), then the writes.
    let mut tiles = alloc::vec::Vec::new();
    for b in 0..gz {
        for h in 0..gy {
            for bx in 0..gx {
                let second = nt - 1 - bx;
                let rts: &[usize] = if second > bx { &[bx, second] } else { &[bx] };
                for &rt in rts {
                    let tile = fwd_tile(&s, &qkv_v, scale, (b, h, rt)).ok_or_else(|| {
                        bad("SIM: attn_fwd_fa: o intrare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
                    })?;
                    tiles.push(((b, h, rt), tile));
                }
            }
        }
    }
    for ((b, h, rt), tile) in tiles {
        for r in 0..TILE {
            let i = rt * TILE + r;
            let o = ((b * t + i) * c + h * TILE) as u64;
            l.mem
                .write_f32s(att + 4 * o, &tile.att[r * TILE..(r + 1) * TILE]);
        }
        let at = ((b * heads + h) * t + rt * TILE) as u64;
        l.mem.write_f32s(lse + 4 * at, &tile.lse);
    }
    Ok(())
}

/// C-173 F step F-b (session 430): what `attn_fwd_fa_pm` needs — [`ATTN_FWD_FA_NEEDS`] (the column maxima live in
/// the Y area, free at the end of a row tile, as in `attn_fwd_tc_pm`).
pub const ATTN_FWD_FA_PM_NEEDS: Needs = ATTN_FWD_FA_NEEDS;

/// C-173 F step F-b (session 430): the CPU stand-in for `attn_fwd_fa_pm` (`attn_fwd_fa.comp -DPMAX`) —
/// [`attn_fwd_fa_on_cpu`] plus the partial maxima [`q8_pm_partials`] of att at `pm` (cbuf0 0x730, `pm_rows` = B·T at
/// 0x738), with `attn_fwd_tc_pm`'s rules (whole grid; `pm` at 0, misaligned, overlapping qkv / lse / att, or
/// `pm_rows` ≠ B·T REFUSED, nothing written).
pub fn attn_fwd_fa_pm_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    const WHAT: &str =
        "SIM: attn_fwd_fa_pm: pm lipsa / nealiniat / suprapus, pm_rows != B*T sau grila partiala";
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let (qkv, lse, att) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 0x08)?,
        l.mem.read_u64(base + 0x10)?,
    );
    let (t, c, heads) = (
        l.mem.read_u32(base + 0x18)? as usize,
        l.mem.read_u32(base + 0x1c)? as usize,
        l.mem.read_u32(base + 0x20)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if t == 0
        || !t.is_multiple_of(64)
        || c != 64 * heads
        || gx != (t / 64).div_ceil(2)
        || gy != heads
        || gz == 0
    {
        return Err(bad(WHAT));
    }
    let rows = gz * t;
    let pm = attn_pm_area(
        l,
        0x30,
        rows,
        c,
        &[
            (qkv, 4 * (rows * 3 * c) as u64),
            (lse, 4 * (gz * heads * t) as u64),
            (att, 4 * (rows * c) as u64),
        ],
        WHAT,
    )?;
    attn_fwd_fa_on_cpu(l)?;
    let a = q8_f32s(l, att, rows * c)?;
    let parts = q8_pm_partials(&a, rows, c);
    q8_write_f32s(l, pm, &parts);
    Ok(())
}

/// C-173 F step F-c (session 432; `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, §16): what
/// `tools/nak/out2/attn_dsum.sm86.sass` needs — dO (64 rows × 33 words) and O (64 rows × 65 words), one barrier.
pub const ATTN_DSUM_NEEDS: Needs = Needs {
    shared_bytes: (64 * 33 + 64 * 65) * 4,
    barriers: 1,
};

/// C-173 F step F-c (session 432): the CPU stand-in for `tools/nak/out2/attn_dsum.sm86.sass` — D[b, h, t] =
/// Σ_e f16(dO)·O over the head's 64 columns (`gpu_compute::attn_flash::dsum`: an `ffma` chain, e ascending), blocks of
/// 256, grid (T / 64, H, B). Arguments at cbuf0 0x700: dout, att, dsum (u64), t, c, heads. Written: the 64 floats of
/// D of every block's (row tile, head, sequence); nothing else. REFUSED (nothing written): d ≠ 64, T not a multiple
/// of 64, an address 0 or not a multiple of 16, D overlapping dO or O, a grid past the shape.
pub fn attn_dsum_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::layer::AttnShape;
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_dsum cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let (dout, att, dsum) = (
        l.mem.read_u64(base)?,
        l.mem.read_u64(base + 0x08)?,
        l.mem.read_u64(base + 0x10)?,
    );
    let (t, c, heads) = (
        l.mem.read_u32(base + 0x18)? as usize,
        l.mem.read_u32(base + 0x1c)? as usize,
        l.mem.read_u32(base + 0x20)? as usize,
    );
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || c != 64 * heads || t == 0 || !t.is_multiple_of(64) {
        return Err(bad("SIM: attn_dsum: doar d = 64 = C/H si T multiplu de 64"));
    }
    if [dout, att, dsum]
        .iter()
        .any(|&a| a == 0 || !a.is_multiple_of(16))
    {
        return Err(bad("SIM: attn_dsum: adresa nealiniata la 16 octeti"));
    }
    if gx > t / 64 || gy > heads {
        return Err(bad(
            "SIM: attn_dsum: grila trece de T / 64 sau H, nemodelata",
        ));
    }
    if gx == 0 || gy == 0 || gz == 0 {
        return Ok(());
    }
    let io = 4 * (gz * t * c) as u64;
    let end = dsum + 4 * (gz * heads * t) as u64;
    if [dout, att].iter().any(|&x| dsum < x + io && x < end) {
        return Err(bad("SIM: attn_dsum: D peste dO sau O, nemodelat"));
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let dv = l.mem.read_f32s(dout, gz * t * c)?;
    let ov = l.mem.read_f32s(att, gz * t * c)?;
    let d = gpu_compute::attn_flash::dsum(&s, &dv, &ov)
        .ok_or_else(|| bad("SIM: attn_dsum: forma refuzata de oracol"))?;
    for b in 0..gz {
        for h in 0..gy {
            for x in 0..gx {
                let at = (b * heads + h) * t + 64 * x;
                l.mem.write_f32s(dsum + 4 * at as u64, &d[at..at + 64]);
            }
        }
    }
    Ok(())
}

/// C-173 F step F-c (session 432): what `tools/nak/out2/attn_back_kv_fa.sm86.sass` needs — Q, dO, dS as f16 rows
/// (3 × 64 × 36 words) and one f32 area (64 × 68 words: K, then S, dP, P, then dV / dK), one barrier.
pub const ATTN_BACK_KV_FA_NEEDS: Needs = Needs {
    shared_bytes: (3 * 64 * 36 + 64 * 68) * 4,
    barriers: 1,
};

/// C-173 F step F-c (session 432): the CPU stand-in for `tools/nak/out2/attn_back_kv_fa.sm86.sass` — the
/// FlashAttention backward per key tile: dK and dV of the head's 64 columns, and dS (f16) for every row tile at or
/// below the key tile, P rebuilt from lse (`gpu_compute::attn_flash::back_kv_tile`, the oracle F7; a HYPOTHESIS for
/// the board: the tensor-core adder fitted on os-335, `MUFU.EX2` correctly rounded). Blocks of 256, grid (pairs of
/// key tiles kt = x and nt − 1 − x, H, B). Arguments at cbuf0 0x700: qkv, dout, lse, dsum, ds, dqkv (u64), t, c,
/// heads, scale. Written: dK at dqkv columns C + 64 h and dV at 2 C + 64 h of the key tile's 64 rows; dS as
/// `attn_back_tile0_tc_h16`'s half rows (the 32 words at `ds + 4 ((bh T + i) T + 64 kt)` = the 64 halves of row i,
/// low half first, 0 above the diagonal), the other 32 words of each 64 untouched; nothing else (dQ columns
/// untouched). REFUSED (nothing written): d ≠ 64, T not a multiple of 64, an address 0 or not a multiple of 16, a grid
/// past the pairs / H, a value that is not a finite binary16 (Q, K, V, dO, dS).
pub fn attn_back_kv_fa_on_cpu(l: &mut Launch<'_>) -> GpuResult<()> {
    use gpu_compute::attn_flash::{TILE, back_kv_tile};
    use gpu_compute::layer::AttnShape;
    if l.block != [256, 1, 1] {
        return Err(bad("SIM: attn_back_kv_fa cere blocuri de 256x1x1"));
    }
    if l.mem.read_u64(l.cbuf0)? != 0 || l.mem.read_u32(l.cbuf0 + 0x8)? != 0 {
        return Err(bad(
            "SIM: baza grupurilor (cbuf0 0x0..0x8) diferita de 0, nemodelata",
        ));
    }
    let base = l.cbuf0 + ATTN_TC_PUSH_BASE;
    let r64 = |l: &Launch<'_>, o: u64| l.mem.read_u64(base + o);
    let r32 = |l: &Launch<'_>, o: u64| l.mem.read_u32(base + o);
    let (qkv, dout, lse, dsum, ds, dqkv) = (
        r64(l, 0x00)?,
        r64(l, 0x08)?,
        r64(l, 0x10)?,
        r64(l, 0x18)?,
        r64(l, 0x20)?,
        r64(l, 0x28)?,
    );
    let (t, c, heads) = (
        r32(l, 0x30)? as usize,
        r32(l, 0x34)? as usize,
        r32(l, 0x38)? as usize,
    );
    let scale = f32::from_bits(r32(l, 0x3c)?);
    let [gx, gy, gz] = l.grid.map(|g| g as usize);
    if heads == 0 || c != TILE * heads || t == 0 || !t.is_multiple_of(TILE) {
        return Err(bad(
            "SIM: attn_back_kv_fa: doar d = 64 = C/H si T multiplu de 64",
        ));
    }
    if [qkv, dout, lse, dsum, ds, dqkv]
        .iter()
        .any(|&a| a == 0 || !a.is_multiple_of(16))
    {
        return Err(bad("SIM: attn_back_kv_fa: adresa nealiniata la 16 octeti"));
    }
    let nt = t / TILE;
    if gy > heads || gx > nt.div_ceil(2) {
        return Err(bad(
            "SIM: attn_back_kv_fa: grila trece de perechi / H, nemodelata",
        ));
    }
    if gz == 0 || gy == 0 || gx == 0 {
        return Ok(());
    }
    let s = AttnShape {
        batch: gz,
        t,
        c,
        heads,
    };
    let (nq, no, _) = s
        .sizes()
        .ok_or_else(|| bad("SIM: attn_back_kv_fa: forma prea mare"))?;
    let nrow = gz * heads * t;
    let qkv_v = l.mem.read_f32s(qkv, nq)?;
    let dout_v = l.mem.read_f32s(dout, no)?;
    let lse_v = l.mem.read_f32s(lse, nrow)?;
    let d_v = l.mem.read_f32s(dsum, nrow)?;
    // Every tile first (a refusal writes nothing), then the writes.
    let mut tiles = alloc::vec::Vec::new();
    for b in 0..gz {
        for h in 0..gy {
            for bx in 0..gx {
                let second = nt - 1 - bx;
                let kts: &[usize] = if second > bx { &[bx, second] } else { &[bx] };
                for &kt in kts {
                    let tile = back_kv_tile(&s, &qkv_v, &dout_v, &lse_v, &d_v, scale, (b, h, kt))
                        .ok_or_else(|| {
                            bad("SIM: attn_back_kv_fa: o valoare nu e f16 finit (pe placa ar iesi inf / NaN), nemodelat")
                        })?;
                    tiles.push(((b, h, kt), tile));
                }
            }
        }
    }
    let ld = 3 * c;
    for ((b, h, kt), tile) in tiles {
        for j in 0..TILE {
            let row = (b * t + kt * TILE + j) * ld;
            let dk_at = (row + c + h * TILE) as u64;
            let dv_at = (row + 2 * c + h * TILE) as u64;
            l.mem
                .write_f32s(dqkv + 4 * dk_at, &tile.dk[j * TILE..(j + 1) * TILE]);
            l.mem
                .write_f32s(dqkv + 4 * dv_at, &tile.dv[j * TILE..(j + 1) * TILE]);
        }
        let bh = b * heads + h;
        for (n, dsh) in tile.ds16.iter().enumerate() {
            let qt = kt + n;
            for i in 0..TILE {
                let at = ((bh * t + qt * TILE + i) * t + kt * TILE) as u64;
                let mut words = [0.0f32; 32];
                for (k, w) in words.iter_mut().enumerate() {
                    let lo = u32::from(dsh[i * TILE + 2 * k]);
                    let hi = u32::from(dsh[i * TILE + 2 * k + 1]);
                    *w = f32::from_bits(lo | hi << 16);
                }
                l.mem.write_f32s(ds + 4 * at, &words);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// T368a (C-173 (1b), SIMULARE): `q8_wmax` + `q8_wscale` + `q8_wq` over a table of 5 matrices (the 4 shapes of a
    /// layer, shrunk, plus one of 128 rows) = `q8_rows` + `q8_colmax` + `q8_cols_t_v3` on each matrix, bit for bit (the
    /// two copies, the two scales, and the column partials in `q8_colmax`'s form), with zero rows, ±0, subnormals and a
    /// zero column chunk; refusals for a broken table.
    #[test]
    fn t368a_q8_w_is_rows_colmax_cols_t() {
        fn put_cbuf(mem: &mut GpuMem, cb: u64, words64: &[u64], words32: &[u32]) {
            let mut o = cb + MMA16_PUSH_BASE;
            mem.write(cb, &[0u8; 8]);
            for w in words64 {
                mem.write(o, &w.to_le_bytes());
                o += 8;
            }
            for w in words32 {
                mem.write(o, &w.to_le_bytes());
                o += 4;
            }
        }
        let rd = |mem: &GpuMem, va: u64, n: usize| {
            let mut v = alloc::vec![0u8; n];
            mem.read(va, &mut v).unwrap();
            v
        };
        let shapes = [
            (192u32, 128u32),
            (64, 128),
            (256, 128),
            (64, 512),
            (128, 256),
        ];
        let mut seed = 0x0badc0deu32;
        let mut mem = GpuMem::default();
        let (tab, part) = (0x10_0000u64, 0x20_0000u64);
        let mut table = Vec::new();
        let mut first = [0u32; 3];
        let mut pofs = 0u64;
        let mut mats = Vec::new();
        for (i, &(n, k)) in shapes.iter().enumerate() {
            let (nn, kk) = (n as usize, k as usize);
            let at = 0x100_0000u64 * (i as u64 + 1);
            let (w, qr, sr, qc, sc) = (
                at,
                at + 0x40_0000,
                at + 0x50_0000,
                at + 0x60_0000,
                at + 0x70_0000,
            );
            let mut x = alloc::vec![0f32; nn * kk];
            for v in x.iter_mut() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let e = (seed >> 24) as i32 % 12;
                let m = ((seed >> 8) & 0xffff) as f32 / 65_536.0;
                let sgn = if seed & 1 == 0 { 1.0 } else { -1.0 };
                *v = sgn * m * libm_pow2(-e);
            }
            for c in 0..kk {
                x[kk + c] = 0.0; // a zero row
                x[(2 * kk + c) % (nn * kk)] = -0.0;
            }
            for r in 0..64 {
                x[r * kk + 5] = if r % 2 == 0 { 1.0e-40 } else { -2.0e-40 };
                x[r * kk + 7] = 0.0;
            }
            x[3 * kk + 9] = -3.5;
            let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            mem.write(w, &xb);
            for a in [w, qr, sr, qc, sc] {
                table.extend_from_slice(&a.to_le_bytes());
            }
            for a in [n, k, first[0], first[1], first[2], pofs as u32] {
                table.extend_from_slice(&a.to_le_bytes());
            }
            for (a, b) in first.iter_mut().zip(q8_w_blocks(n, k)) {
                *a += b;
            }
            pofs += q8_w_part_floats(n, k);
            mats.push((n, k, w, qr, sr, qc, sc));
        }
        mem.write(tab, &table);
        let b = [256, 1, 1];
        let count = shapes.len() as u32;
        let run = |mem: &mut GpuMem, prog: usize, blocks: u32| -> GpuResult<()> {
            put_cbuf(mem, 0x1000, &[tab, part], &[count, blocks]);
            let l = &mut Launch {
                mem,
                cbuf0: 0x1000,
                grid: [blocks, 1, 1],
                block: b,
            };
            match prog {
                0 => q8_wmax_on_cpu(l),
                1 => q8_wscale_on_cpu(l),
                _ => q8_wq_on_cpu(l),
            }
        };
        for (p, &bl) in first.iter().enumerate() {
            run(&mut mem, p, bl).unwrap();
        }
        let mut pofs = 0u64;
        for &(n, k, w, qr, sr, qc, sc) in &mats {
            let (nn, kk) = (n as usize, k as usize);
            let (qa, sa, pa, qb, sb) = (
                0x8000_0000_u64,
                0x8100_0000,
                0x8200_0000,
                0x8300_0000,
                0x8400_0000,
            );
            put_cbuf(&mut mem, 0x2000, &[w, qa, sa], &[k]);
            q8_rows_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: 0x2000,
                grid: [n, 1, 1],
                block: b,
            })
            .unwrap();
            put_cbuf(&mut mem, 0x3000, &[w, pa], &[n, k]);
            q8_colmax_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: 0x3000,
                grid: [k.div_ceil(256), n / 64, 1],
                block: b,
            })
            .unwrap();
            put_cbuf(&mut mem, 0x4000, &[w, pa, qb, sb], &[n, k]);
            q8_cols_t_v3_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: 0x4000,
                grid: [k / 64, n / 64, 1],
                block: b,
            })
            .unwrap();
            assert_eq!(rd(&mem, qa, nn * kk), rd(&mem, qr, nn * kk), "W<-> {n}x{k}");
            assert_eq!(rd(&mem, sa, 4 * nn), rd(&mem, sr, 4 * nn), "s_rows {n}x{k}");
            assert_eq!(rd(&mem, qb, nn * kk), rd(&mem, qc, nn * kk), "W^T {n}x{k}");
            assert_eq!(rd(&mem, sb, 4 * kk), rd(&mem, sc, 4 * kk), "s_cols {n}x{k}");
            let cp = part + 4 * (pofs + u64::from(n) * u64::from(k / 128));
            assert_eq!(
                rd(&mem, pa, 4 * nn / 64 * kk),
                rd(&mem, cp, 4 * nn / 64 * kk),
                "cp {n}x{k}"
            );
            pofs += q8_w_part_floats(n, k);
        }
        // refusals: a grid that is not the sum, a broken first block, k % 128, W not at 16 bytes
        assert!(run(&mut mem, 0, first[0] + 1).is_err());
        assert!(run(&mut mem, 2, first[1]).is_err());
        let mut t2 = table.clone();
        t2[48..52].copy_from_slice(&1u32.to_le_bytes());
        mem.write(tab, &t2);
        assert!(run(&mut mem, 0, first[0]).is_err(), "primul bloc stricat");
        let mut t3 = table.clone();
        t3[64 + 44..64 + 48].copy_from_slice(&192u32.to_le_bytes());
        mem.write(tab, &t3);
        assert!(run(&mut mem, 1, first[1]).is_err(), "k % 128");
        let mut t4 = table.clone();
        t4[0..8].copy_from_slice(&(0x100_0008u64).to_le_bytes());
        mem.write(tab, &t4);
        assert!(run(&mut mem, 2, first[2]).is_err(), "W nealiniat");
    }

    /// T359a (C-169 S5-B, SIMULARE): `q8_rows_cm_on_cpu` = `q8_rows_on_cpu` + `q8_colmax_on_cpu` bit for bit (q, s,
    /// part), on the #513 widths and small ones, with +0, -0, subnormals, a zero row and a zero 64-row column; refusals.
    #[test]
    fn t359a_q8_rows_cm_is_rows_plus_colmax() {
        fn put_cbuf(mem: &mut GpuMem, cb: u64, words64: &[u64], words32: &[u32]) {
            let mut o = cb + MMA16_PUSH_BASE;
            mem.write(cb, &[0u8; 8]);
            for w in words64 {
                mem.write(o, &w.to_le_bytes());
                o += 8;
            }
            for w in words32 {
                mem.write(o, &w.to_le_bytes());
                o += 4;
            }
        }
        let mut seed = 0x1234_5678u32;
        let mut cases = 0;
        for (rows, cols) in [(64usize, 128usize), (128, 768), (64, 3072), (192, 256)] {
            let mut x = alloc::vec![0f32; rows * cols];
            for v in x.iter_mut() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let e = (seed >> 24) as i32 % 12;
                let m = ((seed >> 8) & 0xffff) as f32 / 65_536.0;
                let sgn = if seed & 1 == 0 { 1.0 } else { -1.0 };
                *v = sgn * m * libm_pow2(-e);
            }
            // specials: a zero row, -0 / +0, subnormals, a column zero over the first 64 rows
            for c in 0..cols {
                x[cols + c] = 0.0;
                x[c * cols % (rows * cols)] = -0.0;
            }
            for r in 0..64 {
                x[r * cols + 5] = if r % 2 == 0 { 1.0e-40 } else { -2.0e-40 };
                x[r * cols + 7] = 0.0;
            }
            x[3 * cols + 9] = -3.5;
            let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (xa, qa, sa, pa, qb, sb, pb) = (
                0x10_0000u64,
                0x80_0000,
                0x90_0000,
                0xa0_0000,
                0xc0_0000,
                0xd0_0000,
                0xe0_0000,
            );
            let (cr, cm, cc) = (0x1000u64, 0x2000u64, 0x3000u64);
            let mut mem = GpuMem::default();
            mem.write(xa, &xb);
            put_cbuf(&mut mem, cr, &[xa, qa, sa], &[cols as u32]);
            put_cbuf(&mut mem, cm, &[xa, pa], &[rows as u32, cols as u32]);
            put_cbuf(&mut mem, cc, &[xa, qb, sb, pb], &[cols as u32]);
            let b = [256, 1, 1];
            q8_rows_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: cr,
                grid: [rows as u32, 1, 1],
                block: b,
            })
            .unwrap();
            let g = [cols.div_ceil(256) as u32, (rows / 64) as u32, 1];
            q8_colmax_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: cm,
                grid: g,
                block: b,
            })
            .unwrap();
            let gcm = [(rows / 64) as u32, 1, 1];
            q8_rows_cm_on_cpu(&mut Launch {
                mem: &mut mem,
                cbuf0: cc,
                grid: gcm,
                block: b,
            })
            .unwrap();
            let rd = |mem: &GpuMem, va: u64, n: usize| {
                let mut v = alloc::vec![0u8; n];
                mem.read(va, &mut v).unwrap();
                v
            };
            assert_eq!(
                rd(&mem, qa, rows * cols),
                rd(&mem, qb, rows * cols),
                "q {rows}x{cols}"
            );
            assert_eq!(
                rd(&mem, sa, 4 * rows),
                rd(&mem, sb, 4 * rows),
                "s {rows}x{cols}"
            );
            let np = 4 * rows / 64 * cols;
            assert_eq!(rd(&mem, pa, np), rd(&mem, pb, np), "part {rows}x{cols}");
            // refusals: cols not a multiple of 128, cols over 3 072, x not on 16 bytes (rows come from the grid)
            let bad = |mem: &mut GpuMem, c32: u32, x: u64, grid: [u32; 3]| {
                put_cbuf(mem, 0x4000, &[x, qb, sb, pb], &[c32]);
                q8_rows_cm_on_cpu(&mut Launch {
                    mem,
                    cbuf0: 0x4000,
                    grid,
                    block: b,
                })
                .is_err()
            };
            assert!(bad(&mut mem, cols as u32 + 64, xa, gcm));
            assert!(bad(&mut mem, 3200, xa, gcm));
            assert!(bad(&mut mem, cols as u32, xa + 4, gcm));
            cases += 1;
        }
        assert_eq!(cases, 4);
    }

    fn libm_pow2(k: i32) -> f32 {
        f32::from_bits(((k + 127) as u32) << 23)
    }

    // Headers written by hand here (INC = 1 << 29, count 16, subch 13),
    // independent of nvidia-ga104::push.
    fn inc(subch: u32, m: u32, n: u32) -> u32 {
        (1 << 29) | (n << 16) | (subch << 13) | (m >> 2)
    }

    fn run(words: &[u32]) -> (CommandProcessor, GpuResult<()>) {
        let mut cp = CommandProcessor::new();
        for (i, &w) in words.iter().enumerate() {
            cp.mem.write_u32(0x1000 + 4 * i as u64, w);
        }
        let e0 = 0x1000;
        let e1 = (words.len() as u32) << 10;
        let r = cp.run_gpfifo(&[(e0, e1)]);
        (cp, r)
    }

    #[test]
    fn setup_methods_are_recorded() {
        let (cp, r) = run(&[
            inc(1, 0, 1),
            c::AMPERE_COMPUTE_B,
            inc(1, 0x7b0, 2),
            0x7293,
            0x10,
            inc(1, 0x790, 2),
            0x10,
            0x2000,
            inc(1, 0x2e4, 3),
            0,
            0x18000,
            0xff,
        ]);
        r.unwrap();
        assert_eq!(cp.compute.local_window, Some(0x7293_0000_0010));
        assert_eq!(cp.compute.local_memory, Some(0x10_0000_2000));
        assert_eq!(cp.compute.local_per_tpc, Some(0x18000));
        assert_eq!(cp.compute.local_max_sm, Some(0xff));
        assert_eq!(cp.compute.shared_window, None);
    }

    #[test]
    fn setup_mistakes_are_refused() {
        let obj = [inc(1, 0, 1), c::AMPERE_COMPUTE_B];
        for (what, tail) in [
            ("B fara A", &[inc(1, 0x7b4, 1), 0][..]),
            ("A peste camp", &[inc(1, 0x7b0, 2), 1 << 17, 0][..]),
            (
                "B al altei perechi",
                &[inc(1, 0x7b0, 1), 1, inc(1, 0x2a4, 1), 0][..],
            ),
            ("MAX_SM peste camp", &[inc(1, 0x2ec, 1), 0x200][..]),
        ] {
            let w: Vec<u32> = obj.iter().chain(tail).copied().collect();
            assert!(run(&w).1.is_err(), "{what}");
        }
        // Without SET_OBJECT first: refused too.
        assert!(run(&[inc(1, 0x7b0, 2), 1, 0]).1.is_err());
    }

    #[test]
    fn channel_ring_wraps_and_writes_gpget() {
        let mut cp = CommandProcessor::new();
        let (ring, userd) = (0x10_0000u64, 0x20_0000u64);
        cp.mem.write_u32(0x1000, inc(1, 0, 1));
        cp.mem.write_u32(0x1004, c::AMPERE_COMPUTE_B);
        // Slots 3 and 0 (wrap in a 4-entry ring), GET = 3, PUT = 1.
        for slot in [3u64, 0] {
            cp.mem.write_u32(ring + 8 * slot, 0x1000);
            cp.mem.write_u32(ring + 8 * slot + 4, 2 << 10);
        }
        cp.mem.write_u32(userd + USERD_GP_GET, 3);
        cp.mem.write_u32(userd + USERD_GP_PUT, 1);
        assert_eq!(cp.run_channel(ring, 4, userd), Ok(2));
        assert_eq!(cp.mem.read_u32(userd + USERD_GP_GET), Ok(1));
        assert_eq!(cp.events.len(), 2);
        // Nothing new: nothing taken.
        assert_eq!(cp.run_channel(ring, 4, userd), Ok(0));
        // PUT outside the ring.
        cp.mem.write_u32(userd + USERD_GP_PUT, 4);
        assert!(cp.run_channel(ring, 4, userd).is_err());
        assert!(cp.run_channel(ring, 3, userd).is_err());
    }
}
