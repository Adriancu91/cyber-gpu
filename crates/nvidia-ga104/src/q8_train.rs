//! C-169 **S4a** (`docs/C-169_PAS_8BITI_PLAN.md` §18, session 324): where the 8-bit work of a whole training step goes.
//!
//! [`plan`] reads the mixed list of one P3p step ([`crate::train_step::MixedLaunch`]) and finds the 4 Linear × 3 products
//! of every layer — Kronos Q3 (`cyberspace/module/model_q8.py`, `_LiniarQ8`) rounds exactly these to int8:
//!
//! | Linear | forward | dX | dW |
//! |---|---|---|---|
//! | qkv | `inainte:qkv` (`Tc`, TB + bias) | `inapoi:qkv-dX` | `inapoi:qkv-dW` (TA) |
//! | out | `inainte:out+rez` (`TcRes`) | `inapoi:out-dX` | `inapoi:out-dW` |
//! | fc | `inainte:fc+gelu` (`TcGeluFwd`) | `inapoi:fc-dX` | `inapoi:fc-dW` |
//! | proj | `inainte:proj+rez` (`TcRes`) | `inapoi:proj-dX+gelu` (`TcGelu`) | `inapoi:proj-dW` |
//!
//! and lays out the memory they need from one base address:
//! - per Linear, **kept for the whole step** and remade once at its start: W↔ (`q8_rows`, [n, k] int8 + n scales) read
//!   by the forward product, W↕ᵀ (`q8_colmax` + `q8_cols_t`, [k, n] int8 + k scales) read by dX — [`Plan::weight_launches`];
//! - one **scratch** area reused by every product in order: `qa` + `sa` (A of the product), `qb` + `sb` (B of dW),
//!   `part` (the partial column maxima).
//!
//! The LayerNorm right before qkv / fc becomes `ln_fwd_q8` (S3c): it writes y as today and the int8 copy of y into
//! `qa` / `sa`, which that product then reads. The products end in the S3a / S3b programs (`mm_s8_v9n_nt_rs` and its
//! tails), so the tails of today's P3p list stay fused. The head, the attention, the norms and the optimiser are not
//! touched (as in Q3).
//!
//! S4a only plans and builds the launches (CALCUL, T337). S4b ([`finish`], session 325, §20) rewrites the control zone
//! the P3p packer built, in place, as `v10_step::finish` does (T338: CALCUL on #513, one step of the mini model in
//! SIMULARE); running 5 steps against a Q3 step on the CPU is S4c. Only additions to the crate; nothing here has run
//! on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::ln_fwd as lf;
use crate::mm_s8_v9::{self as s9, RsArgs, Tail, TailArgs, V9N_NT_RS};
use crate::mm_tc as tc;
use crate::q8_linear::{Launch, Product};
use crate::q8_step::{
    self as p8, COLMAX, COLS_T, ColmaxArgs, ColsTArgs, ROWS, ROWS_CM, RowsArgs, RowsCmArgs, TILE,
    WArgs, WEntry, WMAX, WQ, WSCALE, WTable,
};
use crate::qmd::ComputeQmd;
use crate::train_step::{MixedLaunch, SLOT, SLOT_TC, TcPick};
use crate::v10_step::{STEP_FIELDS, ln_args, with_step, words};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// Which Linear of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Linear {
    Qkv,
    Out,
    Fc,
    Proj,
}

impl Linear {
    pub const ALL: [Linear; 4] = [Linear::Qkv, Linear::Out, Linear::Fc, Linear::Proj];

    fn of_tag(tag: &str) -> Option<(Linear, Product)> {
        Some(match tag {
            "inainte:qkv" => (Linear::Qkv, Product::Fwd),
            "inainte:out+rez" => (Linear::Out, Product::Fwd),
            "inainte:fc+gelu" => (Linear::Fc, Product::Fwd),
            "inainte:proj+rez" => (Linear::Proj, Product::Fwd),
            "inapoi:qkv-dX" => (Linear::Qkv, Product::Dx),
            "inapoi:out-dX" => (Linear::Out, Product::Dx),
            "inapoi:fc-dX" => (Linear::Fc, Product::Dx),
            "inapoi:proj-dX+gelu" => (Linear::Proj, Product::Dx),
            "inapoi:qkv-dW" => (Linear::Qkv, Product::Dw),
            "inapoi:out-dW" => (Linear::Out, Product::Dw),
            "inapoi:fc-dW" => (Linear::Fc, Product::Dw),
            "inapoi:proj-dW" => (Linear::Proj, Product::Dw),
            _ => return None,
        })
    }
}

/// One product of the list, read back: `y = x·Wᵀ + b` with x [t, k], W [n, k], dY [t, n].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub index: usize,
    pub layer: u16,
    pub linear: Linear,
    pub product: Product,
    pub t: u32,
    pub k: u32,
    pub n: u32,
    /// Forward / dW: x. dX: 0.
    pub x: u64,
    /// Forward / dX: W. dW: 0.
    pub w: u64,
    /// dX / dW: dY. Forward: 0.
    pub dy: u64,
    /// Forward only (0 otherwise).
    pub bias: u64,
    /// Where the product's result goes (today's C).
    pub out: u64,
    /// Today's fused tail and its matrix (res / act / u).
    pub tail: Option<(Tail, u64)>,
}

/// One Linear's weights and where their int8 copies are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightCopy {
    pub layer: u16,
    pub linear: Linear,
    /// W f32 [n, k] (in the weights).
    pub w: u64,
    pub n: u32,
    pub k: u32,
    /// W↔ [n, k] int8 and its n scales (forward).
    pub q_rows: u64,
    pub s_rows: u64,
    /// W↕ᵀ [k, n] int8 and its k scales (dX).
    pub q_cols: u64,
    pub s_cols: u64,
}

/// The shared scratch area (addresses and bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Scratch {
    pub qa: u64,
    pub sa: u64,
    pub qb: u64,
    pub sb: u64,
    pub part: u64,
    pub qa_bytes: u64,
    pub sa_bytes: u64,
    pub qb_bytes: u64,
    pub sb_bytes: u64,
    pub part_bytes: u64,
}

/// C-173 (1b): the VRAM of [`Plan::weight_launches_wq`] — the table (written once, before the first step) and the
/// partial maxima (rewritten by `q8_wmax` every step).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WqArea {
    /// Where the table goes (= the `base` given to [`Plan::wq_area`]).
    pub table: u64,
    /// The partial maxima.
    pub part: u64,
    /// Bytes from `table` (the table and the partials).
    pub bytes: u64,
    /// Matrices in the table.
    pub count: u32,
    /// Blocks of `q8_wmax`, `q8_wscale`, `q8_wq`.
    pub blocks: [u32; 3],
    /// The table, to write at `table`.
    pub table_bytes: Vec<u8>,
}

/// Where the three programs of [`finish_wq`] are loaded (GPU virtual addresses, 256-byte aligned, non-zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WqPrograms {
    pub wmax: u64,
    pub wscale: u64,
    pub wq: u64,
}

/// C-173 (1a) (`docs/C-169_PAS_8BITI_PLAN.md` §56): one dX / dW pair of [`Plan::dyx_pairs`] whose dY and X are rounded
/// by `q8_wmax` + `q8_wscale` + `q8_wq` over a 2-entry table, right before the dX product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyxPair {
    /// Indices in [`Plan::jobs`] of the dX job and of the dW job right after it.
    pub dx: usize,
    pub dw: usize,
    /// Where this pair's table (2 × 64 B: dY, then X) sits.
    pub table: u64,
    /// Blocks of `q8_wmax`, `q8_wscale`, `q8_wq` for the pair.
    pub blocks: [u32; 3],
}

/// C-173 (1a): the VRAM of [`finish_wq_dyx`] — the pairs' tables (written once, before the first step), dY↕ᵀ and its
/// scales (`qc` / `sc`, the A of dW), the row copy of X nobody reads (`dump_q` / `dump_s`) and the partial maxima of one
/// pair (rewritten pair after pair).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DyxArea {
    /// Where the tables go (= the `base` given to [`Plan::dyx_area`]).
    pub base: u64,
    pub qc: u64,
    pub sc: u64,
    pub dump_q: u64,
    pub dump_s: u64,
    pub part: u64,
    /// Bytes from `base`.
    pub bytes: u64,
    pub pairs: Vec<DyxPair>,
    /// The tables, in [`DyxArea::pairs`] order, to write at `base`.
    pub table_bytes: Vec<u8>,
}

/// One `ln_fwd` that becomes `ln_fwd_q8` (the A of the qkv / fc right after it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LnJob {
    pub index: usize,
    /// Index of the product that reads its int8 copy.
    pub product: usize,
    pub args: lf::Q8Args,
}

/// What [`plan`] found and laid out.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The products taken, in list order.
    pub jobs: Vec<Found>,
    /// The `ln_fwd` launches that become `ln_fwd_q8`.
    pub lns: Vec<LnJob>,
    /// The kept int8 copies of the weights, one per Linear, in the order their forward product appears.
    pub weights: Vec<WeightCopy>,
    pub scratch: Scratch,
    /// Products of the four Linear left as they are (a shape or an address the int8 programs refuse).
    pub left: usize,
    /// dX whose B is the W of the same Linear's forward, and dW whose C sits in the gradient where W sits in the
    /// weights (R3).
    pub tied_dx: usize,
    pub tied_dw: usize,
    pub base: u64,
    /// Bytes from `base`: the kept weight copies, then the scratch.
    pub bytes: u64,
    pub weight_bytes: u64,
}

fn up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

fn overlaps(a: u64, al: u64, b: u64, bl: u64) -> bool {
    a < b.saturating_add(bl) && b < a.saturating_add(al)
}

fn inside(a: u64, al: u64, r: (u64, u64)) -> bool {
    a >= r.0 && a.saturating_add(al) <= r.0.saturating_add(r.1)
}

/// The product launch, read back into [`Found`] (`None`: not one of the 12 tags, or not the shape the tag says).
fn read(i: usize, l: &MixedLaunch) -> Option<Found> {
    let (linear, product) = Linear::of_tag(l.tag())?;
    let (a, tail, layer) = match l {
        MixedLaunch::Tc { args, layer, .. } => (*args, None, *layer),
        MixedLaunch::TcRes { args, layer, .. } => (args.tc, Some((Tail::Res, args.res)), *layer),
        MixedLaunch::TcGeluFwd { args, layer, .. } => {
            (args.tc, Some((Tail::GeluFwd, args.act)), *layer)
        }
        MixedLaunch::TcGelu { args, layer, .. } => (
            tc::Args {
                a: args.a,
                b: args.b,
                c: args.c,
                bias: 0,
                m: args.m,
                n: args.n,
                k: args.k,
                flags: args.flags,
            },
            Some((Tail::GeluBack, args.u)),
            *layer,
        ),
        _ => return None,
    };
    let layer = layer?;
    let f = Found {
        index: i,
        layer,
        linear,
        product,
        t: 0,
        k: 0,
        n: 0,
        x: 0,
        w: 0,
        dy: 0,
        bias: 0,
        out: a.c,
        tail,
    };
    match product {
        // C [t, n] = X [t, k] · W [n, k]ᵀ + b
        Product::Fwd if a.flags == tc::TB | tc::BIAS => Some(Found {
            t: a.m,
            k: a.k,
            n: a.n,
            x: a.a,
            w: a.b,
            bias: a.bias,
            ..f
        }),
        // dX [t, k] = dY [t, n] · W [n, k]
        Product::Dx if a.flags == 0 => Some(Found {
            t: a.m,
            k: a.n,
            n: a.k,
            dy: a.a,
            w: a.b,
            ..f
        }),
        // dW [n, k] = dY [t, n]ᵀ · X [t, k]
        Product::Dw if a.flags == tc::TA && tail.is_none() => Some(Found {
            t: a.k,
            k: a.n,
            n: a.m,
            dy: a.a,
            x: a.b,
            ..f
        }),
        _ => None,
    }
}

/// The most launches one product takes ([`Plan::job_launches`]: dW = two roundings of two launches + the product).
const JOB_LAUNCHES_MAX: usize = 5;

fn small(p: &p8::Program, cbuf: Option<[u8; p8::CBUF_BYTES]>, grid: [u32; 3]) -> Option<Launch> {
    Some(Launch {
        name: p.name,
        code: p.code,
        sha256: p.sha256,
        registers: p.registers,
        shared: p.shared,
        step_100k: false,
        cbuf: cbuf?,
        grid,
        block: p8::BLOCK,
    })
}

fn rows_launch(x: u64, q: u64, s: u64, rows: u32, cols: u32) -> Option<Launch> {
    let a = RowsArgs {
        x,
        q,
        s,
        rows,
        cols,
    };
    small(&ROWS, a.cbuf(), a.grid())
}

/// C-169 S5-B: `q8_rows_cm` (W↔ + its scales + the partial column maxima in `part`) then `q8_cols_t` (W↕ᵀ).
fn rows_cm_launches(c: &WeightCopy, part: u64) -> Option<[Launch; 2]> {
    let a = RowsCmArgs {
        x: c.w,
        q: c.q_rows,
        s: c.s_rows,
        part,
        rows: c.n,
        cols: c.k,
    };
    let t = ColsTArgs {
        x: c.w,
        part,
        q: c.q_cols,
        s: c.s_cols,
        rows: c.n,
        cols: c.k,
    };
    Some([
        small(&ROWS_CM, a.cbuf(), a.grid())?,
        small(&COLS_T, t.cbuf(), t.grid())?,
    ])
}

/// C-169 S6 (§46): `q8_rows_cm` on an activation x [rows, cols] f32 → q [rows, cols] int8 + s [rows] (as `q8_rows`)
/// and the partial column maxima in `part` (as `q8_colmax`).
fn rows_cm_launch(x: u64, q: u64, s: u64, part: u64, rows: u32, cols: u32) -> Option<Launch> {
    let a = RowsCmArgs {
        x,
        q,
        s,
        part,
        rows,
        cols,
    };
    small(&ROWS_CM, a.cbuf(), a.grid())
}

/// `q8_cols_t` alone (the partial maxima already in `part`).
fn cols_t_launch(x: u64, part: u64, q: u64, s: u64, rows: u32, cols: u32) -> Option<Launch> {
    let t = ColsTArgs {
        x,
        part,
        q,
        s,
        rows,
        cols,
    };
    small(&COLS_T, t.cbuf(), t.grid())
}

/// `q8_colmax` then `q8_cols_t`: x [rows, cols] f32 → q [cols, rows] int8 + s [cols].
fn cols_launches(x: u64, part: u64, q: u64, s: u64, rows: u32, cols: u32) -> Option<[Launch; 2]> {
    let m = ColmaxArgs {
        x,
        part,
        rows,
        cols,
    };
    let t = ColsTArgs {
        x,
        part,
        q,
        s,
        rows,
        cols,
    };
    Some([
        small(&COLMAX, m.cbuf(), m.grid())?,
        small(&COLS_T, t.cbuf(), t.grid())?,
    ])
}

/// The int8 product with the scale (and today's tail) in its ending.
fn product_launch(f: &Found, a: u64, sa: u64, b: u64, sb: u64) -> Option<Launch> {
    let rs = product_rs(f, a, sa, b, sb);
    let (p, cbuf) = match f.tail {
        None => (V9N_NT_RS, s9::cbuf_rs(&V9N_NT_RS, &rs)?),
        Some((tail, mat)) => (tail.program(), s9::cbuf_tail(&TailArgs { rs, tail, mat })?),
    };
    Some(Launch {
        name: p.name,
        code: p.code,
        sha256: p.sha256,
        registers: p.registers,
        shared: p.shared(),
        step_100k: true,
        cbuf,
        grid: p.grid(&rs.mm),
        block: p.block(),
    })
}

/// The arguments of the int8 product of `f` (A = `a` / `sa`, B = `b` / `sb`), as [`product_launch`] builds them.
fn product_rs(f: &Found, a: u64, sa: u64, b: u64, sb: u64) -> RsArgs {
    let (m, nn, kk) = match f.product {
        Product::Fwd => (f.t, f.n, f.k),
        Product::Dx => (f.t, f.k, f.n),
        Product::Dw => (f.n, f.k, f.t),
    };
    RsArgs {
        mm: tc::Args {
            a,
            b,
            c: f.out,
            bias: f.bias,
            m,
            n: nn,
            k: kk,
            flags: if f.bias != 0 {
                tc::TB | tc::BIAS
            } else {
                tc::TB
            },
        },
        sa,
        sb,
    }
}

fn ln_launch(a: &lf::Q8Args) -> Option<Launch> {
    Some(Launch {
        name: "ln_fwd_q8",
        code: lf::LN_FWD_Q8,
        sha256: lf::LN_FWD_Q8_SHA256,
        registers: lf::Q8_REGISTERS,
        shared: lf::Q8_SHARED,
        step_100k: false,
        cbuf: a.cbuf()?,
        grid: a.grid(),
        block: lf::BLOCK,
    })
}

/// Scratch bytes one product needs: (qa, sa, qb, sb, part).
fn need(f: &Found) -> [u64; 5] {
    let (t, k, n) = (u64::from(f.t), u64::from(f.k), u64::from(f.n));
    let tile = u64::from(TILE);
    match f.product {
        Product::Fwd => [t * k, 4 * t, 0, 0, 0],
        Product::Dx => [t * n, 4 * t, 0, 0, 0],
        Product::Dw => [n * t, 4 * n, k * t, 4 * k, 4 * (t / tile) * n.max(k)],
    }
}

impl Plan {
    /// The copy of one Linear's weights.
    pub fn weight(&self, layer: u16, linear: Linear) -> Option<&WeightCopy> {
        self.weights
            .iter()
            .find(|w| w.layer == layer && w.linear == linear)
    }

    /// The launches that remake the kept weight copies, in order (3 per Linear: `q8_rows`, `q8_colmax`, `q8_cols_t`);
    /// sent at the start of the step, after the previous step's `opt_step`.
    pub fn weight_launches(&self) -> Option<Vec<Launch>> {
        let mut v = Vec::with_capacity(3 * self.weights.len());
        for w in &self.weights {
            v.push(rows_launch(w.w, w.q_rows, w.s_rows, w.n, w.k)?);
            v.extend(cols_launches(
                w.w,
                self.scratch.part,
                w.q_cols,
                w.s_cols,
                w.n,
                w.k,
            )?);
        }
        Some(v)
    }

    /// C-169 S5-B (§43): [`Plan::weight_launches`] with `q8_rows` + `q8_colmax` of each Linear done by one
    /// `q8_rows_cm` (2 launches per Linear: `q8_rows_cm`, `q8_cols_t`). The same copies, scales and `part`, the same bits
    /// (SIMULARE, T359). `None` if a weight matrix does not fit `q8_rows_cm` (k % 128, k ≤ 3 072, n % 64).
    pub fn weight_launches_rows_cm(&self) -> Option<Vec<Launch>> {
        let mut v = Vec::with_capacity(2 * self.weights.len());
        for w in &self.weights {
            v.extend(rows_cm_launches(w, self.scratch.part)?);
        }
        Some(v)
    }

    /// C-173 (1b) (§51–§52): the table of [`crate::q8_step::WTable`] for the kept weight copies of this plan (one entry
    /// per Linear, in [`Plan::weights`] order: the same W, copies and scales as [`Plan::weight_launches`]).
    pub fn wq_table(&self) -> WTable {
        WTable {
            entries: self
                .weights
                .iter()
                .map(|w| WEntry {
                    w: w.w,
                    q_rows: w.q_rows,
                    s_rows: w.s_rows,
                    q_cols: w.q_cols,
                    s_cols: w.s_cols,
                    n: w.n,
                    k: w.k,
                })
                .collect(),
        }
    }

    /// C-173 (1b): where the table and the partial maxima of [`Plan::weight_launches_wq`] go, from `base` (256-byte
    /// aligned, non-zero): the table at `base`, the partials right after it (256-byte aligned). Refused when a weight
    /// matrix does not fit the three programs (n % 64, k % 128, W at 16 bytes), or when the area overlaps this plan's
    /// 8-bit area, the weights, the gradient or a buffer a product of the plan reads or writes. The table bytes
    /// ([`WqArea::table_bytes`]) are the same every step: written once into VRAM at `table` before the first step.
    pub fn wq_area(&self, base: u64, weights: (u64, u64), grads: (u64, u64)) -> GpuResult<WqArea> {
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8: zona tabelului nealiniata"));
        }
        let t = self.wq_table();
        let blocks = t
            .blocks()
            .ok_or(bad("q8: o matrice refuzata de q8_wmax / q8_wq"))?;
        let table_bytes = t.encode().ok_or(bad("q8: tabelul refuzat"))?;
        let part = up(base + table_bytes.len() as u64, 256);
        let bytes = up(part + t.part_bytes(), 256) - base;
        if overlaps(base, bytes, self.base, self.bytes)
            || overlaps(base, bytes, weights.0, weights.1)
            || overlaps(base, bytes, grads.0, grads.1)
        {
            return Err(bad(
                "q8: zona tabelului peste zona pe 8 biti / greutati / gradient",
            ));
        }
        for f in &self.jobs {
            let (tt, k, n) = (u64::from(f.t), u64::from(f.k), u64::from(f.n));
            let out_len = match f.product {
                Product::Fwd => 4 * tt * n,
                Product::Dx => 4 * tt * k,
                Product::Dw => 4 * n * k,
            };
            let touched = [
                (f.x, 4 * tt * k),
                (f.dy, 4 * tt * n),
                (f.bias, 4 * n),
                (f.out, out_len),
                (f.tail.map_or(0, |t| t.1), out_len),
            ];
            if touched
                .iter()
                .any(|&(a, l)| a != 0 && overlaps(base, bytes, a, l))
            {
                return Err(bad("q8: zona tabelului peste un buffer al pasului"));
            }
        }
        Ok(WqArea {
            table: base,
            part,
            bytes,
            count: t.entries.len() as u32,
            blocks,
            table_bytes,
        })
    }

    /// C-173 (1b): the three launches that remake all the kept weight copies ([`WMAX`], [`WSCALE`], [`WQ`], each over
    /// every Linear) in place of [`Plan::weight_launches`]' 3 per Linear. The same copies and scales, the same bits
    /// (SIMULARE). `None` if `a` is not this plan's area (another table).
    pub fn weight_launches_wq(&self, a: &WqArea) -> Option<Vec<Launch>> {
        if self.wq_table().encode()? != a.table_bytes {
            return None;
        }
        let mut v = Vec::with_capacity(3);
        for (p, blocks) in [WMAX, WSCALE, WQ].iter().zip(a.blocks) {
            let w = WArgs {
                tab: a.table,
                part: a.part,
                count: a.count,
                blocks,
            };
            v.push(small(p, w.cbuf(), w.grid())?);
        }
        Some(v)
    }

    /// The launches that take the place of product `j` of [`Plan::jobs`], in order: the rounding of its activations,
    /// then the product (a forward fed by an `ln_fwd_q8` has only the product).
    pub fn job_launches(&self, j: usize) -> Option<Vec<Launch>> {
        let mut v = Vec::with_capacity(JOB_LAUNCHES_MAX);
        self.job_launches_into(j, &mut v)?;
        Some(v)
    }

    /// [`Plan::job_launches`] into `v` (emptied first). The step calls it for every product (144 on #513): with one
    /// reused `v` that is one block of ~11 KiB instead of one per product (C-197 G1, `docs/C-197_CAND708A_VERDICT.md`:
    /// each such block walked the OS heap's whole free list). `None`: `v` holds nothing useful.
    fn job_launches_into(&self, j: usize, v: &mut Vec<Launch>) -> Option<()> {
        v.clear();
        let f = self.jobs.get(j)?;
        let s = &self.scratch;
        match f.product {
            Product::Fwd => {
                let w = self.weight(f.layer, f.linear)?;
                if !self.lns.iter().any(|l| l.product == f.index) {
                    v.push(rows_launch(f.x, s.qa, s.sa, f.t, f.k)?);
                }
                v.push(product_launch(f, s.qa, s.sa, w.q_rows, w.s_rows)?);
            }
            Product::Dx => {
                let w = self.weight(f.layer, f.linear)?;
                v.push(rows_launch(f.dy, s.qa, s.sa, f.t, f.n)?);
                v.push(product_launch(f, s.qa, s.sa, w.q_cols, w.s_cols)?);
            }
            Product::Dw => {
                v.extend(cols_launches(f.dy, s.part, s.qa, s.sa, f.t, f.n)?);
                v.extend(cols_launches(f.x, s.part, s.qb, s.sb, f.t, f.k)?);
                v.push(product_launch(f, s.qa, s.sa, s.qb, s.sb)?);
            }
        }
        Some(())
    }

    /// C-169 S6 (§46): the dX / dW pairs of [`Plan::jobs`] whose dY can be read once — (dX job, dW job) with the same
    /// layer and Linear, the dW launch right after the dX launch in the list, the same dY, t and n, the dX result clear
    /// of dY, and dY a shape `q8_rows_cm` takes. In such a pair the dX job rounds dY with `q8_rows_cm` (its rows into
    /// `qa` / `sa` as `q8_rows`, its partial column maxima into `part` as `q8_colmax`) and the dW job drops its
    /// `q8_colmax(dY)`: only the dX product runs in between, and it touches neither dY nor `part`.
    pub fn dy_pairs(&self) -> Vec<(usize, usize)> {
        let s = &self.scratch;
        let mut v = Vec::new();
        for (j, a) in self.jobs.iter().enumerate() {
            let Some(b) = self.jobs.get(j + 1) else {
                continue;
            };
            let (t, k, n) = (u64::from(a.t), u64::from(a.k), u64::from(a.n));
            let ok = a.product == Product::Dx
                && b.product == Product::Dw
                && b.index == a.index + 1
                && a.layer == b.layer
                && a.linear == b.linear
                && a.dy != 0
                && a.dy == b.dy
                && a.t == b.t
                && a.n == b.n
                && !overlaps(a.out, 4 * t * k, a.dy, 4 * t * n)
                && 4 * (t / u64::from(TILE)) * n <= s.part_bytes
                && rows_cm_launch(a.dy, s.qa, s.sa, s.part, a.t, a.n).is_some();
            if ok {
                v.push((j, j + 1));
            }
        }
        v
    }

    /// [`Plan::job_launches`] with the dY of the [`Plan::dy_pairs`] read once (C-169 S6, §46): a paired dX job has
    /// `q8_rows_cm(dY)` in place of `q8_rows(dY)`, a paired dW job has no `q8_colmax(dY)`. Every other job is as in
    /// [`Plan::job_launches`]. `pairs` must be [`Plan::dy_pairs`].
    pub fn job_launches_dy_cm(&self, j: usize, pairs: &[(usize, usize)]) -> Option<Vec<Launch>> {
        let mut v = Vec::with_capacity(JOB_LAUNCHES_MAX);
        self.job_launches_dy_cm_into(j, pairs, &mut v)?;
        Some(v)
    }

    /// [`Plan::job_launches_dy_cm`] into `v` (emptied first), as [`Plan::job_launches_into`].
    fn job_launches_dy_cm_into(
        &self,
        j: usize,
        pairs: &[(usize, usize)],
        v: &mut Vec<Launch>,
    ) -> Option<()> {
        v.clear();
        let f = self.jobs.get(j)?;
        let s = &self.scratch;
        if pairs.iter().any(|p| p.0 == j) {
            let w = self.weight(f.layer, f.linear)?;
            v.push(rows_cm_launch(f.dy, s.qa, s.sa, s.part, f.t, f.n)?);
            v.push(product_launch(f, s.qa, s.sa, w.q_cols, w.s_cols)?);
            return Some(());
        }
        if pairs.iter().any(|p| p.1 == j) {
            v.push(cols_t_launch(f.dy, s.part, s.qa, s.sa, f.t, f.n)?);
            v.extend(cols_launches(f.x, s.part, s.qb, s.sb, f.t, f.k)?);
            v.push(product_launch(f, s.qa, s.sa, s.qb, s.sb)?);
            return Some(());
        }
        self.job_launches_into(j, v)
    }

    /// C-173 (1a) (§56): the dX / dW pairs whose dY and X can be rounded together by `q8_wmax` + `q8_wscale` +
    /// `q8_wq` before the dX product — the S6 pairs ([`Plan::dy_pairs`]: same layer and Linear, dW right after dX, the
    /// same dY, t and n, the dX result clear of dY) whose dY [t, n] and X [t, k] fit the table (t % 64, n % 128,
    /// k % 128, both at 16 bytes) and whose dX result is clear of X too (X is now read before the dX product).
    pub fn dyx_pairs(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for (j, a) in self.jobs.iter().enumerate() {
            let Some(b) = self.jobs.get(j + 1) else {
                continue;
            };
            let (t, k, n) = (u64::from(a.t), u64::from(a.k), u64::from(a.n));
            let fits = |m: u64, rows: u32, cols: u32| {
                WEntry {
                    w: m,
                    q_rows: 4,
                    s_rows: 4,
                    q_cols: 4,
                    s_cols: 4,
                    n: rows,
                    k: cols,
                }
                .fits()
            };
            let ok = a.product == Product::Dx
                && b.product == Product::Dw
                && b.index == a.index + 1
                && a.layer == b.layer
                && a.linear == b.linear
                && a.dy != 0
                && b.x != 0
                && a.dy == b.dy
                && a.t == b.t
                && a.n == b.n
                && a.k == b.k
                && !overlaps(a.out, 4 * t * k, a.dy, 4 * t * n)
                && !overlaps(a.out, 4 * t * k, b.x, 4 * t * k)
                && fits(a.dy, a.t, a.n)
                && fits(b.x, b.t, b.k);
            if ok {
                v.push((j, j + 1));
            }
        }
        v
    }

    /// True when `[base, base + bytes)` touches this plan's 8-bit area, the weights, the gradient or a buffer a product
    /// of the plan reads or writes.
    fn touches(&self, base: u64, bytes: u64, weights: (u64, u64), grads: (u64, u64)) -> bool {
        if overlaps(base, bytes, self.base, self.bytes)
            || overlaps(base, bytes, weights.0, weights.1)
            || overlaps(base, bytes, grads.0, grads.1)
        {
            return true;
        }
        self.jobs.iter().any(|f| {
            let (tt, k, n) = (u64::from(f.t), u64::from(f.k), u64::from(f.n));
            let out_len = match f.product {
                Product::Fwd => 4 * tt * n,
                Product::Dx => 4 * tt * k,
                Product::Dw => 4 * n * k,
            };
            [
                (f.x, 4 * tt * k),
                (f.dy, 4 * tt * n),
                (f.bias, 4 * n),
                (f.out, out_len),
                (f.tail.map_or(0, |t| t.1), out_len),
            ]
            .iter()
            .any(|&(a, l)| a != 0 && overlaps(base, bytes, a, l))
        })
    }

    /// The 2-entry table of one pair: dY (rows → `qa` / `sa`, columns → `qc` / `sc`), then X (rows → the dump,
    /// columns → `qb` / `sb`).
    fn dyx_table(
        &self,
        dx: usize,
        dw: usize,
        qc: u64,
        sc: u64,
        dq: u64,
        ds: u64,
    ) -> Option<WTable> {
        let (a, b) = (self.jobs.get(dx)?, self.jobs.get(dw)?);
        let s = &self.scratch;
        Some(WTable {
            entries: alloc::vec![
                WEntry {
                    w: a.dy,
                    q_rows: s.qa,
                    s_rows: s.sa,
                    q_cols: qc,
                    s_cols: sc,
                    n: a.t,
                    k: a.n,
                },
                WEntry {
                    w: b.x,
                    q_rows: dq,
                    s_rows: ds,
                    q_cols: s.qb,
                    s_cols: s.sb,
                    n: b.t,
                    k: b.k,
                },
            ],
        })
    }

    /// The layout of [`Plan::dyx_area`] from `base`: `[qc, sc, dump_q, dump_s, part, bytes]`.
    fn dyx_layout(&self, base: u64, pairs: &[(usize, usize)]) -> Option<[u64; 6]> {
        let (mut qc_b, mut sc_b, mut dq_b, mut ds_b, mut part_f) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for &(dx, dw) in pairs {
            let (a, b) = (self.jobs.get(dx)?, self.jobs.get(dw)?);
            let (t, n, k) = (u64::from(a.t), u64::from(a.n), u64::from(b.k));
            qc_b = qc_b.max(n * t);
            sc_b = sc_b.max(4 * n);
            dq_b = dq_b.max(t * k);
            ds_b = ds_b.max(4 * t);
            part_f = part_f.max(self.dyx_table(dx, dw, 4, 4, 4, 4)?.part_bytes());
        }
        let qc = up(base + 128 * pairs.len() as u64, 256);
        let sc = up(qc + qc_b, 256);
        let dump_q = up(sc + sc_b, 256);
        let dump_s = up(dump_q + dq_b, 256);
        let part = up(dump_s + ds_b, 256);
        Some([qc, sc, dump_q, dump_s, part, up(part + part_f, 256) - base])
    }

    /// C-173 (1a) (§56): where the tables, `qc` / `sc`, the dump and the partials of [`finish_wq_dyx`] go, from `base`
    /// (256-byte aligned, non-zero): the tables (128 B per pair of [`Plan::dyx_pairs`]), then the rest, each 256-byte
    /// aligned. Refused when there is no pair, or when the area overlaps this plan's 8-bit area, the weights, the
    /// gradient, a buffer of the step or the 1b area `wq`. The table bytes are the same every step (written once).
    pub fn dyx_area(
        &self,
        base: u64,
        weights: (u64, u64),
        grads: (u64, u64),
        wq: &WqArea,
    ) -> GpuResult<DyxArea> {
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8: zona perechilor nealiniata"));
        }
        let pairs = self.dyx_pairs();
        if pairs.is_empty() {
            return Err(bad("q8: nicio pereche dX / dW pentru q8_wq"));
        }
        let [qc, sc, dump_q, dump_s, part, bytes] = self
            .dyx_layout(base, &pairs)
            .ok_or(bad("q8: pereche fara tabel"))?;
        let tables = base;
        if self.touches(base, bytes, weights, grads) || overlaps(base, bytes, wq.table, wq.bytes) {
            return Err(bad(
                "q8: zona perechilor peste alta zona / un buffer al pasului",
            ));
        }
        let mut out = Vec::with_capacity(pairs.len());
        let mut table_bytes = Vec::with_capacity(128 * pairs.len());
        for (i, &(dx, dw)) in pairs.iter().enumerate() {
            let tab = self
                .dyx_table(dx, dw, qc, sc, dump_q, dump_s)
                .ok_or(bad("q8: pereche fara tabel"))?;
            let blocks = tab.blocks().ok_or(bad("q8: pereche refuzata de q8_wq"))?;
            table_bytes.extend(tab.encode().ok_or(bad("q8: tabelul refuzat"))?);
            out.push(DyxPair {
                dx,
                dw,
                table: tables + 128 * i as u64,
                blocks,
            });
        }
        Ok(DyxArea {
            base,
            qc,
            sc,
            dump_q,
            dump_s,
            part,
            bytes,
            pairs: out,
            table_bytes,
        })
    }

    /// True when `a` is what [`Plan::dyx_area`] gives for this plan at `a.base` (the same pairs and tables).
    fn dyx_is_mine(&self, a: &DyxArea) -> bool {
        let pairs = self.dyx_pairs();
        if pairs.len() != a.pairs.len()
            || self.dyx_layout(a.base, &pairs)
                != Some([a.qc, a.sc, a.dump_q, a.dump_s, a.part, a.bytes])
        {
            return false;
        }
        let mut tb = Vec::with_capacity(a.table_bytes.len());
        for (i, (&(dx, dw), p)) in pairs.iter().zip(&a.pairs).enumerate() {
            let Some(tab) = self.dyx_table(dx, dw, a.qc, a.sc, a.dump_q, a.dump_s) else {
                return false;
            };
            if p.dx != dx
                || p.dw != dw
                || p.table != a.base + 128 * i as u64
                || tab.blocks() != Some(p.blocks)
            {
                return false;
            }
            match tab.encode() {
                Some(b) => tb.extend(b),
                None => return false,
            }
        }
        tb == a.table_bytes
    }

    /// [`Plan::job_launches`] with the pairs of `a` (C-173 (1a), §56): a paired dX job has `q8_wmax` + `q8_wscale` +
    /// `q8_wq` over its pair's table, then its product (A = `qa` / `sa` as today); a paired dW job has only its product,
    /// with A = `qc` / `sc`. Every other job is as in [`Plan::job_launches`].
    pub fn job_launches_dyx(&self, j: usize, a: &DyxArea) -> Option<Vec<Launch>> {
        let mut v = Vec::with_capacity(JOB_LAUNCHES_MAX);
        self.job_launches_dyx_into(j, a, &mut v)?;
        Some(v)
    }

    /// [`Plan::job_launches_dyx`] into `v` (emptied first), as [`Plan::job_launches_into`].
    fn job_launches_dyx_into(&self, j: usize, a: &DyxArea, v: &mut Vec<Launch>) -> Option<()> {
        v.clear();
        let f = self.jobs.get(j)?;
        let s = &self.scratch;
        if let Some(p) = a.pairs.iter().find(|p| p.dx == j) {
            let w = self.weight(f.layer, f.linear)?;
            for (prog, blocks) in [WMAX, WSCALE, WQ].iter().zip(p.blocks) {
                let args = WArgs {
                    tab: p.table,
                    part: a.part,
                    count: 2,
                    blocks,
                };
                v.push(small(prog, args.cbuf(), args.grid())?);
            }
            v.push(product_launch(f, s.qa, s.sa, w.q_cols, w.s_cols)?);
            return Some(());
        }
        if a.pairs.iter().any(|p| p.dw == j) {
            v.push(product_launch(f, a.qc, a.sc, s.qb, s.sb)?);
            return Some(());
        }
        self.job_launches_into(j, v)
    }

    /// The `ln_fwd_q8` launch of [`Plan::lns`] `i`.
    pub fn ln_launch(&self, i: usize) -> Option<Launch> {
        ln_launch(&self.lns.get(i)?.args)
    }

    /// Launches added to the step (CALCUL): the weight copies, plus every rounding of an activation (the
    /// `ln_fwd_q8` launches take the place of `ln_fwd` 1:1, each product of an int8 product 1:1).
    pub fn added_launches(&self) -> usize {
        let fed = |f: &Found| self.lns.iter().any(|l| l.product == f.index);
        3 * self.weights.len()
            + self
                .jobs
                .iter()
                .map(|f| match f.product {
                    Product::Fwd if fed(f) => 0,
                    Product::Fwd | Product::Dx => 1,
                    Product::Dw => 4,
                })
                .sum::<usize>()
    }
}

/// Finds the 8-bit work of one step's mixed list and lays its memory out from `base`. `weights` / `grads` = (address,
/// bytes) of the flat weight and gradient buffers; `base` must be 256-byte aligned and the area it starts must
/// overlap neither of them nor any buffer a product reads or writes. A product the int8 programs refuse (shape,
/// alignment) is left as it is and counted in [`Plan::left`]; it is not an error.
pub fn plan(
    list: &[MixedLaunch],
    weights: (u64, u64),
    grads: (u64, u64),
    base: u64,
) -> GpuResult<Plan> {
    if base == 0 || !base.is_multiple_of(256) {
        return Err(bad("q8: baza nealiniata"));
    }
    // 1. The products, read back.
    let mut found = Vec::new();
    let mut left = 0usize;
    for (i, l) in list.iter().enumerate() {
        if Linear::of_tag(l.tag()).is_none() {
            continue;
        }
        match read(i, l) {
            Some(f) => found.push(f),
            None => left += 1,
        }
    }
    // 2. The weights of every Linear, from its forward product (W inside the weights), in list order.
    let mut copies: Vec<WeightCopy> = Vec::new();
    let mut at = base;
    for f in found.iter().filter(|f| f.product == Product::Fwd) {
        let (n, k) = (u64::from(f.n), u64::from(f.k));
        if !inside(f.w, 4 * n * k, weights)
            || copies
                .iter()
                .any(|c| c.layer == f.layer && c.linear == f.linear)
        {
            continue;
        }
        let q_rows = at;
        let s_rows = up(q_rows + n * k, 256);
        let q_cols = up(s_rows + 4 * n, 256);
        let s_cols = up(q_cols + k * n, 256);
        at = up(s_cols + 4 * k, 256);
        copies.push(WeightCopy {
            layer: f.layer,
            linear: f.linear,
            w: f.w,
            n: f.n,
            k: f.k,
            q_rows,
            s_rows,
            q_cols,
            s_cols,
        });
    }
    let weight_bytes = at - base;
    // 3. Keep a product only if its Linear has a copy of the same shape (dX: same W; dW: C at W's place in the
    //    gradient) — anything else stays as it is.
    let mut jobs = Vec::new();
    let (mut tied_dx, mut tied_dw) = (0usize, 0usize);
    for f in found {
        let c = copies
            .iter()
            .find(|c| c.layer == f.layer && c.linear == f.linear && c.n == f.n && c.k == f.k);
        let ok = match (f.product, c) {
            (Product::Fwd, Some(c)) => c.w == f.w,
            (Product::Dx, Some(c)) => {
                let t = c.w == f.w;
                tied_dx += usize::from(t);
                t
            }
            (Product::Dw, Some(c)) => {
                let t = f.out >= grads.0 && f.out - grads.0 == c.w - weights.0;
                tied_dw += usize::from(t);
                t
            }
            _ => false,
        };
        if ok {
            jobs.push(f);
        } else {
            left += 1;
        }
    }
    // 4. The scratch, sized for the largest product.
    let mut size = [0u64; 5];
    for f in &jobs {
        for (s, n) in size.iter_mut().zip(need(f)) {
            *s = (*s).max(n);
        }
    }
    for c in &copies {
        // the weights' own column maxima
        let p = 4 * (u64::from(c.n) / u64::from(TILE)) * u64::from(c.k);
        size[4] = size[4].max(p);
    }
    let mut addr = [0u64; 5];
    for (a, s) in addr.iter_mut().zip(size) {
        *a = at;
        at = up(at + s.max(16), 256);
    }
    let scratch = Scratch {
        qa: addr[0],
        sa: addr[1],
        qb: addr[2],
        sb: addr[3],
        part: addr[4],
        qa_bytes: size[0],
        sa_bytes: size[1],
        qb_bytes: size[2],
        sb_bytes: size[3],
        part_bytes: size[4],
    };
    let bytes = at - base;
    // 5. The area must stay clear of the weights, the gradient and every buffer a product touches.
    if overlaps(base, bytes, weights.0, weights.1) || overlaps(base, bytes, grads.0, grads.1) {
        return Err(bad("q8: zona de 8 biti peste greutati / gradient"));
    }
    for f in &jobs {
        let (t, k, n) = (u64::from(f.t), u64::from(f.k), u64::from(f.n));
        let out_len = match f.product {
            Product::Fwd => 4 * t * n,
            Product::Dx => 4 * t * k,
            Product::Dw => 4 * n * k,
        };
        let touched = [
            (f.x, 4 * t * k),
            (f.dy, 4 * t * n),
            (f.bias, 4 * n),
            (f.out, out_len),
            (f.tail.map_or(0, |t| t.1), out_len),
        ];
        if touched
            .iter()
            .any(|&(a, l)| a != 0 && overlaps(base, bytes, a, l))
        {
            return Err(bad("q8: zona de 8 biti peste un buffer al pasului"));
        }
    }
    // 6. The LayerNorm before qkv / fc: its y is the forward product's x.
    let mut lns = Vec::new();
    for f in jobs
        .iter()
        .filter(|f| f.product == Product::Fwd && matches!(f.linear, Linear::Qkv | Linear::Fc))
    {
        let Some((li, la)) = list[..f.index]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, l)| match l {
                MixedLaunch::Std(s) => ln_args(s).map(|a| (i, a)),
                _ => None,
            })
        else {
            continue;
        };
        if la.y != f.x || la.rows != f.t || la.c != f.k {
            continue;
        }
        let args = lf::Q8Args {
            ln: la,
            q: scratch.qa,
            s: scratch.sa,
        };
        if args.fits() {
            lns.push(LnJob {
                index: li,
                product: f.index,
                args,
            });
        }
    }
    let p = Plan {
        jobs,
        lns,
        weights: copies,
        scratch,
        left,
        tied_dx,
        tied_dw,
        base,
        bytes,
        weight_bytes,
    };
    // 7. Every launch must come out (an address or a shape a program refuses → that product stays as it is).
    let mut keep = Vec::with_capacity(p.jobs.len());
    let mut one = Vec::with_capacity(JOB_LAUNCHES_MAX);
    for j in 0..p.jobs.len() {
        keep.push(p.job_launches_into(j, &mut one).is_some());
    }
    if keep.iter().all(|k| *k) && p.weight_launches().is_some() {
        return Ok(p);
    }
    let Plan { jobs, lns, .. } = p.clone();
    let refused = keep.iter().filter(|k| !**k).count();
    let jobs: Vec<Found> = jobs
        .into_iter()
        .zip(keep)
        .filter_map(|(f, k)| k.then_some(f))
        .collect();
    let lns = lns
        .into_iter()
        .filter(|l| jobs.iter().any(|f| f.index == l.product))
        .collect();
    let p = Plan {
        jobs,
        lns,
        left: p.left + refused,
        ..p
    };
    if p.weight_launches().is_none() {
        return Err(bad("q8: copiile greutatilor refuzate"));
    }
    Ok(p)
}

/// C-169 S4e (`docs/C-169_PAS_8BITI_PLAN.md` §30, session 329): the v10 work left in the 8-bit step — the `_nt` products
/// `q8` does not take (on #513: the tied head, A = the `y` of `lnf`, B = the token table), found by
/// [`crate::v10_step::plan_where`] with the f16 copies laid out from `f16_base`. Refused when that area overlaps the
/// 8-bit area (`q8.base`, `q8.bytes`) or when an `ln_fwd` v10 would rewrite is also one of `q8.lns`.
///
/// The binding (no new rewriting code): first [`crate::v10_step::finish`] with this plan on the P3p zone (`n_in` batch
/// copies), then [`finish`] on the QMD list v10 returned, with `n_in + plan.copies.len()` — the `f16_copy` launches pass
/// through untouched like batch copies. Profile: `from_mixed` + `with_copies` + `with_v10` + `with_q8`. SIMULARE /
/// CALCUL only (T342).
pub fn plan_v10_head(
    list: &[MixedLaunch],
    q8: &Plan,
    weights: (u64, u64),
    f16_base: u64,
) -> GpuResult<crate::v10_step::V10Plan> {
    let v = crate::v10_step::plan_where(
        list,
        weights,
        f16_base,
        crate::v10_step::narrow_os535,
        |i| !q8.jobs.iter().any(|f| f.index == i),
    )?;
    if overlaps(f16_base, v.f16_bytes, q8.base, q8.bytes) {
        return Err(bad("q8: copiile f16 ale capului peste zona pe 8 biti"));
    }
    if v.lns
        .iter()
        .any(|a| q8.lns.iter().any(|b| b.index == a.index))
    {
        return Err(bad("q8: acelasi ln_fwd cerut de v10 si de q8"));
    }
    Ok(v)
}

/// Where the eight programs of the 8-bit step are loaded (GPU virtual addresses, 256-byte aligned, non-zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Programs {
    pub rows: u64,
    pub colmax: u64,
    pub cols_t: u64,
    pub ln_fwd_q8: u64,
    pub rs: u64,
    pub rs_res: u64,
    pub rs_geluf: u64,
    pub rs_gelu: u64,
}

impl Q8Programs {
    /// The address of the program a [`Launch`] names (`None`: a name this step does not use).
    pub fn of(&self, name: &str) -> Option<u64> {
        Some(match name {
            "q8_rows" => self.rows,
            "q8_colmax" => self.colmax,
            "q8_cols_t" => self.cols_t,
            "ln_fwd_q8" => self.ln_fwd_q8,
            "mm_s8_v9n_nt_rs" => self.rs,
            "mm_s8_v9n_nt_rs_res" => self.rs_res,
            "mm_s8_v9n_nt_rs_geluf" => self.rs_geluf,
            "mm_s8_v9n_nt_rs_gelu" => self.rs_gelu,
            _ => return None,
        })
    }

    fn all(&self) -> [u64; 8] {
        [
            self.rows,
            self.colmax,
            self.cols_t,
            self.ln_fwd_q8,
            self.rs,
            self.rs_res,
            self.rs_geluf,
            self.rs_gelu,
        ]
    }
}

/// What one QMD of the finished step runs (for the profile and the tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8Kind {
    /// A batch copy of the RAM path or a launch of the list left as P3p packed it.
    Same,
    /// A launch remaking the kept int8 copy of a Linear's weights (start of the step).
    Weight { prog: &'static str },
    /// A rounding of a product's activations, right before that product.
    Round { prog: &'static str },
    /// An `ln_fwd` now on `ln_fwd_q8`.
    LnQ8,
    /// C-169 §75: an `ln_fwd` now on `ln_fwd_q8_w` (one warp per row; [`finish_rows_w`]).
    LnQ8W,
    /// A product now on its 8-bit program.
    Product { prog: &'static str },
}

/// The QMD of `l` with its cbuf at `cbuf_va`: built at the 64 KiB step, then the three step fields set to 26 (100 KiB)
/// for a product ([`Launch::step_100k`]) or 17 (64 KiB) for everything else (§20: no new step in the zone).
fn qmd_of(
    l: &Launch,
    prog_va: u64,
    cbuf_va: u64,
    units100: u32,
) -> GpuResult<[u8; nvidia_rm570::QMD_SIZE]> {
    let qb = ComputeQmd {
        program_va: prog_va,
        registers: l.registers,
        cbuf0_va: cbuf_va,
        cbuf0_size: p8::CBUF_BYTES as u32,
        grid: l.grid,
        block: l.block,
        release: None,
    }
    .to_bytes_with_sm_config(&l.shared, 64 << 10)?;
    let u = if l.step_100k { units100 } else { 17 };
    with_step(qb, [u; 3])
}

/// Rewrites the control zone P3p packed for `list` (`zone` at `zone_va`, `qmds` = its QMD addresses: `n_in` batch
/// copies, then the list, then anything after; `picks` = the packer's choices) as `plan` says (§20):
/// - every product of [`Plan::jobs`]: its cbuf (0x800, right before its QMD) and its QMD rewritten in place for its
///   8-bit program (the launch must still be the one `plan` read: same tag, shape and buffers, packed as an `mm_tc`);
/// - every `ln_fwd` of [`Plan::lns`]: its QMD rewritten in place for `ln_fwd_q8`, its cbuf in the appended area;
/// - the weight copies and the roundings: cbuf + QMD in the appended area (256-byte aligned, [`SLOT_TC`] each).
///
/// Returns the QMD addresses to send — the `n_in` copies, the weight copies, then the list in its order with each
/// product's roundings right before it — and what each one runs. Everything is checked and built before the zone is
/// touched; on any refusal (a missing program, a job that is not its launch, a QMD outside the zone or with a step
/// other than 17 / 26) `zone` is left as it was. SIMULARE / CALCUL only (T338).
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    finish_with(zone, zone_va, list, qmds, n_in, picks, plan, progs, 1)
}

/// [`finish`] with every `q8_cols_t` launch on [`crate::q8_step::COLS_T_V2`] (C-169 S2b, §28): the same QMD list and
/// the same bits; only the program at `progs.cols_t` (load `COLS_T_V2.code` there) and the shared memory in those
/// QMDs (4 608 B) change. SIMULARE only (T341).
#[allow(clippy::too_many_arguments)]
pub fn finish_cols_t_v2(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    finish_with(zone, zone_va, list, qmds, n_in, picks, plan, progs, 2)
}

/// [`finish`] with every `q8_cols_t` launch on [`crate::q8_step::COLS_T_V3`] (C-169 S2c, §40): v2 with the column
/// maximum spread over all 256 threads. The same QMD list and the same bits; only the program at `progs.cols_t` (load
/// `COLS_T_V3.code` there) and, in those QMDs, the shared memory (4 608 B, as v2) and the register count change.
/// SIMULARE only (T355).
#[allow(clippy::too_many_arguments)]
pub fn finish_cols_t_v3(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    finish_with(zone, zone_va, list, qmds, n_in, picks, plan, progs, 3)
}

/// C-169 S5-B (§43): [`finish_cols_t_v2`] (`cols_t` = 2) or [`finish_cols_t_v3`] (`cols_t` = 3) with the weight
/// copies made by [`Plan::weight_launches_rows_cm`]: `q8_rows_cm` (the program [`crate::q8_step::ROWS_CM`], loaded at
/// `rows_cm`, 256-byte aligned) + `q8_cols_t` per Linear — 48 QMDs fewer per step at #513. Everything else (the
/// roundings, the products, the LayerNorms, the order) is that of the `cols_t` version, the same bits. Any other
/// `cols_t` or a missing / unaligned `rows_cm` is refused with `zone` untouched. SIMULARE only (T359).
#[allow(clippy::too_many_arguments)]
pub fn finish_rows_cm(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    rows_cm: u64,
    cols_t: u8,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    if !(cols_t == 2 || cols_t == 3) {
        return Err(bad("q8: rows_cm doar cu q8_cols_t v2 sau v3"));
    }
    if rows_cm == 0 || !rows_cm.is_multiple_of(256) {
        return Err(bad("q8: q8_rows_cm lipsa sau nealiniat"));
    }
    finish_inner(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        picks,
        plan,
        progs,
        cols_t,
        Some(rows_cm),
        WMode::RowsCm,
        false,
    )
}

/// C-169 S6 (§46): the 8-bit step with `q8_cols_t` v2 (`cols_t` = 2) or v3 (`cols_t` = 3) and the dY of every
/// [`Plan::dy_pairs`] pair read once — `q8_rows_cm` (loaded at `rows_cm`, 256-byte aligned) in the dX job, no
/// `q8_colmax(dY)` in the dW job: one QMD fewer per pair (48 at #513). With `weights_cm` the weight copies are also made
/// by `q8_rows_cm` (S5-B, [`finish_rows_cm`]). The same bits as the version without S6 (SIMULARE, T364). Any other
/// `cols_t` or a missing / unaligned `rows_cm` is refused with `zone` untouched.
#[allow(clippy::too_many_arguments)]
pub fn finish_dy_cm(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    rows_cm: u64,
    cols_t: u8,
    weights_cm: bool,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    if !(cols_t == 2 || cols_t == 3) {
        return Err(bad("q8: rows_cm doar cu q8_cols_t v2 sau v3"));
    }
    if rows_cm == 0 || !rows_cm.is_multiple_of(256) {
        return Err(bad("q8: q8_rows_cm lipsa sau nealiniat"));
    }
    finish_inner(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        picks,
        plan,
        progs,
        cols_t,
        Some(rows_cm),
        if weights_cm {
            WMode::RowsCm
        } else {
            WMode::Each
        },
        true,
    )
}

/// How the kept weight copies are remade at the start of the step.
#[derive(Clone, Copy)]
enum WMode<'a> {
    /// `q8_rows` + `q8_colmax` + `q8_cols_t` per Linear.
    Each,
    /// `q8_rows_cm` + `q8_cols_t` per Linear (S5-B).
    RowsCm,
    /// `q8_wmax` + `q8_wscale` + `q8_wq` over all Linear (C-173 (1b)).
    Wq(&'a WqArea, WqPrograms),
}

/// C-173 (1b) (`docs/C-169_PAS_8BITI_PLAN.md` §51–§52): [`finish_cols_t_v2`] (`cols_t` = 2) or [`finish_cols_t_v3`]
/// (`cols_t` = 3) with the kept weight copies remade by three launches over all the Linear
/// ([`Plan::weight_launches_wq`]: `q8_wmax`, `q8_wscale`, `q8_wq`, loaded at `wprogs`) in place of 3 per Linear — 144 → 3
/// QMDs at #513. The table [`WqArea::table_bytes`] must already be in VRAM at `wq.table` (written once). Everything else
/// (the roundings of the activations, the products, the LayerNorms, the order) is that of the `cols_t` version, the same
/// bits (SIMULARE). Another `cols_t`, a missing / unaligned program or an area that is not this plan's is refused with
/// `zone` untouched. The `_pf` products (S7) combine with it as with the other versions (their code at `progs`).
#[allow(clippy::too_many_arguments)]
pub fn finish_wq(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    wq: &WqArea,
    wprogs: WqPrograms,
    cols_t: u8,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    if !(cols_t == 2 || cols_t == 3) {
        return Err(bad("q8: q8_wq doar cu q8_cols_t v2 sau v3"));
    }
    if [wprogs.wmax, wprogs.wscale, wprogs.wq]
        .iter()
        .any(|v| *v == 0 || !v.is_multiple_of(256))
    {
        return Err(bad("q8: q8_wmax / q8_wscale / q8_wq lipsa sau nealiniat"));
    }
    if plan.weight_launches_wq(wq).is_none() {
        return Err(bad("q8: tabelul nu e al acestui plan"));
    }
    finish_inner(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        picks,
        plan,
        progs,
        cols_t,
        None,
        WMode::Wq(wq, wprogs),
        false,
    )
}

/// C-173 (1a) (`docs/C-169_PAS_8BITI_PLAN.md` §56): [`finish_wq`] with the dY and X of every [`Plan::dyx_pairs`] pair
/// rounded by `q8_wmax` + `q8_wscale` + `q8_wq` (the programs of 1b, at `wprogs`) over the pair's 2-entry table, right
/// before the dX product — 7 → 5 QMDs per pair (48 pairs, 96 QMDs fewer at #513). The tables
/// ([`DyxArea::table_bytes`]) must already be in VRAM at `dyx.base` (written once, as the 1b table). The same bits as
/// [`finish_wq`] (SIMULARE). An area that is not this plan's, or anything [`finish_wq`] refuses, is refused with `zone`
/// untouched.
#[allow(clippy::too_many_arguments)]
pub fn finish_wq_dyx(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    wq: &WqArea,
    wprogs: WqPrograms,
    dyx: &DyxArea,
    cols_t: u8,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    if !(cols_t == 2 || cols_t == 3) {
        return Err(bad("q8: q8_wq doar cu q8_cols_t v2 sau v3"));
    }
    if [wprogs.wmax, wprogs.wscale, wprogs.wq]
        .iter()
        .any(|v| *v == 0 || !v.is_multiple_of(256))
    {
        return Err(bad("q8: q8_wmax / q8_wscale / q8_wq lipsa sau nealiniat"));
    }
    if plan.weight_launches_wq(wq).is_none() {
        return Err(bad("q8: tabelul nu e al acestui plan"));
    }
    if !plan.dyx_is_mine(dyx) {
        return Err(bad("q8: zona perechilor nu e a acestui plan"));
    }
    finish_inner_dyx(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        picks,
        plan,
        progs,
        cols_t,
        None,
        WMode::Wq(wq, wprogs),
        false,
        Some(dyx),
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_with(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    cols_t: u8,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    finish_inner(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        picks,
        plan,
        progs,
        cols_t,
        None,
        WMode::Each,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_inner(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    cols_t: u8,
    rows_cm: Option<u64>,
    wmode: WMode<'_>,
    dy_cm: bool,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    finish_inner_dyx(
        zone, zone_va, list, qmds, n_in, picks, plan, progs, cols_t, rows_cm, wmode, dy_cm, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_inner_dyx(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &Plan,
    progs: Q8Programs,
    cols_t: u8,
    rows_cm: Option<u64>,
    wmode: WMode<'_>,
    dy_cm: bool,
    dyx: Option<&DyxArea>,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    // which q8_cols_t: 1 = v1 (as planned), 2 = v2 (S2b), 3 = v3 (S2c)
    let v2l = |l: Launch| match cols_t {
        2 => crate::q8_linear::with_cols_t_v2(l),
        3 => crate::q8_linear::with_cols_t_v3(l),
        _ => l,
    };
    if progs
        .all()
        .iter()
        .any(|v| *v == 0 || !v.is_multiple_of(256))
    {
        return Err(bad("q8: un program lipsa sau nealiniat"));
    }
    if picks.len() != list.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let slot = SLOT_TC as usize;
    let qoff = |va: u64, before: usize| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= before && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8: un QMD in afara zonei"))
    };
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8: unitati necunoscute"))?;
    let step_ok = |off: usize| -> GpuResult<()> {
        let w = words(zone, off);
        let s = STEP_FIELDS.map(|f| f.get(&w));
        if s.iter().all(|v| *v == 17) || s.iter().all(|v| *v == units100) {
            Ok(())
        } else {
            Err(bad("q8: treapta SM necunoscuta intr-un QMD"))
        }
    };
    let va_of = |l: &Launch| match (l.name, rows_cm, wmode) {
        ("q8_rows_cm", Some(va), _) => Ok(va),
        ("q8_wmax", _, WMode::Wq(_, w)) => Ok(w.wmax),
        ("q8_wscale", _, WMode::Wq(_, w)) => Ok(w.wscale),
        ("q8_wq", _, WMode::Wq(_, w)) => Ok(w.wq),
        _ => progs.of(l.name).ok_or(bad("q8: program fara adresa")),
    };
    let aux0 = zone.len().div_ceil(256) * 256;
    let mut aux = 0usize; // slots used in the appended area
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    // A new launch in the appended area: its cbuf, then its QMD; returns the QMD address.
    let put = |l: &Launch, aux: &mut usize, writes: &mut Vec<(usize, Vec<u8>)>| -> GpuResult<u64> {
        let at = aux0 + *aux * slot;
        *aux += 1;
        let qb = qmd_of(l, va_of(l)?, zone_va + at as u64, units100)?;
        writes.push((at, l.cbuf.to_vec()));
        writes.push((at + c, qb.to_vec()));
        Ok(zone_va + (at + c) as u64)
    };
    // 1. The LayerNorms (their cbufs first in the appended area).
    let mut kinds = alloc::vec![Q8Kind::Same; qmds.len()];
    for (i, j) in plan.lns.iter().enumerate() {
        let MixedLaunch::Std(x) = list.get(j.index).ok_or(bad("q8: index in afara listei"))? else {
            return Err(bad("q8: la indexul unei lucrari ln nu e ln_fwd"));
        };
        if ln_args(x) != Some(j.args.ln) {
            return Err(bad("q8: lucrarea ln nu e a acestei lansari"));
        }
        let l = plan.ln_launch(i).ok_or(bad("q8: ln_fwd_q8 refuzat"))?;
        let off = qoff(qmds[n_in + j.index], SLOT as usize - n)?;
        step_ok(off)?;
        let at = aux0 + aux * slot;
        aux += 1;
        let qb = qmd_of(&l, va_of(&l)?, zone_va + at as u64, units100)?;
        writes.push((at, l.cbuf.to_vec()));
        writes.push((off, qb.to_vec()));
        kinds[n_in + j.index] = Q8Kind::LnQ8;
    }
    // 2. The weight copies.
    let wl: Vec<Launch> = match wmode {
        WMode::Each => plan.weight_launches(),
        WMode::RowsCm => plan.weight_launches_rows_cm(),
        WMode::Wq(a, _) => plan.weight_launches_wq(a),
    }
    .ok_or(bad("q8: copiile greutatilor refuzate"))?
    .into_iter()
    .map(v2l)
    .collect();
    let mut head = Vec::with_capacity(wl.len());
    for l in &wl {
        head.push((
            put(l, &mut aux, &mut writes)?,
            Q8Kind::Weight { prog: l.name },
        ));
    }
    // 3. The products, in place, and their roundings in the appended area.
    let mut before: Vec<Vec<(u64, Q8Kind)>> = alloc::vec![Vec::new(); list.len()];
    let pairs = if dy_cm { plan.dy_pairs() } else { Vec::new() };
    let mut v: Vec<Launch> = Vec::with_capacity(JOB_LAUNCHES_MAX);
    for (jn, f) in plan.jobs.iter().enumerate() {
        let l = list.get(f.index).ok_or(bad("q8: index in afara listei"))?;
        if read(f.index, l).as_ref() != Some(f) {
            return Err(bad("q8: lucrarea nu e a acestei lansari"));
        }
        if picks[f.index].is_none() {
            return Err(bad("q8: produsul nu e impachetat ca mm_tc"));
        }
        match dyx {
            Some(a) => plan.job_launches_dyx_into(jn, a, &mut v),
            None => plan.job_launches_dy_cm_into(jn, &pairs, &mut v),
        }
        .ok_or(bad("q8: lansarile produsului refuzate"))?;
        for l in &mut v {
            *l = v2l(*l);
        }
        let (prod, rounds) = v.split_last().ok_or(bad("q8: produs fara lansari"))?;
        let qva = qmds[n_in + f.index];
        let off = qoff(qva, c)?;
        step_ok(off)?;
        let qb = qmd_of(prod, va_of(prod)?, qva - c as u64, units100)?;
        writes.push((off - c, prod.cbuf.to_vec()));
        writes.push((off, qb.to_vec()));
        kinds[n_in + f.index] = Q8Kind::Product { prog: prod.name };
        for r in rounds {
            before[f.index].push((
                put(r, &mut aux, &mut writes)?,
                Q8Kind::Round { prog: r.name },
            ));
        }
    }
    // 4. Then the zone.
    zone.resize(aux0 + aux * slot, 0);
    for (at, b) in writes {
        zone[at..at + b.len()].copy_from_slice(&b);
    }
    let added = head.len() + before.iter().map(Vec::len).sum::<usize>();
    let mut q_out = Vec::with_capacity(qmds.len() + added);
    let mut k_out = Vec::with_capacity(qmds.len() + added);
    q_out.extend_from_slice(&qmds[..n_in]);
    k_out.extend_from_slice(&kinds[..n_in]);
    for (q, k) in head {
        q_out.push(q);
        k_out.push(k);
    }
    for (i, b) in before.iter().enumerate() {
        for (q, k) in b {
            q_out.push(*q);
            k_out.push(*k);
        }
        q_out.push(qmds[n_in + i]);
        k_out.push(kinds[n_in + i]);
    }
    q_out.extend_from_slice(&qmds[n_in + list.len()..]);
    k_out.extend_from_slice(&kinds[n_in + list.len()..]);
    Ok((q_out, k_out))
}

// --- C-173 (1a) step 2 (`docs/C-169_PAS_8BITI_PLAN.md` §59–§60): the second pass of every split column sum in one
// `colsum_tab` launch before the first `gnorm` ------------------------------------------------------------------------

/// One split column sum of the list: the `colsum_part` launch and the one (bias) or two (LayerNorm: dγ, dβ) `colsum`
/// launches right after it, all by list index, and the area of its own partials (`p1` = 0 for a bias).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CstSum {
    pub part: usize,
    pub sums: [Option<usize>; 2],
    pub p0: u64,
    pub p1: u64,
}

/// C-173 (1a) step 2: where every split sum keeps its partials and the `colsum_tab` table ([`cst_area`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CstArea {
    /// The table at `base` (256-byte aligned), then the partials.
    pub base: u64,
    /// Bytes from `base` to the end of the last partial area.
    pub bytes: u64,
    /// The table: write it **once** at `base` before the first step (it does not change between steps).
    pub table_bytes: Vec<u8>,
    pub args: crate::colsum_tab::Args,
    pub sums: Vec<CstSum>,
    /// List index of the first `gnorm` (the new launch goes right before it).
    pub before: usize,
    /// Length of the list it was made for.
    pub list_len: usize,
}

/// A split sum as [`cst_area`] finds it: the `colsum_part` index and arguments, its second-pass launches.
type CstFound = (
    usize,
    crate::colsum_part::Args,
    [Option<(usize, crate::colsum::Args)>; 2],
);

fn cst_u64(cb: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(cb[o..o + 8].try_into().unwrap_or([0; 8]))
}

fn cst_u32(cb: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(cb[o..o + 4].try_into().unwrap_or([0; 4]))
}

/// The `colsum_part` arguments of a launch of the list (`None`: another program, or a cbuf that is not exactly what
/// `colsum_part::Args::cbuf` writes).
fn cst_part_args(l: &MixedLaunch) -> Option<crate::colsum_part::Args> {
    use crate::colsum::Mode;
    use crate::train_step::Prog;
    let MixedLaunch::Std(x) = l else { return None };
    if x.prog != Prog::ColsumPart {
        return None;
    }
    let cb = &x.cbuf;
    let mode = match cst_u32(cb, 0x60) {
        0 => Mode::Bias,
        1 => Mode::LayerNorm,
        _ => return None,
    };
    let a = crate::colsum_part::Args {
        dy: cst_u64(cb, 0x28),
        x: cst_u64(cb, 0x30),
        mean: cst_u64(cb, 0x38),
        rstd: cst_u64(cb, 0x40),
        p0: cst_u64(cb, 0x48),
        p1: cst_u64(cb, 0x50),
        rows: cst_u32(cb, 0x58),
        c: cst_u32(cb, 0x5c),
        mode,
        chunk: cst_u32(cb, 0x64),
    };
    let re = a.cbuf()?;
    let n = re.len();
    (cb[..n] == re[..] && cb[n..].iter().all(|b| *b == 0)).then_some(a)
}

/// The `colsum` (bias mode) arguments of a launch of the list, if it is one.
fn cst_sum_args(l: &MixedLaunch) -> Option<crate::colsum::Args> {
    use crate::colsum::Mode;
    use crate::train_step::Prog;
    let MixedLaunch::Std(x) = l else { return None };
    if x.prog != Prog::Colsum {
        return None;
    }
    let cb = &x.cbuf;
    if cst_u32(cb, 0x60) != 0 {
        return None;
    }
    let a = crate::colsum::Args {
        dy: cst_u64(cb, 0x28),
        x: cst_u64(cb, 0x30),
        mean: cst_u64(cb, 0x38),
        rstd: cst_u64(cb, 0x40),
        s0: cst_u64(cb, 0x48),
        s1: cst_u64(cb, 0x50),
        rows: cst_u32(cb, 0x58),
        c: cst_u32(cb, 0x5c),
        mode: Mode::Bias,
    };
    let re = a.cbuf()?;
    let n = re.len();
    (cb[..n] == re[..] && cb[n..].iter().all(|b| *b == 0)).then_some(a)
}

/// C-173 (1a) step 2 (§59): finds every split column sum of `list` (a `colsum_part` followed by its one or two
/// second-pass `colsum` launches over its partials — a `colsum` anywhere else is refused: every sum must be split) and
/// the first `gnorm` after all of them, and lays out at `base` (256-byte aligned) the `colsum_tab` table and one
/// partial area per sum (256-byte aligned, 256 bytes of gap after each, as every region of the arena). `avoid`: the
/// regions (start, bytes) the area must not touch (weights, gradient, the 8-bit zone, 1b's / 1a's areas, …).
pub fn cst_area(list: &[MixedLaunch], base: u64, avoid: &[(u64, u64)]) -> GpuResult<CstArea> {
    use crate::colsum::Mode;
    use crate::colsum_tab::{Args as TArgs, ENTRY_BYTES, Entry, Table};
    use crate::train_step::Prog;
    if base == 0 || !base.is_multiple_of(256) {
        return Err(bad("q8-cst: baza zonei lipsa sau nealiniata"));
    }
    let mut found: Vec<CstFound> = Vec::new();
    let mut i = 0;
    while i < list.len() {
        if let Some(p) = cst_part_args(&list[i]) {
            let g = p.groups();
            let want = |j: usize, src: u64| -> GpuResult<(usize, crate::colsum::Args)> {
                let s = list
                    .get(j)
                    .and_then(cst_sum_args)
                    .ok_or(bad("q8-cst: dupa colsum_part nu vine colsum-ul lui"))?;
                if s.dy != src || s.rows != g || s.c != p.c {
                    return Err(bad(
                        "q8-cst: colsum-ul nu citeste partialele lui colsum_part",
                    ));
                }
                Ok((j, s))
            };
            let first = want(i + 1, p.p0)?;
            let second = if p.mode == Mode::LayerNorm {
                Some(want(i + 2, p.p1)?)
            } else {
                None
            };
            i += if second.is_some() { 3 } else { 2 };
            found.push((
                i - if second.is_some() { 3 } else { 2 },
                p,
                [Some(first), second],
            ));
            continue;
        }
        if matches!(&list[i], MixedLaunch::Std(x) if x.prog == Prog::Colsum) {
            return Err(bad("q8-cst: un colsum neimpartit in lista"));
        }
        i += 1;
    }
    if found.is_empty() {
        return Err(bad("q8-cst: nicio suma impartita in lista"));
    }
    let last = found
        .iter()
        .flat_map(|(_, _, s)| s.iter().flatten().map(|(j, _)| *j))
        .max()
        .unwrap_or(0);
    let before = list
        .iter()
        .position(|l| matches!(l, MixedLaunch::Std(x) if x.prog == Prog::Gnorm))
        .filter(|b| *b > last)
        .ok_or(bad("q8-cst: gnorm lipseste sau vine inaintea unei sume"))?;
    let up = |v: u64| v.div_ceil(256) * 256;
    let n_entries: usize = found
        .iter()
        .map(|(_, _, s)| s.iter().flatten().count())
        .sum();
    let mut at = up(base + (ENTRY_BYTES * n_entries) as u64) + 256;
    let mut sums = Vec::with_capacity(found.len());
    let mut entries = Vec::with_capacity(n_entries);
    for (pi, p, s) in &found {
        let bytes = 4 * u64::from(p.groups()) * u64::from(p.c);
        let p0 = at;
        at = up(at + bytes) + 256;
        let p1 = if p.mode == Mode::LayerNorm {
            let v = at;
            at = up(at + bytes) + 256;
            v
        } else {
            0
        };
        for (k, x) in s.iter().enumerate() {
            if let Some((_, a)) = x {
                entries.push(Entry {
                    src: if k == 0 { p0 } else { p1 },
                    dst: a.s0,
                    rows: a.rows,
                    c: a.c,
                });
            }
        }
        sums.push(CstSum {
            part: *pi,
            sums: [s[0].map(|(j, _)| j), s[1].map(|(j, _)| j)],
            p0,
            p1,
        });
    }
    let bytes = at - base;
    if avoid
        .iter()
        .any(|(a, n)| *n != 0 && base < a + n && *a < base + bytes)
    {
        return Err(bad("q8-cst: zona se suprapune peste alta zona"));
    }
    // No sum may land in the new area (the table or any partials).
    if entries
        .iter()
        .any(|e| e.dst < base + bytes && base < e.dst + 4 * u64::from(e.c))
    {
        return Err(bad("q8-cst: o suma cade in zona noua"));
    }
    let table = Table { entries };
    let table_bytes = table
        .encode()
        .ok_or(bad("q8-cst: tabelul colsum_tab refuzat"))?;
    let args = TArgs::of(&table, base).ok_or(bad("q8-cst: argumentele colsum_tab refuzate"))?;
    Ok(CstArea {
        base,
        bytes,
        table_bytes,
        args,
        sums,
        before,
        list_len: list.len(),
    })
}

/// C-173 (1a) step 2 (§59): applied to what a `finish_*` of this module returned (`out`: QMD addresses and kinds)
/// for the same `list` / `qmds` / `n_in`: every `colsum_part` of `area` gets its own partial area (its cbuf rewritten
/// in place — it must still be the one the list packed), the second-pass `colsum` QMDs leave the list, and one
/// `colsum_tab` launch (cbuf + QMD in the appended area, [`SLOT_TC`]) goes right before the first `gnorm`, as
/// [`Q8Kind::Same`] (profile: [`crate::train_profile::StepProfile::with_cst`]). `prog_va`: where `colsum_tab`'s code
/// is (256-byte aligned). The table must already be at `area.base` (written once). Everything is checked before the
/// zone is touched; on refusal the zone is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn finish_cst(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    area: &CstArea,
    prog_va: u64,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::colsum_tab::COLSUM_TAB;
    let (q_in, k_in) = out;
    if prog_va == 0 || !prog_va.is_multiple_of(256) {
        return Err(bad("q8-cst: colsum_tab lipsa sau nealiniat"));
    }
    if q_in.len() != k_in.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-cst: listele de alta lungime"));
    }
    if area.list_len != list.len() || cst_area(list, area.base, &[]).as_ref() != Ok(area) {
        return Err(bad("q8-cst: zona nu e a acestei liste"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let cbs = 0x100usize;
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    for s in &area.sums {
        let MixedLaunch::Std(x) = &list[s.part] else {
            return Err(bad("q8-cst: colsum_part disparut"));
        };
        let qva = qmds[n_in + s.part];
        let off = qva
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= cbs && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-cst: un QMD in afara zonei"))?;
        if zone[off - cbs..off] != x.cbuf[..] {
            return Err(bad("q8-cst: cbuf-ul lui colsum_part nu e cel din lista"));
        }
        let mut a = cst_part_args(&list[s.part]).ok_or(bad("q8-cst: colsum_part schimbat"))?;
        a.p0 = s.p0;
        if s.p1 != 0 {
            a.p1 = s.p1;
        }
        let re = a.cbuf().ok_or(bad("q8-cst: colsum_part refuzat"))?;
        let mut cb = [0u8; 0x100];
        cb[..re.len()].copy_from_slice(&re);
        writes.push((off - cbs, cb.to_vec()));
    }
    // The QMDs that leave, and the one the new launch goes before.
    let gone: Vec<u64> = area
        .sums
        .iter()
        .flat_map(|s| s.sums.iter().flatten().map(|j| qmds[n_in + *j]))
        .collect();
    for g in &gone {
        if q_in.iter().filter(|q| *q == g).count() != 1 {
            return Err(bad("q8-cst: un colsum lipseste din lista trimisa"));
        }
    }
    let gva = qmds[n_in + area.before];
    let gpos = q_in
        .iter()
        .position(|q| *q == gva)
        .ok_or(bad("q8-cst: gnorm lipseste din lista trimisa"))?;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-cst: unitati necunoscute"))?;
    let l = Launch {
        name: COLSUM_TAB.name,
        code: COLSUM_TAB.code,
        sha256: COLSUM_TAB.sha256,
        registers: COLSUM_TAB.registers,
        shared: COLSUM_TAB.shared,
        step_100k: false,
        cbuf: area
            .args
            .cbuf()
            .ok_or(bad("q8-cst: argumentele colsum_tab refuzate"))?,
        grid: area.args.grid(),
        block: crate::colsum_tab::BLOCK,
    };
    let at = zone.len().div_ceil(256) * 256;
    let c = p8::CBUF_BYTES;
    let qb = qmd_of(&l, prog_va, zone_va + at as u64, units100)?;
    let new_q = zone_va + (at + c) as u64;
    writes.push((at, l.cbuf.to_vec()));
    writes.push((at + c, qb.to_vec()));
    zone.resize(at + SLOT_TC as usize, 0);
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    let mut q_out = Vec::with_capacity(q_in.len() + 1 - gone.len());
    let mut k_out = Vec::with_capacity(q_out.capacity());
    for (i, (q, k)) in q_in.iter().zip(&k_in).enumerate() {
        if i == gpos {
            q_out.push(new_q);
            k_out.push(Q8Kind::Same);
        }
        if gone.contains(q) {
            continue;
        }
        q_out.push(*q);
        k_out.push(*k);
    }
    Ok((q_out, k_out))
}

/// C-169 §65 (session 360): one `-wqa` pair whose bias column sum is folded into its `q8_wmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CswPair {
    /// Index in [`DyxArea::pairs`].
    pub pair: usize,
    /// List index of the bias `colsum_part` that leaves the list.
    pub part: usize,
    /// Its partial area (from [`CstArea`]): where `q8_wmax_cs` writes the sums.
    pub p0: u64,
    /// The pair's H table ([`WTable::encode_h`]) in VRAM.
    pub table: u64,
    /// Blocks of `q8_wmax_cs` and `q8_wscale_h`.
    pub blocks: [u32; 2],
}

/// C-169 §65: the VRAM and the bookkeeping of [`finish_csw`] — the pairs' H tables (written once, before the first
/// step), the partial maxima of one pair on H-row tiles (rewritten pair after pair), H = `colsum_part`'s chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CswArea {
    /// The tables at `base` (256-byte aligned, 128 bytes per pair), then the partial maxima at `part`.
    pub base: u64,
    pub part: u64,
    /// Bytes from `base`.
    pub bytes: u64,
    pub h: u32,
    pub pairs: Vec<CswPair>,
    /// The tables, in [`CswArea::pairs`] order, to write at `base`.
    pub table_bytes: Vec<u8>,
    /// Length of the list it was made for.
    pub list_len: usize,
}

impl Plan {
    /// C-169 §65: matches every pair of `dyx` with the bias `colsum_part` of `list` that sums its dY — the one whose
    /// `dy` is the pair's dY, with rows = t, c = n, chunk = H = [`crate::colsum_part::default_chunk`]`(t)`, sitting
    /// exactly 2 positions after the pair's dX product (dX, dW, the sum: nothing else runs between the pair's
    /// `q8_wmax` and the sum's old place, and dW writes into the gradient) — and lays out at `base` the H tables and
    /// the partial maxima. Every pair must find its sum and every sum at most one pair; `cst` must be this list's
    /// ([`cst_area`]: each sum has its own partial area, read only by `colsum_tab` at the end). `avoid`: the regions
    /// (start, bytes) the area must not touch.
    pub fn csw_area(
        &self,
        list: &[MixedLaunch],
        dyx: &DyxArea,
        cst: &CstArea,
        base: u64,
        avoid: &[(u64, u64)],
    ) -> GpuResult<CswArea> {
        use crate::colsum::Mode;
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8-csw: baza zonei lipsa sau nealiniata"));
        }
        if !self.dyx_is_mine(dyx) || cst.list_len != list.len() {
            return Err(bad(
                "q8-csw: zona perechilor sau a sumelor nu e a acestei liste",
            ));
        }
        let t = self
            .jobs
            .get(dyx.pairs.first().ok_or(bad("q8-csw: nicio pereche"))?.dx)
            .ok_or(bad("q8-csw: pereche in afara listei"))?
            .t;
        let h = crate::colsum_part::default_chunk(t);
        if h < 8 || !h.is_multiple_of(8) {
            return Err(bad("q8-csw: bucata sumelor nu e multiplu de 8"));
        }
        let mut pairs = Vec::with_capacity(dyx.pairs.len());
        let mut table_bytes = Vec::with_capacity(128 * dyx.pairs.len());
        let mut part_b = 0u64;
        for (i, p) in dyx.pairs.iter().enumerate() {
            let f = self
                .jobs
                .get(p.dx)
                .ok_or(bad("q8-csw: pereche in afara listei"))?;
            if f.t != t {
                return Err(bad("q8-csw: perechi cu alt numar de randuri"));
            }
            let at = f.index + 2;
            let s = cst
                .sums
                .iter()
                .find(|s| s.part == at)
                .ok_or(bad("q8-csw: dupa dX si dW nu vine suma perechii"))?;
            let a = cst_part_args(list.get(at).ok_or(bad("q8-csw: index in afara listei"))?)
                .ok_or(bad("q8-csw: dupa dX si dW nu vine un colsum_part"))?;
            if a.mode != Mode::Bias
                || s.p1 != 0
                || a.dy != f.dy
                || a.rows != t
                || a.c != f.n
                || a.chunk != h
                || self.jobs.get(p.dw).map(|w| w.index) != Some(f.index + 1)
            {
                return Err(bad("q8-csw: suma nu e cea a dY-ului perechii"));
            }
            let tab = self
                .dyx_table(p.dx, p.dw, dyx.qc, dyx.sc, dyx.dump_q, dyx.dump_s)
                .ok_or(bad("q8-csw: pereche fara tabel"))?;
            let blocks = tab.blocks_h(h).ok_or(bad("q8-csw: pereche refuzata"))?;
            table_bytes.extend(tab.encode_h(h).ok_or(bad("q8-csw: tabelul refuzat"))?);
            part_b = part_b.max(tab.part_bytes_h(h));
            pairs.push(CswPair {
                pair: i,
                part: at,
                p0: s.p0,
                table: base + 128 * i as u64,
                blocks,
            });
        }
        let part = up(base + table_bytes.len() as u64, 256);
        let bytes = up(part + part_b, 256) + 256 - base;
        if avoid
            .iter()
            .chain([(dyx.base, dyx.bytes), (cst.base, cst.bytes)].iter())
            .any(|(a, n)| *n != 0 && overlaps(base, bytes, *a, *n))
        {
            return Err(bad("q8-csw: zona se suprapune peste alta zona"));
        }
        Ok(CswArea {
            base,
            part,
            bytes,
            h,
            pairs,
            table_bytes,
            list_len: list.len(),
        })
    }
}

/// C-169 §65: applied to what [`finish_cst`] returned over [`finish_wq_dyx`] (`out`: QMD addresses and kinds) for the
/// same `list` / `qmds` / `n_in`: the `q8_wmax` and `q8_wscale` of every pair of `area` are rewritten in place onto
/// `q8_wmax_cs` (with the pair's H table and its sum's partial area as `p0`) and `q8_wscale_h` (their cbufs must still
/// be the ones [`Plan::job_launches_dyx`] made), and the pairs' bias `colsum_part` launches leave the list. `progs`:
/// where `q8_wmax_cs` / `q8_wscale_h` are (256-byte aligned). The tables must already be at `area.base` (written once).
/// Everything is checked before the zone is touched; on refusal the zone is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn finish_csw(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    plan: &Plan,
    dyx: &DyxArea,
    cst: &CstArea,
    area: &CswArea,
    progs: [u64; 2],
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::q8_step::{WCsArgs, WMAX_CS, WSCALE_H, WScaleHArgs};
    let (q_in, k_in) = out;
    if progs.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) {
        return Err(bad("q8-csw: q8_wmax_cs / q8_wscale_h lipsa sau nealiniat"));
    }
    if q_in.len() != k_in.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-csw: listele de alta lungime"));
    }
    if area.list_len != list.len()
        || plan.csw_area(list, dyx, cst, area.base, &[]).as_ref() != Ok(area)
    {
        return Err(bad("q8-csw: zona nu e a acestei liste"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-csw: unitati necunoscute"))?;
    // The pairs' q8_wmax / q8_wscale QMDs, in pair order (the roundings of the pairs, after the weight copies).
    let at = |name: &str| -> Vec<u64> {
        q_in.iter()
            .zip(&k_in)
            .filter(|(_, k)| matches!(k, Q8Kind::Round { prog } if *prog == name))
            .map(|(q, _)| *q)
            .collect()
    };
    let (wm, ws) = (at(WMAX.name), at(WSCALE.name));
    if wm.len() != dyx.pairs.len() || ws.len() != dyx.pairs.len() {
        return Err(bad(
            "q8-csw: lansarile perechilor nu sunt cele din lista trimisa",
        ));
    }
    let off_of = |va: u64| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-csw: un QMD in afara zonei"))
    };
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    for cp in &area.pairs {
        let p = &dyx.pairs[cp.pair];
        // today's cbufs, as job_launches_dyx wrote them
        let old = |blocks: u32| WArgs {
            tab: p.table,
            part: dyx.part,
            count: 2,
            blocks,
        };
        let new_wm = small(
            &WMAX_CS,
            WCsArgs {
                tab: cp.table,
                part: area.part,
                count: 2,
                blocks: cp.blocks[0],
                p0: cp.p0,
                h: area.h,
            }
            .cbuf(),
            [cp.blocks[0], 1, 1],
        )
        .ok_or(bad("q8-csw: q8_wmax_cs refuzat"))?;
        let new_ws = small(
            &WSCALE_H,
            WScaleHArgs {
                tab: cp.table,
                part: area.part,
                count: 2,
                blocks: cp.blocks[1],
                h: area.h,
            }
            .cbuf(),
            [cp.blocks[1], 1, 1],
        )
        .ok_or(bad("q8-csw: q8_wscale_h refuzat"))?;
        for (qva, was, l, prog) in [
            (wm[cp.pair], old(p.blocks[0]), new_wm, progs[0]),
            (ws[cp.pair], old(p.blocks[1]), new_ws, progs[1]),
        ] {
            let off = off_of(qva)?;
            let want = was
                .cbuf()
                .ok_or(bad("q8-csw: argumentele de azi refuzate"))?;
            if zone[off - c..off] != want[..] {
                return Err(bad("q8-csw: cbuf-ul perechii nu e cel din lista"));
            }
            let qb = qmd_of(&l, prog, qva - c as u64, units100)?;
            writes.push((off - c, l.cbuf.to_vec()));
            writes.push((off, qb.to_vec()));
        }
    }
    let gone: Vec<u64> = area.pairs.iter().map(|p| qmds[n_in + p.part]).collect();
    for g in &gone {
        if q_in.iter().filter(|q| *q == g).count() != 1 {
            return Err(bad("q8-csw: un colsum_part lipseste din lista trimisa"));
        }
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    let mut q_out = Vec::with_capacity(q_in.len() - gone.len());
    let mut k_out = Vec::with_capacity(q_out.capacity());
    for (q, k) in q_in.iter().zip(&k_in) {
        if gone.contains(q) {
            continue;
        }
        q_out.push(*q);
        k_out.push(match k {
            Q8Kind::Round { prog } if *prog == WMAX.name && wm.contains(q) => {
                Q8Kind::Round { prog: WMAX_CS.name }
            }
            Q8Kind::Round { prog } if *prog == WSCALE.name && ws.contains(q) => Q8Kind::Round {
                prog: WSCALE_H.name,
            },
            other => *other,
        });
    }
    Ok((q_out, k_out))
}

/// C-169 §72 (U) (session 367): applied to what the `--pas-q8-wqa` chain returned (`out`: QMD addresses and kinds,
/// after [`finish_wq_dyx`] and any of [`finish_cst`] / [`finish_csw`] / [`finish_lns`]): every `q8_wscale` launch (the
/// weights' and the pairs', [`Q8Kind::Weight`] or [`Q8Kind::Round`]) is rewritten in place onto `q8_wscale_u` — the same
/// cbuf (same table, partials, grid), the QMD with `q8_wscale_u`'s address and registers. `progs` = [where `q8_wscale`
/// is, where `q8_wscale_u` is] (256-byte aligned): each QMD must be exactly the `q8_wscale` QMD of its cbuf (nothing
/// else is rewritten). The list, its order and its length do not change (the profile follows through the kinds). Under
/// `-csw` the pairs run `q8_wscale_h` and only the weights' launch moves. Everything is checked before the zone is
/// touched; on refusal the zone is unchanged.
pub fn finish_wsu(
    zone: &mut [u8],
    zone_va: u64,
    out: (Vec<u64>, Vec<Q8Kind>),
    progs: [u64; 2],
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::q8_step::WSCALE_U;
    let (q_in, k_in) = out;
    if progs.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) {
        return Err(bad("q8-wsu: q8_wscale / q8_wscale_u lipsa sau nealiniat"));
    }
    if q_in.len() != k_in.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-wsu: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-wsu: unitati necunoscute"))?;
    let is_ws = |k: &Q8Kind| matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == WSCALE.name);
    let mut writes: Vec<(usize, [u8; nvidia_rm570::QMD_SIZE])> = Vec::new();
    for (q, _) in q_in.iter().zip(&k_in).filter(|(_, k)| is_ws(k)) {
        let off = q
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-wsu: un QMD in afara zonei"))?;
        let cb = &zone[off - c..off];
        let a = WArgs {
            tab: cst_u64(cb, 0x700),
            part: cst_u64(cb, 0x708),
            count: cst_u32(cb, 0x710),
            blocks: cst_u32(cb, 0x714),
        };
        let want = a.cbuf().ok_or(bad("q8-wsu: cbuf-ul q8_wscale refuzat"))?;
        if cb != &want[..] {
            return Err(bad("q8-wsu: cbuf-ul nu e cel al unui q8_wscale"));
        }
        let was = small(&WSCALE, Some(want), a.grid()).ok_or(bad("q8-wsu: q8_wscale"))?;
        if zone[off..off + n] != qmd_of(&was, progs[0], *q - c as u64, units100)?[..] {
            return Err(bad("q8-wsu: QMD-ul nu e cel al lui q8_wscale"));
        }
        let l = small(&WSCALE_U, Some(want), a.grid()).ok_or(bad("q8-wsu: q8_wscale_u"))?;
        writes.push((off, qmd_of(&l, progs[1], *q - c as u64, units100)?));
    }
    if writes.is_empty() {
        return Err(bad("q8-wsu: niciun q8_wscale in lista trimisa"));
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    let k_out = k_in
        .into_iter()
        .map(|k| match k {
            Q8Kind::Weight { prog } if prog == WSCALE.name => Q8Kind::Weight {
                prog: WSCALE_U.name,
            },
            Q8Kind::Round { prog } if prog == WSCALE.name => Q8Kind::Round {
                prog: WSCALE_U.name,
            },
            other => other,
        })
        .collect();
    Ok((q_in, k_out))
}

/// C-169 §72 (F) (session 368): where the strip counters of [`p8::WMAX_SC`] live — one counter region per distinct
/// table layout (the weights' table; the pairs' 2-entry tables, shared between pairs of the same shapes: the launches
/// of the step run one after the other and each leaves its counters 0 again, as the pairs already share their partial
/// maxima). The driver writes [`WsfArea::counter_bytes`] at `base` **every time it makes the plan** (and after a step
/// that stopped half-way): a counter left ≠ 0 gives other scales (T393d).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsfArea {
    pub base: u64,
    /// Bytes from `base` (256-byte multiple).
    pub bytes: u64,
    /// (table address, its entry count, where its counters are): every table [`finish_wsf`] may meet.
    pub tables: Vec<(u64, u32, u64)>,
    /// The headers and the zeroed counters of every region, to write at `base`.
    pub counter_bytes: Vec<u8>,
}

impl Plan {
    /// C-169 §72 (F): the counter area of [`finish_wsf`] from `base` (256-byte aligned, non-zero) for the weights'
    /// table of `wq` and, when given, the pairs' tables of `dyx` (both must be this plan's). Regions with the same
    /// bytes (same shapes) are shared; each region starts 256-byte aligned. `avoid`: the regions (start, bytes) the
    /// area must not touch (it is also refused over this plan's 8-bit area, weights, gradient and product buffers).
    pub fn wsf_area(
        &self,
        base: u64,
        weights: (u64, u64),
        grads: (u64, u64),
        wq: &WqArea,
        dyx: Option<&DyxArea>,
        avoid: &[(u64, u64)],
    ) -> GpuResult<WsfArea> {
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8-wsf: baza zonei contoarelor lipsa sau nealiniata"));
        }
        let wt = self.wq_table();
        if wt.encode().as_deref() != Some(&wq.table_bytes[..])
            || wq.count as usize != wt.entries.len()
        {
            return Err(bad("q8-wsf: zona greutatilor nu e a acestui plan"));
        }
        let mut tabs: Vec<(u64, WTable)> = alloc::vec![(wq.table, wt)];
        if let Some(d) = dyx {
            if !self.dyx_is_mine(d) {
                return Err(bad("q8-wsf: zona perechilor nu e a acestui plan"));
            }
            for p in &d.pairs {
                let t = self
                    .dyx_table(p.dx, p.dw, d.qc, d.sc, d.dump_q, d.dump_s)
                    .ok_or(bad("q8-wsf: pereche fara tabel"))?;
                tabs.push((p.table, t));
            }
        }
        let mut regions: Vec<(Vec<u8>, u64)> = Vec::new();
        let mut tables = Vec::with_capacity(tabs.len());
        let mut end = 0u64;
        for (va, t) in &tabs {
            let enc = t
                .encode_sc_counters()
                .ok_or(bad("q8-wsf: o matrice refuzata de q8_wmax_sc"))?;
            let off = match regions.iter().find(|r| r.0 == enc) {
                Some(r) => r.1,
                None => {
                    let o = end;
                    end = up(o + enc.len() as u64, 256);
                    regions.push((enc, o));
                    o
                }
            };
            tables.push((*va, t.entries.len() as u32, base + off));
        }
        let bytes = end;
        if self.touches(base, bytes, weights, grads)
            || avoid.iter().any(|&(a, l)| overlaps(base, bytes, a, l))
        {
            return Err(bad(
                "q8-wsf: zona contoarelor peste alta zona / un buffer al pasului",
            ));
        }
        let mut counter_bytes = alloc::vec![0u8; bytes as usize];
        for (enc, o) in &regions {
            counter_bytes[*o as usize..*o as usize + enc.len()].copy_from_slice(enc);
        }
        Ok(WsfArea {
            base,
            bytes,
            tables,
            counter_bytes,
        })
    }
}

/// C-169 §72 (F) (session 368): applied to what the `--pas-q8-wqa` chain returned (`out`, after [`finish_wq_dyx`] and
/// any of [`finish_cst`] / [`finish_csw`] / [`finish_lns`] / [`finish_pp`]; **not** together with [`finish_wsu`]):
/// every `q8_wmax` immediately followed by the `q8_wscale` of the same table and partials is rewritten in place onto
/// `q8_wmax_sc` — its cbuf becomes [`p8::WScArgs`] (the same table, partials, count, grid + the counters of its table
/// from `area`), its QMD gets `q8_wmax_sc`'s address and registers — and that `q8_wscale` leaves the list (its QMD
/// stays in the zone, unsent). `progs` = [where `q8_wmax` is, where `q8_wscale` is, where `q8_wmax_sc` is] (256-byte
/// aligned): each QMD must be exactly the one of its cbuf (nothing else is rewritten). Under `-csw` the pairs run
/// `q8_wmax_cs` + `q8_wscale_h` and only the weights' pair of launches moves. Everything is checked before the zone
/// is touched; on refusal the zone is unchanged.
pub fn finish_wsf(
    zone: &mut [u8],
    zone_va: u64,
    out: (Vec<u64>, Vec<Q8Kind>),
    area: &WsfArea,
    progs: [u64; 3],
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::q8_step::{WMAX_SC, WScArgs};
    let (q_in, k_in) = out;
    if progs.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) {
        return Err(bad(
            "q8-wsf: q8_wmax / q8_wscale / q8_wmax_sc lipsa sau nealiniat",
        ));
    }
    if q_in.len() != k_in.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-wsf: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-wsf: unitati necunoscute"))?;
    let name_of = |k: &Q8Kind| match k {
        Q8Kind::Weight { prog } | Q8Kind::Round { prog } => Some(*prog),
        _ => None,
    };
    let off_of = |q: u64| -> GpuResult<usize> {
        q.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-wsf: un QMD in afara zonei"))
    };
    let args_at = |off: usize| WArgs {
        tab: cst_u64(&zone[off - c..off], 0x700),
        part: cst_u64(&zone[off - c..off], 0x708),
        count: cst_u32(&zone[off - c..off], 0x710),
        blocks: cst_u32(&zone[off - c..off], 0x714),
    };
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut gone = alloc::vec![false; q_in.len()];
    let mut moved = alloc::vec![false; q_in.len()];
    for i in 0..q_in.len() {
        if name_of(&k_in[i]) != Some(WMAX.name) {
            continue;
        }
        let same_kind = |k: &Q8Kind| {
            matches!(
                (&k_in[i], k),
                (Q8Kind::Weight { .. }, Q8Kind::Weight { .. })
                    | (Q8Kind::Round { .. }, Q8Kind::Round { .. })
            )
        };
        let j = i + 1;
        if j >= q_in.len() || name_of(&k_in[j]) != Some(WSCALE.name) || !same_kind(&k_in[j]) {
            return Err(bad("q8-wsf: dupa q8_wmax nu vine q8_wscale-ul lui"));
        }
        let (oi, oj) = (off_of(q_in[i])?, off_of(q_in[j])?);
        let (a, b) = (args_at(oi), args_at(oj));
        for (o, x, prog, pva, q) in [
            (oi, a, &WMAX, progs[0], q_in[i]),
            (oj, b, &WSCALE, progs[1], q_in[j]),
        ] {
            let want = x.cbuf().ok_or(bad("q8-wsf: argumentele refuzate"))?;
            if zone[o - c..o] != want[..] {
                return Err(bad("q8-wsf: cbuf-ul nu e cel al lui q8_wmax / q8_wscale"));
            }
            let was = small(prog, Some(want), x.grid()).ok_or(bad("q8-wsf: program refuzat"))?;
            if zone[o..o + n] != qmd_of(&was, pva, q - c as u64, units100)?[..] {
                return Err(bad("q8-wsf: QMD-ul nu e cel al lui q8_wmax / q8_wscale"));
            }
        }
        if (b.tab, b.part, b.count) != (a.tab, a.part, a.count) {
            return Err(bad("q8-wsf: q8_wscale-ul de dupa citeste alt tabel"));
        }
        let cnt = area
            .tables
            .iter()
            .find(|t| t.0 == a.tab && t.1 == a.count)
            .map(|t| t.2)
            .ok_or(bad("q8-wsf: tabel fara contoare in zona"))?;
        let s = WScArgs {
            tab: a.tab,
            part: a.part,
            count: a.count,
            blocks: a.blocks,
            cnt,
        };
        let cb = s
            .cbuf()
            .ok_or(bad("q8-wsf: argumentele q8_wmax_sc refuzate"))?;
        let l = small(&WMAX_SC, Some(cb), s.grid()).ok_or(bad("q8-wsf: q8_wmax_sc refuzat"))?;
        writes.push((oi - c, cb.to_vec()));
        writes.push((
            oi,
            qmd_of(&l, progs[2], q_in[i] - c as u64, units100)?.to_vec(),
        ));
        moved[i] = true;
        gone[j] = true;
    }
    if writes.is_empty() {
        return Err(bad("q8-wsf: niciun q8_wmax + q8_wscale in lista trimisa"));
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    let mut q_out = Vec::with_capacity(q_in.len());
    let mut k_out = Vec::with_capacity(q_in.len());
    for (i, (q, k)) in q_in.into_iter().zip(k_in).enumerate() {
        if gone[i] {
            continue;
        }
        q_out.push(q);
        k_out.push(match k {
            Q8Kind::Weight { .. } if moved[i] => Q8Kind::Weight { prog: WMAX_SC.name },
            Q8Kind::Round { .. } if moved[i] => Q8Kind::Round { prog: WMAX_SC.name },
            other => other,
        });
    }
    Ok((q_out, k_out))
}

/// C-169 §67 (session 361): one LayerNorm backward whose column sums are made by the backward block itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LnsPair {
    /// List index of the `ln_back_res` launch (its QMD and cbuf are rewritten in place for `ln_back_res_cs`).
    pub back: usize,
    /// List index of the LayerNorm `colsum_part` right after it (it leaves the list).
    pub part: usize,
    /// The new launch's arguments (p0 / p1 = the sum's partial areas from [`CstArea`]).
    pub args: crate::ln_back_res_cs::Args,
}

/// C-169 §67: what [`finish_lns`] rewrites — every `ln_back_res` of the list followed right away by the LayerNorm
/// `colsum_part` of the same x / dy / μ / rstd (T386a: 24 at #513; the final LayerNorm, on `ln_back`, stays).
#[derive(Clone, Debug, PartialEq)]
pub struct LnsArea {
    pub pairs: Vec<LnsPair>,
    /// Length of the list it was made for.
    pub list_len: usize,
}

/// The `ln_back_res` arguments of a launch of the list (`None`: another program, or a cbuf that is not exactly what
/// `ln_back_res::Args::cbuf` writes).
fn lns_res_args(l: &MixedLaunch) -> Option<crate::ln_back_res::Args> {
    use crate::train_step::Prog;
    let MixedLaunch::Std(x) = l else { return None };
    if x.prog != Prog::LnBackRes {
        return None;
    }
    let cb = &x.cbuf;
    let a = crate::ln_back_res::Args {
        x: cst_u64(cb, 0x28),
        dy: cst_u64(cb, 0x30),
        gamma: cst_u64(cb, 0x38),
        mean: cst_u64(cb, 0x40),
        rstd: cst_u64(cb, 0x48),
        dx: cst_u64(cb, 0x50),
        dres: cst_u64(cb, 0x58),
        rows: x.grid[0],
        c: cst_u32(cb, 0x60),
    };
    let re = a.cbuf()?;
    let n = re.len();
    (x.grid == a.grid() && cb[..n] == re[..] && cb[n..].iter().all(|b| *b == 0)).then_some(a)
}

/// C-169 §67: finds in `list` every `ln_back_res` whose next launch is the LayerNorm `colsum_part` of the same x, dy,
/// μ, rstd, rows and c (c ≤ 768), and gives each the partial areas `cst` assigned to that sum. `cst` must be this
/// list's ([`cst_area`]): the partials are read only by `colsum_tab` at the end of the step.
pub fn lns_area(list: &[MixedLaunch], cst: &CstArea) -> GpuResult<LnsArea> {
    use crate::colsum::Mode;
    if cst.list_len != list.len() {
        return Err(bad("q8-lns: zona sumelor nu e a acestei liste"));
    }
    let mut pairs = Vec::new();
    for s in &cst.sums {
        if s.p1 == 0 || s.part == 0 {
            continue;
        }
        let Some(r) = lns_res_args(&list[s.part - 1]) else {
            continue; // the final LayerNorm (ln_back) keeps its colsum_part
        };
        let a = cst_part_args(&list[s.part]).ok_or(bad("q8-lns: suma schimbata"))?;
        if a.mode != Mode::LayerNorm
            || (a.dy, a.x, a.mean, a.rstd, a.rows, a.c) != (r.dy, r.x, r.mean, r.rstd, r.rows, r.c)
        {
            return Err(bad("q8-lns: dupa ln_back_res vine suma altui LayerNorm"));
        }
        let args = crate::ln_back_res_cs::Args {
            res: r,
            p0: s.p0,
            p1: s.p1,
            chunk: a.chunk,
        };
        if args.cbuf().is_none() || args.groups() != a.groups() {
            return Err(bad("q8-lns: ln_back_res_cs refuzat"));
        }
        pairs.push(LnsPair {
            back: s.part - 1,
            part: s.part,
            args,
        });
    }
    if pairs.is_empty() {
        return Err(bad("q8-lns: niciun ln_back_res urmat de suma lui"));
    }
    Ok(LnsArea {
        pairs,
        list_len: list.len(),
    })
}

/// C-169 §67: applied to what [`finish_cst`] (or [`finish_csw`] after it) returned (`out`: QMD addresses and kinds)
/// for the same `list` / `qmds` / `n_in`: every `ln_back_res` of `area` gets its cbuf (0x100, right before its QMD)
/// and its QMD rewritten in place for `ln_back_res_cs` (the cbuf must still be the one the list packed), and the
/// LayerNorm `colsum_part` after it leaves the list. `prog_va`: where `ln_back_res_cs`'s code is (256-byte aligned).
/// Profile: [`crate::train_profile::StepProfile::with_lns`]. Everything is checked before the zone is touched; on
/// refusal the zone is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn finish_lns(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    cst: &CstArea,
    area: &LnsArea,
    prog_va: u64,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::ln_back_res_cs as lcs;
    let (q_in, k_in) = out;
    if prog_va == 0 || !prog_va.is_multiple_of(256) {
        return Err(bad("q8-lns: ln_back_res_cs lipsa sau nealiniat"));
    }
    if q_in.len() != k_in.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-lns: listele de alta lungime"));
    }
    if area.list_len != list.len() || lns_area(list, cst).as_ref() != Ok(area) {
        return Err(bad("q8-lns: zona nu e a acestei liste"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let cbs = 0x100usize;
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    for p in &area.pairs {
        let MixedLaunch::Std(x) = &list[p.back] else {
            return Err(bad("q8-lns: ln_back_res disparut"));
        };
        let qva = qmds[n_in + p.back];
        if q_in.iter().filter(|q| **q == qva).count() != 1 {
            return Err(bad("q8-lns: ln_back_res lipseste din lista trimisa"));
        }
        let off = qva
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= cbs && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-lns: un QMD in afara zonei"))?;
        if zone[off - cbs..off] != x.cbuf[..] {
            return Err(bad("q8-lns: cbuf-ul lui ln_back_res nu e cel din lista"));
        }
        let re = p.args.cbuf().ok_or(bad("q8-lns: ln_back_res_cs refuzat"))?;
        let mut cb = [0u8; 0x100];
        cb[..re.len()].copy_from_slice(&re);
        let qb = ComputeQmd {
            program_va: prog_va,
            registers: lcs::REGISTERS,
            cbuf0_va: qva - cbs as u64,
            cbuf0_size: cbs as u32,
            grid: p.args.grid(),
            block: lcs::BLOCK,
            release: None,
        }
        .to_bytes_with_sm_config(&lcs::SHARED, 64 << 10)?;
        let qb = with_step(qb, [17; 3])?;
        writes.push((off - cbs, cb.to_vec()));
        writes.push((off, qb.to_vec()));
    }
    let gone: Vec<u64> = area.pairs.iter().map(|p| qmds[n_in + p.part]).collect();
    for g in &gone {
        if q_in.iter().filter(|q| *q == g).count() != 1 {
            return Err(bad("q8-lns: un colsum_part lipseste din lista trimisa"));
        }
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    let mut q_out = Vec::with_capacity(q_in.len() - gone.len());
    let mut k_out = Vec::with_capacity(q_out.capacity());
    for (q, k) in q_in.iter().zip(&k_in) {
        if gone.contains(q) {
            continue;
        }
        q_out.push(*q);
        k_out.push(*k);
    }
    Ok((q_out, k_out))
}

/// C-169 §70 (session 365, `docs/C-169_PAS_8BITI_PLAN.md` §70–§71): applied to what any `finish*` of this module
/// returned (`out`: QMD addresses and kinds), as the LAST rewrite: every product still on the plain
/// `mm_s8_v9n_nt_rs` (no tail: at #513 the 96 = 12 layers × (qkv forward + 3 dX + 4 dW)) moves to the persistent
/// [`crate::mm_s8_v9::V9N_NT_RS_PP`] — in its QMD only the program address (`rs_va` → `pp_va`), the register count
/// and the grid (`[min(tiles, 144), 1, 1]`) change; in its cbuf only the two words `tiles_x` / `tiles` at 0x740 /
/// 0x744 (0 before). The QMD must still be the one [`finish`] built (program at `rs_va`, `_rs`'s registers and exact
/// grid, a cbuf of 0x800 inside `zone` that is exactly [`crate::mm_s8_v9::cbuf_rs`] of the arguments it holds).
/// A product with more than 6 × 144 tiles stays on `_rs` (none at lot ≤ 6). The list of QMDs and its order do not change; the kinds of those products become
/// `Product { prog: "mm_s8_v9n_nt_rs_pp" }`, so [`crate::train_profile::StepProfile::with_q8`] names them. Everything
/// is checked before the zone is touched; on refusal the zone is unchanged. SIMULARE / CALCUL only (T391).
pub fn finish_pp(
    zone: &mut [u8],
    zone_va: u64,
    out: (Vec<u64>, Vec<Q8Kind>),
    rs_va: u64,
    pp_va: u64,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let pp = s9::V9N_NT_RS_PP;
    let (qs, mut kinds) = out;
    if qs.len() != kinds.len() {
        return Err(bad("q8-pp: listele de alta lungime"));
    }
    let aligned = |va: u64| va != 0 && va.is_multiple_of(256);
    if !aligned(rs_va) || !aligned(pp_va) || rs_va == pp_va || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-pp: programele lipsa sau nealiniate"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let inside = |va: u64, len: usize| {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| o.checked_add(len).is_some_and(|e| e <= zone.len()))
    };
    let u64_at =
        |cb: &[u8], at: usize| u64::from_le_bytes(cb[at..at + 8].try_into().unwrap_or([0; 8]));
    let u32_at =
        |cb: &[u8], at: usize| u32::from_le_bytes(cb[at..at + 4].try_into().unwrap_or([0; 4]));
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut done = 0usize;
    for (i, (qva, k)) in qs.iter().zip(kinds.iter()).enumerate() {
        if *k
            != (Q8Kind::Product {
                prog: V9N_NT_RS.name,
            })
        {
            continue;
        }
        if qs[..i].contains(qva) {
            return Err(bad("q8-pp: acelasi QMD de doua ori in lista"));
        }
        let off = inside(*qva, n).ok_or(bad("q8-pp: un QMD in afara zonei"))?;
        let mut w = words(zone, off);
        let prog = u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
            | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32);
        let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
            | (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32);
        let csize = q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) << 4;
        if prog != rs_va
            || q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&w) != V9N_NT_RS.registers
            || csize as usize != s9::CBUF_BYTES
        {
            return Err(bad("q8-pp: QMD-ul nu e al lui mm_s8_v9n_nt_rs"));
        }
        let coff = inside(cva, s9::CBUF_BYTES).ok_or(bad("q8-pp: cbuf in afara zonei"))?;
        let cb = &zone[coff..coff + s9::CBUF_BYTES];
        let base = tc::PUSH_BASE;
        let rs = RsArgs {
            mm: tc::Args {
                a: u64_at(cb, base),
                b: u64_at(cb, base + 0x08),
                c: u64_at(cb, base + 0x10),
                bias: u64_at(cb, base + 0x18),
                m: u32_at(cb, base + 0x20),
                n: u32_at(cb, base + 0x24),
                k: u32_at(cb, base + 0x28),
                flags: u32_at(cb, base + 0x2c),
            },
            sa: u64_at(cb, s9::SA_AT),
            sb: u64_at(cb, s9::SB_AT),
        };
        let old = s9::cbuf_rs(&V9N_NT_RS, &rs).ok_or(bad("q8-pp: produs refuzat de _rs"))?;
        if s9::tiles_pp(&rs).is_none() {
            continue; // more than 6 × 144 tiles: stays on _rs
        }
        if cb != &old[..] {
            return Err(bad("q8-pp: cbuf-ul nu e exact al lui _rs"));
        }
        let grid = [
            q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH.get(&w),
            q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT.get(&w),
            q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH.get(&w),
        ];
        if grid != V9N_NT_RS.grid(&rs.mm) {
            return Err(bad("q8-pp: grila nu e a lui _rs"));
        }
        let new_cb = s9::cbuf_rs_pp(&rs).ok_or(bad("q8-pp: produs refuzat de _pp"))?;
        let g = s9::grid_pp(&rs).ok_or(bad("q8-pp: produs refuzat de _pp"))?;
        let set = |w: &mut [u32; nvidia_rm570::QMD_SIZE / 4], f: nvidia_rm570::QmdField, v: u32| {
            f.set(w, v).map_err(GpuError::InvalidArgument)
        };
        set(
            &mut w,
            q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
            pp_va as u32,
        )?;
        set(
            &mut w,
            q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER,
            (pp_va >> 32) as u32,
        )?;
        set(&mut w, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V, pp.registers)?;
        set(&mut w, q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH, g[0])?;
        set(&mut w, q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT, g[1])?;
        set(&mut w, q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH, g[2])?;
        let qb: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        writes.push((coff, new_cb.to_vec()));
        writes.push((off, qb));
        done += 1;
    }
    if done == 0 {
        return Err(bad("q8-pp: niciun produs pe mm_s8_v9n_nt_rs"));
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    for k in kinds.iter_mut() {
        if *k
            == (Q8Kind::Product {
                prog: V9N_NT_RS.name,
            })
        {
            *k = Q8Kind::Product { prog: pp.name };
        }
    }
    Ok((qs, kinds))
}

/// C-169 §75 (session 370): the row programs with ONE WARP PER ROW, as the LAST rewrite of the step [`finish`] (and any
/// rewrite after it) returned (`out`: QMD addresses and kinds). `progs` = the addresses of `ln_fwd_q8`,
/// `ln_fwd_q8_w`, `q8_rows`, `q8_rows_w`. Every [`Q8Kind::LnQ8`] whose rows take c % 128 == 0
/// ([`lf::Q8Args::fits_w`]) moves to [`lf::LN_FWD_Q8_W`], every [`Q8Kind::Round`] on `q8_rows` with cols ≤ 3 072
/// ([`RowsArgs::fits_w`]) to [`p8::ROWS_W`]: in their QMD only the program address, the register count, the block
/// (32 × 1 × 1) and the shared-memory fields change — the grid (one block per row), the cbuf and the list do not. The
/// QMD must still be exactly the one [`finish`] built (program at the old address, a cbuf inside `zone` that is
/// exactly the old program's for the arguments it holds). The kinds become [`Q8Kind::LnQ8W`] /
/// `Round { prog: "q8_rows_w" }`, so [`crate::train_profile::StepProfile::with_q8`] names them. Everything is checked
/// before the zone is touched; on refusal the zone is unchanged. SIMULARE / CALCUL only (T397).
pub fn finish_rows_w(
    zone: &mut [u8],
    zone_va: u64,
    out: (Vec<u64>, Vec<Q8Kind>),
    progs: [u64; 4],
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let (qs, mut kinds) = out;
    if qs.len() != kinds.len() {
        return Err(bad("q8-rw: listele de alta lungime"));
    }
    if progs.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-rw: programele lipsa sau nealiniate"));
    }
    let [ln_va, lnw_va, rows_va, rowsw_va] = progs;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-rw: unitati necunoscute"))?;
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let inside = |va: u64, len: usize| {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| o.checked_add(len).is_some_and(|e| e <= zone.len()))
    };
    let is_rows = |k: &Q8Kind| *k == (Q8Kind::Round { prog: ROWS.name });
    let mut writes: Vec<(usize, [u8; nvidia_rm570::QMD_SIZE])> = Vec::new();
    let mut moved = Vec::new();
    for (i, (qva, k)) in qs.iter().zip(kinds.iter()).enumerate() {
        if *k != Q8Kind::LnQ8 && !is_rows(k) {
            continue;
        }
        if qs[..i].contains(qva) {
            return Err(bad("q8-rw: acelasi QMD de doua ori in lista"));
        }
        let off = inside(*qva, n).ok_or(bad("q8-rw: un QMD in afara zonei"))?;
        let w = words(zone, off);
        let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
            | (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32);
        let coff = inside(cva, c).ok_or(bad("q8-rw: cbuf in afara zonei"))?;
        let cb = &zone[coff..coff + c];
        let rows = q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH.get(&w);
        let b = tc::PUSH_BASE;
        let (old, new) = if *k == Q8Kind::LnQ8 {
            let a = lf::Q8Args {
                ln: lf::Args {
                    x: cst_u64(cb, b),
                    gamma: cst_u64(cb, b + 0x08),
                    beta: cst_u64(cb, b + 0x10),
                    y: cst_u64(cb, b + 0x18),
                    mean: cst_u64(cb, b + 0x20),
                    rstd: cst_u64(cb, b + 0x28),
                    rows,
                    c: cst_u32(cb, b + 0x40),
                    eps: f32::from_bits(cst_u32(cb, b + 0x48)),
                },
                q: cst_u64(cb, b + 0x30),
                s: cst_u64(cb, b + 0x38),
            };
            let l = ln_launch(&a).ok_or(bad("q8-rw: ln_fwd_q8 refuzat"))?;
            if cb != &l.cbuf[..] {
                return Err(bad("q8-rw: cbuf-ul nu e exact al lui ln_fwd_q8"));
            }
            let old = qmd_of(&l, ln_va, cva, units100)?;
            if !a.fits_w() {
                if zone[off..off + n] != old[..] {
                    return Err(bad("q8-rw: QMD-ul nu e cel al lui ln_fwd_q8"));
                }
                continue; // c % 128 != 0: stays on ln_fwd_q8
            }
            let lw = Launch {
                name: "ln_fwd_q8_w",
                code: lf::LN_FWD_Q8_W,
                sha256: lf::LN_FWD_Q8_W_SHA256,
                registers: lf::Q8W_REGISTERS,
                shared: lf::Q8W_SHARED,
                block: lf::Q8W_BLOCK,
                ..l
            };
            (old, qmd_of(&lw, lnw_va, cva, units100)?)
        } else {
            let a = RowsArgs {
                x: cst_u64(cb, b),
                q: cst_u64(cb, b + 0x08),
                s: cst_u64(cb, b + 0x10),
                rows,
                cols: cst_u32(cb, b + 0x18),
            };
            let want = a.cbuf().ok_or(bad("q8-rw: q8_rows refuzat"))?;
            if cb != &want[..] {
                return Err(bad("q8-rw: cbuf-ul nu e exact al lui q8_rows"));
            }
            let l = small(&ROWS, Some(want), a.grid()).ok_or(bad("q8-rw: q8_rows"))?;
            let old = qmd_of(&l, rows_va, cva, units100)?;
            if !a.fits_w() {
                if zone[off..off + n] != old[..] {
                    return Err(bad("q8-rw: QMD-ul nu e cel al lui q8_rows"));
                }
                continue; // cols > 3 072: stays on q8_rows
            }
            let mut lw = small(&p8::ROWS_W, Some(want), a.grid()).ok_or(bad("q8-rw: q8_rows_w"))?;
            lw.block = p8::BLOCK_W;
            (old, qmd_of(&lw, rowsw_va, cva, units100)?)
        };
        if zone[off..off + n] != old[..] {
            return Err(bad("q8-rw: QMD-ul nu e cel construit de finish"));
        }
        writes.push((off, new));
        moved.push(i);
    }
    if moved.is_empty() {
        return Err(bad("q8-rw: niciun ln_fwd_q8 / q8_rows de mutat"));
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    for i in moved {
        kinds[i] = match kinds[i] {
            Q8Kind::LnQ8 => Q8Kind::LnQ8W,
            _ => Q8Kind::Round {
                prog: p8::ROWS_W.name,
            },
        };
    }
    Ok((qs, kinds))
}

// ---- C-169 §77 P3 (session 374, `docs/C-169_PAS_8BITI_PLAN.md` §77, §80): the producers' partial maxima in the step ---

/// C-169 §77 P3: one `-wqa` pair ([`DyxArea::pairs`]) with an entry whose partial maxima its producer makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmaxPair {
    /// Index in [`DyxArea::pairs`].
    pub pair: usize,
    /// Per entry of the pair's table (0 = dY, 1 = X): the producer's index in [`Plan::jobs`] and where it writes the
    /// partials (`None`: the entry stays on `q8_wmax`).
    pub moved: [Option<(usize, u64)>; 2],
    /// The pair's new table ([`WTable::encode_pm`], 128 B), read by `q8_wmax`, `q8_wscale_g` and `q8_wq`.
    pub table: u64,
    /// Blocks of `q8_wmax` (fewer), `q8_wscale_g`, `q8_wq` for the pair.
    pub blocks: [u32; 3],
}

/// C-169 §77 P3: the VRAM of [`finish_pmax`] — the moved pairs' tables at `base` (written once, before the first step),
/// then `regions` partial areas of `region_bytes` each. Two moved entries share a region when their lives (from the
/// producer's launch to the pair's dX launch, where `q8_wscale_g` reads them) do not overlap: the X of `proj` lives
/// from the forward to the backward (one region per layer), the dY of `fc` only from `proj-dX` to the `fc` pair (one
/// region for all).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PmaxArea {
    pub base: u64,
    /// Bytes from `base`.
    pub bytes: u64,
    pub regions: u32,
    pub region_bytes: u64,
    pub pairs: Vec<PmaxPair>,
    /// The tables, in [`PmaxArea::pairs`] order, to write at `base`.
    pub table_bytes: Vec<u8>,
}

impl Plan {
    /// The arguments of the fused product of job `p` when it may write a pair's partials: a forward or dX product with
    /// a `GeluFwd` / `GeluBack` tail, A = `qa` / `sa` (as [`Plan::job_launches`] / [`Plan::job_launches_dyx`] give it).
    fn producer_args(&self, p: usize) -> Option<TailArgs> {
        let f = self.jobs.get(p)?;
        let w = self.weight(f.layer, f.linear)?;
        let s = &self.scratch;
        let (b, sb) = match f.product {
            Product::Fwd => (w.q_rows, w.s_rows),
            Product::Dx => (w.q_cols, w.s_cols),
            Product::Dw => return None,
        };
        let (tail, mat) = f.tail?;
        tail.program_pm()?;
        Some(TailArgs {
            rs: product_rs(f, s.qa, s.sa, b, sb),
            tail,
            mat,
        })
    }

    /// C-169 §77 (T400a's rule, now in the driver): the producer of the matrix `m` [rows, cols] read by the pair (dX job
    /// `j`, dW job `k`) — the LAST product before `j` that writes `m` (as C or as its tail matrix), nobody writing it
    /// again up to `k`, a `GeluBack` product whose C is `m` or a `GeluFwd` product whose `act` is `m`, C [rows, cols]
    /// on whole 128 × 64 tiles. Only the products are checked here; that nothing else in the list writes `m` in between
    /// is what the 5-step SIMULATION shows (T403).
    fn producer_of(&self, j: usize, k: usize, m: u64, rows: u32, cols: u32) -> Option<usize> {
        let writes = |f: &Found| f.out == m || f.tail.is_some_and(|t| t.1 == m);
        let last = (0..j).rev().find(|&i| writes(&self.jobs[i]))?;
        if (j..=k).any(|i| self.jobs.get(i).is_some_and(writes)) {
            return None;
        }
        let f = &self.jobs[last];
        let ok = match f.tail {
            Some((Tail::GeluBack, _)) => f.out == m,
            Some((Tail::GeluFwd, act)) => act == m && f.out != m,
            _ => false,
        };
        let a = self.producer_args(last)?.rs.mm;
        (ok && (a.m, a.n) == (rows, cols)
            && a.m.is_multiple_of(s9::BLOCK_M)
            && a.n.is_multiple_of(64))
        .then_some(last)
    }

    /// The pairs of `dyx` with a producer (pair index, [producer per entry]), each producer at most once, a pair kept
    /// only when `q8_wmax` keeps at least one block.
    fn pmax_found(&self, dyx: &DyxArea) -> Vec<(usize, [Option<usize>; 2])> {
        let mut used: Vec<usize> = Vec::new();
        let mut v = Vec::new();
        for (i, p) in dyx.pairs.iter().enumerate() {
            let (Some(a), Some(b)) = (self.jobs.get(p.dx), self.jobs.get(p.dw)) else {
                continue;
            };
            let mut e = [
                self.producer_of(p.dx, p.dw, a.dy, a.t, a.n),
                self.producer_of(p.dx, p.dw, b.x, b.t, b.k),
            ];
            for x in e.iter_mut() {
                if x.is_some_and(|q| used.contains(&q)) {
                    *x = None;
                }
            }
            if e[0].is_some() && e[1].is_some() {
                e[1] = None; // q8_wmax must keep a block
            }
            if e.iter().all(Option::is_none) {
                continue;
            }
            used.extend(e.iter().flatten());
            v.push((i, e));
        }
        v
    }

    /// The layout of [`Plan::pmax_area`] from `base` (`None`: no producer, or a table / partial `encode_pm` refuses).
    fn pmax_layout(&self, dyx: &DyxArea, base: u64) -> Option<PmaxArea> {
        let found: Vec<(usize, [Option<PmProducer>; 2])> = self
            .pmax_found(dyx)
            .into_iter()
            .map(|(i, e)| (i, e.map(|q| q.map(PmProducer::Job))))
            .collect();
        self.pmax_layout_of(dyx, base, &found, &[]).map(|(a, _)| a)
    }

    /// The layout shared by [`Plan::pmax_area`] and [`Plan::pmax_area_attn`]: `found` = (pair, producer per entry) in
    /// pair order; `list` = the step's list (only read for the attention producers).
    fn pmax_layout_of(
        &self,
        dyx: &DyxArea,
        base: u64,
        found: &[(usize, [Option<PmProducer>; 2])],
        list: &[MixedLaunch],
    ) -> Option<(PmaxArea, Vec<PmaxAttn>)> {
        if found.is_empty() || base < dyx.part {
            return None;
        }
        // lives: (start list index, end list index, which pair, which entry)
        let mut lives: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut rb = 0u64;
        for (fi, (pi, e)) in found.iter().enumerate() {
            let p = &dyx.pairs[*pi];
            for (ei, q) in e.iter().enumerate() {
                let Some(q) = q else { continue };
                let (start, floats) = match *q {
                    PmProducer::Job(j) => {
                        let a = self.producer_args(j)?.rs.mm;
                        (self.jobs[j].index, s9::pm_floats(a.m, a.n))
                    }
                    PmProducer::Attn(li, k) => (li, attn_pm_floats(list.get(li)?, k)?),
                };
                rb = rb.max(4 * floats);
                lives.push((start, self.jobs[p.dx].index, fi, ei));
            }
        }
        let region_bytes = up(rb, 256);
        lives.sort();
        let mut ends: Vec<usize> = Vec::new(); // per region: the end of its last life
        let mut at: Vec<[Option<u32>; 2]> = alloc::vec![[None; 2]; found.len()];
        for (s, e, fi, ei) in lives {
            let r = match ends.iter().position(|x| *x < s) {
                Some(r) => {
                    ends[r] = e;
                    r
                }
                None => {
                    ends.push(e);
                    ends.len() - 1
                }
            };
            at[fi][ei] = Some(r as u32);
        }
        let regions = ends.len() as u32;
        let parts = up(base + 128 * found.len() as u64, 256);
        let bytes = parts + u64::from(regions) * region_bytes - base;
        let mut pairs = Vec::with_capacity(found.len());
        let mut attn = Vec::new();
        let mut table_bytes = Vec::with_capacity(128 * found.len());
        for (fi, (pi, e)) in found.iter().enumerate() {
            let p = &dyx.pairs[*pi];
            let tab = self.dyx_table(p.dx, p.dw, dyx.qc, dyx.sc, dyx.dump_q, dyx.dump_s)?;
            let mut moved = [None; 2];
            let mut offs = [None; 2];
            for ei in 0..2 {
                if let (Some(q), Some(r)) = (e[ei], at[fi][ei]) {
                    let pm = parts + u64::from(r) * region_bytes;
                    let off = (pm - dyx.part) / 4;
                    if off >= u64::from(p8::PM_BIT) {
                        return None;
                    }
                    match q {
                        PmProducer::Job(j) => moved[ei] = Some((j, pm)),
                        PmProducer::Attn(li, kind) => attn.push(PmaxAttn {
                            pair: *pi,
                            entry: ei,
                            launch: li,
                            kind,
                            pm,
                        }),
                    }
                    offs[ei] = Some(off as u32);
                }
            }
            let blocks = tab.blocks_pm(&offs)?;
            table_bytes.extend(tab.encode_pm(&offs)?);
            pairs.push(PmaxPair {
                pair: *pi,
                moved,
                table: base + 128 * fi as u64,
                blocks,
            });
        }
        Some((
            PmaxArea {
                base,
                bytes,
                regions,
                region_bytes,
                pairs,
                table_bytes,
            },
            attn,
        ))
    }

    /// C-169 §77 P3: the area of [`finish_pmax`] from `base` (256-byte aligned, after `dyx.part`: the producers'
    /// partials are addressed from the pairs' partial area, in floats below 2³¹). Refused when no pair has a producer,
    /// when a producer could not write its partials there ([`s9::fits_tail_pm`]), or when the area touches this plan's
    /// 8-bit area, the weights, the gradient, a buffer of the step, `dyx` or a region of `avoid`.
    pub fn pmax_area(
        &self,
        dyx: &DyxArea,
        base: u64,
        weights: (u64, u64),
        grads: (u64, u64),
        avoid: &[(u64, u64)],
    ) -> GpuResult<PmaxArea> {
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8-pmax: baza zonei lipsa sau nealiniata"));
        }
        if !self.dyx_is_mine(dyx) {
            return Err(bad("q8-pmax: zona perechilor nu e a acestui plan"));
        }
        let a = self
            .pmax_layout(dyx, base)
            .ok_or(bad("q8-pmax: niciun producator / tabel refuzat"))?;
        if self.touches(a.base, a.bytes, weights, grads)
            || overlaps(a.base, a.bytes, dyx.base, dyx.bytes)
            || avoid.iter().any(|&(x, l)| overlaps(a.base, a.bytes, x, l))
        {
            return Err(bad("q8-pmax: zona peste alta zona / un buffer al pasului"));
        }
        for p in &a.pairs {
            for (q, pm) in p.moved.iter().flatten() {
                let t = self
                    .producer_args(*q)
                    .ok_or(bad("q8-pmax: producator refuzat"))?;
                if !s9::fits_tail_pm(&t, *pm) {
                    return Err(bad("q8-pmax: producatorul nu poate scrie acolo"));
                }
            }
        }
        Ok(a)
    }
}

/// Where the three new programs of [`finish_pmax`] are loaded (256-byte aligned, non-zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmaxPrograms {
    pub gelu_pm: u64,
    pub geluf_pm: u64,
    pub wscale_g: u64,
}

/// C-169 §77 P3 (session 374): applied to what the `--pas-q8-wqa` chain returned (`out`, after [`finish_wq_dyx`] and
/// [`finish_cst`] / [`finish_pp`] / [`finish_rows_w`]; **before** [`finish_wsu`], **not** with [`finish_csw`] or
/// [`finish_wsf`]) for the same `list` / `qmds` / `n_in`: every producer of `area` is rewritten in place onto its `_pm`
/// program (the same cbuf plus the partials' address), and the `q8_wmax` / `q8_wscale` / `q8_wq` of its pair onto the
/// pair's new table (`q8_wmax` with fewer blocks, `q8_wscale` → `q8_wscale_g`). The list, its order and its length do
/// not change. Every rewritten cbuf and QMD must be exactly the one the chain built (`progs` / `wprogs`: where today's
/// programs are). The tables must already be at `area.base` (written once). Everything is checked before the zone is
/// touched; on refusal the zone is unchanged. The same bits as without (SIMULARE, T403).
#[allow(clippy::too_many_arguments)]
pub fn finish_pmax(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    plan: &Plan,
    progs: Q8Programs,
    wprogs: WqPrograms,
    dyx: &DyxArea,
    area: &PmaxArea,
    new: PmaxPrograms,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    if !plan.dyx_is_mine(dyx) || plan.pmax_layout(dyx, area.base).as_ref() != Some(area) {
        return Err(bad("q8-pmax: zona nu e a acestui plan"));
    }
    finish_pmax_core(
        zone,
        zone_va,
        list,
        qmds,
        n_in,
        out,
        plan,
        progs,
        wprogs,
        dyx,
        area,
        new,
        Vec::new(),
    )
}

/// [`finish_pmax`] without the check that `area` is the plan's step-1 layout (its callers check that), with `pre`
/// = more (offset, bytes) writes, already checked, applied together with its own (all or nothing).
#[allow(clippy::too_many_arguments)]
fn finish_pmax_core(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    plan: &Plan,
    progs: Q8Programs,
    wprogs: WqPrograms,
    dyx: &DyxArea,
    area: &PmaxArea,
    new: PmaxPrograms,
    pre: Vec<(usize, Vec<u8>)>,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    use crate::q8_step::WSCALE_G;
    let (q_in, mut kinds) = out;
    let aligned = |v: u64| v != 0 && v.is_multiple_of(256);
    if ![
        new.gelu_pm,
        new.geluf_pm,
        new.wscale_g,
        wprogs.wmax,
        wprogs.wscale,
        wprogs.wq,
    ]
    .into_iter()
    .all(aligned)
    {
        return Err(bad("q8-pmax: un program lipsa sau nealiniat"));
    }
    if q_in.len() != kinds.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-pmax: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = p8::CBUF_BYTES;
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-pmax: unitati necunoscute"))?;
    let off_of = |va: u64| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-pmax: un QMD in afara zonei"))
    };
    // The pairs' rounding QMDs, in pair order (as finish_csw finds them).
    let at = |name: &str| -> Vec<usize> {
        kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| matches!(k, Q8Kind::Round { prog } if *prog == name))
            .map(|(i, _)| i)
            .collect()
    };
    let rounds = [at(WMAX.name), at(WSCALE.name), at(WQ.name)];
    if rounds.iter().any(|r| r.len() != dyx.pairs.len()) {
        return Err(bad(
            "q8-pmax: perechile nu au q8_wmax / q8_wscale / q8_wq de azi (-csw, -wsu, -wsf?)",
        ));
    }
    let mut writes: Vec<(usize, Vec<u8>)> = pre;
    let mut new_kinds: Vec<(usize, Q8Kind)> = Vec::new();
    let mut jl: Vec<Launch> = Vec::with_capacity(JOB_LAUNCHES_MAX);
    for pp in &area.pairs {
        let p = &dyx.pairs[pp.pair];
        for (r, (prog, (old_va, new_va))) in [
            (&WMAX, (wprogs.wmax, wprogs.wmax)),
            (&WSCALE, (wprogs.wscale, new.wscale_g)),
            (&WQ, (wprogs.wq, wprogs.wq)),
        ]
        .into_iter()
        .enumerate()
        {
            let li = rounds[r][pp.pair];
            let qva = q_in[li];
            let off = off_of(qva)?;
            let was = WArgs {
                tab: p.table,
                part: dyx.part,
                count: 2,
                blocks: p.blocks[r],
            };
            let ol =
                small(prog, was.cbuf(), was.grid()).ok_or(bad("q8-pmax: argumentele de azi"))?;
            if zone[off - c..off] != ol.cbuf[..]
                || zone[off..off + n] != qmd_of(&ol, old_va, qva - c as u64, units100)?[..]
            {
                return Err(bad("q8-pmax: lansarea perechii nu e cea din lista"));
            }
            let now = WArgs {
                tab: pp.table,
                part: dyx.part,
                count: 2,
                blocks: pp.blocks[r],
            };
            let np = if r == 1 { &WSCALE_G } else { prog };
            let nl =
                small(np, now.cbuf(), now.grid()).ok_or(bad("q8-pmax: tabelul nou refuzat"))?;
            writes.push((off - c, nl.cbuf.to_vec()));
            writes.push((off, qmd_of(&nl, new_va, qva - c as u64, units100)?.to_vec()));
            if r == 1 {
                new_kinds.push((
                    li,
                    Q8Kind::Round {
                        prog: WSCALE_G.name,
                    },
                ));
            }
        }
        for (q, pm) in pp.moved.iter().flatten() {
            let f = &plan.jobs[*q];
            let t = plan
                .producer_args(*q)
                .ok_or(bad("q8-pmax: producator refuzat"))?;
            let old = plan
                .job_launches_dyx_into(*q, dyx, &mut jl)
                .and_then(|()| jl.last().copied())
                .ok_or(bad("q8-pmax: lansarile producatorului refuzate"))?;
            let qva = qmds[n_in + f.index];
            let li = q_in
                .iter()
                .position(|x| *x == qva)
                .ok_or(bad("q8-pmax: producatorul lipseste din lista trimisa"))?;
            let pold = t.tail.program();
            if kinds[li] != (Q8Kind::Product { prog: pold.name })
                || s9::cbuf_tail(&t).as_ref().map(|b| &b[..]) != Some(&old.cbuf[..])
            {
                return Err(bad("q8-pmax: producatorul nu e cel din lista"));
            }
            let off = off_of(qva)?;
            let old_va = progs
                .of(pold.name)
                .ok_or(bad("q8-pmax: programul producatorului fara adresa"))?;
            if zone[off - c..off] != old.cbuf[..]
                || zone[off..off + n] != qmd_of(&old, old_va, qva - c as u64, units100)?[..]
            {
                return Err(bad("q8-pmax: QMD-ul producatorului nu e cel din lista"));
            }
            let pn = t.tail.program_pm().ok_or(bad("q8-pmax: coada fara _pm"))?;
            let cb = s9::cbuf_tail_pm(&t, *pm).ok_or(bad("q8-pmax: producatorul refuza zona"))?;
            let nl = Launch {
                name: pn.name,
                code: pn.code,
                sha256: pn.sha256,
                registers: pn.registers,
                shared: pn.shared(),
                cbuf: cb,
                grid: pn.grid(&t.rs.mm),
                block: pn.block(),
                ..old
            };
            let va = if t.tail == Tail::GeluBack {
                new.gelu_pm
            } else {
                new.geluf_pm
            };
            writes.push((off - c, nl.cbuf.to_vec()));
            writes.push((off, qmd_of(&nl, va, qva - c as u64, units100)?.to_vec()));
            new_kinds.push((li, Q8Kind::Product { prog: pn.name }));
        }
    }
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    for (i, k) in new_kinds {
        kinds[i] = k;
    }
    Ok((q_in, kinds))
}

// ---- C-169 §81 Q3 (session 377, `docs/C-169_PAS_8BITI_PLAN.md` §81–§83): the attention's partial maxima in the step ---

/// Which attention program makes an entry's partial maxima (C-169 §81 step 2a).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnPm {
    /// `attn_fwd_tc` → `attn_fwd_tc_pm`: att [B·T, C] (the X of the `out` pair).
    Fwd,
    /// `attn_back_tile_tc16_v4` → `attn_back_tile_tc16_v4_pm`: dqkv [B·T, 3C] (the dY of the `qkv` pair).
    Back,
}

/// Who makes an entry's partials in a layout: a product of [`Plan::jobs`] or an attention launch of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PmProducer {
    Job(usize),
    Attn(usize, AttnPm),
}

/// C-169 §81 Q3: one attention launch of the list that writes a pair entry's partial maxima.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmaxAttn {
    /// Index in [`DyxArea::pairs`].
    pub pair: usize,
    /// 0 = dY, 1 = X.
    pub entry: usize,
    /// Index of the attention launch in the step's list.
    pub launch: usize,
    pub kind: AttnPm,
    /// Where it writes the partials.
    pub pm: u64,
}

/// C-169 §81 Q3: the VRAM of [`finish_pmax_attn`] — [`PmaxArea`] laid out over the step-1 producers **and** the
/// attention ones (`area.pairs[..].moved` names only the products; the attention entries are in `attn`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PmaxAttnArea {
    pub area: PmaxArea,
    pub attn: Vec<PmaxAttn>,
}

/// Where the attention programs of [`finish_pmax_attn`] are: today's (as the packer loaded them) and the `_pm` ones
/// (256-byte aligned, non-zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnPmPrograms {
    pub fwd: u64,
    pub fwd_pm: u64,
    pub back_v4: u64,
    pub back_pm: u64,
}

fn u64_le(cb: &[u8], o: usize) -> u64 {
    cb.get(o..o + 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

fn u32_le(cb: &[u8], o: usize) -> u32 {
    cb.get(o..o + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

/// The `attn_fwd` arguments of a [`MixedLaunch::AttnFwdTc`] (its F32 cbuf, the batch in its grid z).
fn attn_fwd_args(x: &crate::train_step::Launch) -> crate::attn_fwd::Args {
    let cb = &x.cbuf;
    crate::attn_fwd::Args {
        qkv: u64_le(cb, 0x28),
        p: u64_le(cb, 0x30),
        att: u64_le(cb, 0x38),
        batch: x.grid[2],
        t: u32_le(cb, 0x40),
        c: u32_le(cb, 0x44),
        heads: u32_le(cb, 0x48),
        scale: f32::from_bits(u32_le(cb, 0x50)),
    }
}

/// The `attn_back` arguments of a [`MixedLaunch::AttnTc`] (its F32 cbuf, the batch in its grid z).
fn attn_back_args(x: &crate::train_step::Launch) -> crate::attn_back::Args {
    let cb = &x.cbuf;
    crate::attn_back::Args {
        qkv: u64_le(cb, 0x28),
        p: u64_le(cb, 0x30),
        dout: u64_le(cb, 0x38),
        ds: u64_le(cb, 0x40),
        dqkv: u64_le(cb, 0x48),
        batch: x.grid[2],
        t: u32_le(cb, 0x50),
        c: u32_le(cb, 0x54),
        heads: u32_le(cb, 0x58),
        scale: f32::from_bits(u32_le(cb, 0x64)),
        mode: if u32_le(cb, 0x60) == 1 {
            crate::attn_back::Mode::Columns
        } else {
            crate::attn_back::Mode::Rows
        },
    }
}

/// Floats of the partials the attention launch `l` writes as `kind` (`None`: not that launch).
fn attn_pm_floats(l: &MixedLaunch, kind: AttnPm) -> Option<u64> {
    match (l, kind) {
        (MixedLaunch::AttnFwdTc(x), AttnPm::Fwd) => {
            Some(crate::attn_fwd_tc::pm_floats(&attn_fwd_args(x)))
        }
        (MixedLaunch::AttnTc(x), AttnPm::Back) => {
            Some(crate::attn_back_tile_tc16_v4::pm_floats(&attn_back_args(x)))
        }
        _ => None,
    }
}

/// Does the launch `l` (not a product of the plan) name an address inside [m, m + len)? Its cbuf words for the
/// launches that carry one, its arguments for the `mm_tc` variants. `true` also when it cannot tell.
fn names_inside(l: &MixedLaunch, m: u64, len: u64) -> bool {
    let inside = |a: u64| a >= m && a < m.saturating_add(len);
    match l {
        MixedLaunch::Std(x)
        | MixedLaunch::AttnTc(x)
        | MixedLaunch::Attn0Tc(x)
        | MixedLaunch::AttnFwdTc(x) => x
            .cbuf
            .as_chunks::<8>()
            .0
            .iter()
            .any(|w| inside(u64::from_le_bytes(*w))),
        MixedLaunch::Tc { args, .. } => [args.a, args.b, args.c, args.bias].into_iter().any(inside),
        MixedLaunch::TcGelu { args, .. } => {
            [args.a, args.b, args.c, args.u].into_iter().any(inside)
        }
        MixedLaunch::TcGeluFwd { args, .. } => {
            [args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.act]
                .into_iter()
                .any(inside)
        }
        MixedLaunch::TcRes { args, .. } => {
            [args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.res]
                .into_iter()
                .any(inside)
        }
    }
}

impl Plan {
    /// C-169 §81 (T404a's rule, now in the driver): the attention launch of `list` that writes the matrix `m` [rows,
    /// cols] read by the pair (dX job `j`, dW job `k`) — the last launch before the pair's dX that names `m` and is
    /// not a product only reading it must be an `attn_fwd_tc` with att = `m` (X of `out`) or an `attn_tc` (mode 1)
    /// with dqkv = `m` (dY of `qkv`), of the pair's layer, on a shape the `_pm` program takes (d = 64, T a multiple of
    /// 64, rows = B·T, cols = C / 3C); from it to the pair's dW, only products that read `m` may name it.
    fn attn_writer(
        &self,
        list: &[MixedLaunch],
        j: usize,
        k: usize,
        m: u64,
        rows: u32,
        cols: u32,
    ) -> Option<(usize, AttnPm)> {
        let (fj, fk) = (self.jobs.get(j)?, self.jobs.get(k)?);
        let (ij, ik) = (fj.index, fk.index);
        if ij > ik || ik >= list.len() || m == 0 {
            return None;
        }
        let len = 4 * u64::from(rows) * u64::from(cols);
        let job_at = |i: usize| self.jobs.iter().find(|f| f.index == i);
        let writes = |f: &Found| {
            overlaps(f.out, 4, m, len) || f.tail.is_some_and(|t| overlaps(t.1, 4, m, len))
        };
        // nobody but readers from the writer (exclusive) to the pair's dW (inclusive)
        let clean = |i: usize| match job_at(i) {
            Some(f) => !writes(f),
            None => !names_inside(&list[i], m, len),
        };
        let w = (0..ij).rev().find(|&i| !clean(i))?;
        if !(w + 1..=ik).all(clean) || job_at(w).is_some() {
            return None;
        }
        let kind = match &list[w] {
            MixedLaunch::AttnFwdTc(x) => {
                let a = attn_fwd_args(x);
                let ok = x.layer == Some(fj.layer)
                    && a.att == m
                    && crate::attn_fwd_tc::fits(&a)
                    && crate::attn_fwd_tc::cbuf(&a).is_some_and(|cb| {
                        crate::train_step::attn_fwd_tc_grid(x).is_some_and(|(c2, _)| c2 == cb)
                    })
                    && u64::from(a.batch) * u64::from(a.t) == u64::from(rows)
                    && a.c == cols;
                ok.then_some(AttnPm::Fwd)?
            }
            MixedLaunch::AttnTc(x) => {
                let a = attn_back_args(x);
                let ok = x.layer == Some(fj.layer)
                    && a.dqkv == m
                    && a.mode == crate::attn_back::Mode::Columns
                    && a.heads != 0
                    && a.c == 64 * a.heads
                    && a.t.is_multiple_of(64)
                    && crate::attn_back_tile_tc16_v4::fits(&a)
                    && crate::attn_back_tile_tc16_v4::cbuf(&a).is_some_and(|cb| {
                        crate::attn_back_tile_tc::cbuf_from_f32(&x.cbuf) == Some(cb)
                    })
                    && x.grid == crate::attn_back_tile_tc16_v4::grid(&a)
                    && u64::from(a.batch) * u64::from(a.t) == u64::from(rows)
                    && u64::from(a.c) * 3 == u64::from(cols);
                ok.then_some(AttnPm::Back)?
            }
            _ => return None,
        };
        Some((w, kind))
    }

    /// The step-1 pairs ([`Plan::pmax_found`]) plus, for every other pair, the first entry (dY, then X) an attention
    /// launch writes ([`Plan::attn_writer`]); one moved entry per pair, each launch at most once, in pair order.
    fn pmax_found_attn(
        &self,
        list: &[MixedLaunch],
        dyx: &DyxArea,
    ) -> Vec<(usize, [Option<PmProducer>; 2])> {
        let step1 = self.pmax_found(dyx);
        let mut v: Vec<(usize, [Option<PmProducer>; 2])> = step1
            .iter()
            .map(|(i, e)| (*i, e.map(|q| q.map(PmProducer::Job))))
            .collect();
        let mut used: Vec<usize> = Vec::new();
        for (i, p) in dyx.pairs.iter().enumerate() {
            if step1.iter().any(|(x, _)| *x == i) {
                continue;
            }
            let (Some(a), Some(b)) = (self.jobs.get(p.dx), self.jobs.get(p.dw)) else {
                continue;
            };
            let mut e = [None; 2];
            for (ei, (m, rows, cols)) in [(a.dy, a.t, a.n), (b.x, b.t, b.k)].into_iter().enumerate()
            {
                if let Some((li, kind)) = self.attn_writer(list, p.dx, p.dw, m, rows, cols)
                    && !used.contains(&li)
                {
                    used.push(li);
                    e[ei] = Some(PmProducer::Attn(li, kind));
                    break; // q8_wmax keeps the other entry
                }
            }
            if e.iter().any(Option::is_some) {
                v.push((i, e));
            }
        }
        v.sort_by_key(|x| x.0);
        v
    }

    /// C-169 §81 Q3: the area of [`finish_pmax_attn`] from `base` — [`Plan::pmax_area`]'s rules for the step-1
    /// producers plus the attention launches of `list` that write a pair's X (`attn_fwd_tc`, att of `out`) or dY
    /// (`attn_back_tile_tc16_v4`, dqkv of `qkv`). Regions are shared by lives as in [`Plan::pmax_area`] (att lives from
    /// the forward to the backward: one region per layer). Refused as [`Plan::pmax_area`], or when no attention launch
    /// is found (use [`Plan::pmax_area`] then), or when one could not write its partials there (`fits_pm`).
    pub fn pmax_area_attn(
        &self,
        list: &[MixedLaunch],
        dyx: &DyxArea,
        base: u64,
        weights: (u64, u64),
        grads: (u64, u64),
        avoid: &[(u64, u64)],
    ) -> GpuResult<PmaxAttnArea> {
        if base == 0 || !base.is_multiple_of(256) {
            return Err(bad("q8-pmax2: baza zonei lipsa sau nealiniata"));
        }
        if !self.dyx_is_mine(dyx) {
            return Err(bad("q8-pmax2: zona perechilor nu e a acestui plan"));
        }
        let found = self.pmax_found_attn(list, dyx);
        let (area, attn) = self
            .pmax_layout_of(dyx, base, &found, list)
            .ok_or(bad("q8-pmax2: niciun producator / tabel refuzat"))?;
        if attn.is_empty() {
            return Err(bad("q8-pmax2: nicio atentie de mutat (-pmax ajunge)"));
        }
        if self.touches(area.base, area.bytes, weights, grads)
            || overlaps(area.base, area.bytes, dyx.base, dyx.bytes)
            || avoid
                .iter()
                .any(|&(x, l)| overlaps(area.base, area.bytes, x, l))
        {
            return Err(bad("q8-pmax2: zona peste alta zona / un buffer al pasului"));
        }
        for p in &area.pairs {
            for (q, pm) in p.moved.iter().flatten() {
                let t = self
                    .producer_args(*q)
                    .ok_or(bad("q8-pmax2: producator refuzat"))?;
                if !s9::fits_tail_pm(&t, *pm) {
                    return Err(bad("q8-pmax2: producatorul nu poate scrie acolo"));
                }
            }
        }
        for a in &attn {
            let ok = match (&list[a.launch], a.kind) {
                (MixedLaunch::AttnFwdTc(x), AttnPm::Fwd) => {
                    crate::attn_fwd_tc::fits_pm(&attn_fwd_args(x), a.pm)
                }
                (MixedLaunch::AttnTc(x), AttnPm::Back) => {
                    crate::attn_back_tile_tc16_v4::fits_pm(&attn_back_args(x), a.pm)
                }
                _ => false,
            };
            if !ok {
                return Err(bad("q8-pmax2: atentia nu poate scrie acolo"));
            }
        }
        Ok(PmaxAttnArea { area, attn })
    }
}

/// C-169 §81 Q3 (session 377): [`finish_pmax`] for the area of [`Plan::pmax_area_attn`] — the same rewrites of the
/// step-1 producers and of every moved pair's three roundings, plus every attention launch of `area.attn` rewritten
/// in place onto its `_pm` program (`attn_fwd_tc` → `attn_fwd_tc_pm`, `attn_back_tile_tc16_v4` →
/// `attn_back_tile_tc16_v4_pm`: today's cbuf plus `pm` and `pm_rows`, the same grid, block, registers and step; the
/// `_pm` shared memory). Same place in the chain as [`finish_pmax`] (not with [`finish_csw`] / [`finish_wsf`]). The
/// attention QMD must be exactly today's at `attn.fwd` / `attn.back_v4` (an attention the packer put on another program
/// — `attn_back_tile_tc16`, `_v4pf` — is refused here, not silently kept). The attention launches keep
/// [`Q8Kind::Same`]. Everything is checked before the zone is touched; on refusal the zone is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn finish_pmax_attn(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    plan: &Plan,
    progs: Q8Programs,
    wprogs: WqPrograms,
    dyx: &DyxArea,
    area: &PmaxAttnArea,
    new: PmaxPrograms,
    attn: AttnPmPrograms,
) -> GpuResult<(Vec<u64>, Vec<Q8Kind>)> {
    let aligned = |v: u64| v != 0 && v.is_multiple_of(256);
    if ![attn.fwd, attn.fwd_pm, attn.back_v4, attn.back_pm]
        .into_iter()
        .all(aligned)
    {
        return Err(bad("q8-pmax2: un program al atentiei lipsa sau nealiniat"));
    }
    if !plan.dyx_is_mine(dyx) {
        return Err(bad("q8-pmax2: zona nu e a acestui plan"));
    }
    let found = plan.pmax_found_attn(list, dyx);
    if plan
        .pmax_layout_of(dyx, area.area.base, &found, list)
        .map(|(a, t)| PmaxAttnArea { area: a, attn: t })
        .as_ref()
        != Some(area)
    {
        return Err(bad("q8-pmax2: zona nu e a acestui plan"));
    }
    if qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("q8-pmax2: listele de alta lungime"));
    }
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("q8-pmax2: unitati necunoscute"))?;
    let n = nvidia_rm570::QMD_SIZE;
    let mut pre: Vec<(usize, Vec<u8>)> = Vec::new();
    for a in &area.attn {
        let qva = qmds[n_in + a.launch];
        if !out.0.contains(&qva) {
            return Err(bad("q8-pmax2: atentia lipseste din lista trimisa"));
        }
        use crate::qmd::SharedMemory;
        // (today's cbuf, the _pm cbuf, grid, block, registers, today's shared, _pm shared, old va, new va)
        #[allow(clippy::type_complexity)]
        let (cb_old, cb_new, grid, block, regs, sh_old, sh_new, va_old, va_new): (
            Vec<u8>,
            Vec<u8>,
            [u32; 3],
            [u32; 3],
            u32,
            SharedMemory,
            SharedMemory,
            u64,
            u64,
        ) = match (&list[a.launch], a.kind) {
            (MixedLaunch::AttnFwdTc(x), AttnPm::Fwd) => {
                use crate::attn_fwd_tc as af;
                let (cb, grid) = crate::train_step::attn_fwd_tc_grid(x)
                    .ok_or(bad("q8-pmax2: attn_fwd_tc refuzat"))?;
                let cn = af::cbuf_pm(&attn_fwd_args(x), a.pm)
                    .ok_or(bad("q8-pmax2: attn_fwd_tc_pm refuza zona"))?;
                (
                    cb.to_vec(),
                    cn.to_vec(),
                    grid,
                    af::BLOCK,
                    af::REGISTERS,
                    af::SHARED,
                    af::PM_SHARED,
                    attn.fwd,
                    attn.fwd_pm,
                )
            }
            (MixedLaunch::AttnTc(x), AttnPm::Back) => {
                use crate::attn_back_tile_tc16_v4 as ab;
                let ar = attn_back_args(x);
                let cb = ab::cbuf(&ar).ok_or(bad("q8-pmax2: attn_back_tile_tc16_v4 refuzat"))?;
                let cn = ab::cbuf_pm(&ar, a.pm)
                    .ok_or(bad("q8-pmax2: attn_back_tile_tc16_v4_pm refuza zona"))?;
                (
                    cb.to_vec(),
                    cn.to_vec(),
                    x.grid,
                    ab::BLOCK,
                    ab::REGISTERS,
                    ab::SHARED,
                    ab::PM_SHARED,
                    attn.back_v4,
                    attn.back_pm,
                )
            }
            _ => return Err(bad("q8-pmax2: lansarea nu e atentia asteptata")),
        };
        let c = cb_old.len();
        let off = qva
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("q8-pmax2: un QMD in afara zonei"))?;
        let cbva = qva - c as u64;
        let build =
            |va: u64, sh: &SharedMemory, step: u32| -> GpuResult<[u8; nvidia_rm570::QMD_SIZE]> {
                let q = ComputeQmd {
                    program_va: va,
                    registers: regs,
                    cbuf0_va: cbva,
                    cbuf0_size: c as u32,
                    grid,
                    block,
                    release: None,
                }
                .to_bytes_with_sm_config(sh, 64 << 10)?;
                with_step(q, [step; 3])
            };
        // today's QMD, at whichever step the packer left it (17 = 64 KiB, or 100 KiB)
        let step = [17, units100]
            .into_iter()
            .find(|&s| build(va_old, &sh_old, s).is_ok_and(|q| zone[off..off + n] == q[..]))
            .ok_or(bad(
                "q8-pmax2: QMD-ul atentiei nu e cel de azi (alt program?)",
            ))?;
        if zone[off - c..off] != cb_old[..] {
            return Err(bad("q8-pmax2: cbuf-ul atentiei nu e cel de azi"));
        }
        pre.push((off - c, cb_new));
        pre.push((off, build(va_new, &sh_new, step)?.to_vec()));
    }
    finish_pmax_core(
        zone, zone_va, list, qmds, n_in, out, plan, progs, wprogs, dyx, &area.area, new, pre,
    )
}

// ---- C-210 VITEZA nr. 5 step (4b) (session 494, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §5): "add" at the end of the chain
// The list of micro-batches 1 … n−1 of [`crate::grad_accum::NoG::micro`] (its `adunare:tabel` launch marks it) goes
// through the whole 8-bit chain like any list; then [`finish_no_g`] switches the 48 dW products to
// `mm_s8_v9n_nt_rs_res` with `res = C` (they add into `g`, step 2) and the one `colsum_tab` of `-cst` to
// `colsum_tab_add` on an all-"add" table (the 98 sums add into `g`, step 1). [`check_no_g`] reads the zone about to be
// sent and refuses one where a sign was not applied (a list 1 … n−1 without "add" would erase the sum: the K4 kind of
// mistake) or where the list of micro-batch 0 adds. SIMULARE / CALCUL only; nothing here has run on a board.

/// Where the programs [`finish_no_g`] and [`check_no_g`] look for and move to are loaded (256-byte aligned, non-zero):
/// `rs` / `rs_res` = [`Q8Programs::rs`] / [`Q8Programs::rs_res`], `tab` = `colsum_tab` (`-cst`), `tab_add` =
/// [`crate::colsum_tab::COLSUM_TAB_ADD`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoGPrograms {
    pub rs: u64,
    pub rs_res: u64,
    pub tab: u64,
    pub tab_add: u64,
}

/// What [`finish_no_g`] did: the QMDs it moved and the table "add" needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoGAdd {
    /// QMD addresses of the dW products now on `mm_s8_v9n_nt_rs_res` (list order).
    pub dw: Vec<u64>,
    /// QMD address of the launch now on `colsum_tab_add`.
    pub tab_qmd: u64,
    /// Where the all-"add" table goes (16-byte aligned) and its bytes: write them there **once**, before the first
    /// use (the table of `-cst` at `CstArea::base` stays as it is, for micro-batch 0's chain).
    pub table: u64,
    pub table_bytes: Vec<u8>,
    /// Entries of the table (each one a sum that adds).
    pub sums: usize,
}

/// The signs of `list` (a list of [`crate::grad_accum::NoG::micro`] or a whole step): the list indices, before the
/// optimizer, of the dW products and of the column sums that write into `g` (`[g.0, g.0 + g.1)`), and whether the list
/// is one of micro-batches 1 … n−1 (it has the `adunare:tabel` launch before the optimizer). Refuses a dW product or a
/// sum before the optimizer that writes outside `g` (a producer the plan would not add).
fn no_g_signs(list: &[MixedLaunch], g: (u64, u64)) -> GpuResult<(Vec<usize>, Vec<usize>, bool)> {
    use crate::grad_accum::{NoGRole, no_g_role, opt_start};
    use crate::train_step::Prog;
    let cut = opt_start(list).ok_or(bad("fara g: lista fara optimizator"))?;
    let in_g = |a: u64| a >= g.0 && a < g.0 + g.1;
    let (mut dw, mut sums) = (Vec::new(), Vec::new());
    let mut table = 0usize;
    for (k, l) in list[..cut].iter().enumerate() {
        match (no_g_role(l), l) {
            (Some(NoGRole::Dw), MixedLaunch::Tc { args, .. }) => {
                if !in_g(args.c) {
                    return Err(bad("fara g: un dW scrie in afara lui g"));
                }
                dw.push(k);
            }
            (Some(NoGRole::ColSum), MixedLaunch::Std(x)) => {
                if !in_g(cst_u64(&x.cbuf, 0x48)) {
                    return Err(bad("fara g: o suma scrie in afara lui g"));
                }
                sums.push(k);
            }
            (_, MixedLaunch::Std(x)) if x.prog == Prog::Vadd && x.tag == "adunare:tabel" => {
                table += 1;
            }
            _ => {}
        }
    }
    if table > 1 {
        return Err(bad("fara g: mai multe adunare:tabel"));
    }
    Ok((dw, sums, table == 1))
}

/// The QMD at `qva` in `zone`: (offset, words, program address, cbuf address, cbuf bytes).
#[allow(clippy::type_complexity)]
fn no_g_qmd(
    zone: &[u8],
    zone_va: u64,
    qva: u64,
) -> GpuResult<(usize, [u32; nvidia_rm570::QMD_SIZE / 4], u64, u64, usize)> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let n = nvidia_rm570::QMD_SIZE;
    let off = qva
        .checked_sub(zone_va)
        .map(|o| o as usize)
        .filter(|o| o.checked_add(n).is_some_and(|e| e <= zone.len()))
        .ok_or(bad("fara g: un QMD in afara zonei"))?;
    let w = words(zone, off);
    let prog = u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
        | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32);
    let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
        | (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32);
    let csize = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) << 4) as usize;
    Ok((off, w, prog, cva, csize))
}

/// The cbuf of `csize` bytes at `cva`, inside `zone`.
fn no_g_cbuf(zone: &[u8], zone_va: u64, cva: u64, csize: usize) -> GpuResult<usize> {
    cva.checked_sub(zone_va)
        .map(|o| o as usize)
        .filter(|o| o.checked_add(csize).is_some_and(|e| e <= zone.len()))
        .ok_or(bad("fara g: cbuf in afara zonei"))
}

/// The arguments of a `mm_s8_v9n_nt_rs*` cbuf (as `finish_pp` reads them).
fn no_g_rs_args(cb: &[u8]) -> RsArgs {
    let base = tc::PUSH_BASE;
    RsArgs {
        mm: tc::Args {
            a: cst_u64(cb, base),
            b: cst_u64(cb, base + 0x08),
            c: cst_u64(cb, base + 0x10),
            bias: cst_u64(cb, base + 0x18),
            m: cst_u32(cb, base + 0x20),
            n: cst_u32(cb, base + 0x24),
            k: cst_u32(cb, base + 0x28),
            flags: cst_u32(cb, base + 0x2c),
        },
        sa: cst_u64(cb, s9::SA_AT),
        sb: cst_u64(cb, s9::SB_AT),
    }
}

/// The all-"add" table of `area` (its entries, word 7 = 1), after checking that every entry is a sign of the list
/// (`sums`: list indices of the column sums that add) and every sign an entry.
fn no_g_add_table(area: &CstArea, sums: &[usize]) -> GpuResult<crate::colsum_tab::AddTable> {
    use crate::colsum_tab::{AddTable, ENTRY_BYTES, Entry, SumInto, Table};
    let idx: Vec<usize> = area
        .sums
        .iter()
        .flat_map(|s| s.sums.iter().flatten().copied())
        .collect();
    if idx.len() != sums.len() || !sums.iter().all(|k| idx.contains(k)) {
        return Err(bad(
            "fara g: sumele listei nu sunt exact intrarile tabelului -cst",
        ));
    }
    let b = &area.table_bytes;
    if b.len() != ENTRY_BYTES * idx.len() {
        return Err(bad("fara g: tabelul -cst de alta lungime"));
    }
    let entries: Vec<Entry> = b
        .as_chunks::<ENTRY_BYTES>()
        .0
        .iter()
        .map(|e| Entry {
            src: cst_u64(e, 0),
            dst: cst_u64(e, 8),
            rows: cst_u32(e, 16),
            c: cst_u32(e, 20),
        })
        .collect();
    let table = Table { entries };
    if table.encode().as_deref() != Some(&b[..]) {
        return Err(bad("fara g: tabelul -cst nu e cel al zonei"));
    }
    Ok(AddTable::all(table, SumInto::Add))
}

#[allow(clippy::too_many_arguments)]
fn no_g_checks(
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    g: (u64, u64),
    area: &CstArea,
    p: NoGPrograms,
    table: u64,
) -> GpuResult<(Vec<usize>, Vec<usize>, bool)> {
    let ok = |v: u64| v != 0 && v.is_multiple_of(256);
    if !(ok(p.rs) && ok(p.rs_res) && ok(p.tab) && ok(p.tab_add))
        || p.rs == p.rs_res
        || p.tab == p.tab_add
        || !zone_va.is_multiple_of(256)
    {
        return Err(bad("fara g: programele lipsa, nealiniate sau aceleasi"));
    }
    if qmds.len() < n_in + list.len() {
        return Err(bad("fara g: listele de alta lungime"));
    }
    if area.list_len != list.len() || cst_area(list, area.base, &[]).as_ref() != Ok(area) {
        return Err(bad("fara g: zona -cst nu e a acestei liste"));
    }
    let tb = (crate::colsum_tab::ENTRY_BYTES * area.args.count as usize) as u64;
    if table == 0
        || !table.is_multiple_of(16)
        || overlaps(table, tb, area.base, area.bytes)
        || overlaps(table, tb, g.0, g.1)
    {
        return Err(bad(
            "fara g: tabelul adunarii lipsa, nealiniat sau peste alta zona",
        ));
    }
    no_g_signs(list, g)
}

/// C-210 VITEZA nr. 5 step (4b): applied as the **last** rewrite of the chain (`-wq`, `-wqa`, `-cst`, `-pmax`: after
/// [`finish_cst`] and [`finish_pmax`], with the same `list` / `qmds` / `n_in`; `out` = what the chain returned) to the
/// list of micro-batches 1 … n−1 of [`crate::grad_accum::NoG::micro`] (whole, with its optimizer, as the OS packs it):
/// - every dW product of the list that writes into `g` (`(address, bytes)`), still on `mm_s8_v9n_nt_rs` (program at
///   `p.rs`, cbuf exactly [`crate::mm_s8_v9::cbuf_rs`] of its arguments, its C the list's), moves to
///   `mm_s8_v9n_nt_rs_res` with `res = C` ([`crate::mm_s8_v9::cbuf_rs_add`]): in its QMD only the program address
///   changes (the same registers, shared memory, block and grid), its kind becomes `Product { prog:
///   "mm_s8_v9n_nt_rs_res" }`;
/// - the one `colsum_tab` launch of `-cst` (program at `p.tab`, cbuf = `area.args`) moves to `colsum_tab_add` (program
///   address in its QMD, table address in its cbuf) reading the all-"add" table at `table` — returned in
///   [`NoGAdd::table_bytes`], to write there once (the table of `-cst` stays for micro-batch 0's chain).
///
/// Every sum of the list must be an entry of the table and every entry a sum that writes `g`. Refuses: a list without
/// `adunare:tabel` (micro-batch 0 or a whole step: nothing adds), a list without `-cst`, a QMD not as the chain built
/// it, a product or a sum writing outside `g`, a table address over `-cst`'s area or over `g`. Everything is checked
/// before the zone is touched; on refusal the zone is unchanged. The list of QMDs and its order do not change.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn finish_no_g(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    out: (Vec<u64>, Vec<Q8Kind>),
    g: (u64, u64),
    area: &CstArea,
    p: NoGPrograms,
    table: u64,
) -> GpuResult<((Vec<u64>, Vec<Q8Kind>), NoGAdd)> {
    use crate::colsum_tab::{COLSUM_TAB, COLSUM_TAB_ADD};
    use crate::mm_s8_v9::V9N_NT_RS_RES;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let (qs, mut kinds) = out;
    if qs.len() != kinds.len() {
        return Err(bad("fara g: listele de alta lungime"));
    }
    let (dw, sums, adds) = no_g_checks(zone_va, list, qmds, n_in, g, area, p, table)?;
    if !adds {
        return Err(bad(
            "fara g: lista fara adunare:tabel (micro-lotul 0): nimic de adunat",
        ));
    }
    let add = no_g_add_table(area, &sums)?;
    let set = |w: &mut [u32; nvidia_rm570::QMD_SIZE / 4], v: u64| -> GpuResult<Vec<u8>> {
        q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER
            .set(w, v as u32)
            .map_err(GpuError::InvalidArgument)?;
        q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER
            .set(w, (v >> 32) as u32)
            .map_err(GpuError::InvalidArgument)?;
        Ok(w.iter().flat_map(|x| x.to_le_bytes()).collect())
    };
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut moved = Vec::with_capacity(dw.len());
    let rs_kind = Q8Kind::Product {
        prog: V9N_NT_RS.name,
    };
    for &k in &dw {
        let MixedLaunch::Tc { args: la, .. } = &list[k] else {
            return Err(bad("fara g: dW-ul nu e un produs"));
        };
        let qva = qmds[n_in + k];
        let pos: Vec<usize> = (0..qs.len()).filter(|&i| qs[i] == qva).collect();
        if pos.len() != 1 || kinds[pos[0]] != rs_kind {
            return Err(bad(
                "fara g: dW-ul nu e o singura data pe mm_s8_v9n_nt_rs in lant",
            ));
        }
        let (off, mut w, prog, cva, csize) = no_g_qmd(zone, zone_va, qva)?;
        if prog != p.rs
            || q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&w) != V9N_NT_RS.registers
            || csize != s9::CBUF_BYTES
        {
            return Err(bad("fara g: QMD-ul dW nu e al lui mm_s8_v9n_nt_rs"));
        }
        let coff = no_g_cbuf(zone, zone_va, cva, csize)?;
        let cb = &zone[coff..coff + csize];
        let rs = no_g_rs_args(cb);
        if s9::cbuf_rs(&V9N_NT_RS, &rs).as_ref().map(|c| &c[..]) != Some(cb) || rs.mm.c != la.c {
            return Err(bad("fara g: cbuf-ul dW nu e exact al lui _rs"));
        }
        let new_cb = s9::cbuf_rs_add(&rs).ok_or(bad("fara g: dW refuzat de cbuf_rs_add"))?;
        writes.push((coff, new_cb.to_vec()));
        writes.push((off, set(&mut w, p.rs_res)?));
        moved.push((pos[0], qva));
    }
    // the one colsum_tab of -cst
    let mut tabs = Vec::new();
    for &qva in &qs {
        let (off, w, prog, cva, csize) = no_g_qmd(zone, zone_va, qva)?;
        if prog == p.tab {
            tabs.push((qva, off, w, cva, csize));
        }
    }
    let [(tq, toff, mut tw, tcva, tcs)] = tabs[..] else {
        return Err(bad("fara g: nu exact un colsum_tab in lant (fara -cst?)"));
    };
    let old = area
        .args
        .cbuf()
        .ok_or(bad("fara g: argumentele -cst refuzate"))?;
    let tcoff = no_g_cbuf(zone, zone_va, tcva, tcs)?;
    if tcs != crate::colsum_tab::CBUF_BYTES
        || zone[tcoff..tcoff + tcs] != old[..]
        || q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&tw) != COLSUM_TAB.registers
        || COLSUM_TAB_ADD.registers != COLSUM_TAB.registers
    {
        return Err(bad("fara g: colsum_tab nu e cel construit de -cst"));
    }
    let new_args = add
        .args(table)
        .ok_or(bad("fara g: tabelul adunarii refuzat"))?;
    let new_cb = new_args
        .cbuf()
        .ok_or(bad("fara g: tabelul adunarii refuzat"))?;
    let table_bytes = add
        .encode()
        .ok_or(bad("fara g: tabelul adunarii refuzat"))?;
    writes.push((tcoff, new_cb.to_vec()));
    writes.push((toff, set(&mut tw, p.tab_add)?));
    for (o, b) in writes {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    for (i, _) in &moved {
        kinds[*i] = Q8Kind::Product {
            prog: V9N_NT_RS_RES.name,
        };
    }
    Ok((
        (qs, kinds),
        NoGAdd {
            dw: moved.iter().map(|(_, q)| *q).collect(),
            tab_qmd: tq,
            table,
            table_bytes,
            sums: sums.len(),
        },
    ))
}

/// C-210 VITEZA nr. 5 step (4b), the guard before sending: reads the finished `zone` (QMDs `sent`, the chain's output)
/// of `list` and refuses it unless the signs are right. For a list of micro-batches 1 … n−1 (`adunare:tabel` in it):
/// every dW product of the list that writes `g` on `mm_s8_v9n_nt_rs_res` with `res = C` (cbuf exactly
/// [`crate::mm_s8_v9::cbuf_rs_add`]), exactly one `colsum_tab_add` and no `colsum_tab`, reading the table at `table`
/// whose bytes `table_bytes` (what will be in VRAM) are `area`'s entries all in mode "add"; returns the signs applied
/// (dW + sums: 48 + 98 = 146 at #513). For the list of micro-batch 0 (no `adunare:tabel`): no dW on `rs_res` with
/// `res = C` and no `colsum_tab_add` (it writes the sum: an "add" there would add onto the last step's sum); returns
/// 0. Reads only; nothing is sent.
#[allow(clippy::too_many_arguments)]
pub fn check_no_g(
    zone: &[u8],
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    sent: &[u64],
    g: (u64, u64),
    area: &CstArea,
    p: NoGPrograms,
    table: u64,
    table_bytes: &[u8],
) -> GpuResult<usize> {
    use crate::mm_s8_v9::V9N_NT_RS_RES;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let (dw, sums, adds) = no_g_checks(zone_va, list, qmds, n_in, g, area, p, table)?;
    let mut n_tab = 0usize;
    let mut n_tab_add = 0usize;
    let mut tab_cb: Option<usize> = None;
    for &qva in sent {
        let (_, _, prog, cva, csize) = no_g_qmd(zone, zone_va, qva)?;
        if prog == p.tab {
            n_tab += 1;
        }
        if prog == p.tab_add {
            n_tab_add += 1;
            tab_cb = Some(no_g_cbuf(zone, zone_va, cva, csize)?);
        }
    }
    let mut applied = 0usize;
    for &k in &dw {
        let MixedLaunch::Tc { args: la, .. } = &list[k] else {
            return Err(bad("fara g: dW-ul nu e un produs"));
        };
        let qva = qmds[n_in + k];
        if sent.iter().filter(|&&x| x == qva).count() != 1 {
            return Err(bad("fara g: dW-ul lipseste din ce se trimite"));
        }
        let (_, w, prog, cva, csize) = no_g_qmd(zone, zone_va, qva)?;
        let coff = no_g_cbuf(zone, zone_va, cva, csize)?;
        let cb = &zone[coff..coff + csize];
        let rs = no_g_rs_args(cb);
        let on_add = prog == p.rs_res
            && q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&w) == V9N_NT_RS_RES.registers
            && rs.mm.c == la.c
            && s9::cbuf_rs_add(&rs).as_ref().map(|c| &c[..]) == Some(cb);
        match (adds, on_add) {
            (true, true) => applied += 1,
            (true, false) => return Err(bad("fara g: un dW nu aduna (semn neaplicat)")),
            (false, true) => {
                return Err(bad(
                    "fara g: micro-lotul 0 aduna un dW (ar aduna peste pasul trecut)",
                ));
            }
            (false, false) => {}
        }
    }
    if !adds {
        if n_tab_add != 0 {
            return Err(bad(
                "fara g: micro-lotul 0 aduna sumele (ar aduna peste pasul trecut)",
            ));
        }
        return Ok(0);
    }
    if n_tab != 0 || n_tab_add != 1 {
        return Err(bad(
            "fara g: sumele nu aduna (colsum_tab vechi sau lipsa colsum_tab_add)",
        ));
    }
    let add = no_g_add_table(area, &sums)?;
    let want_cb = add
        .args(table)
        .and_then(|a| a.cbuf())
        .ok_or(bad("fara g: tabelul adunarii refuzat"))?;
    let c = tab_cb.ok_or(bad("fara g: colsum_tab_add fara cbuf"))?;
    if zone[c..c + want_cb.len()] != want_cb[..] {
        return Err(bad("fara g: colsum_tab_add nu citeste tabelul adunarii"));
    }
    if add.encode().as_deref() != Some(table_bytes) {
        return Err(bad("fara g: tabelul adunarii are o intrare care scrie"));
    }
    Ok(applied + sums.len())
}
