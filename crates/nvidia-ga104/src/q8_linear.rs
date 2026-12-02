//! C-169 S2 (`docs/C-169_PAS_8BITI_PLAN.md` §17, session 323): the exact, ordered launch list of one int8 Linear
//! product — forward, dX or dW — built from the programs that already exist ([`crate::q8_step`] and
//! [`crate::mm_s8_v9`]), so the OS can bind the S2 board row (and, later, the 8-bit step) without rebuilding the
//! order, the transposed copies and the scale vectors by hand.
//!
//! Two endings of the product:
//! - [`Ending::Chain`]: `mm_s8_v9n_nt` (int32) then `q8_rescale` in place — the S1 chain (15 launches per Linear);
//! - [`Ending::Fused`]: `mm_s8_v9n_nt_rs` (S3a, scale + bias in the ending, f32) — 12 launches per Linear.
//!
//! Both give the same bits as `gpu_compute::q8_step::linear_*` (Kronos A, F32) in SIMULARE (T336). Only additions to
//! the crate; nothing here touches a register of the board, and nothing here has run on a board.

use crate::mm_s8_v9::{self as s9, RsArgs, V9N_NT, V9N_NT_RS};
use crate::mm_tc as tc;
use crate::q8_step::{
    self as p8, COLMAX, COLS_T, ColmaxArgs, ColsTArgs, RESCALE, ROWS, RescaleArgs, RowsArgs,
};
use crate::qmd::SharedMemory;

/// Which of the three products of `y = x·Wᵀ + b` (x [t, k], W [n, k], dY [t, n]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    /// Y [t, n] = Xq↔ · Wq↔ᵀ (+ bias): Kronos Q1.
    Fwd,
    /// dX [t, k] = dYq↔ · (Wq↕ᵀ)ᵀ: Kronos Q2.
    Dx,
    /// dW [n, k] = dYq↕ᵀ · (Xq↕ᵀ)ᵀ (the tokens are summed): Kronos Q3.
    Dw,
}

/// How the product ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// `mm_s8_v9n_nt` then `q8_rescale` (two launches; `out` holds int32 between them).
    Chain,
    /// `mm_s8_v9n_nt_rs` (one launch, f32 straight into `out`).
    Fused,
}

/// The buffers of one Linear (GPU virtual addresses). `bias` = 0: no bias (only [`Product::Fwd`] uses it).
/// `qa`, `qb`, `sa`, `sb`, `part` are scratch, reused by every product; `out` receives the f32 result.
/// Sizes: [`Sizes::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bufs {
    pub x: u64,
    pub w: u64,
    pub dy: u64,
    pub bias: u64,
    pub qa: u64,
    pub qb: u64,
    pub sa: u64,
    pub sb: u64,
    pub part: u64,
    pub out: u64,
}

/// The shape of one Linear: `t` tokens, `k` inputs, `n` outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub t: u32,
    pub k: u32,
    pub n: u32,
}

/// Bytes each scratch buffer needs so that all three products of a [`Shape`] fit (CALCUL).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub qa: u64,
    pub qb: u64,
    pub sa: u64,
    pub sb: u64,
    pub part: u64,
    pub out: u64,
}

impl Sizes {
    pub fn of(s: Shape) -> Sizes {
        let (t, k, n) = (s.t as u64, s.k as u64, s.n as u64);
        let tile = p8::TILE as u64;
        Sizes {
            // fwd t·k, dX t·n, dW n·t (int8)
            qa: t * k.max(n),
            // fwd n·k, dX k·n, dW k·t
            qb: k * n.max(t),
            // fwd t, dX t, dW n (f32)
            sa: 4 * t.max(n),
            // fwd n, dX k, dW k
            sb: 4 * n.max(k),
            // dX: W [n, k] → n/64 · k; dW: dY [t, n] → t/64 · n, X [t, k] → t/64 · k
            part: 4 * ((n / tile) * k).max((t / tile) * n.max(k)),
            // fwd t·n, dX t·k, dW n·k (f32 / int32)
            out: 4 * (t * n).max(t * k).max(n * k),
        }
    }
}

/// One launch: the program, its constant buffer 0 (push constants at 0x700), grid, block and what goes in the QMD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    /// Program name (for the timing row: `kt q8 <name> ...`).
    pub name: &'static str,
    pub code: &'static [u8],
    pub sha256: &'static str,
    pub registers: u32,
    pub shared: SharedMemory,
    /// The 100 KiB shared-memory step (`qmd::SM_CONFIG_STEP_100K`), as `mm_s8_v9n_nt` ran in os-531; `false` =
    /// the program's own (smallest) step.
    pub step_100k: bool,
    pub cbuf: [u8; p8::CBUF_BYTES],
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

/// The launches of one product, in order (at most 6: dW with the chain ending).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launches {
    items: [Option<Launch>; MAX_LAUNCHES],
    len: usize,
}

/// dW with [`Ending::Chain`]: `q8_colmax` + `q8_cols_t` twice, the product, the scale.
pub const MAX_LAUNCHES: usize = 6;

impl Launches {
    fn new() -> Launches {
        Launches {
            items: [None; MAX_LAUNCHES],
            len: 0,
        }
    }
    fn push(&mut self, l: Launch) {
        self.items[self.len] = Some(l);
        self.len += 1;
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn iter(&self) -> impl Iterator<Item = &Launch> {
        self.items[..self.len].iter().flatten()
    }
}

/// How many launches a product takes (CALCUL; [`launches`] gives exactly this many when it fits).
pub const fn count(p: Product, e: Ending) -> usize {
    let round = match p {
        Product::Fwd => 2, // ROWS(X) + ROWS(W)
        Product::Dx => 3,  // ROWS(dY) + COLMAX/COLS_T(W)
        Product::Dw => 4,  // COLMAX/COLS_T(dY) + COLMAX/COLS_T(X)
    };
    round
        + match e {
            Ending::Chain => 2,
            Ending::Fused => 1,
        }
}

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

fn rows(x: u64, q: u64, s: u64, rows: u32, cols: u32) -> Option<Launch> {
    let a = RowsArgs {
        x,
        q,
        s,
        rows,
        cols,
    };
    small(&ROWS, a.cbuf(), a.grid())
}

fn cols_t(l: &mut Launches, x: u64, part: u64, q: u64, s: u64, rows: u32, cols: u32) -> Option<()> {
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
    // both refused or both taken: COLS_T's conditions include COLMAX's
    let a = small(&COLMAX, m.cbuf(), m.grid())?;
    let b = small(&COLS_T, t.cbuf(), t.grid())?;
    l.push(a);
    l.push(b);
    Some(())
}

/// The product qa [m, kk] · qb [nn, kk]ᵀ, scaled by sa [m] / sb [nn] (+ bias [nn]), into `out` as f32.
fn product(
    l: &mut Launches,
    b: &Bufs,
    e: Ending,
    m: u32,
    nn: u32,
    kk: u32,
    bias: u64,
) -> Option<()> {
    match e {
        Ending::Chain => {
            let a = tc::Args {
                a: b.qa,
                b: b.qb,
                c: b.out,
                bias: 0,
                m,
                n: nn,
                k: kk,
                flags: tc::TB,
            };
            // the int32 sum must stay exact: same K limit as the fused ending
            if kk as usize > gpu_compute::q8_step::MAX_K {
                return None;
            }
            let mm = Launch {
                name: V9N_NT.name,
                code: V9N_NT.code,
                sha256: V9N_NT.sha256,
                registers: V9N_NT.registers,
                shared: V9N_NT.shared(),
                step_100k: true,
                cbuf: s9::cbuf(&V9N_NT, &a)?,
                grid: V9N_NT.grid(&a),
                block: V9N_NT.block(),
            };
            let r = RescaleArgs {
                p: b.out,
                sa: b.sa,
                sb: b.sb,
                bias,
                m,
                n: nn,
            };
            // RESCALE reads sb as scalars; the fused ending reads it as vec4: ask the same of both
            if !b.sb.is_multiple_of(16) || b.sa == 0 || b.sb == 0 {
                return None;
            }
            let rs = small(&RESCALE, r.cbuf(), r.grid())?;
            l.push(mm);
            l.push(rs);
        }
        Ending::Fused => {
            let r = RsArgs {
                mm: tc::Args {
                    a: b.qa,
                    b: b.qb,
                    c: b.out,
                    bias,
                    m,
                    n: nn,
                    k: kk,
                    flags: if bias != 0 { tc::TB | tc::BIAS } else { tc::TB },
                },
                sa: b.sa,
                sb: b.sb,
            };
            l.push(Launch {
                name: V9N_NT_RS.name,
                code: V9N_NT_RS.code,
                sha256: V9N_NT_RS.sha256,
                registers: V9N_NT_RS.registers,
                shared: V9N_NT_RS.shared(),
                step_100k: true,
                cbuf: s9::cbuf_rs(&V9N_NT_RS, &r)?,
                grid: V9N_NT_RS.grid(&r.mm),
                block: V9N_NT_RS.block(),
            });
        }
    }
    Some(())
}

/// The scratch buffers must not overlap each other, the inputs or `out` (CALCUL with [`Sizes::of`]).
fn apart(b: &Bufs, s: Shape) -> bool {
    let z = Sizes::of(s);
    let (t, k, n) = (s.t as u64, s.k as u64, s.n as u64);
    let mut r = [
        (b.x, 4 * t * k),
        (b.w, 4 * n * k),
        (b.dy, 4 * t * n),
        (b.bias, if b.bias != 0 { 4 * n } else { 0 }),
        (b.qa, z.qa),
        (b.qb, z.qb),
        (b.sa, z.sa),
        (b.sb, z.sb),
        (b.part, z.part),
        (b.out, z.out),
    ];
    r.sort_unstable_by_key(|&(a, _)| a);
    r.iter().all(|&(a, len)| len == 0 || a != 0)
        && r.windows(2).all(|w| {
            let (a0, l0) = w[0];
            let (a1, _) = w[1];
            l0 == 0 || a0.checked_add(l0).is_some_and(|end| end <= a1)
        })
}

/// The ordered launches of one product of the Linear `s` with buffers `b`, or `None` when any piece refuses
/// (alignment, shape, overlapping buffers) — then nothing is to be launched.
///
/// Order, as T323 / T326 ran them:
/// - `Fwd`: `q8_rows`(X → qa, sa), `q8_rows`(W → qb, sb), product (t × n × k, + bias);
/// - `Dx`: `q8_rows`(dY → qa, sa), `q8_colmax` + `q8_cols_t`(W → qb [k, n], sb), product (t × k × n);
/// - `Dw`: `q8_colmax` + `q8_cols_t`(dY → qa [n, t], sa), the same (X → qb [k, t], sb), product (n × k × t).
pub fn launches(p: Product, e: Ending, s: Shape, b: &Bufs) -> Option<Launches> {
    if !apart(b, s) {
        return None;
    }
    let (t, k, n) = (s.t, s.k, s.n);
    let mut l = Launches::new();
    match p {
        Product::Fwd => {
            let a = rows(b.x, b.qa, b.sa, t, k)?;
            let w = rows(b.w, b.qb, b.sb, n, k)?;
            l.push(a);
            l.push(w);
            product(&mut l, b, e, t, n, k, b.bias)?;
        }
        Product::Dx => {
            let a = rows(b.dy, b.qa, b.sa, t, n)?;
            l.push(a);
            cols_t(&mut l, b.w, b.part, b.qb, b.sb, n, k)?;
            product(&mut l, b, e, t, k, n, 0)?;
        }
        Product::Dw => {
            cols_t(&mut l, b.dy, b.part, b.qa, b.sa, t, n)?;
            cols_t(&mut l, b.x, b.part, b.qb, b.sb, t, k)?;
            product(&mut l, b, e, n, k, t, 0)?;
        }
    }
    debug_assert_eq!(l.len(), count(p, e));
    Some(l)
}

/// C-169 S2b: `l` with [`p8::COLS_T_V2`] in place of [`COLS_T`] (same constants, grid and block; only the code and
/// its shared memory change). Any other launch is returned as it is.
pub fn with_cols_t_v2(l: Launch) -> Launch {
    if l.code == COLS_T.code {
        Launch {
            name: p8::COLS_T_V2.name,
            code: p8::COLS_T_V2.code,
            sha256: p8::COLS_T_V2.sha256,
            registers: p8::COLS_T_V2.registers,
            shared: p8::COLS_T_V2.shared,
            ..l
        }
    } else {
        l
    }
}

/// [`launches`] with every `q8_cols_t` on [`p8::COLS_T_V2`] (C-169 S2b): the same list, the same bits.
pub fn launches_cols_t_v2(p: Product, e: Ending, s: Shape, b: &Bufs) -> Option<Launches> {
    let mut l = launches(p, e, s, b)?;
    for x in l.items.iter_mut().flatten() {
        *x = with_cols_t_v2(*x);
    }
    Some(l)
}

/// C-169 S2c: `l` with [`p8::COLS_T_V3`] in place of [`COLS_T`] (or of [`p8::COLS_T_V2`]): same constants, grid and
/// block; only the code, its registers and its shared memory change. Any other launch is returned as it is.
pub fn with_cols_t_v3(l: Launch) -> Launch {
    if l.code == COLS_T.code || l.code == p8::COLS_T_V2.code {
        Launch {
            name: p8::COLS_T_V3.name,
            code: p8::COLS_T_V3.code,
            sha256: p8::COLS_T_V3.sha256,
            registers: p8::COLS_T_V3.registers,
            shared: p8::COLS_T_V3.shared,
            ..l
        }
    } else {
        l
    }
}

/// [`launches`] with every `q8_cols_t` on [`p8::COLS_T_V3`] (C-169 S2c): the same list, the same bits.
pub fn launches_cols_t_v3(p: Product, e: Ending, s: Shape, b: &Bufs) -> Option<Launches> {
    let mut l = launches(p, e, s, b)?;
    for x in l.items.iter_mut().flatten() {
        *x = with_cols_t_v3(*x);
    }
    Some(l)
}

/// The three Linears of the S2 row at lot 6 of #513 (t = 3 072 tokens, CALCUL from `train_step::layer_forward`):
/// `qkv`, `fc` (MLP up) and `proj` (MLP down). `out` (768 × 768) is the smallest; it is left out of the row.
pub const S2_SHAPES: [(&str, Shape); 3] = [
    (
        "qkv",
        Shape {
            t: 3072,
            k: 768,
            n: 2304,
        },
    ),
    (
        "fc",
        Shape {
            t: 3072,
            k: 768,
            n: 3072,
        },
    ),
    (
        "proj",
        Shape {
            t: 3072,
            k: 3072,
            n: 768,
        },
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 26;

    fn bufs() -> Bufs {
        Bufs {
            x: MB,
            w: 2 * MB,
            dy: 3 * MB,
            bias: 4 * MB,
            qa: 5 * MB,
            qb: 6 * MB,
            sa: 7 * MB,
            sb: 7 * MB + (1 << 20),
            part: 8 * MB,
            out: 9 * MB,
        }
    }

    #[test]
    fn counts_and_order() {
        for (_, s) in S2_SHAPES {
            let mut total = [0usize; 2];
            for (i, e) in [Ending::Chain, Ending::Fused].into_iter().enumerate() {
                for p in [Product::Fwd, Product::Dx, Product::Dw] {
                    let l = launches(p, e, s, &bufs()).unwrap();
                    assert_eq!(l.len(), count(p, e));
                    total[i] += l.len();
                    let last = l.iter().last().unwrap();
                    assert_eq!(
                        last.name,
                        if e == Ending::Chain {
                            "q8_rescale"
                        } else {
                            "mm_s8_v9n_nt_rs"
                        }
                    );
                }
            }
            assert_eq!(total, [15, 12]);
        }
    }

    #[test]
    fn sizes_of_the_s2_shapes() {
        // qkv at lot 6: the largest int8 copy is 3 072 × 2 304 (dX: dY per row) = 7 077 888 B
        let z = Sizes::of(S2_SHAPES[0].1);
        assert_eq!(z.qa, 3072 * 2304);
        assert_eq!(z.qb, 768 * 3072);
        assert_eq!(z.out, 4 * 3072 * 2304);
        // the scratch of the largest Linear stays far under the 7 GiB of the board
        let worst: u64 = S2_SHAPES
            .iter()
            .map(|&(_, s)| {
                let z = Sizes::of(s);
                z.qa + z.qb + z.sa + z.sb + z.part + z.out
            })
            .max()
            .unwrap();
        assert!(worst < 64 << 20, "{worst}");
    }

    #[test]
    fn refusals() {
        let s = S2_SHAPES[0].1;
        // overlapping scratch
        let mut b = bufs();
        b.qb = b.qa + 16;
        assert!(launches(Product::Fwd, Ending::Fused, s, &b).is_none());
        // sb not at 16 bytes (the fused ending reads it as vec4; the chain asks the same)
        let mut b = bufs();
        b.sb += 4;
        for e in [Ending::Chain, Ending::Fused] {
            assert!(launches(Product::Fwd, e, s, &b).is_none());
        }
        // t not a multiple of 128 (the product's rows), nor of 64 (dW's transposed copies)
        let bad = Shape { t: 3008 + 32, ..s };
        for p in [Product::Fwd, Product::Dx, Product::Dw] {
            assert!(launches(p, Ending::Chain, bad, &bufs()).is_none());
        }
        // a zero address
        let mut b = bufs();
        b.part = 0;
        assert!(launches(Product::Dx, Ending::Chain, s, &b).is_none());
    }
}
