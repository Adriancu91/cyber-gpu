//! T358 (session 345, `docs/C-169_PAS_8BITI_PLAN.md` §43, C-169 **S5** study): the stage `q8:copie-greutati`, the
//! 144 launches (`q8_rows` + `q8_colmax` + `q8_cols_t` for each of the 48 Linear of #513) that remake the int8 copies
//! of the weights at the start of every step. The board MEASURED 3 852 us for them (os-558, `ciclu-auto-20261203-0405`,
//! the `--pas-q8-cap` row). CALCUL only: the shapes come from `q8_train::plan` on the P3p list, the bytes from the
//! programs' sources (`tools/nak/q8_rows.comp`, `q8_colmax.comp`, `q8_cols_t.comp` v2); nothing here runs on a board.

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, LOSS_SCALE_513, MixedLaunch, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;

/// `q8:copie-greutati` on the board, us per step (MEASURED, os-558 row 2; the group has no per-program split).
const MEASURED_US: f64 = 3_852.0;
/// The board's VRAM -> VRAM copy, traffic MB/s (MEASURED, same journal: 561 862 MB/s = read + write).
const COPY_TRAFFIC_MBS: f64 = 561_862.0;

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

fn list(bsz: usize) -> (Plan, Vec<MixedLaunch>) {
    let inputs: Vec<u32> = (0..(bsz * 512) as u32)
        .map(|i| (i * 7919) % 16_384)
        .collect();
    let base = VA + (1 << 30);
    let plan = Plan::new_tiles3(train::M513, bsz, 512, &inputs, base)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd();
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, LOSS_SCALE_513)
        .unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    (plan, l)
}

fn q8(plan: &Plan, l: &[MixedLaunch]) -> qt::Plan {
    let bytes = 4 * plan.n_params as u64;
    let base = up_mib(VA + (1 << 30) + plan.bytes());
    qt::plan(l, (plan.w, bytes), (plan.g, bytes), base).unwrap()
}

/// DRAM bytes of one way of remaking the copies (lower bound: every f32 read from DRAM once per pass, every int8 and
/// scale written once; the partial column maxima `part` = 4 * (n / 64) * k written and read once).
#[derive(Default, Debug, Clone, Copy)]
struct Bytes {
    read: u64,
    write: u64,
    launches: u64,
}

impl Bytes {
    fn total(&self) -> u64 {
        self.read + self.write
    }
    /// us at the board's copy traffic, scaled by today's efficiency `eff` (1 = the copy program's speed).
    fn us(&self, eff: f64) -> f64 {
        self.total() as f64 / (COPY_TRAFFIC_MBS * eff)
    }
}

/// S5-0 = today: `q8_rows` (read W, write q + n scales), `q8_colmax` (read W, write part), `q8_cols_t` (read W + part,
/// write qᵀ + k scales). S5-B = two programs: one pass reads W and writes q↔ + the n scales + part, the second reads
/// W + part and writes qᵀ + k scales. S5-A = the maxima taken inside `opt_step` (atomics), one pass reads W and writes
/// both int8 copies and both scale sets.
fn ways(w: &[qt::WeightCopy]) -> [Bytes; 3] {
    let mut out = [Bytes::default(); 3];
    for c in w {
        let (n, k) = (c.n as u64, c.k as u64);
        let e = n * k;
        let part = 4 * (n / 64) * k;
        let scales = 4 * (n + k);
        out[0].read += 4 * e + 4 * e + (4 * e + part);
        out[0].write += (e + 4 * n) + part + (e + 4 * k);
        out[0].launches += 3;
        out[1].read += 4 * e + (4 * e + part);
        out[1].write += (e + 4 * n + part) + (e + 4 * k);
        out[1].launches += 2;
        out[2].read += 4 * e + scales;
        out[2].write += 2 * e;
        out[2].launches += 1;
    }
    out
}

/// T358 C1–C4 (CALCUL): what the 144 launches touch, and the lower bounds of the three ways.
#[test]
fn t358_copie_greutati() {
    let mut first: Option<Vec<(u32, u32)>> = None;
    for bsz in [2usize, 6] {
        let (plan, l) = list(bsz);
        let p = q8(&plan, &l);
        // C1: 48 Linear, 3 launches each, the same shapes at every lot (the copies depend only on the weights).
        assert_eq!(p.weights.len(), 48, "C1: Linear");
        assert_eq!(p.weight_launches().unwrap().len(), 144, "C1: lansari");
        let shapes: Vec<(u32, u32)> = p.weights.iter().map(|w| (w.n, w.k)).collect();
        match &first {
            None => first = Some(shapes),
            Some(s) => assert_eq!(s, &shapes, "C1: aceleasi forme la lot 2 si 6"),
        }
    }
    let (plan, l) = list(6);
    let p = q8(&plan, &l);
    let per_layer: Vec<(u32, u32)> = p.weights[..4].iter().map(|w| (w.n, w.k)).collect();
    println!("T358 C1: formele unui strat (n, k) = {per_layer:?}");
    let elems: u64 = p.weights.iter().map(|w| w.n as u64 * w.k as u64).sum();
    assert_eq!(
        elems,
        12 * (2304 * 768 + 768 * 768 + 3072 * 768 + 768 * 3072)
    );
    println!(
        "T358 C1: 48 Linear, {elems} ponderi = {:.1} % din cei {} parametri",
        100.0 * elems as f64 / plan.n_params as f64,
        plan.n_params
    );

    // C2: every W lies inside the flat weight buffer; are the 48 matrices one contiguous block?
    let wend = plan.w + 4 * plan.n_params as u64;
    assert!(
        p.weights
            .iter()
            .all(|c| c.w >= plan.w && c.w + 4 * c.n as u64 * c.k as u64 <= wend)
    );
    let mut spans: Vec<(u64, u64)> = p
        .weights
        .iter()
        .map(|c| (c.w, c.w + 4 * c.n as u64 * c.k as u64))
        .collect();
    spans.sort();
    let gaps = spans.windows(2).filter(|s| s[0].1 != s[1].0).count();
    println!(
        "T358 C2: cele 48 de matrici in bufferul plat al greutatilor: {} bucati continue (intre ele: LayerNorm, bias-uri)",
        gaps + 1
    );

    // C3: the bytes of the three ways and today's efficiency.
    let [now, b, a] = ways(&p.weights);
    let floor_now = now.us(1.0);
    let eff = floor_now / MEASURED_US;
    println!(
        "T358 C3: azi {} lansari, {:.0} MB -> minim {:.0} us la viteza copierii; masurat {:.0} us => eficienta {:.2}",
        now.launches,
        now.total() as f64 / 1e6,
        floor_now,
        MEASURED_US,
        eff
    );
    assert_eq!(now.launches, 144);
    assert!(
        (1_150e6..1_250e6).contains(&(now.total() as f64)),
        "C3: ~1,2 GB azi"
    );
    assert!((0.45..0.65).contains(&eff), "C3: eficienta azi");
    for (name, w) in [("S5-B (2 programe)", b), ("S5-A (maximele in opt_step)", a)] {
        println!(
            "T358 C3: {name}: {} lansari, {:.0} MB -> {:.0} us la eficienta de azi, {:.0} us la viteza copierii; castig {:.0}..{:.0} us",
            w.launches,
            w.total() as f64 / 1e6,
            w.us(eff),
            w.us(1.0),
            MEASURED_US - w.us(eff),
            MEASURED_US - w.us(1.0),
        );
    }
    assert_eq!((b.launches, a.launches), (96, 48));
    assert!(
        b.total() * 10 < now.total() * 8,
        "C3: S5-B taie peste 20 % din octeti"
    );
    assert!(a.total() * 2 < now.total(), "C3: S5-A taie peste jumatate");

    // C4: the scales of the two copies are exactly the maxima the opt_step pass already touches (order-free max).
    let scales: u64 = p.weights.iter().map(|w| (w.n + w.k) as u64).sum();
    println!(
        "T358 C4: {scales} scari (randuri + coloane) pe pas, {} B",
        4 * scales
    );
    assert_eq!(
        scales,
        12 * (2304 + 768 + 768 + 768 + 3072 + 768 + 768 + 3072)
    );
}
