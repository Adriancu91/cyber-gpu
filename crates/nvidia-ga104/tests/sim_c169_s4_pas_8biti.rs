//! T337 (session 324, `docs/C-169_PAS_8BITI_PLAN.md` §18, C-169 **S4a**): `nvidia_ga104::q8_train::plan` on the P3p
//! step list — the 144 products of the four Linear, the 24 LayerNorms that become `ln_fwd_q8`, the kept int8 copies
//! of the weights and the scratch. CALCUL only: nothing is sent anywhere, nothing here reached a board.

use gpu_compute::train::{self, AdamW, Arch, Recipe};
use nvidia_ga104::q8_linear::Product;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, LOSS_SCALE_513, MixedLaunch, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;

/// The mini model of T331 (2 layers, c = 128): every shape is a multiple of the int8 programs' blocks.
const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 64,
    n_emb: 128,
    heads: 2,
    layers: 2,
};

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

/// The P3p list of one step (as `list_513` in `sim_c168_p3_treapta_pe_lansare.rs`).
fn list(arch: Arch, bsz: usize, len: usize, mm_tile: bool) -> (Plan, Vec<MixedLaunch>) {
    let inputs: Vec<u32> = (0..(bsz * len) as u32)
        .map(|i| (i * 7919) % 16_384)
        .collect();
    let base = VA + (1 << 30);
    let p = Plan::new_tiles3(arch, bsz, len, &inputs, base).unwrap();
    let p = if mm_tile { p.with_mm_tile() } else { p };
    let plan = p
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

/// R1–R5 on one list: what was found, the launches, the memory. Returns the line printed for the note.
fn check(name: &str, layers: usize, plan: &Plan, l: &[MixedLaunch]) -> String {
    let p = q8(plan, l);
    let count = |pr: Product| p.jobs.iter().filter(|f| f.product == pr).count();
    // R1
    assert_eq!(p.jobs.len(), 12 * layers, "R1 {name}: produsele");
    assert_eq!(
        (count(Product::Fwd), count(Product::Dx), count(Product::Dw)),
        (4 * layers, 4 * layers, 4 * layers),
        "R1 {name}"
    );
    assert_eq!(p.lns.len(), 2 * layers, "R1 {name}: ln1 + ln2");
    assert_eq!(p.left, 0, "R1 {name}: nimic lasat");
    for j in &p.lns {
        assert_eq!(
            l[j.index].tag(),
            match l[j.product].tag() {
                "inainte:qkv" => "inainte:ln1",
                _ => "inainte:ln2",
            }
        );
        assert_eq!(j.product, j.index + 1, "R1: ln chiar inaintea produsului");
    }
    let tails = |t: nvidia_ga104::mm_s8_v9::Tail| {
        p.jobs
            .iter()
            .filter(|f| f.tail.is_some_and(|x| x.0 == t))
            .count()
    };
    use nvidia_ga104::mm_s8_v9::Tail;
    assert_eq!(
        (
            tails(Tail::Res),
            tails(Tail::GeluFwd),
            tails(Tail::GeluBack)
        ),
        (2 * layers, layers, layers),
        "R1 {name}: cozile"
    );
    // R3
    assert_eq!(
        (p.tied_dx, p.tied_dw),
        (4 * layers, 4 * layers),
        "R3 {name}"
    );
    assert_eq!(p.weights.len(), 4 * layers);
    for w in &p.weights {
        for pr in [Product::Fwd, Product::Dx, Product::Dw] {
            assert!(
                p.jobs
                    .iter()
                    .any(|f| f.layer == w.layer && f.linear == w.linear && f.product == pr),
                "R3 {name}: fiecare Linear are cele trei produse"
            );
        }
    }
    // R2: every launch comes out; the product programs are the ones the tails ask for.
    let wl = p.weight_launches().expect("R2: copiile greutatilor");
    assert_eq!(wl.len(), 3 * p.weights.len());
    let mut added = wl.len();
    let mut names = std::collections::BTreeMap::<&str, usize>::new();
    for j in 0..p.jobs.len() {
        let v = p.job_launches(j).expect("R2: lansarile produsului");
        added += v.len() - 1;
        *names.entry(v.last().unwrap().name).or_default() += 1;
        for x in &v[..v.len() - 1] {
            assert!(
                x.name.starts_with("q8_"),
                "R2: inainte de produs doar rotunjiri"
            );
        }
    }
    for i in 0..p.lns.len() {
        assert_eq!(p.ln_launch(i).unwrap().name, "ln_fwd_q8");
    }
    assert_eq!(names.values().sum::<usize>(), 12 * layers);
    assert_eq!(
        names.get("mm_s8_v9n_nt_rs_res"),
        Some(&(2 * layers)),
        "{names:?}"
    );
    assert_eq!(
        names.get("mm_s8_v9n_nt_rs_geluf"),
        Some(&layers),
        "{names:?}"
    );
    assert_eq!(
        names.get("mm_s8_v9n_nt_rs_gelu"),
        Some(&layers),
        "{names:?}"
    );
    assert_eq!(
        names.get("mm_s8_v9n_nt_rs"),
        Some(&(8 * layers)),
        "{names:?}"
    );
    // R4
    assert_eq!(added, p.added_launches());
    assert_eq!(
        p.added_launches(),
        34 * layers,
        "R4 {name}: 22 + 12 pe strat"
    );
    // R5: the kept copies = 2 bytes per weight of the four Linear (+ the scales, 256-aligned).
    let n_lin: u64 = p
        .weights
        .iter()
        .map(|w| u64::from(w.n) * u64::from(w.k))
        .sum();
    assert!(p.weight_bytes >= 2 * n_lin && p.weight_bytes < 2 * n_lin + (1 << 20));
    let s = p.scratch;
    let scratch = s.qa_bytes + s.sa_bytes + s.qb_bytes + s.sb_bytes + s.part_bytes;
    format!(
        "{name}: {} produse ({} inainte, {} dX, {} dW), {} ln_fwd_q8, lasate {}, cozi {}/{}/{}, +{} lansari ({} + {} = {}), copiile greutatilor {:.1} MB, zona de lucru {:.2} MB (qa {:.2}, qb {:.2}, part {:.3}), total {:.1} MB",
        p.jobs.len(),
        count(Product::Fwd),
        count(Product::Dx),
        count(Product::Dw),
        p.lns.len(),
        p.left,
        tails(Tail::Res),
        tails(Tail::GeluFwd),
        tails(Tail::GeluBack),
        p.added_launches(),
        l.len(),
        p.added_launches(),
        l.len() + p.added_launches(),
        p.weight_bytes as f64 / 1e6,
        scratch as f64 / 1e6,
        s.qa_bytes as f64 / 1e6,
        s.qb_bytes as f64 / 1e6,
        s.part_bytes as f64 / 1e6,
        p.bytes as f64 / 1e6,
    )
}

/// T337 R1–R5, CALCUL: #513 at lot 2, 6 and 12 and the mini model.
#[test]
fn t337_r1_r5() {
    let mut lines = Vec::new();
    for bsz in [2usize, 6, 12] {
        let (plan, l) = list(train::M513, bsz, 512, true);
        lines.push(check(&format!("#513 lot {bsz}"), 12, &plan, &l));
        if bsz == 6 {
            // R5 at lot 6: the copies = 2 × 84 934 656 B + the scales 12 × 4 × (n + k) of the four Linear = 589 824 B
            // (predicted ~0.2 MB: missed, §19), the scratch 19–20 MB, all < 200 MB.
            let p = q8(&plan, &l);
            assert_eq!(p.weight_bytes, 2 * 84_934_656 + 589_824);
            let s = p.scratch;
            let scratch = s.qa_bytes + s.sa_bytes + s.qb_bytes + s.sb_bytes + s.part_bytes;
            assert!((19_000_000..20_000_000).contains(&scratch), "{scratch}");
            assert!(p.bytes < 200_000_000);
        }
    }
    let (plan, l) = list(MINI, 2, 64, false);
    lines.push(check("mini", 2, &plan, &l));
    for x in &lines {
        println!("kt c337 {x}");
    }
}

/// T337 R6: refusals. A bad base is an error (nothing planned); a product an int8 program refuses stays as it is.
#[test]
fn t337_r6_refusals() {
    let (plan, l) = list(train::M513, 2, 512, true);
    let bytes = 4 * plan.n_params as u64;
    let w = (plan.w, bytes);
    let g = (plan.g, bytes);
    let base = up_mib(VA + (1 << 30) + plan.bytes());
    assert!(qt::plan(&l, w, g, 0).is_err());
    assert!(qt::plan(&l, w, g, base + 128).is_err(), "baza nealiniata");
    assert!(qt::plan(&l, w, g, plan.w).is_err(), "peste greutati");
    assert!(qt::plan(&l, w, g, plan.g).is_err(), "peste gradient");
    // a buffer of the step inside the area (the first product's output) → error
    let first = qt::plan(&l, w, g, base).unwrap();
    let out0 = first.jobs[0].out & !0xff;
    assert!(
        qt::plan(&l, w, g, out0).is_err(),
        "peste un buffer al pasului"
    );
    // a dX whose C is not 16-aligned: `mm_s8_v9n_nt_rs` refuses it → left, the rest planned
    let mut bad = l.clone();
    let i = bad.iter().position(|x| x.tag() == "inapoi:out-dX").unwrap();
    if let MixedLaunch::Tc { args, .. } = &mut bad[i] {
        args.c += 4;
    }
    let p = qt::plan(&bad, w, g, base).unwrap();
    assert_eq!((p.jobs.len(), p.left), (143, 1));
    assert!(p.jobs.iter().all(|f| f.index != i));
    // a forward whose W is outside the weights: its Linear gets no copy → its three products stay
    let mut bad = l.clone();
    let i = bad.iter().position(|x| x.tag() == "inainte:qkv").unwrap();
    if let MixedLaunch::Tc { args, .. } = &mut bad[i] {
        args.b = plan.g;
    }
    let p = qt::plan(&bad, w, g, base).unwrap();
    assert_eq!((p.jobs.len(), p.left, p.weights.len()), (141, 3, 47));
    assert_eq!(p.lns.len(), 23, "ln1-ul acelui qkv ramane ln_fwd");
    println!(
        "kt c337 R6: 0 / nealiniata / peste greutati / peste gradient / peste un buffer = eroare; dX cu C nealiniat = lasat (143 + 1); qkv cu W in afara greutatilor = Linear-ul intreg lasat (141 + 3, 47 copii, 23 ln_fwd_q8)"
    );
}
