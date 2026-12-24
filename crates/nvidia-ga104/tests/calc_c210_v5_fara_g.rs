//! T509 (C-210 VITEZA nr. 5, COADA nr. 21b step 4a, session 492; plan and predictions V5-17 … V5-20 in
//! `docs/C-210_V5_ADUNAREA_IN_COADA.md` §4, written before this file): variant A — `g` holds the sum of the
//! micro-batches, a small `tab` holds the token table's partial; the map of who writes / reads `g` on the #513 lot 6
//! step, the memory, the rewriting of the lists before `finish`, the refusals.
//!
//! CALCUL only: nothing runs, nothing is simulated, nothing goes to a board. The step is not complete until step 4b
//! (the dW products and the column sums switched to "add" in the `finish_*` stages).
use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::grad_accum::{self as ga, Accum, NoG, NoGRole, opt_start};
use nvidia_ga104::train_step::{self as ts, LOSS_SCALE_513, MixedLaunch, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;

/// The #513 plan of `calc_c168_v10_f0::list_513` (P5d: the OS's step), batch `bsz` × 512.
fn plan_513(bsz: usize) -> Plan {
    let inputs: Vec<u32> = (0..bsz as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(train::M513, bsz, 512, &inputs, VA + (1 << 30))
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn opt() -> AdamW {
    AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1)
}

/// The step's list as the OS sends it (the attention on the tensor cores), step 1.
fn list_513(plan: &Plan) -> Vec<MixedLaunch> {
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt(), 1, LOSS_SCALE_513)
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// A launch's bytes as the board would see them (debug form: program, arguments, grid, tag).
fn same(a: &MixedLaunch, b: &MixedLaunch) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

#[test]
fn t509a_map_513() {
    let plan = plan_513(6);
    let l = list_513(&plan);
    let m = ga::no_g_map(&l, plan.g, plan.n_params).unwrap();
    let counts = [
        (NoGRole::Dw, 48),
        (NoGRole::ColSum, 98),
        (NoGRole::HeadDw, 1),
        (NoGRole::EmbPos, 1),
        (NoGRole::EmbTok, 1),
        (NoGRole::Reader, 2),
    ];
    for (r, n) in counts {
        assert_eq!(m.count(r), n, "V5-17: {r:?}");
    }
    let all = 4 * plan.n_params as u64;
    eprintln!(
        "kt c509a CALCUL: #513 lot 6: {} lansari, {} numesc g; acoperit {} din {} B ({:.4} %); tabelul {} B",
        l.len(),
        m.roles.iter().filter(|r| r.is_some()).count(),
        m.covered,
        all,
        100.0 * m.covered as f64 / all as f64,
        m.table.1
    );
    assert_eq!(m.covered, all, "V5-17: producatorii acopera tot g");
    assert_eq!(m.add_mask().iter().filter(|x| **x).count(), 146);
}

#[test]
fn t509b_memory() {
    let plan = plan_513(6);
    let l = list_513(&plan);
    let m = ga::no_g_map(&l, plan.g, plan.n_params).unwrap();
    let ng = NoG::new(&plan, 4, &m).unwrap();
    assert_eq!(
        ng.extra_bytes(),
        50_331_648,
        "V5-18: tab = 16 384 x 768 x 4"
    );
    assert_eq!(m.table.1, 16_384 * 768 * 4);
    let saved = ng.saved_vs_accum(&plan);
    assert_eq!(saved, 341_796_864, "V5-18");
    let acc = Accum::new(&plan, 4).unwrap();
    assert_eq!(acc.extra_bytes() - ng.extra_bytes(), saved);
    assert_eq!(
        (ng.tab, acc.acc),
        (acc.acc, ng.tab),
        "tab sta unde statea acc"
    );
    eprintln!(
        "kt c509b CALCUL: n = 4: acc {} B, tab {} B, castig {} B = {:.2} MiB",
        acc.extra_bytes(),
        ng.extra_bytes(),
        saved,
        saved as f64 / (1u64 << 20) as f64
    );
    assert_eq!(NoG::new(&plan, 1, &m).unwrap().saved_vs_accum(&plan), 0);
}

#[test]
fn t509c_lists() {
    let plan = plan_513(6);
    let (opt, s) = (opt(), LOSS_SCALE_513);
    let n = 4;
    let full = plan
        .step_mixed_accum(Recipe::AdamW513, &opt, 3, s, n)
        .unwrap();
    let m = ga::no_g_map(&full, plan.g, plan.n_params).unwrap();
    let ng = NoG::new(&plan, n, &m).unwrap();
    let acc = Accum::new(&plan, n).unwrap();
    let cut = opt_start(&full).unwrap();
    // i = 0: today's shared-zones list (writes g), without the copy acc = g
    let (l0, k0) = ng.micro(&plan, 0, Recipe::AdamW513, &opt, 3, s).unwrap();
    let t0 = acc
        .micro_mixed_shared(&plan, 0, Recipe::AdamW513, &opt, 3, s)
        .unwrap();
    assert_eq!(l0.len(), t0.len());
    assert!(l0.iter().zip(&t0).all(|(a, b)| same(a, b)), "V5-19: i = 0");
    assert!(k0.iter().all(|x| !*x));
    for i in 1..n {
        let (li, ki) = ng.micro(&plan, i, Recipe::AdamW513, &opt, 3, s).unwrap();
        assert_eq!(li.len(), ki.len());
        let changed: Vec<&str> = li[..cut]
            .iter()
            .zip(&full[..cut])
            .filter(|(a, b)| !same(a, b))
            .map(|(a, _)| a.tag())
            .collect();
        let mut sorted = changed.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            ["inapoi:cap-dW", "inapoi:pozitii", "inapoi:simboluri"],
            "V5-19: i = {i}: exact 3 lansari schimbate"
        );
        assert_eq!(li[cut].tag(), "adunare:tabel", "V5-19: vadd pe tabel");
        assert_eq!(ki.iter().filter(|x| **x).count(), 146, "V5-19: semnele");
        assert_eq!(ki[..cut], m.add_mask()[..cut], "semnele = harta");
        if i + 1 == n {
            assert_eq!(li.len(), full.len() + 1);
            let today = acc
                .micro_mixed_shared(&plan, i, Recipe::AdamW513, &opt, 3, s)
                .unwrap();
            let opt_today = &today[today.len() - (full.len() - cut)..];
            assert!(
                li[cut + 1..].iter().zip(opt_today).all(|(a, b)| same(a, b)),
                "V5-19: optimizatorul de azi"
            );
        } else {
            assert_eq!(li.len(), cut + 1);
        }
    }
    let one = NoG::new(&plan, 1, &m).unwrap();
    let (l1, _) = one.micro(&plan, 0, Recipe::AdamW513, &opt, 3, s).unwrap();
    let st = plan.step_mixed(Recipe::AdamW513, &opt, 3, s).unwrap();
    assert!(
        l1.len() == st.len() && l1.iter().zip(&st).all(|(a, b)| same(a, b)),
        "V5-19: n = 1"
    );
    eprintln!(
        "kt c509c CALCUL: n = 4: {cut} lansari inainte de optimizator; la 1-3: 3 schimbate + 1 vadd pe tabel, 146 de semne pentru finish (4b)"
    );
}

#[test]
fn t509d_refusals() {
    let plan = plan_513(6);
    let l = list_513(&plan);
    let (g, np) = (plan.g, plan.n_params);
    let cut = opt_start(&l).unwrap();
    let err = |x: &[MixedLaunch]| ga::no_g_map(x, g, np).is_err();
    // an extra launch that names g with no role (a vadd into g)
    let mut a = l.clone();
    a.insert(
        cut,
        MixedLaunch::Std(Plan::vadd_launch((g, g, g), 64, "adunare:acc").unwrap()),
    );
    assert!(err(&a), "V5-20: fara rol");
    // a producer after the optimizer
    let dw = l
        .iter()
        .position(|x| ga::no_g_role(x) == Some(NoGRole::Dw))
        .unwrap();
    let mut b = l.clone();
    let x = b.remove(dw);
    b.push(x);
    assert!(err(&b), "V5-20: producator dupa optimizator");
    // two written ranges that overlap: the same dW twice
    let mut c = l.clone();
    c.insert(dw, l[dw].clone());
    assert!(err(&c), "V5-20: suprapunere");
    // simboluri outside the head's table
    let tok = l
        .iter()
        .position(|x| ga::no_g_role(x) == Some(NoGRole::EmbTok))
        .unwrap();
    let m = ga::no_g_map(&l, g, np).unwrap();
    let mut d = l.clone();
    if let MixedLaunch::Std(x) = &mut d[tok] {
        x.cbuf[0x48..0x50].copy_from_slice(&(m.table.0 + m.table.1).to_le_bytes());
    }
    assert!(err(&d), "V5-20: simboluri in afara tabelului");
    // n and i
    for n in [0usize, 3, 128] {
        assert!(NoG::new(&plan, n, &m).is_err(), "V5-20: n = {n}");
    }
    let ng = NoG::new(&plan, 4, &m).unwrap();
    assert!(
        ng.micro(&plan, 4, Recipe::AdamW513, &opt(), 1, LOSS_SCALE_513)
            .is_err(),
        "V5-20: i >= n"
    );
    assert!(
        ng.micro(&plan, 1, Recipe::AdamW513, &opt(), 0, LOSS_SCALE_513)
            .is_err()
    );
    eprintln!("kt c509d: refuzurile V5-20 DA");
}
