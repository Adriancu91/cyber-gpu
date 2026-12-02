//! T324 (C-168 p.3, v10 phase F0, session 313; plan and predictions in `docs/C-168_V10_F16_PROPUNERE.md`, written
//! before this file): the **inventory from the code** of the #513 step at lot 6 and lot 2, as the OS sends it after
//! P5d (`new_tiles3` + `with_mm_tile` + `with_colsum_split` + `with_fused_back` + `with_fused_gelu` +
//! `with_fused_gelu_fwd` + `with_fused_res_fwd`, the attention on the tensor cores). For every plain tensor-core
//! matmul (`MixedLaunch::Tc`, the ones `pick` can give to v9) it finds who else names its operands A and B (any
//! address inside the operand, in any launch's arguments): the producer, the other readers. That decides which
//! program must write the f16 copy (R1) and how much memory the copies take (risk 3).
//!
//! CALCUL only: nothing runs, nothing is simulated. A "mention" is an address inside the operand in a launch's
//! arguments — a launch that names it is a reader or a writer; which of the two is written next to each case from the
//! program's own arguments (`ln_fwd` y = write, `opt_step` w = read + write, the matmuls a / b = read).
use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::train_step::{self as ts, LOSS_SCALE_513, MixedLaunch, Plan, Prog};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;

/// The list of `sim_c168_p3_treapta_pe_lansare::list_513` with `res` (P5d), step 1.
fn list_513(bsz: usize) -> (Plan, Vec<MixedLaunch>) {
    let m = train::M513;
    let inputs: Vec<u32> = (0..bsz as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let plan = Plan::new_tiles3(m, bsz, 512, &inputs, VA + (1 << 30))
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

/// Every 64-bit word of a constant buffer from `from` on (the arguments; 8-aligned).
fn words(cb: &[u8], from: usize) -> Vec<u64> {
    cb[from..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect()
}

/// (name, tag, the addresses the launch names).
fn mentions(l: &MixedLaunch) -> (&'static str, &'static str, Vec<u64>) {
    match l {
        MixedLaunch::Std(x)
        | MixedLaunch::AttnTc(x)
        | MixedLaunch::Attn0Tc(x)
        | MixedLaunch::AttnFwdTc(x) => (x.prog.name(), x.tag, words(&x.cbuf, 0x28)),
        MixedLaunch::Tc { args, tag, .. } => {
            ("mm_tc", tag, vec![args.a, args.b, args.c, args.bias])
        }
        MixedLaunch::TcGelu { args, tag, .. } => {
            ("mm_tc_gelu", tag, vec![args.a, args.b, args.c, args.u])
        }
        MixedLaunch::TcGeluFwd { args, tag, .. } => (
            "mm_tc_geluf",
            tag,
            vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.act],
        ),
        MixedLaunch::TcRes { args, tag, .. } => (
            "mm_tc_res",
            tag,
            vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.res],
        ),
    }
}

/// The plain `Tc` launches with their (A, B) byte ranges as stored.
fn tc_launches(l: &[MixedLaunch]) -> Vec<(usize, &'static str, tc::Args)> {
    l.iter()
        .enumerate()
        .filter_map(|(i, x)| match x {
            MixedLaunch::Tc { args, tag, .. } => Some((i, *tag, *args)),
            _ => None,
        })
        .collect()
}

/// The tags of the launches (other than `skip`) naming an address in [lo, hi).
fn named_by(l: &[MixedLaunch], lo: u64, hi: u64, skip: usize) -> Vec<(&'static str, &'static str)> {
    l.iter()
        .enumerate()
        .filter(|&(i, _)| i != skip)
        .filter_map(|(_, x)| {
            let (name, tag, ws) = mentions(x);
            ws.iter().any(|&w| w >= lo && w < hi).then_some((name, tag))
        })
        .collect()
}

/// The base of a tag: "inainte:qkv" for "inainte:qkv" / "recalcul:qkv" stays itself.
fn kind(tag: &str) -> &str {
    tag
}

/// R1 for the `_nt` matmuls (op(B) = Bᵀ, both operands K-major = what F1's `mm_tc_v10*_nt` reads): on #513 they are
/// exactly qkv (one per layer) and the head; A is a LayerNorm output written ONLY by `ln_fwd` and read ONLY by the
/// matmuls (its own and the dW of the same Linear); B is a weight of the flat weight buffer (written by `opt_step`).
#[test]
fn t324_f0_nt_operands_513() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz);
        let n_tok = (bsz * 512) as u64;
        let w_lo = plan.w;
        let w_hi = plan.w + 4 * plan.n_params as u64;
        let nts: Vec<_> = tc_launches(&l)
            .into_iter()
            .filter(|(_, _, a)| a.flags & (tc::TA | tc::TB) == tc::TB)
            .collect();
        let tags: Vec<&str> = nts.iter().map(|(_, t, _)| kind(t)).collect();
        assert_eq!(nts.len(), 13, "lot {bsz}: {tags:?}");
        assert_eq!(tags.iter().filter(|t| **t == "inainte:qkv").count(), 12);
        assert_eq!(tags.iter().filter(|t| **t == "inainte:logit").count(), 1);
        let (mut a_bytes, mut b_bytes) = (0u64, 0u64);
        for &(i, tag, a) in &nts {
            let (m, n, k) = (a.m as u64, a.n as u64, a.k as u64);
            assert_eq!(m, n_tok);
            // B (n × k) inside the weight buffer
            assert!(
                a.b >= w_lo && a.b + 4 * n * k <= w_hi,
                "{tag}: B is not a weight"
            );
            b_bytes += 2 * n * k;
            // A (m × k): the LayerNorm output of the layer (h1) or the final one (hf)
            let expect = if tag == "inainte:logit" {
                plan.hf
            } else {
                plan.layers[nts.iter().position(|x| x.0 == i).unwrap()].h1
            };
            assert_eq!(a.a, expect, "{tag}");
            a_bytes += 2 * m * k;
            let mut who = named_by(&l, a.a, a.a + 4 * m * k, i);
            who.sort();
            let writers: Vec<_> = who.iter().filter(|(n, _)| *n == "ln_fwd").collect();
            let others: Vec<_> = who.iter().filter(|(n, _)| *n != "ln_fwd").collect();
            assert_eq!(writers.len(), 1, "{tag}: {who:?}");
            // the only other reader: the dW of the same Linear, a plain Tc with TA (B = this A, stored k × n)
            assert_eq!(others.len(), 1, "{tag}: {who:?}");
            assert_eq!(others[0].0, "mm_tc");
            assert!(
                others[0].1 == "inapoi:qkv-dW" || others[0].1 == "inapoi:cap-dW",
                "{tag}: {who:?}"
            );
        }
        // the weight buffer is named by: opt_step (the whole buffer), emb_fwd (the token table = the head's B),
        // and the matmuls
        let mut who_w: Vec<_> = named_by(&l, w_lo, w_hi, usize::MAX)
            .into_iter()
            .filter(|(n, _)| !n.starts_with("mm_tc"))
            .map(|(n, _)| n)
            .collect();
        who_w.sort();
        who_w.dedup();
        assert!(
            who_w.contains(&"opt_step") && who_w.contains(&"emb_fwd"),
            "{who_w:?}"
        );
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        println!(
            "kt c324 F0 CALCUL lot {bsz}: _nt = 12 qkv + 1 cap; A = h1 / hf (scris doar de ln_fwd, citit doar de inmultirea lui + dW), \
             B = greutati (opt_step); copiile f16: A {:.1} MiB + B {:.1} MiB = {:.1} MiB; ceilalti care numesc greutatile: {who_w:?}",
            mib(a_bytes),
            mib(b_bytes),
            mib(a_bytes + b_bytes)
        );
        if bsz == 6 {
            // ~57 MB of h1 copies + 4.7 MB of hf; qkv weights 12 × 2 304 × 768 + the token table 16 384 × 768, in f16
            assert_eq!(a_bytes, 13 * 3072 * 768 * 2);
            assert_eq!(b_bytes, (12 * 2304 * 768 + 16_384 * 768) * 2);
        }
    }
}

/// F0, the whole inventory (for F3 / F4): every plain `Tc` launch of #513 at lot 6 — its form (TA / TB), who writes A
/// and B and who else reads them. Printed as `kt` lines (the table of the document is copied from them); the
/// assertions hold the facts the plan builds on: (a) the LayerNorm outputs h1 / h2 / hf are read only by matmuls;
/// (b) the pre-activation `u` is not an operand of a plain Tc; (c) every operand of a plain Tc is a plan buffer
/// (no operand comes straight from the batch).
#[test]
fn t324_f0_all_tc_operands_513_lot6() {
    let (plan, l) = list_513(6);
    let n_tok = 3072u64;
    let cc = 768u64;
    let w_lo = plan.w;
    let w_hi = plan.w + 4 * plan.n_params as u64;
    let tcs = tc_launches(&l);
    let mut forms = std::collections::BTreeMap::<(&str, u32), u32>::new();
    for &(_, tag, a) in &tcs {
        *forms.entry((tag, a.flags & 3)).or_insert(0) += 1;
    }
    for ((tag, fl), c) in &forms {
        let f = match fl {
            0 => "_nn",
            1 => "_tn",
            2 => "_nt",
            _ => "TA+TB",
        };
        println!("kt c324 F0 CALCUL lot 6: {tag} {f} x{c}");
    }
    // (a) h1, h2, hf: named only by ln_fwd (the writer) and matmuls
    for (name, base) in plan
        .layers
        .iter()
        .flat_map(|b| [("h1", b.h1), ("h2", b.h2)])
        .chain([("hf", plan.hf)])
    {
        let who = named_by(&l, base, base + 4 * n_tok * cc, usize::MAX);
        for (n, t) in &who {
            assert!(*n == "ln_fwd" || n.starts_with("mm_tc"), "{name}: {n} {t}");
        }
        assert_eq!(
            who.iter().filter(|(n, _)| *n == "ln_fwd").count(),
            1,
            "{name}"
        );
    }
    // (b), (c)
    let bufs: Vec<u64> = plan
        .layers
        .iter()
        .flat_map(|b| [b.h1, b.qkv, b.att, b.h2, b.u, b.act])
        .chain([
            plan.hf,
            plan.logits,
            plan.dlogits,
            plan.dtmp,
            plan.dwide,
            plan.dwide2,
            plan.dqkv,
        ])
        .chain(plan.dx)
        .collect();
    let mut dy_bytes = 0u64;
    for &(_, tag, a) in &tcs {
        for op in [a.a, a.b] {
            let in_w = op >= w_lo && op < w_hi;
            assert!(
                in_w || bufs.contains(&op),
                "{tag}: operand {op:#x} is not a plan buffer"
            );
        }
        assert!(
            !plan.layers.iter().any(|b| b.u == a.a || b.u == a.b),
            "{tag}"
        );
        if a.flags & 3 == 0 {
            dy_bytes += 2 * a.m as u64 * a.k as u64; // dY of a dX product, as f16
        }
    }
    println!(
        "kt c324 F0 CALCUL lot 6: {} lansari Tc simple; dY-urile produselor _nn ca f16 = {:.1} MiB (fiecare ar fi scris o data, de producatorul lui)",
        tcs.len(),
        dy_bytes as f64 / (1u64 << 20) as f64
    );
    // the whole weight shadow (if opt_step wrote all of it): n_params × 2 bytes
    println!(
        "kt c324 F0 CALCUL: umbra f16 a tuturor greutatilor = {:.1} MiB ({} numere); opt_step e O singura lansare pe tot bufferul",
        2.0 * plan.n_params as f64 / (1u64 << 20) as f64,
        plan.n_params
    );
    assert_eq!(
        l.iter()
            .filter(|x| matches!(x, MixedLaunch::Std(s) if s.prog == Prog::OptStep))
            .count(),
        1
    );
}

/// T347 (C-168 v10 F4e, `docs/C-168_V10_F16_PROPUNERE.md` §26, CALCUL): who names `dlogits` f32 (the xent's gradient)
/// and the logits in the #513 step, lot 2 / 6. Measured before the plan was written: only `eroarea` (writes dY),
/// `inapoi:cap-dW` and `inapoi:cap-dX` (read it) — so once both head products read the f16 copy, dY f32 is written for
/// nobody. The logits are named only by `inainte:logit` (writes) and `eroarea` (reads).
#[test]
fn t347_dy_f32_readers_513() {
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_plan, l) = list_513(bsz);
        let xi = l
            .iter()
            .position(|x| matches!(x, MixedLaunch::Std(y) if y.prog == Prog::Xent))
            .unwrap();
        let MixedLaunch::Std(x) = &l[xi] else {
            unreachable!()
        };
        let u64_at = |o: usize| u64::from_le_bytes(x.cbuf[o..o + 8].try_into().unwrap());
        let (lg, d) = (u64_at(0x28), u64_at(0x38));
        let v = u64::from(u32::from_le_bytes(x.cbuf[0x48..0x4c].try_into().unwrap()));
        let n = u64::from(x.grid[0]) * v;
        let tags = |lo: u64| -> Vec<&'static str> {
            named_by(&l, lo, lo + 4 * n, usize::MAX)
                .into_iter()
                .map(|(_, t)| t)
                .collect()
        };
        let dy = tags(d);
        let lgt = tags(lg);
        assert_eq!(
            dy,
            ["eroarea", "inapoi:cap-dW", "inapoi:cap-dX"],
            "lot {bsz}: cine numeste dY f32"
        );
        assert_eq!(
            lgt,
            ["inainte:logit", "eroarea"],
            "lot {bsz}: cine numeste logits"
        );
        // the same answer from the binding's own scan
        assert_eq!(
            nvidia_ga104::v10_xent_o16::named_by(&l, d, 4 * n),
            [xi, xi + 1, xi + 2]
        );
        lines.push(format!(
            "lot {bsz}: dY f32 {} MiB numit de {} din {} lansari ({})",
            (4 * n) >> 20,
            dy.len(),
            l.len(),
            dy.join(", ")
        ));
    }
    println!("kt c347 inventar CALCUL: {}", lines.join("; "));
}
