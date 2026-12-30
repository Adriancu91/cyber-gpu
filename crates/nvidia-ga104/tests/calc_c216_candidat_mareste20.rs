//! T557 (C-216, centre's note of 30 Dec 15:28 + the `e25-revizie-motor` handover R73-3; predictions T557-1…T557-6 in
//! `docs/C-216_CANDIDAT_7cfb89d_REGULA.md` §2, pushed before this test, `7b1ab51`). CALCUL / SIMULARE on the host's
//! f32 oracle only — nothing here runs on (or simulates) the RTX 3070 Ti.
//!
//! The pack on disk holds a **12**-layer model, so the 20-layer probe cannot use `Placement::Spread` in one go
//! (12 is not a multiple of 8 new layers). Checked: the refusal, the two paths that work (12 → 16 → 20 spread twice;
//! `Top` once), that both keep the model's function bit for bit, Kronos's 20 × 768 shape, and that the library still
//! gives the candidate probe's transit spacing (77 824 B).

use gpu_compute::train::{self as tr, Arch, Batch};
use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare::{self as mm, NewLayer, Placement};
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);

/// A small 12-layer member of the family (same tensor list as Kronos, tiny widths).
const SMALL12: Arch = Arch {
    vocab: 64,
    ctx: 8,
    n_emb: 16,
    heads: 2,
    layers: 12,
};

fn random_params(a: &Arch, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    a.tensors()
        .iter()
        .map(|t| (0..t.elements()).map(|_| next() * 0.4).collect())
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_layers(a: &Arch, layers: usize) -> Arch {
    Arch { layers, ..*a }
}

/// The 20-layer map of 12 → 16 → 20 (both spread), as old-layer indices (`Ok`) and new layers (`Err`).
fn chained_map() -> Vec<Result<usize, usize>> {
    let m16 = mm::grow_map(12, 16, Placement::Spread).unwrap();
    let m20 = mm::grow_map(16, 20, Placement::Spread).unwrap();
    m20.iter()
        .map(|m| match *m {
            Ok(i) => m16[i],
            Err(below) => Err(match m16[below] {
                Ok(old) | Err(old) => old,
            }),
        })
        .collect()
}

#[test]
fn t557_candidate_and_grow_to_20() {
    // T557-1: 12 -> 20 spread is refused (R73-3)
    let r = mm::grow_map(12, 20, Placement::Spread);
    let t1 = matches!(&r, Err(e) if format!("{e:?}").contains("printre cere impartire exacta"));
    println!("T557-1 grow_map(12, 20, Spread) = {r:?}");

    // T557-2: path (a), 12 -> 16 -> 20
    let map = chained_map();
    let olds: Vec<usize> = map.iter().filter_map(|m| m.ok()).collect();
    let news: Vec<usize> = map
        .iter()
        .enumerate()
        .filter(|(_, m)| m.is_err())
        .map(|(i, _)| i)
        .collect();
    let words: Vec<String> = map
        .iter()
        .map(|m| match m {
            Ok(l) => format!("{l}"),
            Err(b) => format!("nou<{b}"),
        })
        .collect();
    println!("T557-2 harta 12 -> 16 -> 20: {words:?}; noi la {news:?}");
    let t2 = map.len() == 20
        && olds == (0..12).collect::<Vec<_>>()
        && news == [3, 4, 8, 9, 13, 14, 18, 19]
        && [3usize, 8, 13, 18]
            .iter()
            .zip([2usize, 5, 8, 11])
            .all(|(&i, b)| map[i] == Err(b) && map[i + 1] == Err(b));

    // T557-3 / T557-4: the function is kept, bit for bit (CPU f32 oracle)
    let p12 = random_params(&SMALL12, 0x5570_c216_0000_0557);
    let inputs: Vec<u32> = (0..16u32).map(|i| (i * 37 + 5) % 64).collect();
    let targets: Vec<u32> = (0..16u32).map(|i| (i * 11 + 3) % 64).collect();
    let batch = Batch {
        inputs: &inputs,
        targets: &targets,
        batch: 2,
        len: 8,
    };
    let base = tr::logits(&SMALL12, &p12, &batch).unwrap();
    let a16 = with_layers(&SMALL12, 16);
    let a20 = with_layers(&SMALL12, 20);
    let p16 = mm::grow(&SMALL12, &p12, 16, Placement::Spread, NewLayer::CopyBelow).unwrap();
    let p20a = mm::grow(&a16, &p16, 20, Placement::Spread, NewLayer::CopyBelow).unwrap();
    a20.check_params(&p20a).unwrap();
    let la = tr::logits(&a20, &p20a, &batch).unwrap();
    let t3 = bits(&la) == bits(&base) && base.iter().any(|&x| x != 0.0);
    println!(
        "T557-3 calea (a) 12 -> 16 -> 20: {} logits, identice la bit: {}",
        la.len(),
        bits(&la) == bits(&base)
    );
    let p20b = mm::grow(&SMALL12, &p12, 20, Placement::Top, NewLayer::CopyBelow).unwrap();
    let lb = tr::logits(&a20, &p20b, &batch).unwrap();
    let t4 = bits(&lb) == bits(&base);
    println!("T557-4 calea (b) Top 12 -> 20: identice la bit: {t4}");

    // T557-5: Kronos's shape 12 -> 16 -> 20 x 768, and m / v zero on the new layers
    let k12 = mm::arch(12);
    let kp12 = random_params(&k12, 0x0557_0012);
    let kp16 = mm::grow(&k12, &kp12, 16, Placement::Spread, NewLayer::CopyBelow).unwrap();
    let kp20 = mm::grow(
        &mm::arch(16),
        &kp16,
        20,
        Placement::Spread,
        NewLayer::CopyBelow,
    )
    .unwrap();
    let ok_shape = mm::arch(20).check_params(&kp20).is_ok();
    let n: usize = kp20.iter().map(|t| t.len()).sum();
    let per = tr::PER_LAYER;
    let km16 = mm::grow(&k12, &kp12, 16, Placement::Spread, NewLayer::Zeros).unwrap();
    let km20 = mm::grow(&mm::arch(16), &km16, 20, Placement::Spread, NewLayer::Zeros).unwrap();
    let mv_zero = news
        .iter()
        .all(|&l| (0..per).all(|k| km20[2 + per * l + k].iter().all(|x| x.to_bits() == 0)));
    let mv_old = map.iter().enumerate().all(|(l, m)| match *m {
        Ok(old) => (0..per).all(|k| bits(&km20[2 + per * l + k]) == bits(&kp12[2 + per * old + k])),
        Err(_) => true,
    });
    println!(
        "T557-5 20 x 768: {n} greutati (asteptat 154735104), forma {ok_shape}, m/v noi zero {mv_zero}, vechi neschimbate {mv_old}"
    );
    let t5 = ok_shape && n == 154_735_104 && mv_zero && mv_old;

    // T557-6: the candidate probe's spacing (16 x 768, 6 x 512), unchanged library
    let x: Vec<u32> = (0..6u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let p = Plan::new_tiles3(mm::arch(16), 6, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
        .resident()
        .unwrap();
    let max = batch_ram::staging_len_max(&p).unwrap();
    let sp = max.next_multiple_of(4096);
    println!("T557-6 staging_len_max {max} B -> spatiul {sp} B (asteptat 74240 / 77824)");
    let t6 = max == 74_240 && sp == 77_824;

    let all = [t1, t2, t3, t4, t5, t6];
    println!(
        "T557: {} / 6 DA ({:?})",
        all.iter().filter(|&&b| b).count(),
        all
    );
    assert!(t1 && t2 && t3, "T557 regula: T557-1, T557-2, T557-3");
    assert!(t4 && t5 && t6, "T557 informative");
}
