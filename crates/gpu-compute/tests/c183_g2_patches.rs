//! C-183 G2 step (a) — T420: the CPU oracle of the **patch phase** (`gpu_compute::train::loss_and_grad_patches`)
//! against itself (K = 1, patches of one repeated token: the token step bit for bit) and against PyTorch running
//! Kronos's own `_GPTTrepte.inainte_bucati` + `pierdere_bucati` (`tools/pas-bucati/pas_bucati.py`, data in
//! `tests/date/pas_bucati_mic/`). Predictions B1–B8 in `docs/C-183_G2_FAZA_PE_BUCATI.md` §3, written before this code.
//! PROCESOR against PROCESOR: nothing here runs on a GPU, not even the simulated one.

use std::path::{Path, PathBuf};

use gpu_compute::train::{
    self, Batch, M513, MIC, PatchBatch, embed_patch_back_rows, embed_patch_rows, softmax_xent,
    softmax_xent_k,
};

fn date(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/date")
        .join(sub)
}

fn read_f32(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i32(p: &Path) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::try_from(i32::from_le_bytes(*c)).unwrap())
        .collect()
}

fn tensors(dir: &Path) -> Vec<Vec<f32>> {
    MIC.tensors()
        .iter()
        .map(|t| {
            let v = read_f32(&dir.join(format!("{}.f32", t.name)));
            assert_eq!(v.len(), t.elements(), "{}", t.name);
            v
        })
        .collect()
}

fn initial() -> Vec<Vec<f32>> {
    tensors(&date("pas_de_aur_mic/initiale"))
}

fn sha256_hex(b: &[u8]) -> String {
    gpu_compute_sha(b)
}

/// SHA-256 (FIPS 180-4), only to check the copied data files against `reteta.json`.
fn gpu_compute_sha(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut m = data.to_vec();
    let bits = (data.len() as u64) * 8;
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&bits.to_be_bytes());
    for blk in m.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(blk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The list after `"<key>": [` in `reteta.json` (no JSON parser).
fn json_list(s: &str, key: &str) -> Vec<f64> {
    let p = s.find(&format!("\"{key}\": [")).expect(key) + key.len() + 5;
    let end = p + s[p..].find(']').unwrap();
    s[p..end]
        .split(',')
        .map(|x| x.trim().parse().unwrap())
        .collect()
}

fn bits_eq(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        })
}

struct Dev {
    abs: f32,
    rel_norm: f64,
    where_: String,
}

fn worst(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> Dev {
    let mut d = Dev {
        abs: 0.0,
        rel_norm: 0.0,
        where_: String::new(),
    };
    for ((o, t), spec) in ours.iter().zip(theirs).zip(MIC.tensors()) {
        let (mut diff2, mut norm2) = (0.0f64, 0.0f64);
        for (&a, &b) in o.iter().zip(t) {
            let e = (a - b).abs();
            if e > d.abs {
                d.abs = e;
                d.where_ = spec.name.clone();
            }
            diff2 += ((a - b) as f64).powi(2);
            norm2 += (b as f64).powi(2);
        }
        if norm2 > 0.0 {
            d.rel_norm = d.rel_norm.max((diff2 / norm2).sqrt());
        }
    }
    d
}

/// The golden token batch of T151 (`tinte[b, t]` = the token after `intrari[b, t]`).
fn golden_tokens() -> (Vec<u32>, Vec<u32>) {
    (
        read_i32(&date("pas_de_aur_mic/intrari.i32")),
        read_i32(&date("pas_de_aur_mic/tinte.i32")),
    )
}

#[test]
fn t420a_k1_is_the_token_step_bit_for_bit() {
    // B1: windows [inputs | last target] cut in patches of 1 = the token batch.
    let (x, y) = golden_tokens();
    let mut windows = Vec::new();
    for b in 0..2 {
        windows.extend_from_slice(&x[b * 32..(b + 1) * 32]);
        windows.push(y[b * 32 + 31]);
        assert_eq!(&x[b * 32 + 1..(b + 1) * 32], &y[b * 32..b * 32 + 31]);
    }
    let p = PatchBatch::new(&windows, 2, 1).unwrap();
    assert_eq!((p.n, p.k, p.rows()), (32, 1, 64));
    let params = initial();
    let (lp, gp) = train::loss_and_grad_patches(&MIC, &params, &p).unwrap();
    let batch = Batch {
        inputs: &x,
        targets: &y,
        batch: 2,
        len: 32,
    };
    let (lt, gt) = train::loss_and_grad(&MIC, &params, &batch).unwrap();
    println!("kt t420a pierdere_bucati={lp} pierdere_simboluri={lt}");
    assert_eq!(lp.to_bits(), lt.to_bits());
    assert!(bits_eq(&gp, &gt));
}

#[test]
fn t420b_patches_of_one_repeated_token_are_the_token_step_bit_for_bit() {
    // B2: every patch = 4 copies of one token; the token batch = those tokens, T = n = 8.
    let mut s = 0x1234_5678u32;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s % 256
    };
    let ids: Vec<u32> = (0..2 * 9).map(|_| next()).collect();
    let windows: Vec<u32> = ids.iter().flat_map(|&t| [t; 4]).collect();
    let p = PatchBatch::new(&windows, 2, 4).unwrap();
    assert_eq!((p.n, p.rows()), (8, 16));
    let (mut xi, mut yi) = (Vec::new(), Vec::new());
    for b in 0..2 {
        xi.extend_from_slice(&ids[b * 9..b * 9 + 8]);
        yi.extend_from_slice(&ids[b * 9 + 1..b * 9 + 9]);
    }
    let params = initial();
    let (lp, gp) = train::loss_and_grad_patches(&MIC, &params, &p).unwrap();
    let batch = Batch {
        inputs: &xi,
        targets: &yi,
        batch: 2,
        len: 8,
    };
    let (lt, gt) = train::loss_and_grad(&MIC, &params, &batch).unwrap();
    println!("kt t420b pierdere_bucati={lp} pierdere_simboluri={lt}");
    assert_eq!(lp.to_bits(), lt.to_bits());
    assert!(bits_eq(&gp, &gt));
}

#[test]
fn t420_b3_xent_k_is_the_mean_of_k_xents() {
    let (v, rows, k) = (37usize, 5usize, 4usize);
    let mut s = 7u32;
    let mut next = || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    };
    let logits: Vec<f32> = (0..rows * v)
        .map(|_| (next() >> 8) as f32 / (1u32 << 24) as f32 * 8.0 - 4.0)
        .collect();
    // Row 0: the same target twice; row 1: four times.
    let mut targets: Vec<u32> = (0..rows * k).map(|_| next() % v as u32).collect();
    targets[1] = targets[0];
    targets[4..8].fill(9);
    let (lk, dk) = softmax_xent_k(&logits, &targets, v, k).unwrap();
    let (mut lm, mut dm) = (vec![0.0f64; rows], vec![0.0f64; rows * v]);
    for j in 0..k {
        let col: Vec<u32> = (0..rows).map(|r| targets[r * k + j]).collect();
        let (l, d) = softmax_xent(&logits, &col, v).unwrap();
        for r in 0..rows {
            lm[r] += l[r] / k as f64;
        }
        for (a, &b) in dm.iter_mut().zip(&d) {
            *a += b as f64 / k as f64;
        }
    }
    let mut worst_l = 0.0f64;
    for (a, b) in lk.iter().zip(&lm) {
        worst_l = worst_l.max((a - b).abs() / b.abs());
    }
    let mut worst_ulp = 0u32;
    for (&a, &b) in dk.iter().zip(&dm) {
        worst_ulp = worst_ulp.max(a.to_bits().abs_diff((b as f32).to_bits()));
    }
    println!("kt t420 b3 pierderi_rel={worst_l:.1e} dlogits_ulp={worst_ulp}");
    assert!(worst_l <= 1e-12);
    assert!(worst_ulp <= 1, "{worst_ulp} ulp");
}

#[test]
fn t420c_against_pytorch_kronos_code() {
    let dir = date("pas_bucati_mic");
    let reteta = std::fs::read_to_string(dir.join("reteta.json")).unwrap();
    // Every data file against its SHA-256.
    let mut checked = 0;
    for line in reteta.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix('"')
            && (rest.contains(".f32\": \"") || rest.contains(".i32\": \""))
        {
            let mut it = rest.split('"');
            let name = it.next().unwrap();
            let want = it.nth(1).unwrap();
            let got = sha256_hex(&std::fs::read(dir.join(name)).unwrap());
            assert_eq!(got, want, "{name}");
            checked += 1;
        }
    }
    assert_eq!(checked, 1 + 3 * MIC.tensor_count());

    let windows = read_i32(&dir.join("ferestre.i32"));
    let p = PatchBatch::new(&windows, 2, 4).unwrap();
    assert_eq!(p.n, 8);
    let (x, y) = golden_tokens();
    let tokens = Batch {
        inputs: &x,
        targets: &y,
        batch: 2,
        len: 32,
    };
    let want = json_list(&reteta, "pierderi");
    assert_eq!(want.len(), 10);

    let run = train::golden_run_phases(&MIC, &initial(), &p, &tokens, 5, 5, false).unwrap();
    let mut loss_rel = 0.0f64;
    for (k, (&o, &w)) in run.losses.iter().zip(&want).enumerate() {
        let r = (o as f64 - w).abs() / w.abs();
        loss_rel = loss_rel.max(r);
        assert!(r <= train::TOL_LOSS_REL, "pasul {}: {o} fata de {w}", k + 1);
    }
    let g = worst(&run.grad_step1, &tensors(&dir.join("grad_pas1")));
    let w5 = worst(&run.after_patches, &tensors(&dir.join("dupa_pas5")));
    let w10 = worst(&run.after_last, &tensors(&dir.join("dupa_pas10")));
    // B6: the witness — AdamW restarted at the switch.
    let rs = train::golden_run_phases(&MIC, &initial(), &p, &tokens, 5, 5, true).unwrap();
    let w10r = worst(&rs.after_last, &tensors(&dir.join("dupa_pas10")));
    println!(
        "kt t420c pierderi_rel={loss_rel:.2e} grad_abs={:.2e} ({}) grad_rel_norma={:.2e} w5_abs={:.2e} ({}) w10_abs={:.2e} ({}) martor_adamw_repornit_w10_abs={:.2e} ({}) pierderi={:?}",
        g.abs,
        g.where_,
        g.rel_norm,
        w5.abs,
        w5.where_,
        w10.abs,
        w10.where_,
        w10r.abs,
        w10r.where_,
        run.losses
    );
    assert!(g.abs <= train::TOL_GRAD_ABS, "grad abs {}", g.abs);
    assert!(g.rel_norm <= train::TOL_GRAD_REL_NORM);
    assert!(w5.abs <= train::TOL_ADAMW_W_ABS);
    assert!(w10.abs <= train::TOL_ADAMW_W_ABS);
    assert!(
        w10r.abs > 10.0 * w10.abs,
        "martorul nu se vede: {} fata de {}",
        w10r.abs,
        w10.abs
    );
}

#[test]
fn t420_b7_bad_shapes_are_errors() {
    let params = initial();
    let w: Vec<u32> = (0..2 * 36).map(|i| i % 256).collect();
    assert!(PatchBatch::new(&w, 2, 5).is_err()); // 36 not a multiple of 5
    assert!(PatchBatch::new(&w[..8], 2, 4).is_err()); // one patch per window: n = 0
    assert!(PatchBatch::new(&w, 0, 4).is_err());
    assert!(PatchBatch::new(&w, 2, 0).is_err());
    let long: Vec<u32> = (0..34 * 4).map(|i| i % 256).collect(); // n = 33 > ctx 32
    let p = PatchBatch::new(&long, 1, 4).unwrap();
    assert!(train::loss_and_grad_patches(&MIC, &params, &p).is_err());
    let mut bad = w.clone();
    bad[5] = 256;
    let p = PatchBatch::new(&bad, 2, 4).unwrap();
    assert!(train::loss_and_grad_patches(&MIC, &params, &p).is_err());
    assert!(embed_patch_rows(&params[0], &params[1], &p, 64).is_err());
    assert!(embed_patch_back_rows(&vec![0.0; 16 * 64], &p, 64, 256, 32, None).is_err());
    assert!(softmax_xent_k(&[0.0; 8], &[0, 1, 2], 4, 2).is_err());
}

#[test]
fn t420_b8_513_rows() {
    // CALCUL: #513 (context 512, K = 4, lot 6) — windows of 516 → 128 positions, 768 rows of logits per micro-batch.
    let w = vec![0u32; 6 * (M513.ctx + 4)];
    let p = PatchBatch::new(&w, 6, 4).unwrap();
    assert_eq!((p.n, p.rows()), (128, 768));
    assert_eq!(6 * M513.ctx, 3072); // tokens seen per micro-batch, both phases (Kronos: lot · context)
    assert_eq!(p.targets().len(), 768 * 4);
    println!(
        "kt t420 b8 n={} randuri={} fata_de_simboluri={}",
        p.n,
        p.rows(),
        6 * M513.ctx
    );
}
