//! T502 — e25-revizie-motor K2, K5, K3 (docs/C-210_K2_K5_K3.md; the predictions and the rule were written before this
//! test, commit fd15b3d). SIMULARE / MODEL on the host: nothing here runs on the board.
//!
//! - K2: `ckpt_guard::{NonFinite, write_target, resume_check}` — a checkpoint with a NaN in m or v is written aside and
//!   refused at resume (today's OS check looks at losses, norms and w only).
//! - K5: `ckpt_guard::{with_data, data_of, resume_data_verdict}` — the data fingerprint in the signature.
//! - K3: `q8_step::{quantize_rows_board, quantize_cols_t_board}` — today's 8-bit rounding turns NaN / infinity into
//!   ordinary numbers (MODEL of the programs, DEDUS for min / max with NaN, NEMASURAT on the board).

use gpu_compute::q8_step::{
    count_nonfinite, product_tb, quantize_cols_t_board, quantize_cols_t_gpu_order, quantize_rows,
    quantize_rows_board, quantize_rows_gpu_order, rescale_gpu_order,
};
use nvidia_ga104::ckpt_guard::{
    DAMAGED_SUFFIX, NonFinite, data_of, resume_check, resume_data_verdict, sha256_hex, with_data,
    write_target,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

/// Today's OS resume check (`ckpt_513_find`): losses, norms and w only.
fn os_today_accepts(w: &[f32], losses: &[f32], norms: &[f32]) -> bool {
    !losses
        .iter()
        .chain(norms.iter())
        .chain(w.iter())
        .any(|x| !x.is_finite())
}

/// One AdamW step of the recipe (β1 0.9, β2 0.95, ε 1e-8, weight decay 0.1) on the host.
fn adamw(w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], t: i32, lr: f32) {
    let (b1, b2, eps, wd) = (0.9f32, 0.95f32, 1e-8f32, 0.1f32);
    for i in 0..w.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        let mh = m[i] / (1.0 - b1.powi(t));
        let vh = v[i] / (1.0 - b2.powi(t));
        w[i] -= lr * (mh / (vh.sqrt() + eps) + wd * w[i]);
    }
}

#[test]
fn t502_k2_damaged_checkpoint() {
    let mut r = Rng(0x5022_0001);
    let n = 4096;
    let w = r.vec(n, 0.05);
    let mut m = r.vec(n, 1e-3);
    let mut v: Vec<f32> = r.vec(n, 1e-6).iter().map(|x| x.abs()).collect();
    let losses = vec![9.7f32, 9.1, 8.6];
    let norms = vec![1.5f32, 1.1, 0.99];
    let i = 1234;
    m[i] = f32::NAN;
    v[77] = f32::INFINITY;

    // K2-1
    let nf = NonFinite::scan(&w, &m, &v);
    println!(
        "T502 K2-1 (SIMULARE): w {}, m {}, v {}, total {}, prima {:?}",
        nf.w,
        nf.m,
        nf.v,
        nf.total(),
        nf.first
    );
    println!("T502 K2-1 rand: {}", nf.row());
    assert_eq!((nf.w, nf.m, nf.v, nf.total()), (0, 1, 1, 2));
    assert_eq!(nf.first, Some(("adam.m", i)));

    // K2-2
    let p = "/kronos/punct-513.ck";
    let bad_at = write_target(p, &nf);
    println!(
        "T502 K2-2: stricat -> {} ; curat -> {}",
        bad_at,
        write_target(p, &NonFinite::default())
    );
    assert_eq!(bad_at, format!("{}{}", p, DAMAGED_SUFFIX));
    assert_eq!(write_target(p, &NonFinite::scan(&w, &w, &w)), p);

    // K2-3: NaN only in m (v cleaned): today accepted, the new check refuses and names the region.
    v[77] = 1e-6;
    let today = os_today_accepts(&w, &losses, &norms);
    let new = resume_check(&w, &m, &v, &losses, &norms);
    println!(
        "T502 K2-3: OS azi accepta = {}, resume_check = {:?}",
        today, new
    );
    assert!(today);
    let e = new.unwrap_err();
    assert!(e.contains("adam.m") && e.contains("1 valori"), "{}", e);
    let mut m_ok = m.clone();
    m_ok[i] = 0.0;
    assert!(
        os_today_accepts(&w, &losses, &norms)
            && resume_check(&w, &m_ok, &v, &losses, &norms).is_ok()
    );
    // every region is looked at
    for k in 0..5 {
        let (mut a, mut b, mut c, mut d, mut f) = (
            w.clone(),
            m_ok.clone(),
            v.clone(),
            losses.clone(),
            norms.clone(),
        );
        [&mut a, &mut b, &mut c, &mut d, &mut f][k][0] = f32::NAN;
        assert!(resume_check(&a, &b, &c, &d, &f).is_err(), "zona {}", k);
    }

    // K2-4: the damage, one AdamW step from the resumed state.
    let (mut w1, mut v1) = (w.clone(), v.clone());
    let mut m1 = m.clone();
    let g = r.vec(n, 1e-2);
    adamw(&mut w1, &mut m1, &mut v1, &g, 4, 3e-4);
    let bad: Vec<usize> = (0..n).filter(|&k| !w1[k].is_finite()).collect();
    println!(
        "T502 K2-4 (SIMULARE): dupa un pas AdamW, greutati nefinite la {:?} (din {})",
        bad, n
    );
    assert_eq!(bad, vec![i]);
}

#[test]
fn t502_k5_data_fingerprint() {
    let sig = "vocabular 16384 E 768 capete 12 straturi 12 context 1024; pasi 117204; lot 6 x 1024; date reale S141; mixt 1; F7 0";
    let fa = sha256_hex(b"ferestre.bin A");
    let fb = sha256_hex(b"ferestre.bin B");
    let ix = sha256_hex(b"index.json");

    // K5-1
    let s_a = with_data(sig, &fa, &ix).unwrap();
    let s_a2 = with_data(sig, &fa, &ix).unwrap();
    let s_b = with_data(sig, &fb, &ix).unwrap();
    println!("T502 K5-1: {}", s_a);
    assert_eq!(data_of(&s_a), Some((sig, fa.as_str(), ix.as_str())));
    assert_eq!(s_a, s_a2);
    assert_ne!(s_a, s_b);
    assert_eq!(data_of(sig), None);

    // K5-2
    let v_same = resume_data_verdict(&s_a, &s_a);
    let v_data = resume_data_verdict(&s_b, &s_a);
    let v_old = resume_data_verdict(sig, &s_a);
    let other = with_data(&sig.replace("lot 6 x", "lot 3 x"), &fa, &ix).unwrap();
    let v_row = resume_data_verdict(&other, &s_a);
    let v_row_old = resume_data_verdict(&sig.replace("lot 6 x", "lot 3 x"), &s_a);
    println!(
        "T502 K5-2: aceeasi {:?}\n  alte date {:?}\n  vechi {:?}\n  alt rand {:?}\n  alt rand vechi {:?}",
        v_same, v_data, v_old, v_row, v_row_old
    );
    assert!(v_same.is_ok());
    assert!(v_data.unwrap_err().contains("alte date"));
    assert!(v_old.unwrap_err().contains("fara amprenta datelor"));
    assert!(v_row.unwrap_err().contains("altui rand"));
    assert!(v_row_old.unwrap_err().contains("altui rand"));

    // K5-3
    assert!(with_data(sig, &fa[..63], &ix).is_err());
    assert!(with_data(sig, &fa.to_uppercase(), &ix).is_err());
    assert!(with_data(sig, &fa, "zz").is_err());
    assert!(with_data(&s_a, &fa, &ix).is_err());
    assert!(resume_data_verdict(&s_a, sig).is_err());
}

#[test]
fn t502_k3_board_rounding_masks_nan() {
    let mut r = Rng(0x5023_0003);
    // K3-1: finite inputs, the board model = today's GPU-order model, bit for bit (rows and transposed columns).
    for &(rows, cols, sc) in &[
        (8usize, 128usize, 1.0f32),
        (64, 256, 3e-3),
        (32, 768, 40.0),
        (5, 7, 1e-30),
    ] {
        let mut x = r.vec(rows * cols, sc);
        x[3] = 0.0;
        for ulps in [-1, 0, 1] {
            assert_eq!(
                quantize_rows_board(&x, rows, cols, ulps).unwrap(),
                quantize_rows_gpu_order(&x, rows, cols, ulps).unwrap()
            );
            assert_eq!(
                quantize_cols_t_board(&x, rows, cols, ulps).unwrap(),
                quantize_cols_t_gpu_order(&x, rows, cols, ulps).unwrap()
            );
        }
    }
    println!(
        "T502 K3-1 (MODEL): intrari finite, modelul placii = modelul de azi, la bit (4 forme x 3 erori MUFU.RCP)"
    );

    // K3-2: a NaN in row 2.
    let (rows, cols) = (8usize, 128usize);
    let x = r.vec(rows * cols, 0.5);
    let mut xn = x.clone();
    let at = 2 * cols + 17;
    xn[at] = f32::NAN;
    let mut x0 = x.clone();
    x0[at] = 0.0; // the row's scale without the NaN = with a 0 there (the maximum ignores NaN)
    let oracle = quantize_rows(&xn, rows, cols);
    let qb = quantize_rows_board(&xn, rows, cols, 0).unwrap();
    let q0 = quantize_rows_board(&x0, rows, cols, 0).unwrap();
    println!(
        "T502 K3-2 (MODEL): oracolul {:?}; placa: q = {}, scara {:e} (fara NaN {:e})",
        oracle.as_ref().err(),
        qb.q[at],
        qb.s[2],
        q0.s[2]
    );
    assert!(oracle.is_err());
    assert_eq!(qb.q[at], -127);
    assert_eq!(qb.s, q0.s);
    assert!(
        (0..rows * cols)
            .filter(|&k| k != at)
            .all(|k| qb.q[k] == q0.q[k])
    );

    // K3-3: +infinity and −infinity.
    let mut xi = x.clone();
    xi[5 * cols + 3] = f32::INFINITY;
    xi[6 * cols + 9] = f32::NEG_INFINITY;
    let qi = quantize_rows_board(&xi, rows, cols, 0).unwrap();
    let small = (0..cols)
        .filter(|&c| c != 3 && qi.q[5 * cols + c] != 0)
        .count();
    println!(
        "T502 K3-3 (MODEL): +inf -> q {}, scara {}; -inf -> q {}, scara {}; valori nenule ramase in randul cu +inf: {} din {}",
        qi.q[5 * cols + 3],
        qi.s[5],
        qi.q[6 * cols + 9],
        qi.s[6],
        small,
        cols - 1
    );
    assert_eq!((qi.q[5 * cols + 3], qi.s[5]), (-127, 1.0));
    assert_eq!((qi.q[6 * cols + 9], qi.s[6]), (-127, 1.0));

    // K3-4: the masking to the end — the 8-bit product from the copy with the NaN is all numbers.
    let (m, n, k) = (rows, 64usize, cols);
    let wt = r.vec(n * k, 0.05);
    let qw = quantize_rows_board(&wt, n, k, 0).unwrap();
    let p = product_tb(&qb, &qw, m, n, k).unwrap();
    let y = rescale_gpu_order(&p, m, n, &qb.s, &qw.s, None).unwrap();
    let bad = count_nonfinite(&y);
    let p0 = product_tb(&q0, &qw, m, n, k).unwrap();
    let y0 = rescale_gpu_order(&p0, m, n, &q0.s, &qw.s, None).unwrap();
    let moved = (0..m * n).filter(|&j| y[j] != y0[j]).count();
    println!(
        "T502 K3-4 (MODEL): intrarea are {} nefinite; iesirea: {} nefinite din {}; iesiri schimbate de NaN: {} (toate in randul 2: {})",
        count_nonfinite(&xn),
        bad,
        m * n,
        moved,
        (0..m * n).filter(|&j| y[j] != y0[j]).all(|j| j / n == 2)
    );
    assert_eq!(count_nonfinite(&xn), 1);
    assert_eq!(bad, 0);
    assert!(moved > 0 && (0..m * n).filter(|&j| y[j] != y0[j]).all(|j| j / n == 2));
}
