//! T432 (C-183 A0, CALCUL — procesor, nimic de placă): reading Kronos's start package.
//!
//! The fixtures in `date/pachet_a0_mic/` are written by `tools/c183_a0/genereaza_fixturi.py`: the two `.kgr` by
//! Kronos's own writer (`cyberspace/unelte/exporta_greutati.scrie`, with the 15 keys of `kgr1_in_model_pt.chei_kgr1`),
//! the two `ferestre_*.kfe1` (not `.bin`: `.gitignore` keeps every `.bin` out, for the firmware rule) after the package's FORMAT.md. Predictions A1–A3, F1–F3: `docs/C-183_A0_PACHET.md`.

use gpu_compute::card::ModelCard;
use gpu_compute::kfe1::{self, NO_GROUP, Windows};
use gpu_compute::kgr1::{self, OwnedValue};
use gpu_compute::run_loop::Phase;
use gpu_compute::train::Arch;

const A: Arch = Arch {
    vocab: 16,
    ctx: 8,
    n_emb: 8,
    heads: 2,
    layers: 1,
};

const START: &[u8] = include_bytes!("date/pachet_a0_mic/start.kgr");
const TRAINED: &[u8] = include_bytes!("date/pachet_a0_mic/antrenat.kgr");
const W_MIX: &[u8] = include_bytes!("date/pachet_a0_mic/ferestre_amestec.kfe1");
const W_UNI: &[u8] = include_bytes!("date/pachet_a0_mic/ferestre_uniform.kfe1");
const GROUPS: [&str; 7] = ["en", "wiki", "web", "carti", "ro_alt", "cod", "numere"];

/// The numbers the fixture script puts in tensor `t` (same formula as Python; every value is k / 64, exact in f32).
fn params(plus: i64) -> Vec<Vec<f32>> {
    A.tensors()
        .iter()
        .enumerate()
        .map(|(t, s)| {
            (0..s.elements() as i64)
                .map(|i| (((i * 37 + t as i64 * 11 + plus) % 101 - 50) as f64 / 64.0) as f32)
                .collect()
        })
        .collect()
}

fn bits(v: &[Vec<f32>]) -> Vec<u32> {
    v.iter().flatten().map(|x| x.to_bits()).collect()
}

/// A1 + A2: Kronos's start read; keys carried with a new `sursa`; the trained model written by us = Kronos's writer
/// byte for byte.
#[test]
fn t432a_start_read_keys_carried_same_bytes_as_kronos() {
    // the start: tensors, card
    let start = kgr1::params_for(&A, kgr1::read_f32(START).unwrap()).unwrap();
    assert_eq!(bits(&start), bits(&params(0)));
    let card = ModelCard::from_kgr1(START).unwrap();
    assert_eq!(card.form(), (1, 2, 8, 8, 16));
    // A2: the keys
    let keys = kgr1::read_keys(START).unwrap();
    assert_eq!(keys.len(), 15);
    let carried = kgr1::carry_keys(&keys, &A, "OS: T432").unwrap();
    assert_eq!(carried.len(), 15);
    for ((k0, v0), (k1, v1)) in keys.iter().zip(&carried) {
        assert_eq!(k0, k1);
        if k0 == "sursa" {
            assert_eq!(v0, &OwnedValue::Text("S165 start (fixtura T432)".into()));
            assert_eq!(v1, &OwnedValue::Text("OS: T432".into()));
        } else {
            assert_eq!(v0, v1, "{k0}");
        }
    }
    let setari = carried.iter().find(|(k, _)| k == "kronos.setari").unwrap();
    match &setari.1 {
        OwnedValue::Text(t) => assert!(t.contains("încercare ș ț â î ă"), "{t}"),
        v => panic!("{v:?}"),
    }
    assert_eq!(
        carried.last().unwrap(),
        &("kronos.metadata".into(), OwnedValue::Text(String::new()))
    );
    // A1: the trained model, whole file and in pieces (header + tensors, as the OS writes it)
    let trained = params(1);
    let kv = kgr1::key_values(&carried);
    let f = kgr1::write_f32(&A, &kv, &trained).unwrap();
    assert_eq!(f.len(), TRAINED.len());
    assert!(f == TRAINED, "alti octeti decat scriitorul Kronos");
    let mut pieces = kgr1::header_f32(&kv, &A.tensors());
    for t in &trained {
        pieces.extend_from_slice(&kgr1::tensor_bytes(t));
    }
    assert!(pieces == TRAINED);
    // and the written file carries the keys again (a second run in the OS could start from it)
    assert_eq!(kgr1::read_keys(&f).unwrap(), carried);
}

fn without(keys: &[(String, OwnedValue)], drop: &str) -> Vec<(String, OwnedValue)> {
    keys.iter().filter(|(k, _)| k != drop).cloned().collect()
}

fn with(keys: &[(String, OwnedValue)], key: &str, v: OwnedValue) -> Vec<(String, OwnedValue)> {
    keys.iter()
        .map(|(k, old)| {
            if k == key {
                (k.clone(), v.clone())
            } else {
                (k.clone(), old.clone())
            }
        })
        .collect()
}

/// A3: refusals — a missing `kronos.*` key, `fel` q8_0, another shape, and today's G1 file (the gap found).
#[test]
fn t432b_carry_refusals() {
    let keys = kgr1::read_keys(START).unwrap();
    for k in kgr1::KRONOS_BACK_KEYS {
        assert!(
            kgr1::carry_keys(&without(&keys, k), &A, "x").is_err(),
            "{k}"
        );
    }
    assert!(kgr1::carry_keys(&without(&keys, "sursa"), &A, "x").is_err());
    // kronos.metadata is optional on Kronos's side
    assert!(kgr1::carry_keys(&without(&keys, "kronos.metadata"), &A, "x").is_ok());
    let q8 = with(&keys, "fel", OwnedValue::Text("q8_0".into()));
    assert!(kgr1::carry_keys(&q8, &A, "x").is_err());
    let emb = with(&keys, "n_emb", OwnedValue::Int(16));
    assert!(kgr1::carry_keys(&emb, &A, "x").is_err());
    let other = Arch { layers: 2, ..A };
    assert!(kgr1::carry_keys(&keys, &other, "x").is_err());
    // a file written today by G1 (`kronos_f32_keys`): readable, but it cannot go back to model.pt
    let g1 = kgr1::write_f32(&A, &kgr1::kronos_f32_keys(&A, "G1", None), &params(1)).unwrap();
    let g1_keys = kgr1::read_keys(&g1).unwrap();
    assert!(g1_keys.iter().all(|(k, _)| !k.starts_with("kronos.")));
    assert!(kgr1::carry_keys(&g1_keys, &A, "x").is_err());
    // read_keys never panics on a cut file
    for n in 0..START.len().min(2048) {
        let _ = kgr1::read_keys(&START[..n]);
    }
    assert!(kgr1::read_keys(&START[..100]).is_err());
}

/// F1: the size formula gives the real package's size from the hub card (3 520 029 o).
#[test]
fn t432c_real_package_size() {
    assert_eq!(16_296u64 * 2 * 12, 391_104);
    assert_eq!(
        kfe1::file_size(16_296, 2, 12, &GROUPS),
        Some(3_520_029),
        "marimea din fisa"
    );
    assert_eq!(kfe1::file_size(u64::MAX, 2, 12, &GROUPS), None);
}

/// F2: reading the two small files written after FORMAT.md.
#[test]
fn t432d_read_windows() {
    for (f, uniform) in [(W_MIX, false), (W_UNI, true)] {
        let w = Windows::parse(f).unwrap();
        assert_eq!(
            (w.steps, w.accumulation, w.batch, w.context, w.k),
            (3, 2, 4, 512, 4)
        );
        assert_eq!(w.groups, GROUPS);
        assert_eq!(w.len(), 24);
        assert_eq!(
            Some(f.len() as u64),
            kfe1::file_size(3, 2, 4, &GROUPS),
            "F1 pe fisierul mic"
        );
        for i in 0..24usize {
            let want = (i as i64 * 7919 + 3) % 1_000_003 + (1i64 << 33);
            assert_eq!(w.start(i), Some(want));
            let g = if uniform { NO_GROUP } else { (i * 5 % 7) as u8 };
            assert_eq!(w.group(i), Some(g));
        }
        assert_eq!(w.start(24), None);
        // the order from the card: i = (step × accumulation + micro) × batch + j
        assert_eq!(w.index(0, 0, 0), Some(0));
        assert_eq!(w.index(0, 1, 0), Some(4));
        assert_eq!(w.index(1, 0, 3), Some(11));
        assert_eq!(w.index(2, 1, 3), Some(23));
        assert_eq!(w.index(3, 0, 0), None);
        assert_eq!(w.index(0, 2, 0), None);
        assert_eq!(w.index(0, 0, 4), None);
        let b = w.batch_starts(1, 1).unwrap();
        assert_eq!(b.len(), 4);
        assert_eq!(b[0], w.start(12).unwrap());
        assert_eq!(w.window_len(Phase::Patches), 516);
        assert_eq!(w.window_len(Phase::Tokens), 513);
        let counts = w.group_counts(3);
        assert_eq!(counts.iter().sum::<u64>(), 24);
        if uniform {
            assert_eq!(counts[7], 24);
        } else {
            assert_eq!(counts[7], 0);
            assert_eq!(w.group_counts(1).iter().sum::<u64>(), 8);
        }
        // our writer gives the same bytes as the FORMAT.md writer of the fixture script
        let starts: Vec<i64> = (0..24).map(|i| w.start(i).unwrap()).collect();
        let groups: Vec<u8> = (0..24).map(|i| w.group(i).unwrap()).collect();
        let again = kfe1::write(3, 2, 4, 512, 4, &GROUPS, &starts, &groups).unwrap();
        assert!(again == f);
    }
}

/// F3: refusals, never a panic.
#[test]
fn t432e_window_refusals() {
    let ok = W_MIX.to_vec();
    let mut m = ok.clone();
    m[0] = b'X';
    assert!(Windows::parse(&m).is_err());
    let mut v = ok.clone();
    v[4] = 2;
    assert!(Windows::parse(&v).is_err());
    let mut longer = ok.clone();
    longer.push(0);
    assert!(Windows::parse(&longer).is_err());
    assert!(Windows::parse(&ok[..ok.len() - 1]).is_err());
    let mut g = ok.clone();
    let last = g.len() - 1;
    g[last] = 7;
    assert!(Windows::parse(&g).is_err());
    g[last] = NO_GROUP;
    assert!(Windows::parse(&g).is_ok());
    let mut neg = ok.clone();
    let first_start = 36 + GROUPS.iter().map(|s| 4 + s.len()).sum::<usize>();
    neg[first_start + 7] = 0x80;
    assert!(Windows::parse(&neg).is_err());
    let mut huge = ok.clone();
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Windows::parse(&huge).is_err());
    for n in 0..ok.len() {
        assert!(Windows::parse(&ok[..n]).is_err(), "taiat la {n}");
    }
}
