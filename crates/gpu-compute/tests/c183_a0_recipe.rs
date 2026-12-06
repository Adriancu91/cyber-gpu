//! T433 (C-183 A0 part 2, CALCUL — procesor, nimic de placă): the recipe of Kronos's start package → `RunConfig`.
//!
//! The fixtures in `date/reteta_s160/` are written by `tools/c183_a0/reteta_fixtura.py` with Kronos's own code
//! (`pachet_os._argv_din`, `laborator_date.parser`, `laborator_trepte.setari_model`, `ModelTrepte.rata_dupa_ceas` /
//! `secunde_bucati`, imported unchanged) for the S160_A_t38 command published in Kronos's report. Predictions R1–R6:
//! `docs/C-183_A0_PACHET.md` §5.3.

use gpu_compute::kfe1::Windows;
use gpu_compute::run_loop::{KronosArgs, RunConfig};
use gpu_compute::train::Arch;

const FIXTURE: &str = include_str!("date/reteta_s160/reteta_fixtura.json");
const EXPECTED: &str = include_str!("date/reteta_s160/asteptat.txt");

/// The command as Kronos's report writes it (§(1) with the §(3) replacements), all options spelled out.
const REPORT_COMMAND: &str = "python -X utf8 unelte/laborator_date.py --reteta 1 --k 4 --minute 38 --minute-bucati 15.2 \
    --incalzire-minute 1.9 --racire-minute 9.5 --adunare 2 --rata 6e-4 --fara-r1 --samanta 1163 --martori \
    --dispozitiv cuda --amestec en=0.410299,wiki=0.130188,web=0.122627,carti=0.042605,ro_alt=0.039309,cod=0.174698,numere=0.080274 \
    --iesire lucru/laborator/S160_A_t38";

fn f64_bits(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

fn expected(name: &str) -> &'static str {
    EXPECTED
        .lines()
        .find_map(|l| l.strip_prefix(name).and_then(|r| r.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("{name} missing"))
}

/// `comanda_windows` from the fixture JSON (a one-line string; no escapes in it).
fn comanda_windows() -> &'static str {
    let key = "\"comanda_windows\": \"";
    let s = &FIXTURE[FIXTURE.find(key).unwrap() + key.len()..];
    &s[..s.find('"').unwrap()]
}

/// A number from the fixture's `argumente` block (`"name": value`).
fn argument(name: &str) -> f64 {
    let a = &FIXTURE
        [FIXTURE.find("\"argumente\"").unwrap()..FIXTURE.find("\"comanda_windows\"").unwrap()];
    let key = alloc_key(name);
    let s = &a[a.find(&key).unwrap() + key.len()..];
    s[..s.find([',', '\n']).unwrap()].trim().parse().unwrap()
}

fn alloc_key(name: &str) -> String {
    format!("\"{name}\": ")
}

#[test]
fn t433_r1_r2_s160_a_t38_same_bits_as_kronos() {
    let a = KronosArgs::from_command(comanda_windows()).unwrap();
    let c = RunConfig::from_kronos(&a);
    // R1: every setting = Kronos's, bit for bit.
    assert_eq!(c.budget_s.to_bits(), f64_bits(expected("buget")).to_bits());
    assert_eq!(
        c.patch_s.to_bits(),
        f64_bits(expected("prag_bucati")).to_bits()
    );
    assert_eq!(
        c.lr.warmup_s.to_bits(),
        f64_bits(expected("incalzire")).to_bits()
    );
    assert_eq!(
        c.lr.cooldown_s.to_bits(),
        f64_bits(expected("racire")).to_bits()
    );
    assert_eq!(
        c.lr.peak.to_bits(),
        f64_bits(expected("rata_varf")).to_bits()
    );
    assert_eq!(
        c.signal_every_s.to_bits(),
        f64_bits(expected("semnale")).to_bits()
    );
    assert_eq!(c.micro.to_string(), expected("adunare"));
    assert_eq!(c.batch.to_string(), expected("lot"));
    assert_eq!(c.ctx.to_string(), expected("context"));
    assert_eq!(a.k_bucata().to_string(), expected("k"));
    assert_eq!(c.max_steps, 0);
    assert_eq!(
        (c.budget_s, c.patch_s, c.lr.warmup_s, c.lr.cooldown_s),
        (2280.0, 912.0, 114.0, 570.0)
    );
    assert_eq!(c.symbols_per_step(), 12_288);
    // R2: the rate and the phase at 24 chosen seconds = rata_dupa_ceas / secunde_bucati.
    let mut n = 0;
    for l in EXPECTED.lines().filter(|l| l.starts_with("rata ")) {
        let p: Vec<&str> = l.split(' ').collect();
        let (now, rate) = (f64_bits(p[1]), f64_bits(p[2]));
        assert_eq!(
            c.lr.at(now, c.budget_s).to_bits(),
            rate.to_bits(),
            "rate at {now}"
        );
        assert_eq!(
            if now < c.patch_s {
                "bucati"
            } else {
                "simboluri"
            },
            p[3],
            "phase at {now}"
        );
        n += 1;
    }
    assert_eq!(n, 24);
}

#[test]
fn t433_r3_round_trip_and_report_command() {
    let a = KronosArgs::from_command(comanda_windows()).unwrap();
    // The 14 fields = the fixture's `argumente` (vars of Kronos's parser).
    let fields: [(&str, f64); 14] = [
        ("reteta", a.reteta as f64),
        ("minute", a.minute),
        ("k", a.k as f64),
        ("minute_bucati", a.minute_bucati),
        ("straturi", a.straturi as f64),
        ("capete", a.capete as f64),
        ("n_emb", a.n_emb as f64),
        ("context", a.context as f64),
        ("lot", a.lot as f64),
        ("adunare", a.adunare as f64),
        ("rata", a.rata),
        ("incalzire_minute", a.incalzire_minute),
        ("racire_minute", a.racire_minute),
        ("secunde_intre_randuri", a.secunde_intre_randuri),
    ];
    for (name, v) in fields {
        assert_eq!(v.to_bits(), argument(name).to_bits(), "{name}");
    }
    // The same recipe written with every option spelled out (the report's command) → the same arguments.
    assert_eq!(KronosArgs::from_command(REPORT_COMMAND).unwrap(), a);
    // Only the options, without the program.
    let opts = comanda_windows().split("laborator_date.py").nth(1).unwrap();
    assert_eq!(KronosArgs::from_command(opts).unwrap(), a);
}

#[test]
fn t433_r4_defaults() {
    let a0 = KronosArgs::from_command("--reteta 0 --iesire x").unwrap();
    assert_eq!(a0, KronosArgs::DEFAULT);
    let c0 = RunConfig::from_kronos(&a0);
    assert_eq!(
        (c0.budget_s, c0.patch_s, c0.micro, c0.batch, c0.ctx),
        (3600.0, 0.0, 8, 12, 512)
    );
    assert_eq!(a0.k_bucata(), 1);
    let c1 = RunConfig::from_kronos(&KronosArgs::from_command("--reteta 1 --iesire x").unwrap());
    assert_eq!(c1.patch_s, 2400.0);
    // A patch phase longer than the budget stops at the budget (min, as Kronos).
    let c2 = RunConfig::from_kronos(
        &KronosArgs::from_command("--reteta 1 --minute 10 --iesire x").unwrap(),
    );
    assert_eq!(c2.patch_s, 600.0);
}

#[test]
fn t433_r5_refusals() {
    for bad in [
        "--reteta 1 --iesire x --necunoscut 3",
        "--reteta 1 --iesire x --amestec-2 en=1 --minut-schimb 5",
        "--reteta 1 --minute",
        "--reteta 1 --minute abc",
        "--reteta 1 --minute nan",
        "--reteta 2",
        "--minute 38 --iesire x",
        "--reteta 1 --k 1",
        "--reteta 1 --minute-bucati 0",
        "--reteta 0 --lot 0",
        "--reteta 0 --k -4",
        "--reteta 0 --minute=38",
        "--reteta 0 --iesire",
        "",
    ] {
        assert!(KronosArgs::from_command(bad).is_err(), "{bad:?}");
    }
    // Recipe 0 does not use K / minute_bucati, as `argumente_din_rulare`.
    assert!(KronosArgs::from_command("--reteta 0 --k 1 --minute-bucati 0").is_ok());
}

/// A `ferestre.bin` with this header (after the package's FORMAT.md) and one step of windows.
fn kfe1(accumulation: u32, batch: u32, context: u32, k: u32) -> Vec<u8> {
    let groups = ["en", "wiki", "web", "carti", "ro_alt", "cod", "numere"];
    let mut f = b"KFE1".to_vec();
    f.extend(1u32.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    for v in [accumulation, batch, context, k, groups.len() as u32] {
        f.extend(v.to_le_bytes());
    }
    for g in groups {
        f.extend((g.len() as u32).to_le_bytes());
        f.extend(g.as_bytes());
    }
    let n = (accumulation * batch) as usize;
    for i in 0..n {
        f.extend((i as i64 * 1000).to_le_bytes());
    }
    f.extend((0..n).map(|i| (i % 7) as u8));
    f
}

#[test]
fn t433_r6_package_must_match_the_recipe() {
    let a = KronosArgs::from_command(comanda_windows()).unwrap();
    let ok = Windows::parse(&kfe1(2, 12, 512, 4)).unwrap();
    assert!(a.check_windows(&ok).is_ok());
    for w in [
        kfe1(2, 6, 512, 4),
        kfe1(2, 12, 512, 1),
        kfe1(2, 12, 256, 4),
        kfe1(8, 12, 512, 4),
    ] {
        assert!(a.check_windows(&Windows::parse(&w).unwrap()).is_err());
    }
    // Recipe 0 wants K = 1 in the list.
    let a0 = KronosArgs { reteta: 0, ..a };
    assert!(a0.check_windows(&ok).is_err());
    assert!(
        a0.check_windows(&Windows::parse(&kfe1(2, 12, 512, 1)).unwrap())
            .is_ok()
    );
    let arch = Arch {
        vocab: 16_384,
        ctx: 512,
        n_emb: 768,
        heads: 12,
        layers: 12,
    };
    assert!(a.check_arch(&arch).is_ok());
    assert!(a.check_arch(&Arch { layers: 11, ..arch }).is_err());
    assert!(a.check_arch(&Arch { ctx: 513, ..arch }).is_err());
}
