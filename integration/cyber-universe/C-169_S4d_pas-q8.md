# C-169 S4d — rândul pasului întreg pe 8 biți (`--pas-q8`) pentru OS

**Pentru:** sesiunea OS și centrul de comandă (cererea centrului din 1 dec, 12:47). **De la:** Cyber-GPU, sesiunea 328
(1 dec 2026). Planul, predicțiile (scrise înainte de cod și de placă) și rezultatele din simulare:
`docs/C-169_PAS_8BITI_PLAN.md` §24–§26. **Nimic din pasul acesta n-a rulat încă pe placă ca pas întreg**; piesele lui
(cele 8 programe) au rulat pe placă una câte una în os-542 / os-543 (36 / 36 rânduri „aceiași biți”).

## 1. Ce e
Modulul `nvidia_ga104::q8_train` (doar adăugări). Se pune **după** împachetarea P3p de azi prin RAM (`--pas-v9-nt-plin`,
`batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`), pe aceeași zonă — exact ca `v10_step`, dar **în locul** lui
(cele două nu se pun împreună: amândouă rescriu qkv; pasul pe 8 biți peste v10 e un pas ulterior).

```rust
use nvidia_ga104::q8_train as qt;
// o dată pe pornire: încarcă 8 programe (aliniate la 256 B, fiecare încape în 64 KiB):
//   q8_step::{ROWS, COLMAX, COLS_T}.code, ln_fwd::LN_FWD_Q8,
//   mm_s8_v9::V9N_NT_RS.code, mm_s8_v9::Tail::{Res, GeluFwd, GeluBack}.program().code
let progs = qt::Q8Programs { rows, colmax, cols_t, ln_fwd_q8, rs, rs_res, rs_geluf, rs_gelu };
// la fiecare pas, după împachetarea P3p prin RAM -> (zone, qmds, picks), cu n_in = v_ram.copies_in.len():
let bytes = 4 * plan.n_params as u64;
let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), q8_base)?;        // q8_base: zona nouă, mai jos
let (qmds2, kinds) = qt::finish(&mut zone, ctl_va, &ml, &qmds, n_in, &picks, &p, progs)?;
// trimite zone (acum mai lungă, la capăt) și qmds2 în loc de qmds
// profilul: StepProfile::from_mixed(&ml, &picks)?.with_copies(n_in, n_out)?.with_q8(&kinds)?
```

- `q8_base`: o zonă nouă în memoria plăcii, aliniată la 256 B, care nu atinge greutățile, gradientul și niciun buffer al
  pasului: **189 947 904 B (~181 MiB) la lot 6**, 176 971 776 B (~169 MiB) la lot 2 (`p.bytes`). Din ea, 170 459 136 B sunt
  copiile int8 ale greutăților (refăcute de pas la începutul lui), restul zona de lucru. Nu trebuie golită.
- Zona de control crește cu 432 de locuri × 0x900 = **995 328 B** (cbuf + QMD pentru cele 144 de copii și 264 de rotunjiri,
  plus cele 24 de LayerNorm-uri mutate pe `ln_fwd_q8`).
- Pe pas: **P3p + 144 lansări de copii ale greutăților + 264 rotunjiri = 820 + copiile lotului** (lot 2 și lot 6; prin RAM
  5 + 2 copii → 827). `finish` lasă copiile lotului primele și neatinse, apoi copiile greutăților, apoi lista P3p cu
  rotunjirile fiecărui produs chiar înaintea lui, apoi copiile de ieșire (testul T340, mai jos).
- `finish` refuză (zona neatinsă) dacă un program lipsește sau nu e aliniat, dacă un produs nu mai e cel citit de `plan`
  sau dacă un QMD are altă treaptă decât 17 / 26. Treptele SM: produsele pe 100 KiB (26), restul pe 64 KiB (17).

Exemplul complet: `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` — T340 (`t340_d1_d3_q8_via_ram`, prin RAM,
cu încărcarea programelor în `board_q8`) și T339 (5 pași).

## 2. Rândul de cerut (propunere; hotărăște centrul)
Cererea de viteză **reînnoită imediat înaintea fiecărui grup** (ca la `--q8-s2-viteza`); un rând care iese din fereastră se
marchează `IN AFARA FERESTREI` și nu se judecă pe timp.
1. **`--pas-q8` lot 2, date reale, 10 pași** (rețeta S141 / S144 Q3: #513, sămânța 1134, lr 5e-5, F32) — judecat față de
   **oracolul Q3 al lui Kronos** (`integrare/kronos/ORACOL_Q8/S144_Q3_l2_f32/rezultat.json`), nu față de S141.
2. **Martorul `--pas-v10` lot 6** (aceeași pornire).
3. **`--pas-q8` lot 6** (cu profilul legat, dacă se poate: `with_q8`).

## 3. Predicțiile (scrise înainte; `docs/C-169_PAS_8BITI_PLAN.md` §26)
| # | Ce | Prezis |
|---|---|---|
| Q1 | lot 2, pasul 1: pierderea față de Q3 (1,078878) | ≤ 2·10⁻⁴ relativ |
| Q2 | lot 2, pașii 2–10: pierderea față de Q3 | ≤ 2·10⁻³ relativ pe fiecare pas |
| Q3 | lot 2, pasul 1: \|q8 − Q3\| față de \|q8 − S141\| (S141 = 1,067867, cu 0,011 mai jos) | de cel puțin 10 ori mai mic — dovada că rulează chiar pe 8 biți |
| Q4 | lot 2, pasul 1: norma gradientului față de Q3 (3,764891; S141 are 3,689983) | ≤ 1 % |
| Q5 | lansări pe pas | 820 + copiile lotului |
| Q6 | lot 6, timpul pe pas | 96–103 ms (DEDUS ~99,3) |
| Q7 | lot 6, față de martorul `--pas-v10` din aceeași pornire | net −5…−12 ms |
| Q8 | profilul: grupul `q8:copie-greutati` | 4–7 ms pe pas; `q8_cols_t` cel mai scump ajutător |

**De ce nu „bit cu bit” pe pas:** rotunjirea pe 8 biți a gradientului se poartă ca un zgomot de ~1–2 %; o diferență de 1 ulp
la intrare (atenția pe nucleele tensoriale, f32 față de f64) mută câteva valori peste o margine de rotunjire. În simulare
(T339) pasul e la ~2 % de oracolul pe 8 biți pe gradient, dar pierderea la 10⁻⁴. Biții exacți rămân verificați pe fiecare
Linear (`--q8-s2`).

**Regula de citire (scrisă înainte).** Q1 sau Q3 ratat → oprire și căutare pe Linear, fără praguri lărgite. Q1–Q4 trecute
și lot 6 net mai bun de −4 ms față de v10 → pista continuă (S2b, apoi 8 biți peste v10); între −4 și 0 → continuă doar
cu S2b (`q8_cols_t` v2); mai slab de 0 → regula de oprire.

## 4. Ce e nou pentru placă
Nimic nou ca program: cele 8 programe sunt cele din os-542 / os-543. Nou e doar **lipirea lor în pas** (QMD-urile construite
cu aceeași funcție ca azi). Fără registre ale plăcii, fără firmware. Memorie în plus: ~181 MiB la lot 6 (sub bugetul de
~7 GB al workstation-ului, lângă pasul de azi).

## 5. Adăugat în aceeași sesiune: S2b, `q8_cols_t` v2 (opțional, după rândul de mai sus)
`q8_cols_t` (singurul program lent, ~198 GB/s în os-543) are acum o a doua variantă care scrie copia transpusă pe rândurile ei
(`q8_step::COLS_T_V2`, aceleași argumente, aceeași grilă, aceiași biți; memoria comună 4 608 B în loc de 256). Legarea:
- încarcă `nvidia_ga104::q8_step::COLS_T_V2.code` la adresa pe care o dai în `Q8Programs::cols_t` (în locul lui `COLS_T.code`);
- în pas: `qt::finish_cols_t_v2(...)` cu exact aceleași argumente ca `qt::finish` (aceeași listă de QMD-uri);
- în rândul scurt: `q8_linear::launches_cols_t_v2(...)` în loc de `launches` (`--q8-s2` cu v2).

Rândul propus: `--pas-q8-v2` lot 6, **după** `--pas-q8` lot 6 din aceeași pornire (cererea de viteză reînnoită înainte).
Predicții (scrise înainte, `docs/C-169_PAS_8BITI_PLAN.md` §28): pierderile = rândul `--pas-q8` (aceiași biți, E6); pasul
**−4…−7 ms** față de `--pas-q8` (E5); dacă rulează și `--q8-s2` cu v2: `q8_cols_t` pe 3 072 × 3 072 **100–140 µs** (azi 237, E3),
pe 768 × 3 072 / 3 072 × 768 30–45 µs (azi 45–57, E4). Nou pentru placă: un singur program (`q8_cols_t_v2`, SHA-256 `533fd020…`);
fără registre ale plăcii, fără firmware.
