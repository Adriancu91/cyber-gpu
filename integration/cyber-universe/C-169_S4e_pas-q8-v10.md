# C-169 S4e — pasul pe 8 biți **cu capul pe v10** (`--pas-q8-v10`) pentru OS

**Pentru:** sesiunea OS și centrul de comandă. **De la:** Cyber-GPU, sesiunea 329 (1 dec 2026). Planul și predicțiile
(scrise înainte de cod și de placă, commit `da03023`) și rezultatele din simulare: `docs/C-169_PAS_8BITI_PLAN.md` §30–§31.
**Nimic din acest pas n-a rulat pe placă.** E opțional și vine **după** rândul `--pas-q8` (nota `C-169_S4d_pas-q8.md`):
fără `--pas-q8` măsurat întâi nu are cu ce se compara.

## 1. Ce e
Pasul pe 8 biți (`--pas-q8`) lasă capul legat (`inainte:logit`, cea mai mare înmulțire `_nt` a pasului) pe `mm_tc_v9_nt`.
`--pas-v10` (os-538) l-a mutat deja pe `mm_tc_v10_nt`, cu aceiași biți. Aici se pun **amândouă**: cele 144 de produse pe 8
biți ca în `--pas-q8` + capul pe v10 (`lnf` pe `ln_fwd_h16`, o lansare `f16_copy` a tabelului simbolurilor la începutul
pasului). qkv rămâne pe 8 biți (v10 nu-l mai atinge).

```rust
use nvidia_ga104::{q8_train as qt, v10_step as vs};
// o dată pe pornire: cele 8 programe ale lui --pas-q8 (Q8Programs) + cele 4 ale lui --pas-v10 (V10Programs:
//   mm_tc_v10::V10_NT.code, mm_tc_v10::V10N_NT.code, ln_fwd::LN_FWD_H16, f16_copy::F16_COPY)
// la fiecare pas, după împachetarea P3p prin RAM -> (zone, qmds, picks), n_in = v_ram.copies_in.len():
let bytes = 4 * plan.n_params as u64;
let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), q8_base)?;          // ca în --pas-q8
let f16_base = (p.base + p.bytes).div_ceil(1 << 20) << 20;                     // după zona pe 8 biți
let v = qt::plan_v10_head(&ml, &p, (plan.w, bytes), f16_base)?;               // NOU: doar capul
let (q1, k10) = vs::finish(&mut zone, ctl_va, &ml, &qmds, n_in, &picks, &v, v10_progs)?;   // ÎNTÂI v10
let (q2, k8) = qt::finish(&mut zone, ctl_va, &ml, &q1, n_in + v.copies.len(), &picks, &p, q8_progs)?; // APOI q8
// trimite zone și q2; profilul:
// StepProfile::from_mixed(&ml, &picks)?.with_copies(n_in, n_out)?.with_v10(&k10)?.with_q8(&k8)?
```

- **Ordinea contează:** întâi `vs::finish` (rescrie pe loc capul și `lnf`, pune `f16_copy` după copiile lotului), apoi
  `qt::finish` pe lista întoarsă de v10, cu `n_in + 1` — copia f16 trece neatinsă ca o copie a lotului.
- `plan_v10_head` refuză dacă zona copiilor f16 atinge zona pe 8 biți sau greutățile, ori dacă un `ln_fwd` ar fi cerut și de
  v10 și de q8.
- Memorie în plus față de `--pas-q8`: **29 884 416 B (~28,5 MiB) la lot 6**, 26 738 688 B la lot 2 (tabelul în f16, 25,2 MB +
  y-ul lui `lnf` în f16). Zona de control: încă 2 × 0x900 B (+ alinierea), în total +999 936 B față de P3p.
- Pe pas: **821 + copiile lotului** (820 ale lui `--pas-q8` + 1 `f16_copy`); prin RAM pe modelul mic 158 (T342).

Exemplul complet: `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` — `finish_q8_head` și T342
(`t342_v1_v4_513`, `t342_v5_mini_q8_over_v10`, cu drumul prin RAM).

## 2. Rândul de cerut (propunere; hotărăște centrul)
Doar după ce `--pas-q8` a trecut regula lui de citire (Q1–Q4). În aceeași pornire, cererea de viteză reînnoită înaintea
fiecărui rând: **`--pas-q8` lot 6** (martorul), **`--pas-q8-v10` lot 6**, apoi din nou amândouă (câștigul prezis e sub
zgomotul de ~0,5 ms de la un rând la altul, deci câte 2 citiri).

## 3. Predicțiile (scrise înainte; `docs/C-169_PAS_8BITI_PLAN.md` §30)
| # | Ce | Prezis |
|---|---|---|
| W1 | pierderile și normele față de `--pas-q8` din aceeași pornire | aceleași (aceiași biți) |
| W2 | lot 6, față de `--pas-q8` (media a 2 citiri) | net −0,1…−0,4 ms |
| W3 | profilul: `inainte:logit` pe v10; `f16_copy` | 2,2–2,6 ms; 0,15–0,30 ms |

**Regula de citire.** W1 ratat → oprire (greșeală de legare). W2 mai bun de −0,1 ms → capul pe v10 intră în pasul pe 8 biți;
altfel rămâne pe v9 (câștigul se poate lua mai târziu fără lansarea `f16_copy`, prin `opt_step_h16`).

## 4. Ce e nou pentru placă
Nimic nou ca program: cele 8 programe din os-542 / os-543 și cele 4 din os-538. Nou e doar că rulează în același pas. Fără
registre ale plăcii, fără firmware.
