# C-169 F4q — capul înapoi și eroarea pe f16 **peste pasul pe 8 biți** (`--pas-q8-cap`) pentru OS

**Pentru:** sesiunea OS și centrul de comandă. **De la:** Cyber-GPU, sesiunea 339 (2 dec 2026). Planul și predicțiile (scrise
înainte de cod, commit `cafb234`) și rezultatele din simulare: `docs/C-169_PAS_8BITI_PLAN.md` §37–§38; de unde vine ideea:
`docs/C-157_OS554.md` §1. **Nimic din acest pas n-a rulat pe placă ÎMPREUNĂ**; fiecare program a rulat deja pe placă
(os-553 / os-554).

## 1. Ce e
În rândurile pe 8 biți din os-554 (`--pas-q8 --pas-q8-v2 --pas-q8-v10`, 83,86 ms), capul **înapoi** și eroarea sunt încă pe
programele vechi: cap-dX `mm_tc_v7` ~4,0 ms, cap-dW `mm_tc_v9_tn` 3,1 ms, `xent` 1,45 ms. Pe calea f16 (implicit de la P6-313)
aceleași trei rulează pe `mm_tc_v10n_nn_t2` / `mm_tc_v10_tn` / `xent_o16` în ~5,9 ms. Aici le punem și peste pasul pe 8 biți.
**Fără program nou, fără cod nou de bibliotecă:** aceleași funcții ca la `--pas-v10-cap` + `-x16` + `-o16`, puse între
`v10_step::finish` și `q8_train::finish`.

```rust
use nvidia_ga104::{q8_train as qt, v10_head as vh, v10_step as vs, v10_xent16 as vx, v10_xent_o16 as vo16};
// o dată pe pornire: programele lui --pas-q8 (+ v2) și ale lui --pas-q8-v10, plus cele 3 ale capului f16 de pe calea f16:
//   mm_tc_v10::V10_TN.code, mm_tc_v10::V10N_NN.code (HeadPrograms, cu f16_copy-ul lui v10), xent_h16::XENT_H16, xent_o16::XENT_O16
// la fiecare pas, după împachetarea P3p prin RAM -> (zone, qmds, picks), n_in = v_ram.copies_in.len():
let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), q8_base)?;                    // ca în --pas-q8
let f16_base = (p.base + p.bytes).div_ceil(1 << 20) << 20;
let v = qt::plan_v10_head(&ml, &p, (plan.w, bytes), f16_base)?;                        // ca în --pas-q8-v10
let (q1, k10) = vs::finish(&mut zone, ctl_va, &ml, &qmds, n_in, &picks, &v, v10_progs)?; // ca în --pas-q8-v10
let first = n_in + v.copies.len();
// NOU (aceleași apeluri ca la --pas-v10-cap / -x16 / -o16, cu `first` de mai sus):
let dy_base = (f16_base + v.f16_bytes).div_ceil(1 << 20) << 20;                        // după copiile v10
let h = vh::plan(&ml, &v, dy_base, true)?;
let (q2, kh) = vh::finish(&mut zone, ctl_va, &ml, &q1, first, &picks, &h, head_progs)?;
let (q3, kx) = vx::finish(&mut zone, ctl_va, &ml, &q2, &kh, first, &h, xent_h16_va)?;
let ko = vo16::finish(&mut zone, ctl_va, &ml, &q3, first, &h, xent_o16_va)?;
// APOI q8, pe lista q3 (ca azi pe q1):
let (q4, k8) = qt::finish_cols_t_v2(&mut zone, ctl_va, &ml, &q3, first, &picks, &p, q8_progs)?;
// trimite zone și q4; profilul:
// StepProfile::from_mixed(&ml, &picks)?.with_copies(n_in, n_out)?.with_v10(&k10)?.with_v10_head(&kh)?
//     .with_v10_xent16(&kx)?.with_v10_xent_o16(&ko)?.with_q8(&k8)?
```

- **Ordinea contează:** lanțul capului **înaintea** lui `qt::finish` (care inserează rotunjiri și ar muta indicii). `vx::finish`
  scoate din nou copia dY inserată de `vh::finish` → lista `q3` are exact lungimea lui `q1`, deci `qt::finish` primește tot
  `first = n_in + v.copies.len()`.
- În T353 (SIMULARE) am folosit `qt::finish`; `finish_cols_t_v2` are aceleași argumente și aceiași biți (T341).
- **Memorie în plus** față de `--pas-q8-v10`: copia f16 a lui dY, **96 MiB la lot 6** (32 la lot 2), după copiile v10 ale capului
  (`h.f16_bytes`); dY f32 rămâne alocat dar nu mai e scris. Zona de control: +2 304 B. QMD-uri pe pas: **aceleași** ca
  `--pas-q8-v10` (821 + copiile lotului; prin RAM pe modelul mic 158).

Exemplul complet: `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` — `finish_q8_cap` și T353 (`t353_q1_q2_513`,
`t353_q3_mini_same_bits`, `t353_q4_through_ram`, cu drumul prin RAM).

## 2. Rândul de cerut (propunere; hotărăște centrul)
În aceeași pornire, rânduri alăturate și alternate, cererea de viteză reînnoită înaintea fiecăruia, lot 6, date reale:
**`--pas-q8 --pas-q8-v2 --pas-q8-v10`** (martorul) → **`… --pas-q8-cap`** → martorul din nou. (os-554 a arătat că al treilea rând
al unei porniri poate fi cu 0,3–0,6 ms mai lent — de aceea martor de ambele părți.)

## 3. Predicțiile (scrise înainte; `docs/C-169_PAS_8BITI_PLAN.md` §37)
| # | Ce | Prezis |
|---|---|---|
| P1 | pierderile și normele (10 pași) | aceleași ca martorul (1,0191 … 1,9514) |
| P2 | lot 6, față de media martorilor | net **−2,3…−3,0 ms** (~81,2 ms, ~37 800 simb/s) |
| — | profilul | `mm_tc_v10_tn` 1, `mm_tc_v10n_nn_t2` 1, `xent_o16` 1; 0 `mm_tc_v7` (singurul de pe pas era cap-dX), 0 `mm_tc_v9_tn`, 0 `xent` |

**Regula de citire.** P1 ratat → oprire (greșeală de legare). P2 sub −1,5 ms → căutăm de ce; peste −1,5 ms → `--pas-q8` aduce și
capul f16 (cum `--pas-v10` aduce `-cap`/`-x16`/`-o16`).

## 4. Ce e nou pentru placă
Nimic nou ca program: `mm_tc_v10_tn`, `mm_tc_v10n_nn_t2`, `xent_h16` (doar încărcat, nu rulează), `xent_o16` — toate rulate în
os-553 / os-554. Nou e doar că rulează în același pas cu cele pe 8 biți. Fără registre ale plăcii, fără firmware; +96 MiB.
