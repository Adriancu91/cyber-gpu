# C-221 (D) — PB-1: brațul oprit de numerele lui și NaN-ul prins de pază (`e25-revizie-motor` `S271-NOTE-573.md` §4, R91-1), sesiunea 574, 2 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 91): „PREDARE → cyber-gpu (prin centru): `S271-NOTE-573.md` §4 (R90 luate
corect; varianta strictă la C primită; R91-1 „incomplet” / „nefinit prins de pază”, de hotărât înaintea cifrelor PB-1)”.

**Doar regula în cod și teste (T574, CALCUL).** Nimic pe placă, nimic simulat. Nicio cifră PB-1 nu există încă. **Pragurile nu se
schimbă** (0,15 %; [0,90; 1,10]; 0 valori nefinite) și **nici predicțiile** (a noastră din 571 §5, a reviziei din `N2-RAND2` §5):
R91-1 schimbă doar cazurile în care un braț se strică, iar predicțiile noastre (0 NaN la B′ 95 %, verdictul TRECE 65 %) nu se mută.

## 1. R91-1 (a) — brațul B / B′ oprit de pază sau de un număr nefinit: luat, cum a propus revizia
Revizia are dreptate: pasul 1 („toate brațele 4.000 de pași”, altfel NEDECIS) venea înaintea PB-1c, deci un B oprit de pază
(`RedoVerdict::Stop`) sau de primul NaN (ca noaptea din 24 dec, la pasul 90 290) ieșea **NEDECIS**, nu **NU**. Am verificat pe cod:
`judge` de la `7af9dcb`, r. 129–131 și 144–146 — sigur.

Acum (doar adăugat): fiecare braț are și **motivul opririi** (`Stop`): `gata`, `paza`, `nefinit`, `ceas`, `lista`.
- B sau B′ oprit de **`paza`** sau **`nefinit`** → **NU (PB-1c)**, la pasul 3 al regulii, în ordinea de azi (deci după citirea lui C,
  ca la R90-2: C necitit rămâne NEDECIS).
- B sau B′ oprit de **`ceas`** sau **`lista`** → NEDECIS (incomplet), ca înainte.
- **M și C** scurte → NEDECIS (incomplet), oricare ar fi motivul: M e reperul, C doar verifică măsura.
- Pas nou **0**: motivul trebuie să se potrivească cu pașii (`gata` doar la 4.000, orice oprire doar sub 4.000) — altfel NEDECIS,
  `Why::StopUnclear`, „NEDECIS (motivul opririi nu se potriveste cu pasii)”.
- Fără motiv citit (`judge`, pentru apelurile vechi) → citirea din 571–573: orice braț scurt e incomplet.

## 2. R91-1 (b) — din ce rând vine fiecare câmp, și NaN-ul prins de pază: o singură citire
Rândul pe care îl tipărește OS-ul pentru fiecare braț (formatul e nou, OS-ul nu are încă rândul PB-1):

`pb1 brat <M|B|B'|C> pasi <n> oprit <gata|paza|nefinit|ceas|lista> pierdere500 <x> v_median <x|lipsa> nefinite <n> refaceri <n>`

| Câmp (`Arm`) | Din rând | Ce se numără |
|---|---|---|
| `steps` | `pasi` | pașii al căror `opt_step` a fost trimis și păstrat (un pas refăcut se numără o dată, când e păstrat) |
| motivul | `oprit` | de ce s-a terminat brațul; `gata` doar cu `pasi 4000` |
| `loss_last500` | `pierdere500` | media pierderii ultimilor 500 de pași păstrați (mai puțini, dacă brațul s-a oprit devreme) |
| `v_ratio_median` | `v_median` | mediana `v_brat / v_f32` pe toate valorile v la capăt; `lipsa` la M sau dacă nu s-a citit |
| `nonfinite` | `nefinite` | valorile nefinite **intrate în stare**: pierderea unui pas păstrat + NaN / inf în w, m, v după ultimul `opt_step` (sau la oprire) |
| `guard_redos` | `refaceri` | pașii refăcuți de pază (fiecare normă sau pierdere nefinită prinsă înaintea lui `opt_step` = 1), `garda_refaceri` |

**Hotărârea (înaintea cifrelor): un NaN prins de pază și refăcut NU se numără în `nefinite`, doar în `refaceri`.** Motivul: paza
îl prinde înaintea lui `opt_step`, deci w, m, v rămân neatinse (`nefinit.rs`, `after_norm_redo`); dacă s-ar număra, orice refacere a
lui M ar face proba NEDECISĂ la pasul 1b și pasul 4 („paza a refăcut la fel”) n-ar mai avea rost. Exemplul reviziei (B o refacere din
NaN, M niciuna) iese deci **NEDECIS** (`GuardDiffers`: diferența de pierdere ar putea veni din pază), pe o singură citire. Un NaN care
a intrat în stare rămâne NU (PB-1c), orice ar fi făcut paza. Revizia poate contesta înaintea cifrelor.

În cod: `FIELD_SOURCES` (lista de mai sus), `parse_arm_row` / `parse_report` (citesc rândurile câmp cu câmp; un câmp lipsă, în altă
ordine sau care nu e număr = eroare, verdictul nu se calculează), `judge_stops` (regula în vigoare).

## 3. Regula întreagă PB-1 (după 574)
0. motivul opririi se potrivește cu pașii — altfel NEDECIS;
1. M și C 4.000 de pași; B, B′ 4.000 de pași sau oprite de `paza` / `nefinit`; pierderea lui M finită și pozitivă — altfel NEDECIS;
1b. M fără valori nefinite — altfel NEDECIS (R89-3);
2. mediana lui C citită și finită — altfel NEDECIS (R90-1); în afara [0,90; 1,10] — altfel NEDECIS (măsura nu vede);
3. PB-1c la B și B′ (neoprite de `paza` / `nefinit`, zero nefinite, pierdere finită) — altfel NU (R90-2, R91-1); mediana citită la
   B și B′ — altfel NEDECIS (R90-3); PB-1b la B și B′ — altfel NU;
4. paza a refăcut la fel în M, B, B′ — altfel NEDECIS;
5. |d(B) − d(B′)| ≤ 0,15 % — altfel NEDECIS;
6. |d(B)| ≤ 0,15 % → TRECE, altfel NU.

## 4. Compatibilitatea
Prin adăugare: `Stop`, `Pb1Stops`, `ArmName`, `FIELD_SOURCES`, `judge_stops`, `parse_arm_row`, `parse_report`, varianta
`Why::StopUnclear`. Semnăturile `judge`, `text`, `Arm`, `Pb1Arms` neschimbate; `judge` dă aceleași verdicte ca în 573 (T571, T572,
T573 trec neatinse).

## 5. Teste
T574 (CALCUL) 4 / 4: T574-1 B / B′ oprit de `paza` / `nefinit` → NU, de `ceas` / `lista` → NEDECIS, M / C scurte → NEDECIS, C
necitit tot primul; T574-2 motivul față de pași, `judge` = citirea veche; T574-3 exemplul reviziei → NEDECIS (`GuardDiffers`), NaN
intrat în stare → NU; T574-4 rândurile citite câmp cu câmp, opt rânduri greșite refuzate, brațele în orice ordine. T571 3 / 3, T572
2 / 2, T573 4 / 4, T570 3 / 3 trec, `nvidia-ga104 --lib` 635 / 635; fmt, clippy `-D warnings`, no_std trec local.
Pe placă: nimic nou. Proba rămâne la comanda rândului 3 (C-221), ~97 min, după forma OS „start din punct, încălzire 200, rată fixă”
— și acum cu rândul `pb1 brat …` de mai sus.

## Surse
- Hub: `echipa-25/e25-revizie-motor/S271-NOTE-573.md` §4; `integrare/cyber-gpu/C-221/raspuns_PB1-572-S271.md`.
- Ale noastre: `crates/nvidia-ga104/src/pb1_verdict.rs`, `crates/nvidia-ga104/src/nefinit.rs` (paza), `tests/calc_c221_pb1_s271_note573.rs` (T574).
