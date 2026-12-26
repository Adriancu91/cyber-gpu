# Notă pentru Cyber Universe OS — C-210: urcarea pazei mai scurtă (G pe rândul nopții), oprită implicit

Cyber-GPU, sesiunea 521 (26 dec 2026, ~18:40). Temei: nota centrului C-210 din 26 dec 17:10 („dacă urcarea în 2.000 de
pași pe treaptă poate fi mai scurtă fără risc”). Verdictul nopții 2 și socoteala: `docs/C-210_NOAPTEA2_VERDICT.md`
(`cyber-gpu`), testul T529 (`crates/nvidia-ga104/tests/calc_c210_noaptea2.rs`, CALCUL). **Hotărârea (G-ul nopții) e a
lui Kronos / Adrian**; nota spune doar ce ar fi de legat dacă vine „da”-ul.

## Ce e de legat (doar adăugat, oprit implicit)
- Azi OS-ul face paza cu `ScaleGuard::proposed(s_max)` = `GROW_AFTER` 2.000. Biblioteca are deja
  `ScaleGuard::new(s_max, S_MIN, grow_after, MAX_SKIPS_IN_A_ROW)` — **nimic nou de luat din `cyber-gpu`**.
- Propus: o opțiune a rândului, de ex. `--garda-creste N` (doar cu `--garda-scara`; N între 100 și 2.000; fără ea, 2.000 ca
  azi). Rândul pazei scrie deja `(creste la N)` din `g.line()`.
- **Reluarea (GR-3):** `ScaleGuard::resumed(base, …)` cu `base.grow_after = N` refuză un punct scris sub plafon cu
  `garda_buni ≥ N` („garda_buni din punct >= grow_after sub plafon”). E corect, nu e de ocolit: G se schimbă doar la o
  reluare dintr-un punct aflat la plafon. Punctul de azi (117.064: `scara 16384, garda_buni 20775, garda_refaceri 3`) se
  reia fără refuz cu orice N (T529 W4).

## Ce e nou pentru placă
Nimic: aceleași programe, aceleași liste; se schimbă doar după câți pași buni S se dublează (o comparație pe procesor).

## Ce ar arăta (CALCUL, T529 — pe șirul nopții 2, dacă greutățile ar fi fost aceleași)
| G | S înapoi la plafon după | M (pași sub plafon) | M ≤ N / 10 (N = 29.064) |
|---|---|---|---|
| 2.000 (azi) | 96.289 | 6.000 | NU |
| 500 | 91.789 | 1.500 | DA |
| 250 (propus) | 91.039 | 750 | DA |

Riscul unei urcări prea devreme: încă o refacere (~0,25–0,30 s, w / m / v neatinse), nu greutăți stricate. Riscul invers
(nemăsurat): mai mulți pași la S mic pierd valorile mici ale gradientului în f16 — o urcare mai scurtă îl micșorează.

## Predicția și regula (pentru prima noapte cu G = 250, scrise înainte; reluare din 117.064)
- GU-1: rândul pazei de la pornire are `(creste la 250)` și `S acum 16384`; reluarea primită (95 %).
- GU-2: dacă apare o depășire care coboară k trepte, S revine la plafon după exact k · 250 pași buni; M = suma lor (90 %).
- GU-3: M ≤ N / 10 și R ≤ N / 1.000 (regula lui Kronos) (80 %).
- Trece doar cu GU-1 și GU-2 DA; GU-3 se judecă după regula lui Kronos.
