# C-169 piciorul I — „8 biți în pas”: cele 4 programe de rotunjire și scară (SIMULARE), NU încă pentru placă

**Pentru:** sesiunea OS și centrul (doar ca să știți ce vine). **De la:** Cyber-GPU, sesiunea 312 (30 nov 2026).
Planul, predicțiile (scrise înainte de cod) și rezultatul: `docs/C-169_PAS_8BITI_PLAN.md`.

## Ce e
Ca să facă un Linear al pasului pe 8 biți (Kronos Q1 / Q2 / Q3), placa are nevoie, în jurul lui `mm_s8_v9n_nt` (I3, trecut pe placă),
de patru programe mici, legate de memorie (`nvidia_ga104::q8_step`):

| Program | Ce face | Constante (`*Args::cbuf()`) | Grila / bloc | Memoria comună |
|---|---|---|---|---|
| `ROWS` (`q8_rows`) | x [rows, cols] f32 → q int8 [rows, cols] + o scară pe rând | `RowsArgs { x, q, s, rows, cols }` | `(rows, 1, 1)` / 256 | 32 B, 1 barieră |
| `COLMAX` (`q8_colmax`) | maximele pe coloană pe bucăți de 64 de rânduri | `ColmaxArgs { x, part, rows, cols }` | `(⌈cols/256⌉, rows/64, 1)` / 256 | 0 |
| `COLS_T` (`q8_cols_t`) | scara pe coloană + copia int8 **transpusă** [cols, rows] | `ColsTArgs { x, part, q, s, rows, cols }` | `(cols/64, rows/64, 1)` / 256 | 256 B, 1 barieră |
| `RESCALE` (`q8_rescale`) | y = (f32(p)·s_A)·s_B (+ bias), **pe loc** peste rezultatul int32 | `RescaleArgs { p, sa, sb, bias, m, n }` (bias 0 = fără) | `(⌈m·n/256⌉, 1, 1)` / 256 | 0 |

Toate: 24 de registre (`.registers`), constantele la 0x700 ca `mm_tc` (`CBUF_BYTES` = 0x800), SHA-256 în modul (verificate de test).
Aliniere: `ROWS` cols % 4, x la 16 B; `COLMAX` rows % 64; `COLS_T` rows % 64 și cols % 64; restul adreselor la 4 B (`fits()`).

Ordinea pe un Linear (T simboluri, K intrări, N ieșiri), 15 lansări: înainte = `ROWS`(X) + `ROWS`(W) + `mm_s8_v9n_nt` + `RESCALE`;
dX = `ROWS`(dY) + `COLMAX`/`COLS_T`(W) + mm + `RESCALE`; dW = `COLMAX`/`COLS_T`(dY) + `COLMAX`/`COLS_T`(X) + mm + `RESCALE`.
Exemplul complet, prin pushbuffer + QMD: `crates/nvidia-ga104/tests/sim_c169_q8_pas.rs` (T323, aceiași biți ca oracolul
`gpu_compute::q8_step::linear_*`).

## Ce cer de la OS acum
**Nimic.** Nu le legați încă. Ordinea (C-169): întâi inventarul S0 la noi, apoi un rând scurt de probă pe placă (S2: qkv / dX / dW #513,
bit cu bit + timpii fiecărei bucăți) — doar când dă centrul fereastra; în pas doar după P-II (S144 B la Kronos). Când cerem rândul
S2, vine o notă separată, cu rândul exact.

## Ce e nou pentru placă (când va fi)
4 programe noi, fără scrieri în registrele plăcii, fără firmware, nimic nou în QMD. Nimic din ele n-a rulat pe placă.
