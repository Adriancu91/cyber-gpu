# COADA nr. 35: NEFINIT-A §5.4 (contorul K3 pe placă) și R-8 „Triunghiul împăturit” — doar socoteala

**Sesiunea Cyber-GPU 508, 25 dec 2026, cloud, FĂRĂ placă.** Totul de aici e **CALCUL** (lista de comenzi a pasului construită pe
gazdă, ca T515) sau **CITIT** (codul programelor din `tools/nak/`). Nimic nu rulează pe placă și nimic nu se simulează. Nicio linie de
bibliotecă nu se schimbă; nu e niciun program nou. Sursele: nota centrului 25 dec 10:05 la C-210, punctul 3 (`NEFINIT-A.md` §5.4 al
reviziei de motor) și nota 09:56 (R-8, fișa `idei/2026-12-25-adrian-tokenizare-cuantizare-fuziune.md` §6, Ideea C; trecută în
`studiu/2026-12-23_programul-x10/ECONOMIA-MOTORULUI.md` §3). Testul: T520 (`crates/nvidia-ga104/tests/calc_c210_bugetul_pasului.rs`).

## 1. Predicțiile (scrise ÎNAINTEA testului T520; regula nu se schimbă după cifre)

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| K3C-1 | Lansările care fac scări pe 8 biți (programele cu `q8_scale`: `q8_rows`, `q8_cols_t*`, `ln_fwd_q8*`, `q8_wmax*`, `q8_wscale*`) în lista de 487 a unui micro-lot | între 60 și 200 | DA, 70 % |
| K3C-2 | Scările făcute pe micro-lot (suma pe lansările de mai sus) | între 100 000 și 2 000 000 | DA, 75 % |
| K3C-3 | Timpul în plus al contorului pe scară (o comparație pe scară, adunarea atomică doar la o scară stricată) | < 0,01 ms pe pas de 4 micro-loturi (socoteala la debitul SM86) | DA, 95 % |
| R8-1 | Zona P pe strat la lot 6 (B · H · T · T f32) | 72,0 MiB; 864 la 12 straturi | DA, 95 % |
| R8-2 | Împăturirea pe plăci de 64 × 64 (rândul de plăci `rt` lipit de `7 − rt`): dreptunghi 256 × 576 | o bijecție a plăcilor de sub diagonală (cu diagonala) pe dreptunghi, fără suprapuneri, fiecare rând la 16 octeți; eliberează 31,5 MiB pe strat = 378 la 12 straturi | DA, 95 % |
| R8-3 | Împăturirea pe câte 4 coloane (rândul i lipit de 511 − i, fiecare rotunjit în sus la 4 valori): dreptunghi 256 × 516 | bijecție a valorilor j ≤ i, fără suprapuneri, rândurile la 16 octeți; eliberează ≥ 425 MiB la 12 straturi | DA, 90 % |
| R8-4 | Forma exactă a fișei (256 × 513) | rândurile NU stau la 16 octeți (513 · 4 = 2 052) → nu se potrivește cu scrierile pe 128 de biți ale lui `attn_fwd_tc` | DA, 95 % |
