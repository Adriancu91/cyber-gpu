# C-217 (D), testul 6 „F7 pe drum lung”: răspunsul pe hârtie al Cyber-GPU

Sesiunea 544 (29 dec 2026, de la ~04:10 ora României, cloud, **fără placă**). Ordinul: `COMENZI.md` C-217 (D), nota centrului
29 dec 03:20 (Adrian 03:17): „mai există `--pas-atentie-fa` pe lanțul nopții de azi (q8, zonele comune, triunghiul împăturit,
loturile adunate)? cât câștig ar rămâne la 16 × 768 (CALCUL)? Dacă ≥ 5 %: scrii tu regula nouă a probei lungi, înaintea oricărei
cifre (LL-3 rămâne verdictul probei vechi). Sub 5 %: se închide cu motiv.”

**Etichete:** MĂSURAT = scris de placă (sursa numită); CITIT = cod citit de noi (biblioteca `cyber-gpu` `842fcc5`, OS
`cyber-universe` `main` de azi, `kernel/src/drivers/gpu_i14.rs`, `kernel/src/shell/ciclu.rs`); CALCUL = socoteală (pe hârtie sau
în testul T544, din planul bibliotecii, fără rulare pe placă); SIMULARE = modelul `gpu-sim`. Nimic de aici nu a rulat pe placă.

## 1. Predicțiile pentru socoteala din cod (T544), scrise ÎNAINTEA testului

Forma: 16 × 768, 12 capete, T = 512, lot 6, planul pe simboluri al nopții (`new_tiles3` + `mm_tile`, `colsum_split`,
`fused_back`, `fused_gelu`, `fused_gelu_fwd`, `fused_res_fwd`; „noaptea” = + `with_folded_p` (R-8) + `with_dead_zones_out` (R-3)).

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| F7C-1 | `with_flash` pe planul nopții (după R-8) | refuzat (`R-8: FlashAttention nu are P`) | 95 % |
| F7C-2 | ordinea cu R-3: (a) R-3 apoi `with_flash` → R-3 se pierde fără refuz (`dead_zones()` = None); (b) `with_flash` apoi R-3 → primit de bibliotecă | (a) DA, (b) DA | (a) 80 %, (b) 60 % |
| F7C-3 | arena F7 (fără R-8, fără R-3) față de arena nopții | **−437.895.168 B (−417,6 MiB) ± 1 MiB** = −[16 × (42.467.328 − 147.456) − 147.456] (P împăturit → lse, plus bufferul D) + (201.326.592 + 37.748.736) (R-3 pierdut) | 70 % |
| F7C-4 | dacă (b) e DA: F7 + R-3 față de noapte | **−676.970.496 B (−645,6 MiB) ± 1 MiB** | 60 % |
| F7C-5 | `step_mixed_flash_accum(…, 4)` pe planul F7 de 16 straturi | se face, aceeași lungime de listă ca `step_mixed_accum(…, 4)` pe planul fără F7 | 70 % |

Regula: fiecare rând se citește DA / NU față de ce scrie aici; nimic nu se schimbă după ce se văd cifrele.
