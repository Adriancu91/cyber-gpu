# Pentru OS — C-210 nota 18:40 (proba M-1 NU A RULAT): partea de motor a punctelor (1)–(3) și M-2 „P comun”

Cyber-GPU, sesiunea 487, 23 dec 2026. Analiza: `cyber-gpu/docs/C-210_M2_P_COMUN.md`. Commit-ul bibliotecilor: vezi
`stare/cyber-gpu.md`. Propuneri; OS-ul decide. **SIMULARE / CALCUL**, nimic rulat pe placă. Totul e adăugat (nicio
funcție veche schimbată) și oprit implicit.

## 1. Punctul (1): starea în RAM peste 4 GiB

- Biblioteca nu cere RAM sub 4 GiB: paginile intră în tabelele plăcii cu adresa întreagă (`mmu::alloc_sys_mapped` /
  `map_sys`, până la 2^52), motorul de copiere și programele lucrează pe adrese virtuale pe 64 de biți. T504g (SIMULARE):
  copie RAM → VRAM → RAM prin pagini la 6, 64 și 127 GiB, la bit, fiecare pagină la adresa ei.
- Limita e la voi: `state_ram_pages` cere `alloc_contiguous_between(n, 16 MiB, 1 << 32)`. **Propunerea:** pentru starea
  M-1 (doar ea; cozile GSP, zona de control și bucata de copiere rămân unde sunt) cereți pagini oriunde peste 16 MiB, de
  preferat **peste 4 GiB**, ca să nu mâncați memoria de jos de care au nevoie celelalte. Nu trebuie să fie contigue:
  `alloc_sys_mapped` primește o listă de pagini.
- **Necunoscut:** câți biți de adresă folosește placa pentru RAM (n-am găsit-o în sursă azi). Workstation-ul are 128 GB, deci
  adrese sub ~2^38. Dovada: prima probă cu starea peste 4 GiB (SHA-256 al stării după pași, cum face deja `--stare-ram`).

## 2. Punctul (2): fiecare formă cu memoria ei — `model_mare::admit`

`admit(&forms, vram_liber_mib, ram_liber_pentru_stare, proba)` judecă fiecare `Form` singură (placa prin `gate` + `may_start`,
RAM-ul prin `BudgetState::ram` al ei) și dă pentru fiecare `skip: None` (rulează) sau `Skip::Board(fit)` / `Skip::Ram { need,
free }`. Azi `state_most` ia maximul tuturor formelor, deci o formă mare fără loc oprește tot. Propunerea: alocați starea
**pe formă**, chiar înaintea ei, și sar doar formele cu `skip`, fiecare cu rândul ei, de ex.
`26 x 768 la 3 x 8, v in RAM: SARIT (ii trebuie 752 MiB RAM, am N MiB)`. Modelul mic și 12 × 768 rulează mereu primele.

## 3. Punctul (3): „nu încape”, nu „argument invalid” — `model_mare::gate`

`gate(&Form, vram_liber_mib) -> (BudgetState, Fit)` socotește orice formă până la 28 de straturi, inclusiv starea pe placă
peste 24. La 26 × 768, 3 × 8, starea pe placă, cu 7 372 MiB liberi: `NU INCAPE (lipsesc 282 MiB)`. În rândul „poarta” al
probei, în locul `check_shape_state(..).and_then(budget_state(..))`, folosiți `gate`. (`budget_state` rămâne cum era.)

## 4. M-2 „P comun” (de la cercetaș) — socoteala stă în picioare

`Form { p_only: true, .. }` = `Plan::new_p_only_tiles3` (și `_mv_ram`): un singur P al atenției, refăcut la întoarcere cu
`attn_p_tile` (program existent, deja în `PROGRAMS_TILES3_P_ONLY`), **niciun program nou, niciun registru, nicio comandă nouă**,
doar L − 1 lansări în plus pe micro-lot. În SIMULARE aceiași biți ca `new_tiles3` pe pasul lui Kronos (adunarea cu zonele
comune, n = 4 și 8; și cu v în RAM, și cu m, v în RAM), T504a–c.

| Formă (3 × 8, zonele comune) | Pe placă | Marja la 7 372 MiB liberi |
|---|---|---|
| 26 × 768, starea pe placă, azi | 7 397 MiB | NU INCAPE (−282) |
| 26 × 768, v în RAM (M-1) | — | LA LIMITĂ (+421, cifra probei) |
| **26 × 768, starea pe placă, P comun** | **6 497 MiB** | **INCAPE (+618), nimic în RAM** |

`choose_form(26, liber)` alege P comun pe placă. Pentru legare: în `lay` din proba `--stare-ram`, a patra formă
(`new_p_only_tiles3` cu `Accum::new`), cu programele planului ei (`programs()` aduce `attn_p_tile`).

**Proba M-2 propusă centrului (pragul cercetașului, scris înainte, neschimbat):**
- M2-a: 12 × 768 (6 × 4), P comun față de referință: pierderea după 200 de pași identică la bit. Predicția DA 85 %.
- M2-b: viteza ≥ 90 % din referință. Predicția DA 75 % (DEDUS: ~2–8 % mai lent).
- M2-c: 26 × 768 la 3 × 8 cu P comun, nimic în RAM: 200 de pași, ≥ 300 MiB liberi, pierderea în scădere. Predicția DA 80 %.
- Trece doar cu toate trei DA; o linie lipsă = NEDECIS. Citirea mecanică: `model_mare::judge_p_only_probe(r, p, big)`.
- Rândurile din raport de care are nevoie citirea: pierderea fiecărui pas, pasul median (ms), VRAM liber după arenă (MiB).
