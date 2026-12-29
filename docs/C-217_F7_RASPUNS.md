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

**Rezultatul T544 (CALCUL, `tests/calc_c217_f7_noapte.rs`): 5 / 5 DA.** F7C-1 refuzat cu `R-8: FlashAttention nu are P; planul
e impaturit`; F7C-2 (a) R-3 apoi F7 = primit, R-3 pierdut fără refuz; (b) F7 apoi R-3 = primit; F7C-3 arena 5.072.147.712 B față de
5.510.042.112 B = **−437.894.400 B (−417,6 MiB)**; F7C-4 **−676.970.240 B (−645,6 MiB)** (768 B de aliniere față de socoteală);
F7C-5 544 de lansări cu și fără F7 (lotul adunat pe 4). Testul păstrează de acum aceste cinci rânduri.
Observație (nu sarcină): F7C-2 (a) e o pierdere tăcută în bibliotecă; OS-ul o refuză deja pe nume (`--fara-zone-moarte` cu
`--pas-atentie-fa`), deci nu ajunge pe placă. Dacă centrul vrea, la o comandă: `with_flash` să refuze un plan cu R-3 (doar adăugare de refuz).

## 2. Întrebarea 1: mai există `--pas-atentie-fa` pe lanțul nopții de azi?

**Pe scurt: opțiunea există (în bibliotecă și în OS, oprită), dar pe rândul nopții de azi NU poate porni.** Rândul nopții de 16 × 768
(`LISTA-PF4-73e5bd8.txt`, aceeași formă cu proba-24): `--baza --pas-q8-adunare-2 … --adunare-loturi-4 --ferestre-pachet --faza-bucati
--zone-comune --greutati-o-data --mareste-16 --fara-zone-moarte --p-impaturit --garda-scara --garda-creste 250`.

| Piesa lanțului | Cu F7 | Sursa |
|---|---|---|
| pasul pe 8 biți (`--pas-q8`, `-wq`, A1, `-wqa`, `-cst`, `-pmax`) | merge: F7 rescrie atenția ultimul; `-pmax` nu atinge atenția (doar `-pmax2`, refuzat) | CITIT `ciclu.rs` r. 1047–1056, `gpu_i14.rs` r. 16081–16099; MĂSURAT os-630 / os-647 pe lanțul de atunci |
| loturile adunate (4 micro-loturi, `--pas-q8-adunare-2`) | merge în bibliotecă (`step_mixed_flash_accum`, T453 SIMULARE; T544: 544 lansări); OS-ul primește F7 + adunarea (P6-406) | CALCUL T544, CITIT |
| zonele comune, `--greutati-o-data` | niciun refuz găsit; **nerulat** cu F7 nici în SIMULARE, nici pe placă | CITIT |
| **triunghiul împăturit R-8** (`--p-impaturit`) | **refuzat de ambele părți** (F7 nu are P; R-8 și F7 rescriu aceleași QMD-uri) | CALCUL F7C-1; CITIT `gpu_i14.rs` r. 16141 |
| **R-3** (`--fara-zone-moarte`) | **refuzat în OS** („F7 reface arena”); biblioteca îl primește doar în ordinea F7 → R-3 (F7C-2 b) | CITIT `gpu_i14.rs` r. 16116; CALCUL F7C-2 |
| faza pe bucăți (`--faza-bucati`) | biblioteca refuză F7 pe bucăți (`pas-bucati: FlashAttention nu e inca pe bucati`); faza pe simboluri de după trecere ar putea, dar OS-ul nu a legat asta | CITIT `train_step.rs` r. 1640 |
| punctul de control | semnătura punctului conține F7 (`fa as u8`): o rulare cu F7 **nu se reia** dintr-un punct scris fără F7 (și invers) | CITIT `gpu_i14.rs` r. 18683, 24193 |
| ce vine: „fără `acc`” (P6-663), R-4 | refuzate cu F7 (OS r. 16211; biblioteca `with_flash` refuză `act` / `h1` / `h2` comune) | CITIT |

Deci, ca să pornească F7 pe forma nopții, rândul ar pierde R-8 și R-3 și ar avea nevoie de un punct de pornire scris cu F7 (o noapte
cu F7 nu continuă punctul de azi). Memoria nu e piedica: F7 singur lasă arena cu **417,6 MiB mai mică** decât noaptea de azi cu R-8 +
R-3 (CALCUL F7C-3), iar cu R-3 legat după F7 cu **645,6 MiB** (F7C-4) — liberul după arenă la 16 × 768, 6 × 4: 1.280 → ~1.698 MiB
(sau ~1.926 cu R-3), CALCUL pe liberul MĂSURAT la PF-4. Cu „fără `acc`” (+434 MiB) cele două nu se pot aduna azi.

## 3. Întrebarea 2: cât câștig ar rămâne la 16 × 768 (CALCUL)

- **MĂSURAT (os-630, 8 dec, 12 × 768, lot 6):** atenția (4 programe) 14,46 → 8,043 ms pe pas, adică **−6,42 ms = −0,535 ms pe strat
  și pe micro-lot de 6**; pasul 70,334 → 63,907 ms.
- **De atunci** atenția nopții s-a schimbat doar prin R-8, care e „împăturire” a acelorași programe: R8P-3 MĂSURAT pasul **−0,10 %**
  (269,383 → 269,111 ms) → timpul atenției de azi ≈ cel din os-630. (Ipoteză, nu cifră: nicio altă schimbare a programelor atenției.)
- **Forma nopții (MĂSURAT, PF-4, `cand-857q`):** pasul pe simboluri 16 × 768, 6 × 4 = **349,1 ms**.
- **Socoteala:** atenția crește cu numărul de straturi (aceleași capete, d = 64, T = 512, lot 6 pe micro-lot) → 16 straturi × 4 micro-loturi
  × 0,535 ms = **−34,2 ms din 349,1 ms = −9,8 %** (pasul ~315 ms). Banda (CALCUL): dacă doar 12 straturi din 16 ar câștiga cât în os-630,
  tot **−7,4 %**; cu toate cele 16, −9,8 %. Banda: **−7,4 % … −9,8 %**. **Peste pragul de 5 % în toată banda.**
- Câștigul e doar pe faza pe simboluri. O noapte care pleacă dintr-un punct pe simboluri (ca nopțile din 88.000) e toată pe simboluri.

**→ ≥ 5 %: scriu mai jos regula nouă a probei lungi, înaintea oricărei cifre.** LL-3 rămâne verdictul probei vechi (os-647: F7 PICĂ).

## 4. Regula nouă a probei lungi F7 la 16 × 768 (F7N), scrisă ÎNAINTEA oricărei cifre

**Brațele** (același candidat, aceeași pornire, același punct de start pe simboluri, aceleași loturi în aceeași ordine la M și F7,
N = **4.000** de pași fiecare, ~23 min / braț la 349 ms; punctele doar în `punct-proba.ck`):
1. **M** — rândul nopții pe simboluri, cum e (cu R-8 și R-3; ele dau aceiași biți ca fără ele: R8P-1, verdictul R-3);
2. **F7** — același rând fără `--p-impaturit` și `--fara-zone-moarte`, cu `--pas-atentie-fa`;
3. **M2** — M cu altă ordine a loturilor, dacă OS-ul are deja o cale fără cod nou; dacă nu are, M2 lipsește și banda e doar podeaua de mai jos.

Notații: P(X) = media pierderii pe ultimii 1.000 de pași ai brațului X (aceleași loturi la M și F7); t(X) = pasul median.

| # | Ce cere | Prezis | Încredere | Hotărăște |
|---|---|---|---|---|
| F7N-1 | P(F7) − P(M) ≤ max(\|P(M2) − P(M)\|, 0,005 · P(M)) (F7 nu e mai rău decât zgomotul obișnuit; dacă e mai bun, trece) | DA | 65 % | da |
| F7N-2 | t(F7) ≤ 0,95 · t(M) | DA: t(F7) = t(M) − 34 ± 8 ms (~315 ms față de ~349) | 75 % | da |
| F7N-3 | liberul după arenă F7 ≥ liberul M | DA: F7 = M + 417,6 ± 2 MiB | 85 % | da |
| F7N-4 | toate pierderile și normele numere; refacerile pazei G la F7 ≤ cele de la M; niciun `NU A RULAT` / `REFUZAT` | DA | 75 % | da |
| F7N-5 | `punct.ck` neatins la ambele capete (aceeași sumă SHA-256), niciun model scris | DA | 95 % | da (NU = alarmă) |
| F7N-6 | informativ: pașii F7 cu norma ieșită din ±5 % față de M (numărul de la LL-3) | 40–90 din 4.000 (la os-647: 61 din 1.000) | 50 % | nu |

**Trece doar cu F7N-1 … F7N-5 toate DA.** Atunci F7 se propune centrului ca opțiune pentru noapte (implicit doar cu „da”-ul lui Adrian și
pe un Release). Pică F7N-1 sau F7N-4 → F7 se închide definitiv, cu motivul. Pică doar F7N-2 → se închide (câștigul nu mai e).
Pică F7N-3 → oprit până se explică arena. La cel mult 0,0062 peste un prag: a doua probă, nu „picat” (DECIZII 27).

## 5. Ce trebuie înaintea probei (nu e lucrul meu; nimic pe placă din pachet fără cerere + „sigur” × 2, nimic înaintea liniei din 5 ian)

1. **OS:** rândul F7 pe forma nopții trebuie să fie primit: F7 cu zonele comune, `--greutati-o-data`, `--mareste-16` și adunarea pe 4 — fără
   refuz pe nume; pornit dintr-un punct pe simboluri (F7 nu merge pe bucăți).
2. **OS:** semnătura punctului: brațele M și F7 pornesc din același punct; dacă un punct fără F7 nu poate porni un braț F7, rândul F7 pleacă
   din pachet pe aceeași formă, iar M la fel (aceeași pornire pentru ambele, altfel F7N-1 nu se poate citi). Pentru o noapte adevărată cu F7:
   fie o noapte nouă din pachet, fie o schimbare OS (F7 scos din semnătură doar cu dovada că m / v / greutățile sunt aceleași) — hotărârea centrului.
3. **Nou pentru placă:** nimic nou ca program (cele 4 programe F7 au rulat în os-630 / os-647); nou e doar **F7 la 16 straturi, cu
   adunarea pe 4 și zonele comune** (nerulat nici în SIMULARE la forma asta — o probă în SIMULARE pe modelul mic cu adunare + zone comune
   o poate face OS-ul în QEMU înainte).
4. Ordinea față de „fără `acc`”: dacă „fără `acc`” trece și intră în noapte, F7 cere scoaterea lui (refuz OS) — atunci câștigul de memorie
   al F7 (+417,6) ≈ cel al „fără `acc`” (+434); de cântărit de centru.
