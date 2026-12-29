# C-216 (E) — proba „fără `acc`” pe placă (`cand-886c`, OS `0a6c36f`): VERDICTUL față de predicție și regula reluării

Sesiunea 546 (29 dec 2026, ~10:15 ora României, cloud, FĂRĂ placă). Proba pornită de centru (`DECIZII.md` 29 dec 08:33); OS-ul a rulat
08:38–08:50. Lista: §2 din predicția noastră (`docs/C-216_E_FARA_ACC_PROBA.md`, copia din hub
`integrare/cyber-gpu/C-216/predictie_C-216_fara_acc_proba.md`, commit `32c16aa`, sesiunea 540).

**Cifrele de pe placă** (MĂSURAT, RTX 3070 Ti, prin OS; rapoartele trimise automat, citite de noi rând cu rând; biblioteca din raport
`cyber-gpu 367721c`):
- M16 (martorul): `rezultate/os-automat/2026-12-29/ciclu-auto-20261229-0843.txt` (+ `-randuri-513.txt`);
- V16 (`--adunare-fara-acc`): `rezultate/os-automat/2026-12-29/ciclu-auto-20261229-0848.txt` (+ `-randuri-513.txt`);
- rezumatul centrului: `rezultate/2026-12-29-workstation-fara-acc/REZULTAT.md`, nota centrului 09:32 la C-216.

**Predicția și regula** (FA-1…FA-5, §4 din 540) nu se schimbă aici. Verdictul de la §1 e cel dat de ele, literă cu literă.

## 1. Verdictul după regula scrisă înainte

| # | Prezis (540) | Măsurat | Verdict |
|---|---|---|---|
| FA-1 (la bit) | pierderile și normele V16 = M16, aceleași cifre tipărite | pașii 1 și 2 la fel (11,4370 / 10,6792; 11,4469 / 10,4799); **de la pasul 3 diferă** (11,4312 / 10,6806 față de 11,4316 / 10,6664); pasul 200: 9,7199 / 0,2749 față de 9,7202 / 0,2744 | **NU** |
| FA-2 (memoria) | `liber dupa arena` V16 = M16 + 434 ± 2; M16 1.280 ± 20 | M16 **1.280**, V16 **1.714** (+434) | **DA** |
| FA-3 (proba e bună) | paza 0 / 194; 200 / 200 numere; fără `NU A RULAT`; V16 de la pasul 1 | `check_no_g: 0 pe micro-lotul 0, 194 pe micro-loturile 1 … 3`; 200 / 200 la ambele, 0 săriți; niciun `REIAU` | **DA** |
| FA-4 (nimic atins) | `punct.ck` 117.064 la fel la capete; doar `punct-proba.ck` | `punct.ck` 117064, `20a67755…1c8c` la ambele capete; `punct-proba.ck` neatins (pasul 8000) — nici el nu s-a scris (rând-probă fără punct) | **DA** |
| FA-5 (informativ) | pasul V16 ≤ M16; `colsum_tab_add` încărcat cu SHA-256 | pasul median 342,5 față de 347,6 ms (−5,1 ms, în banda −4…−11); rândul economiei ca în predicție | în interval |

**După regula din 540 („TRECE doar cu FA-1 și FA-2 DA”): „fără `acc`” NU TRECE pe această probă.** Consecința scrisă atunci se
aplică: opțiunea **nu intră în noapte** pe cifrele de azi. FA-4 DA, deci nicio alarmă.

## 2. De ce FA-1 a ieșit NU: lista noastră nu ținea ratele la fel (greșeala e a noastră, sesiunea 540)

Regula FA-1 cerea ca cele două rânduri să facă **aceeași socoteală**, cu singura deosebire „fără `acc`”. Lista pe care am scris-o
în 540 (§2) avea `--rata-kronos` **fără** `--rata-pe-pas`, iar cu `--rata-kronos` singur rata fiecărui pas se ia după **ceasul de
perete** (`run_secs()`, OS `gpu_i14.rs`). Cum V16 merge în alt ritm decât M16, ratele diferă de la pasul 2. Rândurile tipărite
(12 pe rulare: pașii 1–10, 100, 200) arată exact asta:

| Pasul | rata M16 | rata V16 | V16 / M16 | pierderea M16 | pierderea V16 |
|---|---|---|---|---|---|
| 1 | 0 | 0 | — | 11,4370 | 11,4370 |
| 2 | 4,334868e-8 | 4,589276e-8 | 1,059 | 11,4469 | 11,4469 |
| 3 | 6,976658e-7 | 8,281105e-7 | 1,187 | 11,4312 | 11,4316 |
| 4 | 7,353046e-7 | 8,683197e-7 | 1,181 | 11,4123 | 11,4070 |
| 10 | 2,108036e-6 | 2,214785e-6 | 1,051 | 11,2516 | 11,2340 |
| 100 | 2,265466e-5 | 2,248634e-5 | 0,993 | 9,7461 | 9,7464 |
| 200 | 4,553658e-5 | 4,504209e-5 | 0,989 | 9,7199 | 9,7202 |

- Pașii 1 și 2 au aceeași greutate la intrare (rata pasului 1 e 0), deci pierderea pasului 2 nu spune nimic despre opțiune; **normele
  pașilor 1 și 2 la fel** spun ceva: gradientul adunat fără `acc` (micro-loturile 1…3 adunate în `g`) a ieșit la fel cu martorul pe
  cifrele tipărite, pe două loturi diferite. Asta e o urmă bună, nu un verdict (sunt doar 2 pași, 4 zecimale).
- De la pasul 3 încolo greutățile diferă, fiindcă pasul 2 le-a mutat cu rate diferite (×1,059). Deosebirea de pierdere merge în
  sensul ratei: la pașii 4–10 V16 are rata mai mare și pierderea mai mică; la pașii 100 și 200 V16 e mai rapid pe pas, ceasul lui e în
  urmă, rata mai mică și pierderea puțin mai mare (T546, §4). E ce se aștepta dacă singura deosebire e rata.
- **Lecția (a noastră):** la R-3 / R-8 (25–26 dec) „la bit” s-a judecat tocmai cu `--rata-pe-pas` (P6-612), din același motiv. În 540
  am scris lista pornind de la rândul I16, care era o probă de memorie, nu una la bit, și n-am pus cuvântul. FA-1 n-a fost o probă
  dreaptă a opțiunii. Nu schimbăm verdictul de la §1 pentru asta: îl lăsăm NU și facem o probă nouă, cu regula ei scrisă acum, înainte.

## 3. Regula reluării (scrisă ÎNAINTEA oricărei cifre a reluării; nu se schimbă după)

**Lista:** `rezultate/2026-12-29-workstation-fara-acc/LISTA-PROPUSA-rata-pe-pas.txt` (centrul, 577 o., sha256 `dde4ea2c…5dab06`):
aceleași două rânduri, M16 + ` --rata-pe-pas`, V16 + ` --rata-pe-pas --adunare-fara-acc`, același candidat (`cand-886c` = `0a6c36f`).
**Suntem de acord cu ea.** Citit de noi în OS (`5c78d446`, `kernel/src/shell/ciclu.rs` 305–330 și `gpu_i14.rs` 18812–18825, 19494–19500;
nu ține loc de „sigur”-ul reviziilor): `--adunare-fara-acc` se taie primul, apoi `--rata-pe-pas`, deci ordinea din V16 e cea primită;
cu `--rata-pe-pas` pasul k ia rata de la (k − 1) × 0,275 s, și la o refacere a pazei (`--garda-scara`, `Redo`) aceeași rată
(`redo_lr`); opțiunea refuză orice punct de control (`ckpt_every > 0` → `NU A RULAT`), iar rândul-probă de 200 de pași n-are puncte
(azi `punct-proba.ck` a rămas neatins); `--mareste-16` nu atinge ceasul.

**Predicția:**
- **FA′-0 (proba e dreaptă, 95 %):** ambele rânduri tipăresc rândul `rata pe pas (--rata-pe-pas, P6-612 …)`, iar ratele tipărite sunt
  **aceleași la ambele rânduri** și egale cu cele din 25 dec (aceeași rețetă, același ceas pe pași): pasul 1 `0.000000e0`, pasul 2
  `1.809211e-7`, pasul 10 `1.628289e-6`, pasul 100 `1.791118e-5`, pasul 200 `3.600329e-5` (= 6e-4 × (k − 1) × 0,275 / 912; T546).
- **FA′-1 (la bit, 85 %):** toate cifrele tipărite ale pașilor V16 = M16: cele 12 rânduri (pierderea, norma, rata), pierderea medie pe
  ultimul sfert (pașii 151–200) și cele două ferestre de 100 de pași.
- **FA′-2 (memoria, 90 %):** `liber dupa arena` M16 1.280 ± 20, V16 = M16 + 434 ± 2 MiB (ca azi).
- **FA′-3 (proba e bună, 90 %):** paza `0` / `194`; 200 / 200 numere la ambele; fără `NU A RULAT` / `NU A TERMINAT` / `REIAU`.
- **FA′-4 (nimic atins, 95 %):** `punct.ck` (117.064, `20a67755…`) la fel la capete; niciun model; niciun punct nou.
- **FA′-5 (informativ, fără vot):** pasul median V16 ≤ M16 (azi −5,1 ms); pierderea pasului 200 cu `--rata-pe-pas` alta decât azi
  (alt șir de rate), dar aceeași la ambele rânduri.

**Regula:** **„fără `acc`” TRECE la 16 × 768 doar cu FA′-0, FA′-1 și FA′-2 DA** (și FA′-3 DA, condiția ca proba să fie bună).
FA′-0 NU sau FA′-3 NU = proba nu e dreaptă → NEDECIS, se îndreaptă lista și se repetă (nu e verdict).
FA′-1 NU cu FA′-0 DA = oprire: opțiunea nu intră în noapte; se caută în SIMULARE, nu pe placă.
FA′-4 NU = oprire și alarmă la centru, oricare ar fi restul.

## 4. T546 (CALCUL pe cifrele MĂSURATE, după §1–§3) — rezultatul mai jos
`cargo test --release -p nvidia-ga104 --test calc_c216_fara_acc_verdict -- --nocapture`.

**Rezultatul: 1 / 1 PASS (CALCUL, pe cifrele MĂSURATE copiate din rapoarte; §1–§3 neschimbate).**
- FA-1 mecanic: **NU** — cifrele tipărite la fel doar la pașii 1 și 2; prima rată diferită la pasul 2, prima pierdere diferită la pasul 3.
- Raportul ratelor V16 / M16: 1,059 (pasul 2), 1,187 (3), 1,181 (4) … 1,051 (10), 0,993 (100), 0,989 (200).
- Pierderea V16 − M16: +0,0004 (3), −0,0053 … −0,0176 (4–10), +0,0003 (100), +0,0003 (200): **9 / 9** rânduri (pașii 4–200) merg
  împotriva ratei (rată mai mare → pierdere mai mică), cum e de așteptat dacă rata e singura deosebire (informativ, nu e dovadă la bit).
- FA′-0: ceasul pe pași (6e-4 × (k − 1) × 0,275 / 912, formatat ca OS-ul, `{:.6e}`) dă **exact** toate cele 12 rate tipărite pe
  25 dec; 200 de pași (54,7 s) rămân în încălzire (912 s), deci doar partea liniară a rețetei.

## 5. Ce e nou pentru placă
Nimic față de proba de azi: același candidat, aceleași programe (`colsum_tab_add`, SHA-256 `8620f24a…`), un cuvânt în plus pe fiecare
rând (`--rata-pe-pas`, deja văzut pe placă la R-3 / R-8 și la R8P, fără scrieri). Biblioteca nu se schimbă; interfața publică neschimbată.

## 6. Verdictul reluării (sesiunea 547, după regula FA′-0…FA′-5 scrisă înainte, `099f1de`)

Proba: `cand-886c`, lista `LISTA-PROPUSA-rata-pe-pas.txt` (`dde4ea2c…`), 29 dec 11:49–12:01 (MĂSURAT; rapoartele
`ciclu-auto-20261229-1154.txt` = M16 și `-1159.txt` = V16, citite de noi, rând cu rând).

| # | Ce scrie în rapoarte | Verdict |
|---|---|---|
| FA′-0 | ambele rânduri: `rata pe pas (--rata-pe-pas, P6-612 …)`; ratele tipărite: pasul 1 `0.000000e0`, 2 `1.809211e-7`, 10 `1.628289e-6`, 100 `1.791118e-5`, 200 `3.600329e-5` — la fel la ambele și ca în 25 dec | **DA** |
| FA′-1 | cele 12 rânduri de pas (pierderea, norma, rata) **identice** la ambele (`diff` gol); ultimul sfert 9,72460 = 9,72460; ferestrele de 100: 10,2347 / 9,7325 = la fel; sumele RP-1 `b1e75b686157278d` și `e212f0c14e9f9797` la fel | **DA** |
| FA′-2 | liber după arenă M16 **1.280** MiB (în 1.280 ± 20), V16 **1.714** = M16 + 434 (în ± 2) | **DA** |
| FA′-3 | 200 / 200 la ambele, „toate pierderile si normele numere: DA”, 0 pași săriți, 0 refaceri; niciun `NU A RULAT` / `NU A TERMINAT` / `REIAU`; 194 de semne aplicate la V16 | **DA** |
| FA′-4 | `punct.ck` 117.064, `20a67755…` la ambele capete; `punct-proba.ck` neatins (centrul) | **DA** |
| FA′-5 (inf.) | pasul median 348,2 → 343,4 ms (−4,8; azi-dimineață −5,1); pierderea pasului 200: 9,7212 la ambele | DA |

**„Fără `acc`” TRECE la 16 × 768** (FA′-0, FA′-1, FA′-2 DA, FA′-3 DA, FA′-4 DA). Economia e la bit și dă exact cât am socotit
(434,1 MiB CALCUL în sesiunea 537, 434 MĂSURAT). Intră în noapte doar cu hotărârea lui Adrian (~3 ian); OS-ul o refuză azi lângă
`--faza-bucati` (P6-671), deci pe noapte ar merge doar pe faza pe simboluri — pe bucăți `acc` rămâne.

**Ce deschide (pe hârtie, CALCUL din tabelul porții, sesiunea 537, la liberul MĂSURAT 7.474 MiB, rezerva 256):**
- **16 × 768, 6 × 4 (noaptea):** marja pe simboluri +1.035 → **+1.469 MiB**; nimic nou de pornit, doar loc.
- **20 × 768, 6 × 4:** −324 NU → **+218 LA LIMITĂ** (sub 512): singură, economia **nu** ajunge pentru noapte; cu R-4 (`act` + `h1`/`h2`,
  probele R4P / LP neîncepute) → +1.298 INCAPE. Deci 20 de straturi la lotul nopții cer întâi probele R-4.
- **20 × 768, 3 × 8:** +1.811 → +2.354; **24 × 768, 3 × 8:** +833 → +1.483 (în plus +650 MiB). Dar 24 × 768 se oprește azi la pasul 11
  din alt motiv (defect MMU, `docs/C-216_PROBA24_PASUL11.md`): până nu se lămurește acela, economia nu schimbă nimic la 24.
- **24 × 768, 6 × 4:** −1.683 → −1.033 NU; doar cu R-4 +263 LA LIMITĂ (doar ca probă).
- Ce am verificat azi pe placă e doar 16 × 768; la 20 / 24 cifrele sunt CALCUL (aceeași formulă `4 · greutăți − 48 MiB`, confirmată la
  16 la ±1 MiB).
