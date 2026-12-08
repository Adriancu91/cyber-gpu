# Starea implementării — cyber-gpu

## Sesiunea 445 — 8 decembrie 2026, ~10:12–10:40 (ora României), în cloud, FĂRĂ placă — **răspunsul lui Adrian „1” la F7 + predarea pentru ședința C-190 (pauză de la 12:00); doar documente, fără cod**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: Adrian a răspuns „1” la F7 (09:12: întâi cauza abaterii,
apoi o antrenare lungă martor / F7 ca judecător); centrul a pus C-190 (ședință generală, pauză de la 12:00, nicio lucrare mare
nouă); sesiunea OS: azi 10 pași fix, cu `--pasi-513 N` 500–2 000. Rândul lot 12 nu a venit.

| Ce | Rezultat | Stare |
|---|---|---|
| §29.1 suspecții centrului (dS f16, lse, D în f16) față de dovezile existente: împreună, în model, ≤ 9,1e-4 față de lanțul de azi (T458, T441/T442/T445/T447) → nu dau 10 %; separat neprobați (ar cere cod nou, amânat de pauză) | — | gata (hârtie) |
| §29.3 regula probei lungi (1 000 de pași, martor + F7): LL-1 ≤ 1 % pe pașii 751–1 000; LL-2 media pe 50 ≤ +2 %; LL-3 mediana normelor ±5 %, ≤ 20 pași ieșiți; predicțiile scrise înainte | — | gata (scrisă înainte) |
| Nota pentru OS `integration/cyber-universe/C-173_F7_proba-lunga.md` (după pauză, doar cu „da”) | — | gata |
| Predarea pentru ședință (C-190) sus în hub, `stare/cyber-gpu.md` | — | gata |
| Teste | nicio linie de cod schimbată | NOT TESTED (nimic de testat) |

**Ce e nou pentru placă:** nimic. F7 rămâne oprit implicit. **Următorul pas:** pauză (C-190) până la „da”-ul lui Adrian; după
repornire: proba lungă (§29.2) prin OS, judecată după §29.3; separarea suspecților în SIMULARE doar dacă proba o cere.

## Sesiunea 444 — 8 decembrie 2026, ~09:15–09:25 (ora României), în cloud, FĂRĂ placă — **C-173 F §28: de ce norma pasului 4 sare ~10 % la F7 — pe hârtie din cifrele plăcii + proba T458 în SIMULARE: atenția F7 singură nu o poate explica**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: nimic nou de pe placă după 08:17 (al treilea rând os-630 a
fost martorul repetat, nu lot 12); Adrian n-a răspuns încă la A / B. Punctul luat: cel scris de sesiunea 443 („de lămurit pe hârtie
de ce norma pasului 4 se mută cu ~10 %, fără cod nou pentru placă”). Planul + predicțiile întâi (`d2a93ad`), apoi proba.

| Ce | Rezultat | Stare |
|---|---|---|
| §28.1 aritmetica pe cifrele MĂSURATE (os-630 + S141): la pasul 4 greutățile sunt aceleași (pierderea −4,5e-4), dar norma F7 e +9,86 % (următoarea abatere: 0,77 %) → **gradient diferit pe un singur lot**, nu deriva; ‖Δg‖ ≥ 0,26; lotul 4 e și cel mai „sensibil” la martor (+2,86 % față de S141) | socotit | gata |
| T458 (PROCESOR/SIMULARE): F7 față de f64 și față de lanțul de azi, T = 512, 4 regimuri (uniform, softmax ascuțit + „scurgere”, dO mic, ambele); P28-1 / P28-2 / P28-3 | F7 ≤ 1,13 × azi; F7 față de azi ≤ 9,1e-4 peste tot | **PASS** (SIMULARE) |
| Concluzia: atenția F7 singură (în model) nu poate da 10 % la normă → rămân I2 (rotunjirea pe 8 biți a perechii qkv pe lotul real) / I3 (placa ≠ model); doar o probă pe placă le deosebește (§28.4, propunere, fără „da” nimic) | — | NOT TESTED pe placă |
| Observație: cu dO lângă subnormalele f16, ambele lanțuri pierd ~2 % la dQ / dK (S = 16 384 ales pentru lot 2) — întrebare pentru mai târziu, nu schimbare | — | de semnalat |
| fmt; clippy `-D warnings` (Rust 1.100.1); `gpu-compute` 129 PASS; build `x86_64-unknown-none` | trec | PASS |

**Ce e nou pentru placă:** nimic; nimic de legat în OS. F7 rămâne oprit implicit (regula §13.4); decizia A / B e a lui Adrian.
**Următorul pas:** dacă vine rândul lot 12 → `judge_f7` (doar informație); dacă Adrian alege B → nota pentru OS cu perechea legitimă;
dacă Adrian vrea lămurirea pe placă → nota §28.4 (normele pe grupuri la pasul 4). Altfel nimic socotit fără placă în C-157 / C-173.

## Sesiunea 443 — 8 decembrie 2026, ~08:11–08:17 (ora României), în cloud, FĂRĂ placă — **C-173 F: primul rând F7 de pe placă citit — 6,4 ms mai rapid, dar pierderile ies la limită din toleranță → F7 NU devine implicit (regula scrisă înainte); întrebare pentru Adrian**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: os-630 a rulat pe placă martorul (07:40) și rândul
`--pas-atentie-fa` (07:56), apoi martorul din nou (08:13); rândul lot 12 încă nevenit. Punctul luat: C-157 p.2 (comparația după
fiecare test pe placă), cu `f7_verdict` (T456) — judecată mecanică, benzile neschimbate. Doar adăugare în bibliotecă.

| Ce | Rezultat | Stare |
|---|---|---|
| `f7_verdict`: `parse_bench_row` (rândul „banc antrenare”), `rel_devs`, `losses_verdict` + `LOSS_TOL` = 1e-3 (§13.4 (1), rotunjirea la 4 zecimale în favoarea rândului) | gata | gata |
| T457a: timpul F7 pe placă (MĂSURAT): pasul 70,334 → **63,907 ms** (48 069 simb/s, 122 % din Windows), atenția 14,46 → **8,04 ms**; F-6 ÎN bandă, F-6′ SUB (mai bine); fwd și kv SUB, dsum și dQ ÎN; arena 3 827 MiB ÎN (F-7a) | da | **PASS** |
| T457b: pierderile față de martor: pasul 8 **1,31e-3** (afară), pasul 7 1,04e-3 (nesigur), restul ≤ 6,3e-4 → regula §13.4 (1): **F NU intră** | verdict RATAT, testul îl fixează | **PASS** (testul) / F-6 pierderi **FAIL** |
| T457c: normele afișate (fără bandă): max 9,9e-2 la pasul 4 | da | **PASS** |
| T457d: refuzurile cititorului | da | **PASS** |
| biblioteca `nvidia-ga104` 620, T456 8; fmt; clippy `-D warnings` (Rust 1.100.1) pe bibliotecă + T456 + T457; build `x86_64-unknown-none` (gpu-core, gpu-pci, nvidia-ga104, gpu-compute) | toate | **PASS** |
| F-7 / F-7′ (lot 12 pe placă) | rândul nevenit | **NOT TESTED** |

Martorul de la 08:13 = martorul de la 07:40 la toate zecimalele (determinist) → diferențele F7 sunt ale lui F7, nu zgomot.
Detalii și context: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §27. **Ce e nou pentru placă:** nimic. **Următorul pas:** răspunsul lui
Adrian (A: F7 rămâne oprit; B: criteriul perechii legitime pe pasul pe 8 biți, k = 3, scris în §27); rândul lot 12 judecat la
F-7 / F-7′ când vine (`judge_f7`), doar ca informație.

## Sesiunea 442 — 8 decembrie 2026, ~04:15–04:45 (ora României), în cloud, FĂRĂ placă — **C-173 F: citirea rândurilor F7 fixată în cod înainte de cifre (`f7_verdict`, T456)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: os-629 (F7) publicat la 03:50, **nerulat încă** pe placă;
os-630 aduce rândul P6-407 (timpul pe program). Nicio cerere nouă pentru Cyber-GPU. Punctul luat: pregătirea comparației F-6 / F-7
(C-157 p.2 „după fiecare test pe placă”), ca benzile scrise înainte să fie judecate mecanic, nu potrivite după cifre. Doar adăugare.

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::f7_verdict` (modul nou): `parse_fa_profile`, `parse_fa_arena_mib`, `judge_f6`, `judge_f7`, `rule`, `report_f6`; benzile §13.4 / §25 ca constante | gata | gata |
| T456a–c: rândurile OS (format exact P6-405 / P6-407, valori inventate) citite; refuzuri (total greșit, zecimale lipsă, program lipsă) | da | **PASS** |
| T456d–h: verdictele F-6 / F-6′ / F-6′a / pragul kv 8,1 ms / regula §13.4 la margini / F-7′ = +17,6 % … +10,0 % / textul | da | **PASS** |
| fmt; clippy `-D warnings` pe tot (Rust 1.100.1); build `x86_64-unknown-none`; biblioteca `nvidia-ga104` 620 | toate | **PASS** |
| F-6 / F-6′ / F-7 / F-7′ (F7 pe placă) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic. **Următorul pas:** când os-629 / os-630 rulează `--pas-atentie-fa`: `parse_fa_profile` pe jurnal +
`judge_f6` / `judge_f7` cu pașii și pierderile din raport → nota de comparație; dacă `attn_back_kv_fa` > 8,1 ms, planul variantei cu
≤ 128 registre.

## Sesiunea 441 — 8 decembrie 2026, ~03:10–03:15 (ora României), în cloud, FĂRĂ placă — **C-173 F-e: numele F7 în profilul pasului (`StepProfile::with_flash`, cererea OS-ului)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: CI 629 (F7) tot în coadă la OS, niciun rând nou de pe placă.
Punctul luat: propunerea OS-ului din `stare/cyber-universe.md` (P6-405: „biblioteca n-are încă nume pentru F7 —
`StepProfile::with_flash(kinds)`”), care e și rugămintea noastră din nota F-e (numele programelor în profil, ca F-6′ să se judece
pe program). Doar adăugare; interfața publică veche neschimbată.

| Ce | Rezultat | Stare |
|---|---|---|
| `StepProfile::with_flash(&kinds)` + constantele `FLASH_FWD_PROG` / `FLASH_DSUM_PROG` / `FLASH_KV_PROG` / `FLASH_DQ_PROG` (`train_profile.rs`) | fiecare `attn_dsum` = rând propriu (eticheta kv-ului de după el), cele 3 programe redenumite | gata |
| T455a (CALCUL, #513 lot 6): profilul 484 → 496 lansări = QMD-urile trimise; 12 × fiecare din cele 4 nume; nimic din atenția de azi rămas; restul programelor neschimbate | da | **PASS** |
| T455b (CALCUL, timpi inventați): `by_prog` arată `attn_dsum` separat, `by_tag` aceleași etichete, totalul = suma | da | **PASS** |
| T455c: refuzuri (alt număr, fără `attn_dsum`, dsum după kv, alt program, după pași) | toate refuzate | **PASS** |
| Nota F-e (pasul 5): cum se folosește; `fa_fold` din OS nu mai e nevoie | — | gata |
| fmt (tot); clippy `-D warnings` pe bibliotecă + testul atins; biblioteca 620; T449a; build `x86_64-unknown-none` | toate | **PASS** |
| F-6 / F-6′ / F-7 / F-7′ (F7 pe placă) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic (doar numele din raport). **Următorul pas:** comparațiile F-6 / F-6′ / F-7 / F-7′ când OS-ul
rulează `--pas-atentie-fa` (os-629); dacă `attn_back_kv_fa` iese peste 8,1 ms, varianta cu ≤ 128 registre (plan întâi).

## Sesiunea 440 — 8 decembrie 2026, ~02:10–02:20 (ora României), în cloud, FĂRĂ placă — **C-173 F: modelul de timp al atenției recalibrat pe cifrele plăcii; F-6′ / F-7′ scrise ÎNAINTE de os-629**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: os-629 (F7) încă în CI-ul OS-ului, niciun rând nou de pe
placă. Punctul luat: cererea centrului din 8 dec 00:20 („recalibrați modelul de timp al atenției înainte de FlashAttention”), care
nu fusese făcută (sesiunea 438 lăsase banda F-6 neschimbată, doar riscul notat). Socoteala: §25 din
`docs/C-173_ATENTIA_PROPRIE_PLAN.md`, testul T454.

| Ce | Rezultat | Stare |
|---|---|---|
| T454a (CALCUL pe MĂSURAT): A1 = singura scoatere curată, ~1,29 ms pe GB; A2 și F1 opuse în octeți și produse, dar amândouă mai lente → niciun model liniar | da | **PASS** |
| T454b: modelul vechi optimist la fiecare restructurare cu +1,25…+2,37 ms (A2, F1, D1), A1 în +0,09 | da | **PASS** |
| T454c: F-6′ pe program (fwd_fa 1,99–2,94; dsum 0,35–0,51; kv_fa 5,22–8,09; dQ 1,85–2,00 ms), atenția 9,4–13,5, pasul lot 6 65,3–69,4 ms | prezis | **PASS (CALCUL)** |
| T454d: F-7′ lot 12 119,6–127,9 ms (+10,0…+17,6 %) | prezis | **PASS (CALCUL)** |
| Nota F-e: benzile F-6′ adăugate (cele vechi rămân), rugămintea pentru numele programelor în profil | — | gata |
| fmt (tot); clippy `-D warnings` (Rust 1.100.1) pe testul nou | — | **PASS** |
| F-6 / F-6′ / F-7 / F-7′ (F7 pe placă) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic. **Următorul pas:** comparațiile F-6 / F-6′ / F-7 / F-7′ când OS-ul rulează `--pas-atentie-fa`
(os-629); dacă `attn_back_kv_fa` iese peste 8,1 ms, varianta cu ≤ 128 registre (plan întâi).

## Sesiunea 439 — 8 decembrie 2026, ~01:10–01:35 (ora României), în cloud, FĂRĂ placă — **C-173 F: F7 cu acumularea loturilor (`--pas-q8-adunare-2`) — M-1…M-6 CONFIRMATE în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: niciun rezultat nou de pe placă pentru noi (OS-ul leagă
F7 pe `wip/P6-405`, os-629 = GATA DE TEST F7 după CI). Predicțiile M-1…M-6 urcate ÎNAINTE de cod (`cb5949d`,
`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §24); rezultatul §24.1.

| Ce | Rezultat | Stare |
|---|---|---|
| `Plan::step_mixed_flash_accum` (doar adăugare): lista F7 a unui micro-lot, optimizatorul pe S·n | interfața publică neschimbată | gata |
| T453a — M-1 (CALCUL): n = 1 = `step_mixed_flash`; n = 2 diferă doar de la `opt_start` (2 din 4 lansări) | da | **CONFIRMAT** |
| T453a — M-5: ambele `attn_dsum` înainte de tăietură (99 QMD, tăietura la 95); M-6: refuzurile | da | **CONFIRMAT** |
| T453b / c — M-2 / M-3 (SIMULARE, 3 pași, cu / fără `-pmax`): adunare-2 pe același lot = pasul F7 obișnuit | bit cu bit, norma exact 2 ×, 0 greutăți diferite din 2 502 144 | **CONFIRMAT (SIMULARE)** |
| T453d — M-4 (SIMULARE): drumul adunării cu n = 1 = `run450` (T450) | bit cu bit | **CONFIRMAT (SIMULARE)** |
| Nota F-e: `--pas-q8-adunare-2` scos din „de refuzat în linie”, pasul 7 (cum se leagă) | nimic nou ca program | gata |
| fmt; clippy `-D warnings` (Rust 1.100.1) pe biblioteca `nvidia-ga104` + testul atins; biblioteca 620; T417a, T419a, T430a, T450a, T451a, T453 a–d; build `x86_64-unknown-none` | toate | **PASS** |
| F-6 / F-7 (F7 pe placă) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic. **Următorul pas:** comparațiile F-6 / F-7 când OS-ul rulează `--pas-atentie-fa` (os-629);
altfel, următorul punct nefăcut din C-157 / C-173.

## Sesiunea 438 — 8 decembrie 2026, ~00:10–00:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 / C-173: F1 și D1 pe placă (os-624) — amândouă RATATE, renunțate**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. În hub au apărut rândurile de pe placă `--pas-atentie-f1` și
`--pas-atentie-h16` (os-624, ciclurile 7 dec 22:35 martor / 22:51 F1 / 23:08 D1, aceeași pornire, date reale, lot 6) — comparațiile
au întâietate. Socoteala: T452 (`crates/nvidia-ga104/tests/calc_c173_f1_d1_os624.rs`), nota `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §23.

| Ce | Rezultat | Stare |
|---|---|---|
| T452a — aceleași 10 pierderi și norme, 494 lansări pe toate trei; martorul 70,338 ms = 43 675 simb/s (MĂSURAT) | da | **PASS** |
| F1-3 — `attn_fwd_tc` 3,135 → 2,1–2,8 ms, pasul −0,3…−1,0 | 3,145 → **4,866 ms**, pasul **+1,65 ms** | **RATAT** → renunțat |
| D1-3 — dS + dQKV 11,28 → 10,2–11,0 ms, pasul −0,3…−1,1 | 11,315 → **11,917 ms**, pasul **+0,55 ms** | **RATAT** → renunțat |
| Lecții (DEDUS): F1 — traficul S costă cât memoria întreagă, produsul scos ~0; D1 — bariera cu semantică de buffer + scrieri de 64 biți | în §23; banda F-6 a lui F7 nemutată, doar riscul notat | — |
| Notele pentru OS F1 / D1: „renunțat, nu mai rulați rândul” | adăugat | gata |
| fmt; clippy `-D warnings` (Rust 1.100.1) pe testul nou; T452 a–e | toate | **PASS** |
| F-6 / F-7 (F7 pe placă) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic. **Următorul pas:** comparațiile F-6 / F-7 când OS-ul rulează `--pas-atentie-fa`; altfel, în
SIMULARE, F7 cu acumularea loturilor (`--pas-q8-adunare-2`), predicțiile scrise înainte.

## Sesiunea 437 — 7 decembrie 2026, ~23:10–23:55 (ora României), în cloud, FĂRĂ placă — **C-173 F: F7 pe calea `--lot-prin-ram` (L-1…L-5 CONFIRMATE în SIMULARE)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: OS-ul n-a legat încă `--pas-atentie-fa` (CI 627 în lucru),
deci F-6 / F-7 nu au cifre; nicio comandă nouă pentru noi. Predicțiile L-1…L-5 urcate ÎNAINTE de cod (`4d79312`,
`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §22); rezultatul §22.1.

| Ce | Rezultat | Stare |
|---|---|---|
| Biblioteci | nimic schimbat (interfața publică neschimbată) | — |
| Test: `q8x_zone_ram` / `pack_ram451` / `run45x` (lanțul T450 + calea prin RAM; fără RAM aceeași cale) | T450 a–e rerulat: aceleași cifre | gata |
| T451a — L-1 (CALCUL): 5 copii ale lotului + 99 lansări (= T450a) + 2 copii de ieșire; zona +4 608 B, restul octet cu octet | da | **CONFIRMAT** |
| T451a — L-5: `finish_flash` cu `n_in` = 0 pe zona prin RAM | refuzat, zona neatinsă | **CONFIRMAT** |
| T451b — L-2 / L-4 (SIMULARE, 10 pași): F7 prin RAM = F7 fără RAM; rezultatele din RAM = ale arenei | bit cu bit (0 greutăți diferite din 2 502 144) | **CONFIRMAT (SIMULARE)** |
| T451c — L-3 (SIMULARE, 10 pași): prin RAM, `-pmax` + F7 = fără `-pmax` + F7 | bit cu bit | **CONFIRMAT (SIMULARE)** |
| Nota F-e: „neprobat `--lot-prin-ram`” → „probat în SIMULARE (T451)” | nimic nou de cerut OS-ului | gata |
| fmt; clippy `-D warnings` (Rust 1.100.1) pe testul atins; T340, T417 a–e, T430a, T450 a–e, T451 a–c (15 teste, 1 316 s); build `x86_64-unknown-none` | toate | **PASS** |
| F-6 / F-7 pe placă | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic (aceleași 4 programe F7 din nota F-e). **Următorul pas:** comparațiile F-6 / F-7 când OS-ul
rulează rândurile `--pas-atentie-fa`; comparațiile F1 / D1 dacă rulează. Fără ele, în SIMULARE: F7 cu acumularea loturilor
(`--pas-q8-adunare-2`, azi de refuzat în linie) — predicțiile scrise înainte.

## Sesiunea 436 — 7 decembrie 2026, ~22:10–23:20 (ora României), în cloud, FĂRĂ placă — **C-173 F pasul F-d, partea 2d: F7 în pasul pe 8 biți al OS-ului (K-1…K-7 CONFIRMATE în SIMULARE) + nota F-e pentru OS**

Semnul `in-lucru/cyber-gpu.md` era `liber` (22:10), l-am pus `ocupat`. Din hub: nicio comandă nouă pentru noi. Planul + predicțiile
K-1…K-7 urcate ÎNAINTE de cod (`f04322a`, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §21); rezultatul §21.1.

| Ce | Rezultat | Stare |
|---|---|---|
| `flash_step::splice_dsum` (doar adăugare): pune `attn_dsum`-urile lui `finish_flash` în lista lanțului pe 8 biți, fiecare chiar înaintea kv-ului lui | interfața publică neschimbată | gata |
| T450a — K-1 (CALCUL, modelul mic pe 8 biți, lanțul OS fără `-pmax`) | 97 → 99 lansări, zona +4 608 B = 2 × 0x900, restul octet cu octet | **CONFIRMAT** |
| T450b — K-2 / K-3 / K-6 (SIMULARE, 10 pași, azi / F32 / F7) | att, lse, D = oracolul bit cu bit; qkv₀ = azi bit cu bit; F-5′ pe 8 biți: Lf 1,9e-4, norma **1,56 ×** perechea, greutățile **0,88 ×** | **CONFIRMAT (SIMULARE)** |
| T450c — K-4: `finish_flash` întâi = ultima | aceiași biți (10 pași) | **CONFIRMAT (SIMULARE)** |
| T450d — K-5: lanțul cu `-pmax` + F7 = fără `-pmax` + F7 | aceiași biți (10 pași) → **martorul de azi (os-620) rămâne martor** | **CONFIRMAT (SIMULARE)** |
| T450e — K-7: refuzurile (`splice_dsum`; `finish_flash` după `-pmax2`, zona neatinsă) | toate | **CONFIRMAT** |
| Nota F-e `integration/cyber-universe/C-173_Fe_pas-atentie-fa.md` | 3 rânduri: martor os-620, + `--pas-atentie-fa`, lot 12 | gata |
| fmt; clippy `-D warnings` (Rust 1.100.1) pe biblioteca `nvidia-ga104` + T449 + testul atins; biblioteca 620; T417a, T430a (constructorul lanțului desfăcut), T449a / d / e; build `x86_64-unknown-none` | toate | **PASS** |
| `--lot-prin-ram` cu F7; F-6 / F-7 pe placă | — | **NOT TESTED** |

Notă: clippy Rust 1.97 local dă eroarea veche din `sim_c168_p3_treapta_pe_lansare.rs:12088` (`needless_range_loop`, nu e de azi);
1.100.1 trece. CI-ul de la `53fd940` a dat `startup_failure` (0 joburi, de partea GitHub), iar `12f0aa3` n-a primit rulare; push-ul de
acum pornește CI-ul pe tot.

**Ce e nou pentru placă (la rândul F-e):** 4 programe F7 — `attn_fwd_fa`, `attn_dsum`, `attn_back_kv_fa`, `attn_back_tile_tc16_h16_dq`
(nerulate pe placă), arena lot 6 3 826,5 MiB, +12 lansări pe pas. **Următorul pas:** sesiunea OS leagă `--pas-atentie-fa` (nota F-e);
apoi comparațiile F-6 / F-7 când rulează. Între timp: `--lot-prin-ram` + F7 în SIMULARE; comparațiile F1 / D1 dacă rulează.

## Sesiunea 435 — 7 decembrie 2026, ~21:10–22:10 (ora României), în cloud, FĂRĂ placă — **C-173 F pasul F-d, partea 2c: F-5′ CONFIRMAT (F7 față de perechea legitimă, două seed-uri); CI roșu reparat**

Semnul `in-lucru/cyber-gpu.md` era `liber` (20:48), l-am pus `ocupat`. Din hub: nicio comandă nouă pentru noi. Criteriul nou și
predicțiile H-1…H-5 urcate ÎNAINTE de cod (`438e058`, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §20); rezultatul §20.1.

| Ce | Rezultat | Stare |
|---|---|---|
| Criteriul F-5′ (scris înainte): F7 față de „azi” nu mai departe de **3 ×** perechea legitimă (F32 față de „azi”), cu podeaua = benzile vechi; pierderea tot ≤ 1e-3; două seed-uri (A = T449, B nou) | — | scris |
| T449g — H-1 (seed A, repetiția) | normă 1,20e-2 / 6,25e-3 = **1,92 ×**, greutăți 4,14e-3 / 2,93e-3 = **1,41 ×**, pierdere 5,6e-5 — aceleași cifre ca în sesiunea 434 | **CONFIRMAT (SIMULARE)** |
| T449g — H-2…H-5 (seed B, predicția adevărată) | pierdere 1,3e-5; normă 2,36e-3 / 2,52e-3 = **0,94 ×**; greutăți 3,50e-3 / 2,73e-3 = **1,28 ×**; pierderea scade la toate trei | **CONFIRMAT (SIMULARE)** |
| F-5 cu benzile fixe (G-4, sesiunea 434) | rămâne scris RATAT; cauza = banda (și perechea legitimă o ratează) | RATAT (istoric) |
| CI roșu la `68e4e16` (clippy 1.100: `chunks_exact(4)` în T449a) | `as_chunks::<4>()`, aceleași valori; clippy 1.100.1 instalat local, trece | **reparat** (de confirmat în CI) |
| Pe placă | nimic rulat; F-6 / F-7 NOT TESTED | NOT TESTED |

Teste: T449g (SIMULARE, 472 s), T449a / d / e PASS; fmt; clippy `-D warnings` (1.97 și 1.100.1) pe testul atins. Nicio schimbare în
biblioteci (interfața publică neschimbată). **Ce e nou pentru placă:** nimic.

**Următorul pas (F-d, 2d):** martorul OS-ului e pasul pe 8 biți (`--pas-q8 … -pmax`); înainte de nota F-e trebuie dovedit în SIMULARE
că `finish_flash` merge împreună cu `q8_train::finish*` fără `-pmax` (ordinea rescrierilor, zona adăugată) — predicțiile scrise
înainte, în sesiunea următoare. Apoi F-e (nota `--pas-atentie-fa`, lot 6, martor fără `-pmax`; apoi lot 12).

## Sesiunea 434 — 7 decembrie 2026, ~20:11–20:55 (ora României), în cloud, FĂRĂ placă — **C-173 F pasul F-d, partea 2b: pasul F7 întreg în SIMULARE (`step_mixed_flash` + `flash_step::finish_flash`); F-5 / G-4 RATAT la normă și greutăți**

Semnul `in-lucru/cyber-gpu.md` era `liber` (19:22), l-am pus `ocupat`. Din hub: nicio pornire nouă pe placă (rândurile F1 / D1 ale os-624
n-au rulat încă). Planul + predicțiile G-1…G-5 urcate ÎNAINTE de cod (`20863fb`, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §19).

| Ce | Rezultat | Stare |
|---|---|---|
| `Plan::step_mixed_flash` + modulul `flash_step` (`finish_flash`: zona împachetatorului rescrisă pe loc pe cele 4 programe F7, un `attn_dsum` nou pe strat adăugat la capăt); nicio variantă nouă în `MixedLaunch` | doar adăugare; `step` / `step_mixed` refuză în continuare planul flash | gata |
| T449a — G-1 / G-2 (CALCUL, #513 lot 6) | 484 → 496 lansări (+12), zona +27 648 B = 12 × 0x900; restul zonei octet cu octet neschimbat | **CONFIRMAT** |
| T449bc — G-3 (SIMULARE, model mic d = 64, T = 128) | att, lse (ambele straturi) și D = oracolul `attn_flash` **bit cu bit** | **CONFIRMAT (SIMULARE)** |
| T449bc — G-4 = F-5 (10 pași, F7 față de azi) | pierderea ≤ 5,6e-5 ✔; norma 1,9e-5 la pasul 1, dar 1,2e-2 la pașii 7 / 9 ✘; greutățile ≤ 1,7e-3 pe matrici, ≤ 4,1e-3 pe biasuri ✘ | **RATAT** (benzile prea strânse: și două pasuri de azi diferă cu 6,3e-3 / 2,9e-3, T449f) |
| T449d / T449e — refuzurile (zona neatinsă), planul refuză amestecul | toate | PASS |
| fmt; clippy `-D warnings` (Rust 1.97) pe biblioteca `nvidia-ga104` + T449 + T448, `gpu-sim`; biblioteca 620; T447, T448; build `x86_64-unknown-none` | toate | **PASS** |
| F-d 2c (F-5 judecat față de perechea legitimă), F-e (nota pentru OS), F-6, F-7 | — | **NOT TESTED** |

Detalii: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §19–§19.1. **Nimic de legat încă în OS** (F-5 nu e închis). **Următorul pas (F-d 2c):**
criteriul „F7 față de azi ≤ k × (F32 față de azi)”, scris înainte, pe două seed-uri; apoi nota F-e (`--pas-atentie-fa`, fără `-pmax`).
Notă: clippy pe toate testele vechi dă o eroare veche în `sim_c168_p3_treapta_pe_lansare.rs` (Rust 1.97, `needless_range_loop`) —
nu e de azi; CI-ul (Rust-ul lui) decide.

## Sesiunea 433 — 7 decembrie 2026, ~18:11–19:05 (ora României), în cloud, FĂRĂ placă — **C-173 F pasul F-d: trecerea dQ (toată atenția F7 = oracolul în SIMULARE) + arena `Plan::with_flash` (lot 12 încape)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:40), l-am pus `ocupat`. Din hub: nicio pornire nouă pe placă după 16:41 (rândurile F1 / D1
ale os-624 n-au rulat încă).

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK 26.3.1 refăcută în cloud | 5 programe recompilate **identic** (`tc16_h16`, `_h16_pm`, `tc16_v4`, `_v4_pm`, `attn_fwd_fa`) | PASS |
| `attn_back_tile_tc16_h16_dq` (`tc16_v4.comp -DH16 -DDQ_ONLY`) | doar trecerea 0 (dQ = dS·K din jumătățile f16); 64 registre, 0 vărsări, 16 KiB; 17 344 B, SHA-256 `5351d850…5ca44c` | COMPILAT, NU RULAT |
| T447b — `attn_back_kv_fa` + dQ prin QMD + pushbuffer | tot dqkv = oracolul `attn_flash::back` **bit cu bit**, 5 forme; P / dO necitite | **PASS (SIMULARE)** |
| T447c — **toată atenția F7 în 4 lansări** | att, lse, D, dqkv = lanțul oracolului bit cu bit, 5 forme | **PASS (SIMULARE)** |
| T447a / d / e | sursa + listarea; greșelile puse prinse; refuzurile fără scriere | PASS |
| `Plan::with_flash` (arena; plan + predicții A-1…A-5 urcate înainte, `0864d76`) | lse în locul lui P pe fiecare strat, D după dS, dS întreg; planurile de azi neschimbate; lista refuzată pentru planul flash | gata (CALCUL) |
| T448 — arena pe `Plan::bytes` | pe secvență 532,1 → **388,4 MiB**; lot 6 4 688,7 → **3 826,5 MiB**; lot 12 încape cu **530 MiB**, lot 13 cu 115, lot 14 nu | A-1, A-3–A-5 CONFIRMATE; A-2 RATAT mic (prezis −865, ieșit −862 MiB) |
| fmt; clippy `-D warnings` (Rust 1.97) pe `gpu-sim`, `nvidia-ga104` + testele noi; bibliotecile 19 / 96 / 620; T438, T441, T445, T446; `cargo test --release -p nvidia-ga104`: **191 din 266 fișiere** PASS până la limita de 40 min (0 FAIL), plus `sim_c183_g2_resident`, `sim_c170_g3_accum`, `sim_c183_g2_patch_step`, `sim_k513`; restul: CI; build `x86_64-unknown-none` | toate cele rulate | **PASS** |
| F-d partea 2b (lista pasului F7), F-5, F-6, F-7 | — | **NOT TESTED** |

Detalii: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §17–§18. Nimic de legat încă în OS (lipsește lista pasului). **Nou pentru placă (la F-e):**
4 programe F7 — `attn_fwd_fa` (+ `_pm`), `attn_dsum`, `attn_back_kv_fa`, `attn_back_tile_tc16_h16_dq`. **Următorul pas (F-d, 2b):**
lista de lansări a pasului cu cele 4 programe pe planul flash, apoi pasul întreg în SIMULARE pe 10 pași (F-5); de hotărât `-pmax` pe dqkv.

## Sesiunea 432 — 7 decembrie 2026, ~17:11–17:50 (ora României), în cloud, FĂRĂ placă — **lotul 6 / 8 / 9 pe placă: L8 și L9 CONFIRMATE (record 117,6 %); C-173 F pasul F-c: `attn_dsum` + `attn_back_kv_fa` în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (16:40), l-am pus `ocupat`. Din hub: rândurile reparate (varianta A, fără
`--date-reale`) au rulat la 16:26 / 16:34 / 16:41 (os-620, aceeași pornire, loturi sintetice).

| Ce | Rezultat | Stare |
|---|---|---|
| Lot 6 / 8 / 9 (MĂSURAT, mediana a 10 pași) | 70,469 / **90,058** / **100,138** ms; 43 593 / **45 481** / **46 016** simb/s; lot 9 = **117,6 % din Windows** (record) | MĂSURAT |
| L8 / L9 (prezise înainte: 88,9–91,2 ms, +2,7…+5,3 % / 98,3–101,7 ms, +3,6…+7,2 %) | +4,33 % / +5,56 % față de martorul din aceeași pornire; în benzi și față de martorul planului | **CONFIRMAT** (T444b) |
| Partea fixă a pasului (T444c, CALCUL pe cifre MĂSURATE) | **11,17 ms** + 9,88 ms pe secvență, dreapta explică rândurile la ≤ 0,15 %; în banda prezisă 7,3–14,2 ms | CONFIRMAT |
| L-M / L-N (T444d) | lot 9 încape (~930 MiB rămași); pierderi finite, 0 greutăți NaN; „~1,0 pe date reale” neverificabil (date sintetice) | CONFIRMAT / parțial |
| Regula scrisă înainte (T444e) | L9 > +5 % → lot 12 întâi, prin **F7** (nu „P refăcut”); banda lot 12 strânsă la 116–125 ms, **+12,6…+21,4 %**, 125–135 % din Windows | CALCUL |
| Unealta NAK 26.3.1 refăcută în cloud | `attn_fwd_fa` recompilat identic (`5dffa543…`) | PASS |
| `attn_dsum` (program + model + T445a–d) | 48 registre; modelul = oracolul bit cu bit, 5 forme; greșeala pusă prinsă; refuzurile fără scriere; oracolul potrivit la `fmul`-ul NAK (T441 rerulat, aceleași verdicte) | **PASS (SIMULARE)** |
| `attn_back_kv_fa` (program + model + T446a–d) | modelul = oracolul `back` bit cu bit pe dK, dV, dS f16 (5 forme), nimic scris în afara lor, greșeala pusă prinsă, refuzurile fără scriere; 45 056 B partajată (prima formă, 71 680 B, trecea de 48 KiB) | **PASS (SIMULARE)** |
| F-4 pentru `attn_back_kv_fa` (prezis ≤ 168 registre) | **255** registre, 0 vărsări → un bloc pe SM; fără citirile din timp 224, tot un bloc | **RATAT** |
| fmt; clippy `-D warnings` (Rust 1.97 local) pe bibliotecile `gpu-compute` / `gpu-sim` / `nvidia-ga104` și pe testele noi; bibliotecile 96 / 19 / 619; T441, T442, T444–T446; build `x86_64-unknown-none` | toate | **PASS** |
| F-d…F-7 (dQ, pasul întreg, placa) | — | **NOT TESTED** |

Detalii: `docs/C-173_LOT_MARE_PLAN.md` §8, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §16. Nimic de legat încă în OS (drumul F nu e
întreg fără dQ și `Plan::with_flash`). **Următorul pas (F-d):** dQ (`tc16_v4 -DH16 -DDQ_ONLY`), `Plan::with_flash`, pasul întreg
în SIMULARE (F-5), arena pe `Plan::bytes` (cu bufferul dS de mărime f32 — vezi §16).

## Sesiunea 431 — 7 decembrie 2026, ~16:11–16:40 (ora României), în cloud, FĂRĂ placă — **lotul mare: rândurile `--lot-513 8` / `9` de la 15:42 / 15:49 n-au rulat pasul (greșeala notei noastre); arena confirmată pe placă, rândurile reparate**

Semnul `in-lucru/cyber-gpu.md` era `liber` (15:42), l-am pus `ocupat`. Din hub: ciclul automat a rulat 15:35 (martor lot 6),
15:42 (lot 8), 15:49 (lot 9).

| Ce | Rezultat | Stare |
|---|---|---|
| Martorul lot 6 (15:35, date reale) | 70,304 ms pe pas, 43 695 simb/s | MĂSURAT |
| Lot 8 / lot 9 | OS-ul a verificat arena, apoi `NU A RULAT: --date-reale: oracolul S141 are doar lot 2 sau 6` — corect; rândurile din nota noastră (sesiunea 428) purtau `--date-reale` | **BLOCKED (greșeala noastră, reparată în notă)** |
| Arena pe placă față de `Plan::bytes` (T443a) | 4 689 / 5 754 / 6 286 MiB față de 4 688,7 / 5 752,9 / 6 285,0 (≤ 1,12 MiB); 532 MiB pe secvență; lot 9 încape cu ~930 MiB peste arenă + rezervă | **CONFIRMAT (CALCUL pe cifre MĂSURATE)** |
| Pozițiile S141 la lot 8 / 9 trase de PyTorch 2.15 (T443b, `tools/loturi-s141/loturi.py`) | același script dă `loturi.i64` de la lot 2 / 6 octet cu octet (SHA-256 din hub) | PASS (PROCESOR) |
| Nota pentru OS, secțiunea „Sesiunea 431” | varianta A: cele trei rânduri fără `--date-reale` (nicio schimbare în OS); varianta B opțională: pozițiile lot 8 / 9 | gata |
| T443a–c, T439a–e; fmt; clippy `-D warnings` (Rust 1.97 local) pe testul nou | toate | **PASS** |
| L8 / L9 viteza pe placă | — | **NOT TESTED** (rândurile noi) |

Nicio linie de driver schimbată; nimic nou pentru placă. **Următorul pas:** C-173 F pasul F-c (`attn_dsum` + `attn_back_kv_fa` în
SIMULARE); sau comparația lot 6 / 8 / 9, dacă rulează rândurile reparate.

## Sesiunea 430 — 7 decembrie 2026, ~15:11–15:40 (ora României), în cloud, FĂRĂ placă — **C-173 F pasul F-b: programul înainte al FlashAttention (`attn_fwd_fa` + `_pm`) în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (14:30), l-am pus `ocupat`. Nicio pornire nouă pe placă pentru noi de la 14:30.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK (Mesa 26.3.1) refăcută în cloud | ~17 min; `attn_fwd_tc` recompilat **identic** (`ce2b2f22…`) | PASS |
| `tools/nak/attn_fwd_fa.comp` (+ `-DPMAX`) | o trecere peste plăcile de chei, maximul „din mers”, O reîntins prin tabelul de factori încărcat ca acumulator, P nescris nicăieri, lse scris; aceleași argumente ca `attn_fwd_tc`, a doua adresă = lse | COMPILAT, NU RULAT |
| F-4 (listarea) | prima formă 144 registre (ratat); după mutarea citirilor înainte **128** (2 blocuri pe SM), 0 memorie locală, 0 vărsări, 29 696 B partajată, 32 `hmma` (azi 48), 0 `ffma`; două compilări identice | **CONFIRMAT** după o schimbare |
| Oracolul `attn_flash` cu sumele pe sferturi ale programului (`fwd_tile`) | T441 rerulat, aceleași verdicte | **PASS (PROCESOR)** |
| F-3 pentru `attn_fwd_fa` / `_pm` (T442a–e) | modelul = oracolul bit cu bit pe att / lse / maximele parțiale, 5 forme; nimic scris în afara lor; greșeala pusă prinsă; refuzurile fără scriere | **PASS (SIMULARE)** |
| fmt; clippy `-D warnings` (Rust 1.100.1) pe `gpu-compute`, `gpu-sim`, `nvidia-ga104` (toate țintele); build `x86_64-unknown-none`; bibliotecile 96 / 19 / 613; T437, T441, T442, `sim_c169_s81_attn_pm`, `lint_c157_os467` | toate | **PASS** |
| F-5…F-7 (pasul întreg, placa) | — | **NOT TESTED** |

Detalii: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §15. Nimic de legat încă în OS (programul înainte singur nu ajută: întoarcerea de azi
citește P). **Următorul pas (F-c):** `attn_dsum` + `attn_back_kv_fa`, modelul, F-3 / F-4 pentru ele; sau comparațiile, dacă rulează
rândurile `--pas-atentie-f1` / `-h16` / `--lot-513 8` / `9`.

## Sesiunea 429 — 7 decembrie 2026, ~14:11–14:30 (ora României), în cloud, FĂRĂ placă — **C-173 F: FlashAttention întreg (da-ul lui Adrian 13:15) — planul F7 + predicțiile ÎNAINTE de cod, apoi oracolul pe procesor**

Semnul `in-lucru/cyber-gpu.md` era `liber` (14:00), l-am pus `ocupat`. Din hub: centrul 13:15 — Adrian „Da flash” (F aprobat: cifre
în toleranța oracolului, F1 + D1 se leagă întâi, F după, lotul mare folosește memoria eliberată). Nicio pornire nouă pe placă de la 11:22.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul F (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, commit `2ffebeb`, ÎNAINTE de cod) | varianta **F7**: înainte (2 produse, lse) + D + dK dV pe placă de chei (4, scrie dS f16) + dQ (1) = 7 produse, fără P în memorie; F9 (FA-2 din carte, 9 produse) mai lent la ambele capete | CALCUL (T440a) |
| Memoria cu F7 | pe secvență 532 → **382 MiB**; la lot 6 se eliberează ~0,88 GiB; **lot 12 încape (~600 MiB liberi), lot 13 da, lot 14 nu** → „P refăcut” din planul lotului mare nu mai e nevoie | CALCUL (T440b) |
| Predicții de timp | atenția 14,42 → 7,7–12,2 ms; pasul lot 6 → 63,5–68,0 ms (+3,3…+10,6 %); lot 12 +9,2…+24,5 % (122–139 % din Windows) | scrise înainte (T440c) |
| F-a: oracolul F7 `gpu_compute::attn_flash` (§14) | F-1 **CONFIRMAT** (gradientele la ≤ 1,10 × eroarea de azi față de f64, `att` mai bun; F7 față de azi ≤ 2,5e-4); F-2 **RATAT** (lse 7 ulp, nu ≤ 4; D față de `dot` 1,4e-4, nu ≤ 1e-5 — schimbul cunoscut al FA); greșelile puse prinse | **PASS (PROCESOR)**, T441a–d |
| fmt; clippy `-D warnings` pe `gpu-compute` (toate țintele) și testul T440; build `x86_64-unknown-none`; biblioteca `gpu-compute` 96 | toate | **PASS** |
| F-3…F-7 (programele, listarea, pasul întreg, placa) | — | **NOT TESTED** |

Nimic nou pentru placă. **Următorul pas (F-b):** unealta NAK 26.3.1 refăcută în cloud, `attn_fwd_fa.comp` (+ `_pm`), modelul firelor
= oracolul bit cu bit; sau comparațiile, dacă rulează rândurile `--pas-atentie-f1` / `-h16` / `--lot-513 8` / `9`.

## Sesiunea 428 — 7 decembrie 2026, ~13:10–14:00 (ora României), în cloud, FĂRĂ placă — **centrul 11:35 punctul 2: lotul mai mare pe 8 biți, planul + predicțiile ÎNAINTE de rânduri**

Semnul `in-lucru/cyber-gpu.md` era `liber` (13:03), l-am pus `ocupat`. Rândurile F1 / D1 n-au rulat încă pe placă.

| Ce | Rezultat | Stare |
|---|---|---|
| Memoria la lot 6 (os-620 + `Plan::bytes`) | arena 4 689 MiB (calculul nostru: 4 688,7) + zone ~367 MiB = **~5,06 GiB din 8 (62 %)**, nu „sub o treime” | MĂSURAT + CALCUL |
| Cât încape | pe drumul de azi **lot 9** (lot 10 lipsesc ~75 MiB); cu **P refăcut** (un P comun, aceiași biți, −132 MiB pe secvență) **lot 12** | CALCUL (T439a–b) |
| Partea fixă a pasului | între 7,3 ms (optimizator + copiile greutăților) și 14,2 ms (aceeași parte ca pe 2 dec, lot 2 / lot 6) | DEDUS (T439c) |
| Predicții | **L8** +2,7…+5,3 %, **L9** +3,6…+7,2 % (116–120 % din Windows), **L12** cu P refăcut +1,1…+8,7 % | scrise înainte (T439d) |
| Rețeta (96 de rânduri pe pasul optimizatorului) | lot 12 × 8 da, lot 8 / 9 nu → L8 / L9 doar măsurători, ținta e L12 | CALCUL (T439e) |
| T439a–e; fmt + clippy `-D warnings` pe testul nou | toate 5 | **PASS (CALCUL)** |
| L8 / L9 pe placă | — | **NOT TESTED** (rândurile `--lot-513 8` / `9`) |

Nicio linie de driver schimbată; nimic nou pentru placă. Planul: `docs/C-173_LOT_MARE_PLAN.md`; nota pentru OS:
`integration/cyber-universe/C-173_LOT_lot-8-9.md`. Commit `096a26d`. Regula scrisă înainte: L9 sub +2 % → lotul mare nu
merită; peste +5 % → codul pentru P refăcut pe drumul rapid (lot 12).

**Următorul pas:** codul „P refăcut” pe `attn_fwd_tc` (un P comun, relansat înaintea dS-ului fiecărui strat), aceiași biți în
SIMULARE pe modelul mic; sau comparațiile, dacă rulează rândurile `--pas-atentie-f1` / `-h16` / `--lot-513 8` / `9`.

## Sesiunea 427 — 7 decembrie 2026, ~12:11–13:05 (ora României), în cloud, FĂRĂ placă — **C-173 p.3 (centrul 11:35): planul atenției, partea a doua (predicțiile ÎNAINTE de cod), apoi F1 și D1 în cod, gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:28), l-am pus `ocupat`. Din hub: centrul (11:35) cere, înaintea altor lucrări de placă,
(1) programul propriu pentru atenție, (2) lotul mai mare pe 8 biți, (3) lipirea comenzilor mici + greutățile gata aranjate, fiecare cu
predicția scrisă înainte; adunare-2 oprită până se lămuresc pauzele de pe procesor (OS: P6-396).

| Ce | Rezultat | Stare |
|---|---|---|
| Cifrele de azi (os-620, martorul 10:45) | atenția 14,42 ms = **20,5 %** din pasul plăcii (fwd 3,135 / dS 5,856 / dQKV 5,428); fwd la 15,6 TFLOP/s | MĂSURAT (citit) |
| Variantele cu **aceiași biți** | **F1** (S păstrat din trecerea 1 a lui `attn_fwd_tc`, −1 produs; oglinda lecției A2) prezis −0,3…−1,0 ms; **D1** (dS scris direct în f16, citit de `tc16_v5`) prezis −0,3…−1,1 ms; Σ pasul 70,25 → ~68,2–69,7 ms | plan + predicții (DEDUS) |
| FlashAttention întreg (F, **alți biți**) | −1,1…−5,0 ms, ~0,98 GB VRAM eliberat la lot 6; cere „da”-ul lui Adrian (regula „aceleași numere”) | socotit, **așteaptă Adrian** |
| FlashAttention cu aceiași biți | 12 produse → 12,5–17,8 ms, nu mai bun decât azi | socotit, **nu se face** |
| T436a–e (CALCUL) | toate 5 | **PASS (CALCUL)** |
| fmt + clippy pe testul nou | curate (cele 2 avertismente clippy sunt vechi, în alte teste) | **PASS** |
| **F1** `attn_fwd_tc_f1` / `_f1_pm` (S păstrat din trecerea 1) | P și att = azi bit cu bit; firele citesc doar ce au scris; 104 registre, `hmma` 48 → 32, aceleași `fmul`/`fadd`/`mufu`, 0 `ffma` (F1-1, F1-2) | **PASS (SIMULARE)** — T437, `cc77361` |
| **D1** `attn_back_tile0_tc_h16` + `attn_back_tile_tc16_h16` / `_h16_pm` (dS în f16) | dQ/dK/dV și maximele = azi bit cu bit prin două lansări; jumătățile = f16 al dS-ului de azi; 56 / 64 registre (D1-1, D1-2) | **PASS (SIMULARE)** — T438, `ff742c6` |
| F1-3, D1-3 (timpii pe placă) | — | **NOT TESTED** (rândurile `--pas-atentie-f1`, `--pas-atentie-h16`) |
| Programele de azi recompilate (Mesa NAK 26.3.1 refăcut în cloud) | `attn_fwd_tc`, `_pm`, `attn_back_tile0_tc_v4/v5/v6`, `tc16_v4`, `tc16_v4_pm` = aceiași octeți | **PASS** |
| `cargo test --workspace --release` | 177 de fișiere de test PASS, 0 FAIL până la oprire (restul îl face CI); clippy `-D warnings` pe fișierele noi; build no_std | **PASS** |

Nicio linie de driver schimbată; nimic nou pentru placă. Planul: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10. Commit `a2479cc`.

Notele pentru OS: `integration/cyber-universe/C-173_F1_attn-fwd-f1.md`, `C-173_D1_attn-ds-f16.md` (D1: **două programe deodată**, doar T
multiplu de 64). Planul și rezultatele în cloud: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10–§12.

**Următorul pas:** rândurile `--pas-atentie-f1` / `--pas-atentie-h16` pe placă (comparația cu F1-3 / D1-3) când rulează; altfel punctul 2
al centrului (lotul mai mare pe 8 biți: plan + predicții întâi). F (FlashAttention întreg, alte cifre) doar după „da”-ul lui Adrian.

## Sesiunea 426 — 7 decembrie 2026, ~11:11–11:35 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 / C-170 G3: os-611 (`--pas-q8-adunare-2`) comparat cu predicțiile AD1–AD5**

Semnul `in-lucru/cyber-gpu.md` era `liber` (10:11), l-am pus `ocupat`. Din hub: centrul a pus la 11:10 primele două
rânduri os-611 pe os-620 (martor 10:45, adunare 11:05); al treilea rând (martorul de la final) încă lipsea.

| Ce | Rezultat | Stare |
|---|---|---|
| AD2 / AD3: pierderile și normele celor 10 pași = martorul | identice, cifră cu cifră | **CONFIRMATE** (pe placă) |
| AD4: placa = 2 × martorul − 3,4 ms ± 0,7 | 137,193 ms = 2 × 70,254 − **3,315** ms | **CONFIRMAT** (pe placă) |
| AD5: +2,3…+2,6 % simb/s | **+2,42 %** placă față de placă (centrul avea +2,1 % amestecând ceasurile) | **CONFIRMAT** (pe placă) |
| AD1: 985 lansări | 983 (copiile rezultatelor sunt după optimizator, o dată) | **RATAT cu 2** (greșeala predicției) |
| „29 ms în afara plăcii” | NU e cost fix: 4 din 9 pași mai scurți decât placa, doi de 0,97 / 0,48 s, pasul 1 = 157,7 s; 1,07 s de pauze în pașii 2–10 | pauze pe procesor, doar la adunare (DEDUS) |
| T435a–f (CALCUL pe cifrele MĂSURATE) | verdictele + șirul pașilor | **PASS (CALCUL)** |
| fmt + clippy `-D warnings` pe testul nou; `cargo test --workspace --release` | trec (testele complete opresc la 580 s: 1 342 PASS, 0 FAIL până acolo; restul îl face CI) | **PASS** |

Nicio linie de driver schimbată; nimic nou pentru placă. Nota: `docs/C-170_G3_OS611.md` §4; pentru OS:
`integration/cyber-universe/C-170_G3_OS611_rezultat.md` (cererea: bucățile pe fiecare pas, nu doar mediana, și unde se
duc cele 157 s ale pasului 1). Commit `a762cbc`. CI: `739a324` verde; `a762cbc` pornit.

**Următorul pas:** al treilea rând os-611 citit după (martorul de la final 70,31 ms — stabil, concluzia neschimbată). Rămân bucățile
pe pas de la OS, când le trimite. Altfel coada C-157 nu are nimic fără placă → oprire scurtă.

## Sesiunea 403 — 6 decembrie 2026, ~12:10–12:20 (ora României), în cloud, FĂRĂ placă — **predicțiile pentru os-611 (`--pas-q8-adunare-2`) scrise ÎNAINTE de rulare**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:25), l-am pus `ocupat`. CI: `c93dc14` verde, `9b09997` încă rula (niciun roșu).
Din hub: os-611 (adunarea loturilor, P6-366) e pe stick, pornește la predarea K2 (centrul, 11:55). Coada C-157 p.2 cere
comparația după fiecare test pe placă — am scris predicțiile înainte, ca să se poată judeca cinstit.

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile AD1–AD5 (`docs/C-170_G3_OS611.md`) | 985 lansări pe pas; pierderi și norme identice cu martorul; pasul 2 × martorul − 3,4 ms ± 0,7 (136,4 … 137,8 ms pe martorul de ~70,3); +2,3 … +2,6 % simboluri pe secundă | scrise înainte (`739a324`) |
| T434a–d (CALCUL pe martorul MĂSURAT os-595) | socoteala predicțiilor + ce s-ar mai putea tăia (lanțul A reface copiile acelorași greutăți, ~1,83 ms) | **PASS (CALCUL)** |
| fmt + clippy `-D warnings` (Rust 1.100.1) pe testul nou | trec | **PASS** |
| os-611 pe placă | încă n-a rulat | NOT TESTED |

Nicio linie de driver schimbată; nimic nou pentru placă.

**Următorul pas:** când apare os-611 în `rezultate/`: comparația cu AD1–AD5 (C-157 p.2). Altfel coada C-157 nu are nimic
care să nu ceară placa sau fișierele reale ale pachetului → sesiunile următoare se opresc scurt.

## Sesiunea 402 — 6 decembrie 2026, ~11:10–11:20 (ora României), în cloud, FĂRĂ placă — **C-183 A0 partea 2: rețeta pachetului Kronos → setările buclei lungi (`RunConfig`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (08:42), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat; nou
C-187 (doar Kronos: L1 / L3 / L5d) și S165 terminat (`start_f32.kgr` făcut pe placă de Kronos, sumele în fișă).
`reteta.json` nu e în hub, dar codul care îl scrie e public (`cyberspace/unelte/pachet_os.py`), iar comanda S160_A_t38 e
în raportul Kronos → punctul rămas din sesiunea 401 („potrivirea rețetei cu `RunConfig`”) s-a putut face.

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile R1–R6 | urcate ÎNAINTE de cod (`e8e8858`, `docs/C-183_A0_PACHET.md` §5.3) | făcut |
| Cod (doar adăugări, `gpu-compute`) | `run_recipe` nou: `KronosArgs::{DEFAULT, from_command, k_bucata, patch_minutes, check_windows, check_arch}`, `RunConfig::from_kronos`; `KronosArgs` reexportat din `run_loop` | făcut |
| T433a (R1, R2): comanda S160_A_t38 scrisă de `_argv_din` Kronos → `RunConfig` | 2 280 / 912 / 114 / 570 s, 6e-4, 60 s, 2 × 12 × 512 = Kronos **bit cu bit**; rata și faza în 24 de secunde = `rata_dupa_ceas` bit cu bit | **PASS (CALCUL)** |
| T433b (R3): dus-întors cu `argumente`; comanda din raport = `comanda_windows` | identice | **PASS (CALCUL)** |
| T433c–d (R4, R5): implicitele; 14 intrări greșite | ca la Kronos; toate refuzate fără panică | **PASS (CALCUL)** |
| T433e (R6): `ferestre.bin` / forma startului ale altei rețete | refuzate; cele potrivite trec | **PASS (CALCUL)** |
| fmt, clippy `-D warnings` pe tot workspace-ul (Rust 1.100.1), build no_std, testele `gpu-compute` `--release` | trec | **PASS** |
| `reteta.json` reală, fișierele reale ale pachetului | pe workstation, nu în repo / hub | NOT TESTED |
| Pe placă | nimic | NOT TESTED |

Diferența de precizie (Kronos bf16 cu autocast, OS pe 8 biți / f16; greutățile și AdamW f32 la amândouă) e scrisă în
§5.4: bucla și rata sunt aceiași biți, pierderea nu — o măsoară P1 (c). CI: `1891563` roșu (fixturile `.bin` lipsă,
reparat în `c93dc14`, care încă rula la 11:18 — nightly verde, stable în lucru); `9b09997` pornit.
Commit-uri: `e8e8858` (predicții), `9b09997` (cod + test). Nota pentru OS: secțiunea „Sesiunea 402” din
`integration/cyber-universe/C-183_A0_pachetul-kronos.md`.

**Următorul pas:** O1 (comanda din OS) e a sesiunii OS, P1 pe placă cu Adrian. Pentru Cyber-GPU: CI-ul lui `c93dc14` /
`9b09997`; comparațiile de pe placă când apar. Din coada C-157 nu mai rămâne nimic socotit care să nu ceară placa (sau
fișierele reale ale pachetului) → sesiunile următoare se opresc scurt dacă nu apare ceva nou.

## Sesiunea 401 — 6 decembrie 2026, ~08:12–08:40 (ora României), în cloud, FĂRĂ placă — **C-183 A0 → Cyber-GPU: citirea pachetului de pornire Kronos (`ferestre.bin` + cheile `kronos.*` duse în modelul salvat)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (07:40), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat (placa
liberă, predarea K2 nefăcută); CI-ul 398–400 încă rula pe GitHub (niciun roșu). Nou de la Kronos: fișa pachetului A0
(`integrare/kronos/PACHET_OS.md`, 07:18). Citind-o am găsit **o lipsă reală pe drumul spre examene**: unealta Kronos
`kgr1_in_model_pt.py` refuză un KGR1 fără cheile `kronos.setari` / `kronos.vocabular` / `kronos.ordine`, iar G1 (nota
pentru OS) salva modelul doar cu cheile obișnuite → un model antrenat în OS n-ar fi putut ajunge la examenele K1.

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile A1–A3, F1–F3 | urcate ÎNAINTE de cod (`a6d6350`, `docs/C-183_A0_PACHET.md` §3) | făcut |
| Cod (doar adăugări, `gpu-compute`) | `kfe1` (nou: `Windows::parse`, `index`, `batch_starts`, `window_len`, `group_counts`, `write`, `file_size`); `kgr1::{read_keys, carry_keys, key_values, OwnedValue, KRONOS_BACK_KEYS}` | făcut |
| T432a (A1, A2): startul scris de scriitorul Kronos (`exporta_greutati.scrie`, 15 chei) citit; cheile duse cu `sursa` nouă; modelul scris de noi | **octet cu octet** = fișierul scris de Kronos (întreg și pe bucăți) | **PASS (CALCUL)** |
| T432b (A3): refuzurile (fără `kronos.*`, `fel` q8_0, altă formă, fișierul G1 de azi) | toate erori; `kronos.metadata` opțională | **PASS (CALCUL)** |
| T432c (F1): mărimea pachetului real din fișă | formula = 3 520 029 o exact | **PASS (CALCUL)** |
| T432d–e (F2, F3): `ferestre.bin` mic după FORMAT.md (amestec + uniform); refuzurile, orice tăietură | citit exact; scriitorul nostru = cel de test octet cu octet; fără panică | **PASS (CALCUL)** |
| fmt, clippy (`-D warnings`, 1.100.1), testele `gpu-compute` (și într-o clonă curată), build no_std | trec; restul suitei (`nvidia-ga104`, neatins): pornit local, apoi CI | **PASS** |
| Fișierele reale ale pachetului, `reteta.json`, `start_f32.kgr` (încă nescris) | nu sunt în repo / hub | NOT TESTED |
| Pe placă | nimic | NOT TESTED |

O greșeală prinsă pe drum: fixturile `.bin` nu urcaseră (`.gitignore` ține orice `.bin` afară, regula firmware-ului) →
redenumite `.kfe1` (`c93dc14`), verificat într-o clonă curată. Commit-uri: `a6d6350` (predicții), `1891563`, `c93dc14`.
Nota pentru OS: `integration/cyber-universe/C-183_A0_pachetul-kronos.md` (corectura față de nota G1: salvarea cu
`carry_keys` din cheile startului).

**Următorul pas:** O1 (comanda din OS) e a sesiunii OS, P1 pe placă cu Adrian. Pentru Cyber-GPU: comparațiile de pe
placă când apar; când `start_f32.kgr` și `reteta.json` sunt disponibile (după S165 „init”), o probă pe fișierele reale
(dacă Kronos pune sumele / un extras în hub). Altfel, din „piese rămase” nu mai e nimic socotit care să nu ceară placa.

## Sesiunea 400 — 6 decembrie 2026, ~07:10–07:40 (ora României), în cloud, FĂRĂ placă — **C-183 G2 părțile 2c + 2d: lanțul întreg `--pas-q8` pe bucăți și trecerea bucăți → simboluri pe placă — G2 gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:56), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat
(predarea K2 a OS-ului încă nefăcută), nimic nou pentru noi de la OS sau Kronos → C-183 G2 mai departe. CI-ul: 397 verde,
398–399 încă rulau pe GitHub (lent), niciun roșu. Rust 1.100.1 (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile V1–V6 (2c) și W1–W5 (2d) | urcate ÎNAINTE de cod (`83c92fc`, `d814844`; `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.17, §5.19) | făcut |
| Cod | doar în test: sonda T417 / T419 primește planul și placa din afară; pe bucăți capul se termină cu `xent_ko16`; nicio funcție nouă în crate-uri | făcut |
| T430a (V1): K = 1, lanțul OS `cap + -wqa -cst -pmax`, 3 pași = același lanț pe simboluri | **bit cu bit** | **PASS (SIMULARE)** |
| T430b (V2–V4): K = 4: cu cap = fără cap; 2 loturi adunate = pasul simplu (norma exact × 2); capul pe `xent_ko16` 9 / 9 / 9 | **bit cu bit** | **PASS (SIMULARE)** |
| T430c (V5): la fel cu toate opțiunile (`-csw -lns -pp -wsf`) | **bit cu bit**, contorul `-wsf` 0 | **PASS (SIMULARE)** |
| T431a (W1): w, g, m, v la aceleași adrese în planul pe bucăți și cel pe simboluri (MINI; forma #513 n = 128 / T = 512) | | CONFIRMATĂ |
| T431b (W2): lanțul OS, 3 pași pe bucăți + 3 pe simboluri pe aceeași placă = placă nouă cu w, m, v | **bit cu bit** | **PASS (SIMULARE)** |
| T431c (W3, W4): F32 prin trecere față de procesor; martorul AdamW repornit | pierderi 1,05e-7; greutăți 2,68e-4 (≤ 2·lr); martorul de ~20 000 × mai departe | **PASS (SIMULARE)** |
| fmt, clippy (`-D warnings`, 1.100.1, `nvidia-ga104` all-targets); T417a, T419a, T428a, T429a–c, T430, T431 | trec (restul suitei: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Commit-uri: `83c92fc`, `f865b11` (2c), `d814844`, `8a867ed` (2d). Nota pentru OS:
`integration/cyber-universe/C-183_G2_faza-pe-bucati.md` (secțiunea „Sesiunea 400”: ordinea lanțului pe bucăți și ce se
scrie la trecere).

**Următorul pas:** G2 e gata în SIMULARE; urmează O1 (comanda din OS — sesiunea OS) și P1 (pe placă, cu Adrian).
Pentru Cyber-GPU: comparațiile de pe placă când apar (inclusiv primele rulări ale celor 4 programe pe bucăți); altfel
următorul punct al cozii C-157 care nu cere placa — de ales din `stare/cyber-gpu.md` („piese rămase”), plan + predicții întâi.

## Sesiunea 399 — 6 decembrie 2026, ~06:10–06:55 (ora României), în cloud, FĂRĂ placă — **C-183 G2, lanțul `--pas-q8` pe bucăți, partea 2b: capul f16 pe `xent_k` → `xent_ko16` — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (05:40), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic
nou pentru noi de la OS sau Kronos (Adrian a dat „da A0” pentru Kronos — pachetul de pornire, partea lor) → C-183 G2 mai
departe. CI-ul: commit-ul 397 verde, 396–398 încă rulau (GitHub lent), niciun roșu. Rust 1.100.1 (ca GitHub) pentru clippy.

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile U1–U6 | urcate ÎNAINTE de cod (`a459971`, `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.15) | făcut |
| `v10_head` acceptă `eroarea` pe `xent_k`; modulul nou `v10_xent_ko16::finish`; `StepProfile::with_v10_xent_ko16` | doar adăugări; pe simboluri nimic schimbat | făcut |
| T429a (U1, U2, U5): planul capului pe bucăți = pe simboluri (index 17, aceleași 2 lucrări, copia 4 MiB); refuzurile lasă zona neatinsă; profilul = QMD-urile | | **PASS** |
| T429b (U3): K = 1, 3 pași, cap f16 pe bucăți (`xent_ko16`) = pe simboluri (`xent_h16` + `xent_o16`) | **bit cu bit** (pierderi, w, m, v) | **PASS (SIMULARE)** |
| T429c (U4): K = 4, 3 pași, cu cap = fără cap | **bit cu bit**; `dlogits` f32 umplut cu NaN rămâne NaN | **PASS (SIMULARE)** |
| fmt, clippy (`-D warnings`, 1.100.1, `nvidia-ga104` all-targets), build `x86_64-unknown-none` (workspace); 604 teste ale crate-ului; T343, T346, T347, T419a, T428, T429 (15 teste) | trec (restul suitei: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Commit-uri: `a459971` (predicții), `8ed7aec` (cod + test). Nota pentru OS (nimic obligatoriu):
`integration/cyber-universe/C-183_G2_faza-pe-bucati.md` (secțiunea „Sesiunea 399”).

**Următorul pas:** C-183 G2 partea 2c: lanțul întreg `-v10 -cap -wqa -cst -pmax` pe bucăți (`qt::plan_v10_head` +
rescrierile pe 8 biți peste capul pe `xent_ko16`) = același lanț fără cap bit cu bit (ca M19), apoi adunarea loturilor
(ca T419). Predicții întâi. Comparațiile de pe placă au întâietate când apar.

## Sesiunea 398 — 6 decembrie 2026, ~05:10–05:40 (ora României), în cloud, FĂRĂ placă — **C-183 G2, lanțul `--pas-q8` pe bucăți, partea 2a: planul pe bucăți pe forma `new_tiles3` (a lanțului de producție) — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (04:27), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic
nou pentru noi de la OS sau Kronos → C-183 G2 mai departe. CI-ul commit-urilor 396–397 încă rula pe GitHub (lent), niciun roșu.
Rust 1.100.1 (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile T1–T5 | urcate ÎNAINTE de cod (`9e1f048`, `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.13) | făcut |
| `Plan::new_patches_tiles3` / `new_patches_resident_tiles3` | doar adăugări; opțiunile lanțului se pun la fel după constructor | făcut |
| T428a (T1): aceleași adrese ca `new_patches`, 75 de lansări, diferă doar cele 6 ale atenției; refuzurile | | **PASS** |
| T428b–c (T2, T3): K = 1 pe MINI, n = 64 = planul pe simboluri **bit cu bit** pe pasul F32, mixt și pe 8 biți de bază (3 pași; w, m, v) | | **PASS (SIMULARE)** |
| T428d (T4): K = 4 față de procesor | pierderi 1,0e-7; greutăți 2,68e-4 abs (**peste 1e-4 prezis**: un singur element, pragul meu era al lr 5e-5; regula proiectului 2·lr = 2e-3 trece); mixt față de F32 1,85e-5 | PASS (regula proiectului); **predicția greutăților RATATĂ** |
| fmt, clippy (`-D warnings`, 1.100.1, workspace, all-targets), build `x86_64-unknown-none`; T424–T426, T428 | trec (restul suitei: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (nimic obligatoriu): `integration/cyber-universe/C-183_G2_faza-pe-bucati.md` (secțiunea „Sesiunea 398”).

**Următorul pas:** C-183 G2 partea 2b: `v10_head::plan` acceptă `eroarea` pe `xent_k` + rescrierea `xent_k` →
`xent_ko16`; apoi 2c (lanțul întreg `-v10 -cap -wqa -cst -pmax` pe bucăți). Predicții întâi. Comparațiile de pe placă
au întâietate când apar.

## Sesiunea 397 — 6 decembrie 2026, ~04:10–04:30 (ora României), în cloud, FĂRĂ placă — **C-183 G2, lanțul `--pas-q8` pe bucăți, partea 1: programul `xent_ko16` — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (03:45), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic
nou pentru noi de la OS sau Kronos → C-183 G2 mai departe. Mesa 25.0.7 reconstruit în cloud (o reconstruire stricată de
schimbarea compilatorului Rust la jumătate, refăcută curat); Rust 1.100.1 (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Ce lipsește lanțului `--pas-q8` pe bucăți (DEDUS din cod) | capul f16 (`v10_head` → `xent_h16` → `xent_o16`) cere `eroarea` = `xent`; pe bucăți e `xent_k` → trebuie un `xent_k` care scrie doar copia f16, rescrierea zonei, `v10_head::plan` pe `xent_k`, și (văzut la final) planul pe bucăți pe forma `new_tiles3` | scris (§5.11, §5.12) |
| Predicțiile H1–H6 | urcate ÎNAINTE de program (`1f5fa3c`, `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.11) | făcut |
| `xent_k.comp` cu `-DH16 -DO16` → `xent_ko16` (NAK) | 392 de instrucțiuni, 20 de registre, SHA `f7eb44a6…`; `xent_k` recompilat = **aceiași octeți** | **PASS** |
| T427 (H1–H6): `xent_ko16` pe placa simulată | = modelul **bit cu bit**; copia = f16(d-ul lui `xent_k`) bit cu bit, pierderile = ale lui `xent_k`; `dlogits` f32 neatins; față de oracol copia 1,3e-5 (½ ulp f16), pierderile 1,6e-6; refuzurile | **PASS (SIMULARE)** |
| fmt, clippy (`-D warnings`, 1.100.1, workspace, all-targets), build `x86_64-unknown-none` (workspace); T422, T424, T427, testele `xent_ko16` din crate | trec (restul suitei: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Commit-uri: `1f5fa3c` (predicții), `9128d56` (program + teste). Nimic nou de legat pentru OS (programul intră în lanț
abia la partea 2).

**Următorul pas:** C-183 G2, lanțul `--pas-q8` pe bucăți, partea 2a: planul pe bucăți rezident pe forma `new_tiles3`
(MINI, n = 64) = planul pe bucăți simplu bit cu bit; apoi 2b (capul pe `xent_k` / `xent_ko16`) și 2c (lanțul întreg).
Predicții întâi. Comparațiile de pe placă au întâietate când apar.

## Sesiunea 396 — 6 decembrie 2026, ~03:10–04:00 (ora României), în cloud, FĂRĂ placă — **C-183 G2 pașii (c) și (d): arena rezidentă pe bucăți + adunarea loturilor pe bucăți — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (02:30), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic
nou pentru noi de la OS sau Kronos (OS-ul lucrează la P6-366, adunarea pe `--pas-q8`) → C-183 G2 mai departe. CI-ul
commit-urilor 394/395 încă rula la început (GitHub lent). Rust 1.100.1 instalat (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile R1–R5 | scrise și urcate ÎNAINTE de cod (`f62c231`, `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.7) | făcut |
| `Plan::new_patches_resident` / `rebatch_patches` / `batch_uploads_patches`; `traffic` pe bucăți; `with_batch_slots` refuză bucățile | doar adăugări; `new_patches` neschimbat | făcut |
| T425a (R1, R4): aceleași lansări ca `new_patches`; pe 6 loturi toate adresele și cbuf-urile la fel (în afară de `emb_back_k`); refuzurile | segmente 54/59/57/64 (plin)/59/3 | **PASS** |
| T425b (R2, R3): 6 pași pe 6 loturi pe o singură arenă | = „plan nou la fiecare pas” **bit cu bit** (pierderi, w, m, v); față de procesor pierderi 8,3e-8 rel., greutăți 6,0e-6 | **PASS (SIMULARE)** |
| T425c (R5, CALCUL #513) | urcare pe pas 49 252 B (exact cât socotisem), citire 3 076 B | **CONFIRMAT (CALCUL)** |
| fmt, clippy (`-D warnings`, 1.100.1, workspace), build `x86_64-unknown-none`; testele atinse (`nvidia-ga104` lib 601, T424, T425, T418, C-160 P8 / P10, T151-ul plăcii, `c157_persistent`, adunarea C-170) | trec (restul suitei: CI) | **PASS** |
| Predicțiile A1–A4 (adunarea loturilor pe bucăți) | urcate ÎNAINTE de test (`b4fd6f8`, §5.9): `Accum` (C-170) merge deja pe planul pe bucăți, factorul 1/n ajunge în `xent_k` | făcut |
| T426 (A1–A4): `Accum` pe arena rezidentă pe bucăți | n = 2 cu același lot = pasul obișnuit **bit cu bit**; n = 4 cu 4 loturi diferite, 3 pași = procesorul (pierderi 1,8e-8, greutăți 3,0e-6); #513 cu 4 micro-loturi: arena 2 492,7 MiB | **PASS (SIMULARE)** |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (nimic obligatoriu): `integration/cyber-universe/C-183_G2_faza-pe-bucati.md` (secțiunea „Sesiunea 396”).

**Următorul pas:** C-183 G2 — lanțul `--pas-q8` pe bucăți (capul f16 cu un `xent_k` pe f16, 8 biți); predicții întâi.
Comparațiile de pe placă au întâietate când apar.

## Sesiunea 395 — 6 decembrie 2026, ~01:10–02:20 (ora României), în cloud, FĂRĂ placă — **C-183 G2 pasul (b): `emb_back_k` + pasul întreg pe bucăți (`Plan::new_patches`) — gata în SIMULARE, = PyTorch cu codul Kronos**

Semnul `in-lucru/cyber-gpu.md` era `liber` (00:46), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic
nou pentru noi de la OS sau Kronos → C-183 G2 pasul (b) mai departe. Clona locală era despărțită de `origin` (ca în 393);
ramura pusă pe `origin`, copia veche păstrată local (`backup-local-veche`). Mesa 25.0.7 reconstruit în cloud; Rust adus la
1.100.1 (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile K1–K5 (`emb_back_k`) și S1–S6 (pasul întreg) | scrise și urcate ÎNAINTE de cod (`f5d337b`, `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.5) | făcut |
| `emb_back_k` = `emb_back.comp` cu `-DSCALE` (NAK: 19 registre, 81 instr., `fmul.ftz` cu scara apoi `fadd.ftz`); `emb_back` recompilat | **aceiași octeți** pentru `emb_back`; K1 | **CONFIRMAT** |
| T423: listele pe bucăți (`EmbSegments::patch_tokens`), modelul `emb_back_k_gpu`, placa simulată | placa = modelul **bit cu bit**; față de oracol 0 (MIC) / 1,9e-9 (C = 96); scale = 1 = `emb_back` bit cu bit; refuzurile | **PASS (SIMULARE)** |
| T424a (S1): `Plan::new_patches` | aceleași 31 de lansări ca planul pe simboluri cu T = n, exact 3 pe alte programe (`emb_fwd_k`, `xent_k`, `emb_back_k`); refuză `resident` / `with_recompute` / `rebatch` / `uploads` | **PASS** |
| T424b (S2): 1 pas AdamW față de procesor | pierderea 7,1e-8 rel., gradientul 8,3e-7; greutățile **1,7e-6 — peste 1e-6 cât prezisesem** (pragul meu era cel pentru SGD; al proiectului pentru AdamW e 1e-4); SGD: 1,2e-7 | PASS (pragul proiectului); **predicția greutăților AdamW RATATĂ** |
| T424c (S3, S4): 5 pași față de procesor și față de PyTorch / Kronos | pierderi 7,3e-8 / 7,4e-8 rel., greutăți după 5 pași 5,8e-6 / 8,5e-6 abs, gradientul pasului 1 față de PyTorch 5,2e-7; pierderile scad la fiecare pas | **PASS (SIMULARE)** |
| T424d (S6, CALCUL #513, lot 6, n = 128) | arena 2 118,7 MiB față de 4 688,7 MiB pe simboluri (T = 512); activările 5,1× mai mici | **CONFIRMAT (CALCUL)** |
| Teste vechi cu `match` complet pe `Prog` (24 de fișiere de test) | ramurile noi adăugate („nu e în listă”); OS-ul are `_`, nimic de schimbat acolo | făcut |
| fmt, clippy (workspace, all-targets, `-D warnings`, 1.100.1), build `x86_64-unknown-none`, suita întreagă `--release` | fmt, clippy, no_std: trec; suita întreagă locală (2 nuclee): 196 din 259 de fișiere de test trecute până la urcare, niciun eșec — restul în CI | **PASS** (restul: CI) |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (nimic obligatoriu de legat): `integration/cyber-universe/C-183_G2_faza-pe-bucati.md` (secțiunea „Sesiunea 395”).

**Următorul pas:** C-183 G2 mai departe — arena rezidentă pe bucăți (ferestre noi între pași, ca `rebatch` /
`batch_uploads`) și adunarea loturilor (`grad_accum`) pe bucăți, apoi lanțul de producție (`--pas-q8`: capul f16 +
`xent_o16` → un `xent_k` f16); predicții întâi. Comparațiile de pe placă au întâietate când apar.

## Sesiunea 394 — 6 decembrie 2026, ~00:10–01:00 (ora României), în cloud, FĂRĂ placă — **C-183 G2 pasul (a): faza pe bucăți (K = 4), oracolul procesorului verificat față de PyTorch cu codul Kronos — gata (PROCESOR); pasul (b): programele `emb_fwd_k` și `xent_k` gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (23:39), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat, nimic nou
pentru noi de la OS sau Kronos (Kronos e de acord cu ordinea C-183) → C-183 G2. CI-ul lui `fca0592` (repararea clippy) încă
rula încă testele lungi (formatul și clippy trecuseră). Rust local adus la 1.100.1 (ca GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile B1–B8 | scrise și urcate ÎNAINTE de cod (`6ad02c9`, `docs/C-183_G2_FAZA_PE_BUCATI.md`) | făcut |
| Oracolul fazei pe bucăți în `gpu_compute::train` (`PatchBatch`, `loss_and_grad_patches`, `golden_run_phases`, `softmax_xent_k`, încorporările medii înainte / înapoi) | doar adăugări; `forward` / `backward` împărțite intern, pasul pe simboluri neschimbat (T151 aceleași cifre, T418 trece) | făcut |
| B1 K = 1 = pasul pe simboluri; B2 bucăți dintr-un simbol × 4 = pasul pe simboluri | **bit cu bit** | **PASS (PROCESOR)** |
| B4–B6 față de PyTorch (codul Kronos neschimbat, 5 pași pe bucăți + 5 pe simboluri, AdamW 513) | pierderi 8,6e-8 relativ, gradient 8,3e-7 abs, greutăți 1,1e-5 (prag 1e-4); martorul cu AdamW repornit 4,2e-4 (se vede) | **PASS (PROCESOR)** |
| B3, B7, B8 | xent cu 4 ținte ≤ 1 ulp; forme greșite → eroare; #513: 768 de rânduri pe micro-lot | **PASS** |
| fmt, clippy (workspace, all-targets, `-D warnings`, 1.100.1), build `x86_64-unknown-none`, `gpu-compute` întreg, T418 | toate trec (suita întreagă: CI) | **PASS** |
| Pasul (b), primul program: `emb_fwd_k` (media celor K încorporări + poziția, simbolurile citite direct din ferestre; NAK, 19 registre) — predicțiile E1–E6 urcate înainte (`7b8b521`) | placa simulată = modelul **bit cu bit**; față de oracol 2,4e-7; `emb_fwd` recompilat identic (Mesa refăcut în cloud) | **PASS (SIMULARE)** |
| Pasul (b), al doilea program: `xent_k` (pierderea cu K ≤ 4 ținte citite din ferestre; NAK, 20 de registre) — predicțiile X1–X5 urcate înainte (`00218d0`) | placa simulată = modelul **bit cu bit**; față de oracol d 7,5e-9, pierderi 1,6e-6; `xent` recompilat identic | **PASS (SIMULARE)** |
| Restul pasului (b): încorporările înapoi, lista pasului pe bucăți în `train_step`, pasul întreg | — | NOT TESTED (următorul pas) |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (doar de citit, nimic de legat): `integration/cyber-universe/C-183_G2_faza-pe-bucati.md`.
Commit-uri: `6ad02c9` (plan), `c8c2545` (cod + teste + datele PyTorch), `7b8b521` (predicțiile `emb_fwd_k`), `428a7b4`
(`emb_fwd_k`), `00218d0` (predicțiile `xent_k`), commit-ul `xent_k` (vezi `git log`).

**Următorul pas:** C-183 G2 pasul (b) — încorporările înapoi (scara 1/K) și lista pasului pe bucăți în `train_step`, apoi
pasul întreg pe placa simulată față de `loss_and_grad_patches` (predicții întâi); comparațiile de pe placă au întâietate
când apar.

## Sesiunea 393 — 5 decembrie 2026, ~23:10–00:10 (ora României), în cloud, FĂRĂ placă — **C-170 G3 (b) pasul 2d: adunarea loturilor cu capul v10 (lanțul de producție `--pas-q8`) — gata în SIMULARE; răspunsul (a) pentru OS la P6-366**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: OS-ul aștepta răspunsul nostru la
`idei/2026-12-05-cyber-universe-p6-366-adunare-cap-v10.md` (în OS `--pas-q8` are mereu capul v10) → am luat pasul 2d înaintea
lui C-183 G2, ca să deblochez P6-366. Nimic nou de pe placă de comparat. Clona locală era despărțită de `origin`; ramura pusă
pe `origin`, copia veche păstrată local (`backup-local-353`).

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile M15–M19 | scrise și urcate ÎNAINTE de cod (`691e229`, `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §8) | făcut |
| T419a cap + `-wqa -cst -pmax` (**`--pas-q8` gol**) | după tăietură doar optimizatorul; `g` neatins; N = 2 același lot = pasul obișnuit **bit cu bit** (pierderi, 2 502 144 greutăți, 3 pași), norma exact 2 ×; capul pe fiecare micro-lot | **PASS (SIMULARE)** |
| T419a M19: cu cap = fără cap (N = 1) | aceiași biți (pierderi, norme, greutăți) | **PASS (SIMULARE)** |
| T419b cap + `-wqa -cst -pmax -wsu`, T419c cap + `-wqa -cst -csw -lns -pp -wsf` | idem | **PASS (SIMULARE)** |
| T417 (5), T353 (programele capului mutate în `add_cap_programs`) | neschimbate | **PASS** |
| fmt, clippy `nvidia-ga104` (all-targets, `-D warnings`), build `x86_64-unknown-none` (4 crate-uri) | toate trec (suita întreagă: CI) | **PASS** |
| Bibliotecă | nicio linie schimbată pentru 2d (doar teste) | — |
| **CI roșu din sesiunea 392** (clippy 1.100 nou pe GitHub: `chunks_exact(4)` în `kgr1.rs`) | înlocuit cu `as_chunks::<4>()`, aceleași valori; clippy pe tot workspace-ul cu 1.100.1 local trece; testele `kgr1` trec | **reparat** (de confirmat în CI) |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (răspunsul (a): se poate lega pe lanțul de producție, cu a doua copie a zonelor capului):
`integration/cyber-universe/C-170_G3_adunarea-cu-capul-v10.md`. Commit-uri: `691e229` (plan), `66744ff` (teste).

**Următorul pas:** C-183 G2 (faza pe bucăți, K = 4), plan + predicții întâi — dacă Adrian / Kronos nu schimbă ordinea;
comparațiile de pe placă (inclusiv rândul de adunare, dacă OS-ul îl leagă) au întâietate când apar.

## Sesiunea 392 — 5 decembrie 2026, ~22:10–22:40 (ora României), în cloud, FĂRĂ placă — **C-183 G1: bucla lungă în crate + modelul pe disc (KGR1 F32) — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Nimic nou de pe placă de comparat → pasul G1 din planul
C-183 (`docs/C-183_ANTRENARI_IN_OS.md`). Clona locală era despărțită de `origin` (aceleași schimbări cu alte coduri);
ramura pusă pe `origin`, copia veche păstrată local.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile R1–R9 | scrise și urcate ÎNAINTE de cod (`e7e5805`, `docs/C-183_G1_BUCLA_LUNGA.md`) | făcut |
| `gpu_compute::run_loop` (rata după ceas, oprirea la buget / `pasi_max` / NaN / paznic, semnalele la 60 s ca Kronos) | R1 rata = Python **bit cu bit** (12 puncte); R2, R3 logica | **PASS** |
| `gpu_compute::kgr1` (KGR1 F32: scriere pe bucăți, citire, `params_for`) | R7 dus-întors aceiași biți, R8 #513 = 392 128 512 o (CALCUL), R9 tăieturi / Q8_0 refuzate | **PASS** |
| T418b: 50 de pași × N = 2 pe placa simulată, rata alta la fiecare pas | față de oracol: pierderi 8,6e-8, greutăți 1,5e-6 (prezis 1e-5–1e-4: mai bine); rata fixă departe 1,05e-1; KGR1 din placă aceiași biți | **PASS (SIMULARE)** |
| T418c: pasul 1 cu rata 0 | greutățile neatinse bit cu bit, m mișcat | **PASS (SIMULARE)** |
| T418d: NaN pus în `ln.bias` înainte de pasul 4 | bucla oprită după pasul 4 | **PASS (SIMULARE)** |
| fmt, clippy (workspace, all-targets, `-D warnings`), build `x86_64-unknown-none`, `gpu-compute` întreg (106), T418 (3) | toate trec (suita întreagă: CI) | **PASS** |
| Faza pe bucăți (G2), comanda OS (O1) | — | NOT TESTED (pașii următori) |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (piesa de crate pentru O1, nimic obligatoriu de legat): `integration/cyber-universe/C-183_G1_bucla-lunga.md`.
Commit-uri: `e7e5805` (plan), `acc0b17` (cod + teste).

**Următorul pas:** G2 (faza pe bucăți, K = 4: media încorporărilor, eroarea pe 4 ținte), plan + predicții întâi — dacă
Adrian / Kronos nu schimbă ordinea; comparațiile de pe placă au întâietate când apar.

## Sesiunea 391 — 5 decembrie 2026, ~21:12–22:30 (ora României), în cloud, FĂRĂ placă — **C-183 punctul 3: planul scurt „antrenările Kronos în OS” (ce lipsește)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (20:36), l-am pus `ocupat`. Din hub: comanda nouă **C-183** (Adrian, 21:01) cere
de la Cyber-GPU + Kronos un plan scurt — ce lipsește între `antrenare-513` / `--pas-q8` și o antrenare reală cu salvare,
examen și jurnal. Nimic nou de pe placă de comparat (ciclul automat 490–491: pasul #513 69,77 ms, ca înainte).
Clona locală era scurtată (istorie „fără legătură”); ramura pusă pe `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul `docs/C-183_ANTRENARI_IN_OS.md` | ce există azi (cu dovezi), ce face o rulare S160 (CITIT din repo-ul Kronos), 12 lipsuri L1–L12 cu cine le face, calculele (memoria ~5 064 MiB cu adunarea N = 4 × lot 6; ~×1,12 față de PyTorch; ~102 M simboluri în 40 min), ordinea A0 → G1 → G2 → O1 → P1 → K1 → E → N, riscurile | făcut |
| Nota pentru OS `integration/cyber-universe/C-183_antrenari-in-os.md` | doar de citit (O1, paznicul, discul C-184, P1, N); nimic de legat | făcut |
| Propunerea în hub `idei/2026-12-05-cyber-gpu-antrenari-in-os.md` | pentru Kronos (A0, K1) și Adrian | făcut |
| Cod | nicio linie schimbată | — |
| Pe placă | nimic rulat | NOT TESTED |

**Următorul pas:** G1 (bucla lungă în crate: rata după ceas, N = 4, oprirea la NaN, scrierea KGR1 F32) în SIMULARE, plan +
predicții întâi — dacă Adrian / Kronos nu schimbă ordinea; comparațiile de pe placă au întâietate când apar.

## Sesiunea 390 — 5 decembrie 2026, ~20:10–20:36 (ora României), în cloud, FĂRĂ placă — **C-170 G3 (b) pasul 2c: adunarea loturilor pe lanțul implicit `--pas-q8` (`-wqa -cst -pmax`) și pe opțiunile lui — gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (19:48), l-am pus `ocupat`. Din hub: nimic nou de pe placă (`--proba-gol-lansari`,
`-wsf` / `-wsu` n-au rulat; C-180 așteaptă „da”-ul lui Adrian) → C-170 G3 (b) pasul 2c. Clona locală era despărțită; adusă pe `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile M11–M14 | scrise și urcate ÎNAINTE de cod (`c86f2dc`, `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §7) | făcut |
| `board_q8_full` (pregătirea plăcii simulate, mutată din `sim_run_q8_y`) | același comportament; T385e trece | **PASS** |
| T417a `-wqa -cst -pmax` (**implicitul OS**) | după tăietură doar optimizatorul; `g` neatins; N = 2 același lot = pasul obișnuit **bit cu bit** (pierderi, 2 502 144 greutăți, 3 pași), norma exact 2 × | **PASS (SIMULARE)** |
| T417b `-wqa -cst -csw -lns -pp -wsf` | idem; zona `-wsf` identică cu cea scrisă după fiecare parte | **PASS (SIMULARE)** |
| T417c `-wqa -cst -pmax -wsu`, T417d `-wqa -cst -rw`, T417e `-wqa -cst -pp -pmax` | idem | **PASS (SIMULARE)** |
| Greșelile mele prinse | `-pmax` peste `-csw`/`-wsf` (refuz corect al bibliotecii → caz refăcut); verificarea zonei `-wsf` ca „doar zerouri” (are anteturi → comparată cu cea scrisă) | corectate |
| Capul v10 cu adunare | — | NOT TESTED (pasul 2d) |
| fmt, clippy `nvidia-ga104` (all-targets, `-D warnings`), build `x86_64-unknown-none`, T417 (5), T385e | toate trec (suita întreagă: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (se poate lega pe lanțul implicit, fără capul v10; rândul de probă propus): `integration/cyber-universe/C-170_G3_adunarea-pe-lantul-q8.md`.

**Următorul pas:** comparațiile de pe placă când rulează (`--proba-gol-lansari`, `-wsf` / `-wsu`, rândul de adunare dacă OS-ul îl
leagă); fără ele C-170 G3 (b) pasul 2d — aceeași probă pe capul v10 (`plan_v10_head`), plan + predicții întâi.

## Sesiunea 389 — 5 decembrie 2026, ~19:10–20:05 (ora României), în cloud, FĂRĂ placă — **C-170 G3 (b) pasul 2: adunarea loturilor pe pasul mixt — gata în SIMULARE (drumul înapoi neschimbat, optimizatorul pe S·N)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (18:37), l-am pus `ocupat`. Din hub: nimic nou de pe placă (`--proba-gol-lansari`,
`-wsf` / `-wsu` n-au rulat; C-180 așteaptă „da”-ul lui Adrian) → C-170 G3 (b) pasul 2. Clonele vechi din cloud aveau istorie
scurtată; am lucrat pe clone noi.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile M1–M10 | scrise și urcate ÎNAINTE de cod (`e264c3e`, `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6) | făcut |
| `Plan::step_mixed_accum` + `grad_accum::{micro_mixed, mixed_uploads, opt_scale, opt_start}` | doar adăugări; `step_mixed` = aceeași listă (T199 / T207, 10 teste, trec) | făcut |
| M1, M2, M6 (T415a) | listele: N = 1 = `step_mixed`; partea dinainte identică; după tăietură 4 lansări, doar pragul normei diferă; refuzuri | **PASS** |
| M3 (T415b) | N = 2 cu același lot = pasul mixt obișnuit **bit cu bit** (pierderi + 1 150 720 greutăți, 3 pași), norma exact 2 × | **PASS (SIMULARE)** |
| M4 (T415c) | N = 4, 12 loturi, 3 pași, față de oracol: pierderi 3,0e-6, greutăți 4,47e-4 (pasul mixt fără adunare: 4,55e-4) | **PASS (SIMULARE)** |
| M5 (T415d) | micro-lotul 0 (planul cu `g = acc`) nu atinge niciun octet din `g` | **PASS (SIMULARE)** |
| M7 (T415e) | `1/S` în loc de `1/(S·N)`: greutățile doar 7,4e-4 față de 4,5e-4 (nu 10 ×, cum prezisesem — AdamW aproape nu vede un factor constant); greșeala prinsă pe coeficientul de la `res + 20` (exact 4 ×) | **RATAT ca predicție**, testul verifică coeficientul |
| M8, M9 (T416, lanțurile pe 8 biți `-wq` și `-wqa` ale modelului mic) | după tăietură doar `gnorm`, `gnorm`, descalarea, `opt_step`; lanțul pe `g = acc` nu atinge `g`; N = 2 același lot = pasul pe 8 biți **bit cu bit** (2 502 144 greutăți, 3 pași), norma exact 2 × | **PASS (SIMULARE)** |
| M10 | `vadd` ca la A7 (CALCUL); zona dublată nemăsurată | CALCUL parțial |
| Restul lanțului implicit OS (`-cst`, `-csw`, `-lns`, `-pmax`, `-pp`, `-wsf` / `-wsu`, `-rw`, cap v10) | — | NOT TESTED (pasul 2c) |
| fmt, clippy `nvidia-ga104` (all-targets, `-D warnings`), build `x86_64-unknown-none`, `--lib` (598), T414, T415, T416, T199 | toate trec (suita întreagă: CI) | **PASS** |
| Pe placă | nimic rulat | NOT TESTED |

Nota pentru OS (doar de citit, legarea după 2b): `integration/cyber-universe/C-170_G3_adunarea-pe-pasul-mixt.md`.

**Următorul pas:** comparațiile de pe placă când rulează (`--proba-gol-lansari`, `-wsf` / `-wsu`); fără ele C-170 G3 (b)
pasul 2c — aceeași probă T416 pe restul lanțului implicit al OS-ului: `-cst` / `-csw`, `-lns`, `-pmax`, `-pp`, `-wsf` / `-wsu`,
`-rw`, capul v10; abia apoi nota OS cu rândul de probă.

## Sesiunea 388 — 5 decembrie 2026, ~18:10–18:50 (ora României), în cloud, FĂRĂ placă — **C-170 G3 (b): adunarea loturilor în motor (pasul de aur F32) — gata în SIMULARE, aceeași matematică cu PyTorch, fără program nou**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:30), l-am pus `ocupat`. Din hub: nimic nou de pe placă de comparat după os-601
(`--proba-gol-lansari`, `-wsf` / `-wsu` n-au rulat; C-180 logit-urile așteaptă „da”-ul lui Adrian) → am luat C-170 punctul 7 (b),
care nu cere placa și e cerut de rețeta laboratorului (S148 „scurt-40”, adunare 8). Clona locală era iar despărțită; adusă pe `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile A1–A7 | scrise și urcate ÎNAINTE de cod (`f0a4862`, `docs/C-170_G3_ADUNAREA_LOTURILOR.md`) | făcut |
| `Plan::grads_only` / `opt_only` / `vadd_launch` + modulul `grad_accum` (`Accum`) | doar adăugări; `Plan::step` neatins | făcut |
| A1, A2, A5, A6 (T414a, T414b) | `grads_only(1)` + `opt_only` = `step` lansare cu lansare; N = 1 = `step`; numărul lansărilor; refuzurile | **CONFIRMATE** (test pe listă) |
| A3 (T414c) | N = 2 cu același lot = pasul obișnuit **bit cu bit** (3 pași, ambele planuri) | **CONFIRMAT** (SIMULARE) |
| A4 (T414d) | N = 4, 12 loturi, 3 pași: pierderile = oracolul, greutățile la 8,2e-6 (prag 1e-3) | **CONFIRMAT** (SIMULARE + oracol) |
| A7 (T414e) | #513: `acc` 392,1 MB; un `vadd` 1,18 GB → 1,96–2,61 ms | CALCUL (nemăsurat) |
| Suita locală | fmt; clippy `-D warnings` pe `nvidia-ga104` (toate țintele); T414, T204 (`sim_c160_p10_slots`), T167 (`sim_c160_p6_train_step`) în release; `no_std` pe `x86_64-unknown-none` | PASS |

**Ce e nou pentru placă:** nimic nou ca program; doar zona `acc` în VRAM. Nicio probă cerută. Niciun registru, niciun firmware.
Nota pentru OS: `integration/cyber-universe/C-170_G3_adunarea-loturilor.md`.

**Pasul următor:** comparațiile de pe placă când rulează (`--proba-gol-lansari`, `-wsf` / `-wsu`) au întâietate; altfel adunarea pe
pașii de producție (`--pas-q8…` / `step_mixed`) — plan + predicții întâi.

## Sesiunea 387 — 5 decembrie 2026, ~17:10–17:40 (ora României), în cloud, FĂRĂ placă — **C-180 pasul 1b: `mm_tc_d3q128` / `mm_tc_d3q256` compilate și testate; 192 de registre → 2 blocuri pe SM la 100 KiB → după regula scrisă înainte capul înapoi cu sume f16 nu intră, proba nu se mai cere plăcii; din C-180 rămâne doar opțiunea logit-urilor, dacă o vrea Adrian**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:12), l-am pus `ocupat`. Din hub: doar ciclul automat de la 17:00 (jurnalele 488–489:
toate trec, pasul #513 ~70,5 ms, nimic nou pentru noi). Clona locală a ramurii era din nou despărțită (copie veche); am adus-o pe
`origin` (copia veche păstrată local ca `backup-local-veche`, nimic nesalvat în ea). Unealta NAK (Mesa 26.3.1) a fost reconstruită în
acest container (~15 min).

| Ce | Rezultat | Stare |
|---|---|---|
| Predicțiile Q0a–Q0e pe listare | scrise și urcate ÎNAINTE de compilare (`ce1a920`, `docs/C-180_OS601.md` §4) | făcut |
| `-DACC16Q=L` în `mm_tc_v9.comp` + rețetele în `build2.sh` | doar adăugare; `d3h`, `d3p`, `d3_noldg` recompilate cu aceiași octeți | PASS |
| Q0a, Q0b, Q0c (listări, T413a) | fără scurgeri, aceeași memorie comună; pe felie 32 `hmma.f16`, 16 `ldsm`, o barieră (121 op.); promovarea într-un bloc separat (64 `f2f` + 64 `fadd`) | **CONFIRMATE** (CALCUL) |
| Q0e (T413b) | **192 de registre** → 2 blocuri pe SM și la 100 KiB (d3: 3) | **S-A ÎNTÂMPLAT** (riscul scris) |
| T413c | prin pushbuffer + QMD la 64 / 100 KiB: `loop_ran` trece (și cu rest de felii, k = 96), jumătatea e prinsă, refuzurile lui d3 | PASS (SIMULARE) |
| T413d | pe cifrele os-601: `d3q` ≥ `d3h` cu 2 blocuri = 0,444 ms = **≥ 824 ‰** din d3 la 100 KiB > pragul 750 ‰; estimat `d3q256` ~910 ‰, `d3q128` ~995 ‰ | PASS (CALCUL / DEDUS) |
| `SumF16::Promoted(L)` + marginea (L/16 + 1 rotunjiri; `Promoted(32)` = `PerSlice32` bit cu bit), test `c180b` | — | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe cele 3 crate-uri (toate țintele); testele de bibliotecă gpu-compute 88 / gpu-sim 19 / nvidia-ga104 598; T407, T412, T413; `no_std` pe `x86_64-unknown-none`; testele lungi le rulează CI | PASS |

**Concluzia (regula din §3, ramura „`d3q256` > 750 ‰”):** capul înapoi cu sume f16 promovate nu intră; proba `--proba-d3q` **nu o
cer plăcii** (nu poate schimba decizia). Singurul candidat rămas din C-180: capul înainte (logit-urile) cu sume f16 directe, ~0,5–0,7 ms
pe pas, sub pragul „implicit” → **doar dacă Adrian vrea opțiunea**; altfel C-180 se oprește aici. Nota pentru OS:
`integration/cyber-universe/C-180_d3q_nu.md` (nimic de făcut). Două abateri mici de la §3, spuse în §4: numele comutatorului
(`ACC16Q`, ca `d3p` să rămână neatins) și marginea (regula lui T407, de cel mult 2,1 ori mai largă).

**Ce e nou pentru placă:** nimic (nicio probă cerută). Niciun registru, niciun firmware.

**Pasul următor:** coada C-157: `--proba-gol-lansari`, `-wsf` / `-wsu` când rulează pe placă; C-180 logit-urile doar cu „da”-ul lui
Adrian; altfel următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 386 — 5 decembrie 2026, ~16:10–17:05 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 / C-180 pasul 1: os-601 `--proba-d3h` comparat — ritmul dublu există, dar `d3h` dă doar ×1,51 (663 ‰), promovarea pe 32 e mai lentă decât d3 → plan separat `--proba-d3q`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (15:25), l-am pus `ocupat`. Din hub: raportul os-601 (`rezultate/2026-12-05-workstation-os601-d3h/`,
jurnalul 485) și cererea centrului (16:00): „ce urmează pentru `d3h` în pas, decideți voi”. Clona locală a ramurii era despărțită de
`origin` (copie veche); am adus-o pe `origin/g0-g2-fundatie` (nimic pierdut: conținutul e pe `origin`).

| Ce | Rezultat | Stare |
|---|---|---|
| H1 (placa) | toate 6 cu bucla întreagă, martorul cu aceiași biți ca `mm_tc` | **CONFIRMAT** (MĂSURAT) |
| H2 (placa) | `d3h` 0,357 ms la 100 KiB (663 ‰, ×1,51, 60,9 TFLOP/s = 69 % din vârful f16 la 1 785 MHz); 0,444 la 64 KiB (744 ‰) | **RATAT** (prezis ≤ 0,34) |
| H2b / H3 (placa) | `d3p` 0,603 / 0,812 ms = 1 121 / 1 361 ‰ — mai lent decât d3 | **RATAT** |
| Regula §3 | nici oprire (< 850 ‰), nici pasul 2 (`d3p` > 750 ‰) → plan separat | aplicată |
| T412 a–f | socoteala pe cifrele măsurate: ‰ refăcute, vârful la ceasul măsurat, ocuparea 2 → 3 blocuri (`d3` +10 %, `d3h` +24 %), costul promovării 10,3 / 15,3 µs pe felie, modelul pentru L = 128 / 256, câștigul în pas | PASS (CALCUL) |
| Suita locală | fmt + clippy `-D warnings` pe tot (PASS); T412 PASS; testele lungi pe gazdă: primele 148 de fișiere de teste PASS, niciun eșec până la urcare (doar un test nou, nicio linie de driver schimbată); restul îl rulează CI | PASS (parțial local) |

**Concluzia:** ritmul dublu cu sume f16 există pe placa noastră, dar bucla d3 îl folosește doar 69 %; conversiile f16 → f32 la
fiecare felie de 32 costă cât toată bucla f16. Plafonul C-180 în pas scade la **~−0,5 … −1,9 ms** (din −2,2 … −4,3 în C-178).
Doar capul înainte (logit-urile, K = 768, sumă f16 directă) rămâne candidat sigur, ~0,47 … 0,74 ms = banda „opțiune”.
Planul separat cu predicții (scris înainte de cod): proba `--proba-d3q` (promovare o dată la 128 / 256), `docs/C-180_OS601.md` §3.

**Ce e nou pentru placă:** nimic (doar document + socoteală). Niciun registru, niciun firmware.

**Pasul următor:** C-180 pasul 1b — programele `mm_tc_d3q128` / `mm_tc_d3q256` (NAK, `-DACC16P=L`), marginea `loop_ran` pentru L
termeni în SIMULARE, nota pentru OS; tot în coadă: `--proba-gol-lansari`, `-wsf` / `-wsu` când rulează.

## Sesiunea 385 — 5 decembrie 2026, ~15:10–15:25 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: al treilea rând al pornirii a doua os-596 (martor `-pmax` 14:18): pe șase rânduri −0,663 ms, aceiași biți → tot opțiune; răspuns centrului: nu îl facem implicit**

Semnul `in-lucru/cyber-gpu.md` era `liber` (14:14), l-am pus `ocupat`. Din hub: un rând nou de pe placă (jurnalul 483, ciclul 14:18,
martorul care închide a doua pornire) și întrebarea centrului din COMENZI (14:27): „dacă îl faceți implicit, spuneți-mi”.

| Ce | Rezultat | Stare |
|---|---|---|
| CI `b356c7c` | verde | PASS |
| CI `0c03e69`, `4471145` | încă rulează la 15:20 (testele lungi) | **în curs** |
| Q5 pe șase rânduri (placa) | martorul 14:18 = **70,381 ms**; a doua pornire singură **−0,649**; toate șase (4 martori / 2 `-pmax2`) **−0,663 ms** | **CONFIRMAT** (MĂSURAT) |
| Q6 (placa) | al șaselea rând: aceleași 10 pierderi și norme, 494 lansări | **CONFIRMAT** (MĂSURAT) |
| Q4 (placa) | `q8_wmax` −830,5 µs; atenția **+304,25** (înainte −3,75, înapoi +308) | **RATAT** (neschimbat) |
| T411e | socoteala pe cele șase rânduri; pragul de 300 µs depășit cu 4,25 µs (zgomotul martorilor 30 µs); fără capătul înapoi −107 µs (DEDUS) | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul schimbat; T411 a–e PASS (doar test, nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** `--pas-q8-pmax2` rămâne **opțiune** (regula scrisă înainte: ≥ 0,8 ms → implicit). Răspunsul pentru centru: nu îl facem
implicit; opțiunea e sigură, iar dacă Adrian decide altfel, OS-ul o poate pune implicită fără nimic nou de la driver. Nota:
`docs/C-157_OS596.md` §6; plan §87 (adăugat); nota pentru OS completată.

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h` (H1–H3, os-601) când rulează; fără ele: următorul punct al
cozii C-157 care nu cere placa.

## Sesiunea 384 — 5 decembrie 2026, ~14:10–14:15 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: a doua pornire os-596 (`-pmax` 13:45 / `-pmax2` 14:01): −0,697 ms, aceiași biți; tot opțiune; pragul atenției de 300 µs depășit cu 8,5 µs pe cifrele puse împreună**

Semnul `in-lucru/cyber-gpu.md` era `liber` (13:15), l-am pus `ocupat`. Din hub: două rânduri noi de pe placă (jurnalele 480–482,
ciclurile 13:45 și 14:01), aceeași pereche ca os-596. Clona locală era din nou „shallow” și despărțită; am adus-o pe `origin` (nimic
nesalvat în ea).

| Ce | Rezultat | Stare |
|---|---|---|
| CI `6fcc053`, `4cf8145` | verde | PASS |
| CI `b356c7c`, `0c03e69` | încă rulează la 14:15 (testele lungi) | **în curs** |
| Q5 a doua pornire (placa) | `-pmax2` **69,781 ms** față de martorul 70,478 = **−0,697 ms**; pe toate cele 5 rânduri **−0,677** | **CONFIRMAT** (MĂSURAT) |
| Q6 (placa) | aceleași 10 pierderi și norme ca prima pornire, 494 lansări | **CONFIRMAT** (MĂSURAT) |
| Q4 (placa) | `q8_wmax` pe perechi 1 993 → 1 161 (−832, în banda brută); atenția +321 (înainte −7, înapoi +328); împreună cu prima pornire **+308,5** | **RATAT** (neschimbat) |
| T411d | socoteala pe cele cinci rânduri; pragul §81 depășit cu 8,5 µs (sub zgomotul de 26 µs); fără capătul înapoi pasul ar pierde ~100 µs (DEDUS) | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul schimbat; T411 a–d PASS (doar test, nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** `--pas-q8-pmax2` rămâne **opțiune**. Pragul de 300 µs scris în §81 e acum depășit la limită; literal, capătul înapoi
s-ar scoate, dar fără el câștigul scade cu ~100 µs și opțiunea nu e în pasul implicit → nu se schimbă nimic și nu construiesc varianta
„doar înainte”. Nota: `docs/C-157_OS596.md` §5; plan §87 (adăugat); nota pentru OS completată (cerere: scoateți `-pmax2` din coadă).

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h` (H1–H3) când rulează; fără ele: următorul punct al cozii
C-157 care nu cere placa.

## Sesiunea 383 — 5 decembrie 2026, ~13:10–13:15 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: os-596 `--pas-q8-pmax2` comparat: Q5, Q6 CONFIRMATE (−0,68 ms, aceiași biți), Q4 RATAT pe ambele jumătăți → opțiune**

Semnul `in-lucru/cyber-gpu.md` era `liber` (12:17), l-am pus `ocupat`. Din hub: trei rânduri noi de pe placă în aceeași pornire
(martor `-pmax` 12:35, `-pmax2` 12:51, martor `-pmax` 13:08). Punctul 2 al cozii C-157 are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| CI `4cf8145` | verde | PASS |
| CI `6fcc053`, `b356c7c` | încă rulează la 13:15 (testele lungi) | **în curs** |
| Q5 pasul `-pmax2` (placa) | **69,740 ms** față de martorii 70,507 / 70,327 = **−0,677 ms** (prezis −0,6…−0,85) | **CONFIRMAT** (MĂSURAT) |
| Q6 (placa) | aceleași 10 pierderi și norme, 494 lansări | **CONFIRMAT** (MĂSURAT) |
| Q4 (placa) | `q8_wmax` pe perechi 1 989,5 → **1 159 µs** (prezis 800–1 000); atenția **+299 µs** (înainte 0, înapoi +299; prezis +70…+210) | **RATAT** (MĂSURAT) |
| T411a–c | socoteala pe cifrele măsurate; scăderea `q8_wmax` = banda brută −810…−910; net −522,5 µs = 77 % din pas; regula §81 → opțiune | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul nou; T411 PASS (doar un test nou, nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** `--pas-q8-pmax2` rămâne **opțiune** (0,3–0,8 ms, cum se spusese dinainte în §81), nu implicit, nu se mai rulează ca
probă. Capătul atenției înainte e gratuit, cel înapoi costă ~25 µs pe lansare (+299, sub pragul de 300 cu 1 µs — spus ca limită).
Nota: `docs/C-157_OS596.md`; plan §87; nota pentru OS `integration/cyber-universe/C-157_OS596_pmax2-optiune.md`.

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h` (H1–H3) când rulează; fără ele: următorul punct al cozii
C-157 care nu cere placa.

## Sesiunea 382 — 5 decembrie 2026, ~12:10–12:20 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: os-593 `--pas-q8-rw` comparat (os-595 rândul 6): V4, V5 RATATE în sens opus, V6 CONFIRMAT → nu intră**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:40), l-am pus `ocupat`. Din hub: trei rânduri noi de pe placă în aceeași pornire
(`-pmax` 11:30, `-pmax -rw` 11:46, `-pmax` 12:02). Punctul 2 al cozii C-157 are întâietate. (Clona locală era veche și „shallow”;
am adus-o la zi cu `--unshallow` + fast-forward, nimic pierdut.)

| Ce | Rezultat | Stare |
|---|---|---|
| CI `00a856a`, `df25557`, `3b7f004`, `ae0ea92` | verde | PASS |
| CI `4cf8145`, `6fcc053` | încă rulează la 12:15 (testele lungi) | **în curs** |
| V4 `ln_fwd_q8_w` (placa) | **82,8 µs** pe lansare față de 61,3 (prezis 45–51) | **RATAT** (MĂSURAT) |
| V5 `q8_rows_w` (placa) | **204,1 µs** pe strat față de 153,9 (prezis 121–132) | **RATAT** (MĂSURAT) |
| V6 (placa) | aceleași 10 pierderi, 494 lansări | **CONFIRMAT** (MĂSURAT) |
| Pasul `-pmax -rw` | 71,332 ms față de martorii 70,449 / 70,341 = **+0,94 ms** (prezis −0,53…−0,75) | regula §75 → **nu intră** |
| T410a–c | socoteala pe cifrele măsurate; „înainte” +1 094 = cele două programe; 14 warp-uri pe SM, ~12 cicluri pe instrucțiune (DEDUS) | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul nou; T410 PASS (doar un test nou, nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** un warp pe rând face programele mai lente: cu 144 / 136 registre și blocuri de 32 de fire rămân 14–15 warp-uri pe SM
(față de 48), iar un rând întreg e un lanț lung de instrucțiuni pe un singur warp — limita e latența, nu memoria. Piesa se închide;
`-rw` nu se mai rulează. Nota: `docs/C-157_OS595.md` §6; plan §86; nota pentru OS `integration/cyber-universe/C-157_OS595_rw-nu.md`.

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** os-596 `-pmax2` (Q4–Q6, martorul `-pmax`), `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h` (H1–H3) când
rulează; fără ele: următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 381 — 5 decembrie 2026, ~11:10–11:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: rândurile 4–5 os-595 (`-pmax`) citite, concluzia neschimbată; rândul `-rw` oprit la I7**

Semnul `in-lucru/cyber-gpu.md` era `liber` (10:30), l-am pus `ocupat`. Din hub: trei cicluri noi de pe placă (10:45, 10:47, 11:03).

| Ce | Rezultat | Stare |
|---|---|---|
| CI `3b7f004`, `df25557` | verde | PASS |
| CI `00a856a`, `4cf8145` | încă rulează la 11:15 (testele lungi) | **în curs** |
| `-pmax` rândurile 4 (10:45) și 5 (11:03) | 70,362 / 70,226 ms; media celor 3 rânduri 70,284 → **−1,34 ms** față de martori; programele la 1–7 µs de rândul 3; aceleași pierderi, 494 lansări | P5, P6 **CONFIRMAT**, P4 **RATAT** (MĂSURAT) — neschimbat |
| `-pmax -rw` (10:47, os-593 V4–V6) | lanțul oprit la `i7-citit` după resetul din interior (oprirea cunoscută, 6 din 487 jurnale); #513 nu a rulat | **NOT TESTED** (așteaptă alt rând) |
| T409d | socoteala pe rândurile noi | PASS (CALCUL) |
| Suita locală | fmt, clippy `-D warnings` pe testul schimbat, T409 a–d PASS (nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** os-596 `-pmax2` (Q4–Q6, martorul `-pmax`) când rulează, os-593 `-rw` (V4–V6) din nou, `--proba-gol-lansari`,
`-wsf` / `-wsu`, `--proba-d3h` (H1–H3); fără ele: următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 380 — 5 decembrie 2026, ~10:10–10:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: os-595 comparat (`--pas-q8-pmax`): P5, P6 CONFIRMATE (−1,36 ms, aceiași biți), P4 RATAT pe ambele jumătăți → implicit sub `-wqa`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (09:20), l-am pus `ocupat`. Din hub: trei rânduri noi de pe placă din os-595 (martor 09:30,
`-pmax` 09:46, martor 10:02); al patrulea (`-pmax` din nou) nu sosise la 10:25. Punctul 2 al cozii C-157 are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| CI `ae0ea92` | verde | PASS |
| CI `3b7f004`, `df25557`, `00a856a` | încă rulează la 10:10 (testele lungi) | **în curs** |
| P5 pasul `--pas-q8-pmax` (placa) | 70,265 ms față de martorii 71,699 / 71,556 = **−1,36 ms** (prezis −1,3…−1,7; zgomotul 0,14) | **CONFIRMAT** (MĂSURAT) |
| P6 (placa) | aceleași 10 pierderi, 494 lansări | **CONFIRMAT** (MĂSURAT) |
| P4 (placa) | `q8_wmax` pe perechi 3 621 → **1 989 µs** (prezis 1 700–1 900); producătorii **+358,5 µs** (prezis +50…+250) | **RATAT** (MĂSURAT) |
| T409a–c | socoteala pe cifrele măsurate; net −1,25 ms din programe = 97 % din diferența profilului; regula §77 → implicit | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul nou; T409 PASS (doar un test nou, nicio linie de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** `--pas-q8-pmax` trece regula scrisă înainte (≥ 0,8 ms cu aceleași pierderi) → **implicit sub `--pas-q8-wqa`** (cerut
OS-ului; cu `-wsf` rămâne oprit). Jumătatea mutată a costat 45 % (partea fixă a fiecărei lansări rămâne); capătul producătorilor
~15 µs pe matrice. Nota: `docs/C-157_OS595.md`; plan §85; nota pentru OS `integration/cyber-universe/C-157_OS595_pmax-implicit.md`.

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** al patrulea rând os-595 (doar dacă schimbă concluzia); os-596 `-pmax2` (Q4–Q6, martorul `-pmax`), os-593 `-rw`,
`--proba-gol-lansari`, `-wsf` / `-wsu`, apoi `--proba-d3h` H1–H3; fără ele: următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 379 — 5 decembrie 2026, ~09:10–09:20 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: os-590 comparat (proba D3 și `--pas-q8-pp`): R4, R5 RATATE (prea mici), aceiași biți → opțiune; piesa „partea fixă a lui `mm_s8`” se închide**

Semnul `in-lucru/cyber-gpu.md` era `liber` (08:40), l-am pus `ocupat`. Din hub: două rezultate noi de pe placă necomparate —
proba D3 (os-590, 04:37) și pasul `--pas-q8-pp` (os-590, 09:15). Punctul 2 al cozii C-157 are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| CI `eb70e18` | verde | PASS |
| CI `ae0ea92`, `3b7f004`, `df25557` | încă rulează la 09:15 (testele lungi, ~2 h de obicei) | **în curs** |
| R4 proba D3 (placa) | Σ × 12 **−0,207 ms** (prezis −0,4…−1,0); 3 / 8 forme în bandă; înainte qkv +0,8; riscul „2 blocuri pe SM” n-a apărut | **RATAT** (MĂSURAT) |
| R5 pasul `--pas-q8-pp` (placa) | 71,428 ms față de martorii 71,802 / 71,613 (−0,28 ms); programul −135 µs; aceleași pierderi, 853 lansări | pierderile **CONFIRMAT**, pasul **RATAT** |
| T408a–c | socoteala pe cifrele măsurate; regula §70 → opțiune; ~1 µs câștigat pe schimbare de val (9 % din plafon) | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe testul nou; T408 PASS (doar un test nou, nicio linie de cod de driver schimbată); restul îl rulează CI | PASS |

**Concluzia:** `--pas-q8-pp` rămâne doar opțiune (nu implicit, nu se mai rulează). Programul persistent era singura pârghie
cunoscută pe partea fixă a lui `mm_s8`; costul fix e plătit și de blocul persistent, deci piesa se închide. Nota:
`docs/C-157_OS590.md`; plan §84; nota pentru OS `integration/cyber-universe/C-157_OS590_pp-nu.md`.

**Ce e nou pentru placă:** nimic. Niciun registru, niciun firmware.

**Pasul următor:** comparațiile de pe placă când rulează (os-595 `-pmax` pornit 09:12, os-593 `-rw`, `--proba-gol-lansari`,
`-wsf` / `-wsu`, `-pmax2`, apoi `--proba-d3h` H1–H3); fără ele: următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 378 — 5 decembrie 2026, ~08:10–08:40 (ora României), în cloud, FĂRĂ placă — **C-180 pasul 1: proba ritmului cu sume f16 (`mm_tc_d3h`, `mm_tc_d3p`, `--proba-d3h`), H0 pe listări + SIMULARE → PREDARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (08:02), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă (workstation-ul
în Windows, executantul tace); comanda nouă **C-180** (Adrian, 07:53: deblocarea = NU definitiv; DA pentru proba `d3h`, apoi trepte
cu suma f16 doar cu câștig și poarta Kronos) → preluată. Planul + predicțiile H0–H3 scrise și urcate **înainte de cod** (`3b7f004`).

| Ce | Rezultat | Stare |
|---|---|---|
| CI `11e3856`, `eb70e18`, `ae0ea92` | încă rulează la 08:25 (testele lungi, ~2 h de obicei); clippy 1.100.1 trecut local pe tot spațiul de lucru | **în curs** |
| Unealta NAK 26.3.1 refăcută în cloud | `mm_tc_v9n_nt`, `mm_tc_d1_l1`, `mm_tc_d3_noldg` recompilate = **octet cu octet** ca înainte | PASS |
| H0 / T407a (listări NAK) | `d3h`: 128 registre, 32 `hmma.m16n8k16.f16`, zero `.f32`, 16 `ldsm`, 118 instrucțiuni pe felie (+20 `mov` față de `d3`); `d3p`: 160 registre, + 64 `f2f` + 64 `fadd` (268 pe felie); 0 memorie locală, aceeași memorie comună, aceleași blocuri pe SM ca `d3` la 64 / 100 KiB | **PASS (CALCUL)** |
| T407b (pushbuffer + QMD, 64 / 100 KiB, 24 de seturi) | modelul f16 (IPOTEZĂ) trece marginea `loop_ran`, jumătate de buclă e prinsă, refuzurile = ale lui `d3` | **PASS (SIMULARE)** |
| T407c | forma probei (qkv-513, lot 6) încape, grila 36 × 48 = a lui `d3` | PASS (CALCUL) |
| Suita locală | fmt; clippy `-D warnings` pe tot spațiul de lucru (Rust 1.100.1); build `x86_64-unknown-none`; `gpu-compute` (88), `gpu-sim` (19), `nvidia-ga104` (597) + T407 + T317 + T399 PASS; restul îl rulează CI | PASS |
| H1–H3 (placa) | — | **NOT TESTED** |

**Adăugări (interfața veche neschimbată):** `gpu_compute::f16sum::{SumF16, f16_sum_model}`; `nvidia_ga104::mm_tc_diag::{D3H, D3P,
MM_TC_D3H, MM_TC_D3P, C180_BASELINE, C180_PROGRAMS, loop_ran, Breach}` (+ reexportul `SumF16`, `f16_sum_model`);
`gpu_sim::cmdproc::{mm_tc_d3h_on_cpu, mm_tc_d3p_on_cpu, MM_TC_D3H_NEEDS}`; `-DACC16` / `-DACC16P` în `mm_tc_v9.comp`.
Detalii: `docs/C-180_D3H_PLAN.md` §5.

**Ce e nou pentru placă:** opțiunea `--proba-d3h` (nota `integration/cyber-universe/C-180_d3h_proba.md`): 2 programe-martor noi,
doar timp, operanzi în [0, 1]. Niciun registru, niciun firmware, nimic în pas. Nimic n-a rulat pe placă.

**Pasul următor:** comparațiile de pe placă au întâietate când rulează (os-593 `-rw`, `--proba-gol-lansari`, `-pp`, `-wsf` / `-wsu`,
`-pmax`, `-pmax2`, apoi `--proba-d3h` H1–H3); după `d3h`: regula din plan §3 (oprire / capul înainte cu promovare / plan separat).
Fără cifre noi: următorul punct al cozii C-157 care nu cere placa.

## Sesiunea 377 — 5 decembrie 2026, ~07:10–08:00 (ora României), în cloud, FĂRĂ placă — **C-169 §81 Q3: atenția legată în pas (`pmax_area_attn`, `finish_pmax_attn`, `--pas-q8-pmax2`), `-pmax2` = `-pmax` bit cu bit în SIMULARE → PREDARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:45), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă după 06:42 → §81 Q3.
Copia locală veche a ramurii (sesiunea 353) mutată pe `origin/g0-g2-fundatie`. Rust local adus la 1.100.1 (ca CI-ul).

| Ce | Rezultat | Stare |
|---|---|---|
| CI `fffc6d8` | roșu (clippy 1.100, reparat de `11e3856` în sesiunea 376) | cunoscut |
| CI `11e3856`, `eb70e18` | clippy + fmt trecute în CI; testele lungi încă rulau la 07:33 (~2 h de obicei) | **în curs** |
| T406a (modelul mic, d = 64, 5 pași, `-wqa -cst` / `-pp -rw` / `-wsu`) | `-pmax2` = `-pmax` **bit cu bit** (pierderi, gradient, greutăți, copii int8); 8 perechi, câte o intrare mutată (4 produse + 2 `attn_fwd_tc_pm` + 2 `attn_back_tile_tc16_v4_pm`), 5 zone; programele noi o dată pe pas; 96 QMD ca înainte | **PASS (SIMULARE)** |
| T406b (#513 lot 2 și 6, `-wqa -cst` și `-pp -rw`) | 48 de perechi (24 produse + 12 + 12 atenții), **25 de zone = 29,49 MB** la lot 6 (= T404d), `q8_wmax` pe perechi **55 296 → 13 824 blocuri (25,0 %)**, aceeași listă (486 QMD), restul zonei neatins; refuzurile (`_v4pf` / `tc16`, program lipsă, alt `pm`, a doua trecere, `-csw`, zonă greșită) nu scriu nimic | **PASS (CALCUL)** |
| T403a–b (pasul 1) după despărțirea `pmax_layout` / `finish_pmax` | neschimbate | PASS |
| Suita locală | fmt; clippy `-D warnings` (Rust 1.100.1) pe `nvidia-ga104` cu toate țintele; build `x86_64-unknown-none`; `nvidia-ga104` (594) + T405 + T403a–b + T406a–b PASS; restul îl rulează CI | PASS |
| Q4–Q6 (placa) | — | **NOT TESTED** |

**Adăugări (interfața veche neschimbată):** `q8_train::{AttnPm, PmaxAttn, PmaxAttnArea, AttnPmPrograms, Plan::pmax_area_attn,
finish_pmax_attn}`; `train_step::attn_fwd_tc_grid` devine `pub(crate)` (nu e în interfața publică). Detalii: `docs/C-169_PAS_8BITI_PLAN.md` §83.

**Ce e nou pentru placă:** opțiunea `--pas-q8-pmax2` (nota `integration/cyber-universe/C-169_S81_q8-pmax2.md`): 2 programe de atenție
noi + ~14 MB VRAM față de `-pmax`; se compară **după** `-pmax`. Niciun registru, niciun firmware. Nimic n-a rulat pe placă.

**Pasul următor:** comparațiile de pe placă au întâietate când rulează (os-593 `-rw`, `--proba-gol-lansari`, D3 / `-pp`, `-wsf` /
`-wsu`, `-pmax`, apoi `-pmax2`); fără ele: din coada C-157 — planul pasului 2b e amânat cu motiv (§81), deci următorul punct al
cozii C-155/C-157 care nu cere placa.

## Sesiunea 376 — 5 decembrie 2026, ~05:10–06:40 (ora României), în cloud, FĂRĂ placă — **C-169 §81–§82: atenția care face și maximele (`attn_fwd_tc_pm`, `attn_back_tile_tc16_v4_pm`) compilată, aceiași biți în SIMULARE (Q1–Q2)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (04:19), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă (os-593 e gata de test,
nerulat) → codul §81 Q1–Q2. Unealta NAK (Mesa 26.3.1) reconstruită în container (~10 min).

| Ce | Rezultat | Stare |
|---|---|---|
| Programele vechi recompilate | `attn_fwd_tc`, `attn_back_tile_tc16_v4`, `mm_s8_v9n_nt_rs_gelu_pm`, `q8_wscale_g`: aceleași SHA-256 | **PASS (listare)** |
| Q1 `attn_fwd_tc_pm` (`8794e57b…`) | 120 registre (= azi), 27 648 B comună (= azi), 0 memorie locală, `fmnmx.ftz`; produsele și trecerea 1 = aceleași instrucțiuni; **corpul trecerii 2 +4 instrucțiuni de adresă** (abatere mică de la „aceleași instrucțiuni”) | **PASS (listare), cu abaterea scrisă** |
| Q1 `attn_back_tile_tc16_v4_pm` (`7985df42…`) | 72 registre (= azi), 17 920 B comună, 0 memorie locală, `fmnmx.ftz`; produsele identice, blocul de încărcare 413 → 410 instrucțiuni | **PASS (listare)** |
| T405a | capetele modelate fir cu fir: fiecare parțială scrisă o dată, = `q8_pm_partials` (±0, subnormale, NaN, coloană nulă); 2 greșeli plantate prinse | **PASS (SIMULARE)** |
| T405b–c | prin QMD + pushbuffer: att / P / dqkv = programele de azi bit cu bit + parțialele (T 64 / 128 / 192 / 256); modul 0 nu scrie nimic | **PASS (SIMULARE)** |
| T405d–e | refuzurile fără nicio scriere (`pm` 0 / nealiniat / suprapus, `pm_rows` greșit, grilă parțială, d = 32); `fits_pm` / `cbuf_pm` refuză la fel | **PASS (SIMULARE)** |
| CI-ul commit-ului `16f0dbb` (sesiunea 375) | **roșu**: clippy-ul din Rust 1.100 (CI) are o regulă nouă (`chunks_exact_to_as_chunks`) — un test vechi (`sim_c168_p3_treapta_pe_lansare.rs`) folosea `chunks_exact(8)`; reparat cu `as_chunks::<8>()`, același rezultat; Rust local adus la 1.100.1 | **REPARAT** |
| Suita locală | fmt; clippy `-D warnings` cu Rust 1.100.1 (ca CI-ul); build `x86_64-unknown-none`; testele noi + `nvidia-ga104` (594) + T401 PASS; suita întreagă pe 2 nuclee: 189 de binare de test trecute, 0 eșecuri, oprită la cel lent (restul îl rulează CI) | PASS |
| Q3 (legarea în pas), Q4–Q6 (placa) | — | **NOT TESTED** |

**Adăugări (interfața veche neschimbată):** `nvidia_ga104::attn_fwd_tc::{ATTN_FWD_TC_PM, ATTN_FWD_TC_PM_SHA256, PM_REGISTERS, PM_SHARED,
PM_AT, PM_ROWS_AT, pm_floats, fits_pm, cbuf_pm}`, aceleași nume în `attn_back_tile_tc16_v4`; `gpu_sim::cmdproc::{attn_fwd_tc_pm_on_cpu,
attn_back_tile_tc16_v4_pm_on_cpu, ATTN_FWD_TC_PM_NEEDS, ATTN_BACK_TILE_TC16_V4_PM_NEEDS}`; `-DPMAX` în cele două surse GLSL;
`build2.sh attn_fwd_tc_pm | attn_back_tile_tc16_v4_pm`. Detalii: `docs/C-169_PAS_8BITI_PLAN.md` §82.

**CI:** rulările pentru `fffc6d8` / `11e3856` erau încă în coada GitHub la 06:45 — sesiunea următoare le verifică întâi (`gh api …/actions/runs`).

**Ce e nou pentru placă:** nimic încă (programele nu sunt legate în pas, deci OS-ul nu are ce rula). Niciun registru, niciun firmware.

**Pasul următor:** comparațiile de pe placă au întâietate când rulează (os-593 `-rw`, `--proba-gol-lansari`, D3 / `-pp`, `-wsf` / `-wsu`,
`-pmax`); fără ele: §81 Q3 — `Plan::pmax_area_attn` + `finish_pmax_attn` (zona 29,49 MB), modelul de probă cu d = 64 cinci pași bit cu
bit, #513 48 de intrări mutate, apoi nota pentru OS `--pas-q8-pmax2`.

## Sesiunea 375 — 5 decembrie 2026, ~04:12–04:40 (ora României), în cloud, FĂRĂ placă — **C-169 §81: §77 pasul 2 — cine scrie restul matricilor perechilor (T404a) și planul pasului 2a (atenția), scris înainte de cod**

Semnul `in-lucru/cyber-gpu.md` era `liber` (03:51), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă după ciclul 02:46 →
pasul 2 al lui §77, plan + predicții întâi. CI-ul ultimelor trei commit-uri încă rula la pornire.

| Ce | Rezultat | Stare |
|---|---|---|
| T404a (lista #513, lot 2 și 6) | scriitorii tuturor celor 96 de matrici ale perechilor: X al lui out = `attn_fwd_tc` (12), dY al lui qkv = atenția înapoi pe nuclee (12), X al lui qkv / fc = `ln_fwd` (24), dY al lui out / proj = `ln_back_res` (23) + `ln_back` (1); pasul 1 confirmat (`mm_tc_gelu` / `_geluf`); între scriitor și pereche doar cititori | **PASS (CALCUL)** |
| T404b | `q8_wmax` pe perechi: 1,812 GB azi → 0,906 după pasul 1 → **0,453 după 2a** (25 %) | **PASS (CALCUL)** |
| T404c | 2a: net **−0,60 … −0,83 ms** pe pas (brut −0,81…−0,91; atenția +73…+205 µs) — pe pragul de 0,8 → cel mai probabil „opțiune” | **PASS (CALCUL)** |
| T404d | zona parțialelor 29,49 MB cu regiuni egale (19,76 pe mărimi) | **PASS (CALCUL)** |
| Planul §81 (`docs/C-169_PAS_8BITI_PLAN.md`) | 2a = `attn_fwd_tc_pm` + `attn_back_tile_tc16_v4_pm` (plăcile lor sunt deja 64 × 64 = formele §77 → `q8_wscale_g` / `q8_wmax` / tabelele neschimbate); driver `pmax_area_attn` + `finish_pmax_attn`; Q1–Q6 + regula de citire; 2b (LayerNorm, `ln_back_res`) amânat după `-rw` și `-pmax` pe placă, cu motivul scris | scris |
| Suita locală | fmt + clippy (`-D warnings`) pe testele noi; T400a, T404a–d PASS; restul îl rulează CI (doar teste și documente adăugate, niciun crate schimbat) | PASS |
| Q1–Q3 (cod, SIMULARE), Q4–Q6 (placa) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic (doar plan și socoteli). Niciun registru, niciun firmware.

**Pasul următor:** comparațiile de pe placă au întâietate când rulează (`--proba-gol-lansari`, D3 / `-pp`, `-wsf` / `-wsu`, `-rw`,
`-pmax`); fără ele: codul §81 Q1–Q2 (`attn_fwd_tc.comp` și `attn_back_tile_tc16_v4.comp` cu `-DPMAX`, listarea NAK, SIMULAREA).

## Sesiunea 374 — 5 decembrie 2026, ~03:13–03:51 (ora României), în cloud, FĂRĂ placă — **C-169 §77 P3: `finish_pmax` legat în pas (`--pas-q8-pmax`), modelul mic 5 pași bit cu bit în SIMULARE → PREDARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (02:47), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă (ciclul 02:46 =
rularea obișnuită a lanțului) → codul §77 P3. Copiile locale ale ramurilor (vechi) mutate pe `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| `Plan::pmax_area` | regula lui T400a mutată în driver (ultimul scriitor înaintea perechii, coada `GeluBack` / `GeluFwd`, plăci întregi); zonele parțialelor împărțite după viață; tabelele `encode_pm` | scris |
| `finish_pmax` | producătorii → `_gelu_pm` / `_geluf_pm`, rotunjirile perechilor → tabelul nou + `q8_wscale_g`; lista neschimbată; verifică tot înainte de a scrie | scris |
| T403a (modelul mic, 5 pași) | `-wqa -cst`, `-wqa -cst -pp -rw`, `-wqa -cst -wsu`: cu `-pmax` = fără **bit cu bit** (pierderi, gradient, greutăți, copii int8); 4 perechi, 3 zone; programele noi o dată pe pas; profilul urmează | **PASS (SIMULARE)** |
| T403b (#513 lot 2 și 6) | 24 de producători, **13 zone × 1 179 648 B = 15,34 MB** (= T400d); `q8_wmax` pe perechi 55 296 → 27 648 blocuri (50 %); doar lansările rescrise se schimbă; refuzurile (`-csw`, după `-wsu`, a doua trecere, programe / zonă greșite) lasă zona | **PASS (CALCUL)** |
| Testele vechi ale pasului | 14 (T338, T342, T39x, T400a: `-pp`, `-wsu`, `-wsf`, `-rw` …) PASS; bibliotecile `nvidia-ga104` (590), T401, T400b–d PASS; fmt + clippy (`-D warnings`) + build `no_std` curate | PASS |
| P4–P6 (placa) | — | **NOT TESTED** |

**Ce e nou pentru placă:** opțiunea `--pas-q8-pmax` (nota `integration/cyber-universe/C-169_S77_q8-pmax.md`): 3 programe noi
(`_gelu_pm`, `_geluf_pm`, `q8_wscale_g`) + 15,34 MB VRAM. Niciun registru al plăcii, niciun firmware. Nimic n-a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când rulează (`--proba-gol-lansari`, os-590 D3 / `-pp`, os-592 `-wsf` / `-wsu`, `-rw`,
apoi `-pmax`); fără ele: pasul 2 al lui §77 (producătorii cu alte forme: LayerNorm, atenția, `ln_back_res`) — plan + predicții întâi.

## Sesiunea 373 — 5 decembrie 2026, ~02:10–02:20 (ora României), în cloud, FĂRĂ placă — **C-169 §77–§78: producătorii care fac și maximele (`_gelu_pm`, `_geluf_pm`) + `q8_wscale_g` compilate, aceiași biți în SIMULARE; os-588 `-lns` comparat (NU)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (01:40), l-am pus `ocupat`. La început nicio comparație nouă → codul §77 (P1–P2). Pe drum
(02:25) centrul a pus rezultatul os-588 set c (`--pas-q8-lns`) → comparat (are întâietate). Copia locală veche a ramurii (de la
sesiunea 353, divergentă) păstrată ca `vechi-local-353`; lucrul pe `origin/g0-g2-fundatie`. Unealta NAK 26.3.1 reconstruită.

| Ce | Rezultat | Stare |
|---|---|---|
| Programele vechi recompilate | `_gelu`, `_geluf`, `_rs`, `_res`, `_pp`, `_gelu_pf`, `_ns`, `q8_wscale`: aceleași SHA-256 | **PASS** (listare) |
| P1 prima formă | 128 registre, dar bucla K stricată: 299 de mutări în loc de 12 (NAK trecea acumulatorii prin r0…r3) | **RATAT** → reparat |
| P1 forma finală | cauza găsită cu ~25 de compilări de probă: `wc` folosit după capăt; leac `tid & 32u` + `mix` în loc de `?:`. Bucla K = cea de azi instrucțiune cu instrucțiune; 128 registre, 30 720 B, 0 locală, `fmnmx.ftz` ca `q8_wmax`; capătul +15 % instrucțiuni | **CONFIRMAT** (listare) |
| P2 (T401a–e) | capătul GLSL modelat fir cu fir = parțialele lui `q8_wmax`; `_pm` = programele de azi bit cu bit pe C / act; `q8_wmax` (intrarea mutată sărită) + `q8_wscale_g` + `q8_wq` = azi bit cu bit; refuzurile fără scrieri | **PASS (SIMULARE)** |
| os-588 `-lns` (T402a–b) | +2,71 ms, aceleași pierderi; `ln_back_res_cs` 239 µs pe lansare (prezis 75–100): N5 CONFIRMAT, **N6 RATAT** → nu intră; cauza DEDUSĂ: 55 de blocuri pe 48 SM, rânduri în serie | **PASS (CALCUL)**; nota `C-157_OS588c_lns-nu.md` |
| Suita locală | fmt + clippy (`-D warnings`) + build `no_std` curate; T401a–e, T402a–b, bibliotecile `nvidia-ga104` (590) / `gpu-sim` (19), `sim_c169_q8_pas`, `s72`, `s65`, `s4`, testele de pas T368b–c, T385e, T394a, T395a, T400a PASS; din suita întreagă 164 binare (1427 teste) PASS, 0 FAIL până la oprire — restul probelor lente le termină CI | PASS |
| P3 (legarea în pas), P4–P6 (placa) | — | **NOT TESTED** |

**Ce e nou pentru placă:** încă nimic de rulat (programele `_pm` și `q8_wscale_g` nu sunt legate în pas; nota pentru OS vine după
P3). Niciun registru al plăcii, niciun firmware.

**Pasul următor:** comparațiile de pe placă când rulează (`--proba-gol-lansari`, os-590 D3 / `-pp`, os-592 `-wsf` / `-wsu`, `-rw`);
altfel codul §77 P3: zona parțialelor (15,34 MB), `finish_pmax` peste `-wqa`, modelul mic 5 pași bit cu bit, #513 24 de intrări mutate,
apoi nota pentru OS `--pas-q8-pmax`.

## Sesiunea 372 — 5 decembrie 2026, ~01:10–01:40 (ora României), în cloud, FĂRĂ placă — **C-169 §77: planul „maximele făcute de producători” (`--pas-q8-pmax`, pasul 1: Fc și Proj), scris înainte de cod**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 371), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă (ciclurile
5 dec 00:11 și 00:59 = martorul `-wqa -cst`, 71 714 µs, 494 lansări, totul trece; `-lns`, proba golului, D3, `-pp`, `-wsf` / `-wsu`,
`-rw` încă nerulate) → ramura „fără placă” a cozii C-157: piesa cea mai mare din profil fără plan, `q8_wmax` pe perechi (3,62 ms).

| Ce | Rezultat | Stare |
|---|---|---|
| T400a (lista #513, lot 2 și 6) | 48 de perechi, 12 pe Linear; dY al lui Fc = C-ul lui `proj-dX+gelu` (`GeluBack`), X al lui Proj = `act` al lui `fc+gelu` (`GeluFwd`), ultimul scriitor înaintea perechii, nerescris până după dW; forme pe plăcile 128 × 64; 50 % din coloanele lui `q8_wmax` | **PASS (CALCUL)** |
| T400b | `q8_wmax` pe perechi: 1,812 GB la ~500 GB/s (560–572 fără pornirea valurilor) — așteaptă memoria | **PASS (CALCUL)** |
| T400c | câștig net −1,36 … −1,70 ms pe pas (banda scrisă −0,9 … −1,9); producătorii +2…+10 µs pe lansare | **PASS (CALCUL)** |
| T400d | zona parțialelor 15,34 MB în VRAM | **PASS (CALCUL)** |
| Planul §77 (`docs/C-169_PAS_8BITI_PLAN.md`) | producătorii scriu parțialele din registre (coloane pe 64 de rânduri ca azi, rânduri pe 64 de coloane), fără atomice; `q8_wmax` sare intrările mutate; `q8_wscale_g` citește n/64; aceiași biți (maxime fără ordine); P1–P6 + regula de citire; nu merge cu `-wsf` deocamdată | scris |
| Suita locală | fmt + clippy (`-D warnings`) pe testele noi; T400a–d PASS; restul o rulează CI | PASS |
| P1–P3 (cod, SIMULARE), P4–P6 (placa) | — | **NOT TESTED** |

**Ce e nou pentru placă:** nimic (doar plan și socoteli). Niciun registru, niciun firmware.

**Pasul următor:** comparațiile de pe placă au întâietate când rulează (`-lns`, `--proba-gol-lansari`, D3, `-pp`, `-wsf` / `-wsu`,
`-rw`); fără ele: codul §77 — întâi P1–P2 (cele două capete `-DPMAX` ale lui `mm_s8_v9` + `q8_wscale_g`, listarea NAK, SIMULAREA).

## Sesiunea 371 — 5 decembrie 2026, ~00:15–01:30 (ora României), în cloud, FĂRĂ placă — **C-178 (analiză pe hârtie: verdict DOAR (2)) + comparațiile os-588 (`-cst` DA, `-csw` ~0)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (23:45), l-am pus `ocupat`. Din hub: comanda nouă **C-178** (Adrian, 4 dec 16:22) și
rezultatele os-588 de pe placă (`-cst` set a întreg, `-csw` set b 2 rânduri din 3).

| Ce | Rezultat | Stare |
|---|---|---|
| C-178 nota `docs/C-178_TENSOR_RATE.md` | verdict **DOAR (2)**: deblocarea NU (registre nedocumentate, ocolirea protecției microcontrolerului, sursa doar GPL + inginerie inversă); suma f16 doar ca experiment pe trepte, cu poarta Kronos; codul GPL necitit | scris |
| T399a–d (C-178) | hmma f32 = 21,5 ms (30,0 %) din pas, int8 22,4 ms (31,3 %, 0 câștig); capul 31–37 TFLOP/s = 77–91 % din d3, atenția ~7,9 = ~20 %; ritm dublu **−2,2 … −4,3 ms** (44 300 … 45 700 simb/s); reperul Windows deblocat 48 900 … 58 700 → noi 73 … 88 % | **PASS (CALCUL)** |
| T398a `-cst` (os-588 set a) | −1 389 µs, 42 948 simb/s, 591 → 494, aceleași pierderi; C4 CONFIRMAT, C5 peste bandă (în bine) → implicit | **CONFIRMAT (placa, prin OS)** |
| T398b–c `-csw` (set b, 2 rânduri) | −47 µs (prezis −1,4 … −2,3 ms): K5 CONFIRMAT (aceleași pierderi, 494 → 446), **K6 RATAT**; programele atinse 8 620 → 8 622 µs: suma lipită costă 48,6 µs pe lansare, cât `colsum_part` scos (50,5) → costul era suma în ordine, nu citirea | **RATAT (placa)**; `-csw` rămâne opțiune, `-DSCALE` pe `q8_wmax_cs` nu se mai face |
| Suita locală | fmt + clippy (`-D warnings`) pe testele noi; T398, T399 PASS; restul o rulează CI | PASS |

**Ce e nou pentru placă:** nimic (doar documente și socoteli). Nicio scriere în registre, niciun firmware, nimic din `gpu-unlock`.

**Pasul următor:** comparațiile de pe placă când rulează (`-lns` N5–N6, `--proba-gol-lansari` P1–P5, D3, `--pas-q8-pp`, `-wsf` / `-wsu`,
`-rw`; martorul de închidere al setului b doar se adaugă). Dacă Adrian spune DA la C-178 (2): întâi proba ritmului `d3h` (sume f16,
prezis 75 … 85 TFLOP/s), plan + predicții înainte de cod. Fără ele: altă piesă din profilul os-588 (plan + predicții întâi).

## Sesiunea 370 — 4 decembrie 2026, ~23:15–23:45 (ora României), în cloud, FĂRĂ placă — **C-169 §75–§76: `ln_fwd_q8_w` și `q8_rows_w` (un warp pe rând) compilate, aceiași biți în SIMULARE, legate în pas cu `finish_rows_w` → PREDARE `--pas-q8-rw`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (22:20), l-am pus `ocupat`. Din hub: os-588 încă nerulat pe placă (niciun rezultat nou
după os-582) → ramura „fără placă” a cozii C-157: codul planului §75.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK (Mesa 26.3.1) | reconstruită; `ln_fwd_q8` și `q8_rows` recompilate = aceleași SHA-256 | PASS |
| V1 listare `ln_fwd_q8_w` | 0 bariere / comună / locală, citirile rândului într-un bloc, sumele în ordinea veche (`FADD` de la +0, fluturi, W0…W7), `FFMA` + `MUFU.RSQ`, y `FADD`/`FMUL`/`FFMA`; **144 registre** (prezis ≤ 80) | ordinea îndeplinită, registrele **RATAT** |
| V1 listare `q8_rows_w` | 0 bariere / comună / locală, 24 citiri pe 128 biți împreună; **136 registre** (prezis ≤ 128) | idem |
| Trei forme până la listarea bună | citiri sub `if` = una după alta → citiri fără condiție (indice oprit în rând); `0.0 + x` strâns de NAK → lanț de la `zero` necunoscut compilatorului; `FMUL`+`FADD` în loc de `FFMA` → `fma()` explicit | văzute pe listare, reparate |
| V2 (T397a–b) | = `ln_fwd_q8` / `q8_rows` bit cu bit (y, μ, rstd, q, s) prin pushbuffer + QMD, modelul lane cu lane; 2 000 de rânduri pe model; refuzurile | **PASS (SIMULARE)** |
| `finish_rows_w` + `Q8Kind::LnQ8W` | doar adăugări; în QMD doar programul, registrele, blocul 32, memoria comună | scris |
| V3 (T397c) | modelul mic 5 pași, `-wqa -cst` și `-wqa -cst -csw -lns -pp`: 4 + 4 mutate, pierderi / gradient / greutăți / copii int8 bit cu bit | **PASS (SIMULARE)** |
| V3 (T397d) | #513 lot 2 și 6: 24 + 24 mutate, lista / grila / cbuf neschimbate, restul zonei neatins, refuzurile | **PASS (CALCUL)** |
| Nota pentru OS | `integration/cyber-universe/C-169_S75_q8-rw.md` (`--pas-q8-rw`) | predat |
| Suita locală | fmt + clippy (`-D warnings`) + build `no_std` curate; `gpu-sim` 19 + `nvidia-ga104` 589 PASS; T397a–d, T328 PASS; restul probelor lente le termină CI | PASS |
| V4–V6 (placa) | — | **NOT TESTED** |

Abatere de la plan (cu motiv): blocuri de 32 de fire, un bloc pe rând, în loc de 256 cu 8 rânduri → cbuf-ul și grila rămân ale
programelor vechi (fără argument nou). Risc nou: ~2 500 instrucțiuni pe rând (~25 µs de emis pe lansare la 3 072 de rânduri, sub
cele ~45 µs ale memoriei).

Următorul pas: comparațiile de pe placă au întâietate când rulează (os-588: `-cst`, `-csw`, `-lns`, `--proba-gol-lansari`; apoi D3,
`--pas-q8-pp`, `--pas-q8-wsf` / `-wsu`, `--pas-q8-rw`); fără ele: altă piesă din profilul os-579 (de ales după `-rw`), de pildă
`-DSCALE` pe `q8_wmax_cs` doar după `-csw` pe placă.

## Sesiunea 369 — 4 decembrie 2026, ~22:10–22:20 (ora României), în cloud, FĂRĂ placă — **planul C-169 §75: programele pe rânduri (`ln_fwd_q8`, `q8_rows`) cu un warp pe rând, aceiași biți; scris înainte de cod**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:30), l-am pus `ocupat`. Din hub: os-588 încă nerulat pe placă (niciun rezultat nou după
os-582) → ramura „fără placă” a cozii C-157; `-DSCALE` pe `q8_wmax_cs` așteaptă `-csw` pe placă → piesa următoare din profilul os-579.

| Ce | Rezultat | Stare |
|---|---|---|
| Cât de încet merg azi | `ln_fwd_q8` 21,3 MB pe lansare la 348 GB/s; `q8_rows` 59,0 MB pe strat la 384 GB/s (1b / copiile: 530–560) | CALCUL (T396a) **PASS** |
| De ce | un bloc de 256 fire pe un rând de 3 KiB, 6 bariere pe rând (listarea), ≤ 6 rânduri în zbor pe SM | DEDUS ~65 % (T396b) |
| Planul | un warp pe rând, rândul în registre, fără barieră / memorie comună; aceeași ordine a fiecărei sume (T396c), q împachetat prin shuffle (T396d) | scris |
| Predicții V1–V6 | V4 `ln_fwd_q8` 61 → 45–51 µs, V5 `q8_rows` 154 → 121–132 µs pe strat; pasul −0,53…−0,75 ms (bandă −0,35…−0,9), V6 aceleași numere 90 % | scrise înainte de cod (T396e **PASS**) |
| Suita | testul nou + fmt + clippy (`-D warnings`) curate; fără cod de bibliotecă | PASS |
| Pe placă | — | **NOT TESTED** |

Următorul pas: comparațiile de pe placă au întâietate când rulează (os-588: `-cst`, `-csw`, `-lns`, `--proba-gol-lansari`; apoi D3,
`--pas-q8-pp`, `--pas-q8-wsf` / `-wsu`); fără ele: codul §75 — `ln_fwd_q8_w` și `q8_rows_w` (NAK, V1 pe listare, V2–V3 în SIMULARE),
`finish_rows_w`, nota pentru OS cu `--pas-q8-rw`.

## Sesiunea 368 — 4 decembrie 2026, ~21:10–21:40 (ora României), în cloud, FĂRĂ placă — **C-169 §74: W3 pentru (F) — `finish_wsf` + zona contoarelor; −49 QMD pe pas în SIMULARE / CALCUL → PREDARE `--pas-q8-wsf`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (20:43), l-am pus `ocupat`. Din hub: os-588 publicat, dar încă nerulat pe placă (niciun
rezultat nou după os-582) → ramura „fără placă” a cozii: W3 pentru F.

| Ce | Rezultat | Stare |
|---|---|---|
| `Plan::wsf_area` | zona contoarelor: greutăți + o regiune pe formă de pereche (împărțite); #513 8 448 B (lot 2) / 9 472 B (lot 6), 5 regiuni | **PASS** (CALCUL, T395b) |
| `finish_wsf` | `q8_wmax` + `q8_wscale` → `q8_wmax_sc` (cbuf + adresa contoarelor la 0x718, QMD: doar adresa + registrele), `q8_wscale` scos din listă | **PASS** |
| Model `q8_wmax_sc` (gpu-sim) | citea parțialele tuturor fâșiilor → „memorie nemapată” pe zonă proaspătă; acum doar cele 128 de coloane ale fâșiei | reparat, T393a–f PASS |
| W3 pentru F (T395a) | modelul mic 5 pași, −9 / −1 QMD: pierderi, gradient, greutăți, copii int8 bit cu bit; contoarele scrise o dată | **PASS (SIMULARE)** |
| W3 pentru F (T395b) | #513 lot 2 și 6: 583 → 534 QMD; restul zonei neatins; refuzurile nu ating zona | **PASS (CALCUL)** |
| W4–W6 (placa) | — | **NOT TESTED** |
| Nota pentru OS | `integration/cyber-universe/C-169_S72_q8-wsf.md` (`--pas-q8-wsf`, în locul lui `-wsu`) | predat |
| Suita locală | fmt + clippy (`-D warnings`) + build `no_std` curate; `nvidia-ga104` 588 + `gpu-sim` 19 PASS; T391e–f, T393, T394, T395 PASS; restul probelor lente le termină CI | PASS |

Următorul pas: comparațiile de pe placă au întâietate când rulează (os-588: `-cst`, `-csw`, `-lns`, `--proba-gol-lansari`; apoi D3,
`--pas-q8-pp`, `--pas-q8-wsf` / `-wsu`); fără ele: `-DSCALE` pe `q8_wmax_cs` așteaptă `-csw` pe placă → altă piesă din coada C-157
(de ales din profilul os-579 după `-wqa`).

## Sesiunea 367 — 4 decembrie 2026, ~20:10–21:15 (ora României), în cloud, FĂRĂ placă — **C-169 §73: programele `q8_wscale_u` (U) și `q8_wmax_sc` (F, biletele pe fâșii) compilate și SIMULATE; (U) legat în pas → PREDARE `--pas-q8-wsu`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (19:50), l-am pus `ocupat`. Din hub: os-588 încă nerulat (CI 588 la verde ~20:00–20:45)
→ ramura „fără placă” a cozii: codul §72. Unealta NAK (Mesa 26.3.1) reconstruită în container (2 dependențe lipsă instalate).

| Ce | Rezultat | Stare |
|---|---|---|
| Programele vechi recompilate | `q8_wmax` / `q8_wscale` / `q8_wq` aceleași SHA-256; `q8_wmax.comp` fără `-DSCALE` = același SPIR-V | **PASS** (listare) |
| W1 (U) `q8_wscale_u` | prima formă: doar 2 citiri înainte de `fmnmx` (NAK le-a mutat) → **RATAT**; forma „cu o tură înainte”: 8 citiri în zbor, 32 registre | îndeplinit la a doua încercare |
| W1 (F) `q8_wmax_sc` | 32 registre, 4 096 B, 0 locală; `bar.sync` → `membar.gpu` → 2 × `atom.add` (firul 0); după a doua barieră `membar.gpu` + `cctl`, citiri `strong.gpu` | **PASS** (listare) |
| W2 (T393a–f) | U și F = `q8_wmax` + `q8_wscale` bit cu bit (scări + copii int8), blocuri înainte / invers / amestecate, contoarele înapoi pe 0, aceeași zonă de 2 ori; contor murdar → alte scări; refuzuri fără scrieri; zonele #513 7 904 B | **PASS (SIMULARE)** |
| W3 pentru U (T394a–b) | `finish_wsu`: modelul mic 5 pași bit cu bit (9 / 1 lansări mutate), #513: 49 / 1 QMD mutate, doar adresa + registrele | **PASS (SIMULARE / CALCUL)** |
| W3 pentru F | `finish_wsf` + zona contoarelor în plan | **NOT TESTED** (de făcut) |
| W4–W6 (placa) | — | **NOT TESTED** |
| Nota pentru OS | `integration/cyber-universe/C-169_S72_q8-wsu.md` (`--pas-q8-wsu`) | predat |
| Suita locală | fmt + clippy (`-D warnings`) + build `no_std` curate; biblioteca 588 PASS; T393, T394, T385e, T391e, T392, T385b–d PASS; restul probelor lente le termină CI | PASS |

Următorul pas: comparațiile de pe placă au întâietate când rulează (os-588: `-cst`, `-csw`, `-lns`, `--proba-gol-lansari`; apoi D3,
`--pas-q8-pp`, `--pas-q8-wsu`); fără ele: W3 pentru F (`finish_wsf`, zona contoarelor, −49 QMD) și nota `--pas-q8-wsf`.

## Sesiunea 366 — 4 decembrie 2026, ~19:10–19:50 (ora României), în cloud, FĂRĂ placă — **planul C-169 §72: scara fără lansarea `q8_wscale` (−49 de lansări pe pas), scris înainte de cod**

Semnul `in-lucru/cyber-gpu.md` era `liber` (18:30), l-am pus `ocupat`. Din hub: nicio comparație nouă de pe placă (os-587 / os-588 nerulate
încă) → ramura „fără placă” a cozii: planul și predicțiile pentru `q8_wscale`.

| Ce | Rezultat | Stare |
|---|---|---|
| De unde vin cele 19,2 µs pe lansarea unei perechi | pornirea valului (8–9,5 µs) + lanțul celor 48 de citiri ale coloanei una după alta (listarea `q8_wscale`, blocul 20) | CALCUL + DEDUS (T392a) |
| (A) scara făcută de `q8_wq` | +1,85 GB citiți pe pas (fiecare scară de 12–48 de ori) → mai scump decât lansarea scoasă | **respinsă** (T392b, CALCUL) |
| (F) bilete pe fâșii în `q8_wmax` (`-DSCALE`) | ultimul bloc al fâșiei face scările, contorul înapoi pe 0; ≤ 8 KiB contoare; 591 → 542 lansări | plan (T392c) |
| (U) `q8_wscale_u` cu 8 citiri deodată | rezervă fără atomice | plan |
| Predicții W1–W6 | W4 (U) −0,3…−0,5 ms, W5 (F) −0,55…−0,80 ms, W6 aceleași numere 90 % | scrise înainte de cod (T392d **PASS**, CALCUL) |
| Suita locală | testul nou + fmt + clippy curate; fără cod de bibliotecă | PASS |

Următorul pas: codul (U) și (F) — NAK reconstruit, W1–W3 în SIMULARE, nota pentru OS cu `--pas-q8-wsu` / `--pas-q8-wsf`. Comparațiile de
pe placă au întâietate când rulează: os-587 (`-csw`, `-lns`, `--proba-gol-lansari`), apoi D3 și `--pas-q8-pp`.

## Sesiunea 365 — 4 decembrie 2026, ~17:10–18:35 (ora României), în cloud, FĂRĂ placă — commit cod `f6c6318` — **programul persistent `mm_s8_v9n_nt_rs_pp` (C-169 §70–§71): compilat, aceiași biți în SIMULARE, legat în pas cu `finish_pp`; gata de probă pe placă**

Semnul `in-lucru/cyber-gpu.md` era `liber` (16:27), l-am pus `ocupat`. Din hub: nimic nou rulat pe placă de la os-582 (OS: CI 584 roșu doar pe
timp, CI 587 cu `-csw` / `-lns` / `--proba-gol-lansari` în lucru, os-587 ~18:45–19:15) → punctul următor al cozii: codul `-DPERSIST` + R1–R3 (§70). Unealta NAK (Mesa 26.3.1) reconstruită în
container (~25 min).

| Ce | Rezultat | Stare |
|---|---|---|
| Sursa `-DPERSIST` | corpul plăcii mutat în `tools/nak/mm_s8_v9_tile.glsl` (inclus o dată azi, de 6 ori cu `-DPERSIST`); **cele 12 programe vechi din aceeași sursă: aceleași SHA-256** | **PASS** (listare) |
| Forma programului | 3 încercări pe listare: bucla în buclă = 260 instr. / felie (131 copieri); o buclă plată = 182 / 67; **6 runde una după alta = 6 bucle K de 117–128 instr.**, 32 `imma` fiecare | CALCUL (listare NAK) |
| R1 | **160 de registre** (prezis ≤ 128 → RATAT), dar tot **3 blocuri pe SM** (T391d); 0 memorie locală; 100 080 B; cel mult 864 de plăci (mai mult → rămâne pe `_rs`) | parțial |
| R2 (programul singur) | = `_rs` bit cu bit pe 1 / 6 / 144 / 216 / 864 de plăci, cu și fără bias; refuzurile nu scriu (T391a–c) | **PASS (SIMULARE)** |
| R3 (pasul) | modelul mic 5 pași peste `-wqa -cst -csw -lns`: aceiași biți, 84 = 84 QMD (T391e); #513 lot 2 / 6: **96** de produse mutate, 414 QMD, în QMD doar adresa / registrele / grila (T391f) | **PASS (SIMULARE / CALCUL)** |
| R4 / R5 (placa: −0,4…−1,0 ms) | — | **NOT TESTED** |
| Nota pentru OS | `integration/cyber-universe/C-169_S70_mm-s8-pp.md`: rândul de probă D3 + opțiunea `--pas-q8-pp` | predat |
| Suita locală | format + clippy (`-D warnings`) + build `no_std` curate; 182 de binare de test PASS, 0 FAIL; din fișierul mare al pasului T391e/f, T385e, T386g și testele până la T346 PASS; cele 9 fișiere care ating `mm_s8_v9*` PASS (51); restul probelor lente (~1 h pe 2 nuclee) le termină CI | PASS |

Următorul pas: rândul D3 (probă) și apoi `--pas-q8-pp` când rulează OS-ul (comparația are întâietate); `-cst` / `-csw` / `-lns` din
nou după legarea `mark_cst` (os-583); `--proba-gol-lansari` de comparat când rulează; candidat de plan: scara lui `q8_wscale` făcută
de `q8_wq` (~0,9 ms pe pas).

## Sesiunea 364 — 4 decembrie 2026, ~16:10–16:50 (ora României), în cloud, FĂRĂ placă — **proba `--mm-s8-desparte` (os-582) comparată: partea fixă a lui `mm_s8_v9n_nt_rs` e pornirea valurilor (D2 8–9,5 µs pe val), nu scrierea → planul programului persistent (§70)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Din hub: rândul `--mm-s8-desparte` a rulat pe placă (ciclul 15:43,
`gpu-jurnal-445`) → punctul 2 al cozii (comparația) are întâietate. `-cst` / `-csw` / `-lns` așteaptă legarea `mark_cst` la OS.

| Ce | Rezultat | Stare |
|---|---|---|
| Seturile mici ale probei | D0 aceiași biți pe 7 / 7, D2 C neatins pe 2 / 2 | **MĂSURAT** pe placă (PASS) |
| M3 (D0 × 12 = 11,6–12,6 ms) | 12,864 ms (+0,26 peste bandă, +8,5 % față de profilul din pas); fiecare formă −7…+11 % de model | suma RATAT puțin; formele CONFIRMAT |
| M4 (D1 × 12 ≈ 4,0 ms, 2,6–5,5) | 3,17 ms; 13,3–15,0 µs pe val | **CONFIRMAT** |
| M5 (scrierea ~9 µs pe val, 5–13) | 5,0 µs (900 GB/s „aparent” → o parte se ascunde deja) | **RATAT** (marginea de jos) |
| Modelul refăcut | 1,45 µs pe felie·val (bucla la 54 % din vârf), 12,5 µs fix pe val → 2,86 ms fix pe pas | CALCUL pe MĂSURAT (T390) |
| Regula §63 | ramura (2): D2 ≥ 8 µs pe val pe toate formele → programul persistent; plafon 132 × 11,1 µs = 1,46 ms | T390 **PASS (CALCUL)** |
| Planul `mm_s8_v9n_nt_rs_pp` | §70: R1–R5 scrise înainte de cod (R4 probă −0,4…−1,0 ms, R5 pas −0,4…−1,0 ms, sigur 30 %) | plan |
| Nota pentru OS | `integration/cyber-universe/C-157_OS582_mm-s8-desparte.md`: citit, nimic de legat, rândul nu mai trebuie rulat | predat |
| Suita locală | `cargo test` pe testul nou + fmt + clippy curate; restul neschimbat (fără cod de bibliotecă) | PASS |

Următorul pas: codul `-DPERSIST` + R1–R3 în SIMULARE (§70), apoi PREDARE cu rândul de probă D3 și opțiunea de pas; rândurile
`-cst` / `-csw` / `-lns` din nou după ce OS-ul leagă `mark_cst`; `--proba-gol-lansari` de comparat când rulează.

## Sesiunea 363 — 4 decembrie 2026, ~15:10–16:20 (ora României), în cloud, FĂRĂ placă — **os-579 comparat: `-wqa` −2,62 ms (record 42 202 simb/s); rândul `-cst` oprit de nota noastră (profilul cu capul v10) → remediu `mark_cst` + `apply_cst_marks`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (14:52), l-am pus `ocupat`. Din hub: os-579 rulat pe placă (`-wqa` 13:39–14:11, `-cst`
14:44–15:00) → punctul 2 al cozii (comparația) are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| os-579 `--pas-q8-wqa` (3 rânduri, aceeași pornire) | 72,792 ms față de martorii 75,409 / 75,422 → **−2,62 ms**, 42 202 simb/s (107,9 % din Windows + PyTorch); aceleași 10 pierderi; 687 → 591 lansări; rotunjirile −2,67 ms, restul zgomot; perechile ~462 GB/s | **MĂSURAT** pe placă; T389 **PASS (CALCUL)** |
| Predicțiile §56 | L3 CONFIRMAT, L4 CONFIRMAT (în jumătatea de sus), L5 RATAT (`q8_wscale` ~19,2 µs pe lansare, prezis ≤ 15), profilul exact | judecate |
| Hotărârea | `-wqa` implicit sub `-wq` (regula ≥ 0,8 ms) | DEDUS (= centrul) |
| os-579 `--pas-q8-cst` (15:00) | oprit înainte de primul pas: `profil: v10 cu alt numar de lansari decat profilul`; `colsum_tab` nerulat, nimic stricat | **MĂSURAT** (jurnalul 442) |
| Cauza | nota noastră `C-173_1a2_q8-cst.md` cerea `with_cst` direct pe `from_mixed`; cu capul v10 (implicit) felurile `with_v10*` socotesc lista dinainte de `finish_cst`; la fel ar fi oprit `-csw` / `-lns` | CALCUL (T388a reproduce mesajul) |
| Remediul: `StepProfile::mark_cst` + `apply_cst_marks` (doar adăugare) | T388: lanțul OS pe #513 lot 2 / 6 (cap f16 + `-wqa` + `-cst` ± `-csw` / `-lns`) → 487 / 439 / 415 / 463 nume = QMD-uri; `colsum_tab` și `ln_back_res_cs` pe QMD-urile lor; fără v10 = funcțiile vechi | **PASS (CALCUL)** |
| Nota pentru OS | `integration/cyber-universe/C-157_OS579_cst-profil.md`; nota veche marcată CORECTAT | predat |
| Suita locală (`tools/check.sh`) | vezi rândul de commit | PASS |

Următorul pas: rândurile `-cst`, `-csw`, `-lns` din nou după ce OS-ul leagă profilul cu marcaje (nimic nou pe placă față de notele
lor); `--mm-s8-desparte` și `--proba-gol-lansari` de comparat când rulează; candidat de plan: scara lui `q8_wscale` făcută de `q8_wq`
(~0,9 ms pe pas, plan + predicții înainte de cod).

## Sesiunea 362 — 4 decembrie 2026, ~13:10–14:30 (ora României), în cloud, FĂRĂ placă — **C-173 3a: golul dintre lansări — înregistratorul nu merită (`kl` 1,44 µs pe placă), proba invalidărilor `--proba-gol-lansari` gata de legat (SIMULARE); CI reparat**

Semnul `in-lucru/cyber-gpu.md` era `liber` (12:53), l-am pus `ocupat`. Din hub: os-579 publicat, încă nerulat pe placă → nimic de
comparat. Am luat cererea OS rămasă fără răspuns din C-173 (`idei/2026-12-03-cyber-universe-c173-inregistrator.md`: „programul gol,
cu predicția scrisă înainte”). Plan + predicții P1–P5 urcate înainte de cod (`c5b3389`, `docs/C-173_3a_GOLUL_LANSARILOR.md`).

| Ce | Rezultat | Stare |
|---|---|---|
| Golul pe placă, din jurnalele existente (T387a, `tools/golul/kl_din_jurnale.py`) | `kl` (16 × `add64` + înregistrare cu WFI): mediana **1 440 ns**, 266 / 268 seturi ≤ 1 500 ns | **CALCUL** pe jurnale de pe placă |
| Răspunsul pentru 3a | sub pragul OS de 2 µs → **înregistratorul nu se face** | DEDUS |
| Diferența nelămurită | în pas lansările mici ~4,7–5 µs (`copy_b128`, `mm_train`) față de 1,44 → ipoteza: invalidarea completă dinaintea fiecărei lansări | DEDUS, de măsurat |
| Proba `encode_gap_probe` / `analyze_gap_probe` (G1 nimic / G2 ca pasul / G3 doar datele globale / G4 martor) | T387b: medianele modelului exact metoda în plus; T387c: seriile diferă doar prin cuvântul invalidării; T387d: refuzuri fără cifre | **PASS (SIMULARE)** |
| Nota pentru OS | `integration/cyber-universe/C-173_3a_proba-gol.md` (rândul `--proba-gol-lansari`, n = 64) | predat |
| CI roșu pe `0ff732d` | Z2 (`lint_c157_os467`): `ln_back_res_cs` = al 12-lea listing al uneltei vechi cu barieră în bloc nemarcat uniform (bucla rândurilor e uniformă în sursă) → testul îl numără explicit | reparat, **PASS** local |
| Suita locală | 1 626 PASS, 0 FAIL în primele 182 de binare de test (format, clippy `-D warnings`, build no_std curate); restul binarelor (probele lente pe modelul mic, neatinse de schimbare) le rulează CI | PASS |
| P1–P5 | rămân de judecat pe placă | NOT TESTED |

Următorul pas: comparațiile de pe placă (os-579 `-wqa` / `-cst`, apoi `--mm-s8-desparte`, `--pas-q8-csw`, `--pas-q8-lns`,
`--proba-gol-lansari`); după proba golului, dacă G2 − G3 ≥ 0,5 µs: pasul cu invalidarea doar a datelor globale.

## Sesiunea 361 — 4 decembrie 2026, ~12:10–12:55 (ora României), în cloud, FĂRĂ placă — **piesa rămasă „sumele LayerNorm”: `ln_back_res_cs` face și dγ / dβ pe drum, gata de legat (`--pas-q8-lns`), aceiași biți în SIMULARE, −24 lansări pe pas**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:52), l-am pus `ocupat`. Din hub: os-579 (`-wqa` + `-cst`) încă la OS (CI 579),
`--mm-s8-desparte` și `--pas-q8-csw` nerulate → nimic de comparat; am luat piesa „sumele LayerNorm, de socotit”. Socoteala, planul și
predicțiile N1–N6 scrise și urcate înainte de cod (`4f1682a`, `docs/C-169_PAS_8BITI_PLAN.md` §67); rezultatul §68; pentru OS
`integration/cyber-universe/C-169_S67_q8-lns.md`. Ambele unelte NAK reconstruite în container (26.3.1 și 25.0.7).

| Ce | Rezultat | Stare |
|---|---|---|
| Socoteala (T386b–d) | `ln_back_res` 81,5 µs (463 GB/s), suma LayerNorm ~43,8 µs; lipite: −0,45…−1,03 ms pe pas la lot 6 (plafon 1,05); lot 2 ±0,4 | **CALCUL** |
| N1 sumele LayerNorm = intrările lui `ln_back_res` de dinainte (T386a) | 24 + 1 (`ln_back` final), la +1, nimic între | **CONFIRMAT** (CALCUL) |
| N2 listarea NAK 25.0.7 | aceleași instrucțiuni ca `ln_back_res` (dx) și `colsum_part` (sume); 64 B comună, 0 locală; referințele recompilate = aceleași SHA-256; **53 registre** (prezis ≤ 40) | **CONFIRMAT** la instrucțiuni, registrele RATAT (fără urmare) |
| N3 programul singur (T386e–f) și modelul mic 5 pași peste `-wqa -cst -csw` (T386g) | dx, p0, p1, pierderi, gradient, greutăți, copii int8 bit cu bit; refuzurile nu scriu | **CONFIRMAT** (SIMULARE) |
| N4 #513 (T386h) | 438 → **414** QMD fără cap peste `-csw` (446 → 422 cu capul), 486 → 462 fără `-csw`; fără VRAM nou | **CONFIRMAT** |
| N5–N6 (placa: aceleași numere; pasul −0,5…−1,1 ms) | — | **NOT TESTED** |
| Verificări | T386a–h PASS; T385e PASS (regresie); `nvidia-ga104` lib (587) + `gpu-sim` lib (19) PASS; format, clippy (`-D warnings`) pe tot spațiul de lucru, build `no_std` curate. Suita întreagă o rulează CI | **PASS** |

**Ce e nou pentru placă:** un program mic (`ln_back_res_cs` 5 520 B, SHA-256 `3d3459dd…2b88a314`, nerulat), prin rândul
`--pas-q8-lns` (după `-cst`); fără VRAM nou, fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (os-579: `-wqa` L3–L5, `-cst` C4–C5; `--mm-s8-desparte` M3–M5; `--pas-q8-csw`
K5–K6; `--pas-q8-lns` N5–N6) au întâietate. Fără ele, din lista „piese rămase” nu mai e nimic socotit care să nu ceară placa: programul
persistent pentru `mm_s8_v9n_nt_rs` așteaptă proba `--mm-s8-desparte` (regula §63).

## Sesiunea 360 — 4 decembrie 2026, ~11:10–11:20 (ora României), în cloud, FĂRĂ placă — **piesa rămasă „sumele pe coloane, prima trecere”: cele 48 de sume bias lipite în `q8_wmax` al perechilor, gata de legat (`--pas-q8-csw`), aceiași biți în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (10:35), l-am pus `ocupat`. Din hub: os-579 (`-wqa` + `-cst`) încă în CI, `--mm-s8-desparte`
nelegat în Release → nimic de comparat; am luat următoarea piesă din „piese rămase” (`colsum_part`, „de socotit”). Plan + predicțiile
K1–K6 scrise și urcate înainte de cod (`1350a84`, `docs/C-169_PAS_8BITI_PLAN.md` §65); rezultatul §66; pentru OS
`integration/cyber-universe/C-169_S65_q8-csw.md`. Unealta NAK 26.3.1 reconstruită în container.

| Ce | Rezultat | Stare |
|---|---|---|
| K1 sumele bias = dY-ul perechilor (T385a) | 48 ↔ 48, la +2 poziții după dX, nimic nu scrie dY între; bias 1,02 GB / LayerNorm 0,47 GB din `colsum_part` | **CONFIRMAT** (CALCUL) |
| K2 listarea NAK 26.3.1 | `q8_wmax_cs` 24 registre, 4 096 B comună, 0 locală, suma = `fadd.ftz` în ordine, 0 FFMA; `q8_wscale_h` 24 / 0 / 0; `q8_wmax` / `q8_wscale` recompilate = aceleași SHA-256 | **CONFIRMAT** |
| K3 programele singure (T385b–c) și modelul mic 5 pași peste `-wqa -cst` (T385e) | scări, copii int8, pierderi, gradient, greutăți bit cu bit; sumele parțiale = `colsum_part` bit cu bit; refuzurile nu scriu | **CONFIRMAT** (SIMULARE) |
| K4 #513 (T385f) | 486 → **438** QMD fără cap (494 → 446 cu capul), lot 2 și 6; H 32 / 56; zona 1,22 MB la lot 6 (prezis ≤ 1 MB) | **CONFIRMAT** (lansări), zona puțin peste |
| K5–K6 (placa: aceleași numere; pasul −1,4…−2,3 ms) | — | **NOT TESTED** |
| Verificări | T385a–f PASS; `nvidia-ga104` lib (586) + `gpu-sim` lib (19) + T368 / T376a / T379a PASS; format, clippy (`-D warnings`) pe crate-urile atinse, build `no_std` curate. Suita întreagă o rulează CI | **PASS** |

**Ce e nou pentru placă:** două programe mici (`q8_wmax_cs` 5 104 B SHA-256 `82689bfd…a59cc5`, `q8_wscale_h` 3 264 B `a773cb5e…b78306`,
nerulate), ~1,2 MB VRAM, 6 KiB de tabele — prin rândul `--pas-q8-csw` (după `-wqa` și `-cst`). Fără registre ale plăcii, fără firmware.
Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (os-579: `--pas-q8-wqa` L3–L5, `--pas-q8-cst` C4–C5; apoi `--mm-s8-desparte`
M3–M5, apoi `--pas-q8-csw` K5–K6) au întâietate. Fără ele: piesele rămase sunt mici sau cer placa (sumele LayerNorm ~1,1 ms — aceeași
problemă de ordine în `ln_back_res`, de socotit; programul persistent doar după proba `--mm-s8-desparte`).

## Sesiunea 359 — 4 decembrie 2026, ~10:10–10:30 (ora României), în cloud, FĂRĂ placă — **§63 pasul 2: programul de probă `mm_s8_v9n_nt_rs_ns` (D2 din `--mm-s8-desparte`) gata de legat; M1 și M2 confirmate**

Semnul `in-lucru/cyber-gpu.md` era `liber` (09:30), l-am pus `ocupat`. Din hub: os-577 (`--pas-q8-wqa`) și `--pas-q8-cst` încă
nerulate pe placă → nimic de comparat; am luat §63 pasul 2. Unealta NAK 26.3.1 reconstruită în container (~10 min). Rezultatul:
`docs/C-169_PAS_8BITI_PLAN.md` §64; pentru OS `integration/cyber-universe/C-169_S63_mm-s8-desparte.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| M1 `_ns` cu santinela probei nu scrie nimic; cu santinela = un element scrie exact elementele acelea, cu biții lui `_rs` (T384a–b) | 128×64×64 și 256×192×192, cu și fără bias: C neatins / exact elementele potrivite | **CONFIRMAT** (SIMULARE) |
| M1 fără `-DNOSTORE` aceleași SHA-256 | `_rs`, `v9_nt_rs`, `v9n_nt`, `_rs_res`, `_rs_pf` recompilate: octeți și listări neschimbate | **CONFIRMAT** |
| M1 refuzuri (T384c) | `cbuf_rs_ns` refuză ce refuză `fits_rs`; programul refuză scările lipsă / blocul greșit, C neatins | **CONFIRMAT** (SIMULARE) |
| M2 listarea (`tools/nak/compara_ns_s8.py`) | 128 registre; bucla K aceleași 127 instrucțiuni (32 `imma`); aceleași 256 op. virgulă mobilă; 16 × b128 → 64 × b32 condiționate; capătul fără scrieri 788 → 1 058 instr. pe fir (zone `bssy`/`bsync` în plus) → D1 − D2 subestimează scrierea cu ≤ ~0,4 µs pe val | **CONFIRMAT** (CALCUL), cu nuanța scrisă |
| M3–M5 (placa: D0 suma 11,6–12,6 ms; D1 × 12 ~4,0 ms; D1 − D2 ~9 µs pe val) | — | **NOT TESTED** |
| Verificări | T384 (5) PASS; `nvidia-ga104` lib (586) + `gpu-sim` lib (19) + T323/T326 (15) + T336 + T383 PASS; format, clippy (`-D warnings`) pe crate-urile atinse, build `no_std` curate. Suita întreagă (~2 h) o rulează CI (în lucru la push) | **PASS** |

**Ce e nou pentru placă:** programul de probă `mm_s8_v9n_nt_rs_ns` (26 640 B, SHA-256 `646e2173…ad1c35d2`, nerulat) prin rândul
`--mm-s8-desparte` — nu intră în pas. Fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8-wqa` os-577, `--pas-q8-cst`, apoi `--mm-s8-desparte`) au
întâietate; fără ele, punctul următor din coadă (planul §63: programul persistent se socotește doar după citirea probei — nu
înainte).

## Sesiunea 358 — 4 decembrie 2026, ~09:10–09:30 (ora României), în cloud, FĂRĂ placă — **os-576 a doua serie: v5 confirmat peste `-wq` (75,381 ms = 40 752 simb/s, record); studiul lui `mm_s8_v9n_nt_rs`: proba de despărțire și predicțiile scrise**

Semnul `in-lucru/cyber-gpu.md` era `liber` (08:20), l-am pus `ocupat`. Din hub: centrul a pornit la 08:17 confirmarea lui v5 peste
`-wq` (ciclurile 08:29 / 08:45 / 09:01: martor / `-v5` / martor, aceeași construcție ca os-576) → comparată întâi. Nota:
`docs/C-157_OS576.md` §4; pentru OS `integration/cyber-universe/C-157_OS576b_v5-confirmat.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Aceleași numere (T382a) | aceleași 10 pierderi și norme pe cele 3 rânduri, 687 lansări | **CONFIRMAT** (MĂSURAT) |
| Martorul `-wq` 75,8–76,2 ms (nota os-571) | 76,176 / 75,992 ms | **CONFIRMAT** (MĂSURAT) |
| `-wq` + `-v5` ~75,6 ms (nota os-576) | **75,381 ms = 40 752 simb/s (103,7 % din Windows + PyTorch)**; −0,703 ms față de media martorilor; dS 5 851 µs (= prima serie) | **CONFIRMAT, în bine** |
| Studiul `mm_s8_v9n_nt_rs` (plan §63, T383, înainte de cod) | 1,0 T op pe pas = 84 TOPS (44 % din vârf); modelul: 3,74 ms fix (19 valuri × 12) + 8,78 bucla; scrierile lui C 1,02 GB ≈ 1,9 ms; proba `--mm-s8-desparte` (D0 forma întreagă / D1 K = 64 / D2 `_ns` fără scrieri), predicții M1–M5 și regula de citire | **CALCUL** (plan) |
| Verificări | T382 (4) + T383 (4) PASS; format, clippy (`-D warnings`) pe teste curate; fără cod de bibliotecă schimbat; suita întreagă o rulează CI | **PASS** |

**Ce e nou pentru placă:** nimic acum. Proba propusă la §63 ar aduce un program de probă (`mm_s8_v9n_nt_rs_ns`), încă nescris.

**Pasul următor:** comparațiile `--pas-q8-wqa` (os-577, după CI) și `--pas-q8-cst` au întâietate; fără ele, §63 pasul 2: programul
de probă `_ns` (`-DNOSTORE`) + M1 / M2 în SIMULARE și pe listare, apoi nota pentru OS cu rândul `--mm-s8-desparte`.

## Sesiunea 357 — 4 decembrie 2026, ~08:10–08:20 (ora României), în cloud, FĂRĂ placă — **os-576 comparat: dS pe `v5` −0,51 ms (implicit), `v6` mai lent (renunțat, treapta B nu se mai face); piesa „rotunjirile înainte” socotită: nu merită rând**

Semnul `in-lucru/cyber-gpu.md` era `liber` (07:45), l-am pus `ocupat`. Din hub: **os-576 rulat pe placă** (martor v4 / `--pas-atentie-v5`
/ `--pas-atentie-v6`, ciclurile 07:29 / 07:45 / 08:01, lot 6) → comparat întâi. Nota: `docs/C-157_OS576.md`; plan atenție §9; pentru OS
`integration/cyber-universe/C-157_OS576_attn-v5.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Aceleași numere (T380a) | aceleași 10 pierderi și norme pe cele 3 rânduri, 828 lansări | **CONFIRMAT** (MĂSURAT) |
| A1-3 (v5): dS 5,5–6,1 ms, pasul −0,3…−0,9 | dS 6 363 → **5 851 µs**; pasul 77,689 → **77,380 ms (−0,31)** | **CONFIRMAT** (MĂSURAT) |
| A2-3 (v6): dS −0,3…−1,3 ms față de v5 | dS **6 987 µs (+1,14 ms)**, pasul 78,545 ms | **RATAT** (în rău) |
| Hotărârea (regula scrisă înainte) | v5 implicit sub `--pas-q8` / `--pas-v10`; v6 renunțat; treapta B nu se mai face | — |
| Piesa „rotunjirile înainte” (24 × `q8_rows`, T381, plan §62) | 0,71 GB / ~1,7 ms pe pas; lipirea în programul care scrie A imposibilă cu aceiași biți; A în f32 pierde; plafon ~0,35 ms → fără rând | **CALCUL** |
| Verificări | T380 (4) + T381 (3) PASS; format, clippy (`-D warnings`) curate pe ele; fără cod de bibliotecă schimbat (CI rulează restul) | **PASS** |

**Ce e nou pentru placă:** nimic. Nimic nu a rulat pe placă din această sesiune.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8-wqa`, apoi `--pas-q8-cst`) au întâietate; fără ele, piesa rămasă
`mm_s8_v9n_nt_rs` (11,9 ms, ~84 TOPS ≈ 44 % din vârful int8 al plăcii, DEDUS) — întâi studiul de unde se pierde, cu predicții.

## Sesiunea 356 — 4 decembrie 2026, ~07:10–07:50 (ora României), în cloud, FĂRĂ placă — **os-571 comparat: `--pas-q8-wq` −2,06 ms (40 457 simb/s, record), implicit; C-173 (1a) pasul 2 (`colsum_tab`, a doua trecere a sumelor într-o lansare) gata de legat, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:46), l-am pus `ocupat`. Din hub: **os-571 rulat pe placă** (`--pas-q8-wq`, 3 rânduri) →
comparat întâi (au întâietate). os-576 (`--pas-atentie-v5` / `-v6`) a pornit la 07:12; la 07:30 doar primul martor (77,689 ms) era în hub.

| Ce | Rezultat | Stare |
|---|---|---|
| os-571 B5 aceleași numere (`docs/C-157_OS571.md`, T377) | aceleași 10 pierderi și norme pe 3 rânduri; 828 → 687 lansări | **CONFIRMAT** (MĂSURAT) |
| os-571 B4 (etapa 2,0–2,8 ms, pasul −0,7…−1,6) | etapa `q8` 3 577 → **1 631 µs**, pasul **−2,062 ms** (75,931 ms = **40 457 simb/s**, 103,4 % din Windows); ~530 GB/s = 95 % din minim | **RATAT în bine** (MĂSURAT) |
| Hotărârea (regula §51) | `--pas-q8-wq` implicit sub `--pas-q8` (nota `integration/cyber-universe/C-157_OS571_q8-wq.md`) | — |
| C-173 (1a) pasul 2 plan (§59, `bf5d16c`, înainte de cod) | a doua trecere a celor 98 de sume pe coloane (3–12 blocuri pe lansare, 1,35 ms) într-o singură lansare `colsum_tab` înaintea lui `gnorm`; prezis −0,9…−1,3 ms | scris |
| C1 #513 (CALCUL) | 98 intrări, 474 blocuri, 26,7 MB parțiale la lot 6, −97 lansări | **CONFIRMAT** (CALCUL) |
| C2 listare NAK 26.3.1 | 24 registre, 0 memorie comună / locală, `fadd.ftz` fără FFMA | **CONFIRMAT** |
| C3 programul singur (SIMULARE, T378) | = câte un `colsum` bias pe intrare, bit cu bit, pe 8 intrări cu valori de margine; refuzurile nu scriu | **CONFIRMAT** (SIMULARE) |
| Partea (b) legarea în pas (§61, T379) | `q8_train::{cst_area, finish_cst}`, `StepProfile::with_cst` (doar adăugări); #513: 98 intrări, 474 blocuri, **687 → 590** QMD (591 → 494 cu `-wqa`), zona 26,72 MB la lot 6 | **CONFIRMAT** (CALCUL) |
| C3 pe pas (modelul mic 5 pași) | pierderi, gradient, greutăți, copiile int8 = pasul cu 1b **bit cu bit**; refuzurile nu ating zona | **CONFIRMAT** (SIMULARE) |
| C4 aceleași numere pe placă / C5 pasul −0,9…−1,3 ms | nota pentru OS `integration/cyber-universe/C-173_1a2_q8-cst.md` (`--pas-q8-cst`) | **NOT TESTED** |
| Verificări | T377 (4) + T378 (4) + T379 (2) + T376 (2) + `gpu-sim` + biblioteca `nvidia-ga104` (586) + `sim_colsum_part` PASS; format, clippy (`-D warnings`) pe tot spațiul de lucru, build `no_std` curate. Rularea întreagă (~2 h) n-am repetat-o: biblioteca nu s-a schimbat în afara modulului nou; CI o face | **PASS** |

**Ce e nou pentru placă:** programul `colsum_tab` (1 520 B, SHA-256 `ae2e021d…81f7c1c0`, nerulat), ~27 MB VRAM, un tabel de 3 KiB —
prin rândul `--pas-q8-cst`. Fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (os-576 `-v5` / `-v6`, apoi `-wqa`, `-cst`) au întâietate; fără ele, următoarea
piesă din „piese rămase”: rotunjirile activărilor înainte (`q8_rows` 24 × X, ~1,7 ms) lipite în LayerNorm (plan + predicții întâi).

## Sesiunea 355 — 4 decembrie 2026, ~04:10–06:46 (ora României; verificarea completă ~2 h pe 2 nuclee), în cloud, FĂRĂ placă — **C-173 (1a) pasul 1: rotunjirile lui dY și X din fiecare pereche dX / dW pe cele trei programe ale lui 1b, gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (03:33), l-am pus `ocupat`. Din hub: niciun rând nou de pe placă (`--pas-q8-wq`,
`--pas-atentie-v5` / `-v6` nerulate; os-576 cu `-v6` în CI) → am luat C-173 (1a). Plan + predicțiile L1–L5 scrise și urcate înainte
de cod (`948fbb5`, `docs/C-169_PAS_8BITI_PLAN.md` §56); rezultatul §57; pentru OS `integration/cyber-universe/C-173_1a_q8-wqa.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| L1 lansările (#513 lot 2 și 6, CALCUL) | 48 de perechi (= S6); 679 → 583 QMD fără cap (**687 → 591** cu capul); `q8_rows` 72 → 24, `q8_colmax` / `q8_cols_t` 96 → 0, `q8_wmax` / `q8_wscale` / `q8_wq` 1 → 49; restul listei neschimbat; 5,41 → 4,66 GB pe pas | **CONFIRMAT** |
| L1 zona ≤ 14 MB | **20,0 MB** la lot 6 — planul a socotit cu lățimea 512 / 2 048 în loc de 768 / 3 072 (corectat în §57) | **RATAT** (CALCUL) |
| L2 modelul mic, 5 pași (SIMULARE) | pierderi, gradientul pasului 1, greutățile, copiile int8 = pasul cu 1b **bit cu bit**; 129 → 113 QMD; refuzurile nu ating zona | **CONFIRMAT** (SIMULARE) |
| L3 aceleași numere pe placă / L4 pasul −1,0…−3,5 ms / L5 `q8_wscale` ≤ 15 µs | — | **NOT TESTED** |
| T376 (2 teste) + `tools/check.sh` (format, clippy `-D warnings`, toate testele, build `no_std`) | 1 843 PASS, 0 FAIL (8 ignorate); curate. (Rularea întreagă a depășit limita de 2 h pusă de mine; ultimele 35 de fișiere de test + build-ul `no_std` rulate separat, toate PASS) | **PASS** |

**Ce e nou pentru placă:** niciun program nou — `q8_wmax` / `q8_wscale` / `q8_wq` (aceiași octeți ca la `-wq`) pe alte matrici, 48 de
tabele de 128 B, ~20 MB de VRAM. Fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8-wq`, `--pas-atentie-v5`, `--pas-atentie-v6`, `--pas-q8-wqa`) au
întâietate; fără ele C-173 (1a) pasul 2: planul + predicțiile pentru `colsum` / `colsum_part` (171 de lansări mici), înainte de cod.

## Sesiunea 354 — 4 decembrie 2026, ~01:10–03:35 (ora României), în cloud, FĂRĂ placă — **C-173 (2) treapta A2: `attn_back_tile0_tc_v6` (programul dS fără dP în memorie) gata de legat, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (00:30), l-am pus `ocupat`. Din hub: niciun rând nou de pe placă (os-571 cu `--pas-q8-wq`
e gata de test, nerulat; os-573 = `xent_r3` implicit, în CI) → am luat C-173 (2) treapta A2. Unealta NAK 26.3.1 refăcută în cloud
(~20 min). Note: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §8; pentru OS `integration/cyber-universe/C-173_A2_attn0-v6.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| v4, v5 recompilate cu unealta refăcută | aceiași octeți | **PASS** |
| A2-1 (SIMULARE): placa dP recalculată = cea de azi; dS = v5 bit cu bit | firele GLSL în Rust: produsul trecerii 2 citește exact cele 4 096 cuvinte ale trecerii 1 (31 de plăci, martorul negativ prins); 291 088 cuvinte scrise o dată (v5: 582 176 scrieri); dS necitit; modelul în ordinea lui v6 = modelul de azi bit cu bit; prin procesorul de comenzi = v5 pe tot bufferul; `tc16_v4` aceiași dQ/dK/dV; nealiniat refuzat | **CONFIRMAT** (SIMULARE) |
| A2-2 listare (≤ 128 registre, ≤ 34 KiB, 0 locală) | **56 registre** (= v4), 33 792 B, 0 locală; 32 `hmma` (2× v5), 24 citiri / **4 scrieri** de 128 biți (v5: 28 / 12) | **CONFIRMAT** |
| A2-3 placa (programul dS −0,3…−1,3 ms față de v5; aceleași numere) | — | **NOT TESTED** |
| T374 (6 teste) + 4 teste în modul; `tools/check.sh` (format, clippy `-D warnings`, toate testele, build `no_std`) | 1 841 PASS, 0 FAIL (8 ignorate); format, clippy, build `no_std` curate | **PASS** |

**Presupunere rămasă:** circuitele plăcii dau aceiași biți de două ori pentru aceleași intrări și ordine — proba e rândul de pe placă.
**Socoteala (CALCUL):** 84,9 MB de dP nemutați pe strat la lot 6 (1,02 GB pe pas); în plus 51,9 MB citiți din nou pe strat (V, dO;
probabil din L2) și un produs pe placă.
**Ce e nou pentru placă:** un program, `attn_back_tile0_tc_v6` (19 904 B, SHA-256 `57f30783…44a1a919`), legat prin slotul lui v4,
rândul `--pas-atentie-v6`. Fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8-wq`, `--pas-atentie-v5`, `--pas-atentie-v6`) au întâietate; treapta B
doar după A2 pe placă (regula §4); fără rânduri noi: C-173 (1a) lipirea comenzilor mici.

## Sesiunea 353 — 3 decembrie 2026, ~22:12–00:40 (ora României; verificarea completă ~1 h 40 pe 2 nuclee), în cloud, FĂRĂ placă — **C-173 (2) treapta A1: `attn_back_tile0_tc_v5` (programul dS fără zerourile inutile) gata de legat, în SIMULARE; os-568 al treilea rând citit**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:23), l-am pus `ocupat`. Din hub: al treilea rând os-568 (martorul 77,90) și întrebarea
centrului „cauza diferenței față de predicție?” → răspuns în `docs/C-157_OS568.md` §4 (hotărârea neschimbată: `-pf` nu intră).
`--pas-q8-wq` încă nerulat → am luat C-173 (2) treapta A1. Unealta NAK 26.3.1 refăcută în cloud. Note: `docs/C-173_ATENTIA_PROPRIE_PLAN.md`
§7; pentru OS `integration/cyber-universe/C-173_A1_attn0-v5.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| os-568 al treilea rând (martorul 77,90) | media martorilor 78,045 → `-pf` −0,32 ms pe mediane, −0,185 din programe; cauza ratării = predicția (§2) | hotărârea **neschimbată** (nu intră) |
| v4 recompilat cu unealta refăcută | aceiași octeți (SHA-256 `0bbe619e…`) | **PASS** |
| A1-1 (SIMULARE): dS = v4 bit cu bit unde se citește, dreapta plăcii diagonale neatinsă, `tc16_v4` aceiași biți | firele GLSL: v5 scrie exact j < min(T, 64·(bx+1)); procesorul de comenzi: 291 088 cuvinte = v4, 153 600 neatinse (NaN păstrat); dQ/dK/dV identice; NaN la j ≤ i prins; nealiniat refuzat | **CONFIRMAT** (SIMULARE) |
| A1-2 listare (registre ±4, aceeași memorie comună, 0 locală) | 56 registre (= v4), 33 792 B, 0 locală, 28 citiri / 12 scrieri de 128 biți (v4: 16) | **CONFIRMAT** |
| A1-3 placa (dS 6,39 → 5,5–6,1 ms; pasul −0,3…−0,9 ms) | — | **NOT TESTED** |
| T373 (5 teste) + 4 teste în modul; `tools/check.sh` (format, clippy `-D warnings`, toate testele, build `no_std`) | 1 831 PASS, 0 FAIL (8 ignorate); format, clippy, build `no_std` curate | **PASS** |

**Ce e nou pentru placă:** un program, `attn_back_tile0_tc_v5` (18 816 B, SHA-256 `3dd861fd…20a7908b`), legat prin slotul lui v4
(`Attn0Programs::v4`), rândul `--pas-atentie-v5`. Fără registre ale plăcii, fără firmware. Nimic nu a rulat pe placă.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8-wq`, `--pas-atentie-v5`) au întâietate; fără ele C-173 (2) treapta A2
(`tile0_tc_v6`: dP nescris, recalculat în trecerea 2 — cod + SIMULARE + nota), apoi (1a) lipirea comenzilor mici.

## Sesiunea 352 — 3 decembrie 2026, ~21:14–21:22 (ora României), în cloud, FĂRĂ placă — **os-566 (c), os-567, os-568 comparate: `xent_r3` −0,314 ms, aceleași numere → implicit; `--pas-q8-dy` +2,94 ms (mai lent) → nu intră; `--pas-q8-pf` −0,185 ms din programe → nu intră; C-173 (2) planul atenției proprii scris**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:08), l-am pus `ocupat`. În hub veniseră 7 rânduri noi de pe placă (ciclurile 18:59–20:54)
→ comparațiile au întâietate (C-157 p.2). Note: `docs/C-157_OS567.md`, `C-168_V10_F16_PROPUNERE.md` §40, `C-169_PAS_8BITI_PLAN.md` §54,
`C-157_P2_COMPARATII.md`; pentru OS `integration/cyber-universe/C-157_OS567_r3-dy.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| H5 `xent_r3` pe placă (0,54–0,70 ms; pasul −0,19…−0,35) | 576 µs (martor 890); programul −0,314 ms; medianele 104,368 față de 104,903 / 105,056 | **CONFIRMAT** (MĂSURAT) |
| H6 aceleași 10 pierderi și norme | identice; 419 lansări pe ambele | **CONFIRMAT** (MĂSURAT) |
| Hotărârea §38 (> 0,25 ms) | `xent_r3` implicit sub `--pas-v10` în locul lui `xent_r` | cerută OS-ului |
| D5 `-rcm -dy` (−0,8…−2,3 ms) | +2,94 ms (81,005 față de 78,127 / 77,997); jumătatea dY ≈ +0,98 ms (DEDUS) | **RATAT** (mai lent) |
| D6 aceleași numere; D1 pe placă 828 → 732 | identice; 732 | **CONFIRMAT** |
| Hotărârea §46 (< 0,3 ms) | `-dy` nu intră; S6-B renunțat | — |
| os-568 G5 (benzile celor 4 programe `_pf`) / G6 (−1,0…−3,0 ms) | `_gelu` −239 µs, `_res` −53, `rs` +13, `_geluf` +94 → −0,185 ms; mediane 78,186 → 77,724 | **RATAT** |
| G7 aceleași numere | identice | **CONFIRMAT** |
| Hotărârea §48 (< 0,3 ms pe programe) | `-pf` nu intră (nota `docs/C-157_OS568.md`, §55; OS `C-157_OS568_q8-pf.md`) | — |
| C-173 (2): planul atenției proprii + predicțiile A1-1…B-3 (scrise înainte de cod; `docs/C-173_ATENTIA_PROPRIE_PLAN.md`, T372) | programul dS mută 245 MB pe strat pentru un produs (461 GB/s = 76 % din memorie); treptele A1 (fără zerourile de deasupra diagonalei), A2 (dP recalculat, nescris), B (dS niciodată în memorie, fără adunări atomice, aceiași biți); C (FlashAttention-2 întreg) nu e planificat; prezis Σ −0,9…−3,5 ms pe pas | plan (NETESTAT) |
| T370 (5) + T371 (3) + T372 (4) teste CALCUL, `cargo fmt --check`, clippy `-D warnings` pe ele | PASS, curate | **PASS** |

Observație: martorul din ciclul 18:59 s-a oprit după pasul 9 la 0x20 la 52 °C — cazul C-174 (legat de OS în P6-328, os-569).
**Ce e nou pentru placă:** nimic.

**Pasul următor:** `--pas-q8-wq` când rulează (are întâietate; al treilea rând os-568 doar ca informație); fără el C-173 (2)
treapta A1: `attn_back_tile0_tc_v5` (cod + NAK refăcut în cloud + SIMULARE + nota pentru OS), apoi (1a) lipirea comenzilor mici.

## Sesiunea 351 — 3 decembrie 2026, ~19:12–21:10 (ora României), în cloud, FĂRĂ placă — **C-173 (1b): copiile int8 ale tuturor greutăților în 3 lansări în loc de 144, gata de legat în SIMULARE; C-174 (a doua citire pentru 0x20 sub 60 °C) gata de legat**

Semnul `in-lucru/cyber-gpu.md` era `liber` (18:40), l-am pus `ocupat`. Al treilea rând os-566 (martorul, ciclul 18:26) = 77,786 ms →
concluzia §50 neschimbată (adăugat în `docs/C-157_OS566.md` §4). `--pas-q8-pf` / `--pas-v10-cap-r3` încă nerulate (ciclul 18:59 =
martorul v10). Am luat C-173 (1b): forma exactă + evaluarea ideii lui Adrian scrise înainte de cod (`9d401c4`, §52), apoi codul (§53).
Pe drum, cât s-a construit Mesa: C-174 (nou, aprobat 19:05). Unealta NAK 26.3.1 refăcută în cloud (apt prin https; `q8_rows_cm`
recompilat = aceiași octeți).

| Ce | Rezultat | Stare |
|---|---|---|
| B1 listare: `q8_wmax` / `q8_wscale` / `q8_wq` | 24 / 24 / 32 registre; 4 096 / 0 / 4 352 B memorie comună; 0 memorie locală | **CONFIRMAT** |
| B6 împărțirea ca în `q8_rows` | 1 RCP + 4 FFMA + 5 FMUL + FRND + 2 FMNMX + F2I pe valoare, fără FADD (numărat) | **CONFIRMAT** (CALCUL) |
| B2 T368a: cele trei = `q8_rows` + `q8_colmax` + `q8_cols_t_v3` pe 5 matrici cu valori de margine | bit cu bit; tabel stricat / grilă / k % 128 / W nealiniat REFUZAT | **CONFIRMAT** (SIMULARE) |
| B3 T368b: modelul mic 5 pași | pierderi, gradient, greutăți, copii int8 + scări = v3 bit cu bit; 150 → 129 QMD | **CONFIRMAT** (SIMULARE) |
| B3 T368c: #513 lot 2 / 6 | 48 de matrici; 10 368 / 576 / 20 736 blocuri; 820 → 679 QMD (828 → 687 cu capul); tabel 3 072 B, parțiale 7,96 MB | **CONFIRMAT** (CALCUL) |
| B4 / B5 pe placă (−0,7…−1,6 ms; aceleași numere) | — | **NETESTAT** (fără placă) |
| C-174 T369: 0x20 sub 60 °C → a doua citire la +0,5 s; restul opririlor imediate; `observe` vechi neschimbat | 6 cazuri | **PASS** (SIMULARE) |
| `cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`, build no_std; testele noi + șirul pe 8 biți (T338–T368) | curate; `tools/check.sh` întreg: **1 810 PASS**, 0 FAIL (T368a–c, T369 noi) | **PASS** |

**Ideea lui Adrian (copierea progresivă):** evaluată în §52 — „placa nu așteaptă între matrici” e exact ce face 1b (o lansare pentru
toate); ordinea mic → mare prezisă < 0,02 ms (nu merită un rând pe placă); suprapunerea cu alt calcul cere a doua coadă de comenzi
(trecută în lista „piese rămase”).
**Ce e nou pentru placă:** `--pas-q8-wq` (3 programe nerulate + tabel 3 KiB + ~8 MB parțiale), nota `C-173_1b_q8-wq.md`; C-174 nimic
nou (nota `C-174_0x20-a-doua-citire.md`).

**Pasul următor:** comparațiile `--pas-q8-pf` / `--pas-v10-cap-r3` / `--pas-q8-wq` când rulează (au întâietate); fără ele C-173 (2):
planul programului propriu pentru atenție (cel mai mare câștig rămas), apoi (1a) lipirea comenzilor mici.

## Sesiunea 350 — 3 decembrie 2026, ~18:11–18:40 (ora României), în cloud, FĂRĂ placă — **os-566 comparat: `--pas-q8-rcm` +1,89 ms (mai lent), aceleași numere → nu intră; `--pas-q8-dy` scos din coadă**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:21), l-am pus `ocupat`. os-566 a adus rândurile martor / `-rcm` (ciclurile 17:54 /
18:10) → comparația are întâietate (C-157 p.2). Note: `docs/C-157_OS566.md`, `C-169_PAS_8BITI_PLAN.md` §50, `C-157_P2_COMPARATII.md`;
pentru OS `integration/cyber-universe/C-157_OS566_rcm.md`. (Ramura locală veche din cloud păstrată ca `vechi-local-20261203`, neurcată.)

| Ce | Rezultat | Stare |
|---|---|---|
| S5: aceleași 10 pierderi și norme ca martorul (MĂSURAT de placă) | identice | **CONFIRMAT** |
| S3 pe placă: −48 de lansări | 828 → 780 | **CONFIRMAT** |
| S4: `q8:copie-greutati` ~2,1–2,7 ms, pasul −0,8…−1,5 ms | **5,61 ms**, pasul **+1,89 ms** (77,91 → 79,81) | **RATAT** (mai lent) |
| Unde (CALCUL pe profil) | `q8_rows_cm` 4 461 µs față de 2 511 µs cât costau cele 48 + 48 de lansări scoase (×1,78); restul etapelor ±0,08 ms | — |
| De ce (DEDUS din grile) | 12–48 de blocuri pe lansare pe 48 de SM-uri (`q8_rows` 768–3 072) | DEDUS |
| T366 + `cargo fmt --check` + `cargo clippy -p nvidia-ga104 --tests -D warnings` | 4 / 4 PASS, curat; suita întreagă (1 800 la sesiunea 349, doar un fișier de test adăugat) o rulează CI | **PASS** |

**Ce înseamnă:** după regula scrisă înainte (§43) `q8_rows_cm` nu intră, S5-A nu se mai încearcă; S6 (`--pas-q8-dy`, același program
pe dY, 48 de blocuri) probabil pierde și el → propus OS-ului să nu-l mai pună în coadă. Record neschimbat: 39 461 simb/s (os-561).
**Ce e nou pentru placă:** nimic.

**Pasul următor:** rândurile `--pas-q8-pf` / `--pas-v10-cap-r3` când rulează (au întâietate); fără ele C-173 (1b) greutățile ținute gata
aranjate pe 8 biți — planul trebuie să țină cont de lecția de azi (numărul de blocuri pe lansare, nu doar octeții).

## Sesiunea 349 — 3 decembrie 2026, ~15:11–17:35 (ora României), în cloud, FĂRĂ placă — **C-169 S7: capătul celor 4 înmulțiri pe 8 biți cu citirile pornite înainte (`-DPF`, aceiași biți), gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (14:30), l-am pus `ocupat`. Niciun rând nou de pe placă după `ciclu-auto-20261203-1111`
→ `--pas-q8-rcm`, `--pas-v10-cap-r3`, `--pas-q8-dy` încă nerulate; S6-B așteaptă D5. Din coadă: `mm_s8_v9n_nt_rs` (11,85 ms).
Socoteala (CALCUL / DEDUS): un model cu timp pe felie + timp fix pe val, potrivit pe os-531, prezice 12,56 ms pentru cele 96 de
lansări (MĂSURAT 11,85; +6 %) și ~3,5 ms din ele în pornirea / capătul valurilor; în capăt, citirile fiecărei bucăți (`bias`, `res`,
`u`) așteaptă una după alta — boala vindecată pe f16 de P5e (os-516). Plan + predicții G1–G7 urcate înainte de cod (`6a84620`,
`C-169_PAS_8BITI_PLAN.md` §48); rezultatul §49. Unealta NAK 26.3.1 refăcută în cloud (~10 min).

| Ce | Rezultat | Stare |
|---|---|---|
| G1: fără `-DPF`, 7 programe recompilate = aceiași octeți | identice | **CONFIRMAT** (CALCUL) |
| G2: `_pf` ≤ 168 / = 128 registre | 128 pe toate 4, fără memorie locală, aceleași câmpuri QMD | **CONFIRMAT** |
| G3: aceleași operații; citirile capătului înaintea drumului prin memoria comună | aceeași mulțime (256 / 320 / 1 344 / 1 408); 0 / 16 bucăți citesc după (fără PF 16 / 16); ordinea strictă la 2 din 4 | **CONFIRMAT** (`compara_pf_s8.py`) |
| G4: modelul mic 5 pași bit cu bit; #513 doar adresele | T365a bit cu bit, fiecare produs pe `_pf`; T365b: 144 de QMD-uri diferă doar la octetul 194 (v3 / +S5-B / +S5-B+S6) | **CONFIRMAT** (SIMULARE / CALCUL) |
| G5–G7: pe placă | — | **NETESTAT** (fără placă) |
| fmt, clippy, toate testele (**1 800 PASS**, 0 FAIL; +3 noi: T365a, T365b, testul unitar `_pf`), build no_std | trec | **PASS** |

**Găsit în listare (DEDUS, scris înainte de placă):** NAK refolosește deja `sa` / `sb` la programele de azi; în lanț rămân `bias`
(doar la qkv înainte), `res` și `u` → câștigul vine din `_gelu` și `_res`; la `mm_s8_v9n_nt_rs` aștept puțin.
**Ce e nou pentru placă:** 4 programe `_pf` (nerulate; aceleași instrucțiuni, citirile în altă ordine). Nota pentru OS:
`integration/cyber-universe/C-169_S7_mm-s8-pf.md` (rândul `--pas-q8-pf`; legarea = adresele `_pf` în `Q8Programs`, nimic altceva).
Interfața publică: doar adăugări.

**C-173 (aprobată de Adrian 3 dec 13:21):** partea Cyber-GPU preluată în hub; ordinea: (1b) greutățile ținute gata aranjate pe 8 biți
(copiile int8 făcute de `opt_step`, nu la începutul pasului — plan + predicții întâi), (2) planul programului propriu pentru atenție,
(1a) lipirea comenzilor mici (continuare: S6-B după D5).

**Următorul pas:** comparațiile când rulează (`--pas-q8-rcm`, `--pas-v10-cap-r3`, `--pas-q8-dy`, `--pas-q8-pf`) — au întâietate.
Fără ele: C-173 (1b), plan + predicții întâi.

## Sesiunea 348 — 3 decembrie 2026, ~12:10–14:25 (ora României), în cloud, FĂRĂ placă — **C-169 S6: dY citit o singură dată în pasul pe 8 biți (`q8_rows_cm` în jobul dX, fără `q8_colmax(dY)` în dW), gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:45), l-am pus `ocupat`. Niciun rând nou de pe placă după `ciclu-auto-20261203-1111`
(comparat în 347) → `--pas-q8-rcm`, os-562 și `--pas-v10-cap-r3` încă nerulate. Din coadă (C-157 / C-169): rotunjirile activărilor
(~14,6 ms pe pas în os-561). Plan + predicții D1–D6 urcate înainte de cod (`3acea05`, `C-169_PAS_8BITI_PLAN.md` §46); rezultatul §47.

| Ce | Rezultat | Stare |
|---|---|---|
| D1: #513 lot 2 / 6 — 48 de perechi dX / dW unite, −48 QMD pe pas | 820 → 772 (cu cap 828 → 780); peste S5-B 772 → 724; zona −110 592 B | **CONFIRMAT** (CALCUL, T364b) |
| D2: aceeași listă în rest | identică după scoaterea `q8_colmax(dY)` și numirea `q8_rows_cm` → `q8_rows` | **CONFIRMAT** (CALCUL) |
| D3: modelul mic 5 pași = pasul fără S6 bit cu bit (v2 / v3 × cu / fără S5-B) | pierderi, gradientul pasului 1, greutățile identice; 150 → 142 QMD | **CONFIRMAT** (SIMULARE, T364a) |
| D4: refuzuri fără scriere în zonă | 8 / 8 | **CONFIRMAT** |
| D5 / D6: pe placă −0,8…−2,3 ms, aceleași pierderi | — | **NETESTAT** (fără placă) |
| fmt, clippy, toate testele (**1 797 PASS**, 0 FAIL; +2 noi: T364a, T364b), build no_std | trec | **PASS** |

**Ce e nou pentru placă:** nimic ca program (`q8_rows_cm` din S5-B, încă nerulat, acum folosit și pe dY). Nota pentru OS:
`integration/cyber-universe/C-169_S6_q8-dy-cm.md` (rândul propus `--pas-q8-dy`, se combină cu `-rcm`). Interfața publică: doar adăugări.

**Următorul pas:** comparațiile când rulează (`--pas-q8-rcm` S4 / S5, `--pas-v10-cap-r3` H5 / H6, `--pas-q8-dy` D5 / D6) — au întâietate.
Fără ele: S6-B (aceeași unire pe X-urile lui `out` / `proj`, `part` păstrat între înainte și înapoi) doar după D5; altfel
`mm_s8_v9n_nt_rs` (11,8 ms) — plan + predicții întâi.

## Sesiunea 347 — 3 decembrie 2026, ~11:11–12:15 (ora României), în cloud, FĂRĂ placă — **`--pas-v10-opt2` comparat: −0,30 ms în profil, aceleași numere → implicit; C-168 v10 F4h `xent_r3` (79 de registre în loc de 199) gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (10:45), l-am pus `ocupat`. `--pas-v10-opt2` (din os-561) a rulat de două ori
(`ciclu-auto-20261203-0950`, în aceeași pornire cu martorul 0934; `-1111`, peste `-cap-r`) → comparația are întâietate (C-157 punctul 2).
Note: `docs/C-157_OS561_OPT2.md`, `docs/C-168_V10_F16_PROPUNERE.md` §35; pentru OS `integration/cyber-universe/C-157_OS561_opt2.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Z8: aceleași 10 pierderi și norme (5 rânduri: martori, `-opt2`, `-cap-r`, `-cap-r -opt2`) | identice | **CONFIRMAT** (MĂSURAT) |
| Z7 programul: `opt_step_h16_v2` ≤ `opt_step` + 0,18 ms (≤ ~5 000 µs) | **4 953 µs** pe ambele porniri (`opt_step` 4 788; v1 5 283) | **CONFIRMAT** (la limită) |
| Z7 pasul: −0,25…−0,35 ms | profil −0,29…−0,30 ms; mediane −0,36 (aceeași pornire) / −0,50 (față de `-cap-r`); 432 → 419 lansări; 104,69 ms = 29 342 simb/s | **CONFIRMAT** |
| T362 (CALCUL): votul scoate 330 µs din bucla F3d; restul de 165 µs ≈ umbra f16 (~119) + ~46; copiile la pornire ~12,7 ms o dată | explicat (DEDUS) | CALCUL |
| fmt, clippy (testul nou), T362, build no_std | trec; codul bibliotecilor neschimbat (doar un test nou) | **PASS** |

**Ce înseamnă:** după regula folosită la `xent_r` (§30: > 0,25 ms, aceleași numere) **`-opt2` devine implicit sub `--pas-v10`**
(`--pas-v10` = `-cap -x16 -o16 -r -opt2`). Pasul pe 16 biți: ~104,7 ms. **Ce e nou pentru placă:** nimic. Interfața publică: neschimbată.

**Apoi, din coadă (C-157 / C-168 v10):** `xent_r` pe mai multe blocuri pe SM. F4g (§36–§37): maximul recitit din memoria comună face NAK
să recalculeze `exp` (128 `exp2`), dar tot 199 de registre → **nelegat**; cauza adevărată, citită în listare: 64 de indici + măștile
„k < v” păstrate între treceri. F4h (§38–§39, plan + H1–H6 înainte de cod, `a7dab5f`): `xent_r3` = calea fără măști pentru rândurile de
exact 16 384, bucla `xent_o16` altfel.

| Ce | Rezultat | Stare |
|---|---|---|
| H1: vechile 4 programe aceleași sume; `xent_r3` ≤ 128 registre, 0 memorie locală | **79 de registre** (3 blocuri pe SM), 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| H2: calea plină fără măști, citiri cu deplasări constante, 128 `exp2` | da (0 măști; `xent_r` 58) | **CONFIRMAT** (CALCUL) |
| H3: `xent_r3` = `xent_r` = `xent_o16` bit cu bit (7 seturi, calea plină și bucla), refuzul > 16 384 | da | **CONFIRMAT** (SIMULARE) |
| H4: #513 lot 2 / 6 — 2 octeți față de F4f, aceleași liste; modelul mic 5 pași = F4f bit cu bit; 6 refuzuri | da | **CONFIRMAT** (CALCUL + SIMULARE) |
| H5 / H6 (timpul și biții pe placă) | — | **NETESTAT** (fără placă) |
| fmt, clippy (nvidia-ga104 + gpu-sim, toate țintele), build no_std, T351 / T361 / T362 / T363, testele bibliotecilor (576 + 18) | trec | **PASS** |

**Ce e nou pentru placă:** programul `xent_r3` (nerulat), doar prin rândul propus `--pas-v10-cap-r3` (nota
`integration/cyber-universe/C-168_V10_F4h_xent-r3.md`). Interfața publică: doar adăugări (`xent_r3`, `v10_xent_r3`,
`StepProfile::with_v10_xent_r3`, `gpu_sim::cmdproc::{xent_r3_on_cpu, XENT_R3_NEEDS}`).

**Pasul următor:** `--pas-q8-rcm` (S4 / S5), os-562 și, când îl leagă OS-ul, `--pas-v10-cap-r3` (H5 / H6) — comparațiile au întâietate.
Fără ele: următorul cel mai scump din profilul pe 8 biți (`mm_s8_v9n_nt_rs` 11,8 ms / `q8_rows` pe activări 6,2 ms) — plan + predicții
întâi.

## Sesiunea 346 — 3 decembrie 2026, ~10:11–10:45 (ora României), în cloud, FĂRĂ placă — **os-557 comparat: `xent_r` −0,42 ms pe pas, aceleași numere → implicit sub `--pas-v10`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (09:52), l-am pus `ocupat`. os-557 a rulat de două ori, cu martori, în două porniri
(`ciclu-auto-20261203-0845 / -0900 / -0934 / -1005`) → comparația are întâietate (C-157 punctul 2). Note: `docs/C-157_OS557.md`,
`docs/C-168_V10_F16_PROPUNERE.md` §34; pentru OS `integration/cyber-universe/C-157_OS557_xent-r.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| R6: aceleași 10 pierderi și norme (`-cap-r` / martor, 4 rânduri) | identice | **CONFIRMAT** (MĂSURAT) |
| R5 programul: `xent_r` 0,50–0,80 ms | **0,887 ms** (`xent_o16` 1,255) | **RATAT** (mai lent) |
| R5 pasul: −0,45…−0,75 ms | **−0,42 ms** (105,19 față de 105,61; profil −0,37), restul programelor ±30 µs | **RATAT** (puțin), peste pragul 0,25 |
| T361 (CALCUL): de ce — ~340 GB/s față de ~561 la `xent_o16`; 199 registre = 1 bloc pe SM, 64 de rânduri unul după altul | explicat (DEDUS) | CALCUL |
| fmt, clippy (testul nou), T361, build no_std | trec; codul bibliotecilor neschimbat (doar un test nou) | **PASS** |

**Ce înseamnă:** după regula scrisă înainte (§30) **`xent_r` devine implicit sub `--pas-v10`** (împreună cu `-cap -x16 -o16`). Pasul pe
16 biți: 105,19 ms = 29 204 simb/s. **Ce e nou pentru placă:** nimic. Interfața publică: neschimbată.

**Pasul următor:** `--pas-v10-opt2` (Z7 / Z8), `--pas-q8-rcm` (S4 / S5) și os-562 când rulează — comparațiile au întâietate. Fără ele:
următorul cel mai scump din profilul pe 8 biți (`mm_s8_v9n_nt_rs` 11,8 ms / `q8_rows` pe activări 6,2 ms) sau `xent_r` pe două
blocuri pe SM (~−0,3 ms) — plan + predicții întâi.

## Sesiunea 345 — 3 decembrie 2026, ~07:11–10:10 (ora României), în cloud, FĂRĂ placă — **os-561 comparat: `q8_cols_t` v3 −3,39 ms, 39 461 simb/s (peste Windows + PyTorch); C-169 S5-B `q8_rows_cm` gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:55), l-am pus `ocupat`. os-561 rula pe placă (07:08–08:00), deci întâi studiul etapei
`q8:copie-greutati` (punctul din coadă), apoi comparația os-561 când a venit. Note: `docs/C-169_PAS_8BITI_PLAN.md` §43–§45,
`docs/C-157_OS561.md`; pentru OS `integration/cyber-universe/C-157_OS561_q8-v3.md` și `C-169_S5B_q8-rows-cm.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| T358 (CALCUL): etapa `q8:copie-greutati` = 48 de matrici × 3 lansări, ~1,2 GB pe pas, eficiența 0,55 din viteza copierii plăcii | variantele S5-B (2 programe, ~861 MB) și S5-A (maximele în `opt_step`, ~510 MB); plan + predicții S1–S5 scrise înainte de cod (commit `70f29cf`) | CALCUL |
| S1 `q8_rows_cm` la listare (NAK 26.3.1 refăcut în cloud; `q8_cols_t_v3` recompilat = aceeași sumă) | 24 registre, 0 memorie locală, 12 288 B memorie comună, 4 `atom.max.u32.shared` | **CONFIRMAT** |
| S2 T359a: înlocuitorul = `q8_rows` + `q8_colmax` bit cu bit (+0, −0, subnormale, rânduri / coloane nule; refuzuri) | da | **CONFIRMAT** (SIMULARE) |
| S3 T359b/c: modelul mic 5 pași = pasul pe 8 biți bit cu bit; −1 QMD pe Linear; #513: 820 → 772 QMD | da | **CONFIRMAT** (SIMULARE + CALCUL) |
| S4, S5 (timpul și biții pe placă) | — | **NETESTAT** (fără placă) |
| os-561 Y7: aceleași 10 pierderi și norme (v3 / martor) | identice (și cu os-558) | **CONFIRMAT** (MĂSURAT) |
| os-561 Y5 / Y6: `q8_cols_t` 6,8–8,6 ms / pasul −1,0…−3,0 ms | **6,51 ms** / **−3,39 ms** (77,85 față de 81,23 ms) → 39 461 simb/s | **RATAT în bine** |
| os-561 rândul 1 (martor) | oprit după pasul 10 la 0x20 (54 °C), fără cifre; cazul care cere „da”-ul lui Adrian (C-157_OS545 §2) | cerut în raport |
| `tools/check.sh` (format, clippy, teste release, build no_std; pe bucăți: prima rulare a depășit limita de 66 min la 1 541 PASS, restul rulat separat) | **1 782 PASS**, 0 FAIL (+7 noi: T358, T359a–c, T360) | **PASS** |

**Ce înseamnă:** după regula scrisă înainte (§40) **v3 ia locul lui v2 implicit sub `--pas-q8`**. Record pe placă **39 461 simb/s =
100,4 % din Windows + PyTorch**. **Ce e nou pentru placă:** programul `q8_rows_cm` (nerulat), doar prin rândul propus `--pas-q8-rcm`.
Interfața publică: doar adăugări (`q8_step::{ROWS_CM, RowsCmArgs}`, `q8_train::{Plan::weight_launches_rows_cm, finish_rows_cm}`,
`gpu_sim::cmdproc::{Q8_ROWS_CM_NEEDS, q8_rows_cm_on_cpu}`).

**Pasul următor:** rândurile os-557 (`--pas-v10-cap-r`), `--pas-v10-opt2`, `--pas-q8-rcm` când rulează — comparațiile au întâietate.
Fără ele: S5-A (maximele copiilor în `opt_step`) doar dacă S5-B câștigă ≥ 0,3 ms; altfel următorul cel mai scump din profilul pe 8 biți
(`mm_s8_v9n_nt_rs` 11,8 ms / `q8_rows` 6,2 ms pe activări) — plan + predicții întâi.

## Sesiunea 344 — 3 decembrie 2026, ~05:10–06:55 (ora României), în cloud, FĂRĂ placă — **os-558 comparat: `--pas-q8-cap` −2,84 ms, aceleași numere, 37 865 simb/s (record)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (04:30), l-am pus `ocupat`. os-558 a rulat pe placă (K2 după S154, 03:49 / 04:05 / 04:20,
`gpu-jurnal-389/390/391`) → comparația are întâietate (C-157 p.2). Nota: `docs/C-157_OS558.md`; `C-169_PAS_8BITI_PLAN.md` §42;
`C-157_P2_COMPARATII.md`; pentru OS `integration/cyber-universe/C-157_OS558_q8-cap.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| P1: aceleași 10 pierderi și norme ca martorul `--pas-q8 -v2 -v10` (MĂSURAT de placă) | identice pe toate trei rândurile | **CONFIRMAT** |
| P2: −2,3…−3,0 ms pe pas (MĂSURAT de placă) | 83,99 / **81,13** / 83,94 ms → **−2,84 ms**; 37 865 simb/s | **CONFIRMAT** |
| Q1 pe placă: aceleași QMD-uri, profilul scris înainte | 828 lansări, 39 872 B de comenzi pe toate rândurile; cap pe `mm_tc_v10_tn` / `mm_tc_v10n_nn_t2`, `xent_o16` | **CONFIRMAT** |
| Unde e câștigul (CALCUL pe profil) | cap-dX −1 527, cap-dW −999, eroarea −200 µs (−2,73 din −2,84) | — |
| Mediana „pasului întreg” a OS-ului (109,2 ms la rândul cu cap) | artefact al trimiterii în avans; media pașilor 2–10: −2,43 ms | CALCUL |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 775 PASS**, 0 FAIL (+4 noi: T357) | **PASS** |

**Ce înseamnă:** după regula scrisă înainte (§37) `--pas-q8-cap` poate deveni implicit sub `--pas-q8`; `--pas-q8` rămâne opțiunea
record, nu calea implicită de antrenare. **Ce e nou pentru placă:** nimic.

**Pasul următor:** os-560 (`--pas-q8-v3`: Y5–Y7), os-557 (`--pas-v10-cap-r`: R5 / R6), `--pas-v10-opt2` (Z7 / Z8) când rulează —
comparațiile au întâietate. Fără ele: studiul etapei `q8:copie-greutati` (3,85 ms, 144 lansări pe pas: se poate scrie copia pe 8 biți chiar din `opt_step`?) sau faza 1 a lui
`q8_cols_t` după Y6 — plan + predicții întâi.

## Sesiunea 343 — 3 decembrie 2026, ~02:13–04:30 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F3e: `opt_step_h16_v2` (tabelul citit o dată pe warp, fără buclă) gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (01:44), l-am pus `ocupat`. os-557 / os-558 / `--pas-q8-v3` n-au rulat încă pe placă (sesiunea
OS lucra la `--pas-q8-v3` de la 02:10) → punctul următor din coadă: tabelul pentru `opt_step_h16` (F3d, os-553: fără câștig). Planul +
predicțiile Z1–Z8 scrise și puse în commit **înainte** de cod (`docs/C-168_V10_F16_PROPUNERE.md` §32, commit `aa61162`); rezultatul
în §33; nota pentru OS `integration/cyber-universe/C-168_V10_F3e_opt-h16-v2.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK 25.0.7 reconstruită în cloud; `opt_step`, `opt_step_h16` recompilate | aceleași sume (`8e15a8b6…`, `8783091a…`) | PASS |
| `opt_step_h16_v2` (`-DH16 -DWARP`) → `b34af779…f7b8e4`; partea AdamW = cele 20 de operații ale lui `opt_step`, aceeași ordine (Z1) | da | **CONFIRMAT** (listare) |
| Fără buclă; 1 citire `b128` a tabelului pe fir, `vote` + 4 `shfl.idx`; 19 registre; 0 `ldl` / `stl` (Z2) | da (149 instrucțiuni, v1: 167) | **CONFIRMAT** (listare) |
| v2 = v1 bit cu bit (w, m, v, fiecare octet al copiilor), 5 refuzuri fără scriere; mutantul „votul greșit” prins (Z3, Z4; T356a–d) | da | **CONFIRMAT** (SIMULARE) |
| #513 lot 2 / 6 ± cap: 1 octet diferit față de F3d (adresa programului), aceleași liste 412 / 413 (Z5) | da | **CONFIRMAT** (CALCUL) |
| Modelul mic 5 pași = F3b bit cu bit, cu și fără cap (Z6) | da | **CONFIRMAT** (SIMULARE) |
| Timpul și biții pe placă (Z7, Z8) | — | **NETESTAT** (fără placă) |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 771 PASS**, 0 FAIL (+8 noi: T356 și 2 teste de modul); build no_std OK (ținta reinstalată) | **PASS** |

**Ce e nou pentru placă:** programul `opt_step_h16_v2` (nerulat), doar prin rândul `--pas-v10-opt2` propus OS-ului, cu martorul
`--pas-v10` alternat în aceeași pornire. Interfața publică: doar adăugări (`opt_step_h16_v2`, `v10_opt::finish_v2`,
`StepProfile::with_v10_opt_v2`, `gpu_sim::cmdproc::opt_step_h16_v2_on_cpu`); `opt_step_h16_on_cpu` neschimbat ca purtare (verificările
mutate într-o funcție internă).

**Pasul următor:** os-557 (`--pas-v10-cap-r`: R5 / R6), os-558 (`--pas-q8-cap`: P1 / P2), `--pas-q8-v3` (Y5–Y7) și, mai târziu,
`--pas-v10-opt2` (Z7 / Z8) când rulează — comparațiile au întâietate. Fără ele: faza 1 a lui `q8_cols_t` dacă Y6 iese sub −0,5 ms,
altfel F3e peste pasul pe 8 biți (copiile f16 ale capului) — plan + predicții întâi.

## Sesiunea 342 — 3 decembrie 2026, ~00:11–02:30 (ora României), în cloud, FĂRĂ placă — **C-169 S2c: `q8_cols_t` v3 (prologul pe toate firele) gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (2 dec 23:31), l-am pus `ocupat`. os-557 / os-558 n-au rulat încă pe placă (ultimele
rezultate din hub sunt tot os-556) → punctul următor din coadă: S2c. Planul + predicțiile Y1–Y7 scrise și puse în commit **înainte** de
cod (`docs/C-169_PAS_8BITI_PLAN.md` §40, commit `f62792a`); rezultatul în §41; nota pentru OS
`integration/cyber-universe/C-169_S2c_q8-cols-t-v3.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK reconstruită în cloud (Mesa 26.3.1) | v1 / v2 recompilate dau aceleași sume (`cefc5361…`, `533fd020…`) | PASS |
| `q8_cols_t_v3.comp` → 16 480 B, `18b73bac…f829`; 24 registre, 0 memorie locală, 4 608 B comună, 3 bariere (Y1) | ca prezis | **CONFIRMAT** (listare) |
| Prologul: 4 citiri pornite deodată (Y2) | NAK pornește câte 2; totuși 6 așteptări L2 pe fir în loc de 48 | **RATAT** (parțial) |
| 4 seturi T336 + t = 1 024 cu v3 = oracolul bit cu bit; maximul în ordinea v3 = v1 pe 100 224 de coloane (Y3, T355a/b) | da | **CONFIRMAT** (SIMULARE + CALCUL) |
| Pasul mic cu `finish_cols_t_v3` = v1 bit cu bit, aceleași 150 QMD (Y4, T355c) | da | **CONFIRMAT** (SIMULARE) |
| Timpul și biții pe placă (Y5–Y7) | — | **NETESTAT** (fără placă) |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 763 PASS**, 0 FAIL (+3 noi: T355a–c); build no_std OK | **PASS** |

**Ce e nou pentru placă:** programul `q8_cols_t_v3` (nerulat), doar prin rândul `--pas-q8-v3` propus OS-ului, cu `-v2` martor în
aceeași pornire. Interfața publică: doar adăugări (`q8_step::COLS_T_V3`, `q8_linear::with_cols_t_v3` / `launches_cols_t_v3`,
`q8_train::finish_cols_t_v3`, `gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, q8_cols_t_v3_on_cpu, q8_colmax_v3_order}`).

**Pasul următor:** os-557 (`--pas-v10-cap-r`: R5 / R6), os-558 (`--pas-q8-cap`: P1 / P2) și `--pas-q8-v3` (Y5–Y7) când rulează —
comparațiile au întâietate. Fără ele: tabelul pe blocuri pentru `opt_step_h16` (F3d, ≤ 0,34 ms, §2 din `docs/C-157_OS553.md`) sau
faza 1 a lui `q8_cols_t` (16 citiri f32 pe fir) dacă Y6 iese sub −0,5 ms — plan + predicții întâi.

## Sesiunea 341 — 2 decembrie 2026, ~22:11–23:30 (ora României), în cloud, FĂRĂ placă — **os-556 comparat (C-157 p.2): implicitele de azi merg pe placă exact ca opțiunile explicite**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:53), l-am pus `ocupat`. Rezultatul os-556 (3 rânduri, K2 20:11) apăruse în hub
necomparat — comparația are întâietate. Nota: `docs/C-157_OS556.md`; socoteala T354 (`crates/nvidia-ga104/tests/calc_c157_os556.rs`,
CALCUL pe cifrele MĂSURATE din `gpu-jurnal-381/382/383`).

| Ce | Rezultat | Stare |
|---|---|---|
| `--pas-v10` cu capul f16 implicit (prezis 105,2–105,8 ms) | 105,302 ms = 29 173 simb/s (martorul fără cap 108,451, −3,15 ms) | **CONFIRMAT** (MĂSURAT de OS) |
| Aceleași pierderi și profilul scris înainte (432 lansări după F4d, 13 `f16_copy`, cap pe v10, `xent_o16`) | exact așa | **CONFIRMAT** |
| `--pas-q8` cu `-v2` implicit (prezis ~84 ms) | 84,147 ms = 36 507 simb/s, aceleași pierderi | **CONFIRMAT** |
| Cifra pierderilor scrisă de noi (1,0107 / 1,9418) | placa tipărește 10106 / 19417 (×1e4) | corectată (greșeala noastră, a 4-a zecimală) |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 757 PASS**, 0 FAIL; plus T354 (3 teste noi) rulat separat cu format + clippy → **1 760 PASS** | **PASS** |

**Ce e nou pentru placă:** nimic. Interfața publică neschimbată (doar un test nou și documente).

**Pasul următor:** os-557 (`--pas-v10-cap-r`, R5 / R6) și os-558 (`--pas-q8-cap` + `--pas-q8-v10` implicit, P1 / P2) când rulează
(comparațiile au întâietate). Fără ele: S2c (`q8_cols_t` v3) — plan + predicții întâi.

## Sesiunea 340 — 2 decembrie 2026, ~20:11–21:55 (ora României), în cloud, FĂRĂ placă — **C-172: verdictul formal Q3 pentru `--pas-q8` = ACELEAȘI NUMERE (în banda pe 8 biți)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (20:03), l-am pus `ocupat`. Rândurile os-555 / os-556 n-au rulat încă (S151 ține placa
până ~21:15). Rezultatul S152 al lui Kronos (C-172, 18:28) aștepta verdictul nostru — are întâietate. Socoteala:
`tools/buget-antrenare/q3_att16_verdict.py` (CALCUL, doar Python standard), rezultatul în `docs/C-169_PAS_8BITI_PLAN.md` §39,
nota pentru OS `integration/cyber-universe/C-172_verdict-q3-pas-q8.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Regula §35 (scrisă înainte): Q3f16 mută pasul 1 cu ≥ 3·10⁻⁴ → banda | 1,19·10⁻³ | **BANDA** (CALCUL) |
| Pasul 1: \|placa − Q3\| ≤ 3B (B = 0,001288) | 0,0016 ≤ 0,0039 (0,41 din limită) | **CONFIRMAT** |
| Pașii 2–10: ≤ 10B | 9 / 9; cel mai rău pasul 10, 0,0079 ≤ 0,0129 | **CONFIRMAT** |
| Cele două rânduri lot 2 ale plăcii (05:58, 08:08) | aceleași 10 pierderi și norme | MĂSURAT de OS |
| Pasul 1, placa față de Q3f16 | 0,0003 (de 5,4 ori mai aproape decât de Q3) | CALCUL |
| **Verdictul Q3 `--pas-q8` (și `-v2`, `-v10`)** | **ACELEAȘI NUMERE în banda pe 8 biți** | **PASS** |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 757 PASS**, 0 FAIL (crate-urile neschimbate) | **PASS** |

**Ce e nou pentru placă:** nimic. Interfața publică neschimbată.

**Pasul următor:** rândul os-556 (q8 implicit cu `-v2`; aștept ~84 ms) și os-557 (`--pas-v10-cap-r`, R5 / R6), apoi `--pas-q8-cap`
când îl leagă OS-ul (P1 / P2). Fără ele: S2c (`q8_cols_t` v3) — plan + predicții întâi.

## Sesiunea 339 — 2 decembrie 2026, ~18:11–20:10 (ora României), în cloud, FĂRĂ placă — **os-554 comparat (C-157 p.2): pasul pe 8 biți cu capul înainte pe v10 pe placa reală; apoi F4q (capul înapoi + eroarea pe f16 peste pasul pe 8 biți) în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:56), l-am pus `ocupat`. Rândul os-555 (implicitele) n-a rulat încă; dar centrul a
rulat de două ori rândurile combinate os-554 (15:48 și 17:17), necomparate de noi — comparația are întâietate. Comparația:
`docs/C-157_OS554.md`, socoteala T352 (`crates/nvidia-ga104/tests/calc_c157_os554.rs`), rezultatul S4e și în
`docs/C-169_PAS_8BITI_PLAN.md` §37.

| Ce | Rezultat (MĂSURAT pe placă de OS, comparat de noi) | Stare |
|---|---|---|
| W1: `--pas-q8-v10` aceleași numere ca `--pas-q8` | aceleași 10 pierderi și norme (2 porniri) | **CONFIRMAT** |
| W3: capul 2,2–2,6 ms pe v10, `f16_copy` 0,15–0,30 ms | 2,406 / 2,407 ms; 171 / 170 µs | **CONFIRMAT** |
| W2: net −0,1…−0,4 ms în aceeași pornire | pe bucăți −0,29 ms; martorul n-a rulat în aceeași pornire (față de os-553: −0,46 / −0,37) | **CONFIRMAT pe bucăți**, pe pas NOT TESTED |
| Pasul pe 8 biți | **83,861 ms = 36 632 simb/s** (record pe placă; 83,944 a doua oară) | MĂSURAT |
| Calea f16 (tot f16) | 105,347 / **104,803 ms = 29 312 simb/s** (record pe calea corectă), aceleași pierderi | MĂSURAT |
| F3d peste capul f16 | +0,27 / +0,81 ms, dar programul doar +38 µs; restul în `inapoi` (neatins de F3d) → al treilea rând al pornirii e mai lent | DEDUS |
| DEDUS (T352): capul înapoi + `xent` încă pe programele vechi în pasul pe 8 biți | 8,54–8,61 ms față de 5,87–5,89 pe calea f16 → ~−2,7 ms posibili | DEDUS |

**Partea a doua — F4q** (planul + Q1–Q4 / P1–P2 urcate înainte de cod, `cafb234`, `docs/C-169_PAS_8BITI_PLAN.md` §37; rezultatul §38;
nota pentru OS `integration/cyber-universe/C-169_F4q_pas-q8-cap-f16.md`). Fără cod nou în bibliotecă: doar ordinea funcțiilor
existente (`v10_step` → `v10_head` → `v10_xent16` → `v10_xent_o16` → `q8_train::finish`).

| Ce | Rezultat | Stare |
|---|---|---|
| Q1: #513 lot 2 / 6, 821 QMD = `--pas-q8-v10`, profilul cu `mm_tc_v10_tn` / `mm_tc_v10n_nn_t2` / `xent_o16` câte 1, 0 `mm_tc_v7` / `mm_tc_v9_tn` / `xent` | da | **CONFIRMAT** (CALCUL) |
| Q2: același program în toate locurile cu excepția a 3 QMD-uri alăturate (eroarea, cap-dW, cap-dX); copia dY 32 / 96 MiB în afara zonei pe 8 biți | da | **CONFIRMAT** (CALCUL) |
| Q3: modelul mic 5 pași = `--pas-q8-v10` bit cu bit | da | **CONFIRMAT** (SIMULARE) |
| Q4: prin RAM = fără RAM bit cu bit, profilul = QMD-urile | da | **CONFIRMAT** (SIMULARE) |
| P1 / P2: placa (aceleași numere; −2,3…−3,0 ms) | — | NOT TESTED |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 757 PASS**, 0 FAIL (+6 noi: T352, T353) | **PASS** |

**Ce e nou pentru placă:** nimic ca program (toate rulate în os-553 / os-554); +96 MiB pentru copia dY f16 la lot 6. Fără registre,
fără firmware; interfața publică neschimbată (nimic adăugat în bibliotecă).

**Pasul următor:** rândul os-555 (implicitele; aștept 105,2–105,8 ms) și rândul `--pas-q8-cap` când îl leagă OS-ul (P1 / P2), apoi
`--pas-v10-cap-r` (R5 / R6). Fără ele: S2c (`q8_cols_t` v3, prologul pe toate firele) — plan + predicții întâi.

## Sesiunea 338 — 2 decembrie 2026, ~14:11–17:55 (ora României), în cloud, FĂRĂ placă — **os-553 comparat (C-157 p.2): capul pe f16 (F4c, F4d, F4e) pe placa reală; apoi F4f (`xent_r`) în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (13:16), l-am pus `ocupat`. Rândurile (2) F4c + F4d și (3) F4e din os-553 au rulat
(plus umplutura de confirmare 13:19–13:48); OS-ul așteaptă de la noi verdictul „devin implicite?” pentru Release-ul următor. Comparația:
`docs/C-157_OS553.md` §3, socoteala T350 (`crates/nvidia-ga104/tests/calc_c157_os553_cap.rs`), rezultatul și în
`docs/C-168_V10_F16_PROPUNERE.md` §29; nota pentru OS `integration/cyber-universe/C-157_OS553_cap-f16.md`.

| Ce | Rezultat (MĂSURAT pe placă de OS, comparat de noi) | Stare |
|---|---|---|
| N7 / X7 / E7: aceleași numere | aceleași pierderi și norme în toate cele 8 rânduri f16; „ACELEASI NUMERE (mixt)” față de S141 | **CONFIRMAT** |
| N6: F4c net −1,5…+0,5 ms | **−2,05 ms** (cap-dW −987 µs, cap-dX v7 ~4 053 → 2 514 µs, copia dY +650 µs) | **RATAT** (în bine) |
| X6: F4d net −0,3…−0,5 ms | **−0,22 ms** pe pas (pe bucăți −0,45; regula „> −0,15 → copia rămâne” neatinsă) | **RATAT** (mai mic) |
| E6: F4e net −0,3…−0,5 ms | **−0,61 ms** (programul singur −0,40; `xent_o16` 1 254 µs < `xent` 1 458) | **RATAT** (în bine) |
| Capul întreg pe f16 | 108,21 → **105,40 ms** (mediana a 3 rânduri) = −2,82 ms; **29 197 simb/s** record pe calea corectă | MĂSURAT |
| DEDUS (T350): `xent` citește logit-urile de 3 ori | toate trei programele la ~550 GB/s cu 3 citiri → F4f (rândul în registre, o citire, aceiași biți) ~−0,7 ms | DEDUS |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 744 PASS**, 0 FAIL (+5 noi: T350) | **PASS** |

**Concluzia:** din partea noastră `--pas-v10-cap` + `-x16` + `-o16` devin **implicite împreună** peste `--pas-v10`; `--pas-q8-v2`
însoțește `--pas-q8` (care rămâne record-candidat); `--pas-v10-opt` rămâne opțiune.

**Ce e nou pentru placă:** nimic. Fără cod de driver nou, fără registre, fără firmware; interfața publică neschimbată.

**Partea a doua — F4f (`xent_r`: rândul de logit-uri în registre, o citire în loc de trei)**, planul + R1–R6 urcate înainte de cod
(`1b14bc1`, `docs/C-168_V10_F16_PROPUNERE.md` §30); rezultatul în §31; nota pentru OS `integration/cyber-universe/C-168_V10_F4f_xent-r.md`.
Unealta NAK 25.0.7 refăcută în cloud (`xent`, `xent_h16`, `xent_o16` = aceleași sume).

| Ce | Rezultat | Stare |
|---|---|---|
| R1: `xent_r` fără registre vărsate, ≤ 128 registre | 0 `ldl` / `stl`, dar **199 de registre** (un bloc pe SM) | **RATAT** (registrele) |
| R2: aceleași operații pe element, 64 de citiri pe fir | da; `exp` calculat o dată și păstrat (în `xent_o16` de două ori, din aceeași valoare). Sursa reparată de două ori după listare (citiri fără ramuri, înlocuirea abia la max / sumă) | **CONFIRMAT** (CALCUL) |
| R3: = `xent_o16` bit cu bit, rândul 16 385 refuzat | 5 forme, subnormale f16, țintă NaN; modelul e al lui `xent_o16` (limita SIMULĂRII: nu vede codul din registre) | **CONFIRMAT** (SIMULARE) |
| R4: legarea (425 / 412 lansări, 2 octeți în QMD-ul `eroarea`), modelul mic 5 pași = F4e bit cu bit, 8 refuzuri | da | **CONFIRMAT** |
| R5 / R6: placa (−0,45…−0,75 ms, aceleași numere) | — | NOT TESTED |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 751 PASS**, 0 FAIL (+7 noi: T351 + verificarea sumei lui `xent_r`); CI pe `1b14bc1` verde | **PASS** |

**Pasul următor:** rândul OS după Release-ul cu implicitele (aștept 105,2–105,8 ms, aceleași numere); rândul `--pas-v10-cap-r` când îl
leagă OS-ul (R5 / R6). Fără ele: S2c (`q8_cols_t` v3) — plan + predicții întâi.

## Sesiunea 337 — 2 decembrie 2026, ~11:13–13:15 (ora României), în cloud, FĂRĂ placă — **os-553 comparat (C-157 p.2): `q8_cols_t` v2 și F3d pe placa reală**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:07), l-am pus `ocupat`. Au apărut rezultatele os-553 (punctul 2 al cozii are întâietate):
rândurile alternate `--pas-q8` / `--pas-q8 --pas-q8-v2` / `--pas-q8` și `--pas-v10` / `--pas-v10 --pas-v10-opt`. Comparația:
`docs/C-157_OS553.md`, socoteala T349 (`crates/nvidia-ga104/tests/calc_c157_os553_q8v2.rs`), rezultatele în `docs/C-169_PAS_8BITI_PLAN.md`
§36 și `docs/C-168_V10_F16_PROPUNERE.md` §28; nota pentru OS `integration/cyber-universe/C-157_OS553_q8-v2-f3d.md`.

| Ce | Rezultat (MĂSURAT pe placă de OS, comparat de noi) | Stare |
|---|---|---|
| S2b E5: `--pas-q8-v2` pe pas | **84,32 ms = 36 433 simb/s** (record pe placă), −2,69 ms față de martorii v1 87,14 / 86,88 (prezis −4…−7) | **RATAT** (mai mic) |
| S2b E6: aceleași numere | aceleași 10 pierderi și norme în v1 / v2 / v1 | **CONFIRMAT** (pe pas) |
| S2b E3 / E4: viteza programului pe forme | doar media: ×1,27 (12,55 → 9,86 ms pe 144 lansări) | E3 **RATAT** (DEDUS), E4 **NETESTAT** |
| F3d O7: aceleași numere ca `--pas-v10` | da, toți 10 pașii; S141 „ACELEASI NUMERE (mixt)” | **CONFIRMAT** |
| F3d O6: net −0,2…−0,35 ms | +0,21 ms: `opt_step_h16` (5 283 µs) = `opt_step` (4 820) + copiile (462) | **RATAT** |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 739 PASS**, 0 FAIL (+4 noi: T349); ținta no_std reinstalată în mediul nou | **PASS** |

**Concluzia:** v2 e mai rapid și dă aceleași numere → din partea noastră `--pas-q8-v2` însoțește mereu `--pas-q8` (care rămâne
record-candidat, nu implicit). F3d nu intră în implicit (câștig maxim posibil ~0,34 ms). Cauza probabilă a câștigului mic la v2
(DEDUS): prologul fiecărui bloc refăcut serial pe 64 de fire.

**Ce e nou pentru placă:** nimic. Fără cod de driver nou, fără registre, fără firmware.

**Pasul următor:** S2c (`q8_cols_t` v3: prologul pe toate firele, aceiași biți) — plan + predicții întâi; comparațiile F4c / F4d / F4e
din os-553 când apar.

## Sesiunea 336 — 2 decembrie 2026, ~09:11–11:10 (ora României), în cloud, FĂRĂ placă — **căutarea benzii pe 8 biți, pasul 1 (C-169 §34–§35): atenția rotunjită la f16 în oracolul pe CPU**

Semnul `in-lucru/cyber-gpu.md` era `liber` (09:10), l-am pus `ocupat`. Nicio cifră nouă de pe placă după os-551 (os-553 e gata de test,
încă nerulat) → pasul 1 al căutării scrise în §33. Planul + predicțiile R1–R8 urcate **înainte** de cod (`b6cb9c4`, §34); rezultatul în §35.

| Ce | Rezultat (CPU, nimic pe placă) | Stare |
|---|---|---|
| `gpu_compute::train::AttF16` + `loss_and_grad_q8_att` + `loss_and_grad_mixed_att` (noi, doar adăugare) | R7: cu `AttF16::NONE` = `loss_and_grad_q8` / `loss_and_grad_mixed` **bit cu bit** | **CONFIRMAT** |
| R8: rețeta de antrenare din plan învață | 0,996 (n-a învățat); am schimbat **doar datele și lr-ul antrenării** (lanț determinist + copie, lr 3·10⁻³) → 0,501 | **RATAT** (rețeta), abatere scrisă |
| R1: pe modelul antrenat, atenția f16 mută pasul 1 pe 8 biți cu 0,05–0,5 din „prețul pe 8 biți” | **0,169** (mediana pe 8 loturi 0,26; placa ≈ 0,15) | **CONFIRMAT** |
| R2 / R4 / R6 | martorul mixt 0 (trivial: intrările lui `out` sunt deja f16); mutarea crește de 9,4 ori în 10 pași AdamW; prețul mai mare pe modelul antrenat | **CONFIRMAT** |
| R3 / R5 | la gradient mutarea e doar 0,14 × prețul (prezis ≥ 0,5); Q,K,V f16 mută de 4 ori mai puțin decât ieșirea f16 la proba principală | **RATAT** |
| Propunerea către Kronos `idei/2026-12-02-gpu-q3-atentia-f16.md` (hub) | oracolul Q3 cu ieșirea atenției la f16, banda de citire scrisă înainte (≥ 3·10⁻⁴ → zgomot; < 1·10⁻⁴ → căutăm un Linear) | **propus** (așteaptă „da”-ul lui Adrian) |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 735 PASS**, 0 FAIL (+2 noi: T348) | **PASS** |

**Concluzia cinstită:** pe un model mic care a învățat, doar rotunjirea atenției la f16 produce o abatere de același ordin cu cea de pe
placă (1,5·10⁻³ la pasul 1) și care crește prin AdamW ca la pașii 5 și 10 de pe placă. Ipoteza „banda zgomotului” e **plauzibilă, nu
dovedită** (2 straturi, nu 12). `--pas-q8` rămâne record-candidat, nu implicit.

**Ce e nou pentru placă:** nimic. Fără registre ale plăcii, fără firmware; interfața publică doar crește.

**Pasul următor:** comparațiile de pe placă când vin (os-553: F3d / F4d / F4e, apoi `q8_cols_t` v2 și capul pe v10); răspunsul lui
Kronos la propunere, dacă Adrian o aprobă. Fără ele: viteza `q8_cols_t` (cel mai scump ajutător, 12,5 ms) sau o probă pe CPU cu mai
multe straturi (4) ca să văd cum crește mutarea cu adâncimea — plan + predicții întâi.

## Sesiunea 335 — 2 decembrie 2026, ~07:13–08:40 (ora României), în cloud, FĂRĂ placă — **comparația os-551 (`--pas-q8` pe placa reală): viteza peste prezis, numerele NU în pragurile scrise înainte**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:46), l-am pus `ocupat`. A apărut os-551 (punctul 2 al cozii C-157 are întâietate):
pasul întreg pe 8 biți a rulat pe placă (zona de comenzi 128 KiB rezolvă os-547). Comparația cu predicțiile Q1–Q8 scrise înainte
(`docs/C-169_PAS_8BITI_PLAN.md` §26) în §33; socoteala reproductibilă `tools/buget-antrenare/q8_os551.py` (CALCUL pe jurnale + oracolul Q3).

| Ce | Rezultat (MĂSURAT pe placă de OS, comparat de noi) | Stare |
|---|---|---|
| Q5 lansări pe pas | 827 la lot 2 și 6 | **CONFIRMAT** |
| Q6 / Q7 viteza lot 6 | 86,80 ms pe pas (35 391 simb/s), −21,4 ms față de `--pas-v10` (prezis 96–103 / −5…−12); cauza greșelii: martorul v10 socotit prea ieftin (Linear pe v10 69,1 ms, nu ~55) | **RATAT** (în bine) |
| Q8 profilul | copiile greutăților 4,33 ms; `q8_cols_t` cel mai scump (12,5 ms) | **CONFIRMAT** |
| Q4 norma pasului 1 față de Q3 | +0,15 % | **CONFIRMAT** |
| Q1 pierderea pasului 1 față de Q3 | 1,5·10⁻³ (prezis ≤ 2·10⁻⁴) | **RATAT** |
| Q2 pașii 2–10 | 7 / 9 sub 2·10⁻³ (pasul 5: 4,3·10⁻³, pasul 10: 6,9·10⁻³) | **RATAT** |
| Q3 discriminarea | de 6 ori mai aproape de Q3 decât de S141 la pasul 1 (cerut ≥ 10); mai aproape de Q3 la 9 / 10 pași; la lot 6 peste martorul f16 la 10 / 10 pași | **RATAT** |
| Nota pentru OS `integration/cyber-universe/C-169_OS551_pas-q8.md` | verdictul (NU „aceleași numere”, `--pas-q8` nu devine implicit) + ordinea rândurilor de viteză deja predate (`q8_cols_t` v2, apoi capul pe v10) | gata |
| `tools/check.sh` (format, clippy, teste release, build no_std) | **1 733 PASS**, 0 FAIL (niciun test nou: doar documente + unealta Python) | **PASS** |

**Concluzia cinstită:** pasul rulează pe 8 biți și e mult mai rapid decât am prezis, dar regula scrisă înainte spune că Q1 / Q3 ratate
→ nu lărgesc pragurile, caut. Explicația probabilă (zgomotul pe 8 biți „tras din nou” în 12 straturi + AdamW ≈ semnul gradientului la
primii pași) e DEDUSĂ, nedovedită. 35 391 simb/s rămâne record-candidat.

**Ce e nou pentru placă:** nimic. Fără registre ale plăcii, fără firmware; interfața publică neschimbată (doar o unealtă Python nouă).

**Pasul următor:** căutarea benzii (§33): (1) noi, pe CPU — oracolul `loss_and_grad_q8` pe modelul mic antrenat, cu atenția exactă față
de atenția cu intrări rotunjite la f16, plan + predicții înainte; (2) cerere către Kronos prin hub: Q3 pe #513 cu ieșirea atenției
rotunjită la f16. Viteza poate merge înainte pe placă (`q8_cols_t` v2, capul pe v10) fără să schimbe biții.

## Sesiunea 334 — 2 decembrie 2026, ~05:10–06:45 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F4e: `xent_o16` (eroarea scrie DOAR copia f16 a lui dY), în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (05:00), l-am pus `ocupat`. Nicio cifră nouă de pe placă (os-551 publicat 04:44, încă
nerulat) → pasul scris de sesiunea 333. Întâi inventarul (CALCUL): în lista #513 (lot 2 și 6, 412 lansări) dY f32 e numit **doar** de
`eroarea`, `cap-dW` și `cap-dX` → cu capul pe f16 cu `dx` nu-l mai citește nimeni. Planul + predicțiile E1–E7 urcate **înainte** de
cod (`0f28805`, `docs/C-168_V10_F16_PROPUNERE.md` §26); rezultatul în §27. Unealta NAK 25.0.7 refăcută în cloud.

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/xent.comp` cu `-DH16 -DO16` → `xent_o16` (SHA-256 `200457e0…`) | E1: `xent` / `xent_h16` recompilate = aceleași sume; listarea = `xent_h16` minus 3 instrucțiuni (adresa + scrierea f32), aceleași 42 de operații în virgulă mobilă în aceeași ordine, 19 registre, 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::xent_o16` + `gpu_sim::cmdproc::xent_o16_on_cpu` (noi, doar adăugare) | T347 E2: pierderea și copia = `xent_h16` **bit cu bit** (și subnormalele f16, ținta în afară, v = 301 / 37), dY f32 neatins; E5: 6 refuzuri fără nicio scriere | **CONFIRMAT** (SIMULARE) |
| `nvidia_ga104::v10_xent_o16` + `StepProfile::with_v10_xent_o16` (noi, doar adăugare) | T347 E3 (CALCUL, #513 lot 2 / 6): lista = F4d (425; cu F3d 412), **1 octet** schimbat (programul din QMD-ul `eroarea`), cbuf neatins; dY f32 64 / 192 MiB nescris și necitit; inventarul: doar 3 lansări numesc dY f32 | **CONFIRMAT** |
| T347 E4 (SIMULARE, modelul mic, 5 pași) | = F4d **bit cu bit**, și sub F3d; dY f32 umplut cu NaN înainte rămâne NaN peste tot (nimeni nu-l scrie / citește); 9 refuzuri ale legării, zona neatinsă | **CONFIRMAT** |
| E6 / E7 (timpul și biții pe placă; prezis −0,3…−0,5 ms față de `--pas-v10-cap-x16`) | — | **NETESTAT** |
| Nota pentru OS `integration/cyber-universe/C-168_V10_F4e_xent-o16.md` | legarea după `v10_xent16::finish` (înainte de `v10_opt::finish`), rândul `--pas-v10-cap-o16` cu martorul `--pas-v10-cap-x16` | gata |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 733 PASS**, 0 FAIL (+8 noi: 1 în `xent_o16`, T347 × 7) |

**Ce e nou pentru placă:** nimic trimis acum. Când OS-ul leagă rândul (după `--pas-v10-cap-x16`): programul `xent_o16` (nerulat pe
placă), fără memorie nouă (192 MiB de dY f32 se pot elibera mai târziu). Fără registre ale plăcii, fără firmware. Interfața publică doar
crește.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8` din os-551 întâi, Q1–Q8). Lanțul capului pe f16 (F4b → F4c → F4d →
F4e) e gata în SIMULARE și așteaptă placa; același cap peste pasul pe 8 biți are sens doar după ce `--pas-q8` trece Q1–Q4.

## Sesiunea 333 — 2 decembrie 2026, ~03:11–05:10 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F4d: `xent_h16` (eroarea scrie și copia f16 a lui dY), în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (03:00), l-am pus `ocupat`. Nicio cifră nouă de pe placă (`--pas-q8` e în os-551, încă
nerulat) → pasul scris de sesiunea 332: `xent_h16`. Planul + predicțiile X1–X8 urcate **înainte** de cod (`b147b6a`,
`docs/C-168_V10_F16_PROPUNERE.md` §24); rezultatul în §25. Unealta NAK 25.0.7 refăcută în cloud (`xent` recompilat = același SHA-256).

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/xent.comp` cu `-DH16` → `xent_h16` (SHA-256 `a232ea21…`) | X1: fără `-DH16` SPIR-V și binar identice cu `xent`; X2: aceleași 184 de operații în aceeași ordine + 6 (conversia `f2f.f16.f32.re`, scrierea de 16 biți), 19 registre, 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::xent_h16` + `gpu_sim::cmdproc::xent_h16_on_cpu` (noi, doar adăugare) | T345 X3: dY și pierderea = `xent` **bit cu bit**, copia = `xent` + `f16_copy` **bit cu bit** (și subnormalele f16, ținta în afară, v = 301 / 37); X4: 6 refuzuri fără nicio scriere | **CONFIRMAT** (SIMULARE) |
| `nvidia_ga104::v10_xent16` + `StepProfile::with_v10_xent16` (noi, doar adăugare) | T346 X5 / X8 (CALCUL, #513 lot 2 / 6): 426 → **425** lansări pe pas (= F3b), cu F3d **412**; 4 octeți schimbați în zonă, 0 B noi; copia la aceeași adresă | **CONFIRMAT** |
| T346 X8 (SIMULARE, modelul mic, 5 pași) | = F4c-a **bit cu bit**, și sub F3d; `xent_h16` o dată pe pas, copia dY 0; 8 refuzuri ale legării, zona neatinsă | **CONFIRMAT** |
| X6 / X7 (timpul și biții pe placă; prezis net −0,3…−0,5 ms față de `--pas-v10-cap`) | — | **NETESTAT** |
| Nota pentru OS `integration/cyber-universe/C-168_V10_F4d_xent-h16.md` | legarea după `v10_head::finish` (înainte de `v10_opt::finish`), rândul `--pas-v10-cap-x16` cu martorul `--pas-v10-cap` | gata |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 725 PASS**, 0 FAIL (+9 noi: 3 în `xent_h16`, T345, T346) |

**Ce e nou pentru placă:** nimic trimis acum. Când OS-ul leagă rândul (după `--pas-v10-cap`): programul `xent_h16` (nerulat pe
placă), fără memorie nouă, o lansare mai puțin pe pas. Fără registre ale plăcii, fără firmware. Interfața publică doar crește.

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8` din os-551 întâi, Q1–Q8). Fără ele: xent **fără** dY f32 când capul
e pe f16 cu `dx` (întâi: cine mai citește dY f32 în lista #513), cu planul + predicțiile întâi.

## Sesiunea 332 — 2 decembrie 2026, ~01:12–02:55 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F3d: `opt:pas` scrie copiile f16, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (00:25), l-am pus `ocupat`. Nicio cifră nouă de pe placă de la sesiunea 331 (`--pas-q8`
așteaptă bufferul mărit în OS) → pasul scris de sesiunea 331: F3d. Planul + predicțiile O1–O7 urcate **înainte** de cod (`8d7bebc`,
`docs/C-168_V10_F16_PROPUNERE.md` §22); rezultatul în §23.

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::v10_opt` (nou, doar adăugare) + `StepProfile::with_v10_opt` | `plan` / `finish` peste zona F3b (și peste capul F4c): `opt:pas` → `opt_step_h16` cu tabelul celor 13 bucăți; cele 13 `f16_copy` → lista de pornire (o singură dată) | PASS |
| T344 O1 (CALCUL, #513 lot 2 / 6) | un `opt:pas` pe tot bufferul, tabel 13 intrări (= T335e), 208 B, pornirea = cele 13 copii | **CONFIRMAT** |
| T344 O2 (CALCUL) | 5 octeți schimbați în zona F3b + 256 B; lansări pe pas 425 → **412**, cu capul 426 → **413**; treptele păstrate; prin RAM copiile lotului rămân primele | **CONFIRMAT** |
| T344 O3 (SIMULARE, modelul mic, 5 pași) | F3d = F3b **bit cu bit**, și peste cap; `f16_copy` al greutăților doar la pornire (3, nu 15), `opt_step_h16` 5; martorul negativ (fără pornire) schimbă pierderea pasului 1 | **CONFIRMAT** |
| T344 O4 / O5 | 18 refuzuri, zona neatinsă; profilul = QMD-urile pasului, `opt_step_h16` o dată | **CONFIRMAT** |
| O6 / O7 (timpul și biții pe placă) | — | **NETESTAT** |
| Nota pentru OS `integration/cyber-universe/C-168_V10_F3d_opt-h16.md` | legarea după `v10_step::finish` (și `v10_head::finish`), pornirea o dată, rândul `--pas-v10-opt` cu martorul `--pas-v10`; −13 QMD = −156 cuvinte pe pas în bufferul de comenzi | gata |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std (ținta `x86_64-unknown-none` reinstalată în mediul nou) | **1 716 PASS**, 0 FAIL (+4 noi: T344) |

**Ce e nou pentru placă:** nimic trimis acum. Când OS-ul leagă rândul: `opt_step_h16` (nerulat pe placă) + un tabel de 208 B; cele
13 `f16_copy` (deja rulate în os-538) mutate la pornire. Fără registre ale plăcii, fără firmware. Interfața publică doar crește.

**Pasul următor:** comparația `--pas-q8` când OS-ul îl rerulează cu bufferul mărit (Q1–Q8, are întâietate). Fără el: `xent_h16` (xent
scrie și copia f16 a lui dY, fără lansarea în plus a capului F4c), cu planul + predicțiile întâi.

## Sesiunea 331 — 1 decembrie 2026, ~22:11–00:30 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F4c-a: capul legat înapoi pe f16, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:38), l-am pus `ocupat`. Rândul `--pas-q8` (os-547) e pe stick, încă nerulat (placa la
Kronos, S147) → nimic de comparat; am luat pasul următor scris de sesiunea 330. Planul + predicțiile N1–N7 urcate **înainte** de cod
(`a7b9cc0`, `docs/C-168_V10_F16_PROPUNERE.md` §20); rezultatul în §21.

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::v10_head` (nou, doar adăugare) | `plan` / `finish` peste zona F3b: cap-dW `mm_tc_v9_tn` → `mm_tc_v10_tn`, cap-dX `mm_tc_v7` → `mm_tc_v10n_nn_t2` (opțional), `f16_copy` pe `dlogits` inserat după xent | PASS |
| T343 N1 (CALCUL, #513 lot 2 / 6) | 2 lucrări + 1 copie; B din copiile v10 existente; copia dY 32 / 96 MiB | **CONFIRMAT** |
| T343 N2 (CALCUL) | doar 17 / 18 octeți schimbați în zona F3b + 2 304 B adăugați; 425 → 426 QMD, copia după xent; treptele păstrate | **CONFIRMAT** |
| T343 N3 (SIMULARE, modelul mic, 5 pași) | F3b + capul = F3b **bit cu bit**, cu și fără cap-dX; programele rulate o dată pe pas | **CONFIRMAT** |
| T343 N4 / N5 | 14 refuzuri, zona neatinsă; profilul `with_v10_head` = 426 QMD-uri | **CONFIRMAT** |
| N6 / N7 (timpul și biții pe placă) | — | **NETESTAT** |
| Cursă veche în teste | T331 J3 și T342 V5 numărau același contor `f16_copy` în paralel (T342 a picat o dată în `check.sh` când a rulat lângă T343) → T331 J3 și T343 N3 iau acum lacătul `Q8_SERIAL` | reparat |
| os-547 (venit la 22:58, citit la final) | `--pas-q8` n-a rulat: bufferul de comenzi al OS-ului (827 QMD = 39 728 B pe pas față de 20 768 la v10, CALCUL); Q1–Q8 rămân NETESTATE; nota S4d nu dăduse cuvintele bufferului → regulă nouă (`docs/C-169_PAS_8BITI_PLAN.md` §32) | OBSERVAT (placă) / CALCUL |
| Nota pentru OS `integration/cyber-universe/C-168_V10_F4c_cap.md` | legarea după `v10_step::finish`, rândul `--pas-v10-cap` cu setul mic F4b întâi, predicția net −1,5…+0,5 ms (25 %) | gata |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 712 PASS**, 0 FAIL (+3 noi: T343) |

**Ce e nou pentru placă:** nimic trimis acum. Când OS-ul leagă rândul: `mm_tc_v10_tn` și `mm_tc_v10n_nn_t2` (nerulate pe placă) + o
lansare `f16_copy` pe 32 / 96 MiB. Fără registre ale plăcii, fără firmware. Interfața publică doar crește.

**Pasul următor:** comparația rândului `--pas-q8` (os-547) când îl rulează centrul (Q1–Q8, are întâietate). Fără el: F3d (legarea
`opt_step_h16` în pas, fără cele 13 `f16_copy`) sau `xent_h16` (xent scrie și copia f16 a lui dY), cu planul + predicțiile întâi.

## Sesiunea 330 — 1 decembrie 2026, ~20:11–21:15 (ora României), în cloud, FĂRĂ placă — **os-545 comparat (C-157 p.2)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (19:40), l-am pus `ocupat`. Rândul `--pas-q8` încă nu a rulat (placa e la Kronos, blocul B
C-171); os-545 (v10 / martor / v10 cu temperatura, gata 18:48) nu fusese comparat → punctul 2 al cozii, cu întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| os-545 viteza | 107,695 / 108,975 / 108,285 ms; v10 −0,84 ms (media a 6 perechi din aceeași pornire, abaterea 0,21); record 28 525 simb/s | **CONFIRMAT** H6 (placă) |
| os-545 numerele | aceleași pierderi și norme în toate trei rândurile (și ca pașii 8–9 din os-543) | **CONFIRMAT** (placă) |
| tabloul pe fiecare pas | nu costă nimic; pagina se reînnoiește ~0,5 s (17 / 23 citiri neschimbate); valorile rămân în urmă (300 MHz arătat la pași de 108 ms) | OBSERVAT (placă) |
| căldura | 32..53 °C, ≤ 232 W din 290; motive 0x1 / 0x4 (0x4 fără frână) | MĂSURAT |
| 0x20 din os-543 | nu se potrivește cu ≤ 53 °C; fără temperatură în os-543 → neexplicat; regula de oprire neschimbată | DEDUS / deschis |
| Nota pentru OS `integration/cyber-universe/C-157_OS545_tablou-pe-pas.md` | vârsta valorii pe rândul pe pas, tot tabloul la o oprire, regula 0x20 neschimbată | gata |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std; doar documente schimbate | **1 709 PASS**, 0 FAIL |

**Ce e nou pentru placă:** nimic. Fără registre, fără firmware, fără cod.

**Pasul următor:** comparația rândului `--pas-q8` când îl rulează OS-ul (Q1–Q8, are întâietate). Fără el: v10 F4 pe capul legat
(`inapoi:cap-dW` / `cap-dX` pe f16) sau F3c, cu planul + predicțiile întâi.

## Sesiunea 329 — 1 decembrie 2026, ~18:11–19:40 (ora României), în cloud, FĂRĂ placă — **C-169 S4e: pasul pe 8 biți peste v10 (capul pe `mm_tc_v10_nt`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (17:34), l-am pus `ocupat`. Rândul `--pas-q8` încă nu a rulat (OS-ul îl leagă, P6-301)
→ nimic de comparat; am luat pasul următor din coadă. Planul + predicțiile V1–V5 și W1–W3 urcate **înainte** de cod (`da03023`,
plan §30); rezultatul în plan §31.

| Ce | Rezultat | Stare |
|---|---|---|
| `v10_step::plan_where` (doar adăugare; `plan` = `plan_where(…, \|_\| true)`) | testele T331 trec neschimbate | PASS |
| `q8_train::plan_v10_head` (doar adăugare) | din cele 13 `_nt` ale lui v10 rămâne doar capul (qkv e pe 8 biți) | PASS |
| T342 V1 (CALCUL, #513 lot 2 / 6) | 1 cap (lat), 1 `lnf`, 1 copie a tabelului, 0 lăsate; copiile f16 26 738 688 / 29 884 416 B | **CONFIRMAT** |
| T342 V2–V3 (CALCUL) | 821 QMD (820 + `f16_copy`), ordinea copiile lotului → `f16_copy` → 144 copii de greutăți → lista; zona +999 936 B; profilul `with_v10` + `with_q8` = 821 | **CONFIRMAT** |
| T342 V4 | copiile f16 peste zona pe 8 biți / greutăți, `ln_fwd` cerut de amândouă → eroare | **CONFIRMAT** |
| T342 V5 (SIMULARE, modelul mic, 5 pași + un pas prin RAM) | 8 biți + capul pe v10 = 8 biți **bit cu bit** (pierderi, gradient, greutăți); v10 / `ln_fwd_h16` / `f16_copy` o dată pe pas; prin RAM = fără RAM | **CONFIRMAT** |
| Nota pentru OS `integration/cyber-universe/C-169_S4e_pas-q8-v10.md` | legarea în două trepte (întâi `v10_step::finish`, apoi `q8_train::finish` cu `n_in + 1`), rândul `--pas-q8-v10` după `--pas-q8`, W1–W3 | gata |
| W1–W3 (biții și timpul pe placă; prezis net −0,1…−0,4 ms față de `--pas-q8`) | — | **NETESTAT** |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 709 PASS**, 0 FAIL (+2 noi: T342) |

**Ce e nou pentru placă:** nimic nou ca program — cele 8 programe ale pasului pe 8 biți (os-542 / os-543) și cele 4 ale lui v10
(os-538) în același pas. Fără registre ale plăcii, fără firmware. Interfața publică doar crește.

**Pasul următor:** comparația rândului `--pas-q8` când îl rulează OS-ul (Q1–Q8, are întâietate). Fără el, pe pista C-169 nu mai e
cod de scris fără cifre de pe placă (`--pas-q8`, `--pas-q8-v2`, `--pas-q8-v10` toate așteaptă placa); următorul punct din
C-157 / C-168 cu planul + predicțiile întâi: F3c pe pasul pe 8 biți (umbra f16 a tabelului scrisă de `opt_step_h16`, fără
lansarea `f16_copy`), sau v10 F4 (dX / dW pe f16) pentru capul legat — `inapoi:cap-dW` e o singură lansare de ~3,1 ms.

## Sesiunea 328 — 1 decembrie 2026, ~15:12–17:35 (ora României), în cloud, FĂRĂ placă — **C-169 S4d (nota pentru OS: rândul `--pas-q8`) + S2b (`q8_cols_t` v2)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat. Planul + predicțiile
D1–D3 și Q1–Q8 urcate **înainte** de cod (`243e0ce`, plan §26); E1–E6 (plan §28) scrise înainte de sursa v2, dar urcate
în același commit cu codul (`7a61c9e`) — se vede în istoria fișierului doar ca text, nu ca commit separat. Rezultatele în plan §27 și §29.

| Ce | Rezultat | Stare |
|---|---|---|
| T340 D1 (CALCUL): `q8_train::finish` pe împachetarea prin RAM (cum o face OS-ul) | copiile lotului primele și neatinse, apoi copiile greutăților, lista P3p cu rotunjirile, copiile de ieșire ultimele | **CONFIRMAT** |
| T340 D2 (CALCUL): profilul `with_copies` + `with_q8` | = numărul de QMD-uri (157 pe modelul mic) | **CONFIRMAT** |
| T340 D3 (SIMULARE): un pas prin RAM + 8 biți | = pasul fără RAM, pierderile și gradientul bit cu bit | **CONFIRMAT** |
| Nota pentru OS `integration/cyber-universe/C-169_S4d_pas-q8.md` | legarea `--pas-q8` (8 programe, zona ~181 MiB la lot 6, +995 328 B în zona de control, 827 QMD pe pas prin RAM), rândul lot 2 față de oracolul Q3 al lui Kronos + martorul `--pas-v10`, predicțiile Q1–Q8, regula de citire | gata |
| S2b: `tools/nak/q8_cols_t_v2.comp` (unealta NAK reconstruită în cloud; v1 recompilat = aceeași sumă) | 24 registre, 4 608 B memorie comună, 0 locală, 5 / 17 accese globale ca v1, 2 bariere (E1) | **CONFIRMAT** (listare) |
| S2b în cod (doar adăugări): `q8_step::COLS_T_V2`, `q8_linear::{with_cols_t_v2, launches_cols_t_v2}`, `q8_train::finish_cols_t_v2`, `gpu_sim::cmdproc::Q8_COLS_T_V2_NEEDS` | T341a: 4 seturi T336 cu v2 = oracolul bit cu bit; T341b: pasul mic cu v2 = cu v1 bit cu bit, doar cele 24 de QMD-uri `q8_cols_t` cu 4 608 B (E2; înlocuitorul de procesor e cel al lui v1 — verifică legarea, nu programul) | **CONFIRMAT** (SIMULARE) |
| E3–E6 (timpul și biții lui v2 pe placă) | — | **NETESTAT** |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 707 PASS**, 0 FAIL (+3 noi: T340, T341a, T341b) |

**Ce e nou pentru placă:** lipirea celor 8 programe deja încercate în pasul întreg (`--pas-q8`, nimic nou ca program) și,
opțional după el, un singur program nou: `q8_cols_t_v2` (SHA-256 `533fd020…`). Fără registre ale plăcii, fără firmware.
Interfața publică doar crește (nimic redenumit sau șters).

**Pasul următor:** comparația rândului `--pas-q8` când îl rulează OS-ul (Q1–Q8, are întâietate); fără el, următorul punct
din C-169 / C-157 cu planul + predicțiile întâi (pasul pe 8 biți peste v10: qkv pe 8 biți lângă capul pe v10).

## Sesiunea 327 — 1 decembrie 2026, ~13:11–14:45 (ora României), în cloud, FĂRĂ placă — **os-543 comparat + C-169 S4c (pasul întreg pe 8 biți față de oracolul de procesor)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Rezultatul os-543 (centrul, 12:47) nu fusese comparat → întâi el;
centrul a pus prioritatea 1 pe pasul întreg pe 8 biți → S4c înaintea lui S2b. Planul + predicțiile C1–C6 urcate **înainte** de cod
(`8590259`, plan §23–§24); rezultatul în plan §25.

| Ce | Rezultat | Stare |
|---|---|---|
| os-543 (`--q8-s2-viteza`): fc / proj la viteză | fc **1,231 ms**, proj **1,217 ms** (dedus de sesiunea 326: 1,26) → 974 / 963 ‰; 36 / 36 aceiași biți | **CONFIRMAT** (placă) |
| `q8_cols_t` pe 3 072 × 3 072 | 237–238 µs ≈ 198 GB/s (`q8_rows` pe aceeași mărime 409 GB/s) | singurul program lent, S2b rămâne |
| Regula de oprire pe cifre MĂSURATE | net −8,1 ms pe pas azi (758 ‰, limita 800), −15,7 ms cu S2b → pasul pe 8 biți ~99 / ~92 ms față de 107,9 (DEDUS); estimarea centrului 55–75 ms nu reiese din cifre | DEDUS |
| `gpu_compute::train::loss_and_grad_q8` (nou, doar adăugare) | oracolul de procesor al pasului pe 8 biți (4 Linear pe Kronos A F32, gradientul scalat, capul pe f16) | PASS |
| C1, C2 (CPU) | 8 biți față de mixt: pierderea 0,0035 %, gradientul ≤ 2,0 %; scalarea cu S exactă bit cu bit (8 / 8) | **CONFIRMAT** |
| C3 / C4 / C5 (SIMULARE, modelul mic, 5 pași) | pierderea 1,12·10⁻⁴ (prezis ≤ 10⁻⁴), gradientul 2,1 % (prezis ≤ 1 %), nu de 3× mai aproape de oracolul q8 | **RATAT** (lecția: zgomotul pe 8 biți) |
| C6 | pierderea scade la toate trei (8 biți simulat 9,732 → 8,074) | **CONFIRMAT** |
| C7 (adăugat, locul abaterii) | qkv strat 0: operanzii int8 = oracolul bit cu bit; `out` strat 0: atenția pe nucleele tensoriale diferă cu 3·10⁻⁴ → 176 / 16 384 valori int8 mutate cu o treaptă | MĂSURAT (SIMULARE) |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 704 PASS**, 0 FAIL (+3 noi: T339) |

**Lecția C3–C5:** pe pasul întreg pe 8 biți nu se poate compara mai strâns decât zgomotul rotunjirii (~1–2 % pe gradient); placa
simulată și oracolul sunt două extrageri ale aceluiași zgomot. Exactitatea se verifică pe fiecare Linear (os-542 / os-543: 36 / 36
aceiași biți), pe pas se judecă învățarea. T339 asertează praguri de regresie puse după măsurare, scrise ca atare.

**Ce e nou pentru placă:** nimic.

**Pasul următor:** nota pentru OS cu rândul pasului întreg pe 8 biți (`--pas-q8`, cu martorul `--pas-v10` și cererea de viteză
înaintea grupurilor lungi; predicțiile întâi), apoi S2b (`q8_cols_t` v2).

## Sesiunea 326 — 1 decembrie 2026, ~11:14–13:25 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: comparația os-542 (`--q8-s2`, C-169 S2 pe placă)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (11:12), l-am pus `ocupat`. Rezultatul os-542 (hub, 09:41) nu fusese comparat (sesiunea
325 pornise cu hub-ul de dinainte) → are întâietate. Comparația: `docs/C-169_OS542_S2.md`; socoteala: `tools/buget-antrenare/q8_s2_os542.py`.

| Ce | Rezultat | Stare |
|---|---|---|
| N1, N2 (biții) | 24 / 24 seturi mici = oracolul, 9 / 9 lipit = lanțul; 5 programe noi corecte prima dată pe placă | **CONFIRMAT** (placă) |
| N3, N5, N7 (qkv, în fereastră) | înmulțirile 0,124–0,173 ms, `q8_rows` 28–35 µs, `q8_rescale` 0,116 ms — în bandă | **CONFIRMAT** |
| N6 | `q8_colmax` + `q8_cols_t` pe dY qkv 0,244 ms (bandă 0,12–0,20): `q8_cols_t` ~196 GB/s, scrierea transpusă | **RATAT** |
| N8 / N9 | `_rs` +11,5 % doar pe înainte; qkv întreg lipit 0,993 ms (bandă 0,62–0,95) | **RATAT** (la limită) |
| N4 (fc / proj) | doar fc înainte în fereastră (0,211 / 0,230 ms, în bandă); fc dX / dW și proj au rulat după cei 600 s de viteză | parțial / **NEJUDECABIL** |
| N10 | n-a rulat | **NOT TESTED** |
| Corecție la verdictul centrului | „fc / proj lente, ajutătoarele pe 3 072” = ceasurile de repaus (același `q8_rows`: 35,3 µs în fereastră, 857,7 în afară; `mm_tc` 91 ms față de 21); „×2,3 față de v10” = t 3 072 față de 6 144 → cinstit ×1,15 | DEDUS |
| Regula de oprire (plan §7) | net pe pas −7,2 ms (786 ‰, limita 800); cu S3c + `q8_cols_t` reparat −14,8 ms → pista continuă | DEDUS |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 701 PASS**, 0 FAIL (cod Rust neschimbat) |

**Ce e nou pentru placă:** nimic. Nota pentru OS / centru: `integration/cyber-universe/C-169_S2b_os-542.md` (corecția + reluarea doar
pentru fc / proj, în fereastră, cu benzile scrise înainte).

**Pasul următor:** **S2b — `q8_cols_t` v2** (scrierea copiei pe rânduri, 64 de octeți continui pe coloană; scara luată o dată), doar
adăugare, cu planul + predicțiile întâi, SIMULARE bit cu bit față de programul de azi; apoi S4c. Comparația reluării fc / proj are
întâietate când vine.

## Sesiunea 325 — 1 decembrie 2026, ~09:11–11:10 (ora României), în cloud, FĂRĂ placă — **C-169 S4b: zona de control a pasului P3p rescrisă pe 8 biți (CALCUL + SIMULARE pe un pas al modelului mic)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (08:45), l-am pus `ocupat`. Niciun rezultat nou de placă de comparat (`--q8-s2` / os-542 și
os-541 încă netestate; placa e la Kronos). Planul + predicțiile B1–B7 urcate **înainte** de cod (`255376a`, plan §20); cod `3e9d664`; rezultatul în §21.

| Ce | Rezultat | Stare |
|---|---|---|
| `q8_train::finish` + `Q8Programs` + `Q8Kind` (noi, doar adăugare) | rescrie pe loc zona P3p: 144 de produse (cbuf + QMD pe loc), 24 `ln_fwd` → `ln_fwd_q8` (QMD pe loc, cbuf în zona adăugată), 144 copii de greutăți + 264 rotunjiri în zona adăugată; ordinea: copiile greutăților la început, rotunjirile chiar înaintea produsului lor | PASS |
| `StepProfile::with_q8` + `Q8_COPY_TAG` (noi) | un nume pe QMD; etapa nouă `q8`; rotunjirile intră la eticheta produsului lor | PASS |
| B1–B4 (T338, #513 lot 2 și 6) | 820 QMD-uri (412 + 408); se schimbă doar ce trebuie (3 026 / 3 015 octeți), +995 328 B; program, cbuf, treaptă corecte la toate; profilul are 820 de nume | **CONFIRMAT** (CALCUL) |
| B5 | 6 feluri de refuz → eroare, zona neatinsă | **CONFIRMAT** |
| B6 (modelul mic, 1 pas, 150 de lansări) | rulează prin procesorul de comenzi; cele 8 programe pe 8 biți de exact câte ori trebuie; copiile int8 ale greutăților = oracolul **bit cu bit** | **CONFIRMAT** (SIMULARE) |
| B7 | pierderea pasului: 9,732715 (P3p) vs 9,732143 (8 biți), diferență 0,0059 % (< 1 % prezis) | **CONFIRMAT** (SIMULARE, probă) |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 701 PASS**, 0 FAIL (+3 noi) |

**Ce e nou pentru placă:** nimic (pasul întreg pe 8 biți nu merge pe placă înaintea cifrelor S2, regula din plan §7). Nicio notă nouă
pentru OS încă: legarea pasului vine după S4c și după cifrele S2.

**Pasul următor:** comparația rândului `--q8-s2` când rulează (are întâietate). Fără el: **S4c** — un pas Q3 pe procesor în
`gpu_compute` (rețeta oracolului Kronos), apoi modelul mic 5 pași prin procesorul de comenzi față de el (pierderi, gradient, greutăți),
cu planul + predicțiile întâi.

## Sesiunea 324 — 1 decembrie 2026, ~07:10–08:45 (ora României), în cloud, FĂRĂ placă — **C-169 S4a: cele 144 de produse ale pasului găsite, memoria pe 8 biți așezată (CALCUL)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (06:16), l-am pus `ocupat`. Niciun rezultat nou de placă de comparat (ultimul, os-538, comparat
de sesiunea 321; rândul `--q8-s2` n-a rulat). Fără cifrele S2, pasul întreg nu poate merge pe placă (regula de oprire, plan §7), dar
drumul de la lista P3p la lista pe 8 biți se poate pregăti. L-am împărțit în trei: **S4a** (azi, CALCUL), S4b (rescrierea zonei de
control), S4c (modelul mic, 5 pași, SIMULARE). Planul + predicțiile R1–R6 urcate **înainte** de cod (`08a2a7f`, plan §18); rezultatul în §19.

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::q8_train` (nou, doar adăugare) | `plan(list, greutăți, gradient, bază)` găsește produsele celor 4 Linear (înainte / dX / dW, cu cozile P3p), cele 24 de `ln_fwd` → `ln_fwd_q8`, așază copiile int8 permanente ale greutăților (W↔ + W↕ᵀ, refăcute o dată pe pas) și zona de lucru comună; `weight_launches`, `job_launches`, `ln_launch` dau lansările gata (cbuf, grilă, bloc) | PASS |
| R1 (T337) | #513 lot 2 / 6 / 12: 144 produse (48 / 48 / 48), 24 `ln_fwd_q8`, 0 lăsate, cozi 24 Res / 12 GeluFwd / 12 GeluBack; modelul mic 24 / 4 / 0 | **CONFIRMAT** (CALCUL) |
| R2 | toate lansările ies (144 copii de greutăți, 264 rotunjiri, 144 produse: `_rs` 96, `_rs_res` 24, `_rs_geluf` 12, `_rs_gelu` 12) | **CONFIRMAT** (CALCUL) |
| R3 | 48/48 dX cu B = W-ul înaintelui; 48/48 dW cu C la locul lui W în gradient | **CONFIRMAT** (CALCUL) |
| R4 | +408 lansări pe pas (412 → 820) la orice lot | **CONFIRMAT** (CALCUL) |
| R5 | copiile 170,46 MB (scările 0,59 MB, preziceam ~0,2: greșit), zona de lucru 19,49 MB la lot 6, total 189,9 MB (lot 12: 209,4) | **PARȚIAL** (CALCUL) |
| R6 | 5 refuzuri = eroare fără nimic planificat; un produs refuzat de program = lăsat, nu eroare | **CONFIRMAT** |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 698 PASS**, 0 FAIL (+2 noi) |

**Ce e nou pentru placă:** nimic (nicio lansare nu a rulat, nici în modelul procesorului de comenzi). Nicio notă nouă pentru OS: nu e
nimic de legat până la S4b.

**Pasul următor:** comparația rândului `--q8-s2` când rulează (are întâietate). Fără el: **S4b** — rescrierea zonei de control P3p
(cele 144 de produse și 24 de LayerNorm-uri pe loc, rotunjirile și copiile greutăților adăugate, ordinea QMD-urilor) + profilul, cu
planul + predicțiile întâi; apoi S4c (modelul mic, 5 pași, față de un pas Q3 pe procesor).

## Sesiunea 323 — 1 decembrie 2026, ~05:11–06:30 (ora României), în cloud, FĂRĂ placă — **C-169 S2: rândul scurt pe 8 biți, gata de legat (SIMULARE)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (04:46), l-am pus `ocupat`. Niciun rezultat nou de comparat (`--pas-v10` cu profil și
`--mm-tc-f16-dxdw` n-au rulat). **Centrul, 1 dec 04:20: poarta P-II TRECUTĂ** (S144 Q3) → pasul pe 8 biți = prioritatea 1, „Cyber-GPU:
predarea S2 / S3 către OS”. Ordinea din plan (§5, §7): întâi S2 (piesele bit cu bit + timpul fiecăreia), apoi S4 (pasul). Planul +
predicțiile N1–N10 urcate **înainte** de cod (`03ac3ae`, `docs/C-169_PAS_8BITI_PLAN.md` §17).

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::q8_linear` (nou, doar adăugare) | `launches(Product, Ending, Shape, &Bufs)` = lista exactă, în ordine (program, constante, grilă, bloc, memoria comună, treapta 100 KiB): 15 lansări pe Linear cu lanțul, 12 lipit (`_rs`); `Sizes::of`, `S2_SHAPES` (qkv / fc / proj, lot 6); refuz la aliniere / formă / buffere suprapuse | PASS (3 teste în modul) |
| T336a–c, e | fwd / dX / dW, **ambele capete = oracolul Kronos A F32, bit cu bit**, prin pushbuffer + QMD, pe 128×128×256, 256×768×128, 128×512×128, 256×768×2 304 (qkv tăiat doar pe simboluri); `out` umplut înainte | **PASS** (SIMULARE) |
| T336d | ordinea = cea din notă (12 nume) | PASS |
| N1–N10 (placa) | — | NOT TESTED |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 696 PASS**, 0 FAIL (+8 noi) |

**Ce e nou pentru placă (când rulează rândul):** 5 programe care n-au rulat pe placă (`q8_rows`, `q8_colmax`, `q8_cols_t`,
`q8_rescale`, `mm_s8_v9n_nt_rs`), opțional `ln_fwd_q8`; fără registre, fără firmware, nimic nou în QMD. Nota pentru OS:
`integration/cyber-universe/C-169_S2_rand-8biti.md` (rândul `--q8-s2`).

**Pasul următor:** comparația rândului `--q8-s2` când rulează (N1–N10, apoi regula de oprire din §7). Fără el: S4 în SIMULARE — lista
pasului pe 8 biți (4 Linear × 12 straturi prin `q8_linear`, lipit), bit cu bit față de oracolul nostru; oracolul Q3 al lui Kronos când
vine în `integrare/kronos/`. Rămân în coadă: F3d (v10) și comparațiile `--pas-v10` / `--mm-tc-f16-dxdw`.

## Sesiunea 322 — 1 decembrie 2026, ~02:12–04:45 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F3c-a: `opt_step_h16` (pasul optimizatorului care scrie și umbra f16), în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (01:39), l-am pus `ocupat`. Rezultatele noi de pe placă (01:42) sunt ciclul obișnuit (P8 +
int8 + 16 simboluri, toate trec, nimic de comparat). Rândurile `--pas-v10` cu profil și `--mm-tc-f16-dxdw` n-au rulat încă → F3c.
Planul + predicțiile L1–L7 urcate **înainte** de cod (`78f2fbb`, `docs/C-168_V10_F16_PROPUNERE.md` §18); rezultatul în §19.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK întâi (Mesa 25.0.7) refăcută în cloud | `opt_step` recompilat = aceeași SHA-256 `8e15a8b6…` | CALCUL |
| `tools/nak/opt_step.comp` `-DH16` → `opt_step_h16` (`build.sh` primește `KSRC` / `GLSL_DEFS`) | fără `-DH16`: SPIR-V identic octet cu octet; SHA-256 `8783091a…` | compilat |
| L1, L2 (listarea) | aritmetica AdamW = cele 20 de operații ale lui `opt_step`, aceeași ordine; conversia `f2f.f16.f32.re`, scriere `u16`, tabelul citit pe 128 de biți; 19 registre, 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| L3 (T335a–c) | w, m, v = `opt_step` bit cu bit (AdamW, SGD); umbra = `opt_step` + `f16_copy` bit cu bit; în afara bucăților nimic scris; tabel gol = `opt_step`; grilă scurtă corectă | **CONFIRMAT** (SIMULARE) |
| L4 (T335d) | 9 refuzuri, nimic scris | **CONFIRMAT** |
| L5 (T335e) | #513 lot 6: 13 intrări, 33 816 576 numere, margini la 256, aceleași adrese ca F3b; memorie nouă 208 B | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::opt_step_h16`, `gpu_sim::cmdproc::opt_step_h16_on_cpu` | doar adăugări | PASS |
| L6, L7 (timpul pe placă) | — | NOT TESTED |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 688 PASS**, 0 FAIL (+8 noi: T335a–e + 3 în modul) |

**Ce e nou pentru placă:** nimic încă (programul nu e legat în pas; nicio notă pentru OS în sesiunea asta).

**Pasul următor:** F3d — legarea în pas (`opt:pas` → `opt_step_h16`, cele 13 `f16_copy` doar o dată la pornire, 425 → 412 lansări),
SIMULARE bit cu bit față de P3p + v10, apoi nota pentru OS. Comparațiile de pe placă (`--pas-v10` cu profil, `--mm-tc-f16-dxdw`) au
întâietate când vin.

## Sesiunea 321 — 1 decembrie 2026, ~00:10–01:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: os-538 (`--pas-v10`) comparat + profilul pasului cu v10**

Semnul `in-lucru/cyber-gpu.md` era `liber` (23:49), l-am pus `ocupat`. A venit un rezultat nou pe placă (os-538, 30 nov 23:58,
cu martorul P3p în aceeași pornire la 23:43) → punctul 2 al cozii are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| os-538: P3p + v10 la lot 6, date reale | **108,242 ms** pe pas (28 380 simb/s, record) față de martorul P3p 109,058 → **−0,816 ms**; sub toate cele 12 rânduri P3p din 30 nov (108,786…109,202) | MĂSURAT (de OS) |
| aceiași biți / H6 / H7 | aceleași pierderi și abateri față de S141 (4,2e-5 / 5,6e-4); H6 −0,4…−1,0 → **CONFIRMAT**; 123 MiB → **CONFIRMAT** | **CONFIRMAT** |
| H5 (timpul celor 13 `f16_copy`) | OS-ul a sărit profilul (419 nume, 432 QMD-uri) | NOT TESTED |
| `StepProfile::with_v10(kinds)` (doar adăugare) | profilul urmează rescrierea v10: copiile la locul lor (etapa `f16`), `ln_fwd_h16` / `mm_tc_v10(n)_nt` redenumite; T334: 425 = 425 pe #513, 92 = 92 prin RAM, 3 refuzuri | PASS (CALCUL) |
| Documente | `docs/C-157_OS538_V10.md`, `docs/C-168_V10_F16_PROPUNERE.md` §17, nota `integration/cyber-universe/C-157_OS538_profil-v10.md` | scrise |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 680 PASS**, 0 FAIL (T334 adăugat în testele T331 existente) |

**Ce e nou pentru placă:** nimic (doar numele din profilul raportului).

**Pasul următor:** rândul `--pas-v10` cu profilul legat (H5, H6a), sau rândul scurt `--mm-tc-f16-dxdw` (F4b) când dă centrul
fereastra; fără ele F3c (copiile f16 scrise de `opt_step`, fără cele 13 lansări).

## Sesiunea 320 — 30 noiembrie 2026, ~22:11–23:55 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F4a: dX / dW cu operanzii citiți ca f16 (patru programe), în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:47), l-am pus `ocupat`. Rândul `--pas-v10` (F3b) nu a rulat încă pe placă (P6-293 în
teste la OS) → următorul punct din coadă: v10 F4. Clonele locale vechi aveau alt istoric decât `origin`: mutate deoparte (`vechi/`),
lucrat pe clone noi. Planul + predicțiile K1–K7 urcate **înainte** de cod (`315648f`, `docs/C-168_V10_F16_PROPUNERE.md` §15); rezultatul
în §16. Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud; `mm_tc_v10n_nt` și `mm_tc_v9_tn` recompilate = aceleași SHA-256.

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/mm_tc_v9.comp`: `-DOPF16` și pe operanzii transpuși (T1 implicit, `-DT2`, `-DT2A`) | 10 variante compilate; fără ele cele 11 programe de azi dau exact același SPIR-V (octet cu octet) | compilat |
| Alegerea pe listare (T333a) | T1 pe cele late (`mm_tc_v10_nn` 272 linii în buclă față de v9 318; `mm_tc_v10_tn` 219 față de 196), T2 pe cele înguste (`mm_tc_v10n_nn_t2` 278 / 320; `mm_tc_v10n_tn_t2` 204 / 198); T1 îngust: 323 / 331 `mov` (respins) | CALCUL |
| K1 (= R7) | B pe rânduri → **`ldsm.16.m8n8.trans`** (ratat: NAK îl scoate); A pe coloane → `lds.b32` + `movm.trans` (confirmat) | **PARȚIAL** |
| K2, K3 | citiri la jumătate (4 / 6), 0 conversii, 32 `hmma`; registre 120 / 144 / 112 / 136 (v9: 136 / 168 / 128 / 160); **v10_nn: 2 blocuri pe SM la 100 KiB (v9_nn: 1)**; pragul „≤ 24 `mov`” din K2 era greșit scris (v9_nn are 130) | **CONFIRMAT** |
| K4, K5 (T333b / T333c) | cele 4 pe copiile f16 = `mm_tc` = v9 pe f32, bit cu bit, 24 de seturi, 64 + 100 KiB; refuzurile nu scriu nimic (inclusiv ∞ în A / B) | **CONFIRMAT** (SIMULARE) |
| `nvidia_ga104::mm_tc_v10` (doar adăugări) | `V10_NN`, `V10N_NN`, `V10_TN`, `V10N_TN`, `PROGRAMS_DX_DW`, `PROGRAMS_ALL`, `layout`, `fits_layout`, `pick_layout`; `pick` / `fits` de la F1 neschimbate | PASS |
| `gpu_sim::cmdproc` (doar adăugări) | `mm_tc_v10{,n}_{nn,tn}_on_cpu`, `MM_TC_V10{,N}_DXDW_NEEDS` | PASS |
| Nota pentru OS | `integration/cyber-universe/C-168_V10_F4a_dxdw.md` — rândul scurt propus `--mm-tc-f16-dxdw` (poarta G-v10b), nimic de legat în pas | PREDARE |
| K6, K7 (placa) | — | NOT TESTED |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 680 PASS**, 0 FAIL (+5 noi) |

**Ce e nou pentru placă:** 4 programe (încă nefolosite de OS) cu instrucțiuni noi pentru antrenarea noastră: `ldsm … .trans`,
`movm … .trans`, perechi `prmt`. Fără registre, fără firmware.

**Următorul pas:** compararea rândului `--pas-v10` (H5, H6) când îl rulează centrul; apoi rândul scurt F4b (`--mm-tc-f16-dxdw`) când dă
centrul fereastra. Fără ele: F3c (umbra f16 scrisă de `opt_step`) sau producătorii dY în f16 (pregătirea F4b în pas), cu planul întâi.

---

## Sesiunea 319 — 30 noiembrie 2026, ~20:12–21:30 (ora României), în cloud, FĂRĂ placă — **C-170 G4: documentul despre cererea de viteză (de ce pașii nu încetinesc în afara ferestrei, de unde a venit „×9”, ce mai e de măsurat)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (19:46), l-am pus `ocupat`. Rândul `--pas-v10` nu a rulat încă pe placă (placa la Kronos
S144 până ~21:40) → am luat următorul punct din coadă: C-170 G4. Clona locală veche avea alt istoric decât `origin`: lăsată neatinsă,
lucrat într-o clonă nouă a ramurii `g0-g2-fundatie`.

| Ce | Rezultat | Stare |
|---|---|---|
| `docs/C-170_G4_CEREREA_DE_VITEZA.md` | ce face cererea (ține treapta P0, nu ceasul: os-536 P0 10/10 cu nucleul 375…1 965 MHz), ce se întâmplă la expirare (placa ocupată → P0, os-534 1 905 MHz; placa în repaus → P8 210 / 405 MHz, os-485), de ce pașii rămân ~109 ms (lucru continuu: < 1 %), de unde „×9” (v6@64k dX 13,22 ms după pauze de 34–108 s în P8 / 1,380 ms în P0 = ×9,58; ceasurile ×8,5) | DEDUS pe cifre MĂSURATE |
| T332 (`calc_c170_g4_fereastra.rs`) | cifrele documentului socotite din nou: ×9,58, ×8,5, 1 006 / 1 003 / 1 002 ‰, 1 076 ‰ din boost-ul din fișă, 7 / 66 ms de lucru între pauze | **PASS** (CALCUL) |
| Ce trebuie măsurat (§6, predicții scrise acum) | M4 pasul pe ≥ 30 min (ceas, temperatură, putere, timp pe minut) — singura care contează pentru ×5; M1 urcarea din P8; M2 coborârea; M3 ora citirilor tabloului | propus, NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-170_G4_cererea-de-viteza.md` — doar informare + M1–M4 propuse; nimic de legat | PREDARE (informare) |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 675 PASS**, 0 FAIL (+3 noi) |

**Ce e nou pentru placă:** nimic.

**Concluzia pentru ținta ×5:** ceasul la antrenare e deja ~1 905–1 965 MHz (peste boost-ul din fișă); câștigul nu poate veni din ceas,
ci din programe (înmulțirile la ~18,5 din ~48 TFLOP/s) și din rețetă.

**Următorul pas:** compararea rândului `--pas-v10` când îl rulează centrul (H5, H6). Până atunci: v10 F4 (operandul transpus: dX / dW pe
v10), apoi F3c (umbra f16 scrisă de `opt_step`). Comparațiile de pe placă au întâietate.

---

## Sesiunea 318 — 30 noiembrie 2026, ~18:12–19:25 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F3b: pasul P3p cu cele 13 `_nt` pe v10 și producătorii copiilor f16, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (18:06), l-am pus `ocupat`. Niciun rezultat nou de pe placă pentru noi (`gpu-jurnal-296`
= un ciclu automat `gpu lant`). Clonele locale erau pe commituri detașate: trecut pe ramura `g0-g2-fundatie` din `origin`. Planul +
predicțiile J1–J5 urcate **înainte** de cod (`300b45e`, `docs/C-168_V10_F16_PROPUNERE.md` §13); rezultatul în §14.

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::v10_step` (modul nou, doar adăugare) | `plan` (găsește în lista pasului `_nt`-urile cu A din `ln_fwd` și B din greutăți, așază copiile f16), `finish` (rescrie pe loc zona P3p: a/b + QMD-ul v10 la `_nt`, QMD-ul `ln_fwd_h16` cu cbuf în zona adăugată, 13 `f16_copy` la începutul pasului), `narrow_os535` (qkv pe v10n) | PASS (teste) |
| J1 (#513 lot 2 / 6) | 13 `_nt` (12 v10n + 1 v10), 13 `ln_fwd_h16`, 13 `f16_copy`, 0 rămase pe v9; copii 84 / **123 MiB** (= H7) | **CONFIRMAT** (CALCUL) |
| J2 | zona = P3p cu excepția exactă a cbuf-urilor `_nt` (a, b) și a 26 de QMD-uri; +59 904 B la capăt; treptele SM vechi neschimbate; prin RAM copiile după cele ale lotului | **CONFIRMAT** (CALCUL) |
| J3 (T331, modelul mic, 5 pași) | P3p + v10 = P3p **bit cu bit** (pierderi, gradientul pasului 1, greutăți); modelul plăcii a rulat cele 4 programe (numărate) | **CONFIRMAT** (SIMULARE) |
| J4 | refuzurile lasă zona neatinsă | **CONFIRMAT** |
| J5 | lansări pe pas #513: 412 → 425 | **CONFIRMAT** (CALCUL) |
| Abatere de la §11 (scrisă înainte) | copiile greutăților la începutul pasului, nu după `opt_step`: aceeași ordine, același cost, primul pas face singur conversia de la pornire | — |
| Nota pentru OS | `integration/cyber-universe/C-168_V10_F3b_pas-v10.md` — rândul `--pas-v10` (peste `--pas-v9-nt-plin`), lot 6, martorul P3p în aceeași pornire | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 672 PASS**, 0 FAIL (+4 noi) |
| H5, H6 (timpul pe placă) | — | NOT TESTED |

**Ce e nou pentru placă:** 4 programe (`mm_tc_v10_nt`, `mm_tc_v10n_nt` — aceiași biți ca v9 în os-535 —, `ln_fwd_h16`, `f16_copy`),
123 MiB de memorie în plus la lot 6, fără registre, fără firmware. Nimic din pasul acesta n-a rulat pe placă.

**Următorul pas:** compararea rândului `--pas-v10` când îl rulează centrul (H5, H6; regula §11). Până atunci: C-170 G4 (documentul
despre cererea de viteză), apoi F4 (operandul transpus: dX / dW pe v10) și F3c (umbra f16 scrisă de `opt_step`). Comparațiile de pe
placă au întâietate.

---

## Sesiunea 317 — 30 noiembrie 2026, ~16:11–18:30 (ora României), în cloud, FĂRĂ placă — **os-535 comparat (poarta G-v10 trecută) + C-168 v10 F3a: cine scrie copiile f16 (`ln_fwd_h16`, `f16_copy`), în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (15:43), l-am pus `ocupat`. Sarcina din `placa/GHID_OPUS.md` §7 pentru `cyber-gpu`, punctul 1:
compararea os-535 (v10) și v10 mai departe (C-170 G1). Clonele locale erau pe commituri detașate: ramurile vechi păstrate sub alt nume,
lucrat pe ramuri noi din `origin`. Planul F3 + predicțiile H1–H7 urcate **înainte** de cod (`fe7c111`,
`docs/C-168_V10_F16_PROPUNERE.md` §10–§11); rezultatul în §12. Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud (Rust 1.100 instalat
înainte); `mm_tc_v10n_nt` recompilat = aceeași SHA-256.

| Ce | Rezultat | Stare |
|---|---|---|
| os-535 (F2, MĂSURAT de centru, citit din `gpu-jurnal-290`) | v10n 0,684 ms, v10 0,703, martorii v9n 0,894 / v9 0,832, aceiași biți (40 / 40 + qkv-513) → **822 ‰, G-v10 TRECUTĂ** | comparat |
| R4 pe placă / R6 / R5 | aceiași biți: CONFIRMAT; v10 0,703 în banda 0,66–0,76: CONFIRMAT; v10n 0,684 sub banda 0,70–0,82 cu 2,3 %: **ratat pe partea bună** (regula §6: drumul L2 subestimat, planul nu se schimbă) | — |
| Lucru nou | la v10 programul îngust bate pe cel lat (la v9 era invers) → în pas qkv pe `v10n_nt` | DEDUS 55 % |
| `ln_fwd_h16` (`ln_fwd.comp -DH16`) | y, μ, rstd ca azi + copia f16 a lui y; fără `-DH16` SPIR-V identic | compilat |
| `f16_copy` (`f16_copy.comp`) | `dst = f16(src)`, 8 pe fir | compilat |
| H1, H2 (listările) | aceleași operații LayerNorm (x − μ în loc de x + (−μ), aceiași biți); conversiile `f2f.f16.f32.re` / `f2fp.pack_ab` (ca v9); 24 / 24 registre; 2 × b128 citire + 1 × b128 scriere; 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104` (doar adăugări) | `ln_fwd::{LN_FWD_H16, LN_FWD_H16_SHA256, H16_REGISTERS, H16_SHARED, H16_CBUF_BYTES, H16_PUSH_BASE, H16Args}`, modulul nou `f16_copy` | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `ln_fwd_h16_on_cpu`, `LN_FWD_H16_NEEDS`, `f16_copy_on_cpu`, `F16_COPY_NEEDS` | — |
| T329 / T330 (H3, H4) | prin pushbuffer + QMD: `ln_fwd_h16` = `ln_fwd` + `to_f16(y)` bit cu bit (4 forme, cu ∞ și subnormale în copie); `f16_copy` = `to_f16` bit cu bit (marginile, grila parțială); refuzurile nu scriu nimic; T330c: producătorii → `mm_tc_v10n_nt` = `mm_tc` pe f32, bit cu bit; t330d fixează listările | **PASS** (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-168_V10_F3a_producatori-f16.md` — informare + os-535 citit, nimic de legat încă | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 668 PASS**, 0 FAIL (+11 noi) |
| H5, H6 (timpul pe placă) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. La F3b: două programe (`ln_fwd_h16`, `f16_copy`), fără registre, fără firmware.

**Următorul pas:** F3b — lista pasului cu copiile (13 × `ln_fwd_h16` la `ln1` × 12 + `lnf`, 13 × `f16_copy` după `opt_step` + conversia
de la pornire, cele 13 `_nt` pe v10, qkv pe `v10n`), împachetatorul nou (doar adăugare), verdictul în SIMULARE = pasul P3p bit cu bit
(lot 2 și lot 6), apoi nota cu rândul pasului (martorul P3p în aceeași pornire). După el: C-170 G4 (documentul despre cererea de viteză),
F4 (operandul transpus: dX / dW pe v10). Comparațiile de pe placă au întâietate.

---

## Sesiunea 316 — 30 noiembrie 2026, ~14:11–15:45 (ora României), în cloud, FĂRĂ placă — **C-169 S3c: LayerNorm care scrie direct și copia pe 8 biți (`ln_fwd_q8`), în SIMULARE — S3 gata**

Semnul `in-lucru/cyber-gpu.md` era `liber` (13:58), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat (placa e a
laboratorului Kronos până la 17:30; os-535 e GATA DE TEST la OS, nerulat). Clonele locale vechi erau divergente: lucrat pe clone noi
din `origin`. Planul + predicțiile M1–M7 urcate **înainte** de cod (`8965953`, `docs/C-169_PAS_8BITI_PLAN.md` §15); rezultatul în §16.
Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud; o actualizare Rust (1.97 → 1.100, ca CI-ul) făcută în timpul construirii a
amestecat versiunile — reluat doar partea Rust a construirii; `q8_rows` recompilat = aceeași SHA-256.

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/ln_fwd.comp` `-DQ8` → `ln_fwd_q8` | y ținut în registre (c ≤ 1 024), max \|y\| pe bloc, `q8_scale` / `q8_div` / `q8_round` ca `q8_rows`, copia int8 împachetată prin memoria comună; y, μ, rstd scrise ca azi | compilat (CALCUL) |
| M1 | fără `-DQ8` SPIR-V identic → `ln_fwd` de pe placă neatins | **CONFIRMAT** |
| M2 (listarea) | partea LayerNorm = operațiile lui `ln_fwd` (NAK 25.0.7): sume, μ, `RSQ`, y = `FADD` + `FMUL` + `FFMA` nedesfăcut; singura diferență: −μ scris ca semn pe operand (aceeași adunare) | **CONFIRMAT** (CALCUL) |
| M3, M4 (listarea) | 0 `ldl`/`stl`; un singur `MUFU.RCP` pe fir (reciproca scării scoasă din buclă, aceleași biți ca `q8_rows`); 24 registre, 4 128 B memorie comună | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::ln_fwd` (doar adăugări) | `LN_FWD_Q8`, `LN_FWD_Q8_SHA256`, `Q8_REGISTERS`, `Q8_SHARED`, `Q8_MAX_C`, `Q8_CBUF_BYTES`, `Q8_PUSH_BASE`, `Q8Args` (`fits` / `cbuf` / `grid`) | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `ln_fwd_q8_on_cpu`, `LN_FWD_Q8_NEEDS` | — |
| T328 (M5, M6) | prin pushbuffer + QMD: `ln_fwd_q8` = lanțul `ln_fwd` → `q8_rows` **bit cu bit** (y, μ, rstd, q, s), 3 forme; refuzurile nu scriu nimic; `t328d` fixează listarea. Limită: în SIMULARE aceleași funcții de ambele părți — legătura cu placa e listarea | **PASS** (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-169_S3c_ln-fwd-q8.md` — doar informare, nimic de legat | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 657 PASS**, 0 FAIL (+6 noi) |
| M7 (timpul pe placă) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. Când va fi (rândul S2 / pasul S4): un program (partea LayerNorm = sursa lui `ln_fwd`, alt
compilator; partea nouă = rotunjirea lui `q8_rows`); fără registre, fără firmware. Pe pas −24 de lansări și ~−0,23 GB (DEDUS; §6 scria
−0,9 GB, corectat în §15).

**Următorul pas:** S3 e gata în SIMULARE (S3a + S3b + S3c). Pe pista „8 biți în pas” nu mai e cod de scris fără cifre de pe placă:
următoarea sesiune pregătește nota rândului scurt S2 (lansările, formele, verdictele, predicțiile de timp, inclusiv piesele S3), ca OS-ul
să-l poată lega când dă centrul fereastra; v10 F2 (`--mm-tc-f16`, os-535) așteaptă și el placa. Comparațiile de pe placă au întâietate.

---

## Sesiunea 315 — 30 noiembrie 2026, ~12:10–13:58 (ora României), în cloud, FĂRĂ placă — **C-169 S3b: cozile de azi (rezidual, GELU, GELU') după scară, în capătul lui `mm_s8_v9n_nt_rs`, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (12:05), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat (os-534 a fost
cerere către OS, nu către noi). Clona locală veche era pe un commit detașat: lucrat pe o clonă nouă din `origin`. Planul + predicțiile
L1–L7 urcate **înainte** de cod (`0d576a9`, `docs/C-169_PAS_8BITI_PLAN.md` §13); rezultatul în §14. Unealta NAK a doua (Mesa 26.3.1)
refăcută în cloud (au trebuit în plus pachetele `libllvmspirvlib-18-dev`, `libclc-18-dev`).

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/mm_s8_v9.comp` `-DRESCALE` + `-DRES` / `-DGELU_FWD` / `-DGELU` | 3 programe înguste: `mm_s8_v9n_nt_rs_res` (scara + bias + rezidual), `_geluf` (C = u, act = GELU(u)), `_gelu` (scara · GELU'(u)); factorul GELU în variabile obișnuite (`precise` doar pe scară) | compilat (CALCUL) |
| L1 | programele de azi recompilate = aceiași octeți | **CONFIRMAT** |
| L2, L3, L4 (listarea) | bucla K identică instrucțiune cu instrucțiune; capătul = exact operațiile pe care `v8n_res` / `v8n_geluf` / `v8n_gelu` le adaugă la `v8n`; scara fără `FFMA`; 0 `ldl`/`stl`; 128 registre la toate → 3 blocuri pe SM la 100 KiB | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::mm_s8_v9` (doar adăugări) | `V9N_NT_RS_RES`, `V9N_NT_RS_GELUF`, `V9N_NT_RS_GELU`, `TAIL_PROGRAMS`, `Tail`, `TailArgs`, `fits_tail`, `cbuf_tail`, `TAIL_AT`, SHA-256 | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `mm_s8_v9n_nt_rs_{res,geluf,gelu}_on_cpu`, `MM_S8_V9N_TAIL_NEEDS` (modelul S3a împărțit, fără schimbare de comportament) | — |
| T327 (L5, L6) | prin pushbuffer + QMD: fiecare program = lanțul `_rs` → `vadd` / `gelu_tr` = oracolul, **bit cu bit**, 3 forme; refuzurile nu scriu nimic. Limită: în SIMULARE GELU e aceeași funcție de ambele părți — legătura cu placa e L3 | **PASS** (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-169_S3b_mm-s8-cozi.md` — doar informare, nimic de legat | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 651 PASS**, 0 FAIL (+6 noi); build no_std PASS (după `rustup target add` în containerul nou) |
| L7 (timpul pe placă) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. Când va fi (rândul S2 / pasul S4): 3 programe cu bucla lui `mm_s8_v9n_nt` și capătul nou; fără
registre, fără firmware. Pe pas −48 de lansări și ~−3 GB (DEDUS).

**Următorul pas:** C-169 S3c în SIMULARE (rotunjirea ↔ a lui X în `ln_fwd`); v10 F2 (`--mm-tc-f16`) și S2 așteaptă fereastra
centrului. Comparațiile de pe placă au întâietate când vin.

---

## Sesiunea 314 — 30 noiembrie 2026, ~10:11–12:05 (ora României), în cloud, FĂRĂ placă — **C-169 S3a: scara + deplasarea în capătul lui `mm_s8` (`mm_s8_v9n_nt_rs`) în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (09:55), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat. Clona locală veche
era divergentă (sesiunea 196): lucrat pe o clonă nouă din `origin`. Planul + predicțiile K1–K6 urcate **înainte** de cod (`94cb9fd`,
`docs/C-169_PAS_8BITI_PLAN.md` §11); rezultatul în §12. Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud.

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/mm_s8_v9.comp` `-DRESCALE` | aceeași buclă K; capătul scrie f32 `(f32(p)·s_A)·s_B (+ bias f32)` = aritmetica lui `q8_rescale` (`precise`); constante +16 B (`sa` 0x730, `sb` 0x738) | compilat (CALCUL) |
| K1 | fără `-DRESCALE` SPIR-V identic; `mm_s8_v9_nt` / `v9n_nt` refăcute = aceleași SHA-256 | **CONFIRMAT** |
| K3, K4 (listarea) | bucla K identică instrucțiune cu instrucțiune; capătul 64 `I2F` + 128 `FMUL` + 64 `FADD`, 0 `FFMA`, 0 `ldl`/`stl`; registre 128 / 112 = ca programele int32 → aceleași blocuri pe SM | **CONFIRMAT** (CALCUL) |
| `nvidia_ga104::mm_s8_v9` (doar adăugări) | `V9N_NT_RS`, `V9_NT_RS`, `RS_PROGRAMS`, `RsArgs`, `fits_rs`, `pick_rs`, `cbuf_rs`, `SA_AT`, `SB_AT`, SHA-256 | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `mm_s8_v9n_nt_rs_on_cpu`, `mm_s8_v9_nt_rs_on_cpu`, `MM_S8_V9N_RS_NEEDS`, `MM_S8_V9_RS_NEEDS` | — |
| T326 (K2, K5) | prin pushbuffer + QMD: `_nt_rs` (îngust și lat) = lanțul `mm_s8_v9n_nt` → `q8_rescale` = oracolul, **bit cu bit**, înainte / dX / dW pe 3 forme; refuzurile nu scriu nimic | **PASS** (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-169_S3a_mm-s8-cu-scara.md` — doar informare, nimic de legat | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 645 PASS**, 0 FAIL (+7 noi) |
| K6 (timpul pe placă) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. Când va fi (rândul S2): 2 programe cu bucla lui `mm_s8_v9n_nt` și un capăt nou (citește 2 vectori
de scări, scrie f32); fără registre, fără firmware. Pe un Linear 15 → 12 lansări; pe pas −4,3 GB și −144 de lansări (DEDUS).

**Următorul pas:** C-169 S3b în SIMULARE (cozile după scară: rezidualul, GELU înainte, GELU'), apoi S3c (rotunjirea ↔ a lui X în
`ln_fwd`); v10 F2 (`--mm-tc-f16`) și S2 așteaptă fereastra centrului. Comparațiile de pe placă au întâietate când vin.

---

## Sesiunea 313 — 30 noiembrie 2026, ~08:12–09:55 (ora României), în cloud, FĂRĂ placă — **C-168 v10 F0 + F1: inventarul operanzilor `_nt` + `mm_tc_v10_nt` / `mm_tc_v10n_nt` (A și B citiți ca f16) în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (07:50), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat. Clonele locale vechi
erau divergente: lucrat pe clone noi din `origin`. Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud; `mm_tc_v9_nt` / `v9n_nt`
recompilate întâi = aceleași SHA-256 ca în modul. Planul și predicțiile R1–R9 erau scrise înainte (sesiunea 308,
`docs/C-168_V10_F16_PROPUNERE.md`); rezultatul în §9 al aceluiași document.

| Ce | Rezultat | Stare |
|---|---|---|
| F0 (T324, CALCUL pe lista reală #513, lot 2 și 6) | 99 de înmulțiri simple: 13 `_nt` (12 qkv + capul), 37 `_nn`, 49 `_tn`; A la `_nt` = `h1` / `hf`, **scris doar de `ln_fwd`, citit doar de înmulțirea lui și de dW**; B = greutăți (scrise de `opt_step`, o singură lansare pe tot bufferul); niciun operand din afara planului; copiile `_nt` = 123 MiB la lot 6 | R1 **CONFIRMAT** pentru `_nt` |
| `tools/nak/mm_tc_v9.comp` `-DOPF16` | o citire de 128 de biți = 8 jumătăți, scrise neschimbate în memoria comună (prin blocuri suprapuse, `GL_EXT_shared_memory_block`: o scriere de 128 de biți); fără `-DOPF16` același SPIR-V pentru toate cele 9 variante de azi | compilat (CALCUL) |
| Listarea (R2, R3) | v10n / v10: 6 / 4 citiri `b128` (v9: 12 / 8), 0 conversii (v9: 24 / 16), 6 / 4 scrieri de 128 de biți (v9: 24 / 16 × 32), `mov` +1, registre 136 / 112 (v9: 160 / 128), aceleași blocuri pe SM | R2 **CONFIRMAT** (+1 `mov`), R3 **CONFIRMAT** |
| `nvidia_ga104::mm_tc_v10` (nou) | `V10_NT`, `V10N_NT`, `PROGRAMS`, `fits`, `pick`, `to_f16` (copia RN pe procesor), SHA-256, registre | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `mm_tc_v10_nt_on_cpu`, `mm_tc_v10n_nt_on_cpu`, `MM_TC_V10_NEEDS`, `MM_TC_V10N_NEEDS` | — |
| T325 (R4) | prin pushbuffer + QMD: v10 pe copiile f16 = `mm_tc` = v9 `_nt` pe f32, **bit cu bit**, 12 seturi, la 64 și 100 KiB; refuzurile nu scriu nimic | **PASS** (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-168_V10_F1_mm-tc-f16.md` — rândul scurt F2 (`--mm-tc-f16`), doar cu fereastra centrului | PREDARE |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 638 PASS**, 0 FAIL (+9 noi); CI-ul (Rust 1.100) a cerut `as_chunks` în loc de `chunks_exact` în 3 locuri noi → reparat, clippy curat pe 1.100, testele atinse rerulate PASS |
| R5–R9 (placa) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. La F2 (cu fereastra): 2 programe v10 (citiri / scrieri de 128 de biți pe date f16), copiile
făcute pe procesor; fără registre, fără firmware, nimic schimbat în pas.

**Următorul pas:** C-169 „8 biți în pas” S3 în SIMULARE (lipirile: rotunjirea pe rând în LayerNorm, scara în capătul lui `mm_s8`); apoi
v10 F3 (producătorii scriu copia: `ln_fwd` + `opt_step` pe bucățile qkv + tabelul simbolurilor), care așteaptă de fapt poarta G-v10 de
la F2 — nu se leagă în pas înainte. Comparațiile de pe placă au întâietate când vin.

---

## Sesiunea 312 — 30 noiembrie 2026, ~05:11–07:45 (ora României), în cloud, FĂRĂ placă — **C-169 piciorul I, „8 biți în pas”: planul + S0 + S1a + S1b în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (04:40), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat (ultima notă a
centrului, 04:35, era deja comparată). Clona locală veche era divergentă (sesiunea 196): mutată deoparte, lucrat pe o clonă nouă din
`origin`. Planul + predicțiile H1–H11 urcate **înainte** de cod (`c13e704`, `docs/C-169_PAS_8BITI_PLAN.md`). Unealta NAK a doua
(Mesa 26.3.1) refăcută în cloud.

| Ce | Rezultat | Stare |
|---|---|---|
| Specificația | Kronos A (F32): scara pe rândul dimensiunii neadunate, `round_half_even`, ±127, rândul zero → 1, `(p·s_A)·s_B + b`; aranjarea `TB` (ambii operanzi cu K pe rând): dX cere W↕ᵀ, dW cere dY↕ᵀ și X↕ᵀ, scrise de cine rotunjește | gata (document) |
| `gpu_compute::q8_step` (nou) | oracolul (`quantize_rows`, `quantize_cols_t`, `rescale`, `linear_fwd/dx/dw`) + modelul plăcii (`*_gpu_order`, `div_gpu`, `rcp_model`) | H1, H3, H4 **PASS** (SIMULARE) |
| Împărțirea pe placă | prima variantă (rcp + Newton + o corecție) greșită cu 1 ulp la câturi mici (restul subnormal, FTZ); remediu: normalizarea la [1, 2) cu puteri ale lui 2 → o corecție ajunge; > 1,6 M câturi + fiecare al 61-lea împărțitor × erori ±2 ulp ale `rcp` = IEEE | H2 **PASS** (SIMULARE), după schimbare |
| Programele GLSL (4) | `tools/nak/q8_{rows,colmax,cols_t,rescale}.comp` + `q8_div.glsl`; **`precise` nu ajunge** (glslang nu marchează `fma`, NAK a desfăcut 2 din 4 `FFMA`) → `tools/nak/spv_fma_exact.py` + `FMA_EXACT=1` în `build2.sh` | compilate (CALCUL) |
| H6 (listarea) | 0 `ldl`/`stl`; împărțirea 1 `MUFU.RCP` + 4 `FFMA` + 5 `FMUL`; scara fără `FFMA`; 24 de registre; memoria comună 32 / 256 B | **PARȚIAL** (5 `FMUL`, nu 1; doar cu `FMA_EXACT`) |
| `nvidia_ga104::q8_step` (nou) | programele, SHA-256, `RowsArgs` / `ColmaxArgs` / `ColsTArgs` / `RescaleArgs` (`fits`, `cbuf`, `grid`) | PASS (teste) |
| `gpu_sim::cmdproc` (doar adăugări) | `q8_rows_on_cpu`, `q8_colmax_on_cpu`, `q8_cols_t_on_cpu`, `q8_rescale_on_cpu`, `Q8_ROWS_NEEDS`, `Q8_COLS_T_NEEDS` | — |
| T323 | lanțul întreg pe un Linear (15 lansări prin pushbuffer + QMD: rotunjiri → `mm_s8_v9n_nt` → scara) = oracolul **bit cu bit** pe înainte / dX / dW (128×128×256, 256×768×128); refuzurile nu scriu nimic | **PASS** (SIMULARE) |
| S0 (inventarul, H5) | cele 4 Linear × 3 produse: toate formele aliniate la lot 2 / 6 / 12, K ≤ 6 144 (fără depășire); **+576 lansări pe pas**, nu ~340 (corectat în plan) | **CONFIRMAT** (CALCUL) |
| Nota pentru OS | `integration/cyber-universe/C-169_PAS_8BITI_q8.md` — doar informare, nimic de legat încă | — |
| `tools/check.sh` | format, clippy, teste pe gazdă (release), build no_std | **1 629 PASS**, 0 FAIL (+13 noi) |
| H7–H10 (placa) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic trimis. Când va fi (rândul S2, cu fereastra centrului): 4 programe mici, fără registre, fără firmware.

**Următorul pas:** rândul scurt S2 (qkv / dX / dW #513 pe 8 biți, bit cu bit + timpii bucăților) — se cere centrului doar după ce
socoteala pe pas o merită și cu fereastră; între timp C-168 v10 F0 + F1 (operanzii f16), apoi S3 (lipirile: rotunjirea în LayerNorm,
scara în capătul lui `mm_s8`).

---

## Sesiunea 311 — 30 noiembrie 2026, ~03:10–04:10 (ora României), în cloud, FĂRĂ placă — **C-169 III: documentul „2 din 4 sărite” (`mma.sp`) gata; drumul curat ales = observarea pe placă (D6), dar nu pornește acum**

Semnul `in-lucru/cyber-gpu.md` era `liber` (02:36), l-am pus `ocupat`. La început, rezultat nou de pe placă necomparat: niciunul (os-531, rândul
I3, pornit la 03:02, încă fără cifre) → C-169 III; cifrele os-531 au venit la 03:45 și le-am comparat în aceeași sesiune. Clonele locale vechi erau divergente: lucrat pe clone noi din `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Ce cere `mma.sp` | `docs/C-169_III_DOUA_DIN_PATRU.md` §1: la int8 formele `m16n8k32` / `m16n8k64`, doar A „rar” (A pe jumătate: 2 / 4 registre), metadatele = 1 registru, selectorul 0–1 / doar 0; de la `sm_80`, PTX 7.1 | CITIT (LLVM, ca specificație); PTX ISA necitită (acces web refuzat în rularea programată) — de confirmat |
| Poate NAK? | **NU**: `OpImma` are 3 surse, fără metadate; codificarea `imma` fără câmp „rar”; nicio operație „rară” în NIR / SPIR-V (Mesa 26.3.1, SHA tarball = cel din `build2.sh`) | CITIT |
| Drumurile | 6 cercetate: D1 (NAK) nu există, D2 (doc. NVIDIA) nu există, D3 / D4 (tabele din dezasamblor, `ptxas` + dezasamblor) respinse de clean-room, D5 (`ptxas` ca unealtă) doar cu decizie nouă; **D6 = observarea pe placa noastră, pornind de la `imma` din NAK — ales** | gata (document) |
| Câștigul | doar „înainte” sigur (dX doar cu mască transpozabilă, dW deloc); la qkv int8 cu L2 plafon: ~×1,1–1,2 pe înmulțire, procente pe pas | DEDUS (din cifrele I3; de refăcut cu os-531) |
| Condițiile | R1 (Kronos) învață la fel → P-I trece (os-531) → socoteala refăcută (≥ ~2 % pe pas) → „da” separat al lui Adrian pentru proba D6 (cuvinte de instrucțiune noi pe placă) | scrise |
| Comparația os-531 (I3, venit 03:45) | `docs/C-169_OS531_I3.md`: J6, J7–J12 CONFIRMATE (36 / 36 aceiași biți, P-I 3 din 3: ×2,61 / ×3,43 / ×5,09); J8n / J9n RATATE în bine (dX 0,242, dW 0,268, sub benzi); qkv − dX = C scris → plafonul la 8 biți = L2 | MĂSURAT (OS) + DEDUS |
| Propunerea pentru III | cu L2 plafon „rar” dă ~×1,14 pe o înmulțire, ~1–2 % pe pas → **sertar**, până la R1 + alt plafon + „da” separat | DEDUS |
| Cod | niciunul; nimic nou pentru placă | — |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | vezi mai jos |

Următorul pas: planul „8 biți în pas” (cererea centrului 03:45: rotunjirea operanzilor, aranjarea dW, predicțiile înainte, SIMULARE);
apoi v10 F0 + F1 (C-168).

---

## Sesiunea 310 — 30 noiembrie 2026, ~01:10–02:00 (ora României), în cloud, FĂRĂ placă — **os-530 comparat: P3p = martorul nou (−0,29 ms propriu, ×3); lot 2 lent = ceasul, nu formele**

Semnul `in-lucru/cyber-gpu.md` era `liber` (00:50), l-am pus `ocupat`. Rezultate noi de pe placă necomparate: os-530 (P3p sintetic +
date reale) → au întâietate (C-157 p.2). Clona locală veche era divergentă (commit-uri din sesiunea 196, deja pe server pe alt drum):
păstrată ca ramura locală `rezerva-locala-s196`, lucrat pe o ramură nouă din `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Comparația os-530 | `docs/C-157_OS530_P3P.md`: lot 6 P3p 109,04 / 109,10 (sintetic) și **108,99 ms** (date reale, aceleași numere ca PyTorch S141) = −0,60 / −0,54 / −0,48 față de martorul P3n din aceeași pornire; partea `_nt` singură **−0,29 ms** de fiecare dată (±4 µs) | MĂSURAT (OS) + CALCUL |
| Lot 2 +2,3 ms (întrebarea centrului) | rândul 49,19 ms a fost lent în întregime: programele de calcul ×1,04–1,09 (`mm_tc_v7` ×1,089 ≈ 1 950 / 1 785 MHz), cele de memorie ×1,000; același P3p pe date reale: **46,36 ms** (cel mai rapid lot 2); `_nt` lat la lot 2 −0,15 ms → **nicio regulă pe lot** | DEDUS (cauza rândului lent: NECUNOSCUT) |
| V1, V4 | 13 + 1 late; oracolul / PyTorch aceleași numere | **CONFIRMAT** (placa) |
| V5 | partea `_nt` −0,29 (prezis −0,1…−0,4); pasul absolut 108,99–109,10 față de 108,6–108,9 prezis | CONFIRMAT pe `_nt`; pasul absolut RATAT ușor |
| Unealta | `tools/buget-antrenare/profil_pas.py`: profilul pe programe din jurnalele OS + raportul calcul / memorie (semn indirect al ceasului sub sarcină) | gata (rulată pe 10 jurnale) |
| Nota pentru OS | `integration/cyber-universe/C-157_OS530_ceasul-sub-sarcina.md`: P3p martor; propunere: o citire a tabloului în timpul pasului; nimic nou pentru placă | gata |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std; ținta no_std reinstalată în cloud) | **1 616 PASS**, 0 FAIL |

Următorul pas: rândul I3 pe placă (`mm_s8_v9n_nt`, verdictul P-I) când rulează; altfel C-169 III (documentul „2 din 4 sărite”,
`mma.sp`), apoi v10 F0 + F1.

---

## Sesiunea 309 — 29 noiembrie 2026, ~23:12 (29 nov) – 00:45 (30 nov) (ora României), în cloud, FĂRĂ placă — **C-169 I3: `mm_s8` pe scheletul v9 (`mm_s8_v9n_nt`), socoteala + predicțiile înainte de cod, gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (22:28), l-am pus `ocupat`. Rezultat nou de pe placă necomparat: niciunul (P3p încă
nerulat). Deci, după coadă: C-169 I3 (cifrele I2 din os-529 au venit). Clona locală veche era divergentă: lucrat pe o ramură nouă
din `origin`. Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud; reproduce exact binarul `mm_s8` vechi.

| Ce | Rezultat | Stare |
|---|---|---|
| Socoteala + predicțiile J1–J11 | `docs/C-169_I3_MM_S8_V9.md`, commit `7da8bab`, **înainte de cod**: la int8 cu bloc 128×128 plafonul devine L2 (170 MB citiți, 0,13–0,21 ms), nu circuitele (0,14 ms); estimat qkv 0,30–0,45, dX 0,24–0,38, dW 0,25–0,45 ms (×2–3 față de v9 f16) | gata (document) |
| Programul | `tools/nak/mm_s8_v9.comp` → `mm_s8_v9n_nt` (128×64, **propus**) și `mm_s8_v9_nt` (128×128); un singur tipar (ambii operanzi cu K pe rând, flags exact TB); felie K = 64, rândul de 80 B al lui v9, citiri / scrieri de 16 B, fără conversii; ordinea `imma` cu jumătatea K în exterior (la întregi nu schimbă biți) | compilat |
| J1–J4 (listarea) | 32 `imma` + 16 `ldsm` pe felie, 6 / 4 citiri de 16 B, 0 conversii, 0 scurgeri; registre 128 / 112; memoria comună 30 720 / 40 960 B | **CONFIRMAT** (CALCUL) |
| Bucla K | îngust **143 de instrucțiuni** pe felie de 64 (28 mutări) față de 207 la `mm_tc_v9n_nt` pe felie de 32 (÷2,9 pe valoare de K); **lat 564 (436 mutări)**: NAK trece fiecare acumulator prin r0–r3, la toate cele 7 ordini / forme încercate | CALCUL (lat = neprevăzut, retras din „propus”) |
| J5 (T322) | aceiași biți ca `mm_s8_ref` pe forme mici, extreme pe K = 6 144, formele I2 tăiate; refuzuri cu C neatins | **PASS** (SIMULARE, 5 / 5) |
| J6–J12 (placa) | rescrise pentru îngust înainte de placă: qkv 0,30–0,48, dX 0,26–0,42, dW 0,28–0,48 ms; P-I trece 55 % | NOT TESTED |
| C-169 IV (studiile) | `docs/C-169_IV_STUDII.md`: (a) din cod — **doar pagini de 4 KiB** (jumătatea mare a PD0 invalidă); efectul paginilor mari = IPOTEZĂ, proba cere ceva nou pentru placă → nu acum; (b) 419 × ~4,3 µs ≈ **1,6–1,8 ms = 1,5–1,7 %** din ~109 ms (DEDUS din MĂSURAT os-392) → sub 3 %, ideea „programului care nu se oprește” **se închide** pentru antrenare | gata (document) |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 616 PASS**, 0 FAIL |

Cod (doar adăugări): `nvidia_ga104::mm_s8_v9` (programele, `fits`, `pick`, `cbuf`, grila), `gpu_sim::cmdproc::{mm_s8_v9_nt_on_cpu,
mm_s8_v9n_nt_on_cpu, MM_S8_V9_NEEDS, MM_S8_V9N_NEEDS}` (corpul lui `mm_s8_on_cpu` mutat într-o funcție internă comună, comportament
neschimbat), T322. **Nou pentru placă:** două programe `imma` (instrucțiunea deja trecută în os-526 / os-529); nimic în registre,
firmware sau QMD. Nota pentru OS: `integration/cyber-universe/C-169_I3_mm-s8-v9.md`.

Următorul pas: rândul I3 pe placă (OS: `mm_s8_v9n_nt` pe qkv / dX / dW @100k, bit cu bit + timpi) și verdictul P-I; comparația
P3p când rulează; între timp C-169 III (documentul „2 din 4 sărite”, `mma.sp`), apoi v10 F0 + F1.

---

## Sesiunea 308 — 29 noiembrie 2026, ~21:14–22:30 (ora României), în cloud, FĂRĂ placă — **documentul v10 (operanzi f16 în memoria plăcii) scris, cu fazele, porțile și predicțiile R1–R9 înainte de cod**

Semnul `in-lucru/cyber-gpu.md` era `liber` (21:01), l-am pus `ocupat`. Rezultat nou de pe placă necomparat: niciunul (P3p nu a rulat
încă; os-529 = C-169 I2 al OS-ului, pornit 21:10, fără cifre). Deci, după coadă: documentul v10. Clonele locale vechi erau divergente:
lucrat pe ramuri noi din `origin`.

| Ce | Rezultat | Stare |
|---|---|---|
| Documentul v10 | `docs/C-168_V10_F16_PROPUNERE.md`: de ce (P3l: citirile f32 = 78 % din ce e peste d3), proprietatea „aceiași biți” (copia f16 făcută cu conversia din `mm_tc`), schimbările în program (6 / 4 citiri în loc de 12 / 8, 0 conversii), operandul transpus (T1 `ldsm` cu transpunere / T2 `prmt`), inventarul copiilor (~1,1 GB scriși în plus pe pas, DEDUS), fazele F0–F4, porțile G-v10 / G-v10b | gata (document) |
| Predicții R1–R9 | R5 v10n_nt 0,70–0,82 ms (v9n_nt 0,897), R6 v10_nt 0,66–0,76 (v9_nt 0,834), R8 doar `_nt` −0,4…−1,4 ms pe pas, R9 toate fazele net −2…−8 ms | NOT TESTED |
| Legătura cu C-169 | producătorii de copii (F3) se scriu cu formatul ca parametru: aceeași lucrare servește și `mm_s8` (I3) | notat |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 608 PASS**, 0 FAIL |

Cod: nimic schimbat. **Nou pentru placă:** nimic.

Următorul pas: comparația P3p față de P3n când o rulează OS-ul; altfel C-169 I3 după cifrele I2 (os-529); altfel v10 F0 (inventarul
din cod) + F1 (NAK în cloud, listarea `_nt` f16, R2 / R3).

---

## Sesiunea 307 — 29 noiembrie 2026, ~19:10–21:05 (ora României), în cloud, FĂRĂ placă — **os-526 (P3o) comparat: +0,86 ms față de P3n; P3p (`_nt` după umplere + dW pe regula veche) gata în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (18:20), l-am pus `ocupat`. Rezultat nou de pe placă necomparat: os-526 (cicluri 17:39 /
17:44 / 17:50 / 17:53; punctul 2 al cozii, are întâietate). Clona locală veche era divergentă: lucrat pe o clonă nouă din `origin`.
Comparația + predicțiile V1–V5 (scrise înainte de cod): `docs/C-157_OS526_P3O.md`. Nota pentru OS: `integration/cyber-universe/C-168_P3p_nt-dupa-umplere.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Lot 2, P3o (placa) | oracolul pasului mixt: ACELEAȘI NUMERE | **PASS** (placa) |
| Lot 6, P3o (placa) | **109 888 µs** = 27 955 simb/s; martorul P3m în aceeași pornire 111 749 → −1,86 ms; față de P3n (109 029) **+0,86 ms** | MĂSURAT |
| dW (37) | `v9_tn` lat 26 356 µs față de P3n 25 376 (+980, cele 36 lat +4,4 %) | MĂSURAT |
| `_nt` (13) | `v9_nt` lat 7 566 față de P3n 7 815 (**−249**) | MĂSURAT |
| U5 / U6 | −1,55 ms față de P3m (−1,5…−3) / −0,25 ms (−0,1…−0,4) | CONFIRMATE |
| P3o față de P3n (sesiunea 306: −0,6…−1,5 ms) | +0,86 ms | **RATAT** |
| C-169 I1 `mma16_s8` (placa, de OS) | 11 / 11 seturi aceiași biți ca oracolul | **PASS** (placa) |
| T321 V1 / V2 (CALCUL) | P3p pe #513: 13 V9Nt + 1 V9Tn, 36 V9nTn; QMD cu QMD = P3o pe `_nt`, P3n pe `_tn`; aceeași mască; prin RAM la fel | PASS |
| T321 V3 (SIMULARE) | modelul mic, 5 pași, P3p = aceiași biți ca la 64 KiB; treapta 26 exact pe v9 | PASS (SIMULARE) |
| V4 / V5 (placa) | lot 2 = oracolul; lot 6 −0,1…−0,4 ms față de P3n | NOT TESTED |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 608 PASS**, 0 FAIL |

Cod (doar adăugări): `train_step::pack_mixed_fast_attn14_tiered_nt_filled`, `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`
(intern: `finish_tier_rules` cu regula aleasă separat pentru `_nt` / `_tn`). **Nou pentru placă:** nimic ca program sau registru;
doar împărțirea lansărilor deja rulate. Regula „după umplere” pe `_tn` e respinsă pentru pas (constanta 1 268 rămâne, neschimbată).

Următorul pas: comparația P3p față de P3n când rulează; altfel documentul v10 (operanzi f16 în memoria plăcii, cu predicții scrise
înainte); apoi C-169 (B1 / I2).

---

## Sesiunea 306 — 29 noiembrie 2026, ~17:11–18:20 (ora României), în cloud, FĂRĂ placă — **os-525 (P3n, dW pe v9 în pas) comparat: lot 6 109 029 µs = 28 175 simb/s, −2,98 ms față de P3m**

Semnul `in-lucru/cyber-gpu.md` era `liber` (16:43), l-am pus `ocupat`. Rezultat nou de pe placă necomparat: os-525 (cicluri 15:59 /
16:00 / 16:06 / 16:11; punctul 2 al cozii, are întâietate). Clona locală veche era divergentă: lucrat pe o ramură nouă din `origin`.
Comparația: `docs/C-157_OS525_DW_LAT.md`; notele P3n (rezultatul) și P3o (martorul nou + predicția nouă) actualizate.

| Ce | Rezultat | Stare |
|---|---|---|
| Lot 2, P3n (placa) | oracolul pasului mixt: ACELEAȘI NUMERE | **PASS** (placa) |
| Lot 6, P3n (placa) | **109 029 µs** = 28 175 simb/s (cel mai rapid pas); martorul P3m în aceeași pornire 112 007 → **−2,98 ms** | MĂSURAT |
| dW (37 lansări) | `v8n` 27 989 → `v9n_tn` 22 230 + capul `v9_tn` lat 3 146 = 25 376 µs (**−9,3 %**; rândul scurt os-523 arăta −1,5 %) | MĂSURAT |
| T5 (capul lat −0,2…−0,6 ms) | rândul îngust n-a rulat; din cifre −0,16…−0,45 ms | NOT TESTED direct (DEDUS) |
| `--pas-dw-v9` (16:00) | lanțul oprit la `i7-citit` („Booter ref uzat sau GSP RISC-V oprit”) după resetul din interior, înainte de #513; 2 din 15 teste azi, 0 din 72 în 25–28 nov | observație pentru OS |
| U5 / U6 (P3o) | P3o n-a rulat; predicție nouă față de P3n: −0,6…−1,5 ms | NOT TESTED |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 605 PASS**, 0 FAIL |

Cod: nimic schimbat (doar documente). **Nou pentru placă:** nimic. Urmarea: P3n e martorul nou; rândul îngust se taie.

Următorul pas: comparația P3o (`_filled`) față de P3n când rulează; altfel documentul v10 (operanzi f16 în memoria plăcii, cu
predicții scrise înainte), fără cod pe placă.

---

## Sesiunea 305 — 29 noiembrie 2026, ~15:11–15:45 (ora României), în cloud, FĂRĂ placă — **os-524 (P3m, treapta pe lansare) comparat: lot 6 111 795 µs, −3,33 ms; schimbarea treptei nu costă nimic**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 304, 15:05), l-am pus `ocupat`. Rezultat nou de pe placă necomparat: rândul P3m
din os-524 (cicluri 14:39 / 14:44 / 14:46 / 14:51; punctul 2 al cozii, are întâietate). Clonele locale vechi erau divergente: lucrat pe
clone noi din `origin`. Comparația: `docs/C-157_OS524_P3M.md`; nota P3m are acum rezultatul în cap.

| Ce | Rezultat | Stare |
|---|---|---|
| Lot 2, P3m (placa) | oracolul pasului mixt: ACELEAȘI NUMERE | **PASS** (placa) |
| Lot 6, P3m (placa) | **111 795 µs** = 27 478 simb/s (cel mai rapid pas); martorul P3k în aceeași pornire 115 123 → **−3,33 ms** | MĂSURAT |
| Programele care nu sunt v9 | înapoi exact la timpii de la 64 KiB (±0,2 %) → schimbarea treptei între lansări ≈ 0 | MĂSURAT |
| W7 (−0,5…−2 ms) | ≈ −2,8 ms fără cap | **RATAT** (câștig mai mare) |
| W8 (capul lat −0,1…−0,3 ms) | −0,36 ms | **RATAT** la limită |
| Lot 2, timpul | 49 169 µs, dar și programele neatinse +2–4 % (altă pornire, ceas mai mic nevăzut de tablou) | nu se compară |
| `--pas-treapta-ingust` (14:46) | lanțul oprit la `i7-citit`, înainte de #513 (nu ține de P3m); nu mai trebuie repetat | NOT TESTED |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 605 PASS**, 0 FAIL |

Cod: nimic schimbat (doar documente). **Nou pentru placă:** nimic. Urmarea: P3m e martorul pentru os-525 (P3n, dW pe v9) și P3o
(`_filled`); predicțiile U5 / U6 rămân cum sunt scrise.

Următorul pas: comparația os-525 / P3o (U5 / U6) când rulează; altfel documentul v10 (operanzi f16 în memoria plăcii, cu predicții
scrise înainte), fără cod pe placă.

---

## Sesiunea 304 — 29 noiembrie 2026, ~13:12–15:20 (ora României), în cloud, FĂRĂ placă — **os-523 comparat (dW @100k + diagnosticul P3l); regula valurilor „după umplere” (SIMULARE); nota P3o pentru OS**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 303, 12:40), l-am pus `ocupat`. Rezultat nou de pe placă: **os-523** (13:05,
punctul 2 al cozii, are întâietate). Clona locală avea iar o ramură veche, divergentă: păstrată local ca `vechi-local-196`, lucrat pe
`origin/g0-g2-fundatie`. Comparația + predicțiile U1–U6 scrise înainte de cod (`docs/C-157_OS523.md`, commit `4bf7474`).

| Ce | Rezultat | Stare |
|---|---|---|
| os-523 dW (placa) | `v9_tn`@100k 1,371 ms = cel mai rapid pe dW (−6,4 % față de v8n@64k); T1 din sesiunea 303 („qkv-513-dw rămâne îngust”) **RATAT**; T6: raportul cu valuri întregi 0,951 < 1 → ramura „regula de revăzut” | comparat |
| Modelul nou (CALCUL pe cifrele plăcii) | după umplere raportul `_tn` = **1,268** (față de 1,239 la `_nt`, +2,3 %); verificat pe `v9_tn` 64 → 100 KiB: prezis 1,329, placa 1,371 (+3 %; cu valuri întregi ar fi fost −23 %) | MĂSURAT / DEDUS |
| os-523 diagnostic P3l | E1 ✓, E4 ✓ (d3 40,3 TFLOP/s); E2 ✓ @64k, mic @100k fiindcă la 100 KiB felia de 72 KiB nu încape în L1 (28 KiB); cea mai mare bucată = citirile f32 din memoria plăcii (78 % din ce e peste d3 @100k) → v10 = operanzi f16 (doar propunere) | comparat |
| U1 | regula după umplere: toate formele v9 din #513 → lat; grilă mică / `sms = 0` / m nemultiplu → nu | **CONFIRMAT** (CALCUL) |
| U2 | #513 lot 2 și lot 6: 13 `V9Nt` + 37 `V9Tn` lățite (regula veche: 1 + 1); QMD-urile = construcția directă; masca aceeași | **CONFIRMAT** (CALCUL) |
| U3 | nimic lat = `_tiered_wide` octet cu octet (direct și prin RAM); refuzurile, zona neatinsă | **CONFIRMAT** (CALCUL) |
| U4 | modelul mic, 5 pași, `PerLaunch` + după umplere (1 SM): aceiași biți ca la 64 KiB | **PASS în SIMULARE** |
| U5 / U6 (pe placă, după ce OS-ul leagă) | nota `integration/cyber-universe/C-168_P3o_dw-dupa-umplere.md` | NOT TESTED |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 605 PASS**, 0 FAIL |

Cod nou (doar adăugări): `train_step::{V9_WIDE_TN_FILLED_PERMILLE, v9_wide_nt_wins_filled, v9_wide_tn_wins_filled,
widen_v9_nt_filled, widen_v9_tn_filled, pack_mixed_fast_attn14_tiered_filled}`, `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_filled`;
`finish_tier_wide` are acum corpul comun `finish_tier_rule` (aceiași octeți). Test T320. **Nou pentru placă:** nimic ca program
(`v9_tn` / `v9_nt` deja probate); doar 50 de lansări din #513 pe programele late. **Limite:** raportul `_tn` dintr-o singură
măsurătoare; umplerea verificată doar cu cel puțin un val lat plin.

Următorul pas: rândul P3m / P3o când îl rulează OS-ul (comparația U5 / U6); apoi documentul v10 (operanzi f16 în memoria plăcii, cu
predicții), fără cod pe placă.

---

## Sesiunea 303 — 29 noiembrie 2026, ~11:13–12:35 (ora României), în cloud, FĂRĂ placă — **regula valurilor și pentru dW (`_tn`): `mm_tc_v9_tn` lat unde câștigă (SIMULARE); nota P3n pentru OS**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 302, 10:45), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat
(os-522 deja comparat în sesiunea 302; os-523 cu rândul scurt dW + P3l abia „GATA DE TEST”; P3m încă nelegat în OS). Clona locală avea
o ramură `g0-g2-fundatie` veche, divergentă — păstrată local ca `vechi-local-backup`, lucrat pe `origin/g0-g2-fundatie`.
Planul + predicțiile T1–T6 scrise înainte de cod (`docs/C-168_P3_TN_LAT.md`, commit `d84f1c8`).

| Ce | Rezultat | Stare |
|---|---|---|
| Socoteala dinainte (CALCUL) | dW în #513: capul 16 384 × 768 × k = 8 valuri lat / 11 îngust; celelalte 36 de forme dW 2 / 2 → doar capul ar trece lat (cu raportul `_nt`, 1,239) | — |
| T1 | lot 2 și lot 6: exact 1 lansare lățită (dW-ul capului); qkv-513-dw îngust | **CONFIRMAT** (CALCUL) |
| T2 | QMD-ul lățit = construcția directă `V9Tn` la 100 KiB; `wide_tn: false` = `_tiered` octet cu octet; `tn = 0` → nimic | **CONFIRMAT** (CALCUL) |
| T3 | modelul mic, 5 pași, pe lansare + lat dW (1 SM): aceiași biți ca la 64 KiB; 5 `V9Tn` pe pas | **PASS în SIMULARE** |
| T4 | refuzurile (zona la 100 KiB, liste de altă lungime, fără v8), zona neatinsă; prin RAM copiile la 17 | **CONFIRMAT** (CALCUL) |
| T5 / T6 (pe placă; raportul pe val pentru `_tn` din rândul scurt dW) | nota `integration/cyber-universe/C-168_P3n_dw-lat.md` | NOT TESTED |
| Testele | `tools/check.sh` (format, clippy, teste pe gazdă, no_std) | **1 601 PASS**, 0 FAIL |

Cod nou (doar adăugări): `train_step::{v9_wide_tn_wins, widen_v9_tn, V9_WIDE_TN_WAVE_PERMILLE, V9TierWide,
pack_mixed_fast_attn14_tiered_wide}`, `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_wide`; `widen_v9_nt` are acum corpul comun
cu `widen_v9_tn` (aceiași octeți); `finish_tier` schimbă alegerile doar dacă totul reușește. Test T319. **Nou pentru placă:** nimic
(programul `mm_tc_v9_tn` deja probat); se leagă doar după rândul scurt dW. **Limită:** raportul pe val pentru `_tn` e împrumutat
de la `_nt` (DEDUS), de înlocuit cu cifra din os-523.

Următorul pas: comparațiile os-523 când vin (rândul scurt dW → raportul `_tn` și dacă `v9n_tn@100k` bate `v8n@64k`; P3l E1–E4),
apoi rândul P3m când îl rulează OS-ul.

---

## Sesiunea 302 — 29 noiembrie 2026, ~09:11–10:50 (ora României), în cloud, FĂRĂ placă — **„treapta pe lansare”: 100 KiB doar pe lansările v9 + `v9_nt` lat după regula valurilor (SIMULARE); nota P3m pentru OS**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 301, 09:08), l-am pus `ocupat`. Niciun rezultat nou de pe placă (ultimul ciclu,
07:59, e os-521, deja comparat). Am luat pasul următor din coadă (`docs/C-168_OS521_100K.md` §3, punctele 3 și 4). Planul + predicțiile
W1–W8 scrise înainte de cod (`docs/C-168_P3_TREAPTA_PE_LANSARE.md`, commit `cd873c1`).

| Ce | Rezultat | Stare |
|---|---|---|
| Socoteala dinainte (CALCUL) | lot 6: 86 de lansări v9n + **36 de cozi v8n pe forme `TB`** (felul care a pierdut ~9 % la 100 KiB în os-521); qkv **din pas** are m = 3 072, nu 6 144 ca proba → după valuri rămâne îngust; capul (3 072×16 384×768) câștigă lat | — |
| W1 | lot 2: 50 QMD-uri v9 la 26, 362 la 17; lot 6: 86 / 326; restul zonei = zona la 64 KiB; QMD-urile v9 = construcția directă la 100 KiB | **CONFIRMAT** (CALCUL) |
| W2 | 100 / 124 de schimbări de treaptă între lansări vecine; fără v9 = 0 | **CONFIRMAT** (CALCUL) |
| W3 | modelul mic, 5 pași: pe lansare = aceiași biți ca la 64 KiB și ca tot pasul la 100 KiB; simulatorul vede 26 exact pe v9 | **PASS în SIMULARE** |
| W4 | regula lată: în #513 doar capul (lot 2 și 6); qkv-513 (proba) lat; QMD-ul lățit = construcția directă | **CONFIRMAT** (CALCUL) |
| W5 | lat pe modelul mic (v8n, 1 SM): aceiași biți | **PASS în SIMULARE** |
| W6 | refuzuri (mască de altă lungime, QMD deja la 26, lățire pe zonă la 100 KiB, lat fără v8), zona neatinsă; prin RAM copiile la 17 | **CONFIRMAT** (CALCUL) |
| W7 / W8 (timpii pe placă: −0,5…−2 ms; capul −0,1…−0,3 ms) | nota `integration/cyber-universe/C-168_P3m_treapta-pe-lansare.md` (după P3k) | NOT TESTED |
| **P3k pe placă venit (10:04 / 10:09) — comparat** (`docs/C-168_P3K_PAS_100K_PLACA.md`) | lot 2 47 683 µs (−0,40 ms), oracolul ACELEAȘI NUMERE; lot 6 **114 940 µs = 26 726 simb/s** (−0,96 ms), pierderile identice cu 64 KiB | **CONFIRMAT** lot 2; Z7 (−2…−8 ms) **RATAT**: v9 −3,2 ms, dar non-v9 +2,0 ms la 100 KiB (cozile `TB` +6…9 %, `ln_fwd` +7 %) → exact ce repară P3m |
| Testele | `tools/check.sh` (ținta no_std reinstalată în sesiune) | **1 598 PASS**, 0 FAIL |

Cod nou (doar adăugări): `train_step::{lift_qmds_to_sm_step_100k, v9_lift_mask, v9_wide_nt_wins, widen_v9_nt, V9Step, V9Tier,
pack_mixed_fast_attn14_tiered, V9_WIDE_BLOCKS_100K, V9_NARROW_BLOCKS_100K, V9_WIDE_WAVE_PERMILLE}`,
`batch_ram::pack_mixed_fast_via_ram_attn14_tiered`; test T318. **Nou pentru placă:** doar alternarea 17 / 26 între lansări vecine și
`mm_tc_v9_nt` pe forma capului (program deja probat).

Următorul pas: comparația rândului P3m (pe lansare, lângă P3k) când vine; cererea rândului scurt dW (`_tn`) rămâne; altfel P3l
după P3k, sau regula valurilor și pentru `_tn` (v9_tn lat; încă nemăsurat în fereastră).

## Sesiunea 301 — 29 noiembrie 2026, ~07:14–09:08 (ora României), în cloud, FĂRĂ placă — **proba de diagnostic „unde se duce timpul înmulțirii” (P3l): trei programe-martor din `mm_tc_v9n_nt`, E0 CONFIRMAT (CALCUL) + aceiași biți în SIMULARE; nota pentru OS**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 300), l-am pus `ocupat`. Din hub: os-521 (proba `--mm-tc-100k`, P3j) a pornit
pe placă la 07:09, rezultatul a venit la 08:00, la sfârșitul lucrului (comparat mai jos). Am luat cererea centrului din 04:10 („înainte de un v10,
o măsurătoare care să arate unde se duce timpul, cu prezicere scrisă înainte”). Planul + predicțiile E0–E4 scrise înainte de cod
(`docs/C-168_P3_DIAG_TIMP.md`, commit `c6f3c64`). Unealta NAK (Mesa 26.3.1) refăcută în această sesiune (~10 min).

| Ce | Rezultat | Stare |
|---|---|---|
| Prima formă (bucăți scoase din sursă) | NAK reîmparte registrele: d2 cu 323 de `mov` în buclă (martorul 18), d1 cu 208 registre → ar fi măsurat compilatorul | ABANDONATĂ (înainte de placă), scris în §5 |
| Forma bună: bucăți inerte la rulare (`dz = m / (m + 1)` = 0) | `mm_tc_d1_l1` (citiri doar din L1), `mm_tc_d2_nosts` (+ fără conversie / scriere în memoria comună), `mm_tc_d3_noldg` (+ fără citiri) | scrise, compilate |
| E0: listările | 160 de registre ca martorul (aceeași ocupare la 64 / 100 KiB), bucla păstrează toate operațiile martorului, pe drumul care rulează 205 / 156 / 97 de instrucțiuni, mereu 32 `hmma` + 16 `ldsm` + 1 barieră + 18 `mov`; `mm_tc_v9n_nt` recompilat = aceeași sumă, SPIR-V-ul celor șase v9 identic | **CONFIRMAT** (CALCUL, T317a) |
| Ce calculează cele trei | același produs: prima felie K repetată (`mm_tc_diag::tiled_operands`) = `mm_tc` pe operanzii repetați, aceiași biți, 64 și 100 KiB, cu / fără BIAS; refuzuri ca `v9n_nt` | **PASS în SIMULARE** (T317b, 36 de seturi) |
| E1–E4 (timpii pe placă) | nota `integration/cyber-universe/C-168_P3l_diag-timp.md` (după P3j) | NOT TESTED |
| **os-521 (P3j) venit la 08:00 — Z4** | placa ia treapta de 100 KiB (26 / 26 / 26): toate seturile aceiași biți, nicio eroare | **CONFIRMAT** (placa) |
| **Z5** | v9n_nt qkv 1,136 → 0,897 ms (−21,0 %), v9n_nn dX 0,988 → 0,829 (−16,1 %); v9_nt qkv 1,149 → **0,834 ms (26,1 TFLOP/s)**; martorul v9_nn −0,2 % | **CONFIRMAT** (placa) |
| Martorii v8n / v8r @100k | dX ±2 %, dar qkv **+8,7 / +9,4 %** (L1 28 KiB în loc de 64, doar pe forma `TB`) | RATAT pe qkv (prezis ±3 %) |
| dW (`_tn`) | toate în afara ferestrei de 1 800 s → timpi nefolosibili (bitii corecți) | NOT TESTED (cerut rând scurt) |
| Testele | `tools/check.sh` | **1 594 PASS**, 0 FAIL (format, clippy, teste pe gazdă, no_std) |

Cod nou (doar adăugări): modulul `nvidia_ga104::mm_tc_diag` (`D1_L1`, `D2_NOSTS`, `D3_NOLDG`, `PROGRAMS`, `BASELINE`, `fits`,
`tiled_operands`), `gpu_sim::cmdproc::{mm_tc_diag_on_cpu, MM_TC_DIAG_NEEDS}`, `#ifdef DIAG_*` în `tools/nak/mm_tc_v9.comp` (fără
ele, aceleași programe), 3 rânduri în `tools/nak/build2.sh`; test T317. **Nou pentru placă:** trei programe noi (aceleași instrucțiuni
ca `mm_tc_v9n_nt`), nimic altceva.

Comparația os-521: `docs/C-168_OS521_100K.md`. Nota P3k actualizată: **condiția e îndeplinită, pasul la 100 KiB cu v9 se poate rula**
(Z7 revizuit: lot 6 −2…−8 ms, 35 %).

Următorul pas: comparația pasului P3k când vine; până atunci „treapta pe lansare” (100 KiB doar pe lansările v9, plan + predicții întâi)
și alegerea v9_nt lată pe formele qkv la 100 KiB; P3l după P3k și rândul scurt dW.

## Sesiunea 300 — 29 noiembrie 2026, ~05:10–06:44 (ora României), în cloud, FĂRĂ placă — **Z3 în pas: pasul mixt rapid întreg la treapta de 100 KiB (doar adăugări, SIMULARE) + nota P3k pentru OS (se leagă doar după P3j)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 299), l-am pus `ocupat`. Din hub: proba `--mm-tc-100k` (P3j) **n-a venit**
(ultimul jurnal din `rezultate/os-automat/2026-11-29/` e lanțul C-54). Am făcut pasul următor din coadă: Z3 în pas. Planul și
predicțiile Z3a–Z3e scrise înainte de cod (`docs/C-168_P3_Z3_IN_PAS.md`, commit `97c32a6`).

| Ce | Rezultat | Stare |
|---|---|---|
| Z3a: zona #513 lot 2 / 6 la 100 KiB față de 64 KiB | doar cele 3 câmpuri ale treptei diferă (1 236 de octeți = 3 × 412 QMD-uri), aceleași adrese / alegeri / cbuf-uri | **PASS** (CALCUL) |
| Z3b: QMD-urile simple și v9 | = construcția directă `to_bytes_with_sm_config_ga10x(…, 100 KiB)` (229 simple + 50 / 86 v9) | **PASS** (CALCUL) |
| Z3c: modelul mic, 5 pași P5d, la 100 KiB | aceiași biți ca la 64 KiB, fără și cu v9; simulatorul vede 26/26/26 pe fiecare lansare | **PASS în SIMULARE** |
| Z3d: drumul prin RAM | aceeași zonă în afara celor 3 câmpuri, copiile cu 26 | **PASS** (CALCUL) |
| Z3e: refuzurile | fără treaptă / amestecată / 80 KiB / funcțiile vechi la 100 KiB → refuzate, zona neatinsă | **PASS** (CALCUL) |
| Pe placă | nota `integration/cyber-universe/C-168_P3k_pas-la-100k.md` — doar după P3j (Z4, Z5) | NOT TESTED |
| Testele | `tools/check.sh` | **1 588 PASS**, 0 FAIL (format, clippy, teste pe gazdă, no_std) |

Cod nou (doar adăugări): `train_step::{lift_zone_to_sm_step_100k, pack_with_sm_step_ga10x, pack_mixed_fast_attn14_ga10x}`,
`batch_ram::pack_mixed_fast_via_ram_attn14_ga10x`; test T316. **Nou pentru placă:** nimic peste P3j.

Următorul pas: comparația probei `--mm-tc-100k` (P3j: Z4 / Z5) când vine; apoi, dacă iese, rândul pasului la 100 KiB (P3k: Z6 / Z7).
Dacă P3j nu vine: alt punct deschis din C-168 (p.4 / p.5) sau din coada C-157, cu planul + predicțiile întâi.

## Sesiunea 299 — 29 noiembrie 2026, ~03:10–04:20 (ora României), în cloud, FĂRĂ placă — **os-517 comparat: `mm_tc_v9` pe placă corect (X4 CONFIRMAT) dar mai lent (X5 RATAT, ×0,80–0,89) + treapta de 100 KiB în cod (Z1, Z2 CONFIRMATE; Z3 în SIMULARE la nivel de program) + proba pentru OS (P3j)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 298), l-am pus `ocupat`. Din hub: os-517 (`--mm-tc-v9`) a venit (raportul
centrului + jurnalul plăcii `gpu-jurnal-226`). Detaliile: `docs/C-168_OS517_V9.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| X4: cele 6 programe v9 pe placă | 1 / 1 set cu aceiași biți ca `mm_tc` fiecare | **CONFIRMAT** (placa) |
| X5: viteza v9 @64k (prezis 27–31 TFLOP/s) | v9_nt 1,153 ms (18,9), v9n_nt 1,135 ms (19,1), v9_nn dX 1,166 ms (18,6); față de v8n / v8r ×0,80–0,89 | **RATAT** (modelul §2 greșit; bănuiala: 8 grupuri / SM în loc de 12–16) |
| X6 / Y6 | v9 nu intră în pas la 64 KiB; rândul `--pas-v9` (P3i) nu se rulează | NOT TESTED (anulat) |
| Z1: `qmd::encode_with_sm_config_ga10x` (doar adăugare) | 8–64 KiB = aceleași cuvinte ca `encode_with_sm_config` (32 de cazuri); 100 KiB = doar `MIN/TARGET/MAX` = 26 | **PASS** (CALCUL) |
| Z2: ocuparea la 100 KiB | v9n 2 → 3, v9 _nt/_tn 1 → 2, _nn 1; niciun program nu pierde blocuri | **PASS** (CALCUL) |
| Z3: v9 cu QMD la 100 KiB | aceiași biți ca la 64 KiB și ca `mm_tc` (24 de seturi); treaptă necunoscută refuzată în `gpu-sim` | **PASS în SIMULARE** (program); în pas NOT TESTED |
| Z4–Z7 | nota `integration/cyber-universe/C-168_P3j_treapta-100k.md` | NOT TESTED (placa) |
| Testele | `tools/check.sh` | **1 584 PASS**, 0 FAIL |

Următorul pas: comparația probei `--mm-tc-100k` (Z4 / Z5) când vine; până atunci, Z3 în pas (`pack_with_sm_step` pentru 100 KiB,
doar adăugare) ca să fie gata legarea dacă Z5 iese.

## Sesiunea 298 — 29 noiembrie 2026, ~01:11–02:40 (ora României), în cloud, FĂRĂ placă — **P5e comparat cu os-516 (N5 RATAT ca mărime, N6 / N7 CONFIRMATE; pasul lot 6 115,9 ms, record) + propunerea treptei de 100 KiB pentru `mm_tc_v9` (Z1–Z7, scrise înainte de cod)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 297), l-am pus `ocupat`. Din hub: os-516 (P5e) a venit cu toate patru rândurile;
proba `--mm-tc-v9` (os-517) nu. Detaliile: `docs/C-168_P5_LIPIRE_PLAN.md` §18 (os-516) și `docs/C-168_P3_V9_TREAPTA_100K.md` (propunerea).

| Ce | Rezultat | Stare |
|---|---|---|
| P5e pe placă, lot 6 (os-516 față de os-514 / os-515) | pasul 117 886 → 117 043 µs fără P5d, 117 434 → **115 895 µs** cu P5d (= 26 506 simb/s); „proj-dX+gelu” 9 748 → 8 596 µs (prezis 7 600–8 200) | N5 **RATAT ca mărime** (−1,15 ms din −1,5…−2,1 prezise; cauza confirmată, peste pragul de −0,8) |
| P5e + P5d, cozile `_res` lot 6 | 9 801 → 9 176 µs (408 → 382 µs pe lansare) | N6 **CONFIRMAT** (placa, −0,63 ms din −0,5…−0,9) |
| P5e oracolul lot 2 (ambele rânduri) | ACELEAȘI NUMERE | N7 **CONFIRMAT** (placa) |
| Zgomotul măsurat | programul neatins `_geluf`: ±10 µs la lot 6, până la ±170 µs la lot 2 | lot 2 se citește doar la sute de µs |
| Treapta de 100 KiB (v9n 2 → 3 blocuri pe SM, v9 1 → 2) | propunere + Z1–Z7; valoarea câmpului (26 = 0x1a) din tinygrad (MIT) ca specificație | PROPUNERE (NOT TESTED; nimic trimis) |
| `T311` / `T312` în `TEST_MATRIX.md` | placa trecută la os-515 / os-516 | actualizat |
| Verificările întregi (`tools/check.sh`) | format, clippy, teste pe gazdă, no_std: toate trec | **1579 PASS** |

**Nou pentru placă:** nimic. Pentru OS: rândul lot 6 cu `--pas-coada-pf --pas-rezidual-inainte-lipit` e pasul cel mai rapid măsurat
(martorul pentru `--pas-v9`, P3i). Treapta de 100 KiB ar fi nouă pentru placă (o valoare nouă în trei câmpuri pe care le scriem deja) —
doar după os-517 și după codul din pașii 1–2 ai propunerii.

**Următorul pas:** comparația os-517 (`--mm-tc-v9`: X4 / X5) când vine, apoi rândul `--pas-v9` (Y6); altfel pasul 1 al propunerii de 100 KiB
(`qmd::encode_with_sm_config_ga10x` + `SM_CONFIG_STEPS_GA10X`, doar adăugări, teste Z1 / Z2), apoi SIMULAREA (Z3).

## Sesiunea 297 — 28–29 noiembrie 2026, ~23:13–00:55 (ora României), în cloud, FĂRĂ placă — **P5d comparat cu os-515 (M6 revizuit CONFIRMAT, M7 CONFIRMAT) + C-168 p.3 pasul 3: `mm_tc_v9` legat în pas (alegerea pe formă, doar adăugări) → PREDARE P3i; T314 SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 296), l-am pus `ocupat`. Din hub: os-515 (P5d) a venit; os-516 (P5e) și proba
`--mm-tc-v9` nu. Detaliile: `docs/C-168_P5_LIPIRE_PLAN.md` §17 (os-515), `docs/C-168_P3_V9_IN_PAS.md` (plan, Y1–Y6, rezultat);
nota pentru OS: `integration/cyber-universe/C-168_P3i_v9-in-pas.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| P5d pe placă (os-515 față de os-514) | lot 6 117 886 → 117 434 µs (−0,45 ms, −24 lansări), coada `_res` +43 µs pe lansare (prezis +40); lot 2 −0,07 ms | M6 revizuit **CONFIRMAT** (placa); M6 vechi RATAT |
| P5d oracolul lot 2 | ACELEAȘI NUMERE | M7 **CONFIRMAT** (placa) |
| Y1: `v9 = None` = `attn13` octet cu octet | #513 lot 2 / lot 6, și prin RAM | **PASS (SIMULARE)** |
| Y2: modelul mic cu v9 aceiași biți | 5 pași, 4 viteze, toate cele 6 programe v9 folosite | **PASS (SIMULARE)** |
| Y3: #513 lot 6 | toate cele 86 `mm_tc_v8n` → v9n (nn 36 / nt 13 / tn 37); v7 și cozile neschimbate | **PASS (SIMULARE)** |
| Y4: #513 lot 2 | 50 v8n → v9n (nt 13 / tn 37), 49 v7 rămân; v9 128×128 nefolosit în #513 | **PASS (SIMULARE)** |
| Y5: forme neîncărcate rămân pe v8n; refuzuri | adresă nealiniată, v9 fără v8 refuzate | **PASS (SIMULARE)** |
| Y6, X4–X6 (placa) | proba `--mm-tc-v9` cerută OS-ului, apoi rândul `--pas-v9` | NOT TESTED |
| Verificările întregi (`tools/check.sh`: format, clippy, teste, no_std) | toate trec | **1579 PASS** |

**Nou pentru placă:** nimic în plus față de P3h (aceleași 6 programe), doar folosirea lor în pas, **după** proba `--mm-tc-v9`. Doar adăugări:
`train_step::{V9Programs, v9_program, pack_mixed_fast_attn14, TcPick::V9*}`, `batch_ram::pack_mixed_fast_via_ram_attn14`; `attn13` = învelișul
lui `attn14` cu `None` (aceiași octeți).

**Următorul pas:** comparațiile când vin (os-516 = P5e: N5–N7; `--mm-tc-v9`: X4 / X5); altfel propunerea treptei de 100 KiB în QMD (2 → 3
blocuri v9n pe SM; nou pentru placă, de propus întâi, cu predicții).

## Sesiunea 296 — 28 noiembrie 2026, ~21:10–22:10 (ora României), în cloud, FĂRĂ placă — **C-168 p.3: `mm_tc_v9` (6 programe pe formă) scris, compilat, numărat pe listare (X1 CONFIRMAT, X2 PARȚIAL) și verificat în SIMULARE (X3) → PREDARE proba `--mm-tc-v9`; T313 CALCUL + SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 295), l-am pus `ocupat`. Niciun rând nou de pe placă de comparat (os-515 pornit
la 20:50, fără raport încă). Unealta NAK a doua (Mesa 26.3.1) reconstruită în cloud: `mm_tc_v8r` a ieșit cu aceeași sumă `6e28d531…`.
Detaliile: `docs/C-168_P3_V9_LISTARE.md`; nota pentru OS: `integration/cyber-universe/C-168_P3h_mm-tc-v9.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| Sursa `tools/nak/mm_tc_v9.comp` → 6 programe (`_nn` / `_nt` / `_tn` × 128×128 / 128×64) | compilate de două ori, aceleași SHA-256; 0 spills, 0 memorie locală | **PASS (CALCUL)** |
| X1: întregi + copii pe `hmma` ≤ 8 | 2,1 / 2,1 / 5,9 (v9 nt / tn / nn), 2,9 / 2,6 / 6,4 (v9n); v8r / v8n numărate la fel: 19,3 / 16,9 | **CONFIRMAT (CALCUL)** |
| X2: registre ≤ 168 (v9n) / ≤ 128 (v9) | v9n 160 / 160 / 168 ✓; v9 `_nt` / `_tn` 128 ✓, v9 `_nn` 136 ✗ | **PARȚIAL (CALCUL)** |
| Ocuparea la 64 KiB | memoria comună (40 960 / 30 720 B) → 1 bloc pe SM (v9), 2 (v9n); treapta de 100 KiB ar da 2 / 3 (nou pentru placă, nefăcut) | CALCUL — riscul (b) din propunere, adevărat |
| Găsite pe listare | ultima felie fără `if` (−120 copii), operandul transpus pe 4 rânduri (−320 copii la `_tn`), ordinea citirilor aleasă pe formă | CALCUL |
| X3: aceiași biți ca `mm_tc` | 36 / 36 seturi (6 programe × 3 mărimi × cu/fără BIAS) prin pushbuffer + QMD; refuzate: alți biți TA/TB, k % 32, n % lățime, A nealiniat, bloc / grilă greșite | **PASS (SIMULARE)** |
| X3 în pasul #513 | v9 nelegat încă în pas | NOT TESTED |
| X4–X6 (placa) | proba `--mm-tc-v9` cerută OS-ului | NOT TESTED |
| Verificările întregi (`tools/check.sh`: format, clippy, teste, no_std) | toate trec | **1575 PASS** |

**Nou pentru placă:** 6 programe (`mm_tc_v9_{nn,nt,tn}`, `mm_tc_v9n_{nn,nt,tn}`, SHA-256 în notă), sub o opțiune a OS-ului oprită
implicit; aceleași câmpuri de QMD ca v8 (registre 128–168, memorie comună sub 48 KiB, treapta 64 KiB). Doar adăugări în bibliotecă:
`nvidia_ga104::mm_tc_v9`, `gpu_sim::cmdproc::{mm_tc_v9_*_on_cpu, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS}`. Schimbare de fel (nu de interfață):
programele v9 ignoră biții TA / TB, se iau doar prin `mm_tc_v9::pick`.

**Următorul pas:** comparațiile când vin (P5d, P5e, `--mm-tc-v9`); altfel alegerea pe formă în pas cu v9 (SIMULARE) și propunerea pentru
treapta de 100 KiB.

## Sesiunea 295 — 28 noiembrie 2026, ~18:11–19:30 (ora României), în cloud, FĂRĂ placă — **os-512 / os-513 / os-514 comparate cu predicțiile (J6 RATAT, găsită cauza) + C-168 p.5 P5e: coada lui `_gelu` / `_res` cu citirile pornite înainte (`mm_tc_fast_pf`, 7 programe, aceiași biți) → PREDARE P5e; T312 CALCUL + SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 294), l-am pus `ocupat`. Veniseră trei rânduri de pe placă necomparate: os-512
(P5b + P3g, ciclurile 15:54 / 15:59 / 16:13), os-514 (P5c, 17:39 / 17:44), os-513 (P3f, 18:10). Comparațiile întâi
(`docs/C-168_P5_LIPIRE_PLAN.md` §14, `docs/C-168_OS505_OS507.md` §5), apoi planul P5e cu predicțiile N1–N7 scrise și urcate **înainte de
cod** (§15, commit `89a30de`), apoi codul; rezultatul în §16. Dosarul local vechi `cyber-gpu` (istorie nelegată, sesiunea 196) lăsat
deoparte; lucrul pe o clonă proaspătă.

| Ce | Rezultat | Stare |
|---|---|---|
| J6 (P5b) câștig 1,0–1,8 ms la lot 6 | −0,2 ms: `gelu_tr` −2,56 ms cum am prezis, dar „proj-dX+gelu” +2,29 ms (nu +0,1) | **RATAT (placa)** — cauza aflată |
| J4 / J7, K5 / K6 (P5b, P3g) | 455 lansări; oracolul lot 2 ACELEAȘI NUMERE; v8r 216 µs pe lansare (prezis 217–225); lot 6 neschimbat | **CONFIRMAT (placa)** |
| L5 / L6 / L7 (P5c) | −12 lansări; lot 6 **−0,93 ms** (prezis 0,6–1,1) → 117,8 ms = **26 085 simb/s**; oracolul lot 2 ACELEAȘI NUMERE | **CONFIRMAT (placa)** |
| W1 / W3 / W4 (P3f) | 0 seturi în afara ferestrei, lanțul 1 419 s; dW v8r 1,546 ms, v8n 1,459 ms | **CONFIRMAT (placa)** |
| W2 (P3f) | 3 / 4 în ±3 %; v8n dX 0,910 ms (−4 %, mai bine) | **RATAT ÎN BINE** (o valoare) |
| Cauza lui J6 (CALCUL) | în listarea `mm_tc_v8n_gelu` fiecare din cele 64 de citiri ale lui `u` stă în blocul ei păzit, una după alta → așteptarea memoriei plătită de 64 de ori pe val (~190 µs pe lansare la lot 6, cât s-a măsurat); coada `_res` (P5d) la fel → M6 revizuit (−0,1…−0,6 ms la lot 6) | DEDUS |
| N1 fără `-DPF` aceiași octeți | 15 programe de azi recompilate = aceleași SHA-256 | **PASS (CALCUL)** |
| N2 registre | `_gelu_pf` 128 / 128 / 144, `_res_pf` 128 / 128 / 144 / 120 = ale programelor înlocuite; 0 spills în memorie | **PASS (CALCUL)** |
| N3 aceeași aritmetică, citiri înainte | `compara_pf.py` (nou): aceleași operații în virgulă mobilă în ordine pe toate 7; citiri în așteptare deodată 1 → 8 (v7 1 → 16); greșeli plantate prinse | **PASS (CALCUL)** |
| N4 SIMULARE | modelul mic P5a–P5d cu `_pf` în locuri = aceiași biți pe 4 viteze; #513 lot 2 / 6: 36 QMD-uri cu adresa și registrele bune | **PASS (SIMULARE)** |
| N5 / N6 / N7 | scrise înainte (lot 6 −1,5…−2,1 ms din GELU'; −0,5…−0,9 cu P5d; oracolul lot 2) | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std (aceiași pași ca `tools/check.sh`; T280d învățat să ignore blocurile `#ifdef PF`) | **1570 PASS** |

**Nou pentru placă:** șapte programe (`mm_tc_v7_gelu_pf` / `v8_gelu_pf` / `v8n_gelu_pf`, `mm_tc_v7_res_pf` / `v8_res_pf` / `v8n_res_pf` /
`v8r_res_pf`, SHA-256 în notă), care intră în locurile programelor `_gelu` / `_res` fără nicio altă schimbare. Doar adăugări în
bibliotecă: modulul `nvidia_ga104::mm_tc_fast_pf` (octeți, SHA-256, registre, `check()`). Nota:
`integration/cyber-universe/C-168_P5e_citiri-coada-inainte.md`; nota P5d are o actualizare (M6 revizuit).

**Următorul pas:** comparațiile când vin (P5d M6 / M7 cu socoteala revizuită, P5e N5–N7); altfel P5f (cele 98 `colsum` finale într-o
lansare) sau v8r în locul lui v8n la produsele înainte (os-513: ×1,046 pe qkv), cu plan + predicții întâi.

## Sesiunea 294 — 28 noiembrie 2026, ~16:11–17:50 (ora României), în cloud, FĂRĂ placă — **C-168 p.5 P5d: reziduurile înainte lipite în coada lui „out” / „proj” (`mm_tc_*_res`, `Plan::with_fused_res_fwd`, `pack_mixed_fast_attn13`) → PREDARE P5d; T311 CALCUL + SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 293), l-am pus `ocupat`. Nu venise nimic nou de pe placă (os-512 GATA DE TEST,
nerulat), deci P5d: planul + predicțiile M1–M7 scrise și urcate **înainte de cod** (`docs/C-168_P5_LIPIRE_PLAN.md` §12, commit
`2b60215`), apoi codul; rezultatul în §13. Unealta NAK a doua (Mesa 26.3.1) reconstruită în cloud (~35 min). Dosarul local vechi
`cyber-gpu` (istorie nelegată, sesiunea 196) lăsat deoparte, ca în sesiunea 293; lucrul pe o clonă proaspătă.

| Ce | Rezultat | Stare |
|---|---|---|
| M1 fără `-DRES` aceiași octeți | 11 programe vechi (v7 / v8 / v8n / v8r, variantele GELU' și `geluf`, `mm_tc_gelu`) recompilate = aceleași SHA-256 | **PASS (CALCUL)** |
| M2 registre | v7_res 128, v8_res 128, v8n_res 144, v8r_res 120 (ca programele simple), 0 spills în memorie; toate < 64 KiB | **PASS (CALCUL)** |
| M3 coada = simplă + o `fadd.ftz` cu `res` | `compara_res.py` (nou): 32 / 64 / 64 / 64 cozi; citirea de la 0x730 cu indicele lui C; restul programului = cel simplu, în ordine; 3 greșeli plantate prinse | **PASS (CALCUL)** |
| M4 model mic 5 pași | P5a + P5b + P5c ± P5d aceiași biți pe v7 / v8 / v8r / v8n; 86 → 82 lansări; produsul 256×512×128 cu bias pe fiecare program = produs + `vadd` | **PASS (SIMULARE)** |
| M5 #513 −24 lansări | lot 2 / 6: 436 → 412; lot 6 24 × v8n_res, lot 2 24 × v7_res; restul alegerilor și cbuf-urilor identice; refuzuri; prin RAM aceeași listă | **PASS (SIMULARE)** |
| M6 / M7 | scrise înainte (−0,5…−1,1 ms la lot 6, −0,3…−0,9 la lot 2; oracolul lot 2) | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std (`tools/check.sh`; ținta no_std instalată în cloud) | **1 566 PASS** |

**Aflat:** la lot 2 „out” / „proj” merg azi pe v7, nu pe v8r cum presupunea planul; `mm_tc_v8r_res` e făcut și testat, dar #513 nu-l
folosește azi.

**Nou pentru placă:** patru programe (`mm_tc_v7_res` / `v8_res` / `v8n_res` / `v8r_res`, SHA-256 în notă), doar pe produse aliniate, cu o
citire și o adunare în plus pe element. Doar adăugări în bibliotecă: `mm_tc_fast_res`, `MixedLaunch::TcRes` (variantă nouă a unui enum
public — OS-ul folosește doar `matches!`; un test al nostru cu `match` complet a cerut o ramură), `Plan::with_fused_res_fwd`, `ResFast`,
`TcPick::V7Res / V8Res / V8nRes / V8rRes`, `pack_mixed_fast_attn13`, `pack_mixed_fast_via_ram_attn13`. Nota:
`integration/cyber-universe/C-168_P5d_rezidual-inainte-in-coada.md`.

**Următorul pas:** comparațiile când vin (P5b J6 / J7, P5c L6 / L7, P5d M6 / M7, P3f, P3g); altfel P5f (cele 98 `colsum` finale într-o
lansare, aceiași biți) cu planul + predicțiile întâi.

## Sesiunea 293 — 28 noiembrie 2026, ~14:10–15:35 (ora României), în cloud, FĂRĂ placă — **P5a comparat cu os-508 + C-168 p.5 P5c: GELU înainte lipit în coada lui „fc” (`mm_tc_*_geluf`, `Plan::with_fused_gelu_fwd`, `pack_mixed_fast_attn12`) → PREDARE P5c; T310 CALCUL + SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 292), l-am pus `ocupat`. A venit os-508 (P5a pe placă) → comparația întâi
(`docs/C-168_P5_LIPIRE_PLAN.md` §10), apoi codul P5c după planul scris în sesiunea 292 (§9, predicțiile L1–L7). Unealta NAK a doua
(Mesa 26.3.1) reconstruită în cloud (~35 min). Dosarul local vechi `cyber-gpu` (sesiunea 196, istorie nelegată) lăsat deoparte;
lucrul pe o clonă proaspătă a ramurii `g0-g2-fundatie`.

| Ce | Rezultat | Stare |
|---|---|---|
| I3 P5a lot 6 (os-508) | 119,8 → 118,8 ms = −1,0 ms (banda 0,5–1,1) | **CONFIRMAT (pe placă)** |
| I3 P5a lot 2 | −0,9 ms (prezis 0,2–0,4; o singură măsurătoare) | **RATAT ÎN BINE (pe placă)** |
| I4 oracolul lot 2 | aceleași numere | **CONFIRMAT (pe placă)** |
| L1 fără `-DGELU_FWD` aceiași octeți | v7 / v8 / v8n / v8r / variantele GELU' / `mm_tc_gelu` recompilate = aceleași SHA-256 | **PASS (CALCUL)** |
| L2 registre | v7_geluf 128, v8_geluf 128, v8n_geluf 144 (ca programele simple; 4 / 2 / 3 blocuri pe SM), 0 spills în memorie | **PASS (CALCUL)** |
| L3 coada `act` = `gelu_tr` mod 0 de pe placă | `compara_gelu_fwd.py` (nou): 32 / 64 / 64 cozi = arborele celor 58 de operații ale lui `gelu_tr` (Mesa 25.0.7) după rescrieri exacte; din valoarea scrisă în C, scrise la `act`; restul programului = cel simplu; 3 greșeli plantate prinse | **PASS (CALCUL)** |
| L4 model mic 5 pași | P5a + P5b ± P5c aceiași biți (os-500 → v7_geluf; v8 + v8r → v8_geluf); 88 → 86 lansări; produsul 256×512×128 cu bias pe fiecare program = fc + `gelu_tr` | **PASS (SIMULARE)** |
| L5 #513 −12 lansări | lot 2 / 6: 448 → 436; lot 6 12 × v8n_geluf, lot 2 12 × v8_geluf; restul alegerilor și cbuf-urilor identice; refuzuri; prin RAM aceeași listă | **PASS (SIMULARE)** |
| L6 / L7 | scrise înainte (−0,6…−1,1 ms la lot 6; oracolul lot 2) | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std (`tools/check.sh`) | **1 557 PASS** |

**Nou pentru placă:** trei programe (`mm_tc_v7_geluf` / `v8_geluf` / `v8n_geluf`, SHA-256 în notă; două au ~70 KiB, peste 64 KiB),
doar pe produse aliniate, cu o scriere în plus pe element. Doar adăugări în bibliotecă: `mm_tc_fast_gelu_fwd`, `MixedLaunch::TcGeluFwd`
(variantă nouă a unui enum public — OS-ul folosește doar `matches!`, deci compilează; un test al nostru cu `match` complet a cerut o
ramură), `Plan::with_fused_gelu_fwd`, `GeluFwdFast`, `TcPick::V7GeluF / V8GeluF / V8nGeluF`, `pack_mixed_fast_attn12`,
`pack_mixed_fast_via_ram_attn12`. Nota: `integration/cyber-universe/C-168_P5c_gelu-inainte-in-coada-fc.md`.

**Următorul pas:** comparațiile când vin (P5b J6 / J7, P5c L6 / L7, P3f W1–W4, P3g K5 / K6); altfel P5d (reziduurile înainte în coada
lui „out” / „proj”) cu planul + predicțiile întâi.

## Sesiunea 292 — 28 noiembrie 2026, ~12:14–13:40 (ora României), în cloud, FĂRĂ placă — **comparațiile os-505 (`--mm-tc-v8r`) și os-507 (P4b) + dW în fereastră (nota P3f, T308 CALCUL) + v8r legat în pas (P3g, T309 SIMULARE) → PREDARE P3f, P3g**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 291), l-am pus `ocupat`. Au venit două rezultate pe placă: os-505 (proba v8r)
și os-507 (date reale = PyTorch; atenția înainte în pas, RECORD 25 635 simb/s). Comparațiile au întâietate (`docs/C-168_OS505_OS507.md`).

| Ce | Rezultat | Stare |
|---|---|---|
| V1 biții v8r (os-505) | 7 / 7 aceiași biți ca `mm_tc` | **CONFIRMAT (pe placă)** |
| V2 / V3 qkv / dX @64k | v8r 0,981 / 0,933 ms (benzi 0,85–1,01 / 0,83–0,99); ×1,09 / ×1,11 față de v8 → copiile de registre erau frâna lui v8 | **CONFIRMAT (pe placă)** |
| V4 dW @64k | în afara ferestrei de viteză | NEMĂSURAT |
| H6c atenția înainte lot 6 (os-507) | 3,146 ms (bandă 2,6–4,0) | **CONFIRMAT (pe placă)** |
| H6d pasul lot 6 cu garda P3e | 119,8 ms (bandă 121–126) | **RATAT ÎN BINE (pe placă)** |
| H7 oracolul lot 2 | aceleași numere | **CONFIRMAT (pe placă)** |
| T308 dW în fereastra de 1 800 s | modelul reface os-505; însoțitorii doar la @64k → 0 seturi afară (~1 266 s); dW întâi → 10 dX afară; doar dW → încape | **PASS (CALCUL)** |
| T309 v8r în pas (K1–K4) | model mic aceiași biți v8 = v8r; #513 lot 2 exact 24 V8 → V8r, restul octet cu octet; lot 6 neschimbat; refuzuri; prin RAM | **PASS (SIMULARE)** |
| K5 / K6, W1–W4 | scrise înainte | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std (`tools/check.sh`) | **1 548 PASS** |

**Nou pentru placă:** nimic nou ca program; P3g folosește în pas `mm_tc_v8r` (rulat deja în os-505), QMD cu 120 de registre. Doar
adăugări: `TcPick::V8r`, `pack_mixed_fast_attn11`, `pack_mixed_fast_via_ram_attn11`. Notele: `integration/cyber-universe/C-168_P3f_dw-in-fereastra.md`
(un fanion nou în probă: însoțitorii doar la 64 KiB) și `C-168_P3g_v8r-in-pas.md`.

**Următorul pas:** OS: P3f (rândul cu dW în fereastră), P3g (lot 2 cu oracolul), P5a / P5b. Noi: comparațiile când vin (W1–W4,
K5 / K6, I3 / I4, J6 / J7); altfel codul P5c — planul și predicțiile L1–L7 sunt scrise deja (`docs/C-168_P5_LIPIRE_PLAN.md` §9,
commit `3d5d07d`); întâi unealta NAK a doua (Mesa 26.3.1, ~35 min).

## Sesiunea 291 — 28 noiembrie 2026, ~10:13–11:26 (ora României), în cloud, FĂRĂ placă — **C-168 p.5 P5b: GELU' lipit în coada lui v7 / v8 / v8n (`mm_tc_*_gelu`, `pack_mixed_fast_attn10`) → PREDARE P5b; T307 SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 290), l-am pus `ocupat`. Niciun rezultat nou pe placă (os-505 repornit 10:04,
P4b / P3e / P5a încă nerulate) → P5b, cu planul și predicțiile J1–J7 întâi (`docs/C-168_P5_LIPIRE_PLAN.md` §7, commit `ec08d96`).
Unealta NAK a doua (Mesa 26.3.1) reconstruită în cloud (~35 min).

| Ce | Rezultat | Stare |
|---|---|---|
| J1a: sursele cu `#ifdef GELU`, fără fanion aceiași octeți | v7 / v8 / v8n / v8r / `mm_tc_gelu` recompilate = aceleași SHA-256 | **PASS (CALCUL)** |
| J1b: coada GELU' = a lui `mm_tc_gelu` | `compara_epilog.py --float` (nou: arborele valorii scrise): 32 / 64 / 64 cozi identice (21 operații) | **PASS (CALCUL)** |
| J2: registre | v7_gelu 128, v8_gelu 128, v8n_gelu 144 (ca fără GELU; 4 / 2 / 3 blocuri pe SM), 0 spills | **PASS (CALCUL)** |
| J3: model mic 5 pași rapizi | P5a = `mm_tc_gelu` = variantele rapide, aceiași biți; 90 → 88 lansări; produsul forțat pe fiecare program = biții lui `mm_tc_gelu` | **PASS (SIMULARE)** |
| J4: #513 lot 2 / 6 | 460 → 448 (pe placă 467 → 455); proj-dX lot 6 12 × v8n_gelu, lot 2 12 × v8_gelu; restul și alegerile identice | **PASS (SIMULARE)** |
| J5: refuzuri, `None` = `attn9`, prin RAM | toate | **PASS (SIMULARE)** |
| J6 / J7 (câștig 1,0–1,8 ms la lot 6; oracolul lot 2) | scrise înainte | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P5b_gelu-in-coada-rapida.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 538 PASS** |

**Nou pentru placă:** trei programe (`mm_tc_v7_gelu` ed808204…, `mm_tc_v8_gelu` d0d061ce…, `mm_tc_v8n_gelu` 81e6e4ab…), doar pe
produse aliniate. Doar adăugări (`mm_tc_fast_gelu`, `GeluFast`, `TcPick::V7Gelu/V8Gelu/V8nGelu`, `pack_mixed_fast_attn10`,
`pack_mixed_fast_via_ram_attn10`, înlocuitorii din `gpu-sim`). Două teste vechi care comparau sursele GLSL (T280d, T302e) știu acum
de blocul `#ifdef GELU` (v8r primește același bloc, nefolosit, ca sursele să difere tot doar prin ordinea citirilor).

**Următorul pas:** OS: P5a + P5b (după P4b). Noi: comparațiile când vin; altfel P5c (GELU înainte în coada lui „fc”) cu plan +
predicții întâi.

## Sesiunea 290 — 28 noiembrie 2026, ~09:12–09:58 (ora României), în cloud, FĂRĂ placă — **C-168 p.5: inventarul lansărilor mărunte (os-503) + planul P5a–P5g + P5a (`ln_back_res` în pasul rapid) → PREDARE P5a; T306 SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 289), l-am pus `ocupat`. Niciun rezultat nou pe placă (P4b, P3e, `--mm-tc-v8r`
încă nerulate) → C-168 p.5, cu planul și predicțiile întâi (`docs/C-168_P5_LIPIRE_PLAN.md`, commit `4b96a31`, înainte de cod).

| Ce | Rezultat | Stare |
|---|---|---|
| Inventarul (os-503, lot 6) | 297 lansări mărunte = 21,5 ms; `opt_step` 573 GB/s (94 % din vârf), `gelu_tr` 533, `vadd` 547, `colsum_part` 436; 98 `colsum` ~14 µs fiecare (costul lansării) | CALCUL |
| Podeaua | Adam F32 (28 B pe parametru) ≥ 4,5 ms oricum; după toate lipirile ~12–15 ms; **≤ 11 ms cere o decizie a lui Adrian** (starea lui Adam) | CALCUL / DEDUS |
| I1: model mic, 5 pași rapizi (`attn9`) cu `with_fused_back`, cu și fără colsum împărțit | aceiași biți (pierderi, gradient, greutăți); 76 → 72, 94 → 90 lansări | **PASS (SIMULARE)** |
| I2: #513 lot 2 / 6 | 484 → 460 (pe placă 491 → 467); exact 24 `vadd` + 24 `ln_back` → `ln_back_res`; restul identic; alegerile identice | **PASS (SIMULARE)** |
| I3 / I4 (câștig 0,5–1,1 ms la lot 6; oracolul lot 2) | scrise înainte | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P5a_rezidual-lipit-in-pas-rapid.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 529 PASS** |

**Nou pentru placă:** doar folosirea lui `ln_back_res` (binarul din os-415) în pasul rapid. **Niciun cod nou în bibliotecă**, nicio
schimbare incompatibilă. Aflat: packerul nu verifică dacă un program `Std` e încărcat — verificarea rămâne a OS-ului.

**CI:** rularea 591 (planul, `4b96a31`) verde; 592 (`e127322`) pornită la sfârșitul sesiunii; local toate verificările trec.

**Următorul pas:** OS: P5a (după P4b sau împreună). Noi: comparațiile când vin (P4b, P3e, `--mm-tc-v8r`); altfel P5b (GELU' în
coada lui v8n / v7 la „proj-dX”) cu planul + predicțiile întâi.

## Sesiunea 289 — 28 noiembrie 2026, ~08:11–09:05 (ora României), în cloud, FĂRĂ placă — **C-168 p.4: os-504 comparat (H4 CONFIRMATĂ, H5 RATATĂ în bine) + pasul 4: `attn_fwd_tc` legat în pas → PREDARE P4b; T305 SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 288), l-am pus `ocupat`. Rezultat nou pe placă: **os-504** (proba
`--atentie-fwd-tc` TRECE, ×5,45 la #513) + cererea centrului: atenția înainte pe circuite legată în pas. Planul și predicțiile
H6a–H6d / H7 scrise înainte de cod (`docs/C-168_ATTN_FWD_TC_PLAN.md` §11, commit `95d7e86`).

| Ce | Rezultat | Stare |
|---|---|---|
| H4 (5 / 5 seturi în margine) | 5 / 5; la #513 O 1,9e-4, P 5,2e-5 | **CONFIRMAT** (pe placă, os-504) |
| H5 (`atentie-513-b4` 0,37–0,62 ms) | 0,184 ms (×5,45; ~14,8 TFLOP/s pe cele 3 produse) | **RATAT în bine** (pe placă) |
| `MixedLaunch::AttnFwdTc`, `TcPick::AttnFwdTc`, `attn_fwd_tc_list`, `pack_mixed_fast_attn9`, `via_ram_attn9` (doar adăugări) | `attn_fwd_va = 0` = `attn8k` octet cu octet; packerii vechi refuză lista mutată | PASS |
| T305 S1–S3, S5 (H6a) | fără `attn_fwd_tc` aceiași octeți; #513: exact 12 lansări mutate, QMD-ul lui `attn_fwd_tc` (grila [4, 12, lot]), restul neschimbat (lot 6 cu gardă 13/0/134); refuzuri; prin RAM aceeași listă | PASS (SIMULARE) |
| T305 S4 (H6b): mini aliniat, 5 pași, față de tile3 | pierderea 4,8e-6, scăderea 1,7e-5, gradientul 6,3e-4 în toleranțe; greutățile **peste** 1e-3 pe biasuri (un element din `ln2.bias` L1 cu gradient ~0; K-bias = zgomot); reperul dovedit pe placă tot peste (2,5e-3) | PASS (SIMULARE) — H6b **PARȚIAL** |
| H6c / H6d / H7 (atenția înainte 2,6–4,0 ms; pasul lot 6 126–130 ms; oracolul lot 2) | scrise înainte | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P4b_atentie-fwd-tc-in-pas.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 526 PASS** |

**Note:** `docs/C-168_ATTN_FWD_TC_PLAN.md` §11–§12, T305 în `TEST_MATRIX.md`, rândul în `PROVENANCE.md`. **Nou pentru placă:**
doar folosirea în pas a lui `attn_fwd_tc` (același binar ca în os-504), sub opțiunea OS-ului. **Nicio schimbare incompatibilă**
(câte o variantă nouă la coada enum-urilor `MixedLaunch` și `TcPick`, ca la `Attn0Tc` / `V8n`; OS-ul nu le potrivește exhaustiv).

**CI:** rularea 589 (`9428d34`) pornită la sfârșitul sesiunii (cea anterioară, 588, verde); local toate verificările trec.

**Următorul pas:** OS: rândul lot 2 cu oracolul, apoi lot 6 (nota P4b; H6c / H6d / H7). Noi: comparațiile când vin (P4b, garda P3e,
`--mm-tc-v8r` V1–V4); altfel C-168 p.5 (lipirea lansărilor mărunte) cu planul + predicțiile întâi.

## Sesiunea 288 — 28 noiembrie 2026, ~07:11–07:50 (ora României), în cloud, FĂRĂ placă — **C-168 p.3: os-503 comparat (G7) + garda „sumă lungă” (dX-ul capului înapoi pe v7) → PREDARE P3e; T304 CALCUL + SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 287), l-am pus `ocupat`. Rezultat nou pe placă: **os-503** (pasul #513 cu
alegerea pe formă v8n / v7, record 21 837 simb/s) → comparația are întâietate.

| Ce | Rezultat | Stare |
|---|---|---|
| G7 alegerile (lot 6 v7 12 / v8n 135; lot 2 73 / 24 / 50) | exact ca prezis | **CONFIRMAT** (pe placă, os-503) |
| G7 biții | oracolul lot 2 aceleași numere; lot 6 pierderile identice cu os-496 | **CONFIRMAT** (pe placă) |
| G7 timpul (prezis ~133 ms, înmulțirile ~83,7) | 140,7 ms, înmulțirile 91,1 | **RATAT** (+5,8 %) |
| T304 C1: unde s-a dus diferența | o singură lansare: dX-ul capului (k = 16 384) 12,78 ms pe v8n = 6 TFLOP/s (modelul 3,46); celelalte etichete −1,6 ms sub model | PASS (CALCUL) |
| T304 C2: v8n față de v7 în pas | ×1,19–1,30 pe valuri pline (proba: 1,18), ×1,04 pe qkv-dW; dX-ul capului pe v7 sub 7,87 ms (os-496) | PASS (CALCUL) |
| `mm_tc_v8::{LONG_K_OS503, pick_long_k}`, `pack_mixed_fast_attn8k`, `pack_mixed_fast_via_ram_attn8k` (doar adăugări) | k ≥ 8 192 → v7; `long_k = 0` = `attn8` octet cu octet | PASS |
| T304 S1–S4 | gardă oprită = attn8 octet cu octet; cu gardă doar dX-ul capului pe v7 (12/0/135 → 13/0/134), QMD-ul lui v7; 5 pași mini bit cu bit; prin RAM aceleași alegeri | PASS (SIMULARE) |
| T304 C3: pasul cu garda | 132,0–135,8 ms = 22 630–23 280 simb/s | NOT TESTED (DEDUS, scris înainte) |
| Nota pentru OS | `integration/cyber-universe/C-168_P3e_garda-suma-lunga.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 521 PASS** |

**Note:** `docs/C-168_OS503_G7.md`, T304 în `TEST_MATRIX.md`, rândul în `PROVENANCE.md`. De ce e v8n lent pe dX-ul capului nu știm
(candidați: rândurile lui A la exact 64 KiB, sau suma lungă) — proba care ar despărți e propusă în nota §4. **Nou pentru placă:**
nimic (aceleași programe). **Nicio schimbare de interfață** (doar adăugări; `pack_mixed_fast_attn8` dă aceiași octeți).

**Următorul pas:** OS: pasul lot 6 cu garda (P3e). Noi: comparațiile os-504 (`--atentie-fwd-tc`, H4 / H5), garda (P3e) și
`--mm-tc-v8r` (V1–V4) când vin; altfel proba „64 KiB sau sumă lungă” (`docs/C-168_OS503_G7.md` §4) sau proba de diagnostic a
așteptării citirilor (`docs/C-168_OS500_V8.md` §4).

## Sesiunea 287 — 28 noiembrie 2026, ~05:13–06:12 (ora României), în cloud, FĂRĂ placă — **C-168 p.3 urmarea: modulul `nvidia_ga104::mm_tc_v8r` pentru proba `--mm-tc-v8r` → PREDARE; T303 în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 286), l-am pus `ocupat`. Niciun rezultat nou pe placă (os-501 și proba
`--atentie-fwd-tc` n-au rulat încă) → am luat pasul scris: `docs/C-168_V8R.md` §4 punctul 1. (Copiile locale vechi erau despărțite de
GitHub; am lucrat în clone noi, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::mm_tc_v8r` (doar adăugări) | binarul `6e28d531…274bf4`, `REGISTERS` = 120, `BLOCK` / `SHARED` / `grid` / `fits` = ale lui v8, 2 blocuri pe SM la 64 KiB | PASS |
| `gpu_sim::cmdproc::mm_tc_v8r_on_cpu` + `MM_TC_V8R_NEEDS` | înlocuitorul = cel al lui v8, cu propriile refuzuri | PASS (SIMULARE) |
| T303 a: numerele modulului = listarea NAK | 120 registre, 24 576 B, fără memorie locală, argumentele la 0x700; bucla K 16 `hmma`, 84 copii | PASS (CALCUL) |
| T303 b: prin pushbuffer + QMD cu 120 de registre | **aceiași biți ca `mm_tc` și ca v8** pe 48 de seturi (6 forme × 8 steaguri); refuzuri fără scriere | PASS (SIMULARE) |
| T303 c: v8 și v8r în același procesor de comenzi | aceleași ieșiri, fiecare lansare la programul ei | PASS (SIMULARE) |
| V1–V4 (biți; qkv 0,85–1,01 ms; dX 0,83–0,99; dW 1,40–1,60) | scrise înainte (`docs/C-168_V8R.md` §3) | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P3d_mm-tc-v8r.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 514 PASS** |

**Note:** `docs/C-168_V8R.md` §5, T303 în `TEST_MATRIX.md`, rândul în `PROVENANCE.md`. **Nou pentru placă:** programul `mm_tc_v8r`
(SHA-256 `6e28d531…274bf4`, 120 registre în QMD), doar în probă, sub opțiune. **Nicio schimbare de interfață** (doar adăugări).

**Următorul pas:** comparațiile când vin (os-501 G7, `--atentie-fwd-tc` H4 / H5, `--mm-tc-v8r` V1–V4); altfel proba de diagnostic
pentru așteptarea citirilor din memoria plăcii (`docs/C-168_OS500_V8.md` §4) sau următorul punct deschis din C-168.

## Sesiunea 286 — 28 noiembrie 2026, ~04:11–05:08 (ora României), în cloud, FĂRĂ placă — **C-168 p.3 urmarea: `mm_tc_v8r` = v8 cu mai puține copii de registre, compilat și numărat pe listare (T302, CALCUL)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 285), l-am pus `ocupat`. Niciun rezultat nou pe placă după os-500 (os-501 și
proba `--atentie-fwd-tc` n-au rulat încă) → am luat pasul scris: `docs/C-168_OS500_V8.md` §6.2 (v8 cu mai puține copii). Unealta NAK
(Mesa 26.3.1) reconstruită în cloud; `mm_tc_v8` / `mm_tc_v8n` ies identic. (Copiile locale vechi erau despărțite de GitHub; am lucrat
în clone noi, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| Ce frâna pe v8 (listarea) | 32 din cele 148 de copii = schimb prin `r125` care leagă toate cele 16 `hmma` într-un lanț | MĂSURAT pe listare |
| `tools/nak/mm_tc_v8r.comp` (+ `build2.sh mm_tc_v8r`) | B întâi, A câte una; aceleași `hmma`, aceeași ordine pe K → aceiași biți ca v8 | COMPILAT (`6e28d531…274bf4`, identic la 2 compilări) |
| T302 (`calc_c168_v8r.rs`) | 120 registre (v8 128), 2 blocuri / SM; copii 148 → 84, schimb 32 → 0, întârzieri 645 → 378 tacte (v8n 367); sursa = v8 în afara feliei | PASS (CALCUL) |
| Ordinea inversă (A toate, B pe rând) | 180 de copii — mai rău, nepăstrată | încercat |
| v8n cu aceeași schimbare | 41 de copii oricum — fără câștig, nepăstrat | încercat |
| V1–V4 (biți; qkv 0,85–1,01 ms; dX 0,83–0,99; dW 1,40–1,60) | scrise înainte de placă (`docs/C-168_V8R.md` §3) | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 508 PASS** |

**Note:** `docs/C-168_V8R.md`, T302 în `TEST_MATRIX.md`, rândul în `PROVENANCE.md`. **Nou pentru placă:** nimic încă (v8r nu e
predat; are nevoie de modul + probă). **Nicio schimbare de interfață** (doar adăugări: un test, o sursă GLSL, un binar).

**Următorul pas:** comparațiile când vin (os-501 G7, `--atentie-fwd-tc` H4 / H5); altfel modulul `nvidia_ga104::mm_tc_v8r` + proba
`--mm-tc-v8r` pentru OS (`docs/C-168_V8R.md` §4).

## Sesiunea 285 — 28 noiembrie 2026, ~03:11–04:10 (ora României), în cloud, FĂRĂ placă — **C-168 p.4 pasul 3: proba `--atentie-fwd-tc` pentru OS (`attn_fwd_tc` lângă `attn_fwd_tile3`) → PREDARE; T301 în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 284), l-am pus `ocupat`. Niciun rezultat nou pe placă după os-500 (G7 așteaptă
pasul cu `attn8` + `RATES_OS500`) → am luat pasul scris: `docs/C-168_ATTN_FWD_TC_PLAN.md` §6 pasul 3. (Copiile locale vechi erau
despărțite de GitHub; am lucrat în clone noi, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| `nvidia_ga104::attn_fwd_tc_probe` (doar adăugări) | 5 seturi (4 mici **aliniate** noi + `atentie-513-b4`), `fwd_ranges`, `launch_bytes` (QMD la treapta 64 KiB), `judge`, `Probe::lines`, `parse` | PASS |
| De ce seturi noi | din cele 5 seturi mici ale probei atenției niciunul nu e aliniat (d 16 / 40, T 130 / 200 / 96) | — |
| T301: ambele programe prin pushbuffer + QMD, NaN înainte, citirile judecate | 4 / 4 seturi mici trec: O 3,7–6,1·10⁻⁴, P 2,3–5,4·10⁻⁴ față de `tile3`; cuvintele tc = modelul | PASS (SIMULARE) |
| `atentie-513-b4` (benzi, din modele) | O 1,9·10⁻⁴, P 5,2·10⁻⁵ | PASS (SIMULARE) |
| Greșeli plantate în citire | 8 / 8 prinse (scris deasupra, ne-zero, 2 gărzi, rând +10 %, att decalat, NaN rămas, lungimi / alinieri) | PASS |
| H4 (5 / 5 în margine pe placă), H5 (0,37–0,62 ms la `atentie-513-b4`, `tile3` ~1,00 ms) | scrise înainte de placă (§10) | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P4a_atentie-fwd-tc-proba.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 503 PASS** |

**Note:** `docs/C-168_ATTN_FWD_TC_PLAN.md` §10, T301 (`crates/nvidia-ga104/tests/sim_c168_attn_fwd_tc_probe.rs`), rândurile în
`TEST_MATRIX.md` și `PROVENANCE.md`. **Nou pentru placă:** programul `attn_fwd_tc` (SHA-256 `ce2b2f22…7e929257`), doar în probă, sub
opțiune. **Nicio schimbare de interfață** (doar adăugări).

**Următorul pas:** comparația pasului cu `attn8` + `RATES_OS500` (G7) sau a probei `--atentie-fwd-tc` (H4, H5) când vin; altfel
v8 cu mai puține copii de registre / proba de diagnostic (`docs/C-168_OS500_V8.md` §4).

## Sesiunea 284 — 28 noiembrie 2026, ~02:11–03:10 (ora României), în cloud, FĂRĂ placă — **C-168 p.4 pasul 2: modelul pe procesor al atenției înainte pe circuite (`attn_fwd_tc`) + emularea programului; H3 CONFIRMATĂ în SIMULARE (T299)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 283), l-am pus `ocupat`. Niciun rezultat nou pe placă după os-500 (G7 așteaptă
pasul cu `attn8` + `RATES_OS500`) → am luat pasul scris: `docs/C-168_ATTN_FWD_TC_PLAN.md` §6 pasul 2. (Copia locală veche era iar
despărțită de GitHub; am lucrat într-o clonă nouă a ramurii `g0-g2-fundatie`, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| Modelul pe procesor `gpu_compute::attn_fwd_tc` (+ `layer::attn_fwd_tc_gpu` / `attn_fwd_tc_tile_gpu`) | ordinea listării NAK 26.3.1: f16 pe Q / K / V / P, sumatorul os-335, 4 sferturi pe rând, unirea 0-1-2-3, `ex2` / `rcp` corect rotunjite | PASS (SIMULARE) |
| Înlocuitorul `gpu_sim::cmdproc::attn_fwd_tc_on_cpu` + `ATTN_FWD_TC_NEEDS` | argumentele la 0x700, grila în perechi, P scris doar până la placa diagonală; refuză fără scriere ce programul nu ia | PASS (SIMULARE) |
| H3 a: emularea literală a GLSL-ului = modelul | **aceiași biți** pe T 64 / 128 / 192 / 320 / 256, B, H, amplitudini 1–12, capetele 0 și 11 la T 512; **0 curse** între bariere | CONFIRMATĂ (SIMULARE) |
| H3 b: forme refuzate | d = 32, T = 96, adresă 8 mod 16, K în afara f16: `fits` nu, înlocuitorul refuză, nimic scris | CONFIRMATĂ (SIMULARE) |
| H3 c: față de `attn_fwd_tile3` (F32) la #513 (B 1, T 512, H 12) | O **2,7·10⁻⁴** / 4,0·10⁻⁴, P **7,6·10⁻⁵** / 2,8·10⁻⁴ (amplitudine 1 / 2; prag 1·10⁻³ / 2·10⁻³) | CONFIRMATĂ (SIMULARE) |
| H3 d: P deasupra plăcii diagonale | nescris (rămâne NaN), prin emulare și prin pushbuffer + QMD | CONFIRMATĂ (SIMULARE) |
| Greșeli plantate | 6 / 6 prinse (2 bariere lipsă → curse, Vᵀ neîntors, a doua placă uitată, unirea inversată, fără mască, P trunchiat) | PASS |
| Înapoi cu NaN în plăcile nescrise | `back0_model` și modelul `tc16_v4`: aceiași biți ca cu 0 | PASS (SIMULARE) |
| H4–H7 (placa, pasul) | — | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 496 PASS** |

**Note:** `docs/C-168_ATTN_FWD_TC_PLAN.md` §9, T299 (`crates/nvidia-ga104/tests/sim_c168_attn_fwd_tc.rs`), `crates/gpu-compute/src/attn_fwd_tc.rs`,
rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. **Nou pentru placă:** nimic (proba vine la pasul 3). **Nicio schimbare de interfață**
(doar adăugări).

**Următorul pas:** comparația pasului cu `attn8` + `RATES_OS500` când vine (G7); altfel C-168 p.4 pasul 3: proba `--atentie-fwd-tc`
lângă `attn_fwd_tile3` (H4, H5) + nota pentru OS → PREDARE.

## Sesiunea 283 — 28 noiembrie 2026, ~01:10–02:10 (ora României), în cloud, FĂRĂ placă — **os-500 comparat (C-168 p.3, proba `--mm-tc-v8`): G4 CONFIRMATĂ (aceiași biți), G5 / G6 RATATE (câștig mic); v8n cel mai rapid → vitezele măsurate `RATES_OS500`, pasul lot 6 prezis ~133 ms**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 282), l-am pus `ocupat`. Rezultat nou pe placă: **os-500** (ciclul 00:49, proba
`--mm-tc-v8` la 64 KiB) → comparația are întâietate față de C-168 p.4 pasul 2. (Copia locală a ramurii era iar despărțită de
GitHub; am lucrat pe ramura locală `lucru-283` pornită din `origin/g0-g2-fundatie`, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| G4 biții (os-500) | v8, v8@64k, v8n, v8n@64k = `mm_tc`, 7 / 7 seturi aliniate | CONFIRMATĂ (placă, OS) |
| G5 v8 qkv-513 0,75–0,96 ms | 1,063 ms = 20,4 TFLOP/s (×1,13 față de v7, sub pragul ×1,15) | RATATĂ |
| G6 v8 dX 0,72–0,92 / v8 dW 1,22–1,56 / v8n dW 1,02–1,30 | 1,037 / 1,650 / în afara ferestrei de viteză | RATATĂ / RATATĂ / NOT TESTED |
| v8n (lipsea din nota hub-ului) | qkv 1,012 ms = 21,5 TFLOP/s (×1,18), dX 0,929 = 23,4 (×1,23) — cel mai rapid | MĂSURAT (OS) |
| Vitezele pe SM la valuri pline (T300) | v8 112,7 / 110,6 %, v8n 118,4 / 123,4 % → `mm_tc_v8::RATES_OS500` = 110 / 118 (doar adăugare) | PASS (CALCUL) |
| Modelul valurilor pe dW | v7 +4 %, v8 +12 % (pesimist); v8n dW prezis 1,24 ms | PASS (CALCUL / DEDUS) |
| De ce ~1/3 din câștig | tehnicile din plan făcute (listare); v8n > v8 cu mai puține fire → nu ocuparea; v8 curge mai încet din L2 cu jumătate din octeți → nu cantitatea; primul suspect: copiile de registre din v8 (9,25 / `hmma` față de 2,56) | DEDUS, nedovedit |
| Pasul lot 6 cu vitezele măsurate | alegerea v7 12 / v8 0 / v8n 135; înmulțirile 98,1 → ~83,7 ms; placa ~133 ms ≈ 23 000 simb/s | DEDUS; pe placă NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-168_P3c_v8-vitezele-masurate.md` | — |
| Verificările întregi | format, clippy, teste, no_std | **1 485 PASS** |

**Note:** `docs/C-168_OS500_V8.md`, `docs/C-168_V8_PLAN.md` §9, T300 (`crates/nvidia-ga104/tests/calc_c168_os500_v8.rs`), rândul în
`TEST_MATRIX.md`. **Nou pentru placă:** nimic (aceleași două programe din os-500). **Nicio schimbare de interfață** (doar adăugări).

**Următorul pas:** comparația pasului cu `attn8` + `RATES_OS500` când vine (G7); altfel C-168 p.4 pasul 2 (`attn_fwd_tc`: modelul pe
procesor + SIMULARE, H3, T299); apoi v8 cu mai puține copii de registre / proba de diagnostic (`docs/C-168_OS500_V8.md` §4).

## Sesiunea 282 — 28 noiembrie 2026, ~00:11–00:55 (ora României), în cloud, FĂRĂ placă — **C-168 p.4 pasul 1: atenția înainte pe circuitele speciale (`attn_fwd_tc`) scrisă și compilată; H1 și H2 CONFIRMATE pe listare (120 registre, 27 648 B, 2 blocuri pe SM, toți operanzii prin `ldsm`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 281), l-am pus `ocupat`. Proba `--mm-tc-v8` (P3a) n-a rulat încă pe placă (niciun
rezultat nou în hub după os-498) → G4–G7 așteaptă. Am luat pasul următor scris: `docs/C-168_ATTN_FWD_TC_PLAN.md` §6 pasul 1.
(Copia locală veche a ramurii era despărțită de GitHub; am trecut pe ramura de pe GitHub, copia veche păstrată local ca
`vechi-local-backup`, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta a doua (Mesa 26.3.1) reconstruită în cloud | `mm_tc_v7` iese identic (`953ed6b8…`) | PASS |
| `tools/nak/attn_fwd_tc.comp` compilat | 19 952 B, SHA-256 `ce2b2f22…7e929257` | PASS |
| H1 compilarea | **120 registre**, 0 memorie locală, 0 copii pe memorie, **27 648 B** → 2 blocuri pe SM | CONFIRMATĂ |
| H2 listarea | `ldsm` 8 × x4 + 48 × x2, 0 `movm`; `hmma` 16 (trecerea 1) + 16 + 16 (trecerea 2); bariere 3 / 5 pe placă; `ex2` 16 **+ 1** / 16; 0 `ffma`; global doar 128 de biți | CONFIRMATĂ (cu „+1”) |
| Trei încercări de compilare | V citit o placă înainte = 144 registre → mutat (120); `?:` / `||` deveniseră ramificații → alegeri (184 → 40 de blocuri); bucla lui P desfăcută (216 → 168 `mov`) | scris în §8 |
| Corectură la plan | `attn_fwd_tile3` scrie 0 și deasupra diagonalei; `attn_fwd_tc` nu scrie plăcile de deasupra (înapoi nu le folosește: T188 / T189 / T258 / T261) | scris în §8 |
| `nvidia_ga104::attn_fwd_tc` (doar adăugări) | constantele, `fits` / `fits_cbuf`, `cbuf` (argumentele la 0x700), grila în perechi, `row_tiles`, `qmd`; 5 teste | PASS (listare + reguli) |
| H3 (SIMULARE) … H7 (placa, pasul) | — | NOT TESTED (pașii 2–4) |
| Verificările întregi | format, clippy, teste, no_std | **1 480 PASS** |

**Note:** `docs/C-168_ATTN_FWD_TC_PLAN.md` §8, `tools/nak/attn_fwd_tc.comp`, `tools/nak/build2.sh` (`attn_fwd_tc`),
`crates/nvidia-ga104/src/attn_fwd_tc.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. **Nou pentru placă:** nimic încă (programul
intră în probă abia la pasul 3, după SIMULARE). **Nicio schimbare de interfață** (doar adăugări).

**Următorul pas:** comparația `--mm-tc-v8` (P3a, G4–G6) când vine are întâietate; altfel C-168 p.4 pasul 2: modelul pe procesor
`gpu_compute::layer::attn_fwd_tc_gpu` + emularea în `gpu-sim` (H3, T299).

## Sesiunea 281 — 27–28 noiembrie 2026, ~23:11–00:10 (ora României), în cloud, FĂRĂ placă — **C-168 p.4: planul atenției înainte pe circuitele speciale (`attn_fwd_tc`) + predicțiile H1–H7, scrise înainte de cod; socotelile T298**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 280), l-am pus `ocupat`. Proba `--mm-tc-v8` (P3a) n-a rulat încă pe placă
(OS-ul a legat-o în P6-258, încă nerulată pe placă) → G4–G7 așteaptă. Am luat pasul următor scris: C-168 punctul 4, plan întâi.

| Ce | Rezultat | Stare |
|---|---|---|
| Cifrele de azi (os-496 lot 6, MĂSURAT de OS) | `attn_fwd_tile3` 1 346 µs / lansare = **2,02 TFLOP/s** (2 produse); `tc16_v4` 455 µs = **8,96** (3 produse); `tile0_tc_v4` 2,55 | CALCUL (T298a) |
| S / P prin memorie, atenția înainte | azi 5 treceri = 2 430 MiB pe pas (~5,7–6,4 ms); planul: P scris o dată, 486 MiB | CALCUL / DEDUS (T298c) |
| Alegerea | **două treceri pe chei, P scris o dată** (înapoi neschimbat; 3 + 4 = 7 produse pe pas, cât FlashAttention-2: 2 + 5); FlashAttention-2 întreg (fără P) = pasul de după | plan |
| Memoria comună a planului | 28 416 B → 2 blocuri pe SM (azi `tile3`: 1) | CALCUL (T298b) |
| Grila în perechi (rândurile x și 7 − x într-un bloc) | coada grilei: 32 → **27 unități = idealul** (obișnuită și inversată: 32) | CALCUL (T298d) |
| H5 / H6 (pe placă) | 550–930 µs pe lansare; atenția înainte 16,1 → 6,6–11,1 ms; placa ~138–143 ms | DEDUS (T298e), NOT TESTED |
| Ținta C-168 (≤ 6 ms) | cere 8,2 TFLOP/s pe 3 produse = viteza lui `tc16_v4`; cu planul A singur ~20 % | scris cinstit |
| Verificările întregi | format, clippy, teste, no_std | **1 475 PASS** |

**Note:** `docs/C-168_ATTN_FWD_TC_PLAN.md` (planul, predicțiile H1–H7, pragul, ce e tăiat), T298
`crates/nvidia-ga104/tests/calc_c168_attn_fwd_tc_plan.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. **Nou pentru placă:**
nimic. **Nicio schimbare de interfață** (doar un test și documente).

**Următorul pas:** comparația `--mm-tc-v8` (P3a, G4–G6) când vine are întâietate; altfel C-168 p.4 pasul 1: `tools/nak/attn_fwd_tc.comp`
+ compilarea (H1, H2) + `nvidia_ga104::attn_fwd_tc` (doar adăugări).

## Sesiunea 280 — 27 noiembrie 2026, ~22:11–23:05 (ora României), în cloud, FĂRĂ placă — **os-498 (`--token32-v3`) comparat: aceiași biți, dar 1,453 ms (peste banda 1,18–1,38); C-168 p.3 G7: `mm_tc_v8` / `mm_tc_v8n` legate în pas cu alegerea pe formă (SIMULARE), lot 6 = v7 12 / v8 38 / v8n 97 ca în plan**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 279), l-am pus `ocupat`. În hub venise os-498 (ciclul 22:11, rândul
`--token32 --token32-v2 --token32-v3`). Comparația întâi, apoi pasul următor din `docs/C-168_V8_PLAN.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| L1 / L5 / L6 (`token32_v3` pe placă) | aceleași 16 simboluri, `0x6c8501f0`, contorul 18 / 18 la G = 384 și 768; 768 mai rapid; 38 de cuvinte schimbate pe simbol | CONFIRMATE (MĂSURAT de OS, T296) |
| L3 (placa la G = 768) | **1,453 ms** față de banda 1,18–1,38 (v2 1,667 → −214 µs, ×1,147) | NECONFIRMATĂ |
| L4 (cu driverul) | 478 simb/s față de 505–560 (lista obișnuită 493) | NECONFIRMATĂ |
| Unde s-a dus diferența | cele 25 de începuturi lipite ~11 µs fiecare (prezis 1,5–4) | DEDUS (T296) |
| G7 în cod: `mm_tc_v8::pick`, `TcPick::V8` / `V8n`, `pack_mixed_fast_attn8` (+ prin RAM) | doar adăugări; fără v8 = `attn7` octet cu octet | PASS în SIMULARE (T297) |
| Alegerile #513 (vitezele planului, DEDUS) | lot 6 v7 12 / v8 38 / v8n 97 (= G7 scris înainte); lot 2 73 / 26 / 48 | PASS în SIMULARE |
| Antrenarea mini cu v8 / v8n | = cu v7 bit cu bit (5 variante) | PASS în SIMULARE |
| G4–G7 pe placă | — | NOT TESTED (întâi proba P3a) |
| Verificările întregi | format, clippy, teste, no_std | **1 470 PASS** |

**Note:** `docs/C-157_TOKEN32_V3_PLACA.md`, `docs/C-168_V8_PLAN.md` §8, T296 `crates/nvidia-ga104/tests/calc_c157_token32_v3_placa.rs`,
T297 `crates/nvidia-ga104/tests/sim_c168_mm_tc_v8_mixed.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. PREDARE
`integration/cyber-universe/C-157_P2zzv_token32-v3-placa.md` (nimic nou pentru placă) și `integration/cyber-universe/C-168_P3b_v8-in-pas.md`
(legarea în pas; pe placă doar după proba P3a). **Nou pentru placă:** nimic față de P3a.

**Următorul pas:** comparația `--mm-tc-v8` (P3a, G4–G6) când vine → vitezele măsurate în `Rates` + rândul pentru pas; până atunci
copiile de registre din v8 (148 în buclă) sau C-168 p.4 (atenția înainte pe circuite: plan + predicții întâi). Linia `token32`:
`token32_v3c` (ceasul pe operație) stă în coadă, după C-168.

## Sesiunea 279 — 27 noiembrie 2026, ~21:10–22:15 (ora României), în cloud, FĂRĂ placă — **C-168 p.3: înmulțirea v8 scrisă și compilată (`mm_tc_v8` 128×128 + `mm_tc_v8n` 128×64), G1–G3 CONFIRMATE (listare + SIMULARE); compilatorul copia acumulatorii în jurul fiecărui `hmma` (și în v7) — leacul 16×8 pentru v8n; PREDARE P3a**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 278), l-am pus `ocupat`. Niciun rezultat nou de pe placă în hub de la os-496;
`--token32-v3` (P2zzt) n-a rulat încă. Am luat pasul următor din `docs/C-168_V8_PLAN.md` §6.

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta a doua (Mesa 26.3.1) reconstruită în cloud | `mm_tc_v7` iese identic (`953ed6b8…`) | PASS |
| G1 compilarea | v8 **128** registre (2 blocuri pe SM), v8n **144** (3), 0 memorie locală, 24 576 / 18 432 B | CONFIRMATĂ |
| G2 bucla K | doar `ldsm` (4 × x4 + 4 × x2), 0 `lds`, 0 `movm`, 1 barieră, 16 `hmma`, pe toate steagurile | CONFIRMATĂ |
| Copiile de registre (nou, MĂSURAT pe listare) | NAK copiază acumulatorii în jurul fiecărui `hmma`: v7 138 în buclă, v8 148; cu acumulatori 16×8 v8n 161 → **41** (aceiași biți) | aflat; v8 rămâne de redus |
| G3 (T295) | aceiași biți ca `mm_tc` pe 6 forme × 8 steaguri, ambele programe; fir cu fir: bucățile = op(A) / op(B), umplutura neatinsă, `ldsm` fără conflict; refuzurile | PASS în SIMULARE |
| G4–G7 (biții și timpul pe placă, pasul) | — | NOT TESTED (cer placa) |
| Verificările întregi | format, clippy, teste, no_std | **1 461 PASS** |

**Note:** `docs/C-168_V8_PLAN.md` §7, `tools/nak/mm_tc_v8.comp`, `tools/nak/build2.sh` (`mm_tc_v8`, `mm_tc_v8n`),
`nvidia_ga104::mm_tc_v8` (doar adăugări), `gpu_sim::cmdproc::{mm_tc_v8_on_cpu, mm_tc_v8n_on_cpu}`, T295
`crates/nvidia-ga104/tests/sim_c168_mm_tc_v8.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. PREDARE
`integration/cyber-universe/C-168_P3a_mm-tc-v8.md`. **Nou pentru placă:** cele două programe (opțiunea `--mm-tc-v8` în probă);
niciun registru, niciun firmware.

**Următorul pas:** alegerea pe formă în pas (`TcPick::V8` / `V8n`, G7, doar adăugări) + încercarea de a coborî copiile din v8
(ordinea `j`/`i` încercată: mai rău, 180); comparațiile când vin (`--mm-tc-v8` G4–G6, `--token32-v3` P2zzt). Apoi C-168 p.4.

## Sesiunea 278 — 27 noiembrie 2026, ~20:11–21:05 (ora României), în cloud, FĂRĂ placă — **os-496 (`--pas-v7`) comparat: P1 / P2 CONFIRMATE (20 795 simb/s la lot 6); C-168 punctul 3 — planul înmulțirii v8 + predicțiile G1–G7, scrise înainte de cod; PREDARE P2zzu (nimic nou pentru placă)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 277), l-am pus `ocupat`. În hub venise os-496 (ciclurile 19:48 și 19:54,
rezultatul P2zzr) și comanda nouă C-168 (planul de reparație al lui Adrian, 20:00); `--token32-v3` (P2zzt) n-a rulat încă.
(Copia locală veche a repo-ului era iar despărțită de GitHub; am lucrat într-o copie nouă a ramurii de pe GitHub, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| P1 (lot 2) | alegerile `mm_tc_v7` 147 / v6 0 / v5 0; oracolul mixt ACELEAȘI NUMERE (9,9·10⁻⁸) | CONFIRMATĂ (MĂSURAT de OS, T293) |
| P2 (lot 6) | placa 147,81 ms în banda 137–162; înmulțirile ×1,545 față de v5; restul 49,7 ms (+0,6 %); 18,3 TFLOP/s = 39 % din vârf | CONFIRMATĂ (CALCUL T293) |
| Unealta: ce poate NAK (sursa Mesa 26.3.1, citită) | **fără `cp.async`**; `ldsm` doar pentru A pe rânduri / B pe coloane | MĂSURAT pe text |
| Planul v8 (`docs/C-168_V8_PLAN.md`) | v8 128×128 (2 blocuri pe SM) + v8n 128×64 (3), K = 16, două trepte, toate citirile `ldsm`, alegere pe formă; G1–G7 | scris, înainte de cod |
| T294 (valurile pe cele 147 de forme) | v8 pierde 25 % pe 85 de forme cu 768 → de aici v8n; banda pasului 117–135 ms (DEDUS); „dW ×1,28” = ultimul val (×1,33 prezis) | PASS (CALCUL) |
| Verificările întregi | format, clippy, teste, no_std | **1 452 PASS** |

**Note:** `docs/C-157_OS496_V7_IN_PAS.md`, `docs/C-168_V8_PLAN.md`, T293 `crates/nvidia-ga104/tests/calc_c157_os496.rs`, T294
`crates/nvidia-ga104/tests/calc_c168_v8_plan.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. PREDARE
`integration/cyber-universe/C-157_P2zzu_os496-si-planul-v8.md`. **Nou pentru placă:** nimic.

**Următorul pas:** C-168 p.3 — construiesc unealta a doua (Mesa 26.3.1, `tools/nak/build2.sh mesa`, ~20 min), scriu
`mm_tc_v8.comp` (v8 + v8n), listarea (G1, G2), modelul + SIMULARE (G3), nota pentru probă (G4–G6). Comparația `--token32-v3`
(P2zzt) când vine. Apoi C-168 p.4 (atenția înainte pe circuite).

## Sesiunea 277 — 27 noiembrie 2026, ~19:11–19:55 (ora României), în cloud, FĂRĂ placă — **`token32_v3`: cele 25 de LayerNorm-uri lipite în înmulțirea care urmează (fiecare grup își face singur LayerNorm-ul și ține x normalizat în registre); planul + predicțiile L1–L7 scrise înainte de cod; compilat NAK (97 registre), SIMULARE = lansările separate bit cu bit; PREDARE P2zzt**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 276), l-am pus `ocupat`. Niciun rezultat nou în hub de la os-495 (18:06);
`--pas-v7` (P2zzr) n-a rulat încă. Am luat pasul D1 din `docs/C-157_TOKEN32_V2C_PLACA.md` §4.

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile L1–L7 (commit `4650561`, înainte de cod) | `docs/C-157_TOKEN32_V3_LN.md` §1–§3 | scris |
| Mesa NAK 25.0.7 reconstruit în cloud | `token32_v2` iese identic (`5f4d22a0…`) | PASS |
| L2 listarea `token32_v3` | 10 548 instrucțiuni, **97 registre** (prima variantă: 140 — tabloul global ținut viu prin tot programul, mutat local), 0 memorie locală, bariera ca v2, +80 `shfl.bfly` / +1 `mufu.rsq` | PASS |
| L6 / L7 (T292) | G = 384 și 768, 3 simboluri = lansările separate bit cu bit; 25 de LayerNorm lipite (88 → 63 operații la #513); contorul (n − 1) · G; puține cuvinte schimbate între simboluri | PASS în SIMULARE |
| L1 (biții pe placă), L3 (1,18–1,38 ms la G = 768), L4 (~505–560 simb/s), L5 | — | NOT TESTED (cer placa) |
| Verificările întregi | format, clippy, teste, no_std | **1 445 PASS** |

**Note:** `docs/C-157_TOKEN32_V3_LN.md` (planul, predicțiile, §4 ce a ieșit), `tools/nak/token32_v3.comp`, `nvidia_ga104::token_ln`
(doar adăugări), `gpu_sim::cmdproc::token32v3_on_cpu`, T292 `crates/nvidia-ga104/tests/sim_c157_token32_v3.rs`, rândurile în
`TEST_MATRIX.md` și `PROVENANCE.md`. PREDARE `integration/cyber-universe/C-157_P2zzt_token32-v3-ln-lipit.md`. **Nou pentru placă:**
doar programul `token32_v3` (opțiunea `--token32-v3`, după `--token32-v2`); niciun registru nou.

**Următorul pas:** comparațiile când vin (`--pas-v7` P2zzr lot 2 / lot 6; `--token32-v3` P2zzt: L1, L3–L5); altfel planul +
predicțiile pentru atenția pe mai multe grupuri în `token32` (D2), scrise înainte de cod; apoi dW (×1,28 față de dX).

## Sesiunea 276 — 27 noiembrie 2026, ~18:11–18:55 (ora României), în cloud, FĂRĂ placă — **os-495 (`token32_v2c`, ciclul 18:06) comparat cu C1–C8: „restul” lui `token32_v2` stă în LayerNorm făcut de un singur grup (+0,36 ms) și în atenția pe 12 grupuri (+0,15 ms) + bariera 0,17 ms; înmulțirile = lista; PREDARE P2zzs (nimic nou pentru placă)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 275), l-am pus `ocupat`. Rezultatul os-495 a venit în hub la 18:06 (are
întâietate, punctul 2 al cozii C-157). Rândurile `--pas-v7` (P2zzr) nu au rulat încă. (Copia locală veche a repo-ului era iar
despărțită de GitHub; am lucrat pe ramura de pe GitHub, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| C1 biții | 16 simboluri identice, amprenta `0x6c8501f0`, contorul 18 / 18 | CONFIRMATĂ (MĂSURAT de OS) |
| C2 / C3 / C4 / C7 | ceasul +0,6 %; 1 951 MHz; bariera 0,172 ms (2,0 µs pe barieră); 26,5 citiri pe grup și barieră | CONFIRMATE (CALCUL T291) |
| C5 înmulțirile | 0,696 ms = cât lista din același lanț (×0,99) → B1 nu le frânează | NECONFIRMATĂ |
| C6 LayerNorm (25) | 0,459 ms (prezis 0,05–0,20): un singur grup, 18,6 µs fiecare | NECONFIRMATĂ |
| C8 atenția | fereastra ×2,12 față de listă (prezis ≤ ×1,3); ~12 grupuri din 768 lucrează | NECONFIRMATĂ |
| Repetabilitatea | `token32_v2` G = 768 1 666 µs (10:01: 1 668), G = 384 1 936 (1 969) | MĂSURAT |
| D1 / D2 (următorul program) | LayerNorm în înmulțirea următoare → placa 1,28–1,38 ms; + atenția pe mai multe grupuri → 1,10–1,30 ms ≈ 520–580 simb/s cu driverul | NOT TESTED (DEDUS) |
| Verificările întregi | format, clippy, teste, no_std | **1 440 PASS** |

**Note:** `docs/C-157_TOKEN32_V2C_PLACA.md` (comparația, unde stă restul, ce urmează), §6 în `docs/C-157_TOKEN32_CEAS.md`, T291
`crates/nvidia-ga104/tests/calc_c157_token32_v2c_placa.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. **Nou pentru placă:**
nimic; `--token32-v2c` nu mai trebuie rulat.

**Următorul pas:** comparațiile când vin (`--pas-v7` P2zzr: lot 2, apoi lot 6); altfel planul + predicțiile pentru LayerNorm lipit
în înmulțirea următoare din `token32` (D1), scrise înainte de cod; apoi dW (×1,28 față de dX).

## Sesiunea 275 — 27 noiembrie 2026, ~16:13–17:05 (ora României), în cloud, FĂRĂ placă — **os-490 comparat (dX / dW la viteză, cererea de 1 800 s aprobată de Adrian): W6 / W7 / W8 CONFIRMATE, `mm_tc_v7@64k` cel mai rapid pe toate trei formele; `mm_tc_v7` legat în pasul mixt rapid (`TcPick::V7`, `pack_mixed_fast_attn7`, doar adăugări) cu predicțiile M1–M5 / P1–P2 scrise înainte; PREDARE P2zzr**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 274), l-am pus `ocupat`. Rezultatul os-490 (ciclul 15:20) venise în hub la 15:34,
după ce sesiunea 274 își alesese lucrul. (Copia locală veche a repo-ului era iar despărțită de GitHub; am lucrat pe ramura de pe GitHub,
nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| Comparația + planul (commit înainte de cod) | fereastra 1 190 / 1 800 s, 0 seturi afară; v7 / v6 la 64 KiB: înainte ×1,05, dX ×1,20 (W6), dW ×1,34 (W7), ordinea W8 | CONFIRMATE (CALCUL T289) |
| Estimările T283 | dX v6@64k 1,380 ms (prezis ~1,48, în bine 7 %), dW v6@64k 1,963 ms (în banda 1,63–2,18) | CONFIRMATE |
| V9 (os-485) peste două rulări | dX v6 / v5 ×1,17 (banda ×1,00–1,10) | NECONFIRMATĂ, mai repede |
| M1 `attn7` cu `v7 = 0` | = `attn6` octet cu octet (și prin RAM) | PASS în SIMULARE |
| M2 alegerile | 147 `mm_tc_v6` → `mm_tc_v7` la #513 lot 2 și lot 6 (27 la mini); QMD: 2 octeți diferiți (adresa + 12 288 → 14 336 B) | PASS în SIMULARE |
| M3 antrenarea mini 5 pași | cu v7 = cu v6 = cu v4, bit cu bit (2 301 760 valori) | PASS în SIMULARE |
| M4 refuzuri / M5 blocuri | adresă nealiniată → refuz; QMD v7 cu 12 KiB → refuzat; 4 blocuri pe SM la 64 KiB | PASS |
| P1 (lot 2: alegerile, oracolul), P2 (lot 6: placa 137–162 ms ≈ 19 000–22 400 simb/s, DEDUS) | — | NOT TESTED (cer placa) |
| Verificările întregi | format, clippy, teste, no_std | **1 436 PASS** |
| CI-ul GitHub | roșu din sesiunea 274 (clippy 1.100: `chunks_exact(4)` în `tests/common/token_sim.rs`) → reparat în `9e02227` (`as_chunks`); format + clippy verzi în CI, testele rulau la final | reparat |

**Note:** `docs/C-157_OS490_V7_IN_PAS.md` (comparația, planul, predicțiile, §4 ce a ieșit), T289 `calc_c157_os490.rs`, T290
`sim_c157_mm_tc_v7_mixed.rs`, rândurile în `TEST_MATRIX.md` și `PROVENANCE.md`. PREDARE
`integration/cyber-universe/C-157_P2zzr_os490-v7-in-pas.md`. **Nou pentru placă:** doar `mm_tc_v7` în pas (în probă a dat deja
aceiași biți de două ori). Interfața: doar adăugări (`TcPick` primește varianta `V7`; OS-ul o folosește doar într-o listă).

**Următorul pas:** comparațiile când vin — pasul cu `--pas-v7` (P2zzr: lot 2, apoi lot 6), `token32_v2c` (P2zzq, C1–C8); după
pasul cu v7 pe placă: dW (încă ×1,28 mai lent decât dX la aceeași muncă), plan + predicții întâi; după `token32_v2c`: leacul pentru
partea găsită.

## Sesiunea 274 — 27 noiembrie 2026, ~15:12–16:05 (ora României), în cloud, FĂRĂ placă — **„restul” lui `token32_v2`: programul de măsurat `token32_v2c` (ceasul SM-ului în jurul fiecărei operații) gata în SIMULARE, cu predicțiile C1–C8 scrise înainte de cod; PREDARE P2zzq**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 273), l-am pus `ocupat`. Niciun rezultat nou în hub de la 14:42; „da”-ul lui
Adrian pentru 1 800 s a venit la 14:35 (`DECIZII.md`) — rândul P2zzm e acum la OS. Am luat următorul punct al cozii C-157: „restul”
de ~0,67 ms din `token32_v2` la G = 768 (`docs/C-157_TOKEN32_V2_PLACA.md` §3). (Copia locală veche a repo-ului rămăsese în urmă și
despărțită de GitHub; am lucrat pe o clonă nouă a ramurii, nimic șters.)

| Ce | Rezultat | Stare |
|---|---|---|
| Planul + predicțiile C1–C8 (commit `fc29325`, înainte de cod) | trei bănuieli: ciocănitul barierei (B1), operațiile unui singur grup (B2), împărțirea fixă (B3) | scris |
| `token32_v2c` compilat (Mesa NAK 25.0.7 reconstruit; v2 ieșit identic) | 7 570 instr., 99 registre, 0 locală; ceasul = `cs2r sr[0x50/0x51]`; SHA `e899fa7c…` | PASS (listare) |
| Aceeași aritmetică ca v2 (T288) | aceleași `ffma`/`fadd`/`fmul`/`mufu`/`shfl`/conversii, aceleași citiri și barieră; +4 scrieri | PASS (listare) |
| Un simbol la lățimea lui Kronos, G = 768 (T288) | aceiași biți ca lansările separate, contorul (n − 1) · G | PASS în SIMULARE |
| Citirea zonei ceasului (`token_clock`) | cifre INVENTATE de model citite exact: ferestre, munca maximă, bariera, contorul, rândurile `kc` | PASS în SIMULARE |
| QMD cu 99 de registre (`token32_v2c_qmd_wide`) | doar câmpul registrelor diferă de v2; 768 pe 48 SM încap, 769 refuzat | PASS |
| C1–C8 (biți, cost ≤ +3 %, ceasul, bariera, unde e restul) | — | NOT TESTED (cer placa) |
| Verificările întregi | format, clippy, teste, no_std | **1 427 PASS** (8 ignorate) |

**Note:** `docs/C-157_TOKEN32_CEAS.md` (plan, predicții, §5 ce a ieșit), `tools/nak/token32_v2c.comp`, `tools/nak/out/token32_v2c.*`,
`nvidia_ga104::token_clock` (nou), `gpu_sim::cmdproc::token32c_on_cpu`, `TokenSim::token32_v2c`, T288, rândurile în `TEST_MATRIX.md`
și `PROVENANCE.md`. PREDARE `integration/cyber-universe/C-157_P2zzq_token32-v2c-ceas.md`. **Nou pentru placă:** programul
`token32_v2c` (o lansare pe simbol; citește ceasul SM-ului, scrie doar în memoria noastră; niciun registru al plăcii). Interfața:
doar adăugări (`kronos_token` neschimbat).

**Următorul pas:** comparațiile când vin — P2zzm (dX / dW la 1 800 s), rândul cu `--pas-v6` (P2zzo), `token32_v2c` (P2zzq, C1–C8);
după dX / dW la viteză: `mm_tc_v7` legat în pas; altfel, după ce vine `token32_v2c`: leacul pentru partea găsită (de ex. bariera care
ciocăne mai rar), cu predicții noi.

## Sesiunea 273 — 27 noiembrie 2026, ~14:14–14:50 (ora României), în cloud, FĂRĂ placă — **rândul P2zzl refuzat la 13:28 (greșeala noastră: `--mm-tc-v5` fără `--mm-tc-v4`), corectat; predicția pentru rularea repornită (14:08) scrisă înainte și CONFIRMATĂ la 14:42: exact 10 seturi în afara ferestrei de 600 s; niciun rând cu un însoțitor nu încape în 600 s → dX / dW la viteză doar cu `--viteza-1800` (P2zzm, „da”-ul lui Adrian); PREDARE P2zzp**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 272), l-am pus `ocupat`. În hub: rândul nostru din P2zzl fusese refuzat de OS
la 13:28, iar centrul repornise la 14:08 cu rândul testat în `ciclu.rs` (aceleași 8 programe ca os-485).

| Ce | Rezultat | Stare |
|---|---|---|
| Rândul P2zzl | nu e formă validă (`--mm-tc-v5` cere `--mm-tc-v4`, P6-242); corectat în P2zzl și `docs/C-157_OS485.md` | reparat (doc) |
| Modelul orarului (T287) pe os-485 | refă toate cele 24 de porniri în 2 s | PASS (CALCUL) |
| Predicția pentru 14:08: 10 seturi afară (dX v6, v6@64k; dW 8) | paza os-489: exact cele 10; lanțul 1 597 s | PASS (MĂSURAT de OS, ciclul 14:42) |
| Rândul scurt (`mm_tc` + v6) în 600 s | ~747 s, dW v6@64k afară cu ~33 s (modelul e chiar 8–14 s optimist) | DEDUS |
| Cu 1 800 s | până la 3 însoțitori încap (P2zzm ~1 140 s); 4 nu (~1 926 s) | DEDUS |
| Biții la 14:42 | aceiași ca `mm_tc` peste tot; v5@64k dX 1,617 ms (os-485 1,620) | PASS (MĂSURAT de OS) |
| Verificările întregi | format, clippy, teste, no_std | **1 421 PASS** (8 ignorate) |

**Note:** T287 (`crates/nvidia-ga104/tests/calc_c157_fereastra_randuri.rs`), rândul T287 în `docs/TEST_MATRIX.md`, rândul nou în
`docs/C-157_P2_COMPARATII.md`. PREDARE `integration/cyber-universe/C-157_P2zzp_randul-refuzat.md`. **Nou pentru placă:** nimic.
Interfața: neschimbată. **Lecție:** orice rând propus OS-ului se verifică întâi pe testele `board_command` din `ciclu.rs` (citire).

**Următorul pas:** „da”-ul lui Adrian pentru 1 800 s → rândul P2zzm și comparația lui; rândul cu `--pas-v6` (P2zzo) când vine; după
dX / dW la viteză: `mm_tc_v7` legat în pas; altfel „restul” din `token32_v2` (următorul punct al cozii C-157).

## Sesiunea 272 — 27 noiembrie 2026, ~13:18–13:52 (ora României), în cloud, FĂRĂ placă — **os-487 (lot 6 cu tabloul ținut în jurnal, ciclul 12:24) comparat: pasul întreg 200,77 ms = placa = 15 301 simb/s, sub banda prezisă 205–215 (în bine); aceleași pierderi ca os-481; tabloul nu mai costă nimic; PREDARE P2zzo**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 271), l-am pus `ocupat`. În hub venise ciclul 12:24 = os-487 necomparat încă →
punctul 2 al cozii C-157. (Copia locală veche a repo-ului era o clonă scurtă rămasă în urmă; am lucrat pe o clonă nouă a ramurii
`g0-g2-fundatie`, nimic pierdut: conținutul ei era deja pe GitHub.)

| Ce | Rezultat | Stare |
|---|---|---|
| Pierderile și normele (P2zzj) | 10 / 10 = os-481 lot 6, cifră cu cifră | PASS (MĂSURAT de OS) |
| Pasul întreg 205–215 ms (P2zzj) | 200,77 ms = placa (în 0,1 %); cei ~7 ms erau doar la pasul 1 | FAIL (predicție; mai bine) |
| Placa ~203 ms | 200,95 ms (−1,0 %: doar ceasul) | PASS (CALCUL, T286) |
| „În afara plăcii” sub ~12 ms | 0 µs | PASS (MĂSURAT de OS) |
| Tabloul ținut | 11 valori pe pas la ~5 µs una de alta (07:49: ~23 ms, o scriere pe stick fiecare) | PASS (MĂSURAT, `gpu-jurnal-177.txt`) |
| „NU TRECE” din raport | criteriul pe loturi sintetice (ultima < prima), cunoscut; toate greutățile finite | așteptat |
| Verificările întregi | format, clippy, teste, no_std | **1 416 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS487.md`, T286 (`crates/nvidia-ga104/tests/calc_c157_os487.rs`), rândurile T285 (lipsea) și T286 în
`docs/TEST_MATRIX.md`, rândul nou în `docs/C-157_P2_COMPARATII.md`. PREDARE `integration/cyber-universe/C-157_P2zzo_os487-lot6.md`.
**Nou pentru placă:** nimic. Interfața: neschimbată. **Închis:** frâna tabloului la lot 6.

**Următorul pas:** comparațiile când vin — rândul cu `--pas-v6` (lot 2, apoi lot 6; DEDUS ~18 400 simb/s), reluarea dX / dW cu cererea
de 1 800 s (P2zzm); după dX / dW la viteză: `mm_tc_v7` legat în pas; apoi „restul” din `token32_v2`; altfel următorul punct al cozii C-157.

## Sesiunea 271 — 27 noiembrie 2026, ~12:12–12:52 (ora României), în cloud, FĂRĂ placă — **`token32_v2` pe placă (ciclul 10:01) comparat: aceiași biți la G = 384 și 768; G = 768 placa 1,668 ms (V4 în bandă), G = 384 1,969 ms (V3 +12 % peste); partea driverului ~0,61 ms (V5 mai bine decât prezis); cu driverul ×1,10 față de lista obișnuită; PREDARE P2zzn**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 270), l-am pus `ocupat`. În hub venise rezultatul `token32_v2`
(`rezultate/2026-11-27-workstation-token32-v2/`) necomparat încă → punctul 2 al cozii C-157.

| Ce | Rezultat | Stare |
|---|---|---|
| V1: biții | 16 simboluri identice, amprenta `0x6c8501f0`, contorul 18 / 18, la 384 și 768 | PASS (MĂSURAT de OS) |
| V3: G = 384 0,9–1,75 ms | 1,969 ms | FAIL (predicție, +12 %) |
| V4: G = 768 0,95–2,1 ms | 1,668 ms | PASS (CALCUL, T285) |
| V5: driverul 0,9–1,2 ms | ~0,61 ms | FAIL (predicție; mai bine) |
| Cauza 1 (x din L2) | la 768 prezis ~1,57 ms, placa 1,668 (+6 %); la 384 +0,65 ms din puținele warp-uri | DEDUS (T285) |
| „Restul” din os-471 | ~0,67 ms la 768, neatins de L1; candidați scriși, neverificați | NOT TESTED |
| Cuvintele scrise | media 348 include primul simbol întreg; celelalte 37–38 (= T271) | CALCUL (T285) |
| Verificările întregi | format, clippy, teste, no_std | **1 413 PASS** (8 ignorate) |

**Note:** `docs/C-157_TOKEN32_V2_PLACA.md`, T285 (`crates/nvidia-ga104/tests/calc_c157_token32_v2_placa.rs`), rândul nou în
`docs/C-157_P2_COMPARATII.md`. PREDARE `integration/cyber-universe/C-157_P2zzn_token32-v2-placa.md`. **Nou pentru placă:** nimic.
Interfața: neschimbată. **Tăiat:** `token32` v1 și G = 384.

**Următorul pas:** comparațiile când vin (reluarea dX / dW cu cererea de 1 800 s P2zzm, pasul cu `--pas-v6`, lot 6 cu tabloul ținut
P2zzj); după dX / dW la viteză: `mm_tc_v7` legat în pas; apoi „restul” din `token32_v2` (ceasul pe operație sau blocuri de 64 de
fire, cu predicții scrise înainte); altfel următorul punct al cozii C-157.

## Sesiunea 270 — 27 noiembrie 2026, ~11:13–12:05 (ora României), în cloud, FĂRĂ placă — **os-486 comparat: `mm_tc_v7` dă aceiași biți ca `mm_tc` (7 / 7) și pe înainte (qkv-513, în fereastră) v7@64k = 1,196 ms = 18,17 TFLOP/s, ×1,05 față de v6 (W5 în bandă); dX / dW iar după expirarea cererii de 600 s → W6–W8 nejudecabile; reluarea propusă în P2zzl tot n-ar încăpea → rândul nou cu cererea de 1 800 s; PREDARE P2zzm**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 269), l-am pus `ocupat`. În hub venise ciclul 11:09 = os-486 → punctul 2 al cozii C-157.

| Ce | Rezultat | Stare |
|---|---|---|
| Biții `mm_tc_v7` / `@64k` (W4) | 7 / 7 seturi aliniate = `mm_tc` (și dX / dW), 1 sărit nealiniat; lanțul + 16 simboluri trec | PASS (MĂSURAT de OS) |
| W5: qkv-513 v7 / v6 | ×1,051 la 64 KiB (banda ×1,00–1,20), ×1,068 fără; v7@64k 18,17 TFLOP/s; repetarea față de os-485 sub 0,5 % | PASS (CALCUL, T284) |
| Ce spune W5 | dreapta T282 ar fi dat ×1,23 → sub calea 576 memoria comună nu mai e frâna pe înainte (panta ~0,22 în loc de 0,82) | DEDUS |
| Fereastra de viteză | cererea la 114,9 s, expiră la 714,9 s, lanțul ~2 100 s; în fereastră qkv toate 10, dX până la v4@64k, dW niciunul | CALCUL (T284) pe jurnalul MĂSURAT |
| W6, W7, W8 (dX / dW v7 / v6) | măsurate după expirare | **BLOCKED** (de reluat cu cererea de 1 800 s) |
| Reluarea P2zzl | n-ar încăpea în 600 s (primul dW la ~804 s; greșeala mea: 6 programe pe set, nu 3); cu 1 800 s gata la ~1 150 s | CALCUL (T284) |
| Verificările întregi | format, clippy, teste, no_std | **1 409 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS486.md`, T284 (`crates/nvidia-ga104/tests/calc_c157_os486_v7.rs`), rândul nou în `docs/C-157_P2_COMPARATII.md`.
PREDARE `integration/cyber-universe/C-157_P2zzm_os486-v7.md`. **Nou pentru placă:** nimic. Interfața: neschimbată.

**Următorul pas:** comparațiile când vin (reluarea dX / dW cu v6 / v7 și cererea de 1 800 s P2zzm, pasul cu `--pas-v6`, lot 6 cu
tabloul ținut P2zzj, `token32_v2` P2zzd); după dX / dW la viteză: `mm_tc_v7` legat în pas (`TcPick` nou); altfel următorul punct al cozii C-157.

## Sesiunea 269 — 27 noiembrie 2026, ~10:12–10:58 (ora României), în cloud, FĂRĂ placă — **os-485 comparat: biții dX / dW = `mm_tc` peste tot, dar lanțul a durat 1 611 s și cererea de viteză maximă (600 s) a expirat la 714,3 s → v6 pe dX și tot dW au rulat cu placa încetinită (P8 la final, 210 MHz); timpii lor NU sunt timpi la viteză; V9 / V10 nejudecabile; `BoostPlan::covers_ms` (doar adăugare); PREDARE P2zzl**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 268), l-am pus `ocupat`. În hub venise ciclul 09:52 = os-485 → punctul 2 al cozii C-157.

| Ce | Rezultat | Stare |
|---|---|---|
| Biții pe `qkv-513-dx` / `-dw` | toate programele = `mm_tc` (7 / 7 aliniate; `mm_tc@64k` 8 / 8); `mm_tc` în margine 3 / 2 ‰ | PASS (MĂSURAT de OS) |
| Fereastra de viteză | cererea la 114,3 s, expiră la 714,3 s; la final P8 210 / 405 MHz; după ușile din jurnal: în fereastră tot qkv-513 și dX până la v5@64k, după prag v6 / v6@64k dX și tot dW | CALCUL (T283) pe jurnalul MĂSURAT |
| V9 (dX v6/v5 ×1,00–1,10), V10 (dW) | măsurate după expirare | **BLOCKED** (de reluat în fereastră) |
| Timpul bun nou | v5@64k dX 1,620 ms = 13,42 TFLOP/s; înainte / dX ×1,154, dreapta T282 prezice ×1,176 (1,8 %) | PASS (CALCUL, T283) |
| `BoostPlan::covers_ms` | socoteală pură: o lucrare se termină în fereastra cererii? (oprit = false; fără depășire) | PASS (test `covers_ms_the_window`) |
| Verificările întregi | format, clippy, teste, no_std | **1 404 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS485.md`, T283 (`crates/nvidia-ga104/tests/calc_c157_os485_dxdw.rs`), rândul nou în `docs/C-157_P2_COMPARATII.md`.
PREDARE `integration/cyber-universe/C-157_P2zzl_os485-fereastra.md`. **Nou pentru placă:** nimic. Interfața: doar adăugare (`covers_ms`).

**Următorul pas:** comparațiile când vin (pasul cu `--pas-v6`, reluarea `--mm-tc-dxdw` în fereastră P2zzl, proba v7 P2zzi, lot 6 cu
tabloul ținut P2zzj, `token32_v2` P2zzd); altfel următorul punct al cozii C-157.

## Sesiunea 268 — 27 noiembrie 2026, ~09:11–10:05 (ora României), în cloud, FĂRĂ placă — **os-483 comparat: `mm_tc_v6` pe placă dă aceiași biți ca `mm_tc` (5 / 5) și qkv-513 v6@64k = 1,263 ms = 17,2 TFLOP/s (×1,48 față de v5, mai repede decât banda); condiția pasului cu `--pas-v6` îndeplinită; PREDARE P2zzk**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 267), l-am pus `ocupat`. În hub venise ciclul automat 09:02 cu rândul os-483
(`--mm-tc --mm-tc-v4 --mm-tc-v5 --mm-tc-v6 --mm-tc-64k`) → punctul 2 al cozii C-157 (are întâietate). Clonele vechi din container
(istorii scurtate) n-au putut fi aduse la zi fără ștergere; am lucrat în clone noi (`/home/claude/w`), fără să le ating pe cele vechi.

| Ce | Rezultat | Stare |
|---|---|---|
| Biții `mm_tc_v6` / `@64k` (V5) | 5 / 5 seturi aliniate = `mm_tc` (și `-ta`, `-ta-tb`), 1 sărit nealiniat; lanțul + 16 simboluri trec, amprenta `0x6c8501f0` | PASS (MĂSURAT de OS) |
| qkv-513 v6@64k (V7 1,70–1,87; V7b 1,44–1,78 ms) | **1,263 ms = 17,21 TFLOP/s**, ×1,479 față de v5@64k (1,869); fără 64 KiB ×1,30 | V7 / V7b NECONFIRMATE (mai repede) |
| Repetabilitatea | v4@64k și v5@64k = os-476 la 0,1 % | PASS (CALCUL, T282) |
| Modelele de margine | felia 1 425 tacți: între „suprapus” (2 108) și „în serie” (1 276), 82 % din câștigul celui din urmă; dreapta 953 + 0,82 × calea | CALCUL (T282) |
| Estimări noi (DEDUS) | pasul cu v6: înmulțirile ×1,31 → lot 2 ~66,9 ms, lot 6 ~166,7 ms (159–177) ≈ 18 400 simb/s; dX ×1,10, dW ×1,37; v7 ~1,03 ms | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 399 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS483.md`, T282 (`crates/nvidia-ga104/tests/calc_c157_os483_v6.rs`), rândul nou în `docs/C-157_P2_COMPARATII.md`.
PREDARE `integration/cyber-universe/C-157_P2zzk_os483-v6.md`. **Nou pentru placă:** nimic. Interfața: neschimbată (doar un test nou).

**Următorul pas:** comparațiile când vin (pasul cu `--pas-v6` lot 2 / lot 6, `--mm-tc-dxdw` os-485, proba v7 P2zzi, lot 6 cu
tabloul ținut P2zzj, `token32_v2` P2zzd); altfel următorul punct al cozii C-157.

## Sesiunea 267 — 27 noiembrie 2026, ~08:11–08:57 (ora României), în cloud, FĂRĂ placă — **os-481 comparat: pasul #513 cu `mm_tc_v5` confirmă toate predicțiile (lot 2 placa 80,16 ms, lot 6 203,06 ms = 15 128 simb/s pe placă); la lot 6 pasul întreg (274,3 ms) e ținut de tabloul de bord scris pe stick valoare cu valoare → `Journal::set_hold_values` (doar adăugare), PREDARE P2zzj**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 266), l-am pus `ocupat`. În hub veniseră ciclurile 07:18 (lot 2) și 07:49
(lot 6, două locuri) = os-481 → punctul 2 al cozii C-157 (are întâietate). Clona veche din container (sesiunea 196) n-a putut fi
adusă la zi (istorii scurtate); am lucrat într-o clonă nouă a ramurii `g0-g2-fundatie`.

| Ce | Rezultat | Stare |
|---|---|---|
| Alegerile, oracolul mixt, 16 simboluri | 147 `mm_tc_v5`; ACELEAȘI NUMERE ca os-473 (2,7·10⁻⁵ / 3,2·10⁻⁴); lanțul trecut | PASS (MĂSURAT de OS) |
| Lot 2: placa în banda 78–84 ms | 80,16 ms; ceasul a fost 1 815 MHz (os-473: 1 935) → la același ceas `mm_tc_v5` ×1,403 față de v4 (proba ×1,407) | PASS (CALCUL, T281) |
| Lot 6: placa în banda 202–222 ms | 203,06 ms, `mm_tc_v5` 11,71 TFLOP/s, 50 °C, motive 0 | PASS (CALCUL, T281) |
| Lot 6: pasul întreg | 274,3 ms = 11 200 simb/s: tabloul (11 valori × ~23–24 ms pe stick, mediana 237,7 + 28 ms) > placa; modelul 272,7 ms | MĂSURAT în `gpu-jurnal-165.txt` |
| `Journal::set_hold_values` | valorile ținute în rutină ca scrierile și notele; oprit implicit; în afara rutinei neschimbat | PASS (test `routine_stretch_can_hold_values`) |
| Pe placă, cu tabloul ținut | prezis pasul ~205–215 ms ≈ 14 300–15 000 simb/s | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 395 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS481.md`, T281 (`crates/nvidia-ga104/tests/calc_c157_os481.rs`). PREDARE
`integration/cyber-universe/C-157_P2zzj_tabloul-pe-stick.md`. **Nou pentru placă:** nimic (doar când se scrie jurnalul pe stick).
Interfața: doar adăugări (`gpu_core::diag::Journal::{set_hold_values, holds_values}`).

**Următorul pas:** comparațiile când vin (lot 6 cu tabloul ținut P2zzj, `token32_v2` P2zzd, proba v6 + seturile 6 / 7, proba v7
P2zzi); altfel următorul punct al cozii C-157.

## Sesiunea 266 — 27 noiembrie 2026, ~07:13–07:55 (ora României), în cloud, FĂRĂ placă — **`mm_tc_v7` = `mm_tc_v6` cu 16 B de umplutură pe rândurile memoriei comune (citirile fără conflict): compilat (W1–W2 CONFIRMATE), aceiași biți în SIMULARE (T280, W3); PREDARE P2zzi**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 265), l-am pus `ocupat`. În hub nu venise niciun rezultat nou de la placă
(os-481 = pasul cu v5, os-477 = `token32_v2`, proba v6 — toate nerulate) → coada C-157 p.2: pașii 1–3 din
`docs/C-157_CITIRI_CONFLICTE.md` §5. Clona veche din container (sesiunea 196) a fost adusă la `origin` (nimic pierdut: commit-urile ei
sunt deja pe `origin`).

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK | Mesa 26.3.1 reconstruit în cloud; `mm_tc_v6` recompilat identic (`8c761fa5…`) | PASS |
| `mm_tc_v7` compilat (W1) | aceleași clase de instrucțiuni ca v6; 32 `lds` + 8 `ldsm.x4` la exact deplasările socotite din GLSL (rânduri 80 / 144 B, `bs4_` la 5 120 B); 1 982 instrucțiuni (v6: 1 986) | PASS (MĂSURAT pe text) |
| Registre și memorie (W2) | 128 registre, 0 locală, 14 336 B, 16 warp-uri / 4 blocuri pe SM la 64 KiB | PASS |
| Citirile | fără conflict pe orice steag: 128 de treceri pe bloc și felie (v6: 512 / 768 / 1 024) | PASS (CALCUL pe listare) |
| Aceiași biți (W3) | fragmentele transcrise = ale lui v6 pe cele 4 combinații (greșeala plantată prinsă pe fiecare operand), umplutura neatinsă; prin procesorul de comenzi aceiași biți ca `mm_tc` și `mm_tc_v6` pe toate produsele aliniate × 8 opțiuni; refuzurile lui v6 | PASS (SIMULARE, T280) |
| Pe placă (W4–W8) | — | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 392 PASS** (8 ignorate) |

**Note:** `docs/C-157_CITIRI_CONFLICTE.md` §6, T280 (`crates/nvidia-ga104/tests/sim_c157_mm_tc_v7.rs`). PREDARE
`integration/cyber-universe/C-157_P2zzi_mm-tc-v7.md`. **Nou pentru placă:** doar programul `mm_tc_v7` (SHA-256 `953ed6b8…cf6a`),
în probă, sub opțiune oprită implicit. Nicio scriere în registre, niciun firmware. Interfața: doar adăugări (`nvidia_ga104::mm_tc_v7`,
`gpu_sim::cmdproc::{mm_tc_v7_on_cpu, MM_TC_V7_NEEDS}`).

**Următorul pas:** comparațiile când vin (pasul cu v5 P2zzf, `token32_v2` P2zzd, proba v6 + seturile 6 / 7 P2zzg / P2zzh, proba v7
P2zzi); altfel, fără placă: `mm_tc_v7` în pasul mixt rapid se pregătește doar după proba v6 / v7 (regula din §5) → până atunci
următorul punct al cozii C-157.

## Sesiunea 265 — 27 noiembrie 2026, ~06:11–07:01 (ora României), în cloud, FĂRĂ placă — **socoteala conflictelor la citiri (`coopMatLoad`) în bucla lui `mm_tc_v5` / `mm_tc_v6`, pe cele trei steaguri ale pasului #513, și planul `mm_tc_v7` (rânduri cu 16 B de umplutură), scris înainte de cod (T279, CALCUL)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 264), l-am pus `ocupat`. În hub nu venise niciun rezultat nou de la placă
(pasul cu v5, `token32_v2`, proba v6 nerulate) → coada C-157 p.2: socoteala conflictelor la citiri, plan + predicții întâi.
Clona veche din container era rămasă la sesiunea 196 (despărțită); am lucrat într-o clonă proaspătă, fără să ating clona veche.

| Ce | Rezultat | Stare |
|---|---|---|
| Adresele citirilor | luate din listarea NAK a lui v6 (32 `lds.b32` + 8 `ldsm.x4`, deplasările și formulele firelor verificate în text de T279); v5 = v6 fără steag | PASS (CALCUL pe listare) |
| Conflictele (modelul public CUDA 8.6) | `lds` cu rânduri la 128 B: **8 la 1**; `ldsm` cu rânduri la 64 B: **4 la 1** | PASS (CALCUL) |
| Pe bloc și felie, citiri + scrieri | v5: 1 024 / 1 408 / 1 920 (fără steag = dX / `TB` = înainte, proba qkv-513 / `TA` = dW); v6: 832 / 576 / 1 088; la dW în v6 citirile (1 024) sunt de 16 ori scrierile (64) | PASS (CALCUL) |
| Planul v7 | rânduri de 80 / 144 B: citiri fără conflict (128), scrierile de 64 B 2 la 1 (schimbul cerut de aliniere), total 224 / 256 / 192; 14 336 B, tot 4 blocuri pe SM la 64 KiB | PASS (CALCUL) |
| Predicții (scrise înainte) | W1–W8: v7 / v6 qkv-513 ×1,00–1,20, dx ×1,05–1,40, dw ×1,10–1,60; plafoanele ×1,25 / ×1,50 / ×1,75 | NOT TESTED |
| Verificările întregi | format, clippy, teste, no_std | **1 382 PASS** (8 ignorate) |

**Note:** `docs/C-157_CITIRI_CONFLICTE.md`, T279 (`crates/nvidia-ga104/tests/calc_c157_mm_tc_reads.rs`). **Nou pentru placă:**
nimic (doar socoteală). Interfața: neschimbată.

**Următorul pas:** comparațiile când vin (pasul cu v5 P2zzf, `token32_v2` P2zzd, proba v6 + seturile 6 / 7 P2zzg / P2zzh); altfel
`tools/nak/mm_tc_v7.comp` după planul din `docs/C-157_CITIRI_CONFLICTE.md` §5 (compilare → W1–W2, apoi SIMULARE → W3).

## Sesiunea 264 — 27 noiembrie 2026, ~05:12–05:56 (ora României), în cloud, FĂRĂ placă — **`mm_tc_v6` legat în pasul mixt rapid (`TcPick::V6`, `pack_mixed_fast_attn6`, doar adăugări; T277 în SIMULARE) + două seturi de timp noi în proba `mm_tc` (`qkv-513-dx`, `qkv-513-dw`; T278) + o corectură la planul v6: proba qkv-513 e cazul `TB` (B transpus), nu cel fără transpunere; PREDARE P2zzh**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 263), l-am pus `ocupat`. În hub nu venise niciun rezultat nou de la placă
(os-478 = OS-ul a legat P2zze; pasul cu v5 și proba v6 nerulate) → coada C-157 p.2: v6 în pas + seturile transpuse.

| Ce | Rezultat | Stare |
|---|---|---|
| Steagurile reale ale pasului #513 (lot 2) | 147 `mm_tc` = 49 înainte (`TB`), 49 dX (fără steag), 49 dW (`TA`); planul v6 (T275) socotea înainte = fără steag și dX = `TB` — socoteala pe steaguri e bună, eticheta era inversată; **proba qkv-513 e cazul cu 640 de tacți**, nu 256 | GĂSIT (CALCUL pe lista reală, T277) |
| Predicții (scrise înainte de teste) | V7 din plan neschimbată; nouă V7b qkv-513 v6 1,44–1,78 ms; V9 dX ×1,00–1,10; V10 dW ×1,15–1,70; V8 (pasul) neschimbată | NOT TESTED |
| `mm_tc_v6` în pas | `TcPick::V6`, `pack_mixed_fast_attn6`, `pack_mixed_fast_via_ram_attn6`; `attn5` = `attn6` cu `v6 = 0` octet cu octet; 147 × v5 → v6, 1 octet diferit pe QMD; mini 5 pași aceiași biți; refuzurile | PASS (SIMULARE, T277 L1–L4) |
| Seturile noi ale probei | `mm_tc_probe::set`, `QKV_T_SETS`, indicii 6 / 7; `SETS` neschimbat; judecata pe benzi, gărzile, rândurile din jurnal | PASS (SIMULARE, T278) |
| Verificările întregi | format, clippy (1.100), teste, no_std | **1 376 PASS** (8 ignorate) |

**Note:** `docs/C-157_MM_TC_V6_IN_PAS.md`, T277 (`crates/nvidia-ga104/tests/sim_c157_mm_tc_v6_mixed.rs`), T278
(`crates/nvidia-ga104/tests/sim_c157_mm_tc_qkv_t_sets.rs`). PREDARE `integration/cyber-universe/C-157_P2zzh_mm-tc-v6-in-pas.md`.
**Nou pentru placă:** doar `mm_tc_v6` (același binar ca în P2zzg) folosit și în pas, și două produse de timp în probă. Nicio scriere
în registre, niciun firmware. Interfața: doar adăugări.

**Următorul pas:** comparațiile când vin (pasul cu v5 P2zzf, `token32_v2` P2zzd, proba v6 + seturile 6 / 7 P2zzg / P2zzh); altfel
socoteala conflictelor la **citiri** (`coopMatLoad`) pe cele trei steaguri ale pasului, plan + predicții întâi.

## Sesiunea 263 — 27 noiembrie 2026, ~03:10–04:28 (ora României), în cloud, FĂRĂ placă — **`mm_tc_v6`: bucla lui `mm_tc_v5` cu scrierile f16 împerecheate (o scriere de 64 de biți pe vector; operanzii transpuși pe coloane); plan + predicții V1–V8 scrise înainte (T275), compilat, aceiași biți în SIMULARE (T276); PREDARE P2zzg**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 262), l-am pus `ocupat`. În hub nu venise niciun rezultat nou de la placă
(os-477 = `token32_v2` gata de test, nerulat; pasul cu v5 nerulat) → coada C-157 p.2: bucla lui `mm_tc_v5`, plan + predicții întâi.
Clona veche era „shallow” (de aceea părea despărțită); după `fetch --unshallow` ramura s-a dus înainte fără pierderi.

| Ce | Rezultat | Stare |
|---|---|---|
| Socoteala (T275, înainte de cod) | scrierile din buclă ale lui v5, pe grup și felie: înainte 32 + 32 treceri, dX 32 + 128 (8 la 1), dW 256 (16 la 1) + 32; v6: 8 + 8 în orice caz; pe bloc 256 / 640 / 1 152 → 64 tacți din ~2 108 | PASS (CALCUL) |
| Predicțiile (scrise înainte) | V7 qkv-513 1,70–1,87 ms (×1,00–1,10, proba e netranspusă); V8 înmulțirile din pas ×1,03–1,20 față de pasul cu v5 | NOT TESTED |
| Unealta NAK | Mesa 26.3.1 reconstruit; `mm_tc_v5` recompilat identic (`f34f4f93…`) | PASS |
| `mm_tc_v6` compilat (V1–V3) | 128 registre, 0 locală, 12 288 B, 16 warp-uri pe SM; 8 scrieri b64 + 16 `f2fp` în loc de 32 + 32; bucla 474 / 448 / 508 instrucțiuni (înainte / dX / dW) față de 513; dX fără `movm`, dW cu 16 în plus | PASS (MĂSURAT pe text) |
| Verificarea os-467 (fără placă) | pasul fiecărui `coopMatLoad` multiplu de 16 octeți (pașii scriși ca numere, `SA`/`SAT`/`SB`/`SBT`, binarul identic), fiecare `bar.sync` în bloc uniform | PASS |
| Aceiași biți (V4) | T276: fragmentele transcrise = ale lui v5 pe toate cele 4 combinații (greșeala plantată prinsă); prin procesorul de comenzi aceiași biți ca `mm_tc`; refuzurile lui v5 | PASS (SIMULARE) |
| Verificările întregi | format, clippy, teste, no_std | **1 367 PASS** (8 ignorate) |

**Note:** `docs/C-157_MM_TC_V6_PLAN.md`, T275 (`crates/nvidia-ga104/tests/calc_c157_mm_tc_v6_plan.rs`), T276
(`crates/nvidia-ga104/tests/sim_c157_mm_tc_v6.rs`). PREDARE `integration/cyber-universe/C-157_P2zzg_mm-tc-v6.md`. **Nou pentru placă:**
doar programul `mm_tc_v6` (SHA `8c761fa5…`), în probă. Nicio scriere în registre, niciun firmware. Interfața: doar adăugări
(`nvidia_ga104::mm_tc_v6`, `gpu_sim::cmdproc::{mm_tc_v6_on_cpu, MM_TC_V6_NEEDS}`).

**Următorul pas:** comparațiile când vin (pasul cu v5 P2zzf, `token32_v2` P2zzd, proba v6 P2zzg); altfel `mm_tc_v6` legat în pasul
mixt rapid (`TcPick::V6`, doar adăugări) + seturile de timp transpuse (dX / dW ale qkv) ca listă nouă de probă.

## Sesiunea 262 — 27 noiembrie 2026, ~02:14–03:05 (ora României), în cloud, FĂRĂ placă — **comparația os-476 (`mm_tc_v5` pe placă: aceiași biți, ×1,41, în banda scrisă înainte), lotul 6 cu dS pe circuite (pasul 264,9 ms = predicția; oprit de paza termică, 0x20 = încetinire termică din software) și `mm_tc_v5` legat în pasul mixt rapid (SIMULARE, T274); PREDARE P2zzf**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 261), l-am pus `ocupat`. În hub veniseră două rezultate noi: os-476
(`mm_tc_v5`) și lotul 6 cu dS (ciclul 01:44) → comparațiile lor (C-157 p.2, au întâietate), apoi cererea centrului:
`mm_tc_v5` în pas. Clonele vechi aveau ramuri despărțite; am lucrat în clone proaspete.

| Ce | Rezultat | Stare |
|---|---|---|
| os-476 biții (V5) | 5 / 5 seturi aliniate aceiași biți ca `mm_tc`, și la 64 KiB | CONFIRMATĂ (MĂSURAT de OS) |
| os-476 viteza (V7) | qkv-513 1,868 ms = 11,6 TFLOP/s, ×1,407 față de v4@64k (banda 1,59–1,94 ms); fără 64 KiB ×1,005 → câștigul = ocuparea (V6) | CONFIRMATĂ |
| Altfel decât prevăzut | setul mic `32x48x64` mai lent pe v5 (19,9 / 14,7 µs; un bloc, finalul prin zona de 1 KiB); în #513 nu există produse mici | NOTAT, nimic tăiat |
| Lot 6 cu dS, pasul 2 | placa 264,86 ms față de 264–268 prezis | CONFIRMATĂ (o măsurare, fără oracol) |
| Oprirea termică 0x20 | `SW_THERMAL_SLOWDOWN` (antetele NVIDIA 570.144): încetinire termică din software, nu urgența hardware (0x40) | TĂLMĂCIT; temperatura lipsește din raport → cerută OS-ului; regula pazei neschimbată |
| `mm_tc_v5` în pas | `pack_mixed_fast_attn5`, `pack_mixed_fast_via_ram_attn5`, `TcPick::V5` (doar adăugări) | PASS în SIMULARE (T274 V1–V6) |
| Predicțiile pasului cu v5 (scrise înainte) | lot 2: placa 97,1 → ~78–84 ms; lot 6: 264,9 → 202–222 ms (≈ 13 900–15 200 simb/s) | NOT TESTED |
| Verificările întregi | format, clippy (1.100, ca în CI), teste, no_std | **1 354 PASS** (8 ignorate) |

**Note:** `docs/C-157_OS476.md`, T274 (`crates/nvidia-ga104/tests/sim_c157_mm_tc_v5_mixed.rs`). PREDARE
`integration/cyber-universe/C-157_P2zzf_mm-tc-v5-in-pas.md`. **Nou pentru placă:** doar `mm_tc_v5` (același binar ca în os-476)
folosit și în pas. Nicio scriere în registre, niciun firmware.

**Următorul pas:** comparațiile `mm_tc_v5` în pas (P2zzf) și `token32_v2` (P2zzd) când vin; altfel bucla lui `mm_tc_v5` (scrierile
f16 împerecheate în memoria comună), plan + predicții întâi.

## Sesiunea 261 — 27 noiembrie 2026, ~01:12–02:00 (ora României), în cloud, FĂRĂ placă — **comparația os-473 (dS pe f16 în pasul mixt rapid #513: corect, ×2,14 ca proba, +2,9 % simb/s) și alarma falsă `tur-dupa` găsită și reparată (inelul jurnalului pierdea scrieri vechi); PREDARE P2zze**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 260), l-am pus `ocupat`. În hub a venit ciclul 00:33 (os-473 = fostul
„os-472”, `--atentie-ds`) → comparația lui (C-157 p.2, are întâietate). Clona veche avea ramura despărțită de GitHub; am lucrat
într-o clonă proaspătă a `origin/g0-g2-fundatie` (cea veche n-am atins-o).

| Ce | Rezultat | Stare |
|---|---|---|
| os-473 alegeri + corectitudine | `attn_back_tile0_tc_v4` 12; oracolul mixt: aceleași numere (2,7·10⁻⁵ / 3,2·10⁻⁴); 16 simboluri = procesorul | CONFIRMATE (MĂSURAT de OS) |
| dS în pas, lot 2 | 5,19 → 2,43 ms (×2,14; proba ×2,16); placa 99,82 → 97,08 ms; pasul 111,45 → 108,32 ms (+2,9 % simb/s) | CONFIRMATĂ regula (DEDUS, T273) |
| Predicția lot 6 (264–268 ms) | placa a rulat lot 2 | NOT TESTED (cu +0,9 % de la lot 2: ~266 ms, DEDUS) |
| `tur-dupa: ESEC` | alarmă falsă: `Journal::writes()` număra doar inelul (4 096 în OS), scrierile vechi ieșeau din inel în timpul turului; 9 / 9 jurnale se potrivesc | GĂSIT (DEDUS din jurnale) |
| Reparația (doar adăugări în `gpu-core`) | `writes_total()`, `pushed()`, `events_since()`; folosite în `read_tour`, `chain`, `vbios_diag` | PASS în SIMULARE (3 teste noi; cu codul vechi testul turului dă mesajul de pe placă) |
| Verificările întregi | format, clippy, **1 348 PASS** (8 ignorate), no_std | PASS |
| CI roșu (de la sesiunea 260) | clippy 1.100 din CI respinge `chunks_exact(4)` în `work_list_changes`; trecut pe `as_chunks::<4>()`, același rezultat (T271, T272b) | reparat, CI de verificat |

**Note:** `docs/C-157_OS473.md`, T273 (`calc_c157_os473.rs`). PREDARE `integration/cyber-universe/C-157_P2zze_os473-tur-dupa.md`.
**Nou pentru placă: nimic scris în plus** — doar numărătoarea scrierilor e corectă („N scrieri” din rezultatul lanțului va
crește la numărul real). Interfața: doar adăugări; `writes()` rămâne, cu avertisment în documentație.

**Următorul pas:** comparațiile `mm_tc_v5` (P2zzb) și `token32_v2` (P2zzd) când vin; altfel bucla lui `mm_tc_v5` (scrierile f16
împerecheate în memoria comună), plan + predicții întâi.

## Sesiunea 260 — 27 noiembrie 2026, ~00:10–01:30 (ora României), în cloud, FĂRĂ placă — **comparația os-471 (`token32` corect, dar ×3,6 mai lent): două cauze găsite (x citit din L2 la fiecare rând; lista rescrisă întreagă la fiecare simbol), leacurile `token32_v2` și `work_list_changes` gata în SIMULARE; PREDARE P2zzd**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 259), l-am pus `ocupat`. În hub: os-471 (`--token32`) venise la final de
259 → comparația lui. os-472 și `mm_tc_v5` încă nerulate. Clona locală avea iar ramura despărțită de GitHub (3 commit-uri vechi ale
sesiunii 196, al căror cod e deja în `origin` sub alte commit-uri); am pus ramura pe `origin/g0-g2-fundatie`.

| Ce | Rezultat | Stare |
|---|---|---|
| T1, T2 (biții, bariera) | aceleași 16 simboluri, amprenta `0x6c8501f0`, contorul 18 / 18 la G = 384 și 768 | CONFIRMATE (MĂSURAT de OS) |
| T3–T6 (viteza) | placa 3,86 / 4,34 ms (lista 1,07); driverul 4,6 ms (lista 1,0); G = 768 mai lent | NECONFIRMATE |
| Cauza 1: x din L2 la fiecare rând | ~390 MB / simbol pe lângă ~110 MB greutăți → ×4,55 → ~3,44 ms, 89 % din cele măsurate | DEDUS (T271, CALCUL) |
| Cauza 2: lista întreagă la fiecare simbol | 5 632 cuvinte × ~0,63 µs = cele +3,57 ms; se schimbă doar 38 | DEDUS (T271) |
| `work_list_changes` (bibliotecă, adăugare) | cuvintele schimbate refac exact lista nouă; refuză lungimi diferite | PASS (T271, T272b) |
| Unealta NAK reconstruită | `token32` identic (`40d9749c…`) | PASS |
| `token32_v2` compilat | 7 438 instr., 92 registre, IR identic cu `token32` în afară de 173 citiri `.strong.sys` → `.constant`; `cctl` IVAll după barieră | PASS (T272a, listare) |
| `token32_v2` = lansările separate | E 768, 3 poziții, G = 384 / 768, aceiași biți, contorul corect | PASS în SIMULARE (T272b) |
| Viteza v2 / driverul cu schimbări (V3–V5) | prezis 0,9–1,75 ms la 384; driverul ~0,9–1,2 ms | NOT TESTED (scrisă înainte) |
| Verificările întregi | format, clippy, **1 341 PASS** (8 ignorate), no_std | PASS |

**Note:** `docs/C-157_OS471.md`, `docs/C-157_P2_COMPARATII.md` (secțiunea os-471), T271, T272. PREDARE
`integration/cyber-universe/C-157_P2zzd_token32-v2.md`. **Nou pentru placă: programul `token32_v2` (sub opțiune oprită implicit).**
Doar adăugări (`TOKEN32_V2`, `TOKEN32_V2_REGISTERS`, `TOKEN32_V2_SHA256`, `work_list_changes`).

**Următorul pas:** comparațiile os-472 (`--atentie-ds`), `mm_tc_v5` (P2zzb) și `token32_v2` (P2zzd) când vin; altfel bucla lui
`mm_tc_v5` (scrierile f16 împerecheate în memoria comună), plan + predicții întâi.

## Sesiunea 259 — 26–27 noiembrie 2026, ~23:11–00:30 (ora României), în cloud, FĂRĂ placă — **comparația os-470 (dS al atenției pe circuitele speciale, programele reparate): corectitudinea exact ca în SIMULARE, v4 ×2,16 față de F32; predicția pentru os-472 scrisă înainte; PREDARE P2zzc**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 258), l-am pus `ocupat`. În hub: **os-470** (22:54, `--atentie-tc0 --atentie-tc0-v4`)
TRECE → punctul 2 al cozii (comparația) are întâietate. Clona locală avea iar ramura despărțită de GitHub; am lucrat pe o ramură
nouă din `origin/g0-g2-fundatie` (ramura veche neatinsă, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| Programele reparate (P2zx) termină | ambele, pe toate seturile; cauza os-467 confirmată | MĂSURAT (OS) |
| dS = modelul / v4 = tc | 86 690 / 86 690 și 138 432 / 138 432 cuvinte; abaterea față de F32 ≤ 2,84·10⁻⁴ | MĂSURAT (OS), = SIMULARE |
| E7 / Z5 (timpul lui tc) | ×1,46 față de F32, prezis ×1,63–2,89 → ~10 % sub bandă | NECONFIRMATĂ (mic) |
| P2zt (v4 față de tc) | ×1,47, prezis ×1,2–1,8 → v4 ×2,16 față de F32 | CONFIRMATĂ |
| 1 bloc pe SM pentru dS, probă și pas | toate trei programele, la treapta proprie și la 64 KiB | PASS (T270, CALCUL) |
| Predicția os-472 | dS în pas 13,4 → 5,9–6,4 ms; pasul lot 6 264–268 ms (~11 490–11 630 simb/s) | NOT TESTED (scrisă înainte) |
| Verificările întregi | format, clippy, **1 335 PASS** (8 ignorate), no_std | PASS |

**Note:** `docs/C-157_OS470.md`, `docs/C-157_P2_COMPARATII.md` (secțiunea os-470), T270. PREDARE
`integration/cyber-universe/C-157_P2zzc_os470.md`. **Nou pentru placă: nimic.** Nicio schimbare de interfață (doar un test nou).

**Următorul pas:** comparațiile `token32` (os-471), os-472 (`--atentie-ds`) și `mm_tc_v5` (P2zzb) când vin; altfel bucla lui v5
(scrierile f16 împerecheate în memoria comună), plan + predicții întâi.

## Sesiunea 258 — 26 noiembrie 2026, ~22:10–23:00 (ora României), în cloud, FĂRĂ placă — **`mm_tc_v5`: `mm_tc_v4` cu blocul de 12 KiB (4 blocuri pe SM la 64 KiB în loc de 2), plan + predicții V1–V8 scrise înainte, compilat și gata de legat în SIMULARE; PREDARE P2zzb**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 257), l-am pus `ocupat`. În hub nu venise nimic nou de comparat (os-470 și
`token32` încă nerulate) → pasul lăsat de 257: plan + predicții pentru `mm_tc_v4` (79 % din pasul #513). Planul urcat **înainte** de
cod (`b36873b`). Clona veche era iar despărțită de GitHub; am lucrat într-o clonă nouă (cea veche neatinsă, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| Unde e timpul | 147 înmulțiri = 1,797 TFLOP pe pas → 8,30 TFLOP/s în pas = 8,29 în proba qkv-513; 17 % din vârful circuitelor speciale | DEDUS (T268) |
| De ce | doar 2 blocuri pe SM la 64 KiB (24 KiB pe bloc, din care 16 doar pentru scrierea finală); placa a dat ×1,81 la 1 → 2 și ×1,43 / ×1,59 la 2 → 4 pe alte programe | DEDUS din MĂSURAT |
| V1 registre / memorie | 128 registre, 0 locală, 12 288 B → 4 blocuri pe SM | PASS (MĂSURAT pe text) |
| V2 bucla | aceleași `hmma` / citiri / conversii / bariere ca v4; 437 instrucțiuni față de 417 (+4,8 %, 20 `mov`) | PARȚIAL |
| V3 finalul | 4 `coopMatStore` în zona de 1 KiB; o barieră pe bloc mai puțin | PASS |
| V4 SIMULARE (T269) | textul buclei = v4; finalul scrie fiecare element o dată (greșeala plantată prinsă); aceiași biți ca `mm_tc` prin procesorul de comenzi; nealiniatele refuzate | PASS (SIMULARE) |
| V5–V8 pe placă | proba qkv-513 1,59–1,94 ms (11,2–13,7 TFLOP/s); pasul #513 lot 6 188–217 ms (~14 200–16 400 simb/s) | NOT TESTED (scrise înainte) |
| Verificările întregi | format, clippy, **1 332 PASS** (8 ignorate), no_std | PASS |

**Note:** `docs/C-157_MM_TC_V5_PLAN.md`. **Nou pentru placă:** programul `mm_tc_v5` (SHA-256
`f34f4f934135b39d4eccb59ef969688864d4bf78938a32eaf23eca594aee23d6`), aceeași lansare ca `mm_tc_v4`, QMD cu 12 KiB.
PREDARE `integration/cyber-universe/C-157_P2zzb_mm-tc-v5.md`. Nicio schimbare incompatibilă (doar adăugări: `nvidia_ga104::mm_tc_v5`,
`gpu_sim::cmdproc::{mm_tc_v5_on_cpu, MM_TC_V5_NEEDS}`).

**Următorul pas:** comparațiile os-470 (dS reparat), `token32` (P2zz) și `mm_tc_v5` (P2zzb) când vin; altfel bucla lui v5
(scrierile f16 împerecheate în memoria comună), plan + predicții întâi.

## Sesiunea 257 — 26 noiembrie 2026, ~21:11–22:10 (ora României), în cloud, FĂRĂ placă — **comparația os-469 (proba atenției pe circuitele speciale la treapta 64 KiB): toate predicțiile pentru pas confirmate, proba prezice acum pasul (v4 / tc16 ×1,21 față de ×1,20 în os-468), a doua dovadă a ocupării fără rezerva de 1 KiB; PREDARE P2zza**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 256), l-am pus `ocupat`. În hub: **os-469** (20:29, rândul `--atentie-tc-64k`
cerut de noi în P2zw punctul 3) necomparat → punctul 2 al cozii, cu întâietate. os-467 reluat și `token32` nu veniseră.
Clona veche era iar despărțită de GitHub; am lucrat într-o clonă nouă a ramurii din GitHub (cea veche neatinsă, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| os-469: aceiași biți la 64 KiB | tc 5/5, tc16 5/5, v4 4/4, v4pf 4/4; gărzi neatinse | CONFIRMATĂ (MĂSURAT) |
| tc16 la 64 KiB | 0,41 ms, prezis ~0,435 (pasul lot 2 × lotul) | CONFIRMATĂ (MĂSURAT) |
| v4 / v4pf la 64 KiB | 0,34 ms (bandă 0,25–0,40); v4pf 0,45 > tc16 | CONFIRMATE (MĂSURAT) |
| proba = pasul | v4 / tc16: ×1,21 la probă, ×1,20 în os-468 | CONFIRMATĂ (DEDUS, T267) |
| ocuparea fără rezerva de 1 KiB (R0) | tc (32 KiB) ×1,67 la 64 KiB = 2 blocuri pe SM, posibil doar fără rezervă | DEDUS (a doua dovadă după os-423) |
| dS la 64 KiB | 1 bloc pe SM sub ambele citiri → rândul 64 KiB nu-l schimbă; estimarea dS în pas coborâtă la ~3–7 ms | DEDUS, încredere mică |
| T267 (calcul os-469) | 4 / 4 | PASS (CALCUL) |
| Verificările întregi | format, clippy, **1 319 PASS** (8 ignorate), no_std | PASS |

**Note:** `docs/C-157_OS469.md`. **Nou pentru placă:** nimic. PREDARE `integration/cyber-universe/C-157_P2zza_os469.md`.
Nimic schimbat în interfața crate-urilor (doar un test și documente).

**Următorul pas:** comparația os-467 reluat (P2zx, dS) și `token32` (P2zz) când vin; altfel plan + predicții pentru
`mm_tc_v4` (79 % din pasul #513 lot 6).

## Sesiunea 256 — 26 noiembrie 2026, ~20:10–20:48 (ora României), în cloud, FĂRĂ placă — **comparația os-468 (v4 în pasul #513 lot 6: aceleași numere, atenția −1,08 ms, pasul neschimbat din deriva plăcii) și predicțiile `token32` la G = 384 / 768, scrise înainte de placă; PREDĂRI P2zy și P2zz**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 255), l-am pus `ocupat`. În hub: **os-468** (raportul 20:03, rândul lot 6 cu
`--atentie-v4`) necomparat → punctul 2 al cozii, cu întâietate. os-467 reluat nu venise. Apoi `token32` (pasul lăsat de 254 / 255).
Clona veche era iar despărțită de GitHub (commit-uri vechi din 24 nov, refăcute între timp pe GitHub); am pus ramura pe
`origin/g0-g2-fundatie`, cea veche păstrată local ca `backup-local-2026-11-24` (nimic șters, nimic urcat din ea).

| Ce | Rezultat | Stare |
|---|---|---|
| os-468: alegerile | 12 × `attn_back_tile_tc16_v4`, 147 × `mm_tc_v4` | CONFIRMATĂ (MĂSURAT) |
| os-468: aceleași numere ca tc16 | 10 / 10 pierderi și norme = os-465 lot 6 (4 zecimale) | CONFIRMATĂ (MĂSURAT) |
| os-468: atenția înapoi în pas | 6 475 → 5 393 µs (−1,08 ms, ×1,20), în banda P2zw | CONFIRMATĂ (MĂSURAT) |
| os-468: pasul întreg mai rapid | +0,28 ms (273,09 ms, 11 256 simb/s) — restul pasului +0,5 % pe programele mari de calcul | NECONFIRMATĂ, explicată (DEDUS: ceasul plăcii) |
| T265 (calcul os-468) | 3 / 3 | PASS (CALCUL) |
| `token32` predicțiile T1–T6 | G = 384: 0,90–1,62 ms (central ~1,26, mai lent); G = 768: 0,92–1,10 ms (central ~1,0) | scrise înainte, NOT TESTED |
| T266 (calcul predicții) | 3 / 3 | PASS (CALCUL) |
| Verificările întregi | format, clippy, **1 315 PASS** (8 ignorate), no_std | PASS |

**Note:** `docs/C-157_OS468.md`, `docs/C-157_TOKEN32_PREDICTII.md`. **Nou pentru placă:** nimic în P2zy; în P2zz programul
`token32` (existent din sesiunea 239), o lansare pe simbol, sub `--token32` oprit implicit. PREDĂRI:
`integration/cyber-universe/C-157_P2zy_os468.md`, `integration/cyber-universe/C-157_P2zz_token32-pe-placa.md`. Nimic schimbat în
interfața crate-urilor (doar teste și documente).

**Următorul pas:** comparația os-467 reluat (P2zx) când vine; comparația `token32` (P2zz) când vine; altfel, cu atenția
dQKV la 2 % din pas, următorul câștig mare e în `mm_tc_v4` (79 % din pasul #513 lot 6) — plan + predicții întâi.

## Sesiunea 255 — 26 noiembrie 2026, ~19:12–20:10 (ora României), în cloud, FĂRĂ placă — **os-467: de ce `attn_back_tile0_tc` nu a terminat pe placă (scrieri de 64 de biți nealiniate în memoria partajată, nu bariera), programele reparate (rânduri de 68) și verificarea nouă a programelor; PREDARE P2zx**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 254), l-am pus `ocupat`. În hub: **os-467 NU A TERMINAT** (18:41, setul 0,
„ultima înregistrare = 0x0”, placa revenită) cu cererea OS-ului „de ce, și o verificare în simulare” → punctul 2 al cozii, cu
întâietate. Planul și predicțiile Z1–Z5 urcate înainte de cod (`2603166`), corectura 66 → 68 tot înainte de codul programelor.
Nota: `docs/C-157_OS467_ATTN0_TC_BLOCAJ.md`. Clona veche era iar despărțită de GitHub; am lucrat pe ramura din GitHub
(HEAD detașat pe `origin/g0-g2-fundatie`, ramura locală veche neatinsă, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| Cauza os-467 | `coopMatStore` cu rânduri de 65 `float` → 8 `st.shared.b64`, jumătate la adrese `4 mod 8` (nealiniate); barierele toate în blocuri uniforme | DEDUS (listarea NAK) |
| Z1 regula pasului (74 de programe) | refuză exact `attn_back_tile0_tc` și `_v4`; după reparație 0; plantat → prins | PASS (verificare pe procesor) |
| Z2 regula barierelor | 13 / 13 listări NAK 26.3.1 curate; plantat → prins; la NAK 25.0.7 nu dovedește nimic (11 listări nemarcate, rulate bine pe placă) | PASS (cu limita scrisă) |
| Z3 programele noi | 56 registre, 33 792 B partajați, 16 `hmma`, rânduri de 272 B, 0 locală / vărsări | CONFIRMATĂ (listarea NAK) |
| Z4 aceiași biți | toate testele vechi trec cu doar constantele noi | PASS (SIMULARE) |
| Z5 pe placă | termină; timp ≤ ~5 % peste E7 | NOT TESTED |
| Verificările întregi | format, clippy, **1 309 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** adăugări — `program_lint::{coopmat_shared_strides, barriers_outside_uniform, StrideFinding}`,
`attn_back_tile0_tc::DP_ROW`. Valori schimbate (nume neschimbate): octeții / SHA-256 / `SHARED.bytes` (33 024 → 33 792) ale
`attn_back_tile0_tc` și `attn_back_tile0_tc_v4`, `gpu_sim::cmdproc::ATTN_BACK_TILE0_TC_NEEDS`. **Nou pentru placă:** aceleași
două programe, recompilate. PREDARE `integration/cyber-universe/C-157_P2zx_os467-attn0-tc-reparat.md` (același rând ca os-467).

**Următorul pas:** comparația os-467 reluat când vine; altfel `token32` la G = 384 (predicții întâi), sub opțiune oprită implicit;
comparațiile P2zs / P2zt / P2zu / P2zv și rândul lot 6 când vin.

## Sesiunea 254 — 26 noiembrie 2026, ~17:11–18:10 (ora României), în cloud, FĂRĂ placă — **comparațiile os-462 și os-465 (C-157 punctul 2): tc16 în pas −6,7 ms (prezis 2,2–4,0, cauza = treapta probei), v4 ×1,67 (în bandă, v4pf tăiat), bariera largă W1–W5 confirmate, G = 384 ales pentru `token32`; PREDARE P2zw**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 253), l-am pus `ocupat`. În hub apăruseră **două teste noi pe placă**
necomparate: os-462 (16:30) și os-465 (16:58) → punctul 2 al cozii, cu întâietate. Clona veche era iar despărțită de GitHub;
am lucrat într-o clonă nouă a ramurii din GitHub (cea veche neatinsă). Nota: `docs/C-157_OS462_OS465.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| os-462: oracolul mixt cu tc16 în pas | ACELEAȘI NUMERE (pașii 1–6) | PASS (MĂSURAT pe placă de OS) |
| os-462: câștigul tc16 în pas | −6,66 ms (prezis 2,2–4,0) — predicție GREȘITĂ; cauza: proba la 1 bloc pe SM, pasul la 3–4 (T264) | explicat (DEDUS) |
| os-465 V6: v4 / v4pf = tc16 | bit cu bit, 4 / 4 seturi aliniate | CONFIRMATĂ (MĂSURAT) |
| os-465 V7: v4 la `atentie-513-b4` | 0,52 ms (bandă 0,35–0,55); v4pf 0,64 — tăiat | CONFIRMATĂ (MĂSURAT) |
| os-465 W1–W5: bariera G = 384 / 768 | TREC; 2,03 / 3,11 µs | CONFIRMATE (MĂSURAT) |
| W6 | G = 384 ales (plafon ~0,16 ms pe simbol); G = 768 tăiat | DEDUS |
| Rândul lot 6 sărit | ordinea opțiunilor (`--atentie-tc16` după `--doua-locuri`), citit în codul OS | DEDUS, de confirmat de OS |
| T264 (calcul pe procesor) | 4 / 4 | PASS (CALCUL) |
| Verificările întregi | format, clippy, **1 301 PASS** (8 ignorate), no_std | PASS |

**Nou pentru placă:** nimic. PREDARE `integration/cyber-universe/C-157_P2zw_os462-os465.md` (rândul corect, doar v4 în P2zv,
opțional proba atenției la 64 KiB).

**Următorul pas:** `token32` la G = 384 (predicții întâi: înmulțirile generării cu 8 warp-uri pe SM), sub opțiune oprită
implicit; comparațiile P2zs / P2zt / P2zu / P2zv și rândul lot 6 când vin.

## Sesiunea 253 — 26 noiembrie 2026, ~16:11–16:55 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile_tc16_v4` / `_v4pf` legate în pasul mixt rapid: varianta rapidă aleasă singură pe formele aliniate, aceiași biți ca tc16 (SIMULARE, T263); PREDARE P2zv**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 252), l-am pus `ocupat`. Niciun test nou pe placă în hub (os-465 cu P2zq /
P2zr încă în CI la OS) → punctul lăsat de sesiunea 252: legarea variantei rapide a programului al doilea, pregătită pentru
**ambele** variante, ca OS-ul să încarce câștigătoarea P2zq fără să mai aștepte. Planul și predicțiile W1–W7 urcate înainte de cod
(`a922bab`), nota `docs/C-157_ATTN_BACK_TC16_V4_LEGAT.md`. Clona locală era iar despărțită de GitHub (50 / 50 de commit-uri, o
ramură veche); am lucrat pe ramura din GitHub (cea veche păstrată local ca `backup-local-vechi`, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| W1 fără varianta rapidă = attn3 octet cu octet | mini și #513 lot 2 | PASS (SIMULARE) |
| W2 mini cu tc16 + v4 / + v4pf | 2 × `AttnTc16V4` / `AttnTc16V4pf`; aceeași zonă; 4 octeți diferiți (adresa + registrele 72 / 104) | PASS (SIMULARE) |
| W3 antrenarea mini 5 pași | v4 = v4pf = tc16, 2 301 760 de valori aceiași biți (și cu tc16 neîncărcat) | PASS (SIMULARE) |
| W4 lista #513 lot 2 | 12 rapide + 12 `Attn0Tc` + 147 `mm_tc_v4`; grila [8, 12, 2]; QMD-ul diferă de tc16 în ≤ 10 octeți | PASS (SIMULARE) |
| W5 forma nealiniată | cade pe tc16; doar rapidă → refuz; adresă greșită → refuz; QMD mutat de mână pe v4 → înlocuitorul refuză | PASS (SIMULARE) |
| W6 prin RAM | fără rapidă = attn3 octet cu octet; cu rapidă aceleași alegeri | PASS (SIMULARE) |
| W7 timpul pe placă | cât arată P2zq | NOT TESTED |
| Verificările întregi | format, clippy, **1 297 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** doar adăugări — `train_step::{AttnTcFast, TcPick::AttnTc16V4, TcPick::AttnTc16V4pf, pack_mixed_fast_attn4}`,
`batch_ram::pack_mixed_fast_via_ram_attn4`; `pack_mixed_fast_attn3` / `pack_mixed_fast_via_ram_attn3` cheamă acum varianta 4 cu
`None` (aceiași octeți). Cele două variante noi în `TcPick` strică doar un `match` complet; OS-ul folosește liste explicite și
`matches!` (verificat azi în `gpu_i14.rs`). Nou pentru placă: nimic față de P2zq. PREDARE
`integration/cyber-universe/C-157_P2zv_attn-tc16-v4-legat.md` (de folosit doar după ce P2zq trece pe placă).

**Următorul pas:** comparațiile când vin (P2zq tc16 / v4 / v4pf, P2zr proba largă, P2zs + P2zt atenția dS pe circuite); după
P2zr: `token32` la G ales. Fără rezultate noi, pe firul atenției pe circuite nu mai e legare de făcut fără placă.

## Sesiunea 252 — 26 noiembrie 2026, ~15:10–15:45 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile0_tc_v4` legat în pasul mixt rapid: v4 ales singur pe formele aliniate, aceiași biți ca tc (SIMULARE, T262); PREDARE P2zu**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 251), l-am pus `ocupat`. Niciun test nou pe placă în hub de la 11:13 →
punctul lăsat de sesiunea 251 (legarea lui `attn_back_tile0_tc_v4`, gata pentru când vine P2zt). Planul și predicțiile V1–V7
urcate înainte de cod (`140df52`), nota `docs/C-157_ATTN_BACK0_TC_V4_LEGAT.md`. Clona locală era iar pe un HEAD detașat, cu o
ramură locală veche; am lucrat pe ramura refăcută din GitHub (ramura veche păstrată local ca `old-local-196`, nimic șters).

| Ce | Rezultat | Stare |
|---|---|---|
| V1 fără v4 = attn2 octet cu octet | mini și #513 lot 2 | PASS (SIMULARE) |
| V2 mini cu ambele încărcate | 2 × `Attn0TcV4`; zona la fel de lungă; 2 octeți diferiți, doar adresa programului | PASS (SIMULARE) |
| V3 antrenarea mini 5 pași, v4 față de tc | 2 301 760 de valori aceiași biți (și cu doar v4 încărcat) | PASS (SIMULARE) |
| V4 lista #513 lot 2 | 12 `Attn0TcV4` + 12 `AttnTc16` + 147 `mm_tc_v4`; QMD v4, 56 registre, [8, 12, 2] | PASS (SIMULARE) |
| V5 forma nealiniată | cade pe tc; doar v4 → refuz; v4 nealiniat → refuz; QMD mutat de mână pe v4 → înlocuitorul refuză | PASS (SIMULARE) |
| V6 prin RAM | v4 = 0 = attn2 octet cu octet; cu v4 aceleași alegeri | PASS (SIMULARE) |
| V7 timpul pe placă (×1,2–1,8 pe dS) | — | NOT TESTED |
| Verificările întregi | format, clippy, **1 291 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** doar adăugări — `train_step::{Attn0Programs, TcPick::Attn0TcV4, pack_mixed_fast_attn3}`,
`batch_ram::pack_mixed_fast_via_ram_attn3`; `pack_mixed_fast_attn2` / `pack_mixed_fast_via_ram_attn2` cheamă acum varianta 3 cu
`v4 = 0` (aceiași octeți). Varianta nouă în `TcPick` strică doar un `match` complet; OS-ul folosește `TcPick` cu liste explicite
(`fast_picks_text`) și `matches!` (verificat azi). Nou pentru placă: nimic față de P2zt. PREDARE
`integration/cyber-universe/C-157_P2zu_attn0-tc-v4-legat.md` (de folosit doar după ce P2zt trece pe placă).

**Următorul pas:** comparațiile când vin (P2zq tc16 / v4 / v4pf, P2zr proba largă, P2zs + P2zt atenția dS pe circuite);
altfel varianta câștigătoare v4 / v4pf a programului al doilea legată la fel (alegere pe formă, după P2zq); după P2zr: `token32` la G ales.

## Sesiunea 251 — 26 noiembrie 2026, ~14:11–15:05 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile0_tc_v4`: dS al atenției (dP pe f16) cu citiri și scrieri de 128 de biți, aceiași biți ca `attn_back_tile0_tc` în SIMULARE (T261); PREDARE P2zt**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 250), l-am pus `ocupat`. Niciun test nou pe placă în hub de la 11:13 →
punctul lăsat de sesiunea 250 (citirile de 128 de biți pentru `attn_back_tile0_tc`). Planul și predicțiile U1–U8 urcate
înainte de cod (`36a7b52`), nota `docs/C-157_ATTN_BACK0_TC_V4.md`. Clona locală a ramurii era iar veche și fără istorie
comună cu GitHub: am lucrat pe o ramură locală nouă din GitHub (nimic șters, nimic rescris). Unealta NAK 2 (Mesa 26.3.1)
construită din nou; `attn_back_tile0_tc` iese identic (`95fc392e…`).

| Ce | Rezultat | Stare |
|---|---|---|
| U1 citiri / scrieri globale | 28 `ld.global.b128` + 16 `st.global.b128`, nicio altă citire / scriere globală (tc: 88 + 64 scalare) | CONFIRMATĂ (listarea NAK) |
| U2 registre | **56** (prezis 64–88: GREȘIT, în bine — cât tc); 0 locală, 0 vărsări, aceleași 16 `hmma` și 8 `ffma.ftz` | GREȘITĂ (în bine) |
| U3 blocuri pe SM la 64 KiB | 1 (memoria partajată 33 024 B e limita, ca tc) | DEDUS |
| U4 citirile fir cu fir = ale lui tc în memoria partajată | 6 forme mici + #513 (capetele 0 și 11), NaN peste diagonală, ≤ 3 numere peste ea, 2 greșeli plantate prinse | PASS (SIMULARE) |
| U5 scrierea dP + trecerea a doua fir cu fir | dS final = al lui tc bit cu bit pe 6 forme; scrieri doar în rândurile blocului, `j < T`; greșeala plantată prinsă | PASS (SIMULARE) |
| U6 prin procesorul de comenzi | v4 = tc bit cu bit pe 6 forme; T 130, d 6, adrese nealiniate refuzate fără scriere; 5 / 6 seturi ale probei | PASS (SIMULARE) |
| U7–U8 pe placă (aceleași cuvinte; ×1,2–1,8 la `atentie-513-b4`) | — | NOT TESTED |
| Verificările întregi | format, clippy, **1 285 PASS** (8 ignorate), no_std (ținta instalată din nou în cloud) | PASS |

**Ce e nou:** doar adăugări — `nvidia_ga104::attn_back_tile0_tc_v4` (program, `fits`, `fits_cbuf`, `cbuf`, `grid`),
`gpu_sim::cmdproc::{attn_back_tile0_tc_v4_on_cpu, ATTN_BACK_TILE0_TC_V4_NEEDS}`, `tools/nak/attn_back_tile0_tc_v4.comp`, intrarea
în `tools/nak/build2.sh`. Nicio schimbare de interfață. Nou pentru placă: programul `attn_back_tile0_tc_v4` (SHA-256
`5d5eb75d…72d4`), doar în proba „vechi lângă nou”. PREDARE `integration/cyber-universe/C-157_P2zt_attn0-tc-v4.md`.

**Următorul pas:** comparațiile când vin (P2zq tc16 / v4 / v4pf, P2zr proba largă, P2zs + P2zt atenția dS pe circuite);
altfel varianta câștigătoare v4 / v4pf legată în pas (după P2zq) sau `attn_back_tile0_tc_v4` legat (după P2zt); după P2zr:
`token32` la G ales.

## Sesiunea 250 — 26 noiembrie 2026, ~13:10–14:00 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile0_tc` legat în pasul mixt rapid: ambele programe „înapoi” ale atenției pot merge pe circuitele speciale (SIMULARE, T260); PREDARE P2zs**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 249), l-am pus `ocupat`. Niciun test nou pe placă în hub de la 12:50 →
punctul lăsat de sesiunea 249. Planul și predicțiile F1–F7 urcate înainte de cod (`f72a6db`), nota `docs/C-157_ATTN_BACK0_TC_LEGAT.md`.
Clona locală era iar pe un HEAD detașat; am lucrat pe ramura locală refăcută din GitHub (nimic șters, nimic rescris).

| Ce | Rezultat | Stare |
|---|---|---|
| F1 înlocuitorul `attn_back_tile0_tc_on_cpu` = `back0_model` | 6 forme, 1 159 591 de elemente dS aceiași biți; în afara grilei neatins; refuzurile | PASS (SIMULARE) |
| F2 drumul pe lista mini (`attn0_tc_list`, `pack_mixed_fast_attn2`) | o lansare pe strat; adresa 0 = vechiul octet cu octet; se compune cu `attn_tc_list` | PASS (SIMULARE) |
| F3 antrenarea mini, ambele programe pe circuite față de F32 | pierderi 3,9·10⁻⁶, gradient 1,94·10⁻⁴ (prezis 2–8·10⁻⁴: **GREȘITĂ**, chiar sub), greutăți 4,1·10⁻⁴ (< 1·10⁻³) | PASS (SIMULARE; predicția pe jumătate) |
| F4 lista #513 lot 2 | 12 `Attn0Tc` + 12 `AttnTc16` + 147 `mm_tc_v4`, zona + 43 008 B, QMD 56 registre, grila [8, 12, 2] | PASS (SIMULARE) |
| F5 greșelile plantate | toate refuzate (inclusiv argumentele lăsate la 0x28) | PASS (SIMULARE) |
| F6 blocuri pe SM la 64 KiB | 1 (ca `attn_back_tile0_3`) | DEDUS |
| G1 prin RAM (`pack_mixed_fast_via_ram_attn2`) | adresa 0 = vechiul; alegerile ca fără RAM | PASS (SIMULARE) |
| F7 timpul pe placă (5,2 → ~1,8–3,2 ms pe pas) | — | NOT TESTED |
| Verificările întregi | format, clippy, **1 276 PASS** (8 ignorate), no_std (ținta instalată din nou în cloud) | PASS |

**Ce e nou:** doar adăugări — `gpu_sim::cmdproc::{attn_back_tile0_tc_on_cpu, ATTN_BACK_TILE0_TC_NEEDS}`,
`train_step::{MixedLaunch::Attn0Tc, attn0_tc_list, TcPick::Attn0Tc, pack_mixed_fast_attn2}`, `batch_ram::pack_mixed_fast_via_ram_attn2`.
Variantele noi în `MixedLaunch` / `TcPick` strică doar un `match` complet (am completat unul într-un test de-al nostru); OS-ul
le folosește doar cu `matches!` (verificat azi). Nou pentru placă: programul `attn_back_tile0_tc` (exista din sesiunea 245), predat acum.
PREDARE `integration/cyber-universe/C-157_P2zs_attn0-tc.md`: întâi proba vechi lângă nou, apoi opțiunea în pas.

**Următorul pas:** comparațiile când vin (proba P2zq tc16 / v4 / v4pf, proba largă P2zr, P2zs); altfel varianta câștigătoare
v4 / v4pf legată (după P2zq) sau `attn_back_tile0_tc` cu citiri de 128 de biți (aceeași lecție ca v4); după P2zr: `token32` la G ales.

## Sesiunea 249 — 26 noiembrie 2026, ~12:12–12:55 (ora României), în cloud, FĂRĂ placă — **os-459 comparat: proba barierei pe toată placa TRECE, 1,13 µs (B1–B5 toate confirmate); predicțiile W1–W6 pentru proba largă (G = 384 / 768); PREDARE P2zr**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 248), l-am pus `ocupat`. os-459 a venit în hub → comparația are întâietate.
Comparația și predicțiile pentru pasul următor urcate înainte de test (`57365c7`), nota `docs/C-157_OS459_BARIERA.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| os-459 bariera G = 48 / 96 (MĂSURAT de OS) | TRECE ambele, contoarele 48 048 / 96 096, 0 cuvinte vechi; 48 SM-uri citite corect | CONFIRMAT pe placă |
| B1–B2 (termină, contorul corect) | exact | CONFIRMATE |
| B3 o barieră 1–3 µs | 1 126 ns | CONFIRMATĂ |
| B4 la 96 mai scumpă, sub ×2 | 1 143 ns (×1,015) | CONFIRMATĂ (abia) |
| B5 / aritmetica generării | 87 de bariere ≈ 0,10 ms față de ~0,34 ms porniri azi (88 de lansări) — dar la G = 48 prea puține warp-uri pe SM | DEDUS |
| T259 cifrele os-459 prin `barrier_ns` / `judge` + proba largă G = 384 / 768 | trece | PASS (cifre MĂSURATE; proba largă SIMULARE) |
| W1–W6 proba largă pe placă | — | NOT TESTED (predicții scrise înainte) |
| Verificările întregi | format, clippy, **1 269 PASS** (8 ignorate), no_std (ținta instalată din nou în cloud) | PASS |

**Ce e nou:** doar un test (T259) și documente. Nimic nou pentru placă, nicio schimbare de interfață. PREDARE
`integration/cyber-universe/C-157_P2zr_bariera-larga.md`: `test-placa --bariera-larga`, G din `groups_for_wide_sms(48, 8 / 16)`
(nu `groups_for_wide`, care refuză mereu).

**Următorul pas:** comparațiile când vin (proba P2zq tc16 / v4 / v4pf, proba largă P2zr); altfel `attn_back_tile0_tc` legat în
pasul mixt rapid (gpu-sim + opțiunea), apoi varianta câștigătoare v4 / v4pf legată; după proba largă: `token32` la G ales (dacă W6 o permite).

## Sesiunea 248 — 26 noiembrie 2026, ~11:11–12:15 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile_tc16_v4` și `_v4pf`: atenția înapoi f16 cu citiri de 128 de biți (5 în zbor în loc de 2), aceiași biți ca tc16 în SIMULARE; PREDARE P2zq**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 247), l-am pus `ocupat`. Niciun test nou pe placă în hub (os-458 nu e încă) →
punctul lăsat de sesiunea 247. Planul și predicțiile V1–V7 urcate înainte de cod (`d512aca`), nota `docs/C-157_ATTN_BACK_TC16_V4.md`.
Clona locală a ramurii era iar veche și divergentă: am lucrat pe o ramură locală nouă din GitHub (nimic șters, nimic rescris).
Unealta NAK 2 (Mesa 26.3.1) construită din nou; `attn_back_tile_tc16` iese identic (`8cbbab7e…`).

| Ce | Rezultat | Stare |
|---|---|---|
| Compilarea (descoperire) | o alegere între citiri devenise ramificare → NAK aștepta toate citirile la ea (tot 2 în zbor); mutată înaintea citirilor → **5 în zbor** | PASS (compilare) |
| `attn_back_tile_tc16_v4` | 8 `ld.global.128`, **72 registre** (3 blocuri / SM, ca tc16), 16 KiB, 0 locală, SHA `b19c8451…` | PASS (compilare) / NOT TESTED pe placă |
| `attn_back_tile_tc16_v4pf` (+ placa următoare citită înainte) | 16 `ld.global.128`, **104 registre** (2 blocuri / SM), SHA `3ba898a9…` | PASS (compilare) / NOT TESTED pe placă |
| V1 16 citiri de 128 de biți | v4pf 16, v4 8 | CONFIRMATĂ (v4pf) |
| V2 72–96 registre | v4pf 104 | GREȘITĂ (de aici varianta v4 cu 72) |
| V4 aceleași valori în memoria partajată ca tc16, vectori aliniați și în buffer | 6 forme + #513, NaN peste diagonală, 2 greșeli plantate prinse | PASS (SIMULARE, T258) |
| V5 aceiași biți prin procesorul de comenzi; nealiniatele refuzate | v4 = v4pf = tc16 pe 6 forme; T 130 / d 6 / adrese + 4 refuzate fără scriere; proba OS: 5 / 6 seturi încap | PASS (SIMULARE, T258) |
| V6–V7 aceleași cuvinte și timpul pe placă (prezis 0,35–0,55 ms la b4 față de 0,87) | — | NOT TESTED |
| Verificările întregi | `tools/check.sh`: format, clippy, **1 268 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** doar adăugări — `nvidia_ga104::attn_back_tile_tc16_v4` (`fits`, `fits_cbuf`, `cbuf`, `grid`, `shape_ok`, constantele),
`nvidia_ga104::attn_back_tile_tc16_v4pf` (la fel), în `gpu-sim` `attn_back_tile_tc16_v4{,pf}_on_cpu` + `ATTN_BACK_TILE_TC16_V4{,PF}_NEEDS`.
Nou pentru placă: cele două programe, lansate numai când `fits`. PREDARE `integration/cyber-universe/C-157_P2zq_attn-tc16-v4.md`
(proba „vechi lângă nou”: tc16 / v4 / v4pf, cuvintele și timpul).

**Următorul pas:** comparațiile când vin (os-458 bariera, proba P2zq); altfel `attn_back_tile0_tc` legat în pasul mixt rapid
(gpu-sim + opțiunea), cu aceeași lecție (alegerile uniforme scoase dintre citiri), apoi varianta câștigătoare v4 / v4pf legată.

## Sesiunea 247 — 26 noiembrie 2026, ~10:14–11:05 (ora României), în cloud, FĂRĂ placă — **comparația os-457 (atenția înapoi pe circuitele f16): corectitudinea = modelul pe toate cifrele; viteza sub predicție (o greșeală de formă a noastră + ~8 așteptări de citiri pe pas de placă); PREDARE P2zp**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 246), l-am pus `ocupat`. os-457 a venit în hub → comparația are întâietate.
Predicțiile R1–R3 urcate înainte de test (`19358ab`), nota `docs/C-157_P2_OS457_ATTN_TC.md`. Clona locală a ramurii era iar veche și
divergentă: am lucrat pe ramura din GitHub (nimic șters, nimic rescris pe GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| os-457 corectitudinea (MĂSURAT de OS) | 4 / 5 în margine (vechea), tc16 = tc 5 / 5, abaterea ≤ 3,02·10⁻⁴ — ca SIMULAREA | CONFIRMAT pe placă |
| R1 abaterea față de F32, model vs placă | 5 / 5 aceleași cifre | PASS (SIMULARE) |
| R2 cel mai rău ‰, model vs placă | 4 / 4 identic; `ascutit` același element, valoare, referință, margine | PASS (SIMULARE) |
| R3 marginea nouă (`judge_nominal`) | 5 / 5 | PASS (SIMULARE); pe placă DEDUS |
| os-457 viteza la b4 | tc16 0,87 / tc 1,16 / `_3` 1,59 ms; prezis (corectat la lotul 4) 0,40–0,75 | SUB PREDICȚIE |
| Cauza vitezei | greșeala de formă în rândul nostru (lotul 2 lângă b4) + ~8 așteptări de citiri pe pas de placă (~8–14 µs / pas) | DEDUS |
| Verificările întregi | `tools/check.sh`: format, clippy, **1 256 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** doar un test (T257) și documente. Nimic nou pentru placă, nicio schimbare de interfață. PREDARE
`integration/cyber-universe/C-157_P2zp_os457.md`: rândul cu marginea nouă (P2zo) + tc16 se poate lega deja în pasul mixt (DEDUS
~2,2–4,0 ms câștig pe pas).

**Următorul pas:** `attn_back_tile_tc16_v4` (citiri de 128 de biți + placa următoare citită peste produse, aceiași biți ca tc16;
predicții scrise înainte de cod), apoi `attn_back_tile0_tc` legat în pasul mixt. Dacă vin rezultate de pe placă (os-458 bariera), au întâietate.

## Sesiunea 246 — 26 noiembrie 2026, ~09:10–10:15 (ora României), în cloud, FĂRĂ placă — **răspunsul la nota OS din P6-227: setul `ascutit` iese din marginea `mm_tc` din cauza valorilor f16 subnormale; marginea „pe exponentul nominal” adăugată; T256 în SIMULARE; PREDARE P2zo**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 245), l-am pus `ocupat`. Niciun test nou pe placă în hub. OS-ul (P6-227) a scris
o predicție ratată pentru noi: setul `ascutit` al probei `--atentie-tc` iese din margine chiar cu modelul nostru. Cauza, planul și
predicțiile S1–S7 urcate înainte de cod (`e874196`), nota `docs/C-157_ATTN_TC_SUBNORMALE.md`.

| Ce | Rezultat | Stare |
|---|---|---|
| S1 reproducerea | elementul 394, 3,0900992·10⁻⁷ / 3,0901583·10⁻⁷ / marginea 3,647·10⁻¹² — aceleași cifre ca OS-ul | PASS (SIMULARE) |
| S2 cauza | elementul citește o valoare f16 subnormală; sumatorul os-335 aliniază după exponentul nominal (−14) | PASS (SIMULARE) |
| S3–S4 marginea nouă (`mm_tc::margin_nominal`, `attn_tc::judge_nominal`) | 5 / 5 seturi în margine (`ascutit` 46 ‰), celelalte identic cu vechea | PASS (SIMULARE) |
| S5 greșeli plantate | 3 / 3 prinse; „fără mască” se vede doar cu valori deasupra diagonalei (cu 0,5: prinsă) | PASS pe jumătate |
| S6 scara 2¹⁴ în probă | și vechea margine trece (796 ‰) — preziceam că nu | GREȘITĂ (predicția) |
| S7 fără subnormale | marginea nouă = vechea bit cu bit | PASS |
| dP al `attn_back_tile0_tc` pe cele 5 seturi | ambele margini identice (21–40 ‰) | PASS (SIMULARE) |
| Verificările întregi | format, clippy, **1 255 PASS** (8 ignorate), no_std | PASS |

**Ce e nou:** doar adăugări în `gpu-compute` (`mm_tc::{margin_nominal, judge_nominal, reads_subnormal}`,
`attn_tc::{judge_nominal, judge_dp_nominal}`); `judge` / `judge_dp` neschimbate. Nimic nou pentru placă. PREDARE
`integration/cyber-universe/C-157_P2zo_subnormale.md`: OS-ul scrie și verdictul cu marginea nouă lângă cel vechi.
**Cinste:** marginea nouă e scrisă DUPĂ ratare (corectură, nu predicție); vechiul verdict rămâne raportat.

**Următorul pas:** `attn_back_tile0_tc` legat în pasul mixt rapid (gpu-sim + opțiunea + antrenarea mini în SIMULARE), apoi PREDARE.
Dacă vin rezultate de pe placă (os-451, os-456 bariera, os-457 P2zm), comparațiile au întâietate.

## Sesiunea 245 — 26 noiembrie 2026, ~07:14–08:25 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile0_tc`: dP = dO·Vᵀ pe circuitele speciale (f16), dot și dS rămân F32 ca azi; modelul pe procesor + judecata + programul compilat; T254 în SIMULARE; încă nelegat, nicio PREDARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 244), l-am pus `ocupat`. Niciun test nou pe placă în hub (os-445/447/449/451/456,
P2zm fără rezultat) → punctul lăsat de sesiunea 244 (atenția înainte / dS pe circuitele speciale). Am ales `attn_back_tile0_3` (dS),
fiindcă studiul 242 îl dă cel mai încet pe FLOP. Planul și predicțiile E1–E7 urcate înainte de cod (`57b4079`), nota
`docs/C-157_ATTN_BACK0_TC.md`. Clona locală a ramurii era veche și divergentă: am lucrat pe o ramură locală nouă din GitHub (nimic șters).
Unealta NAK 2 (Mesa 26.3.1) construită din nou; `mm_tc_v4` și `attn_back_tile_tc16` ies identic.

| Ce | Rezultat | Stare |
|---|---|---|
| E1 aceiași biți | dP în ordinea programului = `mm_tc::model` (6 forme, 136 579 elemente); coada F32 cu dP-ul de azi = dS-ul de azi bit cu bit | PASS (SIMULARE) |
| E2 margine | dP `InMargine` pe 7 forme, cel mai rău 74 ‰ (#513: 32 ‰) | PASS (SIMULARE) |
| E3 față de F32 (#513) | dP 2,98·10⁻⁴, dS 3,01·10⁻⁴ (prezis dS > dP — nu, sunt egale) | PASS pe jumătate (SIMULARE) |
| E4 ambele programe înapoi pe circuite | dQ 4,25·10⁻⁴, dK 4,19·10⁻⁴, dV = B3 bit cu bit | PASS (SIMULARE) |
| E5 greșeli plantate | NaN peste diagonală: aceiași biți; V netranspus / masca uitată prinse; fără scară 2,95·10⁻³ (prezis ≥ 1·10⁻², GREȘIT) | PASS pe jumătate (SIMULARE) |
| E6 programul | COMPILAT (NAK 26.3.1): 56 registre, 0 memorie locală, 16 `hmma`, 8 `ffma.ftz` doar în `dot`, 33 024 B partajată, cbuf la 0x700, SHA `95fc392e…` | PASS (compilare) / NOT TESTED pe placă |
| E7 timpul | prezis 5,2 → ~1,8–3,2 ms (DEDUS) | NOT TESTED |
| Verificările întregi | `tools/check.sh`: format, clippy, **1 245 PASS** (8 ignorate), no_std | PASS |

**Partea a doua (~08:00–08:22): os-456 a venit în hub → comparația are întâietate** (`docs/C-157_P2_OS456_SM.md`). Profilul pasului
a ieșit cum prezisesem (`mm_tc_v4` 73,6 ms față de ~73; atenția 20,5 față de 20,6). **Proba barierei oprită de OS: a citit 84 de SM-uri,
placa are 48 — greșeala era în codul nostru**: `LITTER_*` sunt maximele de proiect (7 × 6 × 2), iar `grid_barrier` / `kronos_token` le
foloseau ca număr de SM-uri (simularea avea 6 / 4 / 2 = 48, de aceea testele n-au prins). Reparat prin adăugare: `rmapi::{GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT,
GrCounts, parse_gr_counts}`, `user_space::query_gr_counts`, `grid_barrier::{groups_for_sms, groups_for_wide_sms}`,
`kronos_token::{token32_groups_for_sms, groups_for_sms}`, `fake_rm::SIM_GR_TPC_COUNT`. **Schimbare de comportament (fail-closed):**
`grid_barrier::groups_for_wide` și `kronos_token::token32_groups_for` refuză acum mereu (ar fi putut bloca placa: 84 × 16 = 1 344 > 768
grupuri care încap); OS-ul nu le folosea. T255 (3 teste) + T249 actualizat: PASS; `tools/check.sh` întreg: **1 249 PASS** (8 ignorate). PREDARE `C-157_P2zn_numarul-de-SM.md`.
Pe placă: NOT TESTED (predicție: indexul 9 = 24 TPC → 48 SM).

**Următorul pas:** înlocuitorul `attn_back_tile0_tc` în `gpu-sim` + opțiunea în pasul mixt rapid (lansările `attn_back_tile0_3` → `attn_back_tile0_tc`,
ca `attn_tc_list`) + antrenarea mini în SIMULARE cu ambele programe înapoi pe circuite, apoi PREDARE. Dacă vin rezultate de pe placă
(os-451, P2zm), comparațiile lor au întâietate.

## Sesiunea 244 — 26 noiembrie 2026, ~06:10–07:00 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile_tc` legat în pasul mixt rapid (în spatele unei alegeri a OS-ului) + înlocuitorul din `gpu-sim` + varianta `attn_back_tile_tc16` (16 KiB); găsită și reparată o greșeală de cbuf (argumentele la 0x700); PREDARE către OS (nota P2zm)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 243), l-am pus `ocupat`. Niciun test nou pe placă (os-445, os-447, os-449, os-451
fără rezultat) → punctul lăsat de sesiunea 243. Predicțiile C1–C6 urcate înainte de teste (`8853a1a`). Clona locală veche era rămasă
în urmă: am lucrat într-o clonă nouă a ramurii (nimic șters, nimic rescris pe GitHub). Unealta NAK 2 (Mesa 26.3.1) construită din nou
(a lipsit `LLVMSPIRVLib` la prima încercare, instalat); `attn_back_tile_tc` și `mm_tc_v4` au ieșit identic.

| Ce | Rezultat | Stare |
|---|---|---|
| Greșeala din nota 243 | programul citește argumentele la **0x700** (cbuf 0x800), nu la 0x28; reparat `attn_back_tile_tc::{PUSH_BASE, CBUF_BYTES, cbuf, cbuf_from_f32}` + test pe toate citirile `c[0x0]` din dump | REPARAT (nimic nu fusese predat) |
| `gpu_sim::cmdproc::attn_back_tile_tc_on_cpu` / `_tc16_on_cpu` + `NEEDS` | înlocuitorii pe procesor = `attn_tc::model` (IPOTEZĂ, sumatorul os-335) | ADĂUGAT |
| `train_step::{MixedLaunch::AttnTc, attn_tc_list, AttnTcProgram, pack_mixed_fast_attn, TcPick::AttnTc/AttnTc16}`, `batch_ram::pack_mixed_fast_via_ram_attn` | opțiunea în pasul mixt rapid; vechile packere aceiași octeți | ADĂUGAT (doar adăugări) |
| `tools/nak/attn_back_tile_tc16.comp` + `nvidia_ga104::attn_back_tile_tc16` | aceeași aritmetică în 16 KiB; 48 registre, 0 memorie locală, 4 `hmma`, 0 `ffma`, SHA `8cbbab7e…` | COMPILAT, NU RULAT |
| T253 C1, C2, C4, C6 | înlocuitorul = modelul (135 864 de elemente); drumul mini / #513 (12 `AttnTc` + 147 `mm_tc_v4`); blocuri pe SM la 64 KiB (1/1, 2/1, 4/3, DEDUS) | PASS (SIMULARE) — CONFIRMATE |
| T253 C3 | mini 5 pași față de atenția F32: pierderi 1,2·10⁻⁶, gradient 1,9·10⁻⁴, greutăți 3,8·10⁻⁴ (prezis ≤ 1·10⁻⁴) | PASS (SIMULARE) — PE JUMĂTATE |
| T253 C5, D1–D3 | refuzurile + cbuf-ul la 0x28 prinse; `tc16` = `tc` pe drum, QMD 16 KiB, prin RAM | PASS (SIMULARE) — CONFIRMATE |
| Pe placă: aceleași cuvinte `tc16` = `tc`, timpul (~9,2 ms → 2,4–4,5 ms) | — | NOT TESTED |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 238 de teste**, 8 ignorate) |

**Ce înseamnă:** OS-ul poate acum încerca atenția înapoi pe circuitele speciale în pasul mixt rapid (2 programe noi, o opțiune oprită
implicit). Proba propusă întâi: „vechi lângă nou” (F32, `tc`, `tc16` pe aceleași intrări). Nota: `docs/C-157_ATTN_BACK_TC.md` §5–6,
pentru OS `integration/cyber-universe/C-157_P2zm_atentia-tc.md`.

**Ce e nou pentru placă:** 2 programe (`attn_back_tile_tc`, `attn_back_tile_tc16`); niciun registru GPU nou. **Nicio schimbare
incompatibilă** pentru OS (o variantă nouă în `MixedLaunch` / `TcPick`; OS-ul nu le potrivește exhaustiv). `attn_back_tile_tc::CBUF_BYTES`
și-a schimbat valoarea (0x68 → 0x800), dar nu era folosit în afara repo-ului.

**Următorul pas:** comparațiile testelor de pe placă când vin (os-451, os-447, os-449, apoi proba P2zm); altfel atenția înainte
(`attn_fwd_tile3`) sau dS (`attn_back_tile0_3`) pe circuitele speciale — întâi studiul cât ar câștiga, cu predicții.

## Sesiunea 243 — 26 noiembrie 2026, ~05:10–06:20 (ora României), în cloud, FĂRĂ placă — **`attn_back_tile_tc`: dQ, dK, dV ai atenției pe circuitele speciale (f16 × f16 → f32) — modelul pe procesor + judecata (SIMULARE: în margine, ~3·10⁻⁴ față de F32) + programul compilat de NAK (48 registre, 0 `ffma`); încă nelegat în pasul de antrenare, nimic predat OS-ului**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 242), l-am pus `ocupat`. Niciun test nou pe placă (os-445, os-447, os-449, os-451
fără rezultat) → punctul lăsat de sesiunea 242. Plan + predicții B1–B6 urcate înainte de cod (`be02aaa`). Am lucrat pe o ramură nouă
din `origin/g0-g2-fundatie` (nimic șters, nimic rescris pe GitHub). Unealta NAK 2 (Mesa 26.3.1) construită din nou în cloud;
`mm_tc_v4` a ieșit identic (aceeași sumă).

| Ce | Rezultat | Stare |
|---|---|---|
| `gpu_compute::attn_tc` (`model`, `model_with`, `Variant`, `head_products`, `head_values`, `judge`) | modelul în ordinea programului (`mma16_hw`, sumatorul os-335) + judecata cu marginea `mm_tc` pe fiecare cap | ADĂUGAT |
| `tools/nak/attn_back_tile_tc.comp` + `nvidia_ga104::attn_back_tile_tc` | același contract ca `attn_back_tile_3`; 48 registre, 0 memorie locală, 4 `hmma`, 0 `ffma`, 32 768 octeți partajați, SHA `527d8dd1…` | COMPILAT, NU RULAT |
| T252a B1 | 6 forme, 228 936 de elemente: aceiași biți ca `mm_tc::model` pe produsele întregi | PASS (SIMULARE) — CONFIRMATĂ |
| T252b B2 / B3 | în margine pe 7 forme (cel mai rău 84 ‰); capul #513 față de F32: dQ 2,99·10⁻⁴, dK 2,92·10⁻⁴, dV 2,80·10⁻⁴ | PASS (SIMULARE) — CONFIRMATĂ |
| T252c B4 | NaN peste diagonală nu schimbă nimic; 3 greșeli plantate + masca uitată prinse | PASS (SIMULARE) — CONFIRMATĂ |
| B5 | registre ≤ 64 da (48), dar memoria partajată ține tot 3 blocuri pe SM (nu 4) | PASS (dump) — PE JUMĂTATE |
| B6 | timpul pe placă (estimat 2,4–4,5 ms față de 9,2) | NOT TESTED |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 228 de teste**, 8 ignorate) |

**Ce înseamnă:** primul program de atenție pe circuitele speciale există și, pe procesor, dă gradienții cu abaterea așteptată de la
f16 (~3·10⁻⁴). Nota completă: `docs/C-157_ATTN_BACK_TC.md`.

**Ce e nou pentru placă:** un program compilat (`attn_back_tile_tc`), încă netrimis OS-ului (nu e în pasul de antrenare).
**Nicio schimbare incompatibilă** (doar adăugări).

**Următorul pas:** comparațiile testelor noi de pe placă când vin; altfel (1) `attn_back_tile_tc` cu 16 KiB memorie partajată (placa
de ieșire în locul plăcilor f16) → până la 5 blocuri pe SM; (2) înlocuitorul în `gpu-sim` + opțiunea în pasul mixt; (3) PREDARE.

## Sesiunea 242 — 26 noiembrie 2026, ~04:12–05:00 (ora României), în cloud, FĂRĂ placă — **studiul atenției pe circuitele speciale (f16): atenția pasului mixt #513 (20,6 ms, os-431) ar coborî la ~5,3–9,7 ms (DEDUS) = câștig ~11–15 ms, 10–14 % din placă; precizia f16 ~5·10⁻⁴ doar cu scara 2¹⁴ pe gradient (SIMULARE pe procesor)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 241), l-am pus `ocupat`. Niciun test nou pe placă de la os-445 → punctul lăsat
de sesiunea 241: studiul atenției pe circuitele speciale, cu predicții înainte (A1–A5, `b8da181`). Ramura locală veche din dosarul
obișnuit avea iar altă istorie; am lucrat într-o clonă nouă a lui `origin/g0-g2-fundatie` (nimic șters, nimic rescris pe GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| `attn_tc_study` (`AttnForm`, `M513_ATTN`, `PROGRAMS`, `tc_pair_ps`, `tc_program_ns`, `tc_total_ns`, `f32_memory_ns`, `f32_at_rate_ns`) | modelul pe perechi de plăci 64 × 64 ale celor 6 produse, calibrat pe os-443 (63,26 ns pe pereche) | ADĂUGAT |
| T251a | os-431: `attn_fwd_tile3` 6 207, `attn_back_tile0_3` 5 182, `attn_back_tile_3` 9 192 µs (citite din raport) | PASS |
| T251b A1 | 2 718 MFLOP pe strat; azi 1,58 TFLOP/s (înmulțirile F32 ale pasului 2,68; `attn_back_tile0_3` 1,05) | PASS (DEDUS) — CONFIRMATĂ |
| T251c A2 | P / S / dS în F32: 135 MiB pe strat, 13,5–18,1 % din timpul de azi | PASS (DEDUS) — PE JUMĂTATE |
| T251d A3 | pe circuitele speciale 5,3–9,7 ms → câștig 10,8–15,2 ms (10,2–14,4 % din placa mixtă); F32 la viteza înmulțirilor F32: câștig 8,4 ms | PASS (DEDUS) — CONFIRMATĂ |
| T251e A4 | f16 + scara 2¹⁴: eroare 3,9–5,3·10⁻⁴; fără scară dQ / dK 0,17; F32 ~3–6·10⁻⁷ | PASS (SIMULARE pe procesor) — CONFIRMATĂ |
| A5 | ordinea: `attn_back_tile_3` primul (4,7–6,8 ms), apoi `attn_back_tile0_3` (3,5–4,2) ≈ `attn_fwd_tile3` (2,7–4,2) | PE JUMĂTATE |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 222 de teste**, 8 ignorate) |

**Ce înseamnă:** atenția e singura bucată mare rămasă în afara înmulțirilor și ar câștiga pe f16 de 1,3–1,8 ori mai mult decât o
rescriere F32; programul f16 înapoi trebuie să primească dO deja înmulțit cu scara (altfel gradienții se strică). Nota completă:
`docs/C-157_ATENTIE_TC.md`.

**Ce e nou pentru placă:** nimic (studiu, niciun program nou). **Nicio schimbare incompatibilă** (doar adăugări).

**Următorul pas:** comparațiile testelor noi de pe placă când vin (os-451, os-447, os-449, profilul pasului mixt); altfel
`attn_back_tile_tc` (dQ, dK, dV pe `mma` f16, cu scara), plan + predicții întâi, SIMULARE cu oracolul din T251.

## Sesiunea 241 — 26 noiembrie 2026, ~03:11–03:55 (ora României), în cloud, FĂRĂ placă — **valurile `mm_tc_v4` pe pasul mixt #513: placa os-445 (106 ms) = ~73 ms înmulțiri + ~33 ms restul (DEDUS, modelul la −0,1 %); lansarea dublă dX + dW nu mai merită (≤ 0,9 %); profilul pasului mixt gata de legat (`StepProfile::from_mixed`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 240), l-am pus `ocupat`. Niciun test nou pe placă de la os-445 → punctul lăsat
deschis de sesiunea 236 (`docs/C-157_PROGRAM_PERSISTENT.md`): „lansarea dublă dX + dW, de remăsurat pe `mm_tc_v4`”. Predicțiile V1–V4
urcate înainte de cod (`ca5789f`). Ramura locală veche avea iar altă istorie; am pus `g0-g2-fundatie` pe `origin` (copia veche în
ramura locală `backup-local-vechi`; nimic șters, nimic rescris pe GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| `wave_model::tc_v4_*` + `OS443_TC_V4` | timpul pe val al `mm_tc_v4` din os-443 (qkv-513 = 6 144 × 2 304 × 768, 36 / 72 de valuri) | ADĂUGAT |
| `persistent_study::backward_pairs_mixed` / `tc_v4_pair_cost` | perechile dX / dW ale listei mixte, podeaua lansării duble pe v4 | ADĂUGAT |
| `train_profile::StepProfile::from_mixed` | profilul pasului mixt, fiecare `mm_tc` numit după alegerea lui `pack_mixed_fast` | ADĂUGAT |
| T250a | calibrarea = rândurile os-443 (citite din raport) | PASS |
| T250b V1 | înmulțirile pasului mixt: DEDUS 73 339 µs (106 001 − restul os-431 32 662), modelul 73 260 µs (**−0,1 %**) | PASS (DEDUS) |
| T250c V2 | locurile goale ale valurilor: 1,3 % din înmulțiri | PASS (DEDUS) |
| T250d V3 | lansarea dublă dX + dW, plafon: 939 µs = 0,9 % din placă | PASS (DEDUS) |
| T250e V4 | restul 30,8 % din placă; atenția 19,4 % din placă (63 % din rest) | PASS (DEDUS) |
| T250f | profilul pasului mixt: 484 de lansări, 147 sub `mm_tc_v4`; refuzurile | PASS (SIMULARE, timpi din model) |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 214 teste**, 8 ignorate) |

**Ce înseamnă:** pe pasul mixt, cozile valurilor nu mai contează (plăcile de 64 × 64 umplu valurile) → firul „program persistent /
lansare dublă la antrenare” se închide. Ce rămâne mare: înmulțirile însele (69 % din placă, ~8,2 TFLOP/s) și atenția F32 (19 %).
O greșeală a mea, prinsă de test: am luat întâi qkv-513 drept forma pasului (1 024 de rânduri; e 6 144) — modelul ieșea +499 %;
corectat, notat în `docs/C-157_VALURI_V4.md` §2.

**Ce e nou pentru placă:** nimic. Predare mică opțională: `integration/cyber-universe/C-157_P2zl_profil-pas-mixt.md` (profilul pe
lansări al pasului mixt, ca DEDUS-ul de aici să devină MĂSURAT). **Nicio schimbare incompatibilă** (doar adăugări).

**Următorul pas:** comparațiile testelor noi de pe placă când vin (os-451 proba barierei, os-447 `--lot-prin-ram`, os-449, text real,
profilul pasului mixt dacă OS-ul îl leagă); altfel, fără placă: studiul atenției pe circuitele speciale (f16, ca `mm_tc`) — cât ar
lua din cele ~20,6 ms, cu predicții înainte.

## Sesiunea 240 — 26 noiembrie 2026, ~02:11–03:00 (ora României), în cloud, FĂRĂ placă — **`token32` cu G mare: driverul alege treapta memoriei comune după numărul de grupuri (`token32_qmd_wide`) + proba barierei largă (G = 384 / 768) pregătită, în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 239), l-am pus `ocupat`. Niciun test nou pe placă de la os-445 → punctul din
coadă lăsat de sesiunea 239: `token32_qmd` cu treapta aleasă pentru G mare + pregătirea probei barierei la G = 384 / 768. Ramura
locală `g0-g2-fundatie` din acest dosar avea iar istoria veche; am lucrat pe o ramură locală nouă care urmărește
`origin/g0-g2-fundatie` (nimic șters, nimic rescris pe GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| `kronos_token::token32_step_for` / `token32_groups_for` / `token32_qmd_wide` / `TOKEN32_KERNEL` | treapta cea mai mică la care toate cele G grupuri încap deodată (cu rezerva de 1 KiB): 2 / 5 / 10 / 16 pe SM; refuz peste 16 × SM-uri | ADĂUGAT |
| `grid_barrier::groups_for_wide` / `MAX_PER_SM_WIDE` | 8 sau 16 grupuri pe SM (G = 384 / 768) | ADĂUGAT |
| T249a | treptele pentru G pe 48 de SM-uri (≤96 → 8 KiB … ≤768 → 64 KiB, 769 refuzat) | PASS |
| T249b | la G ≤ 96 QMD-ul lărgit = exact cel de azi | PASS |
| T249c | un simbol + argmax cu `token32` la G = 384 / 768 = lansările separate, bit cu bit; modelul vede treapta 9 / 17 în QMD | PASS (SIMULARE) |
| T249d | proba barierei la G = 384 / 768 (R = 1 și 1 001) TRECE; refuzurile | PASS (SIMULARE) |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 207 de teste**, 8 ignorate) |

**Ce înseamnă:** dacă proba barierei de pe placă (os-451) trece, driverul are deja tot ce trebuie pentru proba largă și pentru
`token32` cu multe grupuri. Pe placă nu e dovedit nimic: nici că încap 10 / 16 blocuri pe SM, nici bariera cu 768 de grupuri. Nota
`docs/C-157_TOKEN32_G_MARE.md` (predicțiile scrise înainte, toate 4 DA); harta pentru OS `integration/cyber-universe/C-157_P2zk_token32_G_mare.md`
(nu e predare: se cere doar după os-451 TRECE).

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă** (doar adăugări).

**Următorul pas:** comparațiile testelor noi de pe placă când vin (os-451 proba barierei, os-447 `--lot-prin-ram`, os-449 două locuri,
text real F32/mixt); dacă os-451 TRECE → cererea către OS pentru proba largă (8 și 16 pe SM). Altfel, fără rezultate noi: verificarea
listării `token32` la treapta 64 KiB nu se schimbă (aceeași compilare) — nu mai e lucru util fără placă pe acest fir.

## Sesiunea 239 — 26 noiembrie 2026, ~01:11–01:55 (ora României), în cloud, FĂRĂ placă — **`token32`: „un singur program pe simbol” pentru lista de generare de azi (`lipita-ln-32` + argmax + `embed_dev`), COMPILAT + SIMULARE: tot textul (14 poziții) într-o singură lansare = câte o poziție pe sonerie, bit cu bit**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 238), l-am pus `ocupat`. Niciun test nou pe placă de la os-445 (comparat) →
punctul din coadă lăsat de sesiunea 238: `token.comp` cu `token_cbuf_for` pentru generare. `token.comp` nu știe programele de azi,
deci am scris `token32.comp` (același buffer constant, aceeași barieră, 13 operații). Ramura locală veche avea altă istorie; am pus
`g0-g2-fundatie` pe `origin` (copia veche păstrată în ramura locală `backup-local-vechi`; nimic șters, nimic rescris pe GitHub).

| Ce | Rezultat | Stare |
|---|---|---|
| Unealta NAK | Mesa 25.0.7 reconstruit; `token.comp` ieșit identic (`ac176819…`) | PASS |
| `token32.comp` | 7 438 instrucțiuni, 119 008 B, **92 registre**, 0 memorie locală, G din `c[0][0xc]`, citiri `.strong.sys` | COMPILAT, NU RULAT |
| Listarea față de programele separate | `layernorm256`: aceleași contopiri; sferturile `q8_*32`: aceeași secvență de 17 operații (×2) | VERIFICAT (biții identici = DEDUS) |
| T248a/b | un simbol + argmax într-o lansare = 25 / 11 lansări separate, bit cu bit, G = 1/7/48 | PASS (SIMULARE) |
| T248c | 14 poziții (350 de operații) într-o singură lansare = câte o poziție pe sonerie: simboluri, cuvinte argmax, cache-uri K/V | PASS (SIMULARE) |
| T248d | refuzurile (`token.comp`, operația 13, fără G la 0x0c) | PASS (SIMULARE) |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 203 de teste**, 8 ignorate) |

**Ce înseamnă:** lista de generare de azi poate rula, în SIMULARE, ca o singură lansare. Pe placă nu e dovedit nimic: nici bariera,
nici viteza. **Risc mare (DEDUS):** la G = 48 fiecare SM are un singur warp → înmulțirile pot fi mai lente decât azi; câștigul cere
G = 384–768 (treapta 64 KiB) și o barieră ieftină la acel G. Ordinea propusă: proba barierei 48/96 → aceeași probă la 384/768 →
abia apoi `token32` (oprit implicit). Detalii `docs/C-157_TOKEN32.md`.

**Ce e nou pentru placă:** nimic. Nota `integration/cyber-universe/C-157_P2zj_token32.md`. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparațiile testelor noi de pe placă când vin (proba barierei os-451, `--lot-prin-ram` os-447, două locuri os-449,
text real F32/mixt); altfel `token32_qmd` cu treapta aleasă (G > 144) + planul probei barierei la G = 384/768, în SIMULARE.

## Sesiunea 238 — 25 noiembrie 2026, ~23:11–00:16 (ora României), în cloud, FĂRĂ placă — **os-445 comparat (pasul mixt rapid #513: 116,9 ms = 8 758 simb/s) + oracolul pasului mixt pe procesor: placa = oracolul mixt pe pașii 1–6 (2,0e-5 / 2,2e-4), deci „DIFERA” din raport e prețul f16 pe o rulare instabilă, nu o greșeală de program**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 237), l-am pus `ocupat`. os-445 rulase la 22:02 → C-157 p.2 (are întâietate).
Copiile locale vechi aveau istoria nepotrivită; am lucrat pe clone proaspete (nimic șters, nimic rescris). Predicțiile M1–M4 urcate
**înainte** de rezultatele oracolului (`5e7d87c`, `docs/C-157_P2_OS445_PAS_MIXT.md` §2).

| Ce | Rezultat | Stare |
|---|---|---|
| os-445: alegerea | 147 / 147 pe `mm_tc_v4` (prezis 147) | MĂSURAT; CORECTĂ |
| os-445: timpul | placa 106,0 ms, pasul 116,9 ms = 8 758 simb/s (prezis 120–140 ms) | MĂSURAT; predicția RATATĂ puțin (mai rapid) |
| os-445: față de oracolul F32 | DIFERĂ 7,2e-3 / 1,3e-2; pașii 1–6 în toleranța mixtă, abaterea pornește la pasul 7 | MĂSURAT; predicția „aceleași pierderi” RATATĂ |
| Oracolul mixt (cod) | `train::loss_and_grad_mixed` (f16 la intrările celor 147 de înmulțiri, S = 2¹⁴), `oracol_513 --mixt`; doar adăugări | PASS (compilare, teste) |
| T246 | modelul mic: aproape de F32, alți biți, pierderea independentă de S, refuzurile; gradientul 7,3e-3 față de 5e-3 prezis | PASS (predicția toleranței RATATĂ, documentată) |
| Oracolul mixt #513 (10 pași, ~3,5 min/pas) | pasul 1 = **9,8493 / 3,2731, exact placa**; `ORACLE_513_MIXED_SYNTH` | CALCULAT pe procesor |
| T247 | placa față de oracolul mixt: pașii 1–6 ≤ 2,0e-5 / 2,2e-4 (de 4 ori mai aproape decât de F32); pașii 7–9 5,6e-3 | PASS (M1 da, M2 în mare, M3 parțial ratată) |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 199 de teste**, 8 ignorate) |

**Ce înseamnă:** programele pasului mixt sunt corecte pe placă. Rularea sintetică e instabilă din pasul 7; în pasul mixt chiar ordinea
sumelor f32 poate întoarce o rotunjire f16, deci comparația ține doar 6 pași. Dacă f16 strică învățarea se vede doar pe text real
(cererea centrului către OS + Kronos).

**Ce e nou pentru placă:** nimic. Nota `integration/cyber-universe/C-157_P2zi_oracol-mixt.md`: verdictul `--mixt-513` față de
`ORACLE_513_MIXED_SYNTH` pe pașii 1–6. **Nicio schimbare incompatibilă** (funcțiile publice vechi neschimbate).

**Următorul pas:** proba barierei când o rulează OS-ul (B1–B5); orice test nou pe placă din `rezultate/`; altfel `token.comp` cu
`token_cbuf_for` în lista de generare (SIMULARE).

## Sesiunea 237 — 25 noiembrie 2026, ~21:11–22:20 (ora României), în cloud, FĂRĂ placă — **os-443 comparat (`mm_tc*` la treapta 64 KiB): toate predicțiile în bandă, `mm_tc_v4` = 8,28 TFLOP/s; proba barierei pe toată placa COMPILATĂ + în SIMULARE; găsit: `token.comp` ar fi citit numărul grupurilor de la 0x0c (lăsat 0)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 236), l-am pus `ocupat`. os-443 (`--mm-tc-64k`) rulase la 21:05 → comparat întâi,
apoi următorul punct din coadă (proba barierei, `docs/C-157_PROGRAM_PERSISTENT.md` §5 p.3). Plan + predicții B1–B5 scrise înainte de cod
(`docs/C-157_PROBA_BARIERA.md` §3).

| Ce | Rezultat | Stare |
|---|---|---|
| os-443: aceiași biți | `mm_tc@64k` 6/6, `mm_tc_pf@64k` 6/6, `mm_tc_v4@64k` 5/5 (setul nealiniat sărit) | PASS pe placa reală (prin OS) |
| os-443: viteza qkv-513 | `mm_tc` ×1,93 (prezis 1,7–2,0); `mm_tc_pf` ×1,76 = 4,85 TFLOP/s (prezis 4,4–5,2); **`mm_tc_v4` ×1,81 = 8,28 TFLOP/s** (prezis 6,9–8,3) | MĂSURAT; toate predicțiile CORECTE (DEDUS) |
| T244 | rândurile os-443 în `tests/rapoarte/os443-mm-tc-64k.txt`, 4 teste pe procesor | PASS |
| Proba barierei: program | `tools/nak/grid_barrier.comp` → Mesa NAK 25.0.7 (reconstruit; `add64` identic): 1 968 B, 19 registre, SHA `535f3537…`; citiri / adunări `.strong.sys` + `membar.sc.gpu` (la L2, nu L1) | COMPILAT, NERULAT |
| Proba barierei: Rust + model | `nvidia_ga104::grid_barrier` (cbuf, QMD, G, verdict, cost), `gpu_sim::cmdproc::grid_barrier_on_cpu`; T245 4/4 | PASS în SIMULARE |
| Găsit: 0x0c | NVK pune `cs.group_count` la 0x0c; `token.comp` îl citește (`c[0x0][0xc]`), `token_cbuf` îl lăsa 0 → pe placă blocare. Nou `token_cbuf_for` (adăugare), modelul refuză lansarea fără 0x0c, test nou în `sim_i14_token.rs` | PASS în SIMULARE |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 193 de teste**, 8 ignorate) |

**Ce înseamnă:** treapta 64 KiB aproape dublează circuitele speciale; `mm_tc_v4` trece pragul de 8 TFLOP/s pus pentru pasul mixt rapid →
pasul mixt rapid (P6-215, deja în `main` la OS) merită rulat (prezis 72–87 ms de înmulțiri, pasul ~120–140 ms).

**Ce e nou pentru placă:** nimic din comparație. Proba barierei (nota `integration/cyber-universe/C-157_P2zh_proba-barierei.md`, de rulat
când decide OS-ul/centrul): un program nou mic cu adunări atomice pe un contor în VRAM, cu limită de timp. **Nicio schimbare incompatibilă**
(`token_cbuf` neschimbat; doar modelul din `gpu-sim` e acum mai strict pentru `token.comp`).

**Următorul pas:** comparația pasului mixt rapid (`--mixt-rapid` / `--mixt-513-rapid`) când rulează; apoi proba barierei când o rulează OS-ul
(B1–B5); altfel `token.comp` cu `token_cbuf_for` în lista de generare (SIMULARE) ca pregătire.

## Sesiunea 236 — 25 noiembrie 2026, ~20:11–21:55 (ora României), în cloud, FĂRĂ placă — **os-438 comparat + studiul „programului persistent” pe un strat (nota centrului 11:55, cererea 2): la antrenare nu merită acum (≤ 3,6 % singur; rezultatele stratului nu încap în memoria rapidă), partea bună = lansarea dublă dX + dW (+3 % peste alegerea pe formă); la generare merită (31 % din placă = cost de lansare) → întâi proba barierei**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 235), l-am pus `ocupat`. Niciun test nou pe placă (os-438 încă nerulat) → am luat
ultimul punct din ordinea centrului 11:55. Copiile locale vechi erau rămase în urmă; am lucrat pe clone proaspete (nimic șters, nimic
rescris). Plan + predicții urcate **înainte** de calcule (`6dd69e1`, `docs/C-157_PROGRAM_PERSISTENT.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Ce exista | un program persistent pentru generare există deja: `token.comp` (C-87, 7 nov), barieră pe toată placa, COMPILAT, NU RULAT | citit |
| Cod (doar adăugare) | `nvidia_ga104::persistent_study`: rezultatele intermediare ale stratului, bugetul pasului din profil, perechile dX/dW din lista pasului, podeaua lansării duble pe modelul valurilor, bugetul unui strat la generare | — |
| P1 | rezultatele unui strat #513 (lot 2 × 512) în memoria rapidă (~4,7 MiB): încap doar LayerNorm și atenția (3 MiB); qkv 9 MiB și stratul ascuns 12 MiB nu | PASS (DEDUS) |
| P2 / P3 | golurile lansărilor 2,1 ms = 0,8 %; operațiile mărunte 7,3 ms = 2,8 % din pasul os-431 | PASS (DEDUS din MĂSURAT) |
| P4a | lansarea dublă dX + dW peste os-431: prezis 5–15 %, ieșit **19,1 %** (podea); modelul reface 6 etichete os-431 la 2,2 % | RATATĂ (mai mult), testul afirmă ce s-a găsit |
| P4b | peste alegerea pe formă la 64 KiB: **3,1 %** (−8 ms; alegerea pe formă ia deja −43 din −49 ms) | PASS (DEDUS) |
| P5 / P6 | generarea: golurile ≤ 336 µs = 31 % din 1 071 µs; placa = ×6,3 podeaua lățimii de bandă (170 µs) | PASS (DEDUS din MĂSURAT) |
| T242 / T243 | 6 teste (`tests/c157_persistent.rs`) + 1 (`tests/c157_os438.rs`) pe procesor | PASS |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 183 de teste**, 8 ignorate) |

**Recomandarea:** la antrenare, programul persistent pe strat **nu** e pasul următor — întâi pasul mixt rapid (os-438 → `pack_mixed_fast`),
alegerea pe formă la 64 KiB, apoi eventual lansarea dublă dX + dW (de remăsurat pe `mm_tc_v4`). La generare persistentul are sens; primul
pas: o **probă mică a barierei pe toată placa** (gata de legat în SIMULARE), înainte de `token.comp` pe placă.

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă.**

**A doua parte (~20:44–20:50): os-438 a sosit în timpul sesiunii** (ciclul automat 20:18) → comparat (`docs/C-157_P2_OS436.md` §5, T243
pe procesor, rândurile în `tests/rapoarte/os438-mm-tc-v4.txt`): Q1 CORECTĂ (5 / 5 aceiași biți), **Q2 RATATĂ în sus** (qkv-513 4,73 ms =
**4,59 TFLOP/s**, ×1,66 față de `mm_tc_pf`, prezis ×1,2–1,4), Q3 RATATĂ (peste pragul ×1,5), Q4 RATATĂ în sus pe seturile mici (×1,31–1,45).
Citirile de 128 de biți au tăiat și din partea fixă (~2,7 µs pe felie, nu 3,3–3,7). Prezis mai departe (DEDUS): la 64 KiB `mm_tc_v4`
~6,9–8,3 TFLOP/s; pasul mixt #513 ~72–87 ms de înmulțiri. Nimic nou de cerut OS-ului.

**Următorul pas:** pasul mixt rapid / `--mm-tc-64k` când rulează; altfel proba barierei pe toată placa (program NAK mic + modelul în
`gpu-sim` + notă pentru OS), pentru generarea cu un singur program pe simbol.

## Sesiunea 235 — 25 noiembrie 2026, ~19:10–20:02 (ora României), în cloud, FĂRĂ placă — **copierea lotului în paralel cu calculul (nota centrului 11:55, cererea 1): lotul și rezultatele pasului mixt rapid prin RAM fixată + două locuri, gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 234), l-am pus `ocupat`. os-438 nu a rulat încă → nimic de comparat. Am luat
următorul punct din ordinea centrului (11:55: ocuparea → `mm_tc` → **copierea în paralel + încărcarea dublă** → persistent). Plan +
predicții urcate **înainte** de cod (`cdec2d6`, `docs/C-157_COPIERE_IN_PARALEL.md`).

**Ce am aflat (MĂSURAT în jurnalele OS + DEDUS):** la #513 se pierd **10,95 ms pe pas** în afara plăcii (lot 2, os-431) și 18,5 ms (lot 6,
os-437); cea mai mare parte = lotul scris cuvânt cu cuvânt prin fereastra VRAM + pierderile citite la fel. **Motorul de copiere nu ar
câștiga nimic față de programul de copiere**: 20–80 KiB pe pas trec pe PCIe în 4–16 µs. Câștigul vine din RAM fixată + două locuri.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Cod (doar adăugări) | `batch_ram::pack_mixed_fast_via_ram`: 5 copii RAM → arenă + lista `pack_mixed_fast` + 2 copii arenă → RAM, toate la aceeași treaptă | — |
| Q1 | mini rezident, 6 loturi, 64 KiB: prin RAM = prin fereastră bit cu bit; +7 lansări; 321 → 0 cuvinte ale lotului prin fereastră | PASS (SIMULARE) |
| Q2 | două locuri, pasul N+1 pregătit în timpul pasului N = pas cu pas bit cu bit | PASS (SIMULARE) |
| Q3 | un singur loc în aceeași ordine prins (5/6 pierderi alți biți); nealinieri, program lipsă, treaptă greșită refuzate | PASS |
| Q4 | #513: 20 484 / 4 100 B pe pas (lot 2), 61 444 / 12 292 (lot 6), 81 924 / 16 388 (lot 8); 147 pe v4 + 7 copii | PASS (SIMULARE) |
| Q5 | pe placă: −4–5 ms (lot 2), −11–15 ms (lot 6) în afara plăcii; cu două locuri pasul ≈ placa + < 0,5 ms | NOT TESTED (DEDUS) |
| Corectură la plan | ordinea din Q2: rezultatele N−1 se citesc **înainte** de pregătirea N+1 în același loc (altfel le șterge) | scrisă în doc + notă |
| Nota pentru OS | `integration/cyber-universe/C-157_P2zg_lot-prin-ram-mixt.md` (pasul 1: `--lot-prin-ram`; pasul 2: două locuri) | NOT TESTED pe placă |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 174 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** niciun program și niciun registru nou (programul de copiere din os-397); doar copiile lotului în aceeași
trimitere cu pasul mixt, la treapta 64 KiB. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația os-438 (Q1–Q4) când vine; apoi, din ordinea centrului, studiul „programului persistent” pe un strat (după
`mm_tc` cu ocupare); dacă `mm_tc*` rămân sub 5 TFLOP/s la 2 blocuri → partea fixă a feliei.

## Sesiunea 234 — 25 noiembrie 2026, ~18:22–19:10 (ora României), în cloud, FĂRĂ placă — **pasul mixt cu programele `mm_tc` rapide (`mm_tc_v4` / `mm_tc_pf`) și treapta 64 KiB: `pack_mixed_fast`, gata de legat în SIMULARE**

La pornire GitHub a răspuns 503 cam 5 minute (reîncercat, apoi a mers). Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 233), l-am
pus `ocupat`. os-438 (`mm_tc_v4` pe placă) nu a rulat încă → nimic de comparat. Am luat punctul 1 din nota centrului 14:40 („`mm_tc`
rapid → apoi pasul mixt #513”): pasul mixt împacheta doar vechiul `mm_tc` (1,03 TFLOP/s). Plan + predicții urcate **înainte** de cod
(`cc7621f`, `docs/C-157_P2_PAS_MIXT_RAPID.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Cod (doar adăugări) | `train_step::{TcPrograms, TcPick, tc_pick, pack_mixed_fast}`: v4 dacă `fits`, altfel pf, altfel `mm_tc`; o treaptă pentru toată lista | — |
| P1 aceiași biți | mini, 5 pași, 3 planuri: rapid la 64 KiB (27 v4) și „doar pf” = `pack_mixed_gelu` bit cu bit (pierderi, gradient, greutăți) | PASS (SIMULARE; drumul, nu placa) |
| P2 | fără programe rapide și fără treaptă: zona octet cu octet ca înainte | PASS |
| P3 lista #513 | lot 2 și lot 6: 147 / 147 pe `mm_tc_v4`; lipit 135 v4 + 12 gelu; zona cât cea veche | PASS |
| P4 QMD | v4: adresa, registrele, MIN/TARGET; **predicția a uitat** că lansările F32 fără memorie comună primesc și MAX (ca `--treapta-pas`, os-431) | PARȚIAL GREȘITĂ, testul afirmă ce s-a găsit |
| P5 greșeli plantate | nealinierea → pf; v4 forțat → simulatorul refuză; treaptă greșită / program lipsă → refuz | PASS |
| P6 timpul | înmulțirile #513 lot 2 = 0,599 TFLOP/pas → 218 ms la `mm_tc_pf`, 115–136 ms la v4 / 64 KiB prezis, 75 ms la 8 TFLOP/s | DEDUS |
| Nota pentru OS | `integration/cyber-universe/C-157_P2zf_pas-mixt-rapid.md` | NOT TESTED pe placă |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 170 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** niciun program și niciun câmp nou; doar amestecul `mm_tc_v4` / `mm_tc_pf` + treapta 64 KiB în pasul mixt,
de rulat de OS după os-438. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația os-438 (Q1–Q4) când vine; apoi `--antrenare-mini --mixt` cu `pack_mixed_fast` când îl leagă OS-ul; dacă
`mm_tc*` rămân sub 5 TFLOP/s la 2 blocuri → partea fixă a feliei (scrierile în memoria comună).

## Sesiunea 233 — 25 noiembrie 2026, ~17:11–18:00 (ora României), în cloud, FĂRĂ placă — **os-436 comparat: `mm_tc_pf` pe placă (aceiași biți, 2,75 TFLOP/s) și pasul #513 cu lotul 6 (4 816 simb/s, modelul valurilor +1,5 %); `mm_tc*` merg la 1 bloc pe unitate → propunerea: treapta 64 KiB**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 232, 16:52), l-am pus `ocupat`. Două rapoarte noi de pe placă (ciclul automat
17:02 și 17:07, os-436) → coada C-157 p.2 („după fiecare test pe placă”). Predicțiile pentru os-438 (`mm_tc_v4`, încă nerulat) urcate
**înainte** (`625ebfe`). Copiile locale vechi nu aveau istorie comună cu GitHub; am lucrat pe clone proaspete (nimic șters, nimic rescris).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `mm_tc_pf` pe placă (P4, P5) | aceiași biți ca `mm_tc` pe 6 / 6 seturi; qkv-513 **2,75 TFLOP/s** (×2,68; prezis 3–5) | P4 PASS (pe placă), P5 puțin sub |
| De ce nu mai mult (DEDUS) | `mm_tc*` (24 KiB) lansate cu treapta 32 KiB → **1 bloc pe unitate**; 72 de valuri; ~0,30 µs pe așteptare, partea fixă ~57 % din felie | DEDUS din timpi |
| Predicții os-438 (Q1–Q4) | `mm_tc_v4`: aceiași biți; qkv-513 ~3,4–3,8 TFLOP/s (×1,2–1,4 față de `mm_tc_pf`) | NOT TESTED (scrise înainte) |
| Lotul 6 × 512 (V6) | modelul valurilor **neschimbat** reface `mm_tv_128x128` la +1,5 %, etichetele ≤ 5,9 % (pragurile V2: 4 % / 7 %) | PASS (pe procesor, timpi ai plăcii) |
| Predicția V7 | alegerea pe formă la 64 KiB pe lotul 6: înmulțirile ~459 ms, **pasul ~554 ms ≈ 5 540 simb/s** (530–580) | NOT TESTED |
| T239 (5 teste) | rândurile plăcii; modelul pe lotul 6; lot 6 față de lot 2; alegerea la lotul 6; ocuparea `mm_tc*` (1 bloc la 32 KiB, 2 la 64) + QMD-ul primește 64 KiB | PASS (pe procesor) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2ze_os436.md`: (1) `mm_tc*` la treapta 64 KiB (×1,6–1,9 prezis), (2) alegerea pe formă pe formele lotului care rulează | NOT TESTED |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 165 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic (treapta 64 KiB e deja folosită din os-431; aceleași programe). **Nicio schimbare incompatibilă** (doar un
test nou și documente).

**Următorul pas:** comparația os-438 (`mm_tc_v4`, Q1–Q4) când vine; apoi `mm_tc*` la 64 KiB / alegerea pe formă (V4, V7) când OS-ul le leagă;
apoi partea fixă a felie (scrierile în memoria comună) dacă `mm_tc*` rămân sub 5 TFLOP/s la 2 blocuri.

## Sesiunea 232 — 25 noiembrie 2026, ~16:11–16:50 (ora României), în cloud, FĂRĂ placă — **os-423 + os-431 comparate: modelul „valurilor” explică ×1,32; alegerea pe formă la 64 KiB → pasul #513 ~204 ms ≈ 5 000 simb/s (DEDUS)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Coada C-157 p.2 („după fiecare test pe placă”): os-431 (pasul #513 cu
`--treapta-pas`, 266,8 ms) și proba ocupării os-423 nu aveau încă comparația scrisă. Predicțiile V1–V5 urcate **înainte** de cod
(`87373fb`, `docs/C-165_VALURI.md`). Cinste: rezultatele le văzusem înainte de model — potrivirea pe ele e explicație, nu predicție;
predicția adevărată e V4/V5. Copia locală a ramurii nu avea istorie comună cu GitHub (clonă scurtă); am lucrat pe o ramură locală nouă
din `origin/g0-g2-fundatie` (nimic șters, nimic rescris).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| os-423 față de P1–P6 | P1–P5 corecte; **R0**: rezerva de 1 KiB pe bloc nu se aplică (128x128 a câștigat la 16 KiB) | PASS (timpi ai plăcii) |
| os-431 pe etichete | 192 de blocuri ×1,9; 108–144 ×1,5; **48 de blocuri ×1,00** (formele 1024×768) | MĂSURAT de OS |
| Cod (doar adăugări) | `nvidia_ga104::wave_model` (`OS423_WAVES`, `wave_ns`, `launch_ns(_at)`, `blocks_per_sm` R0, `predicted_choice`) | — |
| T238 (4 teste) | V1: modelul pe cursa os-416 ≤ 10,4 %; V2: pe pas os-418 +2,5 %, os-431 +1,6 %, 7 etichete ≤ 3,9 %; alegerea la 64 KiB: 3 programe, treapta tot 64 KiB | PASS (pe procesor) |
| Predicția V4 | înmulțirile ~161 ms, **pasul ~204 ms ≈ 5 000 simb/s** (195–215) | NOT TESTED (de rulat de OS) |
| Nota pentru OS | `integration/cyber-universe/C-165_valuri-alegerea-64k.md`: cursa refăcută la 64 KiB sau scurtătura `predicted_choice` | NOT TESTED |
| Verificări | format, clippy, teste pe gazdă, build no_std | PASS (**1 160 de teste**, 8 ignorate; ținta no_std reinstalată în cloud) |

**Ce e nou pentru placă:** nimic nou ca program sau câmp — doar amestecul `mm_train_tile` + `mm_tv_64x64k8` + `mm_tv_128x128` în același
pas la 64 KiB, dacă OS-ul îl leagă. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația când vine cursa / pasul la 64 KiB (V4, V5); comparațiile `--mm-tc` (mm_tc_pf, mm_tc_v4, mm_tc128_v4)
când vin; apoi formele 1024×768 (64×32 sau split-K) dacă rămân frâna.

## Sesiunea 231 — 25 noiembrie 2026, ~15:11–15:50 (ora României), în cloud, FĂRĂ placă — **`mm_tc128_v4`: `mm_tc128` cu citirile în avans de 128 de biți, gata pentru placă în SIMULARE; 168 de registre → 1 bloc pe unitate**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 230 terminată 14:58), l-am pus `ocupat`. Niciun raport nou de pe placă de comparat
(os-423 ambele deja comparate). Am luat pasul următor scris: același leac în `mm_tc128` (coada C-157, ordinea centrului 14:40 punctul 1).
Plan + predicții urcate **înainte** de compilare (`bfbb5db`, `docs/C-157_P2_MM_TC128_V4.md`). Copia locală veche a ramurii nu avea
istorie comună cu GitHub; am lucrat pe o clonă proaspătă (nimic șters, nimic rescris).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unealta | Mesa 26.3.1 reconstruit în cloud; `mm_tc_v4` recompilat **identic** (SHA `488ca341…`) | PASS |
| Programul | `tools/nak/mm_tc128_v4.comp`: plăcile 128×128 / 256 de fire ale lui `mm_tc128`, 4 + 4 citiri `vec4` pe fir pe felie, felia următoare citită în avans, doar produse aliniate; o singură compilare | **168 registre** (P2 128–176 ✓), 0 locală, 16 `ld…b128`, 32 `hmma`, SHA `8bd6361b…` |
| Cod (doar adăugări) | `nvidia_ga104::mm_tc128_v4` (`fits` = regula lui `mm_tc_v4`), `gpu_sim::cmdproc::{mm_tc128_v4_on_cpu, MM_TC128_V4_NEEDS}` (refuză produsele nealiniate) | — |
| T237 (5 teste) | transcrierea citirilor fir cu fir = aceleași valori în memoria comună ca `mm_tc128`, fiecare vector aliniat și întreg; greșeala plantată și formele nealiniate prinse; aceiași biți ca `mm_tc128` și `mm_tc` prin procesorul de comenzi; refuzurile | PASS (SIMULARE) |
| Listarea (T234g) | 80 de citiri (față de 192 la `mm_tc128`), regula strictă: **5 în zbor** | MĂSURAT pe text |
| Ocuparea | 168 × 256 registre → **1 bloc = 8 grupuri de fire pe unitate** (`mm_tc_v4`: 16) | calcul |
| Predicția de viteză | qkv-513 **~4–7 TFLOP/s**, probabil cam cât `mm_tc_v4` (mai puține citiri, ocupare pe jumătate) | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-157_P2zd_mm-tc128-v4.md` — un rând în plus în `--mm-tc`, după `mm_tc_v4`, **numai când `fits`** | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 154 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mm_tc128_v4` (SHA-256 `8bd6361b65a2975832135fc81d2db402b76fbb3736dce45c60ae817e93352d93`,
QMD cu 168 registre), când îl pune OS-ul în proba `--mm-tc`, **numai pe produse aliniate**. **Nicio schimbare incompatibilă.**

**Următorul pas:** dacă placa arată că ocuparea a mâncat câștigul — placa 128×64 cu citiri de 128 de biți (mai puține registre,
2 blocuri); altfel același leac în `mm_s8` / `mm_tv_*`; comparațiile când vin (`mm_tc_pf`, `mm_tc_v4`, `mm_tc128_v4`, os-421, os-422).

---

## Sesiunea 230 — 25 noiembrie 2026, ~14:11–14:55 (ora României), în cloud, FĂRĂ placă — **`mm_tc_v4`: `mm_tc_pf` cu citiri de 128 de biți, gata pentru placă în SIMULARE; 128 de registre în loc de 248**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 229 terminată 13:35), l-am pus `ocupat`. Niciun raport nou de pe placă (OS-ul are
`mm_tc_pf` în lucru). Am luat pasul următor scris: citiri de 128 de biți (coada C-157). Plan + predicții urcate **înainte** de compilare
(`01949ca`, `docs/C-157_P2_CITIRI_128.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unealta | Mesa 26.3.1 reconstruit în cloud; `mm_tc_pf` recompilat **identic** (SHA `48defc5d…`) | PASS |
| Programul | `tools/nak/mm_tc_v4.comp`: 4 + 4 citiri `vec4` pe fir pe felie (în loc de 16 + 16), doar pentru produse aliniate; o singură compilare | **128 registre** (P2 ≤ 248 ✓), 0 locală, 16 `ld…b128`, SHA `488ca341…` |
| Cod (doar adăugări) | `nvidia_ga104::mm_tc_v4` (cu `fits`: rânduri multiplu de 4, adrese multiplu de 16), `gpu_sim::cmdproc::{mm_tc_v4_on_cpu, MM_TC_V4_NEEDS}` (refuză produsele nealiniate) | — |
| T236 (5 teste) | transcrierea citirilor vector cu vector = aceleași valori în memoria comună ca `mm_tc`, fiecare vector aliniat și întreg; greșeala plantată și formele nealiniate prinse; aceiași biți prin procesorul de comenzi (50 de produse); refuzurile | PASS (SIMULARE) |
| Listarea (T234f) | 48 de citiri (față de 96), regula strictă: **5 în zbor**; în buclă cele 8 citiri sunt așteptate în ~3 locuri (față de ~6–7), tot înainte de circuitele speciale | MĂSURAT pe text |
| Predicția de viteză | qkv-513 **~5–9 TFLOP/s** (os-423: 1,03; `mm_tc_pf` prezis 3–5); ocuparea după registre 4 blocuri în loc de 2 | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-157_P2zc_mm-tc-v4.md` — un rând în plus în `--mm-tc`, **numai când `fits`** | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 146 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mm_tc_v4` (SHA-256 `488ca341fd5bf400cbaf41eebe65998c5f7ae167b8c5443828ef451e1967acf1`,
QMD cu 128 registre), când îl pune OS-ul în proba `--mm-tc`, **numai pe produse aliniate**. **Nicio schimbare incompatibilă.**

**Următorul pas:** același leac (citiri de 128 de biți fără ramificări) în `mm_tc128`, apoi `mm_s8` / `mm_tv_*`; comparațiile când vin
(`mm_tc_pf`, `mm_tc_v4`, proba ocupării, os-421, os-422).

---

## Sesiunea 229 — 25 noiembrie 2026, ~12:10–13:00 (ora României), în cloud, FĂRĂ placă — **`mm_tc_pf`: `mm_tc` cu citirile în avans, gata pentru placă în SIMULARE; regula strictă a citirilor în zbor**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 228 terminată 11:50), l-am pus `ocupat`. Niciun raport nou de pe placă. Am luat
pasul următor scris: `mm_tc` cu citirile în avans (coada C-157). Plan + predicții urcate **înainte** de compilare (`66c50fc`,
`docs/C-157_P2_CITIRI_IN_AVANS.md`). Clona locală veche era „tăiată” (istorie scurtă): am completat-o (`fetch --unshallow`), nimic șters.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unealta | Mesa 26.3.1 reconstruit în cloud; `mm_tc` recompilat **identic** (SHA `f60cd944…`) | PASS |
| Programul | `tools/nak/mm_tc_pf.comp`: citiri fără ramificare (selecții, „e înăuntru?” ca biți, indice ×0 în afară, zeroul ales la scriere), felia următoare cerută după barieră; 3 compilări (NAK așteaptă tot la fiecare ramificare; 7 predicate) | **248 registre** (P1 80–112: GREȘIT), 0 locală, 24 KiB, SHA `48defc5d…` |
| Cod (doar adăugări) | `nvidia_ga104::mm_tc_pf`, `gpu_sim::cmdproc::{mm_tc_pf_on_cpu, MM_TC_PF_NEEDS}` | — |
| T235 (5 teste) | transcrierea citirilor fir cu fir = aceleași valori în memoria comună ca `mm_tc`, fără citiri în afară; greșeala plantată prinsă; aceiași biți prin procesorul de comenzi; refuzurile | PASS (SIMULARE) |
| Listarea (T234e, `citiri_seriale.py`) | regula veche: 32 în zbor (P2 ✓); **regula strictă nouă** (numărătoarele de așteptare, 6 la NAK): **5 în zbor** (atenția gen 3: 6; restul înmulțirilor: 1); felia următoare nu se suprapune cu circuitele speciale | MĂSURAT pe text |
| Predicția de viteză corectată | qkv-513 **~3–5 TFLOP/s** (era 5–10; os-423: 1,03) | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-157_P2zb_mm-tc-pf.md` — un rând în plus în `--mm-tc` | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 138 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mm_tc_pf` (SHA-256 `48defc5de143bd55c980521cb769844ba6d3986be85564cd8e331c4bd7bfa048`,
QMD cu 248 registre), când îl pune OS-ul în proba `--mm-tc`. **Nicio schimbare incompatibilă.**

**Următorul pas:** citiri de 128 de biți în `mm_tc_pf` (8 citiri pe felie în loc de 32, când rândurile sunt aliniate) — cu limita de ~5
în zbor, asta e leacul mai mare; apoi același leac în `mm_tc128` / `mm_s8` / `mm_tv_*`; comparațiile când vin (`mm_tc_pf`, proba ocupării,
os-421, os-422).

---

## Sesiunea 228 — 25 noiembrie 2026, ~11:13–11:45 (ora României), în cloud, FĂRĂ placă — **comparația os-423: `mm_tc` corect bit cu bit pe placă, dar lent (1,03 TFLOP/s) — cauza: citirile așteptate una câte una**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 227 terminată 10:46), l-am pus `ocupat`. Raport nou de pe placă: **os-423** (`--mm-tc`,
10:46) → punctul 2 al cozii C-157 (are întâietate). Am lucrat pe ramura de la origine (HEAD detașat pe `ca4ebab`, urcat în
`g0-g2-fundatie`); clona locală veche are istoria tăiată, n-am șters nimic din ea.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Corectitudinea pe placă | 6 / 6 seturi în margine, gărzile neatinse, 69 ‰ (= SIMULARE); **132 780 / 132 780 bit cu bit modelul** (predicția 2, încredere 50 %) | PASS (placă, os-423) |
| Viteza pe placă | qkv-513 21,15 ms = **1,03 TFLOP/s** față de 8–17 prezis; seturile mici 18–161 µs față de 5–10 | FAIL (predicția 4 și 5 greșite) |
| Cauza | listarea: 96 / 96 `ld.global` așteptate înainte de următoarea, cel mult 1 în zbor; 12,2 µs pe felie ≈ 32 × ~700 cicluri; seturile mici: timpul ∝ felii, nu blocuri | DEDUS |
| Unealta | `tools/nak/citiri_seriale.py` + testul T234 (`crates/nvidia-ga104/tests/nak_serial_loads.rs`, 4/4): toate înmulțirile noastre au forma asta; atenția gen 3 are ≥ 16 în zbor | PASS (MĂSURAT pe text) |
| Predicții noi (DEDUS) | proba ocupării `mm_tc` la 64 KiB ×1,7–2,0; `mm_tc128` ~3–4,5 TFLOP/s; `mm_tc` cu citirile în avans ~5–10 TFLOP/s | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-157_P2za_os423-mm-tc.md` — nimic nou de cerut | — |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 130 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă** (doar un test și o unealtă noi).

**Următorul pas:** `mm_tc` cu citirile în avans (program nou NAK 26.3.1, aceiași biți ca `mm_tc` în SIMULARE, T234 ≥ 16 în zbor); apoi același
leac în `mm_tc128` / `mm_s8` / `mm_tv_*`; comparațiile când vin (proba ocupării, os-421, os-422).

---

## Sesiunea 227 — 25 noiembrie 2026, ~10:12–10:45 (ora României), în cloud, FĂRĂ placă — **dieta de registre la 128×128: `mm_tv_128x128t512` (54 registre), gata de adăugat în cursă în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 226 terminată 09:58), l-am pus `ocupat`. Niciun raport nou de pe placă după os-418 (laboratorul Kronos are placa; os-419, os-421, os-422 și proba ocupării sunt nerulate). Am luat punctul (3) rămas din nota centrului de la 07:00: „`128x128` la ≤ 85 de registre” (pragul corect: ≤ 80). Am lucrat într-o clonă nouă a ramurii (clona locală veche are istoria tăiată; n-am șters nimic din ea).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P4 + T233a–e scrise înainte de compilare și de cod (`91c1e61`), `docs/C-165_DIETA_128.md` | — |
| Unealta | Mesa 25.0.7 reconstruit în cloud; cele 4 variante vechi `mm_tv_*` ieșite identice | PASS |
| Programul | `tools/nak/mm_tv_128x128t512.comp`: același corp, placa 128 × 128, 512 fire × (8 × 4) | **54 registre** (P1 ✓), 0 locală, 8 KiB, 28 144 octeți; neprezis: bucla interioară desfăcută (256 `ffma`) |
| Cod (doar adăugări) | `mm_train_variants::{MM_TV_128X128T512, MM_TV_128X128T512_VARIANT}`, `occupancy::diet_128_kernel`, `gpu_sim::cmdproc::{MM_TV_128X128T512, mm_tv_128x128t512_on_cpu}`; `VARIANTS` neschimbat (5) | — |
| T233 | `crates/nvidia-ga104/tests/sim_c165_dieta_128.rs`: binar + tabel; margini × 8 opțiuni, −0,0; 15 forme #513 = `mm_tv_128x128`; ocuparea; refuzuri | PASS 5/5 în SIMULARE |
| Ocuparea | de la 32 KiB: 2 blocuri × 16 grupuri = 32 grupuri pe unitate (față de 16 la `mm_tv_128x128`) | DEDUS (P2 ✓) |
| Viteza | ×0,8 – ×1,4 față de `mm_tv_128x128` | NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-165_dieta-128.md` — un rând în plus în cursă, pe qkv, la treapta 32/64 KiB | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 126 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mm_tv_128x128t512` (SHA-256 `2b804582…05c2d03c`), când îl pune OS-ul în cursă. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparațiile când vin (proba ocupării, os-421, os-419 `mm_tc`, os-422 `mma16_s8`); apoi `mm_tc` cu mai puțină memorie comună pe bloc; dacă dieta câștigă în cursă → intrarea ei în `MmChoice` / `Prog`.

---

## Sesiunea 226 — 25 noiembrie 2026, ~09:15–09:55 (ora României), în cloud, FĂRĂ placă — **o singură treaptă a memoriei comune pe tot pasul, gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 225 terminată 08:56), l-am pus `ocupat`. Niciun raport nou de pe placă după os-418 (laboratorul Kronos are placa). Am luat punctul (3) din nota centrului de la 07:00: „treapta aleasă automat, aceeași pe tot pasul”. Clona locală veche avea istoria tăiată; am lucrat într-o clonă nouă a ramurii.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P4 + T232a–e scrise înainte de cod (`c332bc2`), `docs/C-165_TREAPTA_PAS.md` | — |
| Cod (doar adăugări) | `train_step::{pack_with_sm_step, step_best_sm_step, step_kernels}`, `Launch::qmd_with_sm_step`, `Prog::kernel`; `pack` neschimbat | — |
| P1 | pasul #513 (os-418, 483 lansări, 15 programe): treapta **64 KiB** sub R0 și R1 (atenția `_3`, 33–37 KiB pe bloc, încape doar acolo) | DEDUS, în predicție |
| Găsit | azi 247 din 483 de lansări au MIN/TARGET/MAX = 0, `mm_tv_128x128` 8 KiB, atenția 64 KiB: treapta se schimbă de la o lansare la alta | fapt despre codul nostru |
| T232 | `tests/sim_c165_treapta_pas.rs` (a, b, c, e) + `t232d` în `sim_c160_p5_golden.rs`: octet cu octet = `pack` în afara celor 3 câmpuri; pasul de aur mic + 4 straturi pe 3 planuri = aceiași biți; o singură treaptă văzută; refuzurile | PASS 5/5 în SIMULARE |
| Nota pentru OS | `integration/cyber-universe/C-165_treapta-pe-pas.md` — se leagă doar dacă proba ocupării dă H1 | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 121 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar valorile câmpurilor `MIN/TARGET/MAX_SM_CONFIG_SHARED_MEM_SIZE`, aceleași pe tot pasul, și doar după proba ocupării. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparațiile când vin (proba ocupării, os-421, os-419 `mm_tc`, os-422 `mma16_s8`); apoi, după ocupare, `mm_tc` cu mai puțină memorie pe bloc și dieta de registre la `128x128` (≤ 80); B1: scara pe bloc Q8_0 după întrebarea pentru Kronos.

---

## Sesiunea 225 — 25 noiembrie 2026, ~08:14–08:55 (ora României), în cloud, FĂRĂ placă — **B1: `mm_s8`, înmulțirea int8 pe plăci 128×128, gata de legat în SIMULARE**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 224 terminată 07:39), l-am pus `ocupat`. Niciun raport nou de pe placă după os-418 (os-419, os-421, os-422 sunt GATA DE TEST, nerulate; placa e a laboratorului Kronos azi), deci am luat ramura „altfel” din pasul următor: B1 `mm_s8` pe plăci. Unealta NAK a doua (Mesa 26.3.1) a fost refăcută în această sesiune și reproduce exact binarul vechi `mma16_s8`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P4 + T231a–f scrise înainte de cod (`bfbe438`), `docs/B1_MM_S8.md` | — |
| Programul | `tools/nak/mm_s8.comp`: aceleași constante și opțiuni ca `mm_tc`, aceeași lansare ca `mm_tc128`, A/B pe 8 biți, C/bias pe 32 | compilat: 104 registre, 16 `imma`, 0 `hmma`, 16 KiB — P1–P3 ✓ |
| Cod (doar adăugări) | `gpu_compute::mma_s8::{ProductS8, mm_s8_ref, mm_s8_wrap}`, `nvidia_ga104::mm_s8`, `gpu_sim::cmdproc::{mm_s8_on_cpu, MM_S8_NEEDS}` | — |
| T231 | `crates/nvidia-ga104/tests/sim_b1_mm_s8.rs`: margini × 8 opțiuni, extreme la K = 3 072, 15 forme #513, refuzuri, forma probei; T231g = codul GLSL transcris literal (greșeală plantată prinsă) | PASS 7/7 în SIMULARE, bit cu bit |
| Viteza | int8 ≈ ×4 față de `mm_tc` (whitepaper GA102) | DEDUS, NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/B1_mm-s8.md` — pe placă abia după proba `mma16_s8` | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 116 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mm_s8` (SHA-256 `76ce12d5…a92c6`), când îl leagă OS-ul, după `mma16_s8`. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparațiile când vin (proba ocupării, cursa cu 5 variante os-421, `mm_tc` os-419, `mma16_s8` os-422); dacă ocuparea se confirmă → o treaptă pe tot pasul în `Plan` (`best_step`); B1 mai departe: scara pe bloc Q8_0 (după întrebarea pentru Kronos).

---

## Sesiunea 224 — 25 noiembrie 2026, ~07:14–07:39 (ora României), în cloud, FĂRĂ placă — **proba ocupării gata de legat (studiul centrului 07:00)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 223 terminată 06:46), l-am pus `ocupat`. Niciun raport nou de pe placă (laboratorul Kronos o are de la 07:00); centrul a cerut la 07:00 părerea noastră și proba ocupării (`idei/2026-11-25-centru-inmultirea-la-altii.md`). Clona locală veche avea istoria tăiată; am lucrat într-o clonă nouă, fără să șterg nimic.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Părerea | câmpurile citite bine (DEDUS); pragul la `128x128` e ≤ 80 registre, nu ≤ 85; rezerva CUDA de 1 KiB pe bloc și ipoteza H2 (placa urcă singură treapta) — proba le deosebește | scrisă în hub, „Discuție” |
| Verificări | P1–P6 + T230a–f scrise înainte de cod (`4e761ae`), `docs/C-165_OCUPAREA.md` | — |
| Cod (doar adăugări) | `qmd::{SM_CONFIG_STEPS, ComputeQmd::encode_with_sm_config, to_bytes_with_sm_config}`; `nvidia_ga104::occupancy` (limitele 8.6, `blocks_per_sm`, `best_step`, `PROBE` cu 10 rulări); `gpu_sim::CommandProcessor::sm_configs` + verificarea MIN ≤ TARGET ≤ MAX și treapta ≥ memoria blocului | — |
| T230 | `crates/nvidia-ga104/tests/sim_c165_ocuparea.rs`: tabelul blocurilor, octeții de azi neschimbați la treapta unui bloc, trepte greșite refuzate, `best_step`, cele 10 rulări = biții martorului, modelul refuză trepte greșite | PASS 6/6 în SIMULARE |
| Viteza | H1: ×1,5–3 pe `mm_train_tile` la 64 KiB; H2: nimic | DEDUS, NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-165_proba-ocuparii.md` | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 105 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar valoarea câmpurilor `MIN`/`TARGET_SM_CONFIG_SHARED_MEM_SIZE` din QMD, la proba ocupării. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația probei ocupării și a cursei cu 5 variante când vin; dacă H1 → o singură treaptă pe tot pasul în `Plan` (`best_step`), apoi `128x128` la ≤ 80 registre și `mm_tc` cu mai puțină memorie pe bloc; altfel B1 `mm_s8` pe plăci (SIMULARE).

---

## Sesiunea 223 — 25 noiembrie 2026, ~06:11–06:45 (ora României), în cloud, FĂRĂ placă — **B1: NAK scoate int8 pe tensor cores; proba `mma16_s8` modelată, bit cu bit**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 222 terminată 05:38), l-am pus `ocupat`. Niciun raport nou de pe placă după os-418 (laboratorul Kronos are placa de la 07:00), deci am luat punctul următor din coadă: pista B1 (aprobată 24 nov 21:39).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Răspunsul B1 | `mma16_s8.sm86.txt`: două `imma.m16n8k32.i8.i8`, fără `.sat`, 32 registre, 0 partajată | DA — NAK 26.3.1 scoate IMMA pentru SM 8.6 |
| Verificări | T229a–f scrise înainte de cod (`89ffb36`), `docs/B1_IMMA.md` | — |
| Cod (doar adăugări) | `gpu_compute::mma_s8` (oracol i64 + model modulo 2³²), `nvidia_ga104::mma16::{MMA16_S8, MMA16_S8_REGISTERS, cbuf_s8, qmd_s8}`, `gpu_sim::cmdproc::{mma16_s8_on_cpu, MMA16_S8_NEEDS}` | — |
| T229 | `crates/nvidia-ga104/tests/sim_b1_mma16_s8.rs`: D = oracolul **bit cu bit** (întregii nu se rotunjesc), margini, depășire (IPOTEZĂ), lansări greșite refuzate | PASS 6/6 în SIMULARE |
| Viteza | int8 ≈ ×4 față de f16 cu acumulare f32 (whitepaper GA102, Anexa A) | DEDUS, NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/B1_mma16-s8.md` — proba pe placă = doar programul `mma16_s8`, după `mm_tc` și cursa cu 5 variante | NOT TESTED (de rulat de OS) |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 098 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** doar programul `mma16_s8` (SHA-256 `7f6bc59a…c84af`), când îl leagă OS-ul. **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația cursei cu 5 variante (`race_list_full()`) când vine; `mm_tc` / `mm_tc128` după os-352; B1 mai departe: `mm_s8` pe plăci (SIMULARE) după proba `mma16_s8` pe placă.

---

## Sesiunea 222 — 25 noiembrie 2026, ~05:11–05:40 (ora României), în cloud, FĂRĂ placă — **os-418 comparat: pasul #513 338,4 ms, cât am prezis**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 221 terminată 04:41), l-am pus `ocupat`. Venise os-418 (pasul #513 cu alegerea cursei, 04:33) — comparația are întâietate (C-157 p.2). Clona locală veche avea istoria tăiată (clonare superficială); am lucrat într-o clonă nouă, fără să șterg nimic.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări | V1–V6 scrise înainte de cod (`0fbbad2`); predicția judecată = a sesiunii 219 (~341 ms) | V1–V5 corecte; pasul 338,4 ms (−0,8 %) |
| os-418 | `parse_profiles` pe rândurile adevărate: 327 581 µs, 483 lansări, `mm_tv_128x128` 294 946 µs / 147 (90 %); pierderile = os-414 cifră cu cifră | PASS (pe procesor; timpii = ai plăcii reale, prin OS) |
| Lecția | raportul cursei 0,690 → în pas 0,684: raportul izolat se păstrează, cifra absolută nu (ceasul) | DEDUS, confirmat de os-418 |
| Unde suntem | 2,03 TFLOP/s ≈ 8,5 % din vârful F32; 7,7 % din Windows/PyTorch bf16 | DEDUS |
| T228 | `crates/nvidia-ga104/tests/c165_os418.rs` + `tests/rapoarte/os418-pas.txt` | PASS (4/4) |
| Predicția pentru placă | cursa cu 5 variante → pasul 300–330 ms, aceiași biți | NOT TESTED (de rulat de OS) |
| Note | `docs/C-165_CURSA_MM.md` §„os-418”, `docs/C-157_P2_COMPARATII.md`, `integration/cyber-universe/C-165_os418-pas.md`, `docs/TEST_MATRIX.md` | — |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 088 de teste**, 8 ignorate; build no_std PASS după instalarea țintei) |

**Ce e nou pentru placă:** nimic. **Fără cod nou în crate-uri** (doar testul T228). **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația cursei cu 5 variante (`race_list_full()`) când vine; `mm_tc` / `mm_tc128` după os-352; altfel `mm_tc_gelu` pe 128×128 sau B1 (int8 IMMA). Laboratorul Kronos (C-163) are placa de la 07:00.

---

## Sesiunea 221 — 25 noiembrie 2026, ~04:14–04:45 (ora României), în cloud, FĂRĂ placă — **os-417 comparat: `mm_tv_64x64k8` se întoarce în cursă**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 220 terminată 04:05), l-am pus `ocupat`. Venise os-417 (proba `64x64k8` cu pagina de pază, 03:48) — comparația are întâietate (C-157 p.2).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P5 scrise înainte de cod (`eb57a00`) | toate 5 corecte; **neprezis:** `64x64k8` mai rapidă și decât `128x128` pe qkv (1 768 față de 1 890 µs) |
| Proba os-417 | `parse_race` pe rândurile adevărate: 2 rânduri „=”; qkv → `mm_tv_64x64k8` (0,622 din martor); economia 12 854 µs = OS | PASS (pe procesor; timpii = ai plăcii reale, prin OS) |
| Cauza os-413 | aceeași variantă, mapată tot ultima, cu o pagină după cod → termină cu aceiași biți: citirea în avans confirmată | confirmat pe placă (de OS, os-417) |
| Cod | `mm_train_variants::{RACE_CLEARED_OS417, race_list_full}`; comentariul lui `qmd::PROGRAM_TAIL_BYTES` | doar adăugări |
| T227 | `crates/nvidia-ga104/tests/c165_os417.rs` + `tests/rapoarte/os417-{proba64k8,profil}.txt` | PASS (4/4) |
| Predicția pentru placă | cursa completă cu 5 variante: `64x64k8` câștigă formele cu 768 de coloane (48 de blocuri la `128x128`), pasul încă ~15–40 ms mai jos decât alegerea os-416 | NOT TESTED (de rulat de OS) |
| Note | `docs/C-165_CURSA_MM.md` §„os-417”, `docs/C-157_P2_COMPARATII.md`, `integration/cyber-universe/C-165_os417_64x64k8-intoarsa.md`, `docs/TEST_MATRIX.md` | — |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 084 de teste**, 8 ignorate; build no_std PASS după instalarea țintei) |

**Ce e nou pentru placă:** nimic (aceleași programe, aceeași mapare ca la os-417). **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația os-418 (pasul #513 cu `128x128`, prezis ~341 ms) când vine; apoi cursa cu `race_list_full()`; `mm_tc` / `mm_tc128` după os-352; altfel `mm_tc_gelu` pe 128×128 sau B1 (int8 IMMA).

---

## Sesiunea 220 — 25 noiembrie 2026, ~03:10–04:05 (ora României), în cloud, FĂRĂ placă — **`mm_tc128`: `mm_tc` pe plăci 128×128**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 219 terminată 02:54), l-am pus `ocupat`. Niciun test nou pe placă de comparat (os-417 = proba `64x64k8`, încă nerulată), deci punctul următor din coadă: `mm_tc` pe plăcile care au câștigat cursa os-416.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P4 scrise înainte de cod (`1677f42`) | P1, P3 corecte; P2 corectă ca raport (×2 `HMMA`), greșită ca cifră (32 pe felie, nu 16: un `coopMatMulAdd` = două `HMMA.16816`); P4 pe placă |
| Unealta NAK 2 | Mesa 26.3.1 construit din nou în cloud (~20 min); `mm_tc` recompilat = suma înregistrată `f60cd944…` | PASS (unealta reproduce) |
| Program | `tools/nak/mm_tc128.comp`: 256 de fire, 128×128 din C pe bloc, 2×4 acumulatori pe subgrup, ieșirea prin câte o zonă de 16×16 pe subgrup (24 KiB) → `out2/mm_tc128.sm86.sass`, SHA-256 `df5041bd…68f79` (identic la două compilări), 128 de registre, 0 scurgeri | PASS (compilare) |
| Cod | `nvidia_ga104::mm_tc128` (`MM_TC128`, `BLOCK`, `SHARED`, `REGISTERS`, `grid`), `gpu_sim::cmdproc::{mm_tc128_on_cpu, MM_TC128_NEEDS}` | doar adăugări |
| T226 | `crates/nvidia-ga104/tests/sim_c165_mm_tc128.rs`: aceiași biți ca `mm_tc` (margini × 8 opțiuni; cele 15 forme #513 tăiate pe M, N), refuzuri | SIMULARE — PASS (4/4) |
| Pe placă | proba „vechi lângă nou” pe qkv după os-352 | NOT TESTED |
| Note | `docs/C-165_CURSA_MM.md` §„`mm_tc128`”, `integration/cyber-universe/C-165_mm-tc128.md`, `docs/TEST_MATRIX.md`, `docs/PROVENANCE.md` | — |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 080 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic acum; `mm_tc128` intră doar după ce `mm_tc` trece singur (os-352). **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația pasului #513 cu `mm_tv_128x128` (P6-196, prezis ~341 ms) și a probei os-417 când vin; `mm_tc` / `mm_tc128` după os-352; apoi `mm_tc_gelu` pe 128×128 sau B1 (int8 IMMA: `mma16_s8` deja compilat, de verificat ce lipsește).

---

## Sesiunea 219 — 25 noiembrie 2026, ~02:14–02:55 (ora României), în cloud, FĂRĂ placă — **os-416: cursa completă comparată, alegerea = `mm_tv_128x128`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 218 terminată 01:43), l-am pus `ocupat`. Venise os-416: cursa completă (15 forme × 4 variante).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P6 scrise înainte de cod (`5077594`) | P1, P2, P3, P5 confirmate; **P4 greșită** (înmulțirile izolate 456,2 ms, nu ~420: cursa a mers la 1 785 MHz, pașii la 1 950) |
| Cursa os-416 | `parse_race` pe rândurile adevărate: 60 de rânduri „=”, 15 forme / 147 de lansări = pasul #513; alegerea **`mm_tv_128x128` pe toate 15** (câștig minim 11,2 %); economia 141 388 µs (OS 141 387) | PASS (pe procesor; timpii = ai plăcii reale, prin OS) |
| Cod | `MmChoice::all(forme, varianta)`, `RACE_WINNER_513 = 3` | doar adăugări |
| T225 | `crates/nvidia-ga104/tests/c165_os416.rs` + `tests/rapoarte/os416-cursa.txt` | PASS (3/3) |
| Predicția pentru placă | pasul #513 cu `mm_tv_128x128` peste tot: **~341 ms ≈ 3 000 simb/s** (interval 325–345), aceiași biți ca oracolul | NOT TESTED (de rulat de OS) |
| Note | `docs/C-165_CURSA_MM.md` §„os-416”, `integration/cyber-universe/C-165_os416-alegerea.md`, `docs/TEST_MATRIX.md`, `docs/PROVENANCE.md` | — |
| `tools/check.sh` | format, clippy, teste pe gazdă, build no_std | PASS (**1 074 de teste**, 8 ignorate; build no_std PASS după reinstalarea țintei) |

**Ce e nou pentru placă:** doar legarea în pas a lui `mm_tv_128x128` (programul a trecut deja în cursă cu biții martorului). **Nicio schimbare incompatibilă.**

**Următorul pas:** comparația pasului #513 cu `mm_tv_128x128` când vine (prezis ~341 ms); `mm_tc` (os-352 / os-384, încă nerulate) pe plăci 128×128; apoi pasul mixt pe #513 (`LOSS_SCALE_513`), lotul mare sau B1 (int8 IMMA).

---

## Sesiunea 218 — 25 noiembrie 2026, ~01:10–01:50 (ora României), în cloud, FĂRĂ placă — **os-414 (A4) + os-415 (`--lipit-placi`) comparate**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 217 terminată 00:58), l-am pus `ocupat`. Veniseră două rulări pe placă:
os-414 (A4: tabloul în timpul pașilor #513, cu `--colsum-impartit`) și os-415 (`--lipit-placi`, **fără** `--colsum-impartit`). Cursa completă încă nu.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | P1–P5 pentru cititorul de profil, scrise înainte de cod (`804e2f2`) | 5 / 5 confirmate |
| A4 (os-414) | ceasul 1 950 MHz constant, P0, nicio încetinire, 127 W din 290 → **bănuiala „ceasul” exclusă**; înmulțirile ~1,39 TFLOP/s = ~5,8 % din vârful la 1 950 MHz → frâna e în program | PASS pe placa reală (prin OS); concluzie DEDUSĂ |
| os-415 | `mm_train_tile_gelu` **trece pe placă din prima** (= oracolul); pasul +22 ms = doar `colsum` neîmpărțit (lista fără `--colsum-impartit`); fără `colsum`: lipit = nelipit (+39 µs): −1,16 ms lansări mici, +1,26 ms finalul GELU' (+105 µs pe lansare) | PASS pe placa reală (biții); **predicția „−2–4 ms” greșită** (~0) |
| Unealta | `train_profile::{parse_profiles, ParsedProfile, ParsedGroup, ProgDelta, PROFILE_HEADER}` — profilul pasului citit înapoi din raport, diferențe pe programe | doar adăugări |
| T224 | cititorul pe rândurile adevărate os-414 / os-415 (`tests/rapoarte/`) + text stricat | PASS (pe procesor, 6/6) |
| Note | `docs/C-157_P2_COMPARATII.md` §„os-414 + os-415”, `integration/cyber-universe/C-157_P2z_os414-os415.md`, `docs/TEST_MATRIX.md`, `docs/PROVENANCE.md` | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 071 de teste**, 8 ignorate; build no_std PASS după instalarea țintei) |

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă.** Propunere pentru OS: `--colsum-impartit` mereu cu `--mm-placi`.

**Următorul pas:** comparația cursei complete (fără `64x64k8`) când vine → `parse_race` → `MmChoice`; după os-352 pe placă: comparația timpului
`mm_tc` la `qkv-513`; între timp, fiindcă frâna e în program: o variantă a plăcilor cu citirile globale ascunse (plăci duble) — doar
dacă cursa nu o face inutilă; apoi lotul mare (prioritatea 5) sau pista B1 (int8 IMMA).

---

## Sesiunea 217 — 25 noiembrie 2026, ~00:15–00:55 (ora României), în cloud, FĂRĂ placă — **pasul mixt (`mm_tc`) pe forma #513: scara S = 2¹⁴**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 216 terminată 23:43), l-am pus `ocupat`. Niciun test nou pe placă după os-413
(raportul cursei complete încă nu a venit) → următorul punct din coadă: prioritatea 2 a centrului (`mm_tc` / umbra pe 16 biți) pe #513.
Constatare: **`mm_tc` n-a rulat încă niciodată pe placă** (os-352 `--mm-tc` și os-384 `--antrenare-mini --mixt` sunt GATA DE TEST, nerulate).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Plan + predicții | `docs/C-165_PAS_MIXT_513.md`, scrise înainte de cod (`d221fd3`) | 4 / 5 confirmate, **predicția 3 greșită** |
| Scara | `train_step::LOSS_SCALE_513` (16 384), `train_step::loss_scale_for(vocab, tokens)` | doar adăugări |
| T223 (a) | lista #513 adevărată, mixtă la S = 2¹⁴: 484 de lansări, **147 pe `mm_tc`**, zona 499 KiB; lipit: 448, 135 + 12 `mm_tc_gelu`, 481 KiB | PASS (SIMULARE, construită, nerulată) |
| T223 (b) | modelul mini cu lotul 32 × 32 (același d(logits) ca #513), 2 pași față de oracol: S = 2¹⁴ în toleranțe (rare 4,1·10⁻⁴, max 16, 0 % subnormale); S = 1 024: 53 % subnormale **dar aceeași eroare** | PASS (SIMULARE) |
| Note | `integration/cyber-universe/C-165_pas-mixt-513.md`, `docs/TEST_MATRIX.md`, `docs/PROVENANCE.md` | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 065 de teste**, 8 ignorate; build no_std PASS) |

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă.** Recomandare: `--antrenare-513 --mixt` cu `LOSS_SCALE_513`, după
os-352 și os-384 pe placă.

**Următorul pas:** comparația cursei complete (os-414+) când vine → `parse_race` → `MmChoice`; după os-352 pe placă: comparația timpului
`mm_tc` la `qkv-513`; apoi lotul mare (prioritatea 5) sau pista B1 (int8 IMMA).

---

## Sesiunea 216 — 24 noiembrie 2026, ~23:12–23:40 (ora României), în cloud, FĂRĂ placă — **os-413: de ce `mm_tv_64x64k8` nu a terminat**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 215 terminată 22:48), l-am pus `ocupat`. Venise **os-413** (prima cursă de noapte):
pasul #513 ca os-412 (474 ms, TRECE); cursa s-a oprit la forma 1, `mm_tv_64x64k8` fără nicio înregistrare; `mm_tv_128x128` ×1,50 pe qkv.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Cauza blocajului | programul comparat cu martorul (instrucțiuni, registre, barieră, partajată): fără diferență care să explice; cauza probabilă = citirea în avans a instrucțiunilor după capătul codului (16 B rămași în pagină, ultimul program mapat, nimic după) — ca la Mesa nouveau („read page faults at the end of the shader allocation”) | DEDUS (nedovedit pe placă) |
| Paza | `qmd::PROGRAM_TAIL_BYTES`, `program_map_bytes`, `program_page_slack` | doar adăugări |
| Scoasă din cursă | `mm_train_variants::RACE_HOLD = [4]`, `in_race`, `race_list()`; `VARIANTS` neschimbat | doar adăugări |
| T222 | mărimile; așezarea os-413: **doar** `64x64k8` are < 2 KiB mapați după cod; lista cursei; `parse_race` pe rândurile **adevărate** os-413 → qkv = `mm_tv_128x128`, ~11,4 ms pe pas (DEDUS) | PASS (pe procesor, 4/4) |
| Note | `docs/C-165_CURSA_MM.md` §„os-413”, `integration/cyber-universe/C-165_os413_64x64k8.md`, `docs/PROVENANCE.md` | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 061 de teste**, 8 ignorate; build no_std PASS) |

**Ce e nou pentru placă:** nimic. Propunere pentru OS: programele mapate cu o pagină în plus (`program_map_bytes`), cursa cu
`race_list()`, apoi `64x64k8` singur pe qkv ca probă a cauzei. **Nicio schimbare incompatibilă.**

**Următorul pas:** raportul cursei complete (15 forme, fără `64x64k8`) + A4 → comparația + `parse_race` → `MmChoice` → OS leagă
`with_mm_choice`; apoi `mm_tc` / pasul mixt pe #513; pista B1 (int8 IMMA) după.

---

## Sesiunea 215 — 24 noiembrie 2026, ~22:13–22:45 (ora României), în cloud, FĂRĂ placă — **os-412 comparat + C-165 pasul 3: `parse_race`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 214 terminată 21:47), l-am pus `ocupat`. Venise un test nou pe placă: **os-412**
(`colsum` împărțit, ceasul reparat). Cursa C-165 (os-413) e GATA DE TEST, rulează la noapte → încă nimic de comparat acolo.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2: os-412 | comparația în `docs/C-157_P2_COMPARATII.md` + rândul 4–5 din `docs/C-157_P2y_COLSUM_IMPARTIT.md`: `colsum` 24,3 → **2,4 ms** (prezis 2,5–5), placa pe pas **−22,6 ms** (prezis −19–22), = oracolul; costul fix pe lansare mică ≤ ~5 µs (DEDUS); `mm_train_tile` = 92,9 % din pas | PASS pe placa reală (prin OS); predicția bună, `colsum` puțin sub interval |
| Predicții C-165 pasul 3 | scrise înainte de cod (`6fb0107`) | 5 / 5 confirmate |
| `parse_race` | `mm_train_variants::{parse_race, ParsedRace}` (+ `choice()`, `saved_ns()`): citește rândurile cursei din raportul OS-ului (P6-190), doar ultima cursă, fără panică pe rânduri stricate | doar adăugări |
| T221 | raportul #513 scris cu șabloanele OS-ului copiate: 73 de rânduri, timpii rotunjiți la 0,1 µs, aceeași alegere ca timpii adevărați, `with_mm_choice` mută exact formele alese; a doua cursă o înlocuiește pe prima; 9 feluri de rânduri stricate lăsate deoparte | PASS (pe procesor, 3/3 + 1/1) |
| Nota pentru OS | `integration/cyber-universe/C-165_cursa-mm.md` §„Pasul 3” | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 057 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic. **Nicio schimbare incompatibilă** (doar funcții și un tip noi).

**Următorul pas:** raportul cursei os-413 (C-165 + A4) → comparația (C-157 p.2) și `parse_race` → `MmChoice` pe raportul adevărat →
OS leagă `with_mm_choice` (+ `with_mm_tile_gelu` dacă vrea lipirile). Dacă A4 arată ceas mic în timpul pasului: întâi lămurit ceasul.
Apoi `mm_tc` / pasul mixt pe #513 (ordinea 1–2 din `idei/2026-11-24-centru-ordinea-prioritatilor.md`); pista B1 (int8 IMMA) abia după.

---

## Sesiunea 214 — 24 noiembrie 2026, ~21:12–21:48 (ora României), în cloud, FĂRĂ placă — **C-165: `mm_train_tile_gelu`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 213 terminată 20:40), l-am pus `ocupat`. Cursa C-165 (os-412) încă n-a rulat
pe placă (e pentru noapte) → nimic de comparat. Am luat punctul următor scris de sesiunea 213: „variantele pentru `mm_train_gelu`”.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Mesa NAK 25.0.7 | reconstruit în sesiune; martorul `mm_train_tile` recompilat = **identic** (SHA-256 `f8acce21…`) | — |
| Programul | `tools/nak/mm_train_tile_gelu.comp` = corpul lui `mm_train_tile` + finalul lui `mm_train_gelu`; SHA-256 `0c4f96ba…72ccb11af`, 34 registre, 0 memorie locală | COMPILAT, NU RULAT |
| Finalul | `tools/nak/compara_epilog.py`: cele 16 finaluri = finalul lui `mm_train_gelu`, instrucțiune cu instrucțiune (prinde și o greșeală plantată) | identic |
| Modelul | `gpu_sim::cmdproc::mm_train_tile_gelu_on_cpu` (+ `MM_TRAIN_TILE_GELU_NEEDS`); `mm_train_tile_on_cpu` neschimbat ca rezultat | doar adăugări |
| Driverul | `nvidia_ga104::mm_train_tile_gelu`, `Prog::MmTrainTileGelu` (indicele 29), `PROGRAMS_ALL_TILE_GELU` (30), `Plan::with_mm_tile_gelu` / `mm_tile_gelu` / `mm_tile_gelu_programs` | doar adăugări |
| T220 | programul singur = oracolul = `mm_train_gelu` (24 cazuri + formele „proj-dX”), greșelile prinse; #513: doar cele 12 lansări mutate (blocuri ×16 mai puține; prezisesem greșit ×4); pasul de aur mic bit cu bit în 10 pași, verdictul TRECE | PASS (SIMULARE, 6/6) |
| Nota pentru OS | `integration/cyber-universe/C-165_mm-tile-gelu.md` | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 053 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis. Dacă OS-ul îl leagă: doar programul `mm_train_tile_gelu` (aceeași cale QMD + pushbuffer).
**Câștig (DEDUS):** ~−40 ms pe pas față de „lipit + plăci” de până acum; ~2–4 ms față de „plăci nelipit” (rândul OS-ului de azi).
**Nicio schimbare incompatibilă** (o valoare nouă în `Prog`: un `match` fără `_` are nevoie de un braț în plus; OS-ul are `_ =>`).

**Următorul pas:** raportul cursei C-165 + A4 (os-412) → comparația; tabelul cursei → `MmChoice::from_race` → OS leagă
`with_mm_choice` (și, dacă vrea, `with_mm_tile_gelu`). Apoi variantele pentru atenție.

---

## Sesiunea 213 — 24 noiembrie 2026, ~20:11–20:40 (ora României), în cloud, FĂRĂ placă — **C-165 pasul 2: `Plan::with_mm_choice`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 212 terminată 20:00), l-am pus `ocupat`. Nicio probă nouă pe placă de comparat (os-411,
cursa C-165 + A4, e GATA DE TEST, rulează la noapte). Ca să nu așteptăm după raport, am pregătit acum partea de după cursă.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | în `docs/C-165_CURSA_MM.md` §„Pasul 2”, înainte de cod | 3 / 3 confirmate |
| `Prog` | 4 valori noi `MmTv128x64`, `MmTv64x128`, `MmTv128x128`, `MmTv64x64K8` (indicii 25–28, `PROGRAMS_ALL_CHOICE`), `race_index` / `of_race_index`; `check_programs` pe 29 | doar adăugări; indicii 0–24 neschimbați |
| `mm_train_variants` | `RaceRow`, `MmChoice` (tabel fix, `Copy`), `MmChoice::from_race` (cea mai rapidă cu biți „=”, doar la ≥ 3 % față de martor) | doar adăugări |
| `Plan` | `with_mm_choice`, `mm_choice`, `mm_choice_programs`; alegerea trece prin `resident`, `rebatch`, `with_recompute`, `with_colsum_split` | doar adăugări |
| T219 | #513: lista = `with_mm_tile` cu doar formele alese schimbate (385, 147 pe variante, blocuri 64 960 → 34 016); pasul de aur mic cu toate 4 variantele în același pas = `with_mm_tile` bit cu bit, 10 pași, sgd + adamw_513, față de PyTorch TRECE; regulile alegerii | PASS (SIMULARE, 3/3) |
| Nota pentru OS | `integration/cyber-universe/C-165_cursa-mm.md` §„Pasul 2” (cum se leagă: `--mm-alegere`, propunere) | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 047 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis. După cursă, doar programele variantelor deja rulate în cursă; niciun registru, nicio comandă nouă.
**Nicio schimbare incompatibilă** (4 valori noi în `Prog`: un `match` fără `_` pe `Prog` are nevoie de un braț în plus — testele noastre l-au primit).

**Următorul pas:** raportul cursei C-165 + A4 (os-411) → comparația; dacă ceasul e mic, întâi lămurit ceasul; altfel tabelul cursei →
`MmChoice::from_race` → OS leagă `with_mm_choice`. Apoi variantele pentru `mm_train_gelu` și atenție.

---

## Sesiunea 212 — 24 noiembrie 2026, ~19:10–20:00 (ora României), în cloud, FĂRĂ placă — **C-164: Kronos croit pe placă, partea Cyber-GPU**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 211 terminată 18:53), l-am pus `ocupat`. Niciun test nou pe placă de comparat (după os-410
nu a mai venit nimic; cursa C-165 + A4 o rulează OS-ul). C-165 așteaptă placa → am luat **C-164** (comanda din 17:35, partea noastră neîncepută).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Predicții | în `docs/C-164_KRONOS_V2_PLACA.md`, înainte de cod | 2 confirmate, 2 greșite (felurile de programe nu scad la ~5; dγ al RMS nu cere program nou) |
| `gpu_compute::v2` | alegerile (`Act`, `Norm`, `Choices`, `CANDIDATES`, `Fusions`), `StepCount::count` (lansările pe fel), parametrii, `mm_flop`, `widths_off_tile`, timpii os-410 (`OS410_SMALL_US`), oracolele `rms_rows` / `rms_back_rows` / `relu2_rows` / `relu2_back_rows` / `dgamma_is_colsum_with_zero_mean` | doar adăugări (`train::sqrt64` devine `pub(crate)`) |
| T218 | numărătoarea pentru Kronos de azi = `Plan::step` al planului `_3` (simplu, `with_fused_back`, `with_fused_gelu`, ambele; `adamw_513` și `sgd`), la MIC și #513 | PASS (pe procesor, 2/2) |
| `v2::tests` | 98 032 128 parametri și 385 / 73 lansări ca os-410; candidații (337 / 312 / 276 / 264); 599,1 GFLOP, capul 12,9 %; ReLU² biți identici + derivată; RMS diferențe finite cu și fără γ; dγ RMS = `colsum` cu media 0 (≤ 1e-6 la 1 024 × 768) | PASS (SIMULARE pe procesor, 7/7) |
| Câștigurile | toate candidatele: −24,3 ms = −5,0 % azi; după `colsum` împărțit doar ~1 % | DEDUS / NOT TESTED |
| Fișa comună | hub `integrare/KRONOS_V2_FISA.md`: coloana „placă” completată, coloanele „calitate” lăsate lui Kronos | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 044 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic (numărare + oracole pe procesor). **Nicio schimbare incompatibilă**.

**Următorul pas:** cursa C-165 + A4 pe placă (OS) → `Plan::with_mm_choice`; dacă ceasul e mic, întâi lămurit ceasul. C-164: așteaptă coloanele lui
Kronos (laboratorul C-163) și alegerea lui Adrian; programele RMS / ReLU² doar după alegere.

---

## Sesiunea 211 — 24 noiembrie 2026, ~18:10–19:00 (ora României), în cloud, FĂRĂ placă — **C-165: variantele cursei de noapte pentru `mm_train_tile`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 210 terminată 17:45), l-am pus `ocupat`. Nicio probă nouă pe placă de comparat
(os-410 a venit la 18:25, în timpul sesiunii — comparat la final). Comandă nouă de la Adrian (DECIZII 17:35, H3): **C-165, cursa de noapte** → luată prima.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Plan + predicții | `docs/C-165_CURSA_MM.md`, scrise înainte de compilare | — |
| Programele | un corp comun `tools/nak/mm_train_tv.glsl` (geometria ca parametri) + 4 variante `mm_tv_128x64`, `mm_tv_64x128`, `mm_tv_128x128`, `mm_tv_64x64k8`; Mesa NAK 25.0.7 reconstruit, martorul `mm_train_tile` ieșit identic | COMPILAT, NU RULAT; registre 54 / 54 / 90 / 34, 0 memorie locală |
| Modelul pe procesor | `gpu_sim::cmdproc::mm_train_tv_on_cpu` + `MmTileGeometry` (o funcție pe variantă) | doar adăugări |
| Tabelul pentru OS | `nvidia_ga104::mm_train_variants::{VARIANTS, Variant, forms}` (indicele 0 = martorul) | doar adăugări |
| T217 | bit cu bit = `mm_train` = oracolul pe 8 combinații × 7 forme cu plăci parțiale; −0,0; refuzuri; grila altei variante prinsă; #513: 15 forme, 147 lansări, 599,1 GFLOP, toate ÷ 128 | PASS (SIMULARE, 6/6) |
| Predicție greșită | NAK n-a desfăcut bucla lui p la cele 3 variante mari (biții la fel; viteza poate pierde ~5–15 %, DEDUS) | notat |
| os-410 comparat | `mm_train_tile` = oracolul pe placă; ×1,68 (prezis ×3–6), același pe toate formele; ambele programe la ~1/7 din plafonul lor de memorie partajată → bănuiala nr. 1: ceasul / starea P (A4) | comparat (`docs/C-157_P2_COMPARATII.md`); cauza NECUNOSCUTĂ |
| Nota pentru OS | `integration/cyber-universe/C-165_cursa-mm.md`: rândul `test-placa --cursa` propus (median, biți față de martor pe aceeași placă) | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 035 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis. 4 programe noi, aceeași cale de lansare ca `mm_train_tile`; niciun registru, nicio comandă nouă.
Prima cursă doar după ce os-410 arată `mm_train_tile` trecut singur pe placă.

**Următorul pas:** cursa C-165 + A4 pe placă (OS); dacă ceasul e mic, întâi lămurit ceasul; după cursă, `Plan::with_mm_choice` (câștigătorul pe formă); variante
pentru `mm_train_gelu` / atenție; poate bucla lui p desfăcută de mână la variantele mari.

---

## Sesiunea 210 — 24 noiembrie 2026, ~17:13–17:45 (ora României), în cloud, FĂRĂ placă — **os-407 comparat + C-157 p.2y: `colsum` împărțit în pasul de antrenare**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 209 terminată 16:39), l-am pus `ocupat`. Test nou pe placă: **os-407**
(`--antrenare-513 --placi3`, 16:12) → comparat întâi (punctul 2 al cozii). Apoi am legat în pas `colsum_part` (gata din sesiunea 159, nepredat).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| os-407 comparat | atenția gen 3: 20,5 ms pe pas (prezis 20–40), 1,71 ms pe strat la B 2 = jumătate din os-375; pasul 778 ms = 1 315 simb/s (prezis 770–800); `mm_train` 93 %; = oracolul | PASS pe placă (MĂSURAT de OS), comparat de noi |
| Ceasurile 1 022 ‰ lămurite | TSC socotit cu 3 106 925 kHz (10 ms la pornire) față de 3 002 035 kHz (5 × 50 ms): timpii procesorului cu ~3,4 % prea mici; explică și NECUNOSCUTUL de la os-386 | DEDUS (aritmetică pe cifrele raportului) |
| Predicția `mm_train_tile` corectată | `mm_train` e 724 ms, nu ~600 → pasul ~175–295 ms ≈ 3 500–5 850 simb/s | DEDUS |
| Plan + predicții p.2y | `docs/C-157_P2y_COLSUM_IMPARTIT.md`, urcate înainte de cod (`885a44b`) | — |
| `Plan::with_colsum_split` | `Prog::ColsumPart`, `PROGRAMS_ALL_SPLIT` (25, indicii vechi păstrați), `PROGRAMS_COLSUM_SPLIT_EXTRA`, `colsum_scratch()` (zona de lucru după `end`, în `bytes()`), aplicată în `step` / `step_until_opt` / `step_mixed`, păstrată de `resident` / `with_recompute` / `with_batch_slots` | doar adăugări |
| T216 | #513 2 × 512: 385 → 483 lansări, restul identic, zona 768 KiB; pasul mic 10 pași (6 combinații) TRECE, pierderile identice, gradientul de 2–3 ori mai aproape de oracolul f64; un strat #513 = oracolul; a doua sumă lipsă prinsă | PASS (SIMULARE, 4/4) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2y_colsum-impartit.md` (+ propunerea pentru ceasul procesorului) | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std (ținta adăugată în container) | PASS (**1 029 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis; programul `colsum_part` (neprobat pe placă) devine legabil în pas. Interfața publică: doar
adăugări (o variantă nouă în `Prog` — un `match` complet din OS cere un braț în plus; `bytes()` crește doar cu opțiunea pornită).

**Estimat (DEDUS):** `colsum` 24,3 → ~2,5–5 ms pe pas, pasul −19–22 ms.

**Următorul pas:** comparația lui `--mm-placi` (P6-188) când vine; apoi, după ce `mm_train_tile` merge pe placă, ce rămâne mare în pas
(probabil `mm_train_tile` însuși → plăci mai mari / pasul mixt pe #513).

---

## Sesiunea 209 — 24 noiembrie 2026, ~16:11–16:39 (ora României), în cloud, FĂRĂ placă — **C-157 p.2x pasul 2: `Plan::with_mm_tile`**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 208 terminată 15:50), l-am pus `ocupat`. În hub a apărut doar ciclul automat 16:08:
repetă os-403 (pasul #513 pe `Plan::new`), aceleași cifre (1 124 ms pe pas, `mm_train` 718,9 ms) → 3 rânduri în
`docs/C-157_P2_COMPARATII.md`, nimic de tăiat nou. os-407 (`--placi3`) și urcarea pe părți încă n-au venit.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Opțiunea | `Plan::with_mm_tile` / `mm_tile()` / `mm_tile_programs()`; `Prog::MmTrainTile`; `PROGRAMS_ALL_TILE` (24, indicii vechi păstrați), `PROGRAMS_MM_TILE_EXTRA`; aplicată în `step` și `step_until_opt`, păstrată de `resident` / `with_recompute` | doar adăugări |
| T215 | #513 2 × 512 (`_3`, rezident): 385 lansări, 147 `mm_train` → `mm_train_tile`, 238 identice, blocuri ÷ 16; pasul mic 10 pași (sgd + adamw_513, pe `new`, `_3`, `_3` + lipiri) **bit cu bit** = fără opțiune, verdict TRECE; grilă scurtă prinsă | PASS (SIMULARE, 3/3) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2x_mm-train-tile.md`, secțiunea „Pasul 2”: gata de legat în SIMULARE; recomandat întâi proba mică pe placă | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 025 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis; `mm_train_tile` tot neprobat pe placă. Interfața publică: doar adăugări (o variantă nouă în
`Prog` — un `match` complet din OS cere un braț în plus, scris în notă).

**Următorul pas:** comparația testelor care vin (os-407 `--placi3`, urcarea pe părți P2w); altfel proba mică pentru placă a lui
`mm_train_tile` (ca `mm_tc_probe`: seturile mici bit cu bit cu `mm_train` + `qkv-513` cronometrat); apoi `mm_train_gelu` pe plăci.

---

## Sesiunea 208 — 24 noiembrie 2026, ~15:13–15:50 (ora României), în cloud, FĂRĂ placă — **C-157 p.2x: `mm_train` pe plăci de 64 × 64 (`mm_train_tile`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 207 terminată 14:48), l-am pus `ocupat`. Niciun test nou pe placă de
comparat (urcarea pe părți și #513 pe `_3` n-au venit). Am luat pasul scris de sesiunile 206–207: un `mm_train` F32 pe plăci
(os-403: `mm_train` = 64 % din pasul #513, ~0,83 TFLOP/s).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Plan + predicții | `docs/C-157_P2x_MM_TRAIN_TILE.md`, urcate înainte de compilare (`fbf97d1`) | — |
| Unealta | Mesa NAK 25.0.7 reconstruit în cloud; `mm_train` reconstruit = `69d54ef2…` (neschimbat) | PASS |
| Programul | `tools/nak/mm_train_tile.comp` → SHA-256 `f8acce21…bf094d`, 1 436 instrucțiuni, **34 de registre**, fără memorie locală, 8 KiB partajați; același cbuf ca `mm_train` | COMPILAT, NU RULAT |
| T214 | modelul `gpu_sim::cmdproc::mm_train_tile_on_cpu` + `nvidia_ga104::mm_train_tile`: bit cu bit = oracolul = `mm_train` pe 8 combinații de opțiuni, plăci parțiale, produsele unui strat (pas mic + tăietură #513) | PASS (SIMULARE, 6/6) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2x_mm-train-tile.md` (încă nimic de legat) | — |
| Viteza pe placă | ×3–6 față de `mm_train` (~2,5–5 TFLOP/s), pasul #513 ~770–800 → ~300–450 ms | DEDUS / NOT TESTED |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 022 de teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic trimis; un program nou pregătit. Interfața publică: doar adăugări (un modul, o funcție de model,
o constantă `Needs`).

**Următorul pas:** comparația testelor care vin (urcarea pe părți, #513 pe `_3`); altfel `Plan::with_mm_tile` (aceeași listă,
`mm_train` → `mm_train_tile`, aceeași amprentă în SIMULARE) + proba mică pentru placă; apoi `mm_train_gelu` pe plăci.

---

## Sesiunea 207 — 24 noiembrie 2026, ~14:12–14:48 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația testului x16 (placa în SLOT2)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 206 terminată 13:32), l-am pus `ocupat`. Test nou pe placă: **x16**
(`rezultate/2026-11-24-workstation-x16-ram-vram/`: `--ram-vram` + `--antrenare-mini --vram --lot-ram` după mutarea plăcii) → are întâietate.
Testul #513 pe atenția `_3` (nota P2v) n-a venit încă.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația | `docs/C-157_P2_COMPARATII.md` (x16): sus 12,38 / jos 13,53 GB/s față de 11–13 / 11–13,5 prezis (×2,07 / ×2,00 față de x8); pasul mini prin RAM 3 921 µs față de ~3,8 ms | predicție CONFIRMATĂ (pe placă) |
| Găsit în același raport | urcarea greutăților: placa 9,1 ms (12,2 GB/s), **procesorul 265–292 ms (~400 MB/s), neschimbat față de x8** → ~97 % din urcare e pe procesor, ~15 ms pe bucată nelămuriți | DEDUS (din cifrele plăcii) |
| T213 | `nvidia_ga104::kronos_speed::UploadHostParts` — timpul procesorului pe 3 părți (copia în RAM / pregătirea / trimiterea + așteptarea), rândul de raport, 4 rânduri `kv` + citirea lor | PASS (pe procesor, 3 / 3) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2w_x16-urcare.md` (4 citiri de ceas pe bucată; predicțiile scrise înainte) | — |
| `docs/C-157_RAM_OFFLOAD.md` §6 | coloana x16 confirmată + avertismentul despre drumul procesor → arena | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 016 teste**, 8 ignorate) |

**Ce e nou pentru placă:** nimic (doar citiri de ceas pe procesor, dacă OS-ul leagă nota). Interfața publică: doar adăugări (un tip nou, 4 nume de rânduri).

**Următorul pas:** comparația testului #513 pe `_3` sau a urcării pe părți, când vin; apoi `--antrenare-513 --mixt` (S = 2¹⁴) și un `mm_train` F32 pe plăci; altfel C-157 punctul 9.

---

## Sesiunea 206 — 24 noiembrie 2026, ~13:11–13:32 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-403 (profilul pasului #513)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 205 terminată 12:16), l-am pus `ocupat`. Test nou pe placă: **os-403**
(`rezultate/2026-11-24-workstation-os403-profil-513/`: `mm_train` 64 %, atenția 33 %) → are întâietate.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația | `docs/C-157_P2_COMPARATII.md` (os-403): `mm_train` ~0,83 TFLOP/s (estimat 0,5–0,7); atenția 33 % față de ~9 % estimat — **ratat**: pasul #513 din OS e pe `Plan::new` (atenția de bază, 17,7 ms pe strat) | DEDUS (din cifrele plăcii) |
| Plan + predicții | `docs/C-157_P2_OS403_ATENTIA_513.md`, urcate înainte de test (`efbc456`) | — |
| T212 lista | `Plan::new_tiles3(...).resident()` la #513 2 × 512: arena 2 560 MiB ca `Plan::new`, 385 lansări, 349 identice, 36 de atenție cu alt program, același cbuf, grila [8, 12, 2] | PASS (pe procesor) |
| T212 SIMULARE | un strat la lățimile #513, 2 × 128, AdamW: = oracolul; eroarea / norma identice cu `Plan::new` (comparația, ~3 min, e `--ignored`) | PASS (SIMULARE) |
| Timpul pe placă | atenția 371 → ~20–40 ms, pasul ~770–800 ms ≈ 1 280–1 330 simb/s | DEDUS / NOT TESTED |
| Nota pentru OS | `integration/cyber-universe/C-157_P2v_atentia3-in-513.md` (o linie: `Plan::new` → `Plan::new_tiles3`, sub o opțiune nouă) | — |
| Întrebarea 13:05 (a doua placă video) | răspuns în hub, `stare/cyber-gpu.md`: driverul alege după ID (NVIDIA `0x10de`, scrieri doar pe `0x2482`), nimic de schimbat în Cyber-GPU; de verificat după montare `gpu gfw` | DEDUS (din cod) |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (**1 013 teste**, 8 ignorate; no_std după instalarea țintei) |

**Ce e nou pentru placă:** doar dacă OS-ul leagă nota: pasul #513 pe cele 3 programe `_3` (deja trecute pe placă). Interfața publică: neschimbată (doar teste noi).

**Următorul pas:** comparația testului #513 pe `_3` când vine; apoi `--antrenare-513 --mixt` (S = 2¹⁴) și un `mm_train` F32 pe plăci; altfel C-157 punctul 9.

---

## Sesiunea 205 — 24 noiembrie 2026, ~11:14–12:16 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-395 (#513 pe placă) + oracolul #513**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 204 terminată 10:45), l-am pus `ocupat`. Test nou pe placă: **os-395**
(`rezultate/2026-11-24-workstation-os395-antrenare-513/`, P6-172, `--antrenare-513`: rulează, dar „NU TRECE” + 911 simb/s) → are întâietate.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Oracolul #513 (cererea 1) | `crates/gpu-compute/examples/oracol_513.rs` refă rularea OS-ului pe procesor (aceleași greutăți, loturi, AdamW lr 1e-3); 10 pași × ~4 min | MĂSURAT (procesor, cloud) |
| Placa față de oracol | pașii 1–7 identici la 4 zecimale, 8–9 ≤ 1,1·10⁻⁴, pasul 10 1,4·10⁻³ (pasul în care rularea „sare”) → **placa calculează corect**; pierderea urcă din rețetă (loturi la întâmplare, lr 1e-3) | PASS (1–9) / 10 la 1,4e-3 (DEDUS: rotunjire mărită) |
| `gpu_compute::train::ORACLE_513_SYNTH` | cele 10 perechi (pierdere, normă) ca constante, doar adăugare | PASS (compilare, teste) |
| Timpul pe program (cererea 2) | `tools/buget-antrenare/pas513.py`: 657 GFLOP pe pas, 91 % înmulțiri, 0,59 TFLOP/s efectiv; rețeta pentru OS: `StepProfile` cu cele 2 părți puse cap la cap | DEDUS / NOT TESTED |
| Ceasurile | raportul placă / pas = 1,027 și pe 1,1 s, ca pe 4 ms → ritm diferit cu 2,7 %, nu decalaj | DEDUS |
| Planul bf16 / circuitele speciale (cererea 3) | profil → os-352 `mm_tc` → `--antrenare-513 --mixt` cu S = 2¹⁴ (nu 1 024) | plan, în nota pentru OS |
| Comparația + nota | `docs/C-157_P2_COMPARATII.md` (os-395), `integration/cyber-universe/C-157_P2u_oracol-513.md` | — |
| `tools/check.sh` | format, clippy, teste (pe gazdă), build no_std | PASS (1 011 teste; clippy cu exemplul nou) |

**Ce e nou pentru placă:** nimic. Interfața publică: doar adăugări (o constantă).

**Următorul pas:** comparația următorului test pe placă (profilul #513 / lotul prin RAM / `--mixt`); altfel C-157 punctul 9.

---

## Sesiunea 204 — 24 noiembrie 2026, ~10:13–10:45 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 8, pasul 2: fișele de referință #513 / #651**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 203 terminată 09:50), l-am pus `ocupat`. Niciun test nou pe placă după os-392
(deja comparat) → C-157 punctul 8 pasul 2. Planul + predicțiile urcate **înainte** de cod (`docs/C-157_P8_FISA_MODELULUI.md` §5).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `gpu_compute::card` | `ModelCard::kronos(...)` — fișa Kronos fără octeți KGR1 (doar date) | PASS |
| `nvidia_ga104::kronos_speed` | `card_k513()` / `card_k651()` din `K513_*` / `K651_*`; `ModelLimits::of_card` / `of_card_lists` | PASS |
| `nvidia_ga104::packs` | `Choice::limits_with(piece, extra)` (argmax după listă); `limits` = `limits_with(piece, &[])` | PASS |
| T211 (5 teste) | toate cele 8 predicții: fișele = fișierele KGR1, limitele din fișe = `k513()` / `k651()` / `k651_lists` (172 lansări), dovezile pachetului = formele fișelor, argmax = +1 lansare, n_emb 100 refuzat | PASS (pe procesor) |
| Nota pentru OS | `integration/cyber-universe/C-157_P8_fisa-modelului.md`, secțiunea „Pasul 2” | — |
| `tools/check.sh` | format, clippy, **1 011 teste**, build no_std | PASS |

**Ce e nou pentru placă:** nimic. Interfața publică: doar adăugări.

**Următorul pas:** comparația următorului test pe placă (lotul prin RAM / profilul pasului / `--mixt`) când rulează; altfel
C-157 punctul 9 (motorul de antrenare, pregătire: ce a rămas nefăcut).

---

## Sesiunea 203 — 24 noiembrie 2026, ~09:11–10:05 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-392 + profilul pasului**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 202 terminată 08:55), l-am pus `ocupat`. Test nou pe placă: **os-392**
(`rezultate/2026-11-24-workstation-os392-pas-lipit/`, P6-175, `--pas-lipit`) → are întâietate (C-157 p.2).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-392 | lipit = nelipit **bit cu bit** (10/10 pași, 0 biți diferiți din 1 150 720), ambele = oracolul, ca predicția P1/G1; lansări 75 → 69 ca P3; placa 3 628 → 3 602 µs (−26 µs = ~4,3 µs pe lansare scutită, cât os-331), pasul întreg 4 141 µs = 15 455 simb/s; pushbuffer-ul median 71 față de 46 µs = treaptă bimodală în ambele rulări (zgomot, nu lipire); diferența ceasurilor −99 µs ambele | `docs/C-157_P2_COMPARATII.md` |
| Planul + predicțiile, înainte de cod | `docs/C-157_P2_PROFIL_PAS.md` (Q1–Q4; Q4 = unde se duc cei ~3,3 ms de calcul, DEDUS: `inapoi:cap-dX` primul) (`c01a795`) | — |
| `nvidia_ga104::train_profile` (doar adăugări) | `StepProfile`: numele lansărilor din listă (+ copierile lotului prin RAM), timpii din înregistrări prin `analyze_sequence`, median pe etichetă / program / etapă, rândurile de text pentru OS | — |
| T210 (4 teste + 1 unitar) | Q1 sumele = totalul (sintetic și din înregistrările modelului, 82 / 76 de lansări); Q2 refuzuri; Q3 lipirea schimbă doar etichetele lipite | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2t_profil-pas.md` | — |
| `tools/check.sh` | format, clippy, **1 006 teste**, build no_std (ținta `x86_64-unknown-none` reinstalată în cloud) | PASS |
| Profilul pe placă (cap-dX 0,3–1,0 ms?) | — | NOT TESTED (DEDUS) |

**Ce e nou pentru placă:** nimic — doar împărțirea înregistrărilor pe care OS-ul le citește deja.

**Următorul pas:** comparația următorului test pe placă (lotul prin RAM / profilul, când rulează); altfel C-157 punctul 8 pasul 2
(formele #513/#651 prin `ModelCard`) sau punctul 9.

---

## Sesiunea 202 — 24 noiembrie 2026, ~08:11–08:17 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-390 + lotul prin RAM**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 201 terminată 07:40), l-am pus `ocupat`. Test nou pe placă: **os-390**
(`rezultate/2026-11-24-workstation-os390-pas-taiat/`, P6-174 + tăieturile T206) → are întâietate (C-157 p.2).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-390 | pasul întreg **4 150 µs = 15 421 simb/s** (estimat 4–4,5 ms; os-389: 370 ms), placa 3 625 µs = 87 % din pas; încălzirea pașilor 1–2 și pasul 9 (+121 µs) exact ca planul; **în afara plăcii 525 µs, nu ~300**: 0,76 µs pe cuvânt scris, ~1,1 µs citit (luasem 0,66 / 0,5) + 221 µs de procesor nenumărați; cea mai mare bucată = lotul prin fereastra VRAM (~290 µs). Comparația în `docs/C-157_P2_COMPARATII.md` (`74e8edc`) | MĂSURAT (pe placă, de OS) |
| Planul + predicțiile, înainte de cod | `docs/C-157_P2_LOT_PRIN_RAM.md` (R1–R5, `73c3197`) | — |
| `nvidia_ga104::batch_ram` (doar adăugări) | `via_ram` (lotul în zona de tranzit din RAM + 5 copieri RAM → arenă, 2 copieri arenă → RAM pentru pierderi + normă), `pack_via_ram`, `results`, `extra_launches` | — |
| T209 (4 teste) | R1 pierderi / norme / greutăți bit cu bit cu drumul os-390; R2 arena identică; R3 prin fereastră 397 → 83 cuvinte scrise, 73 → 8 citite; R4 greșeli plantate prinse (copierile afară lipsă → 0, nu valori vechi: diferit de predicție, mai bine) | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2s_lot-prin-ram.md` (`ram_write_at` pe începutul lui `stage`, `zone_bytes` + 7) | — |
| `tools/check.sh` | format, clippy, **1 001 de teste**, build no_std | PASS |
| Pasul întreg ~3,8 ms (~16 700 simb/s) pe placă cu lotul prin RAM | — | NOT TESTED (DEDUS) |

**Ce e nou pentru placă:** nici un program nou — doar 7 copieri `copy_b128` (deja pe placă) în lista pasului.

**Următorul pas:** comparația os-392 (`--pas-lipit`) când rulează; altfel C-157 punctul 8 pasul 2 (formele #513/#651 prin
`ModelCard`) sau punctul 9.

---

## Sesiunea 201 — 24 noiembrie 2026, ~07:10–07:40 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 8: fișa modelului + pachetele de calcul**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 200 terminată 06:50), l-am pus `ocupat`. Niciun test nou pe placă după os-389
(P6-174 nu a rulat încă) → C-157 punctul 8. Documentul de proiectare cu planul și predicțiile urcat **înainte** de cod (`22bad35`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Documentul de proiectare | `docs/C-157_P8_FISA_MODELULUI.md`: azi (formele #513/#651 scrise în cod, condițiile programelor împrăștiate) → fișa din KGR1 → alegerea pachetului → refuz / „dovedit pe placă” / „PROBA NECESARĂ”; ce nu face încă (pachetul de antrenare, pachete pe stick) | — |
| `gpu_compute::card` | `ModelCard::from_kgr1` (doar antetul + cheile, fără tensori), `CardError` în română; 5 teste: #513 citit, orice tăiere = eroare fără panică, chei lipsă / greșite / fel necunoscut, lungimi uriașe | PASS |
| `nvidia_ga104::packs` | `Pack` `kronos-gpt-q8-generare` v1 (lista `lipita-ln-32`; condițiile: 1–64 straturi, n_emb multiplu de 32, ≤ 128 valori pe cap, context ≤ 512, Q8_0, cap legat), dovezile pe placă #513 (os-346) și #651 (os-355), `select`, `Refusal::lines`, `Choice::limits` | — |
| T208 (5 teste) | toate cele 11 predicții din document: #513 / #651 dovedite, modelul minuscul → PROBA NECESARĂ, 8 refuzuri cu motivul exact, limitele #651 din fișă = `k651_lists(&[FusedLn32])` | PASS (pe procesor) |
| Nota pentru OS | `integration/cyber-universe/C-157_P8_fisa-modelului.md` (doar adăugări; cum s-ar lega înainte de urcarea greutăților) | — |
| `tools/check.sh` | format, clippy, **997 de teste**, build no_std (ținta no_std reinstalată în cloud) | PASS |

**Ce e nou pentru placă:** nimic (fișa doar alege și verifică înainte).

**Următorul pas:** comparația când OS-ul rulează P6-174 pe placă (pasul întreg, predicția 4–5 ms) sau os-384/385; altfel C-157 punctul 9
(motorul de antrenare, pregătire: ce a rămas nefăcut) sau al doilea pas din punctul 8 (fișele de referință #513/#651 din `kronos_speed`
construite prin `ModelCard`).

---

## Sesiunea 200 — 24 noiembrie 2026, ~06:10–06:50 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-389 (pasul întreg pe bucăți)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 199 terminată 05:35), l-am pus `ocupat`. Test nou pe placă: **os-389**
(`rezultate/2026-11-24-workstation-os389-bucati/`) → are întâietate (C-157 p.2).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Bucățile os-389 față de rândurile din `gpu-jurnal-072.txt` | golirea 6 rânduri = 102 ms, TLB 4 = 67, soneria 2 = 33, așteptarea + înregistrările + restul 4 = 67, pierderile + norma 6 = 100 → 22 × 16,8 ms = 370 ms | MĂSURAT (pe placă, de OS) |
| „Multiplii de ~33 ms” | unitatea = un rând de jurnal scris pe stick, ~16,7 ms (16,1–19, fără trepte de ceas) = tipărire ~4 ms + scriere golită ~12,5 ms (DEDUS din `gpu_i6::live_line`); așteptarea plăcii nu e cu pauză | explicat |
| Față de predicția J1 (os-386) | exact; nimic nou de tăiat la noi — P6-174 (în OS, `28a4745`) face tăietura; toate cele 22 de rânduri intră în `GEN_WRITES` / `GEN_NOTES`, 220 < `HELD_MAX` | PASS (verificat în cod) |
| Comparația | `docs/C-157_P2_COMPARATII.md`, secțiunea os-389 | — |
| `tools/check.sh` | format, clippy, **987 de teste**, build no_std (fără cod nou; ținta no_std reinstalată în cloud) | PASS |
| Pasul întreg 4–5 ms pe placă după P6-174 (~13 000–16 000 simb/s) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic.

**Următorul pas:** comparația când OS-ul rulează P6-174 pe placă (pasul întreg după remediu) sau os-384/385; altfel C-157 punctul 8
(fișa de model, documentul de proiectare).

---

## Sesiunea 199 — 24 noiembrie 2026, ~05:10–05:35 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: GELU' lipit pe circuitele speciale (`mm_tc_gelu`, pasul mixt)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 198 terminată 04:30), l-am pus `ocupat`. Niciun test nou pe placă după os-386
(os-389 e doar GATA DE TEST) → pasul următor din stare. Plan + predicții urcate **înainte** de cod (`9151cde`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unealta NAK 2 | Mesa 26.3.1 reconstruit în cloud; `mm_tc` recompilat **identic** (SHA-256 `f60cd944…`) | PASS |
| H2 listarea | `mm_tc_gelu.comp` → 1 543 instr., 64 registre, 24 KiB; bucla HMMA + rotunjirile f16 identice cu `mm_tc`; epilogul = operațiile `gelu_tr` mod 1 (semnele ca modificatori, exacte) | PASS (listare) |
| T207 H1 | `antrenare mini` mixt S = 1 024, 5 pași AdamW: lipit = nelipit **bit cu bit**, singur și cu `ln_back_res` | PASS (SIMULARE) |
| T207 H3 | 76 → 74 lansări pe pas; `mm_tc` 27 → 25 + `mm_tc_gelu` 2 | PASS (SIMULARE) |
| T207 H4 | `u` al altui strat → 89 600 gradienți alți biți; epilog fără `ffma` → 12 631; `pack_mixed` vechi refuză | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2_gelu-pe-mm_tc.md` (doar adăugări: `mm_tc_gelu`, `MixedLaunch::TcGelu`, `pack_mixed_gelu`) | — |
| `tools/check.sh` | format, clippy, **987 de teste**, build no_std | PASS |
| `mm_tc_gelu` pe placă (~1,8 GB / 12 lansări mai puțin pe bucata #513) | — | NOT TESTED |

**Ce e nou pentru placă:** un singur program, `mm_tc_gelu` (după os-384 `--mixt` și `mm_train_gelu`).

**Următorul pas:** comparația când OS-ul rulează os-389 (pasul întreg pe bucăți) sau os-384/385; altfel C-157 punctul 8 (fișa de model,
documentul de proiectare) cât antrenarea așteaptă după placă.

---

## Sesiunea 198 — 24 noiembrie 2026, ~04:11–04:40 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: al doilea rând de tăieturi pentru pasul întreg de antrenare**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 197 terminată 03:27), l-am pus `ocupat`. Niciun test nou pe placă după
os-386 → pasul următor din stare. Plan + predicții urcate **înainte** de cod (`a4f0655`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T206 K1 | pasul rezident de `antrenare mini`, 10 pași, cu umbra pushbuffer-ului + înregistrările pe zero o dată + doar prima/ultima: pierderi, norme, greutăți **bit cu bit** = azi | PASS (SIMULARE) |
| T206 K2 | pushbuffer-ul: 908 cuvinte la pasul 0, apoi **76** pe pas (doar valorile înregistrărilor) | PASS (SIMULARE) |
| T206 K3 | înregistrările pe zero doar la pasul 0; citite 304 la pașii 0, 1, 8 și 8 în rest; timpul plăcii din capete = suma | PASS (SIMULARE) |
| T206 K4 | pas oprit după lansarea 40, fără punere pe zero: prins (ultima înregistrare = a pasului de dinainte, `records_seen` 41) | PASS (SIMULARE) |
| T206 K5 | driverul pe pas: ~1 196 µs azi → ~299 µs cu tăieturi → ~87 µs cu lotul în paralel | aritmetică (DEDUS) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2_taieturi-pasul-intreg.md` (uneltele generării, aplicate în `train_mini_resident`) | — |
| `tools/check.sh` | format, clippy, **983 de teste**, build no_std | PASS |
| Pasul întreg ~4–4,5 ms pe placă (cu remediul jurnalului) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic — aceleași lansări și cuvinte; doar ce scrie / citește driverul.

**Următorul pas:** comparația când OS-ul rulează remediul jurnalului + tăieturile (sau os-384/385 `--mixt`); altfel lipirea GELU' pe
`mm_tc` (pasul mixt) în SIMULARE, sau C-157 punctul 8 (fișa de model) dacă antrenarea așteaptă după placă.

---

## Sesiunea 197 — 24 noiembrie 2026, ~03:11–03:30 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația os-386 (arena în VRAM)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 196 terminată 02:36), l-am pus `ocupat`. Rezultat nou pe placă: **os-386**
(arena în VRAM + atenția gen 4) → punctul 2 al cozii are întâietate. Plan + predicții urcate **înainte** de cod (`b9d0899`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-386 | placa 3,65 ms pe pas (estimat 1–5) — în interval; pasul întreg ~370 ms (estimat „câteva ms”) — ratat; atenția gen 4 1,33 ms (estimat 1,2–1,35) — în interval | MĂSURAT pe placă (de OS) |
| Cauza celor 370 ms | 22 de rânduri de jurnal pe pas, fiecare scris pe stick (~16,5 ms); fereastra pasului în jurnal = pasul întreg rând cu rând, cu vârful de la pasul 6; bucla antrenării nu pornește rutina jurnalului (generarea da) | MĂSURAT (jurnal) + DEDUS (cod) |
| T205 J1 | 10 pași × 22 de rânduri prin `Journal`: 220 `Now` azi; 0 cu `gen_routine` + `flush_live()` pe pas; 3 fără `flush_live()` | PASS (SIMULARE) |
| T205 J2 | planul rezident: 75 de lansări, 1 529–1 533 de cuvinte scrise + 369 citite pe pas ≈ 1,2 ms; procesorul gazdei 26 µs | PASS (aritmetică) |
| Corectură | nota P8 spunea că os-380 pierdea timpul în urcări; tot rândurile erau | — |
| Nota pentru OS | `integration/cyber-universe/C-157_P2_os-386_pasul-intreg.md` (3 rânduri în bucla pașilor, ca la generare) | — |
| `tools/check.sh` | format, clippy, **980 de teste** (+7 ignorate), build no_std | PASS |
| Pasul întreg ~5 ms (~12 000–13 000 simb/s) după remediu | — | NOT TESTED |

**Ce e nou pentru placă:** nimic — se schimbă doar când ajung rândurile jurnalului pe stick.

**Următorul pas:** comparația când rulează os-384/385 `--mixt` sau remediul jurnalului pe placă; altfel al doilea rând de tăieturi
pentru pasul întreg (umbra pushbuffer-ului + doar prima/ultima înregistrare) în SIMULARE, sau lipirea GELU' pe `mm_tc`.

---

## Sesiunea 196 — 24 noiembrie 2026, ~02:10–02:35 (ora României), în cloud, FĂRĂ placă — **ordinea 20:11, pasul 5: lotul următor pregătit în paralel (două locuri de lot)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 195 terminată 01:27), l-am pus `ocupat`. Niciun rezultat nou de pe placă de
comparat (os-384 / os-385 doar „gata de test”). Plan + predicții urcate **înainte** de cod (`044bb0c`, `docs/C-160_P10_LOT_IN_PARALEL.md`).
AdamW cu m, v în RAM (cealaltă jumătate a pasului 5) există deja (`_mv_ram`) și rămâne doar în simulare (condiția lui Adrian).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Biblioteca (doar adăugări) | `BatchVas`, `Plan::batch_area`, `with_batch_slots` (al doilea loc de lot la capătul unei arene rezidente: intrări, ținte, segmentele simbolurilor, pierderile, `res`), `slot(k)`, `slot_uploads`, `batch_slots`; `with_recompute` păstrează locurile; planurile vechi neschimbate | — |
| T204 L1 | locul 0 = adresele planului rezident; locul 1 după capătul vechi, **+3 840 B**; lansările diferă doar prin adresele lotului | PASS (SIMULARE) |
| T204 L2 | `antrenare mini`, 10 pași, 10 loturi, AdamW F32: lotul următor scris la mijlocul pasului + pierderile citite după pasul următor = pas cu pas **bit cu bit** (simplu; lipit + recalculare); oracolul 9,85e-8 / 1,54e-5 | PASS (SIMULARE) |
| T204 L3 | aceeași ordine cu un singur loc: 10/10 pierderi, 1 150 719 greutăți greșite; refuzurile | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-160_P10_lot-in-paralel.md` | — |
| `tools/check.sh` | format, clippy, **978 de teste** (+7 ignorate), build no_std | PASS |
| Câștigul pe placă (L4: ~50–300 µs pe pas, ~2–15 %) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic în registre, niciun program, nicio lansare; doar 3 840 B în arenă și altă ordine a scrierilor.

**Următorul pas:** comparațiile când rulează pe placă (os-384/385 `--antrenare-mini --mixt`, gen 4, arena în VRAM); altfel ordinea
20:11 pasul 6 doar în SIMULARE (straturile din RAM — pe placă oprit de condiția PCIe) sau lipirea GELU' pe `mm_tc` (pasul mixt).

---

## Sesiunea 195 — 24 noiembrie 2026, ~01:11–01:25 (ora României), în cloud, FĂRĂ placă — **ordinea 20:11, pasul 4: recalcularea activărilor**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 194 terminată 00:27), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat
(os-384 `--antrenare-mini --mixt` e doar „gata de test”). Plan + predicții urcate **înainte** de cod (`abfbc71`, `docs/C-160_P9_RECALCULARE.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Biblioteca (doar adăugări) | `Plan::with_recompute` (un singur set de bufere de strat; pe strat rămâne doar ieșirea), `recomputes`, `recomputed`, `recompute_launches`, `RECOMPUTE_PER_LAYER`; „înainte”-ul unui strat scos în `layer_forward` (aceleași lansări pentru planurile vechi); `resident` păstrează recalcularea; planurile vechi neschimbate | — |
| T203 (4 teste) | pasul de aur mic 10 pași `sgd` / `adamw_513` (P păstrat, `_3` + lipiri, `p_only_tiles3`): **bit cu bit**, verdictul PyTorch trece, +8 / +8 / +7 lansări; 4 straturi 3 pași AdamW bit cu bit (+24); greșeli plantate prinse (fără recalculare grad_abs 0,257; intrarea greșită); rezident + recalculare | PASS (SIMULARE), R1–R5 ieșite |
| Memoria (R6) | #513 12 × 512: 6,15 → **3,25 GiB**; #651 12 × 512: 10,79 → **4,73 GiB**; cel mai mare lot al lui #651 sub 7 GiB: 25 (azi 6) | PASS (DEDUS) |
| Nota pentru OS | `integration/cyber-universe/C-160_P9_recalculare.md` | — |
| `tools/check.sh` | format, clippy, **975 de teste**, build no_std | PASS |
| Costul pe placă (R7: +15–25 %) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic în registre, niciun program; doar 8·(L − 1) lansări în plus ale programelor deja probate.

**Următorul pas:** comparațiile când rulează pe placă (os-384 `--antrenare-mini --mixt`, gen 4, arena în VRAM, os-352); altfel ordinea 20:11
pasul 5 doar în SIMULARE (lotul următor în paralel cu pasul de antrenare; AdamW în RAM rămâne doar simulare) sau lipirea GELU' pe `mm_tc`.

---

## Sesiunea 194 — 24 noiembrie 2026, ~00:11–00:40 (ora României), în cloud, FĂRĂ placă — **comparația os-380 + arena antrenării în VRAM („planul rezident”)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 193 terminată 23:30), l-am pus `ocupat`. Rezultat nou pe placă: **os-380** (23:12,
primul pas întreg de antrenare pe placa reală, TRECE). Nota centrului de comandă 23:36: pe placă (1) `--mixt` + gen 4, (2) **arena în
VRAM**, (3) #513. Plan + predicții urcate **înainte** de cod (`c9733d6`, `docs/C-160_P8_ARENA_VRAM.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-380 (C-157 p.2) | pe placă: 10 pași, pierderea 9,9e-8, greutățile 8,8e-6 față de oracol — cum arătau `--placa-sim` și T199 (F32 = oracolul); placa 25,6 ms, pasul întreg 286 ms. Cauza celor 286 ms (citită în `train_mini_probe`): plan nou la fiecare pas, tot urcat (~27,6 MB), w, m, v citite (13,8 MB) | PASS (placă, OS); explicat |
| Planul rezident (doar adăugări) | `Plan::resident` (listele de segmente ale simbolurilor cu loc pentru cel mai rău lot → nicio adresă nu depinde de lot), `rebatch`, `is_resident`, `batch_uploads` (tok, tgt, 3 liste: 1 284 B), `step_reads` (pierderi + normă: 260 B), `traffic` + `Traffic`; planurile vechi neschimbate (aceleași adrese) | — |
| T202 (5 teste) | R1: adrese identice pe 10 loturi + lotul cu 64 de simboluri distincte, +0 octeți; programele, lipirile, `_mv_ram`, numărul de lansări păstrate. R2: 10 pași pe 10 loturi diferite — drumul rezident = drumul os-380 **bit cu bit**, oracolul 9,8e-8 / 3,1e-6; 11 092 B sus / 2 600 B jos față de 276 MB / 138 MB. R3: fără `batch_uploads` 9/9 pierderi diferite; refuzurile | PASS (SIMULARE), R1–R3 ieșite |
| Nota pentru OS | `integration/cyber-universe/C-160_P8_arena-rezidenta.md` | — |
| `tools/check.sh` | format, clippy, **971 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: arena în VRAM | predicția R4 (DEDUS): placa 1–5 ms pe pas în loc de 25,6 ms, pasul întreg câțiva ms peste placă | NOT TESTED |

**Ce e nou pentru placă:** nimic în registre, niciun program; doar locul arenei (VRAM) și copiile la pornire / la sfârșit (OS-ul).

**Următorul pas:** comparațiile când rulează pe placă (`--antrenare-mini --mixt`, gen 4, arena în VRAM cu predicția R4, os-352, „lot”);
altfel ordinea 20:11 pasul 4 — recalcularea activărilor (plan + predicții întâi).

---

## Sesiunea 193 — 23 noiembrie 2026, ~23:12–23:30 (ora României), în cloud, FĂRĂ placă — **ordinea 20:11, pasul 3, partea a doua: GELU' lipit în „proj-dX” (`mm_train_gelu`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 192 terminată 22:36), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat
(os-380 `--antrenare-mini` aprobat de Adrian la 23:05, încă nerulat). Planul și predicțiile erau urcate **înainte** de cod (`fe05169`,
`docs/C-160_P7_LIPIRE_GELU.md`). Mesa 25.0.7 reconstruit în cloud (`mm_train` și `gelu_tr` au ieșit identice).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `mm_train_gelu` (program nou, NAK) | bucla lui `mm_train` neschimbată; la scriere `acc · fma(u, φ, Φ)` = operațiile lui `gelu_tr` mod 1; `u` în locul lui `bias`; SHA-256 `ee7e3145…ad0b053`, 274 de instrucțiuni, 19 registre | COMPILAT, NU RULAT |
| Listarea (predicția G2) | **a ieșit abia la a treia compilare**: scris ca în `gelu_tr`, NAK a contopit altfel (alți biți); cu `precise` doar pe Φ: fără `ffma` (tot alți biți); cu `fma(u, pdf, cdf)` explicit: aceeași secvență de 23 de operații ca `gelu_tr` mod 1, bucla = `mm_train` | PASS (listare) |
| Biblioteca (doar adăugări) | `Prog::MmTrainGelu`, `PROGRAMS_ALL_FUSED2` (23), `PROGRAMS_FUSED_GELU_EXTRA`, `PROGRAMS_FUSED_BOTH_EXTRA`, `Plan::with_fused_gelu` / `fused_gelu`; `fused_programs` acoperă ambele lipiri; `step_mixed` refuză `with_fused_gelu`; `PROGRAMS_ALL` / `_3` / `_FUSED` neschimbate; `check_programs` verifică 23 | — |
| T201 (4 teste) | pasul de aur mic 10 pași `sgd` / `adamw_513` (`new`, `new_tiles3`, și cu `ln_back_res`): **bit cu bit**, verdictul PyTorch trece, 73 → 71 / 75 → 73 lansări (amândouă lipirile: 67 / 69); 4 straturi 3 pași AdamW bit cu bit (137 → 125); `antrenare mini` F32 5 pași cu ambele lipiri: bit cu bit | PASS (SIMULARE), G1/G3/G4 ieșite |
| Greșeli plantate | epilogul fără `ffma`: 158 622 / 218 496 gradienți alți biți; `u` al stratului următor: grad_abs 0,089 față de PyTorch; GELU' uitat: 0,109 | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-160_P7h_gelu-in-proj-dx.md` (atenție: `MmTrainGelu.index()` = 22, `mm_tc` la slotul 23) | — |
| `tools/check.sh` | format, clippy, **966 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: `mm_train_gelu` | — | NOT TESTED |

**Ce e nou pentru placă:** doar programul `mm_train_gelu` (după `--antrenare-mini` F32, os-352 și `ln_back_res`).

**Următorul pas:** comparațiile când rulează pe placă (os-380 `--antrenare-mini`, os-352, gen 4, „lot”, `pci.legatura.port`); altfel ordinea
20:11 pasul 4 — recalcularea activărilor în loc de stocare (plan + predicții întâi); lipirea GELU' pe `mm_tc` (pasul mixt) când pasul 4 așteaptă.

---

## Sesiunea 192 — 23 noiembrie 2026, ~22:11–22:36 (ora României), în cloud, FĂRĂ placă — **ordinea 20:11, pasul 3: lipirea operațiilor „înapoi”, prima lipire (`ln_back_res`)**

Semnul `in-lucru/cyber-gpu.md` era `liber` (sesiunea 191 terminată 21:28), l-am pus `ocupat`. Niciun rezultat nou de pe placă de comparat.
Plan + predicții urcate **înainte** de cod (`3b696e0`, `docs/C-160_P7_LIPIRE_INAPOI.md`). Mesa 25.0.7 reconstruit în cloud (`ln_back` a
ieșit identic, `369afd8d…`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `ln_back_res` (program nou, NAK) | `ln_back` + adunarea reziduală în aceeași lansare: `dx = rstd·q + dres`; SHA-256 `e2d0961e…913c1ab3ee`, 175 de instrucțiuni (ln_back 171), 19 registre; listarea = `ln_back` + o citire + un `fadd` după `fmul` (fără `ffma` nouă). `precise` pus direct pe expresie ar fi marcat 16 operații (alți biți) → pus într-o funcție separată (`add_exact`) | COMPILAT, NU RULAT |
| Biblioteca (doar adăugări) | `Prog::LnBackRes`, `PROGRAMS_ALL_FUSED` (22), `PROGRAMS_FUSED_EXTRA`, `Plan::with_fused_back` / `fused_back` / `fused_programs`; `PROGRAMS_ALL` (18) și `PROGRAMS_ALL_3` (21) neschimbate; `check_programs` verifică 22 | — |
| T200 (4 teste) | pasul de aur mic 10 pași `sgd` / `adamw_513` (P păstrat și `_3`): **bit cu bit** cu pasul nelipit, verdictul PyTorch trece, 73 → 69 / 75 → 71 lansări; 4 straturi 3 pași AdamW bit cu bit (137 → 129); `antrenare mini` mixt S = 1 024 și F32, 5 pași: bit cu bit; lista = cea veche fără cele 2·L `vadd` înapoi | PASS (SIMULARE), 5/5 predicții |
| Greșeli plantate | contracția `ffma`(rstd, q, dres): 149 288 / 218 496 gradienți alți biți; `dres` greșit: alți biți + grad_abs 0,245 față de PyTorch; `dx` = `dres` / `dy` refuzat | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-160_P7g_ln-back-rezidual.md` (atenție: `LnBackRes.index()` = 21) | — |
| Planul părții a doua | `docs/C-160_P7_LIPIRE_GELU.md`: GELU' lipit în „proj-dX” (`mm_train_gelu`), predicțiile G1–G5 (~1,8 GB / ~4–5 ms pe bucata #513, DEDUS) | doar plan |
| `tools/check.sh` | format, clippy, **962 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: `ln_back_res` | — | NOT TESTED |

**Ce e nou pentru placă:** doar programul `ln_back_res` (după `--antrenare-mini` F32 și os-352).

**Următorul pas:** comparațiile când rulează pe placă (`--antrenare-mini`, os-352, gen 4, „lot”, `pci.legatura.port`); altfel ordinea 20:11
pasul 3, partea a doua: `mm_train_gelu` după `docs/C-160_P7_LIPIRE_GELU.md` (listarea întâi).

---

## Sesiunea 191 — 23 noiembrie 2026, ~21:10–21:30 (ora României), în cloud, FĂRĂ placă — **ordinea 20:11, pasul 2: circuitele speciale în înmulțirile antrenării, pe forma lui `antrenare mini`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-376 (ciclurile 17:36 / 17:38 deja
comparate); decizia lui Adrian 20:36: RAM-ul deoparte, înainte cu antrenarea pe placă și viteza ei → pasul 2 al ordinii din 20:11
(circuitele speciale în înmulțirile antrenării). Pe GA104 prin NAK asta înseamnă f16 + scalarea erorii (bf16 nu e oferit). Clona veche de
pe disc lăsată neatinsă; lucrat într-o clonă nouă a `origin/g0-g2-fundatie`. Plan + predicții urcate **înainte** de cod
(`265557b`, `docs/C-160_P7_PAS_MIXT_MINI.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T199 (6 teste, test nou, biblioteca neschimbată) | pasul mixt (`Plan::step_mixed`, 27 de lansări `mm_tc` pe pas) pe forma `antrenare mini` (vocabular 16 384, ctx 32, E 64, 4 capete, 2 straturi, lot 2 × 32, AdamW lr 1e-3 / decay 0,1, tăiere 1,0), 5 pași, față de oracolul pe procesor; martorul F32; S = 1 024, S = 1; atenția `_3` | PASS (SIMULARE) |
| Predicțiile (5/5 ieșite) | S = 1 024: eroarea 7,6·10⁻⁶, gradientul 8,7·10⁻⁴, rândurile rare ale lui `emb_token` 4,8·10⁻⁴, mișcarea greutăților 1,7·10⁻²; **S = 1: rândurile rare 7,8·10⁻³ = ×16 mai rău** (d(logits) ≈ 10⁻⁶ în zona subnormală f16), pe tot `emb_token` doar ×1,07; AdamW: mișcarea ×5,7; `_3` = simplu | PASS (SIMULARE) |
| Greșeli plantate | norma față de 1,0 în loc de S → mișcarea 0,55 (prinsă); o țintă trecută drept rară → refuzată | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-160_P7f_antrenare-mini-mixt.md` (`--mixt` pe `antrenare mini`, după `--antrenare-mini` F32 și os-352) | — |
| `tools/check.sh` | format, clippy, **958 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: `--antrenare-mini --mixt` | — | NOT TESTED |

**Corectură la T169 (sesiunea 158):** „scalarea nu s-a dovedit necesară” era adevărat doar pe modelul de 256 de simboluri; pe vocabularul
lui Kronos e necesară (×16 pe gradientul simbolurilor rare).

**Ce e nou pentru placă:** doar `mm_tc` în pasul de antrenare (programul însuși rulează prima oară în os-352).

**Următorul pas:** comparațiile când rulează pe placă (`--antrenare-mini`, os-352 `mm_tc`, gen 4, „lot”, `pci.legatura.port`); apoi pasul 3
al ordinii din 20:11 — lipirea operațiilor „înapoi” (plan întâi); C-157 p.8 (fișa de model) când antrenarea așteaptă.

---

## Sesiunea 190 — 23 noiembrie 2026, ~20:13–20:35 (ora României), în cloud, FĂRĂ placă — **de ce RAM ↔ VRAM merge cu ~6 GB/s (decizia lui Adrian, 23 nov 20:11)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Decizia nouă din hub (DECIZII 23 nov 20:11): nimic din antrenare în
RAM pe placa reală până nu e explicată și reparată viteza PCIe; prioritate: citirea legăturii și cauza. Clona veche de pe disc
păstrată în ramura locală `vechi-local-g0-g2-fundatie`; lucrat pe `origin/g0-g2-fundatie`. Plan + predicții urcate **înainte** de cod
(`b144292`, `docs/C-157_PCIE_LEGATURA.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Cauza (citit + DEDUS) | turul: placa poate gen4 x16, merge gen3 x8; `lspci` din rapoarte: placa la b3 sub porturile procesorului b2:00.0 / 02.0 / 03.0 (8086:2030 / 2032 / 2033 = porturile A, C, D) → grupul de 16 linii împărțit x8 + x4 + x4; manualul Dell 5820: slotul 1 = x8, sloturile 2 și 4 = x16, toate Gen3 → **placa e (foarte probabil) în slotul 1** | DEDUS |
| `gpu_pci::link` (adăugare, `408c69c`) | `link_bandwidth_gbps`, `diagnose(placa, port)` → `SlotNarrow` / `TrainedNarrow` / `SlotSlow` / `Idle` / `TrainedSlow` / `Full` / `NoPort` cu text în română, `find_upstream_port`, `secondary_bus`, `is_downstream_port`; doar citire | PASS (compilat) |
| T198 (7 teste) | cazul workstation-ului → `SlotNarrow`; port x16 + legătură x8 → `TrainedNarrow`; repausul gen1 nu ascunde lățimea; plafoanele (x8 7,88 / x16 15,75 GB/s; os-376 = 79 % / 86 %); găsirea portului pe 3 punți simulate; **nicio scriere** | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2r_legatura-port.md`: rândurile `pci.legatura.port` și `pci.legatura.cauza` în tur | — |
| `tools/check.sh` | format, clippy, **952 de teste**, build no_std | PASS |
| Pe workstation: citirea portului b2:00.0 (prezis max gen3 x8 → `SlotNarrow`) | — | NOT TESTED |
| Mutarea plăcii în slotul 2 sau 4 (prezis gen3 x16, ~11,5–13 GB/s) | fizic, Adrian | NOT TESTED |

**Corectură la sesiunea 188:** „~94 % din plafon” era față de un plafon practic; față de plafonul brut x8 (7,88 GB/s) os-376 e 79 % sus /
86 % jos — tot normal pentru PCIe. Viteza (gen3) nu se poate repara pe Dell 5820; lățimea da, prin mutarea plăcii.

**Ce e nou pentru placă:** nimic (doar citiri de configurație PCI ale portului, ca `lspci`).

**Următorul pas:** comparația rândurilor `pci.legatura.port` / `.cauza` când rulează; după mutarea plăcii, os-376 din nou; probele gen 4
și „lot” au întâietate când rulează; altfel C-157 p.8 (fișa de model), plan întâi. Nimic din antrenare în RAM pe placa reală până atunci.

---

## Sesiunea 189 — 23 noiembrie 2026, ~19:11–19:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: proba „vechi lângă nou” cu `attn_back_tile_4`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-376 → pasul scris: `_4` în proba
„vechi lângă nou”. Clona veche de pe disc lăsată neatinsă; lucrat într-o clonă nouă a `origin/g0-g2-fundatie`. Planul și predicțiile
urcate **înainte** de cod (`50e8e1f`, `docs/C-157_P2_ATTN_TILE4.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_tile_probe` (adăugare, `c5645e9`) | `Prog4` / `PROGS4` (fwd / back0 = fișierele `_3`, back1 = `attn_back_tile_4`), `launch_bytes4`, `Probe4` (rânduri `kt atentie4 …`), `OS375_NS` (1,000 / 0,830 / 1,597 ms), `parse_attn_tile4` | PASS (compilat) |
| T197 (4 teste) | QMD gen 4 = QMD `_3`; lanțul gen 4 = gen 1 = `_3` pe 5 seturi mici prin procesorul de comenzi; greșeli plantate prinse (memoria partajată gen 1 în QMD, un ulp, citire scurtă, set lipsă); parserele nu se amestecă | PASS (SIMULARE) |
| Nota pentru OS | `integration/cyber-universe/C-157_P2q_atentie4-vechi-langa-nou.md` | — |
| `tools/check.sh` | format, clippy, **945 de teste**, build no_std | PASS |
| Pe RTX 3070 Ti | proba gen 4 (prezis: 6 / 6 identice, back1 ~1,2–1,35 ms față de 1,60) | NOT TESTED |

**Ce e nou pentru placă:** un singur program, `attn_back_tile_4` (80 de registre), în proba `--atentie-placi` după `_3`.

**Următorul pas:** comparația probei gen 4 când rulează pe placă (are întâietate); până atunci C-157 p.8 (fișa de model și „pachetele
de calcul”: documentul de proiectare), plan întâi. `_4` în `train_step` doar după ce placa confirmă „identice”.

---

## Sesiunea 188 — 23 noiembrie 2026, ~18:12–18:55 (ora României), în cloud, FĂRĂ placă — **comparația os-376 (RAM ↔ VRAM) + `attn_back_tile_4`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Clona veche de pe disc (sesiunea 110) păstrată în ramura locală
`vechi-local-110`; lucrat pe `origin/g0-g2-fundatie`. os-376 (proba `ram_vram`) rulase pe placă la 17:36 → comparația întâi.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-376 (`988774f`) | sus 5,97 GB/s (cel mai bun 6,26), jos 6,76 GB/s față de 11–13 prezis; cauza: **legătura plăcii e PCIe 3.0 x8** (rândul `pci.legatura` din tur, mereu x8 pe workstation; Dell 5820 are un slot „x16 cablat ca x8”); măsurat = ~94 % din plafonul x8 în ambele sensuri; `copy_b128` 6,2 și urcarea greutăților 6,15 GB/s erau tot plafonul legăturii | corect PASS (pe placă), viteza: predicție RATATĂ (am presupus x16 fără să citesc rândul) |
| Studiul RAM refăcut | `docs/C-157_RAM_OFFLOAD.md` §5: m, v în RAM ~0,25 s pe pas la #513 (20 %) azi, ~0,13 în slotul x16; greutățile strat cu strat: legătura ~85–90 % din calcul pe x8 | DEDUS |
| Nota pentru OS | `integration/cyber-universe/C-157_P2p_os-376_ram-vram.md`: rândul legăturii citit în timpul probei | — |
| Plan + predicții `attn_back_tile_4` (`8033a14`) | K1: placa întreagă a diagonalei dK / dV pe bucla fără gardă (urcarea scrie deja +0 deasupra diagonalei; pașii mascați vin primii, cu acc = +0) | scris înainte |
| Mesa NAK 25.0.7 reconstruit | `attn_back_tile_3` recompilat **identic** (`67c8d9a5…`); `attn_back_tile_4`: `74f2cb81…19eac35`, 80 de registre | PASS |
| T196 (6 teste) | aceiași biți ca `_3` / `attn_back` modul 1 pe 10 forme, −0 păstrat, NaN deasupra diagonalei P / dS fără efect, greșeli plantate prinse | PASS (SIMULARE) |
| Model (`nak_bucle.py` `s188`) | emisia 0,426 → 0,328 ms (×1,30); pe placă estimat ~1,23–1,34 ms față de 1,60 | DEDUS |
| `tools/check.sh` | format, clippy, **941 de teste**, build no_std; CI verde pe `6da27a5` | PASS |
| Pe RTX 3070 Ti | `attn_back_tile_4` | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (`attn_back_tile_4` nu e legat în probă / pas). **Pentru Adrian (opțional):** de verificat în ce
slot stă placa video; în slotul x16 întreg legătura RAM ↔ VRAM s-ar dubla (~12–13 GB/s), fără cod.

**Următorul pas:** `attn_back_tile_4` în proba „vechi lângă nou” (al patrulea rând lângă `_3`, plan + predicții întâi), apoi în pas;
comparațiile „lot” / pasul de aur mic au întâietate când rulează pe placă; C-157 p.8 (fișa de model) rămâne în coadă.

---

## Sesiunea 187 — 23 noiembrie 2026, ~17:11–17:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: atenția `_3` legată în pasul de antrenare**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-375 (proba `ram_vram`, os-376,
e GATA DE TEST dar nerulată) → următorul pas scris: `_3` în `train_step`. Clona veche de pe disc (sesiunea 110, 50 de commit-uri
locale vechi) păstrată în ramura locală `backup-local-vechi`; lucrat pe `origin/g0-g2-fundatie`. Planul și predicțiile urcate
**înainte** de cod (`f8ae615`, `docs/C-157_P2_ATTN3_IN_PAS.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `train_step` (adăugare) | `Prog::AttnFwdTile3 / AttnBackTile0_3 / AttnBackTile3`, `PROGRAMS_ALL_3` (21), `PROGRAMS_TILES3` (14), `PROGRAMS_TILES3_P_ONLY` (15), `Plan::new_tiles3`, `new_p_only_tiles3`, `new_tiles3_mv_ram`, `new_p_only_tiles3_mv_ram`, `tiles3()`; **`PROGRAMS_ALL` rămâne 18** (simularea OS-ului refuză un program fără model) | PASS (compilat) |
| T195 lista | aceleași arene, lansări, cbuf-uri, grile; doar 3·L programe schimbate; relansările P pe `attn_p_tile`; indicii vechi neschimbați; 21 SHA-256 | PASS (SIMULARE) |
| T195 pasul de aur mic, 10 pași, `sgd` + `adamw_513` | `_3` = `_2` **bit cu bit** (legătura; în simulare `_3` are același model ca `_2`), verdictul PyTorch TRECE, amestecul `_2`/`_3` aceiași biți | PASS (SIMULARE) |
| T195 4 straturi + greșeli plantate | P refăcut = P păstrat; relansare scoasă / `qkv` greșit / modul 0 pe `attn_back_tile_3` / QMD fără memorie partajată (3 din 3): PRINSE | PASS (SIMULARE) |
| T195 `_mv_ram` | m, v în RAM = pe placă = `_2`, bit cu bit, 5 pași AdamW | PASS (SIMULARE) |
| Predicție greșită | „memoria partajată a lui `_2` e mai mică” — nu, `attn_back_tile_2` și `_3` au aceeași (33 024 octeți) | notat în doc |
| `tools/check.sh` | format, clippy, **935 de teste** (+4; 7 ignorate), build no_std | PASS |
| Pe RTX 3070 Ti (atenția #513 ~191 → ~123 ms pe pas, DEDUS) | — | NOT TESTED |

**Ce e nou pentru placă:** doar cele 3 programe `_3` în pas (rulate deja în proba os-375). Nota pentru OS:
`integration/cyber-universe/C-157_P2o_atentie3-in-pas.md`; commit `e899760`.

**Următorul pas:** tăietura în buclele dK / dV ale lui `attn_back_tile_3` (cel mai lung, 47 % din lanț) — plan și predicții
întâi; comparațiile `ram_vram` (os-376) și „lot” au întâietate când rulează pe placă; C-157 p.8 (fișa de model) rămâne în coadă.

---

## Sesiunea 186 — 23 noiembrie 2026, ~16:11–16:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: comparația probei `_3` de pe placă**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. **Test nou pe placă:** ciclul automat 15:57 (cyber-gpu `d885efd`) a rulat
`--atentie-placi --atentie2 --atentie3` → comparația are întâietate (C-157 p.2). Planul analizei și predicțiile A1–A3 urcate **înainte** de
socoteli (`bc77467`). Rezultatul: `docs/C-157_P2_COMPARATII.md`, prima secțiune.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Corectitudinea pe placă (predicțiile P1, P2, P4 din sesiunea 182) | 6 / 6 seturi în margine, **6 / 6 identice bit cu bit cu vechii** (281 032 / 209 096 / 206 592 cuvinte), back0_3 / back1_3 100 % exacte față de model, gărzi neatinse | PASS (pe placă, rulat de OS) |
| Timpul pe placă (P3) | `_3` 1,00 / 0,83 / 1,60 ms față de `_2` 1,52 / 1,55 / 2,26 și gen 1 2,49 / 1,81 / 4,00; toate în intervalele scrise; lanțul 3,43 ms; bucata #513 ~123 ms (DEDUS) | PASS (în intervale) |
| Analiza `att3()` în `tools/buget-antrenare/nak_bucle.py` | A1 DA; A2 NU pe jumătate (cel mai strâns lw = 500, nu sub; împrăștierea ×1,67); modelul fără suprapunere strânge la ×1,47; o constantă pe lansare nu explică (b ≈ 0) | DEDUS |
| Ciclul 15:59 (dieta 2, #513) | 18 / 18 identice, driverul 379 µs, 642,55 simb/s = os-355 | repetabil |
| `tools/check.sh` | format, clippy, **931 de teste** (+7 ignorate), build no_std | PASS |

**Ce e nou pentru placă:** nimic (doar comparație și o funcție de socoteală).

**Următorul pas:** legarea `_3` în `train_step` (`Plan::new_tiles3` / `new_p_only_tiles3`, doar adăugări; condiția „după ce placa confirmă
P2” e îndeplinită) — plan și predicții întâi; apoi tăietura în buclele dK / dV ale lui `attn_back_tile_3` (cel mai lung, 47 % din lanț).
Comparațiile probelor `ram_vram` și „lot” au întâietate când rulează pe placă; C-157 p.8 rămâne în coadă.

---

## Sesiunea 185 — 23 noiembrie 2026, ~15:11–15:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.7 partea a doua: lotul următor scris cât placa lucrează**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364 (proba cu `_3` și proba
`ram_vram` încă nerulate; suprapunerea la AdamW în RAM așteaptă cifra legăturii) → C-157 p.7 partea a doua. Clonele vechi de pe disc
lăsate neatinse; lucrat în clone noi. Planul și predicțiile urcate **înainte** de cod (`2e9eefb`, `docs/C-157_P7_LOT_URMATOR.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `kronos_batch` (adăugare) | `TwoZones` (zona k = k mod 2, refuz pentru zonă ocupată / lot prea mare), trăsătura `BatchIo` (`send` fără așteptare, `wait`), `run_pipelined` (cel mult 2 loturi la placă; după oprire nu mai trimite, așteaptă lotul trimis și îl aruncă; erorile de după oprire în `drain_error`), `PipelineRun` | PASS (compilat; T180 neschimbat) |
| `Generation::batch_ahead` (adăugare) | lotul de la o poziție, fără rezultatele de dinainte (textul → procesor, restul → placă) | PASS |
| T194 (6 teste + 1 în modul) | loturi de 1 / 4 / 5, cu și fără citirea veche = o poziție pe sonerie **bit cu bit** (simboluri, cuvinte argmax, cache-uri); EOS la mijlocul lotului (loturi de 3) → lotul de după așteptat și aruncat; greșeli plantate prinse (o singură zonă, indice rău la 6, trimitere refuzată, zonă prea mică) | PASS (SIMULARE) |
| Aflat | modelul plăcii rulează tot ce s-a trimis la o așteptare, deci în el doar ⌊loturi / 2⌋ trimiteri găsesc lotul de dinainte nerulat (driverul: loturi − 1 suprapuse) | scris în plan |
| CI | roșu pe `aba9aeb` / `4581d34` (clippy 1.100 pe CI: `needless_range_loop` în test; local 1.97 nu-l vede) → reparat în `92e0358` | PASS după reparație (vezi mai jos) |
| `tools/check.sh` | format, clippy, **931 de teste** (+7 ignorate), build no_std | PASS |
| Pe RTX 3070 Ti (~870–910 simb/s DEDUS) | — | NOT TESTED |

**Ce e nou pentru placă:** două trimiteri la placă în același timp (aceleași liste, `EachLaunch`, `embed_dev`); nimic în registre,
niciun program nou. Se leagă după proba „lot pe o sonerie”. Nota: `integration/cyber-universe/C-157_P7b_lotul-urmator.md`.

**Următorul pas:** comparațiile când OS-ul rulează pe placă proba cu `_3`, proba `ram_vram` sau proba „lot” (au întâietate); altfel
C-157 p.8 (fișa de model și pachetele de calcul: documentul de proiectare, apoi primul pas de cod).

---

## Sesiunea 184 — 23 noiembrie 2026, ~14:11–14:35 (ora României), în cloud, FĂRĂ placă — **C-157: AdamW cu m, v în RAM, strat cu strat**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364 (proba cu `_3` și proba
`ram_vram` încă nerulate). Clona veche de pe disc (ramura locală din sesiunea 110) lăsată neatinsă; am lucrat într-o clonă nouă.
Planul și predicțiile urcate **înainte** de cod (`8c8091e`, `docs/C-157_ADAM_RAM.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `train_step` (adăugare) | `Plan::new_tiles_mv_ram` / `new_p_only_tiles_mv_ram` (arena fără m, v), `mv_in_ram`, `step_until_opt` (lansările până la pasul optimizatorului + argumentele lui), `Launch::new`; `step` / `step_mixed` refuză AdamW pe planul `_mv_ram`; `uploads` fără m, v acolo | PASS (compilat; T165–T187 neschimbate) |
| `nvidia_ga104::adam_ram` (nou) | bucățile (tabele, fiecare strat, LN final), `RamMv` (m, v în RAM, locul pe placă, înregistrările), `opt_launches` (un `opt_step` pe bucată), `encode_step` (copii sus → așteptare `ACQ_STRICT_GEQ` → lansare + WFI → copii jos; la sfârșit așteptarea ultimei copii), `check_sync` | PASS (compilat) |
| T193 (6 teste) | pasul de aur mic 5 pași + 4 straturi = planul de azi **bit cu bit** (și m, v); ordinea metodelor pe bucată; 3 greșeli plantate prinse (+ aflat: m ↔ v inversate la fiecare pas nu se văd în greutăți); refuzuri; memoria | PASS (SIMULARE) |
| Memoria plăcii | #513: −0,63 GiB, #651: −1,27 GiB (predicție 0,63 / 1,26) | DEDUS (calculat din arenă) |
| `tools/check.sh` | format, clippy, **924 de teste** (+7 ignorate), build no_std; CI verde pe `ab9b537` | PASS |
| Pe RTX 3070 Ti (aceiași biți; ~0,25 s / ~0,45 s în plus pe pas la #513 / #651) | — | NOT TESTED |

**Ce e nou pentru placă:** motorul de copiere în pasul de antrenare (după ce trece proba `ram_vram`) și **așteptarea pe semafor**
(`SEM_EXECUTE` `ACQ_STRICT_GEQ`, prima dată pe placă); niciun registru, niciun program nou. Nota:
`integration/cyber-universe/C-157_ADAM_RAM_m-v-in-RAM.md`.

**Următorul pas:** comparațiile când OS-ul rulează pe placă proba cu `_3` și proba `ram_vram` (au întâietate); altfel C-157:
suprapunerea (bucata următoare urcă în timp ce calculul lucrează) — doar după cifra reală a legăturii; sau punctele 7 / 8.

---

## Sesiunea 183 — 23 noiembrie 2026, ~13:10–13:45 (ora României), în cloud, FĂRĂ placă — **C-157: punctul RAM ↔ VRAM (a + b)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364 (proba cu `_3` încă nerulată).
Planul și predicțiile urcate **înainte** de cod (`477455c`, `docs/C-157_RAM_VRAM_PROBA.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Antetul `clc7b5.h` (NVIDIA, MIT) | generat în `nvidia-rm570::regs::clc7b5` (`gen_regs.py` + o linie; restul fișierului identic) | PASS |
| (a) `nvidia_ga104::ram_vram` (nou) | proba vitezei cu **motorul de copiere** (subcanalul 4): sus / jos la M/64…M, 4 × M/4 în paralel (`PIPELINED`), câte 3 ori; înregistrări = semaforul motorului în 4 cuvinte; `analyze`, `judge`, rânduri `kt ramvram`, `parse_ramvram` | PASS (compilat) |
| Aflat la cod | canalul de lucru are doar obiectul de calcul → `gsp::user_space::alloc_copy_object` (un mesaj RM, aceeași clasă ca la imaginea golden; adăugare) | corectat în plan |
| `gpu-sim::cmdproc` | modelul motorului de copiere (metodele din antet, biții necunoscuți refuzați, semafor fără flush refuzat; paralelismul NEmodelat) | PASS |
| T192 (4 + 4 teste) | proba trece bit cu bit (M = 256 KiB, 1 MiB), 31 înregistrări, 48 de copii; greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **918 teste** (+7 ignorate), build no_std | PASS |
| (b) studiul `docs/C-157_RAM_OFFLOAD.md` | ZeRO-Offload / ZeRO-Infinity / FlexGen / llama.cpp; ce mutăm în RAM pentru #513 / #651 (întâi m, v ale AdamW: ~8–10 %, ~0 suprapus); până la ~6 B parametri încap în 128 GB, practic 0,3–1,3 B | gata (DEDUS) |
| Proba pe RTX 3070 Ti (predicție 11–13 GB/s sus, 11–13,5 jos) | — | NOT TESTED |

**Ce e nou pentru placă:** motorul de copiere — un mesaj RM (`AMPERE_DMA_COPY_B` pe canalul de lucru) și metodele lui pe subcanalul 4;
niciun registru nou. Nota: `integration/cyber-universe/C-157_RAM_VRAM_proba-motor-copiere.md`.

**Următorul pas:** comparațiile când OS-ul rulează pe placă proba cu `_3` și proba `ram_vram` (au întâietate); altfel C-157: AdamW cu m, v
în RAM strat cu strat, în SIMULARE (pasul 2 din studiu).

---

## Sesiunea 182 — 23 noiembrie 2026, ~12:11–12:25 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: proba „vechi lângă nou” cu cele trei `_3`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364. Planul și predicțiile urcate
**înainte** de cod (`b6e3b5b`, `docs/C-157_P2_ATTN_TILE3.md`, secțiunea sesiunii 182).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_tile_probe` (adăugare) | `Prog3` / `PROGS3` (`old()` = gen 1, `prev()` = `_2`), `launch_bytes3`, `Probe3` (rânduri `kt atentie3 …`, timpul lângă `_2`), `OS364_NS`, `parse_attn_tile3`; judecata = `judge_pair` neschimbat, față de gen 1 | PASS (compilat) |
| Interfața veche | rândurile și liniile lui `Probe2` din funcții comune: identice cu cele de dinainte (192 / 192, ambele versiuni) | PASS |
| T191 (4 teste) | SHA / registre / memorie ale celor 3 `_3`; trei lanțuri pe 5 seturi mici prin procesorul de comenzi: `_3` = gen 1 = `_2` cuvânt cu cuvânt, în margine; greșeli plantate prinse (memoria partajată gen 1 în QMD-ul fwd3, un ulp în dqkv, citire scurtă, set lipsă); rândurile ↔ parserul, cele trei parsere nu se amestecă | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **910 teste** (+7 ignorate), build no_std | PASS |
| Nota PREDARE pentru OS | `integration/cyber-universe/C-157_P2n_atentie3-vechi-langa-nou.md` | gata |
| Pe placă: aceiași biți ca gen 1; ~0,7–1,1 / ~0,5–0,9 / ~1,6–2,0 ms față de 1,53 / 1,54 / 2,25 | — | NOT TESTED |

**Ce e nou pentru placă:** cele 3 programe `attn_fwd_tile3` / `attn_back_tile0_3` / `attn_back_tile_3` (120 / 68 / 80 registre,
37 888 / 33 024 / 33 024 B partajați); nimic în registre sau prin GSP.

**Următorul pas:** comparația, când OS-ul rulează proba cu `_3` pe placă (are întâietate); până atunci punctul nou al lui Adrian
(măsurarea RAM ↔ VRAM + studiul `docs/C-157_RAM_OFFLOAD.md`).

---

## Sesiunea 181 — 23 noiembrie 2026, ~11:10–11:35 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: `attn_fwd_tile3` (citiri fără ramură)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364. Ramura locală veche (sesiunea 110)
adusă la `origin/g0-g2-fundatie`. Planul și predicțiile urcate **înainte** de cod (`3bc3308`, `docs/C-157_P2_ATTN_TILE3.md`). Mesa NAK
25.0.7 reconstruit în cloud (`attn_fwd_tile2` identic, `2e8cda57…`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `attn_fwd_tile3` (lângă `_2`, neschimbat) | citirile globale fără ramură: plăcile Q / K / V câte 2 × 8, P în faza B și în faza C câte 16, toate întâi, alegerile după; scrierile păzite; SHA-256 `4127e5fa…e59642bc`, **120 de registre** (cu 16 citiri deodată la plăci: 130 → coborât la 2 × 8, cum scria planul; 2 blocuri pe SM, ca `_2`) | PASS (compilat) |
| Aflat la compilare | alegerea `(jt < bx) ? j : min(j, ic)` a devenit o ramură după fiecare citire (20 de latențe); sub diagonală `min(j, ic) = j`, deci o singură formulă → 7 | reparat |
| Buclele (`nak_bucle.py`, `nou`) | faza A 16 → **4**, faza B 16 → **4**, faza C exterioară 32 → **7** latențe; nicio citire într-o zonă `bssy` | PREDICȚIE: DA |
| Modelul pe bucle (`s181`) | `_2` 0,54 → `_3` 0,29 ms; cu factorul măsurat ×2,82: **~0,81 ms** pe setul mare față de 1,53 (os-364) | DEDUS |
| T190 (4 teste) | emularea literală a GLSL = `attn_fwd_tile_gpu` **bit cu bit** (P și att) pe 10 forme; lansarea = `attn_fwd_tile2`; gunoi în P înainte (NaN, ±1e30, inf) fără efect; greșeli plantate prinse; alegerile plăcilor scoase = aceiași biți (scris în notă) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **906 teste** (+7 ignorate), build no_std | PASS |
| `attn_fwd_tile3` pe RTX 3070 Ti | — | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (nelegat în probă; interfața publică doar adăugată: modulul `nvidia_ga104::attn_fwd_tile3`, plus
`gpu_compute::layer::ex2_ftz` devenită publică).

**Următorul pas:** proba „vechi lângă nou” cu cele trei `_3` (ca os-364: `_2` lângă `_3`) și nota pentru OS; după ea punctul nou al lui
Adrian (măsurarea RAM ↔ VRAM + studiul `docs/C-157_RAM_OFFLOAD.md`).

---

## Sesiunea 180 — 23 noiembrie 2026, ~10:11–10:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: `attn_back_tile_3` (citiri fără ramură)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364. Clona veche de pe disc (sesiunea
110) adusă la `origin/g0-g2-fundatie`. Planul și predicțiile urcate **înainte** de cod (`535b88c`, `docs/C-157_P2_ATTN_TILE3.md`).
Mesa NAK 25.0.7 reconstruit în cloud (`attn_back_tile_2` identic, `dc50f7d4…`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `attn_back_tile_3` (lângă `_2`, neschimbat) | urcările plăcilor fără ramură (adresa strânsă, citirile întâi, alegerile după); dS / P și Q / dO alese o dată pe trecere, pe adresă; SHA-256 `67c8d9a5…ba085a9c`, **80 de registre** (cu 4 + 4 citiri: 90 → coborât la 2 + 2, cum scria planul; 3 blocuri pe SM, ca `_2`) | PASS (compilat) |
| Buclele (`nak_bucle.py`, `nou`) | urcarea dQ 4 → **1** latență pe iterație; dK / dV 32 → **8** pe placă; 0 `bssy` în urcări; buclele interioare identice cu `_2` | PREDICȚIE: DA |
| Modelul pe bucle (`s180`) | `_2` 0,60 → `_3` 0,43 ms (acum hotărăște emisia, nu memoria); cu factorul măsurat ×3,76: **~1,60 ms** pe setul mare față de 2,25 (os-364) | DEDUS |
| T189 (6 teste) | emularea literală a GLSL = `attn_back` mod 1 **bit cu bit** pe 10 forme; lansarea = `attn_back_tile`; NaN deasupra diagonalei fără efect; −0 al ultimei plăci păstrat; greșeli plantate prinse; toate alegerile scoase = aceiași biți (valorile păzite nu sunt citite — scris în notă) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **902 teste** (+7 ignorate), build no_std | PASS |
| `attn_back_tile_3` pe RTX 3070 Ti | — | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (nelegat în probă; interfața publică doar adăugată: modulul `nvidia_ga104::attn_back_tile_3`).

**Următorul pas:** `attn_fwd_tile3` cu aceeași rețetă (plan + predicții întâi), apoi proba „vechi lângă nou” cu cele trei `_3` (ca
os-364) și nota pentru OS; după ele punctul nou al lui Adrian (măsurarea RAM ↔ VRAM + studiul `docs/C-157_RAM_OFFLOAD.md`).

---

## Sesiunea 179 — 23 noiembrie 2026, ~09:11–09:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: `attn_back_tile0_3` (citiri fără ramură)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-364. Planul și predicțiile urcate
**înainte** de cod (`c266ba2`, `docs/C-157_P2_ATTN_TILE3.md`). Mesa NAK 25.0.7 reconstruit în cloud (`attn_back_tile0_2` identic).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `attn_back_tile0_3` (lângă `_2`, neschimbat) | citirile globale fără ramură (adresa strânsă, citirea mereu, apoi alegerea); trecerea a doua pe trei feluri de plăci (deasupra diagonalei: 0 fără citire); SHA-256 `d8f4ec40…3b611f`, **68 de registre** (3 blocuri pe SM, ca `_2`) | PASS (compilat) |
| Aflat la compilare | NAK emite în ordinea din sursă: „citește, apoi alege” imediat → tot o așteptare pe citire; GLSL rescris: citirile întâi, alegerile după | reparat |
| Buclele (`nak_bucle.py`, coloana nouă `nou`) | urcarea plăcilor **2** latențe la 8 citiri (`_2`: 8); trecerea a doua **7** la 32 (`_2`: 32); plafonul vine din cele 6 tabele de scor ale plăcii | PREDICȚIE PE JUMĂTATE (prezisese 1 / ≤ 2) |
| Modelul pe bucle | `_2` 0,50 → `_3` 0,18 ms; cu factorul măsurat ×3,12: **~0,55 ms** pe setul mare față de 1,54 (os-364) | DEDUS |
| T188 (4 teste) | emularea literală a GLSL = `attn_back` mod 0 **bit cu bit** pe 10 forme; lansarea = `attn_back_tile0`; NaN deasupra diagonalei fără efect; greșeli plantate prinse; alegerea plăcii P scoasă = aceiași biți (intrările ei nu sunt citite niciodată — scris în notă) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **896 de teste** (+7 ignorate), build no_std | PASS |
| `attn_back_tile0_3` pe RTX 3070 Ti | — | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (nelegat în probă; interfața publică doar adăugată: modulul `nvidia_ga104::attn_back_tile0_3`).

**Următorul pas:** `attn_fwd_tile3` și `attn_back_tile_3` cu aceeași rețetă (plan + predicții întâi), apoi proba „vechi lângă nou” cu
`_3` (ca os-364) și nota pentru OS; altfel C-157 p.7 partea a doua / p.8, sau punctul nou al lui Adrian (măsurarea RAM ↔ VRAM + studiul
`docs/C-157_RAM_OFFLOAD.md`).

---

## Sesiunea 178 — 23 noiembrie 2026, ~08:11–08:50 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: comparația os-364 (atenția „vechi lângă nou”)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. os-364 a rulat pe placă (07:42): 6/6 în margine, **6/6 identice bit cu
bit cu programele vechi**, timpii 2,50 → 1,53 / 1,81 → 1,54 / 3,99 → 2,25 ms (mai rapid, peste estimare). Planul și predicțiile analizei
urcate **înainte** de socoteli (`eb4044f`, `docs/C-157_P2_COMPARATII.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-364 | corectitudinea = toate predicțiile; timpul peste estimare la toate trei | scris |
| `nak_bucle.py` | coloana `sir` (așteptările memoriei în șir, numărate din `wr:` / `wt=`); modelul `os364()` pentru cele 6 programe | PASS (rulat) |
| Predicția 1 (F3 = 0 câștig) | așteptările în șir vechi = nou pe toate plăcile: citirile păzite de `if` așteaptă rezultatul la ieșirea din zonă | DA |
| Predicția 2 (rapoarte strânse) | măsurat / model ×2,82–×4,14 (×1,47 între ele, prag ×1,6) | DA |
| Predicția 3 (câștig nou / vechi ±25 %) | model ×1,63 / ×1,19 / ×1,61, măsurat ×1,63 / ×1,17 / ×1,77 | DA |
| Ce urmează (citiri fără ramură) | DEDUS: ~0,76 / ~0,63 / ~1,76 ms; bucata #513 ~191 → ~113 ms | NOT TESTED |
| `tools/check.sh` | format, clippy, **892 de teste** (+7 ignorate), build no_std (ținta no_std instalată în clona nouă) | PASS |

**Ce e nou pentru placă:** nimic.

**Următorul pas:** programele `_3` cu citiri fără ramură (plan + predicții întâi, câte unul, începând cu `attn_back_tile0_3`: cea mai
mare parte e trecerea a doua) și proba „vechi lângă nou”; altfel C-157 p.7 partea a doua sau p.8.

---

## Sesiunea 177 — 23 noiembrie 2026, ~07:10–07:30 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: programele pe plăci legate în pas (`Plan::new_tiles`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358 (os-364 încă nerulat). Clonele
de pe disc erau vechi: ramura locală adusă la `origin/g0-g2-fundatie`. Planul și predicțiile urcate **înainte** de cod (`4311134`,
`docs/C-160_P7_PLACI_IN_PAS.md`); variantele noi din `Prog` anunțate în hub înainte de cod.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `train_step` (doar adăugări) | `Prog::AttnFwdTile2` / `AttnBackTile0_2` / `AttnBackTile2` / `AttnPTile`; `PROGRAMS_ALL` (18), `PROGRAMS_TILES` (14), `PROGRAMS_TILES_P_ONLY` (15); `Plan::new_tiles`, `new_p_only_tiles`, `tiles()`; `check_programs` pe 18; planurile vechi trimit exact ce trimiteau | PASS (compilat) |
| T187 (3 teste) | lista: aceleași lansări / etichete / cbuf-uri, doar atenția schimbată; pasul de aur mic 10 pași `sgd` / `adamw_513`: verdictul față de PyTorch trece; „înapoi” pe plăci = „înapoi” vechi bit cu bit; P refăcut cu `attn_p_tile` = P păstrat bit cu bit; 4 straturi la fel; greșeli plantate prinse | PASS (SIMULARE) |
| Predicția „greutăți ≤ 1e-5 rel. față de `Plan::new`” | ratată doar la `adamw_513` pe partea K a `in_proj_bias` (3,9e-3 rel., 7,8e-6 abs): gradient adevărat 0, AdamW mărește zgomotul de rotunjire; judecat separat (prag scris după rulare) | PARȚIAL (explicat) |
| `tools/check.sh` | format, clippy, **892 de teste** (+7 ignorate), build no_std | PASS |
| Nota pentru OS | `integration/cyber-universe/C-160_P7_placi-in-pas.md` (nimic nou pentru placă; OS-ul compilează neschimbat) | gata |
| Planul pe RTX 3070 Ti | — | NOT TESTED |

**Ce e nou pentru placă:** nimic.

**Următorul pas:** C-157 p.2 — comparația probei „vechi lângă nou” (os-364) când rulează pe placă; până atunci C-157 p.7 partea a
doua (lotul următor scris cât placa lucrează) sau C-157 p.8 (fișa de model).

---

## Sesiunea 176 — 23 noiembrie 2026, ~06:11–06:35 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: `attn_p_tile` (doar P, pe plăci)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358 (os-364 cu proba `attn_*_2`
încă în CI la OS). Clonele vechi de pe disc erau pe un HEAD detașat: lucrat din clone noi. Mesa NAK 25.0.7 reconstruit în cloud
(`attn_fwd_tile2` și `attn_p` identice). Planul și predicțiile urcate **înainte** de cod (`e80ffbe`, `docs/C-160_P7_ATTN_P_TILE.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `attn_p_tile` (lângă cele vechi) | fazele A și B copiate literal din `attn_fwd_tile2`, faza C doar scrie P (p · 1/sum, +0 deasupra diagonalei); fără placa V, fără P·V, `att` necitit; SHA-256 `3da85d6b…bc96b71`, **116 registre**, 2 484 de instrucțiuni (`attn_fwd_tile2`: 3 815), 37 888 B partajați | PASS (compilat) |
| Rust (doar adăugări) | `nvidia_ga104::attn_p_tile`, `gpu_compute::layer::attn_p_tile_row_gpu` / `attn_p_tile_gpu` (`attn_fwd_tile_row_gpu` o apelează acum — aceiași biți), `gpu_sim::cmdproc::attn_p_tile_on_cpu`; `train_step` neschimbat | PASS |
| T186 (5 teste) | listarea: aceleași `mufu`, felurile de operații ⊂ `attn_fwd_tile2`, `att` necitit; 10 forme: P **bit cu bit** = `attn_fwd_tile` = `attn_fwd_tile2`, `att` neatins; P suprascris refăcut exact; greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **889 de teste** (+7 ignorate), build no_std | PASS |
| Costul față de `attn_fwd_tile2` | din listare, pe o placă de sub diagonală: ≈ 0,58 din instrucțiuni | DEDUS |
| `attn_p_tile` pe RTX 3070 Ti | — | NOT TESTED |

**Ce e nou pentru placă:** nimic predat încă (vine după ce os-364 arată `attn_fwd_tile2` pe placă — fazele A și B sunt același cod).

**Următorul pas:** C-157 p.2 — comparația probei „vechi lângă nou” (`attn_*_2`, os-364) când rulează pe placă; până atunci C-157 p.8
(fișa de model / pachetele de calcul) sau, în C-160 p.7, legarea programelor pe plăci în pas (un `Prog` nou = un rând în OS, anunțat
întâi în hub).

---

## Sesiunea 175 — 23 noiembrie 2026, ~05:10–05:23 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: `attn_p` legat în pas (`Plan::new_p_only`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358 (proba `attn_*_2` încă nerulată).
OS-ul a anunțat (stare, 04:38) că `T::AttnP` nu-i cere nimic înainte → legat acum. Planul și predicțiile urcate **înainte** de cod
(`d9e8bae`, `docs/C-160_P7_ATTN_P_IN_PAS.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `train_step` (adăugare) | `Prog::AttnP`, `PROGRAMS_P_ONLY` (13 + `attn_p`, indicii vechi aceiași), `Plan::new_p_only` / `programs` / `p_program`; `PROGRAMS` tot 13, `new` / `new_p_recalc` trimit exact ce trimiteau; `check_programs` verifică 14 SHA-256 | PASS (compilat) |
| T185 (3 teste) | lista = `new_p_recalc` cu relansarea pe `attn_p` (aceleași cbuf / grilă); pasul de aur mic `sgd` / `adamw_513` 10 pași **bit cu bit** = P păstrat, verdictul față de PyTorch trece; 4 straturi bit cu bit (3 `attn_p`); relansarea scoasă / pe `qkv`-ul altui strat prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **884 de teste** (+7 ignorate), build no_std | PASS |
| Nota pentru OS | `integration/cyber-universe/C-160_P7_attn_p-in-pas.md` (nimic nou pentru placă; un rând în `gpu_i10.rs` + `plan.programs()` doar dacă vor planul nou) | gata |
| `attn_p` pe RTX 3070 Ti | — | NOT TESTED |

**Următorul pas:** C-157 p.2 — comparația probei „vechi lângă nou” (`attn_*_2`) când rulează pe placă; până atunci varianta „doar P”
pe plăci (`attn_p_tile`, pentru pasul #513 cu P recalculat) sau C-157 p.8 (fișa de model / pachetele de calcul).

---

## Sesiunea 174 — 23 noiembrie 2026, ~04:11–04:35 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: proba „vechi lângă nou” pentru `attn_*_2`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358. Planul și predicțiile urcate
**înainte** de cod (`b6be099`, `docs/C-157_P2_ATTN_TILE2.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_tile_probe` (adăugare) | `Prog2` / `PROGS2`, `launch_bytes2`, `judge_pair(_set)` (lanțul nou judecat cu marginile vechi + comparat cuvânt cu cuvânt cu cel vechi), `Probe2` (rânduri `kt atentie2 …`, timpul nou lângă cel vechi), `parse_attn_tile2`; interfața veche neschimbată | PASS (compilat) |
| T184 (4 teste) | SHA / registre / memorie partajată ale celor 3 programe noi; cele două lanțuri pe 5 seturi mici prin procesorul de comenzi: identice, în margine; greșeli plantate prinse (memoria partajată veche în QMD, un ulp în dS, citire scurtă, set lipsă); rândurile ↔ parserul, parserele nu se amestecă | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **881 de teste** (+7 ignorate), build no_std | PASS |
| Nota PREDARE pentru OS | `integration/cyber-universe/C-157_P2m_atentie2-vechi-langa-nou.md` | gata |
| Pe placă: aceiași biți ca vechii, ~0,6–1,2 / ~0,7–1,1 / ~1,2–2,0 ms | — | NOT TESTED |

**Ce e nou pentru placă:** cele 3 programe `attn_fwd_tile2` / `attn_back_tile0_2` / `attn_back_tile_2` (117 / 52 / 79 registre,
37 888 / 33 024 / 33 024 B partajați); nimic în registre sau prin GSP.

**Următorul pas:** C-157 p.2 — comparația, când OS-ul rulează proba nouă pe placă; până atunci C-160 p.7 (`attn_p`, când OS-ul adaugă
`T::AttnP`) sau următorul punct nefăcut din C-157.

---

## Sesiunea 173 — 23 noiembrie 2026, ~03:10–03:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: `attn_back_tile0_2` și `attn_back_tile_2`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358. Clonele vechi de pe disc nu se
puteau aduce la zi (istorii fără legătură): lucrat din clone noi. Mesa NAK 25.0.7 reconstruit în cloud (`attn_back_tile0` identic).
Planurile și predicțiile urcate **înainte** de cod (`133ce7c`, `f145d37`; `docs/C-157_P2_ATTN_TILE2.md`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_back_tile0_2` (lângă cel vechi) | aceleași operații în aceeași ordine; plăcile V / P cu rânduri de 65, `dot` fără gardă sub diagonală, citiri câte 8, bucle câte 4; SHA-256 `9a8f9760…4a00d2`, **52 de registre** (prima compilare 135 → reparat), 33 024 B | PASS (compilat) |
| Buclele `attn_back_tile0_2` | dP 26 instrucțiuni la 16 `ffma` (vechi 53), 0 `bssy`; `dot` sub diagonală 43 la 4 (vechi 84), 0 `bssy` | PASS |
| T182 (4 teste) | emularea literală a GLSL-ului nou = `attn_back` mod 0 bit cu bit pe 10 forme; lansarea = `attn_back_tile0`; 7 greșeli plantate prinse | PASS (SIMULARE) |
| `attn_back_tile_2` (lângă cel vechi) | dS-ul lui dQ cu rânduri de 65, plăcile fără gardă, citiri câte 2 / 4, bucle câte 4; SHA-256 `dc50f7d4…67468b`, **79 de registre** (104 / 84 înainte de reparații), 33 024 B | PASS (compilat) |
| Buclele `attn_back_tile_2` | dQ ≈ 26 la 16 `ffma` (vechi 76), dK / dV 27 la 16 (vechi 120), 0 `bssy` | PASS |
| T183 (5 teste) | emularea literală = `attn_back` mod 1 bit cu bit pe 10 forme; lansarea = `attn_back_tile`; garda `i < T` scoasă pe ultima placă prinsă (−0 → +0) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **877 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: aceiași biți și timpul (~0,7–1,1 / ~1,2–2,0 ms față de 1,81 / 3,99) | — | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (nepredat; vine în proba „vechi lângă nou”).

**Următorul pas:** proba „vechi lângă nou” (adăugare în `attn_tile_probe`: cele 3 programe `*_2` pe aceleași seturi, judecate bit cu bit
față de cele vechi, plus timpul pe setul mare; fără să schimb `Prog` / `PROGS` de azi, pe care OS-ul le folosește) și nota PREDARE.
C-160 p.7 (`attn_p`) când OS-ul adaugă `T::AttnP`; la orice test nou pe placă, C-157 p.2 are întâietate.

---

## Sesiunea 172 — 23 noiembrie 2026, ~02:11–02:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2, partea a doua pentru os-358: `attn_fwd_tile2`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-358. Planul și predicțiile urcate
**înainte** de cod (`7fa6afa`, `docs/C-157_P2_ATTN_TILE2.md`). Mesa NAK 25.0.7 reconstruit în cloud (`attn_fwd_tile` a ieșit identic).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `attn_fwd_tile2` (lângă cel vechi, nimic schimbat) | aceleași operații în aceeași ordine ca `attn_fwd_tile`; rânduri de 65 în memoria partajată; plăcile de sub diagonală fără gardă; citirile plăcilor Q / K / V emise deodată; bucle desfăcute câte 4; SHA-256 `2e8cda57…a3dc08`, 117 registre, 37 888 B partajați | PASS (compilat, listarea verificată) |
| Buclele (din listare) | faza A 27,3 instrucțiuni la 16 `ffma` (vechi 38), faza C sub diagonală 26,5 (vechi 68), 0 `bssy`; prima compilare era peste prag (43 / 36) — reparat cu adrese bază + constantă | PASS (după o reparație) |
| T181 (4 teste) | 10 forme: = `attn_fwd_tile` bit cu bit (același model pe procesor); QMD cu memoria partajată veche, grilă scurtă, bloc greșit, d > 64 — prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy, **868 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: aceiași biți ca `attn_fwd_tile` și ~0,6–1,2 ms față de 2,49 | — | NOT TESTED |

**Ce e nou pentru placă:** nimic încă (nepredat; vine în proba „vechi lângă nou”, după cele două programe „înapoi”).

**Următorul pas:** `attn_back_tile0_2` și `attn_back_tile_2` (aceleași patru schimbări; plan + predicții întâi), apoi proba „vechi lângă
nou” ca adăugare în `attn_tile_probe` și nota pentru OS. C-160 p.7 (`attn_p`) când OS-ul adaugă `T::AttnP`; la orice test nou pe
placă, C-157 p.2 are întâietate.

---

## Sesiunea 171 — 23 noiembrie 2026, ~01:10–01:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: comparația os-358 (atenția de antrenare pe plăci, pe placa reală)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă (os-358, 00:36) → C-157 p.2 are întâietate; centrul de
comandă a cerut (01:12) lămurirea timpilor de 4–9 ori peste estimare. Clona locală veche (17 nov) păstrată ca ramura locală
`vechi-local-2026-11-17`, lucrat pe `origin/g0-g2-fundatie`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Corectitudinea os-358 față de predicții | 6/6 seturi; „înapoi” 100 % exacte; `attn_fwd_tile` 38,8 % exacte (prezis 20–80 %), 89 ‰ (≤ 300) | PASS (pe placă, MĂSURAT de OS) |
| Timpul os-358 față de predicții | 2,49 / 1,81 / 3,99 ms față de ~0,53 / ~0,49 / ~0,42–0,68 → 0,50–0,73 TFLOP/s; ~297 ms pe bucata #513 | FAIL (estimarea) |
| `tools/buget-antrenare/nak_bucle.py` (nou) | buclele listărilor NAK numărate (instrucțiuni, întârzieri, `ffma`, citiri partajate / globale, zone `bssy`) + modelul os-358 (emisie / lanțul blocului / bănci partajate) | 0,88–1,83 / 0,35–0,76 / 0,96–2,00 ms modelat; `fwd` explicat, „înapoi” factor ~2 NECUNOSCUT |
| Cauzele (DEDUS) | bucle cu 38–120 instrucțiuni pentru 16 `ffma`, garda pe fiecare rând la fiecare pas; conflicte 16 la 1 pe placa K (`fwd`); plăcile urcate câte o valoare; 16–24 warp-uri pe SM | — |
| Comparația + notele | `docs/C-157_P2_COMPARATII.md` (secțiunea os-358), `docs/C-160_P7_ATENTIA_PROBA.md` (rezultatul pe placă), nota `integration/cyber-universe/C-157_P2l_os-358_atentie.md` | gata |
| `tools/check.sh` | format, clippy, **864 de teste** (+7 ignorate), build no_std (cod Rust neschimbat) | PASS |

**Ce e nou pentru placă:** nimic. Pasul de aur mic pe placă (os-351) nu e blocat (programele vechi, forme mici).

**Următorul pas:** C-157 p.2, partea a doua pentru os-358: plan + predicții (scrise înainte) pentru `attn_*_tile2` — aceiași biți: rânduri
de 65 în memoria partajată, plăcile de sub diagonală fără gardă, citirile unei plăci emise deodată, bucla desfăcută câte 4 — apoi
SIMULARE și proba „vechi lângă nou” în aceeași rulare. Apoi C-160 p.7 (`attn_p`, când OS-ul adaugă `T::AttnP`) și C-157 p.7 partea a doua.

---

## Sesiunea 170 — 23 noiembrie 2026, ~00:10–00:27 (ora României), în cloud, FĂRĂ placă — **C-157 p.7: simbolul ales rămâne pe placă (primul pas al generării fără drum la procesor)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-355; OS-ul n-a adăugat încă
`T::AttnP` (C-160 p.7 așteaptă) → C-157 p.7. Planul și predicțiile urcate **înainte** de cod (`3e5e85a`). Lanțul P7 nu e necesar:
singurul lucru dintr-o poziție care depinde de simbolul de dinainte e rândul de încorporare. Mesa NAK 25.0.7 reconstruit în cloud
(`embed` a ieșit identic). Lucrat din clone noi (`origin/g0-g2-fundatie`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Program nou `embed_dev` | `embed` cu simbolul citit din cuvântul 0 al rezultatului argmax al poziției de dinainte; indice ≥ vocabular → NaN, nimic citit din tabelă; 19 registre, 68 instrucțiuni, SHA-256 `5eb883c6…5cddfce0`; aceleași operații de calcul ca `embed` | PASS (compilat, comparat) |
| `kronos_batch` + `Generation::next_batch` / `accept_batch` + `Prog::EmbedDev` (doar adăugări) | lista unui lot de poziții = listele de azi (`lipita-ln-32`) cu `embed_dev` unde simbolul vine de pe placă + argmax în locul fiecărei poziții (`rezultate + 16·poziție`) | PASS |
| T180 (6 teste) + 3 în modul | tot textul pe o sonerie = o poziție pe sonerie (simboluri, cuvinte argmax, cache-uri bit cu bit); loturi de 4 / 1; citire veche + `EachLaunch`; `Once` + citire veche dă alte simboluri (→ `EachLaunch` obligatoriu); 3 greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **864 de teste**, build no_std | PASS |
| Pe placă: proba „aceleași 16 simboluri” cu loturi de 4, apoi tot textul | nota pentru OS: `integration/cyber-universe/C-157_P7_simbol-pe-placa.md`, commit de legat `0d22357` (CI verde; codul `40a82b0`) | NOT TESTED |

Viteza DEDUS: ~710–800 simb/s cu lotul scris tot înainte, ~870–910 cu scrierea lotului următor cât placa lucrează (azi 635,90).
**Ce e nou pentru placă:** programul `embed_dev` + o trimitere cu mai multe poziții (un singur lucru nou pe test).

**Următorul pas:** la primul test nou pe placă: C-157 p.2. Când OS-ul adaugă `T::AttnP`: C-160 p.7 legarea lui `attn_p`. Altfel
C-157 p.7 partea a doua (scrierea lotului următor cât placa lucrează: două zone de lansări — plan în SIMULARE) sau p.8 (fișa de model).

---

## Sesiunea 169 — 22 noiembrie 2026, ~23:11–23:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.5: ceasul termic (tabloul la N secunde, pragul de temperatură, înainte/după viteza maximă)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-355. **C-160 p.7 (legarea lui `attn_p`)
așteaptă rândul OS-ului** (`T::AttnP` în `gpu_i10.rs`; OS-ul e pe `44a4d16`, sesiunea lui ocupată) → după regula cozii, C-157 p.5
(tabloul merge pe placă din os-323). Planul și predicțiile urcate **înainte** de cod (`54ff52d`). Clonele vechi de pe disc aveau
ramurile locale desincronizate: păstrate ca `backup-vechi-2026-11-18` (doar local), lucrat din `origin`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pragul (propunere) | avertizare 80 °C, oprire 85 °C, pornire din nou ≤ 70 °C, tablou mut > 10 s; oprire imediată la motivele 0x08/0x20/0x40/0x80; sursa: NVIDIA, maximum 93 °C la RTX 3070 Ti | DEDUS |
| `gsp::rusd_watch` (doar adăugări) | `ThermalLimits`, `Watch::{new, due, observe, summary, stopped}`, `may_start`, `compare_boost` → `BoostSeen`, `after_wait_ms`, `temp_stamp`, `parse_kw`, rânduri `kw` | PASS |
| T179 (7 teste) + 2 în modul | toate 7 predicțiile la prima rulare; 6 greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **855 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: temperatura sub lucru, marca la fiecare 500 ms, ceasurile după cerere | nota pentru OS scrisă (`integration/cyber-universe/C-157_P5_ceas-termic.md`) | NOT TESTED |

Note: `docs/C-157_P5_CEAS_TERMIC.md`. Răspuns la os-323: motivul 0x1 = `GPU_IDLE`. **Ce e nou pentru placă:** nicio comandă; doar
momentul (tabloul pornit înainte de viteza maximă / pe durata lucrării).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (os-351, os-352, proba atenției). Când OS-ul adaugă `T::AttnP`: C-160 p.7
legarea lui `attn_p` în pas. Altfel C-157 p.7 (generarea fără drum la procesor) sau p.8 (fișa de model).

---

## Sesiunea 168 — 22 noiembrie 2026, ~22:10–22:25 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: `attn_p`, doar P fără P·V**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la os-355 → C-160 p.7, cu planul și
predicțiile urcate **înainte** de cod (`3491d3f`). Clona veche de pe disc avea ramura locală desincronizată: păstrată ca
`backup-local-veche-2` (doar local), lucrat din `origin/g0-g2-fundatie`. Mesa NAK 25.0.7 reconstruit în cloud (`attn_fwd` ieșit identic).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_p` (Mesa NAK 25.0.7, program nou, doar adăugări) | `attn_fwd` fără bucla P·V: același cbuf (`att` nefolosit), aceleași blocuri de 32 și grilă; SHA-256 `786ae995…148d386e`, **22 de registre**, 173 de instrucțiuni (`attn_fwd`: 25 / 221) | PASS (compilat) |
| Codul compilat | aceleași operații cu virgulă mobilă pentru P ca `attn_fwd` (acesta are în plus doar `ffma`-ul P·V); `att` nu apare în cod | PASS |
| T178 (6 teste) | P **bit cu bit** = `attn_fwd` pe 7 forme, `att` neatins, P suprascris refăcut exact; 3 greșeli plantate prinse | PASS (SIMULARE) |
| Costul | ≈ **0,51** din `attn_fwd` (ciclurile scrise de NAK pe pereche: 98 față de 191) | DEDUS, nemăsurat |
| `tools/check.sh` | format, clippy `-D warnings`, **846 de teste** (+7 ignorate), build no_std | PASS |
| Legarea în `train_step::Plan` | cere o variantă nouă în `train_step::Prog`, pe care OS-ul o potrivește exhaustiv → anunțată în hub întâi | NOT TESTED (nefăcut) |

Note: `docs/C-160_P7_ATTN_P.md`. Nimic nou pentru placă.

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (os-351, os-352, proba atenției). Până atunci C-160 p.7: legarea lui `attn_p`
în pas (`Plan::new_p_recalc` cu `Prog::AttnP`, după ce OS-ul adaugă rândul din „Ce oferă”), apoi programele „pe plăci” în pas.

---

## Sesiunea 167 — 22 noiembrie 2026, ~21:11–21:30 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-355) + C-160 p.7: atenția înapoi fără P păstrat**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. **Test nou pe placă:** os-355 (două teste într-o pornire, 20:06 / 20:08) →
C-157 p.2 întâi. Apoi C-160 p.7 cu planul și predicțiile urcate **înainte** de cod (`3046b22`). Clona veche de pe disc avea ramura locală
desincronizată: păstrată ca `backup-local-veche` (doar local), lucrat din `origin/g0-g2-fundatie`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2, os-355 | #651 pe `lipita-ln-32`: placa **2 045 µs** (estimat ~2 030), driverul 1 385 (~1 317), **285,75 simb/s** (~293); amprenta de referință #651 `0x79eec72f`; #513 dieta 2 repetat (647,24 simb/s, driverul 379); estimare pentru `--k651 --argmax-fara-copie --dieta2`: ~340–350 simb/s; nota `integration/cyber-universe/C-157_P2k_os-355_k651.md` (`92da7af`) | PASS (MĂSURAT pe placă de OS) |
| `Plan::new_p_recalc` (doar adăugări) | un singur buffer P pentru toate straturile; la întoarcere, stratul l relansează `attn_fwd` pe `qkv`-ul lui (eticheta `inapoi:atentia-P`) dacă un strat de după l-a suprascris → L − 1 lansări în plus; `Plan::p_rebuilt`, `Plan::p_relaunches`; `Plan::new` neschimbat | PASS |
| T177 | pasul mic `sgd` / `adamw_513`, 10 pași: **bit cu bit** egal cu P păstrat, verdictul față de PyTorch trece; 4 straturi: bit cu bit; fără relansări → prins | PASS (SIMULARE) |
| Memoria arenei | #513 lot 12 × 512: **7,70 → 6,15 GiB** (acum încape sub 7 GiB); #651 6 × 512: 8,38 → 6,76 GiB; toate 5 predicțiile în ±3 % | PASS (DEDUS) |
| `tools/check.sh` | format, clippy `-D warnings`, **840 de teste** (+7 ignorate), build no_std | PASS |
| Pe placă: că a doua lansare dă aceiași biți (fără `atomic`, ordine fixă); costul ~17 ms pe bucată #513 | nepredat | NOT TESTED |

Note: `docs/C-160_P7_P_RECALCULAT.md`. Nimic nou pentru placă (relansarea folosește `attn_fwd`, deja în pasul de aur mic).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (os-351, os-352, proba atenției). Până atunci C-160 p.7: un program care face
doar P (fără P·V) pentru relansare, apoi programele „pe plăci” în pas; plan și predicții înainte.

---

## Sesiunea 166 — 22 noiembrie 2026, ~20:10–20:35 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-353, dieta 2) + C-160 p.7: proba atenției pe plăci**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. **Test nou pe placă:** os-353 (dieta 2 A+B, 19:36) → C-157 p.2 întâi.
Apoi C-160 p.7: proba atenției pe plăci pentru placă, cu planul și predicțiile urcate **înainte** de cod (`608f377`). Clona veche de
pe disc avea ramura locală desincronizată; am lucrat într-o clonă proaspătă, nimic șters.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2, os-353 | driverul **390 µs** (estimat 410–460), **635,90 simb/s** (estimat 625–645), 18/18 corecte, 8 cuvinte de înregistrări, 21 de citiri ale așteptării; ținta dietei „driver sub 0,5 ms” **atinsă pe placă**; `docs/C-157_P2_COMPARATII.md` (`4d2d849`) | PASS (MĂSURAT pe placă de OS) |
| `attn_tile_probe` (modul nou, doar adăugări) | lanțul `attn_fwd_tile` → `attn_back_tile0` → `attn_back_tile`, 5 seturi mici + `atentie-513-b4` (B 4, T 512, ~151 MB) pentru timp; fiecare program judecat singur (cele „înapoi” pe P / dS citite de pe placă → predicție bit cu bit); rânduri `kt atentie`, `parse_attn_tile` | PASS (SIMULARE) |
| T176 | 5/5 seturi, toate elementele exacte (simulatorul = modelele); greșeli plantate prinse (P stricat → doar înainte pică); benzile = lansarea întreagă; rândurile citite înapoi | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **835 de teste** (+7 ignorate), build no_std | PASS |
| Pe RTX 3070 Ti: corectitudine + viteza (estimat ~0,53 / ~0,49 / ~0,42–0,68 ms pe lansare la B 4; ~52–61 ms pe bucată #513) | predat OS-ului, după os-351 și os-352 | NOT TESTED |

Note: `docs/C-160_P7_ATENTIA_PROBA.md`, nota pentru OS `integration/cyber-universe/C-160_P7e_atentia-pe-placi-proba.md`. Două socoteli
din plan corectate după cod (bufferul ~151 MB, nu ~133; citirea ~0,34 MB, nu ~0,6).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (os-351 pasul de aur mic, os-352 `mm_tc`, apoi proba atenției). Până atunci,
C-160 p.7: „înapoi” fără P păstrat (P recalculat din Q, K — memoria pentru #651), sau C-157 p.7/p.8 când C-160 așteaptă; plan înainte.

---

## Sesiunea 165 — 22 noiembrie 2026, ~19:11–19:35 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: atenția înapoi pe plăci, modul 0**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la ciclul 15:06 → C-160 p.7. Planul și
predicțiile au fost urcate **înainte** de cod (`80968c3`). Clona veche de pe disc avea ramura locală desincronizată; am lucrat într-o
clonă proaspătă, nimic șters. Mesa NAK 25.0.7 reconstruit în cloud (`attn_back_tile` ieșit identic).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_back_tile0` (Mesa NAK 25.0.7) | modul 0 (rândurile lui dS) pe plăci de 64 de rânduri: dP 4 × 4 pe fir din plăci dO / V partajate, lanțul dot un fir pe rând, apoi fiecare fir își rescrie valorile; adrese rotite în memoria partajată (fără conflicte de bănci); același cbuf ca `attn_back`, modul ≠ 0 → nimic scris; SHA-256 `7107ecc6…06530a9a`, **50 de registre**, 32 KiB partajați, 17 `ffma` | PASS (SIMULARE) |
| T175 | emularea literală a GLSL + lansarea = `attn_back` modul 0 **bit cu bit** pe 10 forme (și semnul zerourilor); lanțul → modul 1 = dqkv-ul lui `attn_back`; oracolul f64 ≤ 2⁻¹⁶; NaN deasupra diagonalei fără efect; greșeli plantate prinse (inclusiv bucla e până la 64 pe un rând construit cu −0) | PASS (SIMULARE) |
| Predicțiile 1–4 | toate DA (registre 50 ≤ 80) | PASS |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **826 de teste** (+7 ignorate), build no_std | PASS |
| Viteza pe RTX 3070 Ti (estimat ~18 ms pe bucată, față de ~34; atenția întreagă pe plăci ~52–61 ms față de ~257) | nepredat | NOT TESTED |

Note: `docs/C-160_P7_ATENTIA_INAPOI_MOD0_PE_PLACI.md`. Nimic nou pentru placă (doar adăugări: `nvidia_ga104::attn_back_tile0`,
`gpu_sim::cmdproc::attn_back_tile0_on_cpu`).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, os-351; proba `mm_tc`, os-352). Până atunci: C-160
p.7 — proba de viteză a atenției pe plăci pentru placă (cele trei programe noi, corectitudine + timp, ca `mm_tc_probe`), cu plan și
predicții scrise înainte.

---

## Sesiunea 164 — 22 noiembrie 2026, ~18:11–19:20 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: atenția înapoi pe plăci, modul 1**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la ciclul 15:06 → C-160 p.7. Planul și
predicțiile au fost urcate **înainte** de cod (`3021024`). Mesa NAK 25.0.7 reconstruit în cloud (`attn_back`, `attn_fwd_tile` identice).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `attn_back_tile` (Mesa NAK 25.0.7) | modul 1 (dQ / dK / dV) pe plăci de 64 de poziții, 4 × 4 rezultate pe fir, 32 KiB partajați; același cbuf ca `attn_back`, modul ≠ 1 → nimic scris; SHA-256 `1da80d3f…29a8d7e20`, 73 de registre, 32 `ffma` | PASS (SIMULARE) |
| T174 | emularea literală a GLSL + lansarea = `attn_back` modul 1 **bit cu bit** pe 10 forme; lanțul față de oracolul f64 ≤ 2⁻¹⁶; NaN deasupra diagonalei fără efect; greșeli plantate prinse | PASS (SIMULARE) |
| Predicția registrelor (≤ 64) | 73 — ratată; fără efect asupra ocupării (3 blocuri pe SM oricum, din memoria partajată; DEDUS) | FAIL (notat) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **820 de teste** (+7 ignorate), build no_std | PASS |
| Viteza pe RTX 3070 Ti (estimat ~15–24 ms pe bucată, față de ~44 / ~133) | nepredat | NOT TESTED |

Note: `docs/C-160_P7_ATENTIA_INAPOI_PE_PLACI.md`. Nimic nou pentru placă (doar adăugări: `nvidia_ga104::attn_back_tile`,
`gpu_sim::cmdproc::attn_back_tile_on_cpu`).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, os-351; proba `mm_tc`, os-352). Până atunci: C-160
p.7 — atenția înapoi pe plăci, modul 0 (rândurile lui dS), cu plan și predicții scrise înainte.

---

## Sesiunea 163 — 22 noiembrie 2026, ~17:11–17:40 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: atenția înainte pe plăci**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la ciclul 15:06 → C-160 p.7. Planul și
predicțiile au fost urcate **înainte** de cod (`abd3307`). Clona avea ramura locală veche; am lucrat din `origin/g0-g2-fundatie`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| De ce nu „un warp pe rând” | aceleași iterații de warp ca programul vechi (fără refolosire); „două `mm_train`” ~45 ms | DEDUS |
| `attn_fwd_tile` (Mesa NAK 25.0.7, reconstruit; `attn_fwd` ieșit identic) | blocuri de 256 = 64 de rânduri, 4 × 4 rezultate pe fir din plăci Q/K/P/V partajate; SHA-256 `4ef8dca3…eebe632`, 55 de registre (prima variantă 98), 37 376 B partajați | PASS (SIMULARE) |
| T173 | rândurile i ≤ 15 bit cu bit `attn_fwd`; restul ≤ 86 % din 2⁻²⁰; oracolul f64 ≤ 14,1 % din marginea T160; lanțul → `attn_back` ≤ 2⁻¹⁴; greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **815 teste** (+7 ignorate), build no_std | PASS |
| Viteza pe RTX 3070 Ti (estimat ~19 ms pe bucată, față de ~37 / ~90) | nepredat | NOT TESTED |

Note: `docs/C-160_P7_ATENTIA_PE_PLACI.md`. Nimic nou pentru placă (doar adăugări: `nvidia_ga104::attn_fwd_tile`,
`gpu_compute::layer::{attn_fwd_tile_row_gpu, attn_fwd_tile_gpu, ATTN_TILE_MAX_D}`, `gpu_sim::cmdproc::attn_fwd_tile_on_cpu`).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, os-351; proba `mm_tc`, os-352). Până atunci: C-160
p.7 — atenția înapoi pe plăci (întâi modul 1, coloanele), cu plan și predicții scrise înainte.

---

## Sesiunea 162 — 22 noiembrie 2026, ~16:12–16:35 (ora României), în cloud, FĂRĂ placă — **C-160 p.7: cine e limitat de un fir; atenția cu blocuri de 128**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de la ciclul 15:06 (comparat în sesiunea 161) →
C-160 p.7: aceeași privire ca la `colsum` pentru celelalte programe ale pasului. Planul și predicțiile au fost urcate **înainte** de cod
(`b656c68`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Cine e limitat de un fir, la #513 (`tools/buget-antrenare/fir_limitat.py`) | `ln_back`, AdamW, `gnorm`, `xent`, `gelu_tr`: au destule fire, limitate de memorie (~20 ms pe bucată împreună); **atenția ~257 ms din ~290** (blocuri de 32 → doar 16 warp-uri din 48 pe SM; un fir pe rând); `emb_back` ~12 ms (depinde de text) | DEDUS (factor 2–3) |
| `attn_fwd128`, `attn_back128` (Mesa NAK 25.0.7, reconstruit; `attn_fwd` ieșit identic) | același cod pe fir, blocuri de 128; SHA-256 `2fa2e8ff…fb78b` / `5c611f12…cbb45f`, 25 de registre; în listă `attn_fwd128` diferă printr-o singură instrucțiune (×128 în loc de ×32), operațiile cu virgulă identice | PASS (SIMULARE) |
| T172 | 7 forme: P, att, dS, dqkv **bit cu bit** = programele de 32, niciun element nescris; greșeli plantate (grile prea mici, capul uitat, bloc greșit) prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.100), **811 teste** (+7 ignorate), build no_std | PASS |
| Viteza atenției de 128 pe RTX 3070 Ti (estimat ~257 → ~115 ms pe bucată) | nepredat | NOT TESTED |

Note: `docs/C-160_P7_FIR_LIMITAT.md`. Nimic nou pentru placă (interfața publică: doar adăugări — `nvidia_ga104::{attn_fwd128, attn_back128}`,
`gpu_sim::cmdproc::{attn_fwd128_on_cpu, attn_back128_on_cpu}`).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, os-351; apoi proba `mm_tc`). Până atunci: C-160 p.7 —
atenția „pe plăci” (rândurile împărțite între fire, sumele pe bucăți), cu plan și predicții scrise înainte.

---

## Sesiunea 161 — 22 noiembrie 2026, ~15:11–15:20 (ora României), în cloud, FĂRĂ placă — **C-157 p.2: ciclul automat 15:06 (argmax fără copie)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: ciclul automat 15:06, `test-placa --i9 c135
--argmax-fara-copie` (`ciclu-auto-20261122-1506.txt`, `gpu-jurnal-048.txt`) → întâi C-157 p.2. Clona veche avea ramura locală
desincronizată; am lucrat pe o ramură locală nouă din `origin/g0-g2-fundatie`, nimic șters.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Argmax fără copie pe RTX 3070 Ti (#513, `lipita-ln-32`) | 18/18 poziții simbolul plăcii = procesorului; placa 1 076 µs, driverul 608, simbolul median 1 778 µs; **568,28 simb/s** media (estimat ~550, +3 %) | **PASS pe placă (MĂSURAT de OS)**, comparat de noi |
| De ce driverul a scăzut cu 217 µs, nu cu ~145 | 49 citirea logit-urilor + 85 argmax pe procesor + ~83 amprenta FNV (nu se mai face fără copie) | DEDUS (`kt` os-346 + codul OS `run_top`) |
| Dieta 2 oprită de OS în modul fără copie | A+B (două înregistrări, așteptarea planificată) nu depind de logit-uri → propunere în 4 schimbări mici; estimat driver ~410–460 µs, **~625–645 simb/s** | DEDUS, NOT TESTED |
| `tools/check.sh` (Rust 1.97) | format, clippy `-D warnings`, **807 teste**, build no_std | PASS |

Note: `docs/C-157_P2_COMPARATII.md` (prima secțiune), `integration/cyber-universe/C-157_P2j_argmax-fara-copie.md`. Nimic nou pentru placă.

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, os-351; apoi proba `mm_tc`). Până atunci:
C-160 p.7 — aceeași privire ca la `colsum` pentru `ln_back`, `attn_back` și AdamW (programe în care un fir face prea mult).

---

## Sesiunea 160 — 22 noiembrie 2026, ~14:10–14:35 (ora României), în cloud, FĂRĂ placă — **C-160 p.7, partea a patra: proba `mm_tc` pentru placă**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă în `rezultate/` de la os-349 → C-160 p.7 partea a
patra. Planul, seturile, marginea și predicțiile au fost scrise și urcate **înainte** de cod (`42caf68`, CI verde). Clonele vechi de pe disc
aveau ramuri desincronizate; am lucrat în clone proaspete, nimic șters.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `nvidia_ga104::mm_tc_probe` (doar adăugări) | 5 seturi mici fixe (toate opțiunile TA/TB/BIAS, margini, limitele f16) + `qkv-513` (6 144×2 304×768, 5 lansări, timpul median, citit pe 3 benzi de 16 rânduri); buffer cu gărzi NaN; QMD cu 24 KiB partajați + barieră; intrările scrise bucată cu bucată (~82,6 MB pentru qkv); rânduri `kt mm_tc`, `parse_mm_tc` | PASS (SIMULARE) |
| T171 | seturile 0–4 prin procesorul de comenzi: 5/5 în marginea T168, 22 188/22 188 bit cu bit modelul, cel mai rău 69 ‰ (≤ 100 prezis); benzile = lansarea întreagă octet cu octet; greșeli plantate prinse; QMD fără memorie partajată refuzat | PASS (SIMULARE) |
| `tools/check.sh` (Rust 1.100, ca CI) | format, clippy `-D warnings`, **807 teste**, build no_std; CI roșu pe `8efe392` (o regulă clippy nouă în 1.100, `as_chunks_mut`), reparat în commit-ul următor | PASS |
| `mm_tc` pe RTX 3070 Ti (corectitudine + 8–17 TFLOP/s prezis la qkv) | os-423: corect bit cu bit; 1,03 TFLOP/s (citirile așteptate una câte una, sesiunea 228) | PASS corectitudine / FAIL viteza |

Note: `docs/C-160_P7_MM_TC_PROBA.md`, `integration/cyber-universe/C-160_P7d_mm_tc-proba.md` (commit de legat `54563a5`).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32, apoi proba `mm_tc`; #651 pe `lipita-ln-32`). Până atunci:
C-160 p.7 — aceeași privire ca la `colsum` pentru `ln_back`, `attn_back` și AdamW (programe în care un fir face prea mult).

---

## Sesiunea 159 — 22 noiembrie 2026, ~13:14–13:35 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (`colsum` pe placă, os-349) + C-160 p.7: `colsum` împărțit pe rânduri**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: ciclul automat 12:36, `test-placa --colsum` (os-349) →
întâi C-157 p.2. Clonele vechi de pe disc aveau ramuri desincronizate; le-am adus la `origin`, nimic nepublicat pierdut.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2, os-349 `colsum` pe RTX 3070 Ti | predicția: 3 778 / 3 778 bit cu bit; ieșit: **3 778 / 3 778**, aceleași ‰ pe fiecare set (24/19/447/197/319), toate cele 5 amprente ale ieșirii = modelul | **PASS pe placă (MĂSURAT de OS)**, comparat de noi |
| Timpul `colsum` pe placă | ~0,6–0,7 µs pe rând (buffer în RAM-ul procesorului, un fir pe coloană) → la #513: 73 de `colsum` ≈ 165–275 ms pe bucată > tot pasul PyTorch (156 ms) | DEDUS din MĂSURAT (`tools/buget-antrenare/colsum_timp.py`) |
| C-160 p.7: `colsum_part` (planul și marginea scrise înainte, `5d582a5`) | binar NAK 25.0.7 nou (`740f5d43…`, 121 instr., 20 registre); T170: cel mai rău 48 % din margine, bit cu bit modelul, o bucată = `colsum`, 6 144×768: abaterea de 10× mai mică; greșeli plantate prinse | PASS (SIMULARE) |
| `tools/check.sh` (Rust 1.97) | format, clippy `-D warnings`, **796 de teste** (+7 ignorate), build no_std | PASS |
| `colsum_part` pe RTX 3070 Ti | nepredat | NOT TESTED |

Note: `docs/C-157_P2_COMPARATII.md` (os-349), `docs/C-160_P7_VITEZA_ESTIMARE.md` §6, `docs/C-160_P7_COLSUM_IMPARTIT.md`.

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (pasul de aur mic F32 — sesiunea OS îl leagă acum; `lipita-ln-32` implicit în
os-350; #651 pe sferturi ~293 simb/s). Până atunci: C-160 p.7 partea a patra (proba `mm_tc` pentru placă: seturi fixe + timpul la forma qkv
a lui #513); apoi aceeași privire ca la `colsum` pentru `ln_back`, `attn_back` și AdamW (cine e limitat de un fir care face prea mult).

---

## Sesiunea 158 — 22 noiembrie 2026, ~12:10–12:35 (ora României), în cloud, FĂRĂ placă — **C-160 p.7, partea a treia: pasul de aur mic „mixt”**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă (os-349 cu `colsum` e GATA DE TEST, nerulat) →
C-160 p.7 partea a treia. Toleranța a fost scrisă și urcată **înainte** de cod (commit `2f2321f`). Clona veche de pe disc avea istoria
desincronizată; am lucrat într-o clonă proaspătă, nimic pierdut.

**Ce s-a făcut:** pasul de aur mic cu **toate cele 27 de înmulțiri pe `mm_tc`** (circuitele speciale, intrări f16) și scalarea erorii
S = 1 024 (c/S printr-un `mm_train` 1×1×1, exact), 74 / 76 de lansări pe pas, o trimitere pe pas. Doar adăugări în
`nvidia_ga104::train_step` (`Plan::step_mixed`, `mixed_uploads`, `pack_mixed`, `judge_mixed`, `MixedLaunch`, `LOSS_SCALE`, `MIX_TOL_*`);
lista F32 neschimbată. Nota: `docs/C-160_P7_PAS_MIXT.md`. Commit-ul codului: `352e953`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T169 `sgd`, 10 pași mixt față de PyTorch F32 | eroarea 2,95·10⁻⁵ (tol. 1·10⁻³), gradient 7,5·10⁻⁴ (5·10⁻³), greutăți 2,1·10⁻⁴ (1·10⁻³) | PASS (SIMULARE) |
| T169 `adamw_513`, la fel | eroarea 2,0·10⁻⁵, normele 1,4·10⁻⁵, gradient 7,5·10⁻⁴ — în toleranță; **greutățile 2,4·10⁻² (criteriul scris 1·10⁻³)**, toată abaterea în `in_proj_bias` (gradient k = 0 exact, AdamW amplifică zgomotul); fără ea 8,5·10⁻⁴ | PASS parțial / **FAIL la criteriul scris pentru greutăți** (SIMULARE) |
| T169 predicția „fără scalare e mai rău” | raport 1,00 — **predicție greșită** (modelul mic pornește de la eroarea 44, d(logits) nu atinge marginea f16) | măsurat (SIMULARE) |
| T169 greșeli plantate | `sgd` fără împărțirea la S → oprit la pasul 5 (intrare peste f16); AdamW cu norma nescalată → greutăți 80× peste; AdamW fără împărțire → vizibil doar la `in_proj_bias` | prinse (SIMULARE) |
| `tools/check.sh` (Rust 1.100) | format, clippy `-D warnings`, **791 de teste** (+7 ignorate), build no_std | PASS |
| Pasul mixt / `mm_tc` pe RTX 3070 Ti | nepredat | NOT TESTED |

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (`colsum` 3 778/3 778 bit cu bit, #651 pe sferturi ~293 simb/s, pasul de aur).
Până atunci: C-160 p.7 partea a patra — proba `mm_tc` pentru placă (seturi fixe + timpul la forma qkv a lui #513), ca notă pentru OS
de legat după pasul de aur F32.

---

## Sesiunea 157 — 22 noiembrie 2026, ~11:10–12:05 (ora României), în cloud, FĂRĂ placă — **C-160 p.7, partea a doua: `mm_tc` (înmulțirea antrenării pe circuitele speciale)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după ciclul de la 10:06 (comparat în sesiunea 156;
os-349 cu `colsum` e GATA DE TEST, încă nerulat) → C-160 p.7 partea a doua. A doua unealtă NAK (Mesa 26.3.1) reconstruită în cloud:
`mma16_f16` a ieșit identic (`f8c0db68…`). Clonele vechi de pe disc nu se mai puteau actualiza; am lucrat în clone proaspete, nimic pierdut.

**Ce s-a făcut:** programul nou `mm_tc` (`tools/nak/mm_tc.comp`, SHA-256 `f60cd944…1ee3`, 2 632 instrucțiuni, 64 registre, bloc 128,
24 KiB partajați, argumentele la 0x700): aceeași interfață ca `mm_train` (f32, `TA`/`TB`/`BIAS`), dar intrările rotunjite la f16 și
produsele adunate de circuitele speciale (16 `hmma.m16n8k16.f32` pe felia de 32). Doar adăugări: `nvidia_ga104::mm_tc`,
`gpu_compute::mm_tc` (referința, marginea scrisă înainte, prețul f16, verdictul, modelul), `gpu_sim::cmdproc::{mm_tc_on_cpu, MM_TC_NEEDS}`.
Nota: `docs/C-160_P7_MM_TC.md`. Commit-ul codului: `951bae5`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T168 5 forme × 8 combinații de opțiuni (blocuri parțiale) | în marginea (K + 3)·2⁻²³·Σ, cel mai rău 46 ‰ | PASS (SIMULARE) |
| T168 pe greutățile reale `in_proj` (Y, dX, dW) | ≤ 30 ‰ din margine; față de F32 ≤ 206 ‰ din margine + prețul f16, abaterea relativă ~3·10⁻⁴ | PASS (SIMULARE) |
| T168 refuzuri + greșeli plantate (rezultat F32 fără rotunjire, modelul `mm_train`, element mutat 1 %) | prinse, nicio scriere | PASS (SIMULARE) |
| T168 limita f16 | gradient 1e-8 → 0; înmulțit cu 2¹⁶ → păstrat | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **786 de teste** (+7 ignorate), build no_std | PASS |
| `mm_tc` pe RTX 3070 Ti | nepredat (întâi `colsum`, apoi pasul de aur) | NOT TESTED |

Estimare revăzută după listare (DEDUS): `mm_tc` așa cum e ~8–17 TFLOP/s (frâna: intrările f32 + plăci 64×64 → memoria plăcii).

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (`colsum` 3 778/3 778 bit cu bit, #651 pe sferturi ~293 simb/s, pasul de aur).
Până atunci: C-160 p.7 partea a treia — scalarea erorii în lista pasului cu `mm_tc` + proba „aceeași eroare pe 10 pași” (SIMULARE), apoi
proba `mm_tc` pentru placă (seturi fixe + timpul la forma qkv a lui #513).

---

## Sesiunea 156 — 22 noiembrie 2026, ~10:11–10:50 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (lista `lipita-ln-32` pe placă) + C-160 p.7, partea întâi (estimarea vitezei de antrenare)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: ciclul automat 10:06, `test-placa --ln-32` → întâi C-157 p.2.
(Clona veche de pe disc avea istoria scurtată și nu se mai putea actualiza; am clonat din nou, nimic pierdut — totul era pe GitHub.)

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2, `lipita-ln-32` pe placă | estimat placa ~1 070 µs / ~510 simb/s → ieșit **1 071 µs / 503,5 simb/s** (simbolul median); 16/16 identice, 0 poziții lente; sferturile și LayerNorm nou se adună exact pe lansare; „logit-urile ≠ os-322” = altă ordine a sumelor, normal; amprenta de referință `0x6c8501f0`. `docs/C-157_P2_COMPARATII.md`, nota `integration/cyber-universe/C-157_P2i_os-346_ln-32.md` (propun `lipita-ln-32` implicit) | MĂSURAT (de OS) / comparat |
| C-160 p.7, partea întâi | `docs/C-160_P7_VITEZA_ESTIMARE.md` + `tools/buget-antrenare/viteza.py`: PyTorch scoate ~25 TFLOP/s (bf16), peste plafonul F32 al plăcii (~21,7) → **un motor numai F32 ajunge cel mult la ~0,5× PyTorch**; ca să-l depășim: circuitele speciale f16 la ~66 % din plafon; `mm_train` de azi ~0,09× (DEDUS); ordinea măsurătorilor scrisă dinainte | DEDUS |
| `tools/check.sh` | format, clippy `-D warnings`, **773 de teste** (+7 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `colsum`, pasul de aur mic | NOT TESTED (predate) |

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (#651 pe sferturi ~293 simb/s, `colsum` 3 778/3 778 bit cu bit, pasul de aur mic).
Până atunci: C-160 p.7 partea a doua — programul `mm_tc` (f16 × f16 → f32 pe circuitele speciale, aceeași interfață ca `mm_train`) în SIMULARE.

---

## Sesiunea 155 — 22 noiembrie 2026, ~09:10–09:35 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 6, partea a doua (pasul de aur mic întreg ca listă pentru OS)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-343 (deja comparat în sesiunea 154) →
C-160 punctul 6, partea a doua.

**Ce s-a făcut:** lista pasului de aur mic (75 de lansări la `adamw_513`, 73 la `sgd`), care stătea până acum doar în testul T165, e acum
în bibliotecă — modulul **`nvidia_ga104::train_step`** (doar adăugare): cele 13 programe cu SHA-256 (`check_programs`), `Plan` (arena plăcii,
~2,8 MiB, și ce scrie procesorul o singură dată), `Plan::step` (lansările unui pas, fiecare cu o etichetă: ce calculează), `pack` (zona de
control: cbuf + QMD pe lansare → **o singură trimitere pe pas** cu `encode_sequence_fresh`), `judge` → `Verdict` față de PyTorch în
toleranțele hub-ului, rândurile `kt pas-aur …` + `parse_rows`. **T165 rulează acum exact lista bibliotecii**, un pas = o trimitere (înainte:
o lansare pe trimitere) — aceleași cifre. Nota pentru OS: `integration/cyber-universe/C-160_P6b_pasul-de-aur-pe-placa.md` (de legat după ce
`colsum` trece pe placă). Commit-ul codului: `29c1076`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T165 `sgd`, lista bibliotecii, 10 trimiteri | eroarea ≤ 1,1e-7 rel.; greutățile 6,0e-8 / 2,4e-7 (tol. 1e-6); verdictul bibliotecii: cel mai rău 239 ‰ | PASS (SIMULARE) |
| T165 `adamw_513`, la fel | greutățile 2,4e-6 / 1,28e-5 (tol. 1e-4), normele ≤ 8,9e-8 rel.; cel mai rău 128 ‰ | PASS (SIMULARE) |
| T165 greșeli plantate în listă (reziduul uitat, scara erorii, tăierea uitată, dW-ul capului peste simboluri) | prinse toate, și de verdictul bibliotecii | PASS (SIMULARE) |
| T165 lățimile lui #513 (1 strat, greutăți inventate) | 44 de lansări, 320 MiB; față de oracol ca înainte | PASS (SIMULARE) |
| T167 lista, zona de control, încărcarea, refuzurile, verdictul + rândurile citite înapoi | 5 teste | PASS |
| `tools/check.sh` | format, clippy `-D warnings`, **773 de teste** (+7 ignorate), build no_std | PASS |
| CI GitHub | roșu pe `29c1076`/`0dc24a6` (clippy 1.100: `chunks_exact` → `as_chunks`), reparat în `dd67483`: **verde** | PASS |
| Pasul de aur pe RTX 3070 Ti | predat (nota), după `colsum` | NOT TESTED |

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (întâi #651 pe sferturi, estimat ~293 simb/s; apoi `colsum`, predicția
3 778 / 3 778 bit cu bit). Până atunci: C-160 p.7 pregătirea (estimarea înmulțirilor antrenării pe circuitele speciale) sau, dacă OS-ul o
cere, probe pe rând pentru celelalte programe „înapoi”.

---

## Sesiunea 154 — 22 noiembrie 2026, ~08:10–09:05 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-343, #651 pe placă) + C-160 punctul 6 (primul program „înapoi” predat OS-ului)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: **os-343** (Kronos #651, 07:36) → întâi C-157 p.2.

**Ce s-a făcut:** (1) **Comparația după os-343** (`docs/C-157_P2_COMPARATII.md`, nota `integration/cyber-universe/C-157_P2h_os-343_k651.md`,
commit `89593ac`): 5 161 µs median față de 5,1–5,6 ms estimat (194,34 simb/s); fiecare fel de lansare durează la #651 cât la #513
(placa scalează exact cu straturile); driverul ~5,9 µs pe lansare + ~300 fix (DEDUS) → dieta 2 câștigă mai mult la #651; estimare pentru
#651 pe sferturi: ~2 030 µs placa, **~293 simb/s** (DEDUS). Nimic nou pe placă. (2) **C-160 punctul 6, prima parte:** proba **`colsum`**
pentru placa reală — modulul `nvidia_ga104::colsum_probe` (5 seturi fixe, buffer de 64 KiB cu gărzi NaN, `launch_bytes`, `judge_set`
în marginea scrisă în T155 față de oracolul f64 + câte elemente sunt bit cu bit modelul, rândurile `kt colsum …`, `parse_colsum`) și
`gpu_compute::train::colsum_margin` (marginea din T155 mutată în bibliotecă). Doar adăugări. Nota: `integration/cyber-universe/C-160_P6_primul-program-inapoi.md`, commit `3b4ca77`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-157 p.2, os-343 | estimat 5,1–5,6 ms → ieșit 5 161 µs; pe lansare identic cu #513 | MĂSURAT (de OS) / comparat |
| T166a proba `colsum` prin pushbuffer + QMD | 5/5 seturi în margine, **3 778 / 3 778 bit cu bit** față de model, cel mai rău 447 ‰ | PASS (SIMULARE) |
| T166b greșeli plantate | fără lansare, grilă scurtă, rând lipsă, alt mod, μ/rstd ale altui rând — prinse pe toate seturile | PASS (SIMULARE) |
| T166c/d | gardă atinsă, element mutat, 1 ulp (trece marginea, nu bit cu bit), NaN; rândurile citite înapoi | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **768 de teste**, build no_std | PASS |
| `colsum` pe RTX 3070 Ti | predat (nota de mai sus), așteaptă Release OS + testul centrului de comandă | NOT TESTED |

**Următorul pas:** la primul test nou pe placă: C-157 p.2 (întâi #651 pe sferturi, estimat ~293 simb/s; apoi `colsum`, predicția
3 778 / 3 778 bit cu bit). Până atunci: C-160 p.6 partea a doua (pasul de aur mic întreg ca listă pentru OS: ce e nou pentru placă,
fișierele, verdictul) sau C-160 p.7 pregătirea (estimarea înmulțirilor antrenării pe circuitele speciale).

---

## Sesiunea 153 — 22 noiembrie 2026, ~07:10–07:40 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 5 (pasul de aur mic cap-coadă pe placa simulată)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după ciclul de la 05:06 (comparat în sesiunea
151) → C-160 punctul 5.

**Ce s-a făcut:** pasul întreg de antrenare al modelului mic rulează acum **doar ca listă de lansări** pe placa simulată — toate cele
10 programe de antrenare + `vadd` (reziduul, a rulat deja pe placă în generare), prin pushbuffer + QMD, tensoarele intermediare în
memoria plăcii: **75 de lansări pe pas** la `adamw_513` (73 la `sgd`) = 31 pe strat + 13. Procesorul doar încarcă lotul și
greutățile o dată, zeroizează o dată gradienții, face listele de segmente ale lui `emb_back` și citește ce comparăm. Test nou:
`crates/nvidia-ga104/tests/sim_c160_p5_golden.rs` (T165; doar teste, nimic schimbat în crate-uri, OS-ul compilează neschimbat).
Nota: `docs/C-160_P5_PAS_DE_AUR.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T165 `sgd`, 10 pași față de PyTorch | eroarea ≤ 1,1e-7 rel.; gradientul pasului 1 1,5e-7 abs.; greutățile 6,0e-8 / 2,4e-7 (tol. 1e-6) | PASS (SIMULARE) |
| T165 `adamw_513`, 10 pași față de PyTorch | eroarea ≤ 8,8e-8 rel.; gradientul 1,5e-7; greutățile 2,4e-6 / 1,28e-5 (tol. 1e-4); normele ≤ 8,9e-8 | PASS (SIMULARE) |
| T165 greșeli plantate în lista driverului | reziduul uitat, scara erorii, dW-ul capului peste simboluri — prinse după 1 pas; tăierea uitată — prinsă doar după 10 pași | PASS (SIMULARE) |
| T165 lățimile lui #513, greutăți inventate, 1 strat | 44 de lansări, ~320 MiB; un pas `adamw_513` față de oracol: gradient 5,2e-7, greutăți 6,1e-6 | PASS (SIMULARE) |
| T165 lățimile lui #513, toate 12 straturile (`#[ignore]`, de mână, ~3 min) | 385 de lansări, ~1 545 MiB; gradient 5,1e-7, greutăți 6,9e-6 | PASS (SIMULARE) |
| Pasul de aur 513 adevărat (greutățile reale) | greutățile #513 nu sunt în cloud (hub-ul are doar rețeta) | BLOCKED (în cloud) |
| `tools/check.sh` | format, clippy `-D warnings`, **760 de teste** (+7 ignorate), build no_std | PASS |
| Pasul pe RTX 3070 Ti | nepredat (C-160 p.6) | NOT TESTED |

Corectat pe drum: prima rulare la lățimile lui #513 a citit memorie nescrisă — rândurile gradientului `emb_pozitie` după lungimea
textului; acum driverul zeroizează o dată tot bufferul de gradienți (PyTorch are 0 acolo).

**Următorul pas:** C-160 punctul 6: predarea primului program „înapoi” pe placă (nota pentru OS); la primul test nou pe placă:
C-157 punctul 2.

---

## Sesiunea 152 — 22 noiembrie 2026, ~06:11–06:35 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4, programele 9 și 10 (`gnorm` + `opt_step`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după ciclul de la 05:06 (comparat în sesiunea
151) → C-160 punctul 4 mai departe. (Dosarele locale vechi aveau ramurile în urmă; am lucrat în clone proaspete; istoria de pe GitHub
neatinsă.)

**Ce s-a făcut:** ultimele două programe ale pasului de antrenare — acum **toate cele 10** există în SIMULARE. (1) `gnorm` (programul 9):
norma totală a gradientului pe toți tensorii + factorul de tăiere `clip_grad_norm_`, fără `atomic` (sume parțiale pe blocuri, apoi un
bloc), 135 de instrucțiuni, SHA-256 `253c8e00…7322a594`. (2) `opt_step` (programul 10): pasul SGD / AdamW pe toți parametrii, cu
factorul de tăiere citit din memoria plăcii, totul `precise` (NAK nu contopește nimic), 61 de instrucțiuni, SHA-256 `8e15a8b6…40b3b12`.
NAK împarte prin înmulțire cu inversul (`mufu.rcp`) — modelat așa. Mesa NAK 25.0.7 reconstruit în cloud (`emb_back` identic).
Adăugări (nimic redenumit, OS-ul compilează neschimbat): `nvidia_ga104::{gnorm, opt_step}`, `gpu_compute::layer::{gnorm_block_gpu,
gnorm_finish_gpu, grad_norm_gpu, OptScalars, opt_step_gpu, GNORM_SQUARE, GNORM_FINISH}`, `gpu_compute::train::{AdamW::scalars,
AdamScalars}`, `gpu_sim::cmdproc::{GNORM_NEEDS, gnorm_on_cpu, opt_step_on_cpu}`. Nota: `docs/C-160_P4_OPT.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Compilarea NAK | Mesa reconstruit în cloud; `emb_back` identic; `gnorm`, `opt_step` noi | PASS (compilat, nerulat) |
| T163 `gnorm` față de oracolul f64 | 10 forme: ≤ 7,4 % din marginea scrisă; pe gradientul PyTorch al pasului 1: N = norma PyTorch (abatere 0) | PASS (SIMULARE) |
| T163 valori speciale, biți, refuzuri, 8 greșeli plantate | toate | PASS (SIMULARE) |
| T164 `opt_step` | SGD bit cu bit; AdamW: m, v bit cu bit, w ≤ 71,2 % din margine (±2 ulp: ≤ 65,2 %); 8 greșeli plantate | PASS (SIMULARE) |
| T164 pasul de aur mic cu norma + tăierea + optimizatorul pe placa simulată, 10 pași față de PyTorch | `sgd` 2,4e-7 (tol. 1e-6), `adamw_513` 1,1e-5 (tol. 1e-4) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **756 de teste**, build no_std | PASS |
| `gnorm` / `opt_step` pe RTX 3070 Ti | nepredate (C-160 p.6) | NOT TESTED |

Corectat pe drum: două praguri în plus puse din ochi (nu din socoteală) în testul pasului de aur au picat — chiar oracolul e la 1,05e-5
de PyTorch după 10 pași; criteriul rămas = toleranța din hub; detalii în notă. Marginile scrise ale T163/T164 nu s-au schimbat.

**Următorul pas:** C-160 punctul 5: pasul de aur mic cap-coadă pe placa simulată (toate cele 10 programe legate); la primul test nou pe
placă: C-157 punctul 2.

---

## Sesiunea 151 — 22 noiembrie 2026, ~05:11–05:50 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (cursa pe sferturi pe placă) + lista `lipita-ln-32`**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. **Test nou pe placă:** ciclul automat de la 05:06 a rulat cursa
înmulțirilor pe sferturi (`test-placa --i9 c135 --sferturi`) → are întâietate (C-157 p.2) față de C-160 p.4. (Dosarele locale vechi
aveau ramurile în urmă; am lucrat pe ramuri noi luate din `origin`; istoria de pe GitHub neatinsă.)

**Ce s-a făcut:** (1) comparația în `docs/C-157_P2_COMPARATII.md`: cursa trece pe placă — 5 feluri pe sferturi (fc +538 ‰, proj +648,
qkv +539, logit +527, out +510), 16/16 simboluri identice, placa 2 419 → 1 516 µs pe simbol (MĂSURAT); diferit de estimare: proj a câștigat
cel mai mult → frâna rămasă = rândurile scurte de 768 (DEDUS). (2) Lista aleasă: **`TokenList::FusedLn32` (`lipita-ln-32`)** = LayerNorm
nou + toate înmulțirile pe sferturi; adăugări: `kronos_diag::TokenList::FusedLn32`, `kronos_layer::PROGRAMS_FUSED_LN32`,
`kronos_model::token_launches_fused_ln32` (nimic redenumit; OS-ul compilează neschimbat — potrivirile lui pe `TokenList` au ramura `_`).
Estimare: placa ~1 070 µs, **~510 simb/s** cu driverul de azi, ~550 cu argmax fără copie (DEDUS). (3) Nota pentru OS:
`integration/cyber-universe/C-157_P2g_sferturi.md` (nimic nou pentru placă).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația cursei pe sferturi (ciclul 05:06) | estimat față de ieșit, ce tai mai departe | gata (MĂSURAT + DEDUS) |
| T162 `lipita-ln-32` | oracolul trece pe 16 poziții (2 moduri), simbolurile = `lipita-ln` și `lipita-32`, abateri < 1e-4, lista = ambele schimbări și nimic altceva, lățimea 768 | PASS (SIMULARE) |
| T148 cu lista nouă | constantele OS-ului (#513, #651) ajung și pentru `lipita-ln-32` | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **741 de teste**, build no_std | PASS |
| `lipita-ln-32` pe RTX 3070 Ti | predată (proba în notă), nerulată | NOT TESTED |

**Următorul pas:** C-160 punctul 4: norma + tăierea gradientului, apoi AdamW; la primul test nou pe placă: C-157 punctul 2.

---

## Sesiunea 150 — 22 noiembrie 2026, ~04:11–04:30 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4, programul 8 (încorporările: `emb_fwd` + `emb_back`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-340 (comparat în sesiunea 149) →
C-160 punctul 4 mai departe. (Dosarul local vechi avea ramura în urmă; am trecut-o pe `origin/g0-g2-fundatie`; istoria de pe GitHub neatinsă.)

**Ce s-a făcut:** încorporările pasului de antrenare, în două programe fără nicio unitate aproximativă: `emb_fwd` (x = emb[simbol] +
poz[i], rândul b·T + i luat din grilă — fără împărțire; 42 de instrucțiuni, SHA-256 `247e0e42…1cd5bebb`) și `emb_back` (gradientul
celor două tabele, fără `atomic`: driverul grupează rândurile lui dx în segmente pe procesor, un fir pe (segment, coloană), lanț de
adunări în ordine fixă; `emb_token` se adună peste dW-ul capului legat, `emb_pozitie` se scrie; 80 de instrucțiuni, SHA-256
`fca7b007…a12af0be`). Mesa NAK 25.0.7 reconstruit în cloud (`attn_fwd` identic). **Am scos o împărțire:** prima variantă lua
poziția ca r mod T, pe care NAK o face cu `mufu.rcp`; pașii NAK refăcuți pe procesor dau rest greșit dacă RCP-ul plăcii greșește
cu 2 unități (r = 6, T = 2) → poziția vine acum din z-ul grilei. Adăugări (nimic redenumit, OS-ul compilează neschimbat):
`nvidia_ga104::{emb_fwd, emb_back}`, `gpu_compute::layer::{emb_fwd_gpu, EmbSegments, emb_back_seg_gpu, emb_back_gpu}`,
`gpu_compute::train::{embed_rows, embed_back_rows, embed_grad_inputs}` (liniile din `loss_and_grad` mutate în funcții; T151
trece neschimbat), `gpu_sim::cmdproc::{emb_fwd_on_cpu, emb_back_on_cpu}`. Nota: `docs/C-160_P4_EMB.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Compilarea NAK | Mesa reconstruit în cloud; `attn_fwd` identic; `emb_fwd`, `emb_back` noi | PASS (compilat, nerulat) |
| T161 „înainte” | bit cu bit egal cu oracolul pe tabelele + lotul pasului de aur mic și pe 8 forme | PASS (SIMULARE) |
| T161 „înapoi” față de oracolul f64 | 8 forme: ≤ 48,8 % din marginea scrisă | PASS (SIMULARE) |
| T161 pasul de aur mic față de PyTorch | gradientul `emb_token` / `emb_pozitie` la pasul 1: max \|Δ\| 1,5e-8 (tol. 1e-6) | PASS (SIMULARE) |
| T161 biți, segmente, grilă scurtă, două programe, refuzuri, 8 greșeli plantate | toate | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **738 de teste**, build no_std | PASS |
| `emb_fwd` / `emb_back` pe RTX 3070 Ti | nepredate (C-160 p.6) | NOT TESTED |

**Următorul pas:** C-160 punctul 4: norma + tăierea gradientului, apoi AdamW; după ele punctul 5 (pasul de aur mic cap-coadă pe placa
simulată); la primul test nou pe placă: C-157 punctul 2.

---

## Sesiunea 149 — 22 noiembrie 2026, ~03:10–03:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-340) + C-160 punctul 4, programul 6, jumătatea „înainte” (`attn_fwd`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: **os-340** (argmax pe placă, 18/18) → întâi comparația
(C-157 p.2), apoi C-160 punctul 4. (Dosarul local vechi avea ramura în urmă; am lucrat într-o clonă proaspătă; istoria de pe GitHub neatinsă.)

**Ce s-a făcut:** (1) comparația os-340 în `docs/C-157_P2_COMPARATII.md` + nota pentru OS `integration/cyber-universe/C-157_P2f_os-340_argmax.md`
(commit `dc4edf0`): lansarea argmax 15,04 µs (marginea de sus a estimării 5–15); media 347 → 339 simb/s vine din **măsurarea probei** (a doua
citire a arenei de 64 KiB + verificarea, +73 µs în rândul „argmax”), nu din program; argmax fără copie: estimat ~360 simb/s. Nimic nou pentru placă.
(2) atenția cauzală înainte pe toate cele T poziții, care **scrie P** pentru `attn_back`: `tools/nak/attn_fwd.comp` → Mesa NAK 25.0.7, 3 536
octeți, 221 de instrucțiuni, 25 de registre, un `mufu.exp2` + un `mufu.rcp`, SHA-256 `fe97ab49…dbaa5596`. Adăugări (nimic redenumit, OS-ul
compilează neschimbat): modulul `nvidia_ga104::attn_fwd` (`ATTN_FWD`, `ATTN_FWD_SHA256`, `REGISTERS`, `BLOCK`, `CBUF_BYTES`, `Args::{cbuf, grid}`),
`gpu_compute::layer::{ATTN_FWD_LOG2E, attn_fwd_row_gpu, attn_fwd_gpu}`, `gpu_sim::cmdproc::attn_fwd_on_cpu`. Nota: `docs/C-160_P4_ATTN_FWD.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Comparația os-340 | estimat față de ieșit, cauza celor +73 µs (din codul OS, doar citit) | PASS (DEDUS) |
| Compilarea NAK | Mesa reconstruit în cloud; `attn_back` identic; `attn_fwd` nou | PASS (compilat, nerulat) |
| T160 față de oracolul f64 | 8 forme: P ≤ 13,6 %, att ≤ 6,5 % din marginea scrisă (2⁻²² loc pentru fiecare MUFU) | PASS (SIMULARE) |
| T160 lanțul înainte → `attn_back`, două programe pe un procesor, masca, grila scurtă, refuzuri, 8 greșeli plantate | toate | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **731 de teste**, build no_std | PASS |
| `attn_fwd` pe RTX 3070 Ti | nepredat (C-160 p.6) | NOT TESTED |

**Următorul pas:** C-160 punctul 4: încorporările (înainte / adunarea înapoi), norma + tăierea, AdamW; la primul test nou pe placă: C-157 punctul 2.

---

## Sesiunea 148 — 22 noiembrie 2026, ~02:10–02:45 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4, programul 6, jumătatea „înapoi” (`attn_back`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă de rezolvat de noi (os-336 a trecut, e treaba OS-ului) →
C-160 punctul 4 mai departe. (Dosarul local vechi avea ramura în urmă; am trecut-o pe `origin/g0-g2-fundatie`; istoria de pe GitHub neatinsă.)

**Ce s-a făcut:** atenția cauzală înapoi, pe toate capetele și textele lotului, în două lansări ale aceluiași binar: modul 0 scrie rândurile lui
dS (dP, „dot”-ul rândului, P·(dP − dot)·1/√d, 0 deasupra diagonalei), modul 1 scrie dQ | dK | dV în dqkv (așezarea lui qkv). Masca = marginile
buclelor (P deasupra diagonalei nu se citește). Fără `atomic`, memorie partajată, barieră sau MUFU → modelul e codul, bit cu bit.
`tools/nak/attn_back.comp` → Mesa NAK 25.0.7, 5 104 octeți, 319 instrucțiuni, 25 de registre, SHA-256 `70920747…0079f54`. Adăugări (nimic
redenumit, OS-ul compilează neschimbat): modulul `nvidia_ga104::attn_back` (`ATTN_BACK`, `ATTN_BACK_SHA256`, `REGISTERS`, `BLOCK`, `CBUF_BYTES`,
`Mode`, `Args::{cbuf, grid, scale_for}`), `gpu_compute::layer::{AttnShape, attn_back_row_gpu, attn_back_col_gpu, attn_back_gpu}`,
`gpu_compute::train::{attention_rows, attention_back_rows}`, `gpu_sim::cmdproc::attn_back_on_cpu`. Nota: `docs/C-160_P4_ATTN_BACK.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Compilarea NAK | Mesa reconstruit în cloud; `gelu_tr` identic; `attn_back` nou | PASS (compilat, nerulat) |
| T159 față de oracolul f64 (aceleași intrări) | 7 forme (modelul mic, T 70, d 40, d 1, H 1, softmax ascuțit, gradienți 1e-4): dS ≤ 19,4 %, dqkv ≤ 65,8 % din marginea scrisă; max \|Δ\| 6,0e-7 pe forma modelului mic | PASS (SIMULARE) |
| T159 față de P-ul în f64 al pasului (exact `loss_and_grad`) | ≤ 2⁻¹⁶ relativ pe dQ, dK, dV | PASS (SIMULARE) |
| T159 masca (NaN deasupra diagonalei), biți, lansare = model, grilă scurtă, refuzuri, 10 greșeli plantate | toate | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **725 de teste**, build no_std | PASS |
| `attn_back` pe RTX 3070 Ti | nepredat (C-160 p.6) | NOT TESTED |

**Următorul pas:** C-160 punctul 4, atenția înainte pe T poziții (scrie P), apoi încorporările, norma + tăierea, AdamW; la primul test nou pe placă:
C-157 punctul 2.

---

## Sesiunea 147 — 22 noiembrie 2026, ~01:10–02:00 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4, programul 5 (`gelu_tr`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-335 (os-336 / os-339 sunt doar GATA DE TEST) →
C-160 punctul 4 mai departe. (Dosarul local vechi avea ramura în urmă; am lucrat într-o clonă proaspătă; istoria neatinsă.)

**Ce s-a făcut:** programul 5 al antrenării, GELU înainte (modul 0, u·Φ(u)) și înapoi (modul 1, g·(Φ + u·φ)) într-un singur binar:
`tools/nak/gelu_tr.comp` → Mesa NAK 25.0.7, 912 octeți, 57 de instrucțiuni, 19 registre, fără memorie partajată, un `MUFU.RCP` + un
`MUFU.EX2` pe element, SHA-256 `52dd5f9a…4ae54f1`. Adăugări (nimic redenumit, OS-ul compilează neschimbat): modulul `nvidia_ga104::gelu_tr`
(`GELU_TR`, `GELU_TR_SHA256`, `REGISTERS`, `BLOCK`, `CBUF_BYTES`, `Mode`, `Args::{cbuf, grid}`), `gpu_compute::layer::gelu_tr_gpu`,
`gpu_compute::train::{gelu_rows, gelu_back_rows}`, `gpu_sim::cmdproc::gelu_tr_on_cpu`. Reparat: `train::erf64(0)` se învârtea la nesfârșit
(acum întoarce ±0; numerele pasului de aur neschimbate). Nota: `docs/C-160_P4_GELU.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Compilarea NAK | Mesa reconstruit în cloud; `ln_fwd` identic; `gelu_tr` nou | PASS (compilat, nerulat) |
| T158 înainte / înapoi față de oracolul f64 | u ∈ [−12, 12], valori speciale, valori ca ieșirea `fc`: ≤ 81 % din marginea scrisă; max \|Δ\| 4,8e-7 / 1,8e-7; modelul încape și fără locul plăcii | PASS (SIMULARE) |
| T158 lanțul înainte → înapoi, biți, grila scurtă, refuzuri, 7 greșeli plantate | toate | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **718 teste**, build no_std | PASS |
| `gelu_tr` pe RTX 3070 Ti | nepredat (C-160 p.6: întâi un program „înapoi”) | NOT TESTED |

**Următorul pas:** C-160 punctul 4, atenția înapoi (apoi încorporările, norma + tăierea, AdamW); la primul test nou pe placă: C-157 punctul 2.

---

## Sesiunea 146 — 22 noiembrie 2026, ~00:10–00:27 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4, programul 3 (`ln_fwd`)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-335 (doar rapoartele automate ale ciclului) →
C-160 punctul 4 mai departe. (Dosarul local vechi avea ramura în urmă; am lucrat într-o clonă proaspătă; istoria neatinsă.)

**Ce s-a făcut:** programul 3 al antrenării, LayerNorm înainte pe multe rânduri, orice lățime, care **scrie μ și r** pentru programele
„înapoi”: `tools/nak/ln_fwd.comp` → Mesa NAK 25.0.7, 3 456 octeți, 19 registre, 32 B partajați, o barieră, un `MUFU.RSQ` pe rând, SHA-256
`895fc798…e9f2204`. Adăugări (nimic redenumit, OS-ul compilează neschimbat): modulul `nvidia_ga104::ln_fwd` (`LN_FWD`, `LN_FWD_SHA256`,
`REGISTERS`, `BLOCK`, `SHARED`, `CBUF_BYTES`, `Args::{cbuf, grid, inv_c}`), `gpu_compute::layer::ln_fwd_gpu256`,
`gpu_compute::train::layernorm_rows`, `gpu_sim::cmdproc::{ln_fwd_on_cpu, LN_FWD_NEEDS}`. Nota: `docs/C-160_P4_LN_FWD.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Compilarea NAK | Mesa reconstruit în cloud; `add64`, `ln_back` identice; `ln_fwd` nou | PASS (compilat, nerulat) |
| T157 y, μ, r față de oracolul f64 | C = 1…3 072, media 100, varianța ≈ ε, γ/β reale ale modelului mic: ≤ 17 % din marginea scrisă | PASS (SIMULARE) |
| T157 lanțul `ln_fwd` → `ln_back` | dx față de `layernorm_back_rows`: ≤ 4,1e-7 relativ (toleranța 2⁻¹⁶) | PASS (SIMULARE) |
| T157 refuzuri, grila scurtă, 5 greșeli plantate | toate prinse | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **710 teste**, build no_std | PASS |
| `ln_fwd` pe RTX 3070 Ti (exactitatea `MUFU.RSQ`, viteza) | nepredat (C-160 p.6: întâi un program „înapoi”) | NOT TESTED |

**Următorul pas:** C-160 punctul 4, programul 5 (GELU înainte / înapoi), apoi atenția înapoi; la primul test nou pe placă: C-157 punctul 2.

---

## Sesiunea 145 — 21 noiembrie 2026, ~23:10–23:55 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2: comparația după os-335 (P8)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. os-335 (P8 pe placa reală) a TRECUT, cu „niciun model de rotunjire potrivit” →
C-157 punctul 2 are întâietate. (Dosarele locale vechi aveau ramurile în urmă; am lucrat în clone proaspete; istoria neatinsă.)

**Ce s-a făcut:** din cele 12 cifre scrise de placă (exacte + ‰ pe 6 seturi; jurnalul nu are ieșirea însăși) am căutat pe procesor un model
de sumator „ca în hardware”. Unul singur, din câteva sute încercate, le reproduce pe toate: `gpu_compute::mma::GA104_OS335` — acumulatorul +
8 produse pe pas, alinierea la cel mai mare exponent nominal (exp(a)+exp(b)), 24 + 1 biți, tăiere spre zero, rezultatul tăiat spre zero la
f32. Adăugări (nimic redenumit): `mma::{HwAdder, GA104_OS335, mma16_hw}`, `mma16_probe::{OS335_EXACT, OS335_PERMILLE, d_fnv,
ga104_fit_bytes, fit_rows, journal_fit, parse_mma16_fit}`. Nota pentru OS: `integration/cyber-universe/C-157_P2e_os-335_P8.md` (un rând
opțional în proba P8 → confirmarea bit cu bit la următoarea rulare; nimic nou pentru placă).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| P8 pe RTX 3070 Ti (os-335, OS) | 6/6 în toleranță, identitate 256/256, max 148 ‰ | PASS (placa reală, rulat de OS) |
| T156 modelul față de cifrele plăcii | `GA104_OS335` = toate 12 cifrele; cele 10 modele vechi și 19 vecini nu | PASS (procesor; amprentă, nu bit cu bit) |
| Modelul în toleranță + refuzuri | 20 de intrări aleatoare; bloc / biți / inf refuzate | PASS |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97), **702 teste**, build no_std | PASS |
| Modelul bit cu bit pe placă | așteaptă rândul `kt mma16 set: model ga104` în proba P8 | NOT TESTED |

**Următorul pas:** C-160 punctul 4, programul 3 (LayerNorm înainte cu μ și r) sau 5 (GELU); opțional: modelul `GA104_OS335` în `gpu-sim`
pentru programele cu circuitele speciale (după confirmarea bit cu bit).

---

## Sesiunea 144 — 21 noiembrie 2026, ~22:10–22:35 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4 (programele 4 și 2: LayerNorm înapoi + sumele pe coloane)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-332 (os-335 e doar GATA DE TEST) → C-160 punctul 4.
(Dosarele locale vechi aveau ramurile în urmă; am lucrat pe ramuri locale noi, `s144`, din cele de pe GitHub; istoria neatinsă.)
Mesa NAK 25.0.7 reconstruit în cloud (~13 min); `xent` a ieșit identic (`44cc3536…`).

**Ce s-a făcut:** „înapoi” prin LayerNorm, despărțit în două programe de placă fără `atomic` (aceiași biți la fiecare rulare):
`ln_back` (dx, un bloc de 256 de fire pe rând; SHA-256 `369afd8d…85cd7063`, 2 736 octeți) și `colsum` (un fir pe coloană: suma deplasării =
programul 2, sau dγ + dβ; SHA-256 `7a0fa2bd…a47fb10`, 1 136 octeți). Fără MUFU: modelul pe procesor urmează codul NAK operație cu operație
(NAK a lipit `dy·γ − m1` într-un `ffma` — modelul corectat după listare). Module `nvidia_ga104::ln_back`, `nvidia_ga104::colsum`; modele
`gpu_sim::cmdproc::ln_back_on_cpu` / `colsum_on_cpu`, `gpu_compute::layer::ln_back_gpu256` / `colsum_gpu`; adăugări în `train` (nimic
redenumit): `layernorm_stats`, `layernorm_back_rows` (oracolul = exact calculul din `loss_and_grad`). Nota: `docs/C-160_P4_LN_BACK.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T154 `ln_back` față de oracolul f64 | C = 1…2 048 (768 = #513), media 100, γ-urile reale ale modelului mic după 10 pași: totul în marginea scrisă (≤ 21 %); Σ dx ≈ 0; aceiași biți la două rulări | PASS (SIMULARE) |
| T155 `colsum` față de oracolul f64 | 1…2 048 rânduri, C = 1…768: dγ, dβ în marginea scrisă (≤ 50 %); suma deplasării = dβ bit cu bit; grila scurtă vizibilă | PASS (SIMULARE) |
| Refuzuri + greșeli plantate | bloc, memorie partajată, barieră; modelul altui program, μ/r ale altui rând, fără x̂·m2, fără r, dβ în loc de dγ, un rând lipsă | PASS |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.97 local), **697 de teste**, build no_std | PASS |
| Pe RTX 3070 Ti | nimic nou trimis; `ln_back` / `colsum` nepredate (punctul 6) | NOT TESTED |

**Următorul pas:** C-160 punctul 4, programul 3 (LayerNorm înainte pe multe rânduri, care scrie μ și r) sau 5 (GELU înainte / înapoi) —
sau C-157 p.2 dacă apare un test nou pe placă (os-335: P8).

---

## Sesiunea 143 — 21 noiembrie 2026, ~21:10–21:35 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 4 (programul 7: eroarea + gradientul ei)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-332 → C-160 punctul 4.
(Dosarul local vechi avea ramura în urmă; am adus-o la `origin/g0-g2-fundatie`, istoria de pe GitHub neatinsă.)

**Ce s-a făcut:** programul de placă `xent` — pe fiecare rând de V logit-uri: eroarea `ln Σ e^(z−m) + m − z[țintă]` și gradientul
`(softmax − unu-la-țintă)/N`, un bloc de 256 de fire pe rând. Compilat cu Mesa NAK 25.0.7 (reconstruit în cloud; `mm_train` a ieșit identic):
SHA-256 `44cc3536…f420e339d`, 3 680 octeți, 19 registre. Modulul `nvidia_ga104::xent` (argumentele, grila), modelul
`gpu_sim::cmdproc::xent_on_cpu` / `gpu_compute::layer::xent_gpu256`. Adăugări în `train` (nimic redenumit): `softmax_xent` (oracolul, scos
din `loss_and_grad`, același calcul) și `logits`. Nota: `docs/C-160_P4_XENT.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T153 față de oracolul f64 | V = 1…16 384, răspândiri până la 200, logit-urile reale ale modelului mic: totul în marginea scrisă (gradient ≤ 75 %, doar un element FTZ; eroarea ≤ 13 %); media 44,193805307 față de `loss_and_grad` 44,193805695 | PASS (SIMULARE) |
| Marginea | scrisă înainte; la prima rulare uitase FTZ (sub 2⁻¹²⁶ placa dă 0) — termenul adăugat, nimic altceva lărgit | notat |
| T153 refuzuri + greșeli plantate | bloc greșit, fără memorie partajată / barieră; ținta greșită = NaN; modelul altui program, gradientul fără unu-la-țintă | PASS |
| T151 (pasul de aur mic) după scoaterea `softmax_xent` | neschimbat | PASS (procesor) |
| `tools/check.sh` | format, clippy `-D warnings` (Rust 1.100, ca CI), **687 de teste**, build no_std; CI verde pe `69d8284` | PASS |
| Pe RTX 3070 Ti | nimic nou trimis; `xent` nu e predat (punctul 6); erorile reale ale MUFU nu se știu | NOT TESTED |

**Următorul pas:** C-160 punctul 4, următorul program din studiu — „înapoi” prin LayerNorm (sau suma pe coloane pentru gradientul
deplasării) — sau C-157 p.2 dacă apare un test nou pe placă.

---

## Sesiunea 142 — 21 noiembrie 2026, ~20:11–20:45 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-332) + C-160 punctul 4 (programul 1: înmulțirea)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: **os-332** (încălzirea poziției 0) → C-157 p.2 întâi.
(Dosarele locale vechi aveau ramurile divergente; am lucrat pe ramuri locale noi, `s142`, din cele de pe GitHub; istoria neatinsă.)

**C-157 p.2 (os-332):** 0 poziții lente (cum estimasem), media cu driverul **351,39 simb/s** față de ~348 estimat (+1 %); încălzirea
12 687 cuvinte față de 12 328 socotite (+3 %, mărunt). Driverul 818 µs neschimbat (dieta 2 nu e încă în OS). `docs/C-157_P2_COMPARATII.md`.

**C-160 p.4, programul 1:** `mm_train` — C = op(A)·op(B) (+ deplasare) în f32, un singur program pentru cele trei înmulțiri ale unui strat
`Linear` (înainte, dX, dW). Compilat cu Mesa NAK (SHA-256 `69d54ef2…3fa350`, 4 128 octeți, 19 registre), modulul `nvidia_ga104::mm_train`
(argumentele, grila, QMD), oracolul bit cu bit `reference::matmul_t_fma_ftz`, modelul `gpu_sim::cmdproc::mm_train_on_cpu`.
`train::linear` / `linear_back` devin publice (adăugare). Nota: `docs/C-160_P4_MATMUL.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| os-332 comparat | estimarea încălzirii față de `ciclu-auto-20261121-1916.txt` | PASS (comparație) |
| T152 bit cu bit | 4 forme × 6 combinații de opțiuni, plăci parțiale, −0,0 | PASS (SIMULARE) |
| T152 față de oracolul de antrenare | greutățile `in_proj` reale (modelul mic): Y 9,5e-7, dX 1,9e-8, dW 1,2e-7, sub marginea scrisă (≤ 4,6 % din ea) | PASS (SIMULARE) |
| T152 refuzuri + greșeli plantate | opțiuni necunoscute, fără memorie partajată; model fără opțiuni, dW fără `TA` | PASS |
| `tools/check.sh` | format, clippy `-D warnings`, **681 de teste**, build no_std; CI: întâi roșu pe `2f4f895` (clippy 1.100 din CI cere `as_chunks` în testul nou), reparat în commit-ul următor | PASS |
| Pe RTX 3070 Ti | nimic nou trimis; `mm_train` nu e predat încă (punctul 6) | NOT TESTED |

**Următorul pas:** C-160 punctul 4, programul 7 din studiu — eroarea (softmax + entropia încrucișată) cu gradientul ei, în SIMULARE față de
`train::loss_and_grad` — sau C-157 p.2 dacă apare un test nou pe placă.

---

## Sesiunea 141 — 21 noiembrie 2026, ~19:11–19:29 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 3 (oracolul pasului de antrenare)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun rezultat nou pe placă (os-332 e doar pornit) → C-160 punctul 3.
(Dosarele locale vechi aveau ramurile divergente; am redenumit ramurile locale în `vechi-local-*` și am lucrat pe ramura de pe GitHub.)

**Ce s-a făcut:** `gpu_compute::train` — pasul întreg de antrenare al lui Kronos pe procesor: înainte, eroarea, înapoi prin toți
tensorii (cu capul legat), tăierea, SGD și AdamW ca PyTorch 2.14. Comparat cu pasul de aur mic al lui Kronos (date copiate în
`crates/gpu-compute/tests/date/pas_de_aur_mic/`, SHA-256 verificate 198/198): **ambele rețete în toleranță, cu marjă mare** — SGD:
gradientul ≤ 3,6e-7, greutățile după 10 pași ≤ 2,4e-7 (tol. 1e-6); AdamW: greutățile ≤ 1,05e-5 (tol. 1e-4). Nota: `docs/C-160_P3_ORACOL.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T151a | `sgd`: 10 erori, gradientul pasului 1, greutățile după 1 și 10, față de PyTorch | PASS (procesor) |
| T151b | `adamw_513`: la fel, cu tăierea la 1,0 | PASS (procesor) |
| T151c | greșeli plantate (gradient +0,2 %, rețeta greșită, ținte mutate) prinse | PASS |
| Unitare | diferențe finite pe un model minuscul; erf/exp/sqrt F64; forma MIC și #513; intrări greșite = eroare | PASS |
| `tools/check.sh` | format, clippy `-D warnings`, **674 de teste**, build no_std; CI verde pe `82008ff` (o reparație pentru clippy 1.100 în testul nou) | PASS |
| Pe RTX 3070 Ti | nimic nou trimis; oracolul nu rulează pe placă | NOT TESTED |

**Următorul pas:** C-160 punctul 4 — primul program de placă al antrenării (înmulțirea matrice × matrice și cu transpusa, F32) în
SIMULARE, comparat cu `train::linear` / `linear_back` — sau C-157 p.2 dacă apare un test nou pe placă (os-332 încălzirea, P8).

---

## Sesiunea 140 — 21 noiembrie 2026, ~18:11–18:25 (ora României), în cloud, FĂRĂ placă — **C-157 p.2 (os-331) + C-160 punctul 2**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: **os-331** (17:26, LayerNorm nou) → C-157 p.2 întâi.
(Dosarul local vechi al repo-ului avea ramura divergentă; am lucrat pe o clonă nouă a `g0-g2-fundatie`, istoria de pe GitHub neatinsă.)

**C-157 p.2 (os-331):** LayerNorm nou ~4 µs pe lansare, placa −445 µs pe simbol, **exact cât estimasem** (DEDUS → MĂSURAT); 348,47 simb/s e
a doua rulare (încălzită). Răspuns la „logit-uri identice cu os-322? NU”: normal (sumele pe 256 de fire, altă ordine), abaterea 1,74e-5.
Înmulțirile = 74 % din placă → cursa pe sferturi e următorul câștig. `docs/C-157_P2_COMPARATII.md`, nota `integration/cyber-universe/C-157_P2d_os-331.md`.

**C-160 p.2 (studiul motorului):** `docs/C-160_MOTOR_STUDIU.md` — pasul întreg în ordine (înainte cu ce se păstrează, eroarea, înapoi,
tăierea, AdamW), cele 10 programe de placă necesare și ordinea lor, memoria (`tools/buget-antrenare/buget.py`): starea fixă #513 1,46 GiB,
#651 2,73 GiB; pașii de aur încap ușor în F32; #513 12 × 512 cere atenția cu P recalculat; #651 4–11 texte de 512 după variantă;
pe NAK doar f16 (nu bf16) → scalarea erorii; întâi totul F32.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| os-331 comparat | estimarea LayerNorm față de jurnal (`gpu-jurnal-030.txt`, ceasul soneriilor) | PASS (comparație) |
| Studiul C-160 p.2 | document + socoteala memoriei (DEDUS, nimic măsurat) | GATA |
| `tools/check.sh` | format, clippy `-D warnings`, 667 de teste, build no_std (cod Rust neschimbat) | PASS |
| Pe RTX 3070 Ti | nimic nou trimis | NOT TESTED |

**Următorul pas:** C-160 punctul 3 — oracolul Rust al pasului întreg (întâi `sgd` pe pasul de aur mic: eroarea pe 10 pași, gradientul
pasului 1, greutățile după 1 și 10), sau C-157 p.2 dacă apare un test nou (P8 / încălzirea os-332).

---

## Sesiunea 139 — 21 noiembrie 2026, ~17:11–17:20 (ora României), în cloud, FĂRĂ placă — **C-160 punctul 1 (P8 predat)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă după os-329 (comparat în sesiunea 138) →
C-160 (comanda nouă, 16:35: motorul de antrenare + P8 aprobat de Adrian), punctul 1.

**Ce s-a făcut:** proba P8 gata de legat — programul `mma16_f16` (Mesa NAK 26.3.1, SHA-256 `f8c0db68…a1ef9`) trimis de 6 ori cu 6 seturi
fixe (`identitate`, `uniform-1..3`, `scari-1..2`), pagina de RAM a fiecărui set (A, B, C, D umplut cu NaN), judecata cu toleranța scrisă
în C-147 punctul 5 (neschimbată) + **comparația bit cu bit cu 10 modele de adunare** (câte 1/2/4/8/16 termeni × rotunjire/tăiere): seturile
deosebesc orice două modele, deci pe placă aflăm cum adună GA104. Rândurile `kt mma16 …` și cititorul lor. Doar adăugări:
`gpu_compute::mma::{Rounding, AddModel, ADD_MODELS, mma16_blocked, matching_models, worst_permille}`, modulul `nvidia_ga104::mma16_probe`.
Nota: `integration/cyber-universe/C-160_P8_primul-calcul-tensor.md`; cod: `82178f7`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T150a | cele 6 seturi prin procesorul de comenzi simulat: 6/6 în toleranță, 650/1 536 exacte, 107 ‰, masca = `bloc8-taiere` (ipoteza modelului) | PASS (SIMULARE) |
| T150b | orice două din cele 10 modele diferă pe cel puțin un set; toate 10 rămân în toleranță | PASS (aritmetică) |
| T150c–d | rândurile `kt` citite înapoi; D nescris = invalid, B transpus / D al altui set / set lipsă = nu trece | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **667 de teste**, build no_std; CI verde pe `3199fa2` (o reparație pentru clippy 1.100) | PASS |
| Pe RTX 3070 Ti | `hmma` niciodată rulat de noi; îl leagă OS-ul (C-161 punctul 2) | NOT TESTED |

**Următorul pas:** C-160 punctul 2 (studiul motorului: calculele înainte/înapoi ale lui Kronos, bugetul de memorie, `docs/C-160_MOTOR_STUDIU.md`)
— sau C-157 punctul 2, dacă apare un test nou pe placă (inclusiv P8).

---
## Sesiunea 138 — 21 noiembrie 2026, ~16:10–16:45 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2 (os-329)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Test nou pe placă: **os-329** (15:56, `rezultate/2026-11-21-workstation-os329-pozitii/`)
→ punctul 2 are întâietate.

**Ce a ieșit față de estimare:** 262,04 simb/s în medie (estimat ~280), mediana 299,6; scrierea pe stick a dispărut, identic bit cu bit.
**Diferit:** poziția 0 a rămas lentă (driver 9 863 µs). Din jurnal: fereastra sloturilor 7,43 ms + pushbuffer 0,69 ms numai la poziția 0.
Cauza (DEDUS, aritmetica T149): umbra lansărilor pornește goală și scara a folosit lista simplă → primul simbol lipit scrie 11 264 + 1 064
de cuvinte; 0,66 µs/cuvânt explică ambele ferestre și poziția 0 rece din os-324 (16,6 față de ~16,9 ms). **Remediu propus OS-ului:**
încălzirea (poziția 0 trimisă o dată înainte de ceas, pe fiecare listă) → ~297 simb/s estimat (DEDUS). Comparația în
`docs/C-157_P2_COMPARATII.md`; nota: `integration/cyber-universe/C-157_P2c_pozitia-0.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T149 | poziția 0 rece / după încălzire / poziția 1 = 130 (= placa); costul pe cuvânt verificat pe două rulări de placă | PASS (aritmetică) |
| `tools/check.sh` | format, clippy `-D warnings`, **656 de teste**, build no_std | PASS |
| Pe RTX 3070 Ti | nimic nou; încălzirea o face OS-ul, cu lansări deja trecute pe placă | NOT TESTED |

**Următorul pas:** C-157 punctul 5 (C-151 punctul 2: tabloul înainte/după viteza maximă și la N secunde, pragul de temperatură) — sau
punctul 2, dacă apare un test nou pe placă.

---
## Sesiunea 137 — 21 noiembrie 2026, ~15:11–15:30 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 4 (#651 pe placă)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă în `rezultate/` de la os-328 → punctul 4.

**Găsirea:** OS-ul (`run_model`) își face limitele cu `ModelLimits::of`, care numără mereu lista **simplă**: la #651 = 388 de lansări
→ pasul `0x185` > `STRIDE 0x100` și zona de comenzi 37 312 B > 32 KiB → **#651 ar fi refuzat înainte de urcare chiar și cu lista
lipită singură**, care încape în tot (172 de lansări, 8 288 B). Am adăugat `ModelLimits::of_lists` / `k651_lists` (limitele listelor
care rulează de fapt) și `VramBudget::with_programs`; nota pentru OS propune schimbarea de un rând. Bugetul VRAM #651: **270,3 MiB**
(greutăți 197,2 + cache-uri 72), 25 de bucăți de urcare; RAM-ul nucleului ~470–550 MiB (DEDUS; `HEAP_MAX` 1 GiB). Estimare (DEDUS):
~5,1–5,6 ms pe simbol (~180–195 simb/s). Detalii: `docs/C-157_P4_K651.md`; nota: `integration/cyber-universe/C-157_P4_k651-limite.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T148a | formele lui #651 = fișierul: 206 665 728 B de tensori, 98 Q8_0 + 194 F32 = 292, antetul ~232 KB | PASS |
| T148b | lista simplă refuzată de constantele OS (pas + zonă), listele lipite (± argmax) încap; #513 neschimbat | PASS (SIMULARE) |
| T148c | bugetul VRAM 270,3 MiB, blob continuu de ~198 MiB, `with_programs` | PASS |
| T148d | model cu forma lui #651 (greutăți generate), urcat prin arenă în 25 de bucăți, zona 32 KiB, pasul `0x100`, lista lipită, 4 poziții: oracolul trece (3,7e-6) | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **655 de teste**, build no_std; CI GitHub pe `839704f` (rularea 44908515052) verde | PASS |
| Pe RTX 3070 Ti | nimic; nimic nou pentru placă | NOT TESTED |

**Următorul pas:** C-157 punctul 5 (C-151 punctul 2: citirea tabloului înainte/după viteza maximă și la N secunde, pragul de
temperatură) — sau punctul 2, dacă apare un test nou pe placă.

---
## Sesiunea 136 — 21 noiembrie 2026, ~14:11–14:25 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 3 (dieta, partea a doua)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă în `rezultate/` de la os-328 (comparat în
sesiunea 135) → punctul 3 al cozii.

**Unde se duc cei 759 µs ai driverului (os-328):** ~166 µs citirea celor 89 de înregistrări prin fereastra VRAM (356 de citiri), ~50 µs
așteptarea cu o citire la 100 µs, ~100–150 µs amprenta FNV-1a a logit-urilor în ceasul simbolului, 85 µs argmax pe numere într-un nucleu
OS **soft-float**, restul lansările/umbrele/ferestrele (`docs/C-157_P3_DIETA_DOI.md`; MĂSURAT din jurnal + DEDUS din codul OS + SIMULARE
pe gazdă cu `examples/dieta_doi.rs`).

**Dieta 2 (nimic nou pentru placă):** (A) două înregistrări în loc de 89 pe 7 din 8 poziții (`RecordPlan`, `ends_span`), (B) așteptarea
planificată (`WaitPlan`, `poll_planned`), (C) amprenta după oprirea ceasului, (D) `argmax_bits` (doar întregi). Estimare (DEDUS): driverul
759 → **~330–410 µs**, simbolul #513 3 284 → ~2 880 µs (~347 simb/s). Nota pentru OS: `integration/cyber-universe/C-157_P3_dieta-doi.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T147a | text de 16 poziții (lista lipită, dieta 1): timpul din 2 înregistrări = suma duratelor = `end − start` = `busy`; erorile prinse; `argmax_bits` = `argmax` | PASS (SIMULARE) |
| T147b | #513: 356 → 8 cuvinte citite pe pozițiile fără profil | PASS |
| unitare | `argmax_bits` (4 000 de vectori), `RecordPlan`, `ends_span`, `poll_planned` (somn + citiri fine, timeout, Esc), rândurile `kt` | PASS |
| `tools/check.sh` | format, clippy `-D warnings`, **651 de teste**, build no_std; CI GitHub pe `367edf4` (rularea 44903615539) verde | PASS |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

**Următorul pas:** C-157 punctul 4 (#651 pe placă: limitele și proba în SIMULARE pentru 24 de straturi / 292 de tensori, bugetul de
memorie) — sau punctul 2, dacă apare un test nou pe placă.

---
## Sesiunea 135 — 21 noiembrie 2026, ~13:13–13:30 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2 (os-328) + C-155 punctul 4 (cursa înmulțirilor, în lista de simbol)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Testul `os-328` (P3 pe placă, 12:56) a apărut în `rezultate/` → întâi
comparația (punctul 2 al cozii, cu întâietate), apoi punctul 4 din C-155.

**Comparația os-328** (`docs/C-157_P2_COMPARATII.md`): 3 284 µs pe simbol față de ~3 600 estimat; câștigul a venit mai mult din driver
(−588 µs) decât din placă (−203). Pauza de 0,9 s din prima rulare (17,57 simb/s) = scrierea jurnalului pe stick înainte de poziția 16
(DEDUS din ora rândurilor). Înmulțirile: 60 % din placă, la ~60–75 GB/s (≈ 12 % din 608) → ținta punctului 4.

**Cursa mutată în lista de simbol:** programul nou `q8_fused32` (`tools/nak/q8_fused32.comp`) = miezul lui `q8_matvec32` (un sfert de
bloc pe fir, toate 32 de fire, x cu citiri de 128 de biți) + coada lui `q8_fused` (bias, rezidual, GELU, copia K/V). Listarea NAK: bucla
**identică** instrucțiune cu instrucțiune cu `q8_matvec32` (doar adresele din cbuf), coada **identică** cu `q8_fused` → oracolul =
`row_gpu_order_w32` + coada lui `q8_fused`. 4 384 B, 22 de registre, 128 B partajați, fără barieră, SHA-256 `f26faedd…bcb2`. Unealta
NAK reconstruită: `q8_matvec32` ieșit identic. `TokenList::Fused32` = lista lipită cu cele 4 înmulțiri pe strat pe `q8_fused32` și
logit-urile pe `q8_matvec32`, **aceleași cbuf-uri octet cu octet**; o lansare cu x nealiniat la 16 își păstrează programul.

Adăugat (doar adăugări): modulul `q8_fused32` (`Q8_FUSED32`, `Q8_FUSED32_SHA256`, `REGISTERS`, `BLOCK`, `X_ALIGN`, `SHARED`, `quarter`,
`narrow`, `count`), `kronos_layer::{Prog::Q8Fused32, Prog::Q8Matvec32, PROGRAMS_FUSED32}`, `kronos_model::token_launches_fused32`,
`kronos_diag::TokenList::Fused32`, `gpu_sim::cmdproc::{q8_fused32_on_cpu, Q8_FUSED32_NEEDS}`; `work_list` le refuză. Nota pentru OS:
`integration/cyber-universe/C-155_cursa-pe-sferturi.md` (proba: `Fused`, apoi `Fused32`, pe același text; regula: un fel trece pe
sferturi doar corect și mai rapid cu ≥ 50 ‰).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T146a | 16 poziții, `EachLaunch` și `PerLayer`, dieta pornită: oracolul trece peste tot, aceleași simboluri ca `Fused`; abaterea față de `Fused` 3,6e-7 (3 714 logit-uri diferite în ultimii biți = programul nou chiar a rulat) | PASS (SIMULARE) |
| T146b | toate înmulțirile lipite pe `q8_fused32`, logit-urile pe `q8_matvec32`, cbuf-uri și grile neschimbate; 88 de lansări la #513; QMD | PASS |
| T146c | octeții = dump-ul NAK (SHA), citiri `.b128`, fără `bar.sync` | PASS |
| T146d | x nealiniat: `narrow` nu-l dă programului nou; modelul refuză lansarea | PASS (SIMULARE) |
| T146e | program plantat greșit (ordinea veche sub numele nou → nu e bit cu bit; nimic scris → prins de oracol) | PASS (SIMULARE) |
| T146f | lățimea lui #513 (768; proj pe 3 072 de intrări): oracolul trece, aceleași simboluri | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **644 de teste**, build no_std; CI GitHub pe `9d256ca` (rularea 44899061049) verde | PASS |
| Pe RTX 3070 Ti | nimic; care program e mai rapid se vede doar pe placă | NOT TESTED |

**Următorul pas:** C-157 punctul 3 (dieta, partea a doua: driverul sub 0,5 ms) — sau punctul 2, dacă apare un test nou pe placă;
după cifrele cursei pe placă: lista mixtă (doar felurile care câștigă).

---
## Sesiunea 134 — 21 noiembrie 2026, ~12:10–12:35 (ora României), în cloud, FĂRĂ placă — **C-155 punctul 3 (argmax pe placă)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Niciun test nou pe placă în `rezultate/` de la 11:25 (punctul 2 al
cozii nu are ce compara), deci punctul 3 din C-155.

**Programul `argmax`** (`tools/nak/argmax.comp`, Mesa NAK 25.0.7 reconstruit; `layernorm256` ieșit identic): un grup de 256 de fire
alege simbolul din logit-urile din VRAM și scrie **16 octeți** în RAM (simbolul, cel mai mare logit, câte logit-uri nefinite, n) în
loc de copia de 64 KiB + alegerea pe procesor (os-324: 47 + 85 µs). Prima compilare folosea comparații de numere și NAK le-a pus
cu FTZ (numerele subnormale = 0 → alt simbol decât procesorul în cazuri-limită); am trecut pe **chei întregi din biți**: 0 `fsetp`,
ordinea exactă a procesorului. 493 de instrucțiuni, 7 888 B, 25 de registre, 96 B partajată, o barieră, SHA-256 `4d67cd34…0572`.

Adăugat (doar adăugări): `argmax::{ARGMAX, ARGMAX_SHA256, REGISTERS, BLOCK, SHARED, RESULT_BYTES, launch, ArgmaxResult}`,
`kronos_layer::{Prog::Argmax, PROGRAMS_ARGMAX}`, `kronos_gen::{TopOutput, TopRunner, Generation::{accept_top, run_top}}`,
`gpu_compute::model::{argmax_result, ARGMAX_NONE}`, `gpu_sim::cmdproc::{argmax_on_cpu, ARGMAX_NEEDS}`. `kronos_token::work_list`
refuză acum și `LayerNorm256` / `Argmax` (`token.comp` nu le are; OS-ul nu folosește `work_list` — verificat). Nota pentru OS:
`integration/cyber-universe/C-155_argmax-pe-placa.md` (proba: copia + argmax în același simbol, prag 0; apoi doar argmax).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T145a | copie + argmax în același simbol, 16 poziții, `EachLaunch` și `PerLayer`: cuvintele = oracolul, simbolul = procesorul | PASS (SIMULARE) |
| T145b | doar argmax: `run_top` = aceleași simboluri ca `run` cu copie și verificare; logit-urile nu ajung în RAM | PASS (SIMULARE) |
| T145c | algoritmul programului refăcut fir cu fir = oracolul (n 1…50 257; egalități, −0/+0, NaN, ±∞, subnormale) | PASS |
| T145d–g | octeții = dump-ul NAK, QMD; NaN → fără simbol; program plantat greșit → prins; umplutura → eroare | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **636 de teste**, build no_std; CI GitHub pe `3683ef4` (rularea 44894336572) verde | PASS |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Estimare (DEDUS): ~130 µs mai puțin pe simbol (~4,08 → ~3,95 ms); câștig mic, rostul e etapa 5 (simbolul rămâne pe placă).

**Următorul pas:** C-155 punctul 4 — cursa înmulțirilor (etapa 4: fc/proj/qkv) cu cifrele os-322 ca bază (sau punctul 2 al cozii,
dacă apare un test nou pe placă).

---
## Sesiunea 133 — 21 noiembrie 2026, ~11:15–11:24 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2b (pozițiile lente din os-324)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Testul `os-324` (dieta, 11:01) a apărut în `rezultate/`, iar centrul de
comandă a adăugat punctul 2b înaintea punctului 3: de ce media (109 simb/s) e mult sub mediană (245) și de ce 238 de cuvinte pe simbol.

**Comparația cu estimarea:** dieta a ieșit cum am scris în `docs/C-147_PUNCTUL7_ESTIMARE.md` (driverul ~1 300 → 1 347 µs; simbolul
~4,0 → 4,08 ms; ~250 → 245 simb/s; „~200 de cuvinte” → 238; logit-urile ca în os-322). Altfel decât am crezut: **media**. Din ceasurile
rândurilor din `gpu-jurnal-024.txt`: doar două poziții sunt lente — poziția 0 (~40 ms: locurile de lansare rescrise întregi pentru că
`write` din scară uită toată umbra, ~17 ms, + o scriere pe stick forțată de rândurile rămase de la scară, ~20 ms) și poziția 15 (~58 ms:
scrierea pe stick la al 16-lea simbol). 40 + 58 + 16 × 4,1 ≈ 165 ms = suma raportată. La generări lungi scrierea la 16 simboluri ar costa
~3,4 ms pe simbol în medie. Propuneri pentru OS (nimic nou pe placă) + rândul `kt` cu pozițiile lente: nota
`integration/cyber-universe/C-157_P2b_pozitii-lente.md`.

Adăugat (doar adăugări): `kronos_fast::{WriteShadow::forget_range, SLOW_FACTOR, SLOW_MAX, SlowReport, TimeSplit::{slow_report,
slow_rows, journal_slow, slow_lines}, ParsedSlow, parse_slow}`. Commit `46078f4`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T144 | cuvintele pe simbol cu dieta, forma lui #513, două poziții la rând: pushbuffer 197 + cbuf 38 + QMD 0 + inel 3 (presupus) = **238** = placa | PASS (aritmetică) |
| `slow_positions_explain_the_mean` | cele 18 poziții os-324 (DEDUS din jurnal): 2 lente (0 și 15), media 109,80 simb/s (placa: 109,11), rânduri + citire înapoi | PASS |
| `forget_range_keeps_the_rest` | uitare doar în zona scrisă (în afara ei: nimic) | PASS |
| `tools/check.sh` | format, clippy `-D warnings`, **627 de teste**, build no_std; CI GitHub pe `847329d` (rularea 44889335266) verde | PASS |
| Pe RTX 3070 Ti | nimic nou | NOT TESTED |

Estimare (DEDUS): cu cele 3 propuneri, media ≈ mediana → ~245 simb/s „cu driverul” (azi 109,11).

**Următorul pas:** C-155 punctul 3 — argmax pe placă (4 octeți citiți în loc de 64 KiB), în SIMULARE.

---
## Sesiunea 132 — 21 noiembrie 2026, ~10:10–10:40 (ora României), în cloud, FĂRĂ placă — **C-157 punctul 2 (os-323) + C-155 punctul 2 (LayerNorm nou)**

Semnul `in-lucru/cyber-gpu.md` era `liber`, l-am pus `ocupat`. Întâi testele noi pe placă (au întâietate, C-157 punctul 2), apoi LayerNorm.

**1. Comparațiile os-323** (`docs/C-157_P2_COMPARATII.md`): tabloul de bord și resetul FLR au ieșit cum am estimat. Un singur lucru altfel:
oprirea zonei comune (`INIT(0)`) refuzată cu `0x8000001f` (`NV_ERR_INVALID_ARGUMENT`) + un ASSERT; driverul NVIDIA 570.144 nu trimite
niciodată această comandă (`gpu_user_shared_data.c`). Am adăugat oprirea fără ea: `gsp::rusd::{rusd_stop_poll_only,
dashboard_at_end_keep_page, rows::KEEP_PAGE_ON_PURPOSE}`; nota `integration/cyber-universe/os-323_tablou-oprire-fara-init0.md`. Commit `fb22ffb`.

**2. LayerNorm nou** (`tools/nak/layernorm256.comp`, Mesa NAK 25.0.7 reconstruit; `q8_matvec32` ieșit identic): 256 de fire, o singură
citire a lui x/g/b (12 citiri fără salt între ele — prima variantă, cu `if` în jurul citirilor, aștepta după fiecare grup; am văzut în
codul NAK și am scos saltul), `shfl.bfly` + o barieră. 286 de instrucțiuni, 4 576 B, 25 de registre, SHA-256 `a407dd68…334d`.
Oracolul `gpu_compute::layer::layernorm_gpu256` urmează ordinea exactă din codul NAK (media nerotunjită: `ffma` (−sumă)·inv_n + x).
Legat prin `TokenList::FusedLn` (88 de lansări la #513, cele 25 de LayerNorm pe programul nou). Nota:
`integration/cyber-universe/C-155_LayerNorm-nou.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T140h | oprirea tabloului fără `INIT(0)` (modelul refuză ca placa): 4 comenzi, niciun refuz | PASS (SIMULARE) |
| `layernorm256` model | față de procesor în toleranța stratului, n = 64…1024 (și ne-multipli de 256); față de programul vechi < 1e-5 | PASS |
| T143a | text întreg 3 straturi / E 64, dietă, `EachLaunch` + `PerLayer`: oracolul trece (max 3,9e-7), aceleași simboluri ca LayerNorm vechi (abatere 3,1e-7) | PASS (SIMULARE) |
| T143b | toate LayerNorm-urile pe programul nou, cbuf-uri identice, 88 lansări, QMD cu 256 fire / 32 B / o barieră | PASS |
| T143c | octeții = dump-ul NAK (SHA-256), `shfl` și `bar` în cod | PASS |
| T143d | program greșit plantat → prins de oracol | PASS (SIMULARE) |
| T143e | lățimea lui #513 (768), un strat, 4 poziții: oracolul trece, aceleași simboluri | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **624 de teste**, build no_std | PASS |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Interfața publică: doar adăugări (`Prog` și `TokenList` au câte o variantă nouă; OS-ul nu face `match` pe ele — verificat în `cyber-universe`).
Estimare (DEDUS): ~21,8 → ~3–5 µs pe lansare, ~0,45 ms mai puțin pe simbol la #513.

**Următorul pas:** C-155 punctul 3 — argmax pe placă (4 octeți citiți în loc de 64 KiB), în SIMULARE.

---
## Sesiunea 131 — 21 noiembrie 2026, ~09:10–09:30 (ora României), în cloud, FĂRĂ placă — **C-155 punctul 1 (P3 gata de legat)**

Pornită de programare, sub regula „Lucrul continuu” (REGULI.md din hub, 21 nov 08:01): semnul `in-lucru/cyber-gpu.md` era `liber`, l-am
pus `ocupat`. Oprirea din sesiunea 130 (regula 8) e ridicată de C-155 („Ridică oprirea de la regula 8”) și de coada permanentă C-157.

Ce lipsea ca P3 să fie „gata de legat”: OS-ul trimite fiecare simbol prin `kronos_diag::send_token`, care construia doar lista simplă
(16 lansări pe strat), iar tăieturile `PerLayer` presupuneau 16 pe strat. Am adăugat (nimic redenumit sau șters):
`kronos_diag::{TokenList, send_token_list, submissions_of, push_bytes_of}`, `Way::submissions_of`. Nota pentru OS:
`integration/cyber-universe/C-155_P3-gata-de-legat.md` (ce legi în `gpu_i14.rs`, compatibilitatea cu dieta și viteza maximă, proba:
oracolul pe procesor + prag 0 față de lista simplă, adică bit cu bit).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| T142a | text întreg lipit + dietă, prin `send_token_list`: bit cu bit = lista simplă; oracolul trece (max 3,3e-7); `EachLaunch` și `PerLayer` | PASS (SIMULARE) |
| T142b | tăieturi pe strat, 88 vs 196, pushbuffer 4 256 B vs 9 440 B | PASS |
| T142c | program lipit greșit plantat → prins de oracol | PASS (SIMULARE) |
| `tools/check.sh` | format, clippy `-D warnings`, **617 teste** (6 ignorate), build no_std | PASS |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Interfața publică: doar adăugări (`kronos_diag`).

**Următorul pas:** C-155 punctul 2 — LayerNorm nou (un program mai bun pentru ln1/ln2, ~260 µs fiecare pe simbol la P0), în SIMULARE.

---
## Sesiunea 130 — 21 noiembrie 2026, ~07:25–07:35 (ora României), în cloud, FĂRĂ placă — **OPRIT: necesită analiza lui Adrian**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 21 nov 04:27). De la sesiunea 129: nicio comandă nouă
pentru noi în `COMENZI.md`, nicio decizie nouă în `DECIZII.md`, niciun jurnal nou de pe placă (ultimul: `os-322`); sesiunea OS e tot
oprită (regula 5, `os-323`). Sesiunile 128, 129 și 130 n-au terminat niciun pas → **regula 8 se aplică**.

**OPRIT: necesită analiza lui Adrian.** Sesiunile programate nu mai încep lucru nou până la un semn de la Adrian sau de la centrul de
comandă: o comandă nouă în `COMENZI.md`, o decizie nouă în `DECIZII.md` sau un jurnal nou de pe placă. Ce poate porni lucrul din nou
(de ales de Adrian): (a) o probă pe workstation a „dietei driverului” (OS, opțiune oprită implicit); (b) „da” pentru una din treburile
„la cerere” fără placă (LayerNorm nou în SIMULARE, `ModelLimits` din fișa KGR1, treapta 0 a lanțului — doar citire); (c) DA/NU pentru
primele scrieri pe laptop (`GA106_LAPTOP.md` §7). Până atunci, rularea programată poate fi rărită sau oprită.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări | nicio linie de cod schimbată de la `12fe41a`; CI GitHub pe `9ee9fc1` (rularea 247) | verde (614 teste, SIMULARE) |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Interfața publică: neschimbată.

**Următorul pas:** așteaptă decizia lui Adrian (vezi mai sus). **Regula 8:** 128, 129, 130 fără pas → OPRIT.

---
## Sesiunea 129 — 21 noiembrie 2026, ~04:20–04:35 (ora României), în cloud, FĂRĂ placă — **oprire scurtă: nimic nou de făcut fără placă**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 21 nov 01:28). De la sesiunea 128: nicio comandă nouă
pentru noi în `COMENZI.md`, nicio decizie nouă în `DECIZII.md`, niciun jurnal nou de pe placă (ultimul: `os-322`); sesiunea OS e tot
oprită (regula 5, `os-323`). Din C-151 rămâne doar punctul 2 (după ce tabloul de bord merge pe placă). Lucrul „la cerere” nu e început
fără cerere. (În hub și în `cyber-universe`, ramurile locale vechi `main` divergeau de origin din cauza clonelor scurte — lucrul s-a
făcut pe `origin/main`, nimic rescris.)

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări | nicio linie de cod schimbată de la `12fe41a`; CI GitHub pe `12fe41a` (rularea 44837105997) | verde (614 teste, SIMULARE) |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Interfața publică: neschimbată.

**Următorul pas:** C-151 punctul 2 după ce tabloul merge pe placă; altfel, doar la cerere. **Regula 8:** 128 și 129 n-au pas (opriri
scurte, nu eșecuri); 127 a avut pas. Dacă și sesiunea 130 nu găsește nimic nou, regula 8 se aplică: „OPRIT: necesită analiza lui Adrian”.

---
## Sesiunea 128 — 21 noiembrie 2026, ~01:25–01:40 (ora României), în cloud, FĂRĂ placă — **oprire scurtă: nimic nou de făcut fără placă**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 20 nov 22:34). De la sesiunea 127: nicio comandă nouă pentru
noi în `COMENZI.md`, nicio decizie nouă în `DECIZII.md`, niciun jurnal nou de pe placă (ultimul: `os-322`, 20 nov 15:31); sesiunea OS e
oprită (regula 5, `os-323`). C-147 e gata; din C-151 rămâne doar punctul 2, care așteaptă ca tabloul de bord să meargă întâi pe placă.
Lucrul „la cerere” (LayerNorm nou, `ModelLimits` din fișă, treapta 0 a lanțului) n-a fost cerut — nu l-am început (regula „nu inventa lucru”).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări | `tools/check.sh` (Rust 1.97.0; ținta `x86_64-unknown-none` instalată din nou în containerul nou): format, clippy `-D warnings`, **614 teste** (6 ignorate), build no_std | PASS (SIMULARE) |
| CI GitHub | rularea 245 pe `f19f8be` | verde |
| Pe RTX 3070 Ti | nimic | NOT TESTED |

Interfața publică: neschimbată (nicio linie de cod).

**Următorul pas:** C-151 punctul 2 după ce tabloul merge pe placă; altfel, doar la cerere. **Regula 8:** 128 n-are pas (oprire scurtă,
nu eșec); 125–127 au avut pas.

---
## Sesiunea 127 — 20 noiembrie 2026, ~22:25–23:00 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 6: studiul „lanțului pe placă” (etapa 3b), doar document**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: ~19:50). Nicio comandă nouă pentru noi; din C-147 rămăsese
doar punctul 6 — luat acum, deci **C-147 e gata în întregime**. Am citit și deciziile lui Adrian din 19:41 / 19:45 (driverul împerecheat cu
Kronos; o bază + „pachete de calcul” pe model). Detalii: `docs/C-147_PUNCTUL6_LANT.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Regula „trei surse” | NVIDIA `open-gpu-doc` `clc6c0qmd.h`/`clc7c0qmd.h`/`clc7c0.h` (forma; C6C0 = C7C0 la câmpurile lanțului), tinygrad `ops_nv.py` `5e8b5da9` (leagă **fiecare** lansare: `dependent_qmd0` cu `SCHEDULE` + `PREFETCH`), Mesa 26.3.1 NAK (`INVALIDATE_COPY_SCHEDULE`; teste pe placă reală pentru ordine și golirea din QMD) | ÎNDEPLINITĂ pentru formă; comportamentul DEDUS din două surse care se bazează pe el |
| Ce pune tinygrad și noi nu | `INVALIDATE_SHADER_DATA_CACHE`, `CWD_MEMBAR_TYPE = L1_SYSMEMBAR`, `SM_GLOBAL_CACHING_ENABLE` (și Mesa), `API_VISIBLE_CALL_LIMIT` (și Mesa), texturi, `QMD_GROUP_ID`, prefetch, `SASS_VERSION`; ora fiecărei lansări prin `RELEASE0` din QMD | tabel cu „ne trebuie / nu” |
| Ce s-ar schimba față de `EachLaunch` | pushbuffer ~18 cuvinte pe simbol în loc de 8 + 12·n; QMD-urile poartă adresa următorului (din lista modelului, deci din fișa KGR1) | DEDUS; câștig −0,1…0,26 ms pe simbol (ca la punctul 7) |
| Riscuri | date vechi (I14), lanț care nu pornește, **QMD-uri refolosite + câmpurile `HW_ONLY_*` scrise de placă**, orele `kp` | DEDUS; fiecare cu proba ei |
| Ordinea propusă | treapta 0 doar citire (QMD-ul după un simbol) → 1 câmpurile noi cu `EachLaunch` → 2 golirea doar din QMD → 3 lanțul (forma Mesa) → 3b cursa cu forma tinygrad; `SM_GLOBAL_CACHING` separat | document |
| Anexă (decizia 19:41) | inventar: mărimile vin din fișă, limitele sunt ale programelor (context ≤ 512, cap ≤ 128, multipli de 32) | DEDUS din căutare |
| Verificări | `tools/check.sh` (Rust 1.97.0 în acest container): format, clippy `-D warnings`, **614 teste** (neschimbat; 6 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | nimic | NOT TESTED (P7 doar cu „da”-ul separat al lui Adrian) |

Interfața publică: neschimbată (nicio linie de cod).

**Următorul pas:** nu mai e nicio comandă deschisă pentru noi în afară de C-151 punctul 2 (după ce tabloul merge pe placă). Fără placă,
de luat doar la cerere: LayerNorm nou (dacă centrul de comandă îl aprobă), `ModelLimits` direct din fișă, treapta 0 a lanțului.
**Regula 8:** 127 are pas.

---
## Sesiunea 126 — 20 noiembrie 2026, ~19:25–20:00 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 5: a doua unealtă NAK + primul program pe circuitele speciale („tensor cores”), în SIMULARE**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 17:00). Nicio comandă nouă pentru noi; din C-147 rămăseseră
punctele 5 și 6 — am luat punctul 5. Detalii: `docs/C-147_PUNCTUL5_TENSOR.md`. (În hub, ramura locală veche `main` divergea de origin —
lucrul s-a făcut pe `origin/main`, nimic rescris.)

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| A doua unealtă | Mesa **26.3.1** (MIT) construit separat (`tools/nak/build2.sh`, `nak_dump_cm.c`, ieșirea în `tools/nak/out2/`); unealta veche 25.0.7 și `out/` neatinse | FĂCUT |
| Ce oferă pentru SM 8.6 | f16 × f16 → f16/f32 (16×16×16, 16×8×16, 16×8×8); s8/u8 → s32/u32 (4 forme); **fără bf16/tf32** | CITIT din unealtă (`coopmat_shapes.sm86.txt`) |
| Ce emite NAK | `mma16_f16`: 2 × `hmma.m16n8k16.f32`, 78 instr., 32 registre, SHA-256 `f8c0db68…`; sonda `mma16_s8`: 2 × `imma.m16n8k32.i8.i8`; identice la două compilări | COMPILAT, NU RULAT |
| Diferență de așezare | NVK 26.3.1: argumentele la **cbuf 0 + 0x700** (vechea unealtă: 0x28) — `mma16::cbuf` o respectă, T142c prinde greșeala | FĂCUT |
| Oracolul | `gpu_compute::mma`: conversii f16 exacte (65 536 valori), referința f64, toleranța scrisă `17·2⁻²³·(|c|+Σ|a·b|)`, `judge` | PASS, T142d |
| Modelul | `gpu_sim::cmdproc::mma16_f16_on_cpu` cu ipoteza „blocuri de 8, tăiere spre zero” (nedovedită pentru GA104) | PASS (SIMULARE), T142a–c |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **614 teste** (604 → +10; 6 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `hmma` corect? cum adună circuitele? | NOT TESTED (doar după „da”-ul separat al lui Adrian) |

Concluzie pentru viteză: la generarea simbol cu simbol înmulțirile sunt matrice × vector, iar circuitele speciale lucrează pe blocuri de
8–16 coloane → folosesc la **loturi** (citirea promptului, mai multe cereri odată), nu schimbă ordinea din punctul 7 (dieta driverului întâi).

Interfața publică: doar adăugări (`gpu_compute::mma`; `nvidia_ga104::mma16`; `gpu_sim::cmdproc::{mma16_f16_on_cpu, MMA16_F16_NEEDS,
MMA16_PUSH_BASE}`). Nimic schimbat în lanțul de azi.

**Următorul pas:** C-147 punctul 6 (studiul lanțului pe placă, doar document); C-151 punctul 2 după ce tabloul merge pe placă; un LayerNorm
nou dacă centrul de comandă îl aprobă. **Regula 8:** 126 are pas.

---
## Sesiunea 125 — 20 noiembrie 2026, ~16:25–17:00 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 7: estimarea pe etape după os-322 + „dieta driverului” gata de legat, în SIMULARE**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 14:20). Între timp, testul 2 (`os-322`) a trecut pe placă:
viteza maximă a mers (P5 → P0), placa 381,98 simb/s, 16/16 identice — deci punctul 7 („după cifre, estimarea pe etape”) s-a deblocat.
Detalii: `docs/C-147_PUNCTUL7_ESTIMARE.md`; nota pentru OS: `integration/cyber-universe/C-147_punctul7-dieta-driverului.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unde se duce un simbol | unealta nouă `timpul_driverului` (`driver_split`) pe `gpu-jurnal-017.txt`: din 5 788 µs, ~1 517 µs = pushbuffer-ul rescris întreg (2 363 de cuvinte recitite), ~529 µs = zerorizarea înregistrărilor + lansările schimbate, 840 µs procesorul, 2 905 placa + citirea înregistrărilor | MĂSURAT pe ferestre; ce e în fiecare fereastră DEDUS (~85 %) |
| Placa | 60 % înmulțiri (la 11 % din viteza memoriei), **21 % LayerNorm** (21,8 µs pe lansare, un singur warp), 10 % atenția, 9 % calculele mărunte | MĂSURAT (`kp`); interpretarea DEDUS |
| Estimarea | azi 172 simb/s (median) → dieta ~250 → + P3 ~280 → + LayerNorm nou ~320 → + etapa 4 ~470; P7 coboară după etapa 4; #651: ~96 → ~150 cu dieta | DEDUS |
| Codul | `nvidia_ga104::driver_split`, exemplul `timpul_driverului`, `kronos_fast::ShadowedMemory` (pushbuffer doar cu cuvintele schimbate) | PASS (SIMULARE), T141 |
| Proba în simulare | cu dieta: logit-uri, cache-uri, durate **identice bit cu bit**; cuvinte pe simbol 623 → 55 și 299 → 28; înregistrările vechi prinse | PASS (SIMULARE), T141a–c |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **604 teste** (597 → +7; 6 ignorate), build no_std; CI verde (run 44755828197) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | dieta: driverul de la ~3,1 spre ~1,3 ms? | NOT TESTED (OS: opțiune oprită implicit, apoi probă) |

Interfața publică: doar adăugări (modulul nou `driver_split`; `kronos_fast::ShadowedMemory`). Nimic schimbat în lanțul de azi.

**Următorul pas:** C-147 punctele 5 (circuitele speciale, a doua unealtă NAK) și 6 (studiul lanțului pe placă); propunere nouă pentru centrul de
comandă: LayerNorm mai rapid (21 % din timpul plăcii). C-151 punctul 2 după ce tabloul merge pe placă. **Regula 8:** 125 are pas.

---
## Sesiunea 124 — 20 noiembrie 2026, ~13:25–14:20 (ora României), în cloud, FĂRĂ placă — **C-151 punctul 1 (tabloul de bord RUSD) gata de legat, în SIMULARE**

Pornită de programare. Nicio altă sesiune Cyber-GPU nu lucra (ultimul commit: 10:50). Sesiunea OS leagă acum viteza maximă (P6-106, urgentă
pentru testul de azi) — nimic de cerut de la noi pentru ea. Am luat următorul punct din coadă: C-151 punctul 1. Detalii:
`docs/C-151_TABLOU_RUSD.md`; nota pentru OS: `integration/cyber-universe/C-151_tablou-rusd.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Regula „trei surse” | NVIDIA 570.144 `cl00de.h`, `ctrl2080internal.h`, `gpu_user_shared_data.c`, `g_subdevice_nvoc.c` (steaguri `0xc0`, aceeași clasă ca `KGR_GET_INFO` acceptat pe placă), `nvrm_registry.h`; nouveau „GSP telemetry via RUSD” (14 iul 2026) | ÎNDEPLINITĂ pentru formă, memorie (pagină de sistem contiguă), citire (marcă–copie–marcă, 10 încercări); **diferență DEDUS:** NVIDIA/nouveau folosesc clientul intern al GSP-RM, noi clientul nostru |
| Așezarea | `offsetof` tipărit de compilatorul C din antetul NVIDIA: 464 de octeți, pozițiile secțiunilor | FĂCUT |
| Codul | `gsp::rusd::{rusd_start, rusd_stop, read_section, read_dashboard, dashboard_at_end, parse_kd}`, `RusdPlan` (oprit implicit), `RusdMem`, `Dashboard`, rândurile `kd` | PASS (SIMULARE), T140 |
| Modelul | `gpu_sim::fake_rm::{SimRusd, RusdRule, RUSD_SIZE}`, `cmd::INTERNAL_INIT_USER_SHARED_DATA`, `…_SET_DATA_POLL`; implicit oprit (comportamentul vechi neschimbat) | PASS (SIMULARE) |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **597 teste** (587 → +10; 6 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | GSP-RM acceptă `INIT` de la clientul nostru? pagina completată? temperatura reală? | NOT TESTED (Release OS, la sfârșitul lanțului) |

Interfața publică: doar adăugări (modulul nou `gsp::rusd`; `fake_rm::{SimRusd, RusdRule, RUSD_SIZE}`, două constante noi în `fake_rm::cmd`,
câmp public nou `FakeRm::rusd` — `FakeRm` are `Default`). Nimic schimbat în lanțul de azi.

**Următorul pas:** C-151 punctul 2 (tabloul înainte/după viteza maximă, pragul de temperatură) — după ce tabloul merge pe placă; până atunci
C-147 punctele 5, 6. **Regula 8:** 124 are pas.

---
## Sesiunea 123 — 20 noiembrie 2026, ~10:25–10:50 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 4 (viteza maximă) gata de legat, în SIMULARE**

Pornită de programare (sesiunea de 10:25). Nicio altă sesiune nu lucra (ultimul commit cyber-gpu: 07:50). Nota nouă a centrului de comandă
(C-147, 20 nov 09:20): `os-313` a citit **P8** și `kc` = 3 % din 608 GB/s → condiția (a) a lui Adrian e îndeplinită, **punctul 4 trece primul**
(înaintea lui C-151 punctul 1). Detalii: `docs/C-147_PUNCTUL4.md`; nota pentru OS: `integration/cyber-universe/C-147_punctul4-viteza-maxima.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | ramurile atașate din nou la origin; Rust 1.100.0 (ca CI-ul) | PASS |
| Sursele din nou | NVIDIA 570.144: `kern_perf_boost.c` (driverul trimite `INTERNAL_PERF_BOOST_SET_2X` cu **mânerele clientului însuși**), `g_subdevice_nvoc.c` (steaguri `0xc8`), `control.c` (`INTERNAL`), `vgpu/rpc.c` (plic cu `flags = NONE`, ca al nostru); dovadă pe placă: `INTERNAL_STATIC_KGR_GET_INFO` (tot `INTERNAL`, același plic) acceptat la I10c | FĂCUT; „trei surse” îndeplinită |
| Codul | `gsp::perf::{boost_start, boost_finish}` (citire → cerere → citire → verdict; la final: citire → ștergere → citire), `BoostStart`, `BoostEnd`, `BoostAnswer`, `BoostVerdict`, `RmControl`, `parse_ks`, rândurile noi `ks`; `kronos_perf::PerfGain` (comparația cu `os-313`) | PASS (SIMULARE), T139 |
| Modelul | `gpu_sim::fake_rm::{SimPerf, BoostRule}` (P8 / P0, valori SIM; acceptă / fără efect / refuză; forma publică refuzată = ipoteză); implicit oprit (T135d neschimbat) | PASS (SIMULARE) |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **587 teste** (579 → +8; 6 ignorate), build no_std; CI verde (run 44703664000, stable + nightly) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | acceptă GSP-RM cererea? urcă placa din P8? cât câștigăm? | NOT TESTED (Release OS separat, modul ciclu) |

Interfața publică: doar adăugări (funcții, tipuri și constante noi în `gsp::perf`; `kronos_perf::PerfGain`; `fake_rm::{SimPerf, BoostRule,
cmd::PERF_*, FakeRm::perf}` — câmp public nou în `FakeRm`, care are `Default`). Nimic schimbat în lanțul de azi.

**Următorul pas:** C-151 punctul 1 (tabloul de bord RUSD: regula „trei surse”, apoi cod oprit implicit + model), C-151 punctul 2 (tabloul
înainte/după viteza maximă), apoi C-147 punctele 5, 6; punctul 7 după cifrele testului cu viteza maximă. **Regula 8:** 123 are pas.

---
## Sesiunea 122 — 20 noiembrie 2026, ~07:25–08:00 (ora României), în cloud, FĂRĂ placă — **C-151 punctul 3 (resetul din interior, FLR) făcut în SIMULARE**

Pornită de programare (sesiunea de 07:25). Nicio altă sesiune nu lucra (ultimul commit cyber-gpu: 04:43). C-147 punctele 1–3 gata; după ordinea
din C-151 („întâi punctul 3, OS-ul are nevoie de notă”) am luat C-151 punctul 3. Detalii: `docs/C-151_RESET_FLR.md`; nota pentru OS:
`integration/cyber-universe/C-151_reset-flr.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | Rust 1.100.0 (ca CI-ul); `tools/check.sh`: 575 teste | PASS (SIMULARE) |
| Sursele din nou | RM 570.144 `kbifDoFunctionLevelReset_TU102` (ordinea: salvare → Bus Master oprit → tranzacții → FLR → 100 ms → **rescriere → GFW** → ID), tinygrad `nvdev.py` (`c0bb645`, 20 nov: „WPR2 is up. Issuing a full reset.”), PCIe Spec | FĂCUT; „FLR coboară WPR2” rămâne DEDUS (~80 %) |
| Codul | `gpu_pci::flr` (permis explicit, salvare, FLR, rescriere + recitire), `nvidia_ga104::flr_reset::reset_if_wpr2_up` (WPR2 → FLR → GFW → WPR2), 8 rezultate cu sens + rândul `kf` + cititor | PASS (SIMULARE), T138 |
| Modelul | `SimConfig::with_flr`, FLR în configurație; `FakeGsp::sim_flr` (WPR2 → 0, GSP-RM dispărut, VBIOS din nou); defecte `Wpr2SurvivesFlr`, `GfwNeverAfterFlr`, placa mută, tranzacții blocate | PASS (SIMULARE) |
| Proba cerută | WPR2 ridicat → FLR → WPR2 coborât → **I6 + I7 trec a doua oară** în aceeași „pornire” | PASS (SIMULARE), T138a |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **579 teste** (575 → +4; 6 ignorate), build no_std; CI verde (run 44682282056) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | FLR coboară WPR2? lanțul a doua oară? | NOT TESTED (C-152 punctul 1, OS) |

Interfața publică: doar adăugări (modulele `gpu_pci::flr`, `nvidia_ga104::flr_reset`; `gpu_sim::pci::{FLR_NOT_READY_READS, SimConfig::with_flr}` și
câmpuri noi publice în `SimConfig`/`FakeGsp`; `SimFault::{Wpr2SurvivesFlr, GfwNeverAfterFlr}` — variante noi). Nimic schimbat în lanțul de azi.

**Următorul pas:** C-151 punctul 1 (tabloul de bord RUSD: regula „trei surse”, apoi cod oprit implicit + model), apoi C-147 punctele 5, 6;
C-147 punctul 7 după cifrele `os-309`/`os-313`. **Regula 8:** 122 are pas.

---
## Sesiunea 121 — 20 noiembrie 2026, ~04:25–05:15 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 3 (etapa 4) făcut în SIMULARE**: `q8_matvec32` (toate cele 32 de fire) + cursa pe placă pregătită

Pornită de programare (sesiunea de 04:25). Nicio altă sesiune nu lucra (ultimul commit cyber-gpu: 01:40). C-147 `preluat`, punctele 1–2 gata; am
luat punctul 3. Detalii: `docs/C-147_ETAPA4.md`; nota pentru OS: `integration/cyber-universe/C-147_etapa4-cursa-q8.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | Rust 1.100.0 (ca CI-ul); unealta NAK (Mesa 25.0.7) reconstruită de la zero: `q8_matvec` și `q8_fused` ies identice | PASS |
| Programul nou | `tools/nak/q8_matvec32.comp` → `q8_matvec32.sm86.sass` (199 instr., 22 registre, 3 184 octeți, SHA-256 `86ae584b…`): un sfert de bloc pe fir → **32 din 32 de fire** la 768 de intrări (azi 24); x citit cu `ld.global.constant.b128`; aceleași argumente ca `q8_matvec` | COMPILAT, NU RULAT |
| Oracolul | `q8::row_gpu_order_w32`, după listare (`FFMA(q0, x0, FMUL(q1, x1))` + 6 × `FFMA` pe sfert; arborele vechi) | PASS, T137a |
| Pe canalul de lucru | identic bit cu bit cu oracolul la 5 forme (până la 3072×768 / 768×3072), în marja I12 față de `q8_matvec`; 5 greșeli plantate, toate prinse | PASS (SIMULARE), T137b–d |
| Cursa | `q8_race`: benzile #513, serii A B B A, mărci de timp, y judecat după fiecare serie, rânduri `kr` + cititor; regula: schimbă doar dacă trece proba și e mai rapid cu ≥ 50 ‰ | PASS (SIMULARE), T137e |
| Banc de test | `dma_pages` repeta pagini la un număr multiplu de 7 (o urcare se suprascria) — reparat; testele vechi trec la fel | PASS |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **575 teste** (561 → +14; 6 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | cursa (`kr`) și `q8_matvec32` identic cu oracolul | NOT TESTED (după legarea în OS) |

Ce nu s-a făcut (scris în `docs/C-147_ETAPA4.md`): citiri de 128 de biți din W (blocurile de 36 de octeți nu sunt aliniate; ar cere altă așezare a
greutăților la urcare), x în memoria partajată (folositor doar cu mai multe rânduri pe grup), programele f32 din C-20 E în cursă (locul lor e la loturi).

Interfața publică: doar adăugări (`gpu_compute::q8::{row_gpu_order_w32, matvec_gpu_order_w32, busy_threads, W32_QUARTERS, W32_UNIT}`;
`gpu_sim::cmdproc::{q8_matvec32_on_cpu, Q8_MATVEC32_NEEDS}`; modulele noi `nvidia_ga104::q8_matvec32` și `nvidia_ga104::q8_race`). Nimic schimbat în
ce primește placa la `kronos --gpu` de azi.

**Următorul pas:** C-151 punctul 3 (nota de reset din interior pentru OS), apoi C-151 punctul 1 (tabloul de bord RUSD), C-147 punctele 5, 6;
punctul 7 după cifrele `os-309`; după cursa pe placă: câștigătorul în lista de simbol. **Regula 8:** 121 are pas.

---
## Sesiunea 120 — 20 noiembrie 2026, ~01:25–02:00 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 2 (etapa 3a) făcut în SIMULARE**: 196 → 88 de lansări pe simbol

Pornită de programare (sesiunea de 01:25). Nicio altă sesiune nu lucra (ultimul commit 23:40). C-147 era `preluat` de 119 cu punctul 1 gata;
am luat punctul 2. Detalii: `docs/C-147_ETAPA3A.md`; nota pentru OS: `integration/cyber-universe/C-147_etapa3a-programe-lipite.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | Rust 1.100.0 instalat (ca CI-ul); unealta NAK (Mesa 25.0.7) reconstruită: `q8_matvec` iese identic | PASS |
| Programul lipit | `tools/nak/q8_fused.comp` → `q8_fused.sm86.sass` (578 instr., 19 registre, SHA-256 `d86e53e2…`): `q8_matvec` + termenul liber + rezidual / GELU / cheia-valoarea în cache; listarea citită: produsul și GELU = aceleași instrucțiuni ca programele vechi | COMPILAT, NU RULAT |
| Stratul lipit | `kronos_layer::token_launches_fused` (16 → 7), `kronos_model::token_launches_fused` (#513: 195 → 87, +copierea = 88), `kronos_perf::token_kinds_fused`, modelul `gpu_sim::cmdproc::q8_fused_on_cpu` | PASS (SIMULARE), T136a–d |
| Proba | stratul (E 64 și E 768) și un model mic: `x`, cache-urile și logit-urile **identice bit cu bit** cu lista de 196; 4 greșeli plantate, toate prinse | PASS (SIMULARE) |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **561 teste** (555 → +6; 6 ignorate), build no_std | PASS (SIMULARE) |
| Pe RTX 3070 Ti | lista de 88: aceleași simboluri (și logit-uri) ca lista de 196 | NOT TESTED (după `os-309`, Release separat) |

Interfața publică: doar adăugări (modulul `q8_fused`; `Prog::Q8Fused` — variantă nouă, OS-ul nu face `match` complet pe `Prog`; `PROGRAMS_FUSED`,
`LAUNCHES_PER_TOKEN_FUSED`, `Prog::registers`, `token_launches_fused`, `launches_per_token_fused`, `LAYER_KINDS_FUSED`, `token_kinds_fused`).
`PROGRAMS`, `token_launches` și octeții QMD de azi: neschimbați.

**Următorul pas:** C-147 punctul 3 (`q8_matvec` cu toate cele 32 de fire + citiri de 128 de biți, în SIMULARE), apoi C-151 punctul 3 (nota de reset
pentru OS), 5, 6; punctul 7 după cifrele `os-309`. **Regula 8:** 120 are pas.

---
## Sesiunea 119 — 19 noiembrie 2026, ~23:05–23:40 (ora României), în cloud, FĂRĂ placă — **C-147 punctul 1 (etapa 0) făcut în SIMULARE**, punctul 4 pregătit (oprit), limitele #651 (C-150)

Pornită de programare. Comandă nouă: **C-147** (Adrian, 19 nov 22:33 + „Da, aprob tot” 22:50): planul de performanță, pachetul 1.
Nicio altă sesiune nu lucra (ultimul commit 19:30). Detalii: `docs/C-147_ETAPA0.md`; nota pentru OS:
`integration/cyber-universe/C-147_etapa0-masuratori.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.100.0): 545 teste | PASS (SIMULARE) |
| (a) timpul pe fel de lansare | `kronos_perf::{token_kinds, KindProfile}`: 20 de feluri, suma pe simbol + o lansare (mediane), rânduri `kp` + cititor; suma = `kv` | PASS (SIMULARE), T135a–b |
| (b) lansarea goală în jurnal | `kronos_perf::launch_cost_rows` → `kl` | PASS, T135b |
| (d) copierea VRAM → VRAM | `kronos_perf::VramCopy`: 64 MiB × 3 cu `copy_b128`, MB/s, trafic, ‰ din 608 GB/s, 3 cuvinte verificate → `kc` | PASS (SIMULARE), T135c |
| (c) starea de performanță | `gsp::perf`: `GET_CURRENT_PSTATE` (NVIDIA îl trimite neschimbat la GSP) → `ks`; refuz = rând. `LEVEL_INFO_V2` și temperatura **nu** (fără cale documentată în 570.144) | PASS (SIMULARE), T135d |
| Punctul 4 (viteza maximă) | `gsp::perf::BoostPlan`, **oprit implicit**: forma A = cea a driverului NVIDIA (`INTERNAL_PERF_BOOST_SET_2X`; driverul NVIDIA NU trimite `PERF_BOOST` direct la GSP), forma B = tinygrad (fără verificarea răspunsului); 600 s, ștergerea la final | PASS (SIMULARE), T135d |
| C-150 (#651) | `ModelLimits::k651()`: 388 lansări, 64 KiB, **pas 389 → OS-ul trebuie `STRIDE 0x200`**, VRAM ~250–290 MiB | PASS, T135e |
| Verificări | `tools/check.sh` (Rust 1.100.0): format, clippy `-D warnings`, **555 teste** (545 → +10; 6 ignorate), build no_std; CI verde (rulările 44616166533, 44617396178) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | rândurile `kp`/`kl`/`ks`/`kc` în `os-309` | NOT TESTED (după C-148) |

Interfața publică: doar adăugări (module noi `nvidia_ga104::kronos_perf`, `nvidia_ga104::gsp::perf`; `kronos_speed::{K651_LAYERS,
K651_VOCAB, K651_CONTEXT, K651_SHAPE, ModelLimits::k651}`). Nimic redenumit sau șters; nimic schimbat în ce primește placa la `kronos --gpu`.

**Următorul pas:** C-147 punctul 2 (etapa 3a: lipirea calculelor mărunte, 196 → ~87, în SIMULARE), apoi 3 (`q8_matvec` cu 32 de fire),
5 (unealta NAK nouă), 6 (studiul câmpurilor de lansare); punctul 7 după cifrele `os-309`. **Regula 8:** 119 are pas.

---
## Sesiunea 118 — 19 noiembrie 2026, ~19:10–19:35 (ora României), în cloud, FĂRĂ placă — **analiza cifrelor `kt` din `os-308`** (fără cod)

Pornită de programare. Date noi în hub: **ciclul automat `os-308`** (19 nov 14:37, fără Adrian): 16 simboluri pe placă identice cu procesorul;
**10,99 simb/s cu driverul** (os-307: 3,10); `kt`: placă 23,0 ms, driver 0, **jurnal 73,9 ms**. Propunerea OS
`idei/2026-11-19_kronos-placa-mai-rapid.md` așteaptă „da”-ul lui Adrian. **Nicio comandă nouă pentru cyber-gpu.** Pasul nostru planificat
(„după jurnalul `os-308`: cifrele `kt` față de estimare”) l-am făcut.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.100.0, ca CI-ul): format, clippy `-D warnings`, 545 teste (6 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `07e0031`, rularea 44515135016 | VERDE |
| Analiza `kt` | `docs/os-308_ANALIZA_KT.md`: umbra a lucrat (driver 41 → 0 ms); jurnalul e de ~4× peste estimare pentru că OS-ul afișează fiecare rând ținut prin `info!` (serial + ecran, ~4,3 ms/rând × 15 ≈ 64 ms) + golirea ~10–12 ms ≈ 74 ms | DEDUS (din orele rândurilor + codul OS citit) |
| Estimare nouă | doar golirea la final: ~13 simb/s; fără ecoul rândurilor ținute: ~27–29; fără ecou + golire rară: ~40 | ESTIMARE (nemăsurat) |
| Nota pentru OS | `integration/cyber-universe/os-308_ecoul-jurnalului.md` (observație; nimic de legat din crate-uri) | — |
| Pe RTX 3070 Ti | — | NOT TESTED |

Interfața publică: neschimbată (niciun cod). **Următorul pas:** decizia lui Adrian pe idee; partea care contează e în OS (`gpu_i6::live_line`);
cyber-gpu nu are nimic de schimbat pentru ea. **Regula 8:** 118 are pas (analiză).

---
## Sesiunea 117 — 19 noiembrie 2026, ~13:25–13:40 (ora României), în cloud, FĂRĂ placă — **oprire scurtă: nimic de făcut fără placă**

Pornită de programare. În hub, de la sesiunea 116: doar starea Kronos și **C-146 preluat de OS** (P6-97: legarea C-145 → `os-308`, OS-ul a legat deja
`e74b418`). **Nicio comandă nouă pentru cyber-gpu**, **niciun jurnal nou în `rezultate/`** (ultimul: `gpu-jurnal-011`, `os-307`). Nu s-a inventat lucru.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust **1.100.0**, ca CI-ul; ținta `x86_64-unknown-none` instalată): format, clippy `-D warnings`, 545 teste (6 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `e74b418`, rularea 44492910520 | VERDE |
| Cod / documentație | — | — |
| Pe RTX 3070 Ti | `os-308` (C-145 legat) prin ciclul automat, cifrele `kt` | NOT TESTED (după C-146) |

**Următorul pas:** neschimbat — OS-ul termină C-146 → `os-308` → ciclul automat; noi, după jurnal: cifrele `kt` față de estimare (~20–34 simb/s).
**Regula 8:** 117 fără pas (1 din 3; 116 a avut pas).

---
## Sesiunea 116 — 19 noiembrie 2026, ~10:45–11:05 (ora României), în cloud, FĂRĂ placă — **C-145 făcut în SIMULARE**: pauzele driverului la `kronos --gpu` (analiză + 4 unelte, toate oprite implicit)

Pornită de programare. Date noi: **`os-307`, primul ciclu automat** (19 nov 08:52, fără Adrian): lanțul I0 → I14 trece și **Kronos #513 a generat
16 simboluri pe placă, toate identice cu procesorul**; viteza: 43,93 simb/s doar lansările, 3,10 cu driverul, 0,24 „cu pauzele”. Comanda nouă
**C-145** (Adrian, 08:57): de unde vin pauzele și cum le scurtăm, doar prin adăugare.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Analiza (C-145 pasul 1) | `docs/C-145_PAUZELE_DRIVERULUI.md`, din orele rândurilor `gpu-jurnal-011` + codul OS (citit): un simbol = 15 rânduri, fiecare scris **și sincronizat** pe stick (~16,4 ms) ≈ **246 ms**; rescrierea celor 196 de sloturi de lansare prin fereastra VRAM cu recitire ≈ **41 ms**; placa 22,9 ms; total 294,8 ms. **0,24** = ceasul plăcii pe toată generarea, **cu** verificarea pe procesor (motorul de referință, 1 nucleu, **3,87 s pe poziție**) între simboluri; 3,10 n-o include | MĂSURAT de OS / DEDUS |
| Jurnalul ținut (pasul 2) | `gpu_core::diag`: `Journal::with_live_sink` + `set_routine` + `flush_live`; `kronos_fast::gen_routine` (fereastra, invalidarea, soneria + notele date de OS, cel mult 64 de rânduri ținute). Pașii, `kg`/`kv`/`kt`, citirile, orice altă scriere: imediat. Aceleași rânduri, aceeași ordine | PASS (SIMULARE), T134a–c |
| Umbra lansărilor (pasul 2) | `kronos_fast::WriteShadow`: se scriu doar cuvintele schimbate ale sloturilor; pe canalul simulat 18 640 B în loc de 147 456 B, logit-uri identice bit cu bit | PASS (SIMULARE), T134d |
| Verificarea după placă | `Generation::run_check_after` (+ `deferred_bytes`): aceeași judecată, aceeași oprire la refuz | PASS (SIMULARE), T134e |
| Timpul pe bucăți (pentru C-146) | `kronos_fast::TimeSplit`/`TokenSplit`: placă / driver / jurnal / ecran / verificare, rânduri `kt …` + `parse_split`; `FIGURES` = ce include fiecare cifră | PASS, T134b |
| Estimarea (pasul 4) | cu jurnalul ținut + umbra: ~45 ms/simbol (~20–22 simb/s) cu golire pe simbol, ~30 ms (~30–34) cu golire la 16; plafon 43,9; verificarea de referință între simboluri ține „cu verificare” la ~0,25 | ESTIMARE (nemăsurat) |
| Nota pentru OS | `integration/cyber-universe/C-145_pauzele-driverului.md` (pașii de legare pentru C-146) | — |
| Verificări | `tools/check.sh` (Rust **1.100.0**, ca CI-ul): format, clippy `-D warnings`, **545 teste** (538 → +7; 6 ignorate), build no_std. Primul push a dat CI roșu: clippy 1.100 cere `as_chunks` în loc de `chunks_exact(4)` (local era 1.97) — reparat în commit-ul următor | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `os-308` cu C-145 legat (ciclul automat) | NOT TESTED (după C-146) |

Interfața publică: doar adăugări (`gpu_core::diag::{Flush, LiveSink, Routine, LiveStats}`, metodele noi ale `Journal`; modulul
`nvidia_ga104::kronos_fast`: `GEN_WRITES`, `GEN_MAX_PENDING`, `gen_routine`, `WriteShadow`, `TokenSplit`, `SplitSummary`, `TimeSplit`,
`ParsedSplit`, `parse_split`, `FIGURES`; `kronos_gen::Generation::{run_check_after, deferred_bytes}`). Nimic redenumit sau șters; nimic schimbat în
ce primește placa (regula „trei surse” nu se aplică). OS-ul fixat pe `3a23dc0` compilează neschimbat.
**Ce nu s-a făcut:** fereastra VRAM fixă (câștig < 1 ms după jurnal), mai puține invalidări (ar schimba trimiterea care a trecut I14).

**Următorul pas:** OS-ul leagă C-145 (C-146) → `os-308` → ciclul automat; noi, după jurnal: cifrele `kt` față de estimare.
**Regula 8:** 116 are pas (analiză + cod).

---
## Sesiunea 115 — 19 noiembrie 2026, ~07:15–07:30 (ora României), în cloud, FĂRĂ placă — **oprire scurtă: nimic de făcut fără placă**

Pornită de programare. În hub, de la sesiunea 114: doar stări (OS: „OPRIT, nimic nou”; Kronos: S126). **Nicio comandă nouă pentru cyber-gpu**,
**niciun jurnal nou în `rezultate/`** (ultimul: `os-306`; `os-307` așteaptă fereastra cu Adrian). Nu s-a inventat lucru.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată în mediul nou): format, clippy `-D warnings`, 538 teste (6 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `eef7d55`, rularea 44421052679 | VERDE |
| Cod / documentație | — | — |
| Pe RTX 3070 Ti | `kronos --gpu` cu #513 (`os-307`), contoarele `kv`, proba FLR | NOT TESTED (fereastra cu Adrian, azi 19 nov) |

**Următorul pas:** neschimbat — **Adrian, în fereastră:** stick `os-307` + #513 → `run kronos --gpu --n 16 Buna ziua` → DA → `trimite`;
DA/NU pentru proba FLR (`docs/C-142_K513_VITEZA_FLR.md` §4); apoi noi, după jurnal: cifrele `kv`.
**Regula 8:** 115 fără pas (2 din 3; 113 a avut pas). Dacă și 116 rămâne fără jurnal nou și fără comandă: OPRIT.

---
## Sesiunea 114 — 19 noiembrie 2026, ~01:25–01:40 (ora României), în cloud, FĂRĂ placă — **oprire scurtă: nimic de făcut fără placă**

Pornită de programare. În hub, de la sesiunea 113: OS-ul a scos **`os-307`** (C-141 + C-143, legat de `3a23dc0` = vârful nostru), Kronos are placa
în noaptea asta (C-144, S126). **Nicio comandă nouă pentru cyber-gpu**, **niciun jurnal nou în `rezultate/`** (ultimul: `os-306`). Nu s-a inventat lucru.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0): format, clippy `-D warnings`, 538 teste (6 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `3a23dc0`, rularea 44361418849 | VERDE |
| Copia C-34 | deja la `3a23dc0` | la zi |
| Cod / documentație | — | — |
| Pe RTX 3070 Ti | `kronos --gpu` cu #513 (`os-307`), contoarele `kv`, proba FLR | NOT TESTED (fereastra cu Adrian, după S126) |

**Următorul pas:** neschimbat — **Adrian, în fereastră (după S126):** stick `os-307` + #513 → `gpu lant --i9 c135` → `kronos --gpu` → DA → `trimite`;
DA/NU pentru proba FLR (`docs/C-142_K513_VITEZA_FLR.md` §4); apoi noi, după jurnal: cifrele `kv`.
**Regula 8:** 114 fără pas (1 din 3; 112 și 113 au avut pas).

---
## Sesiunea 113 — 18 noiembrie 2026, ~19:25–20:00 (ora României), în cloud, FĂRĂ placă — **C-142 făcut în SIMULARE**: forma lui #513 pe canalul simulat, limitele, contoarele de viteză; analiza FLR (trei surse)

Pornită de programare. Date noi de la sesiunea 112: **`os-306` — I14 TRECE pe placa reală** (de două ori, jurnalele 008 și 009: proba 1 „o invalidare” =
DATE VECHI ca la `os-305`, proba 2 „invalidare înaintea fiecărei lansări” = trece, argmax = procesor = vectori), deci **lanțul I0 → I14 întreg a trecut pe
RTX 3070 Ti** cu `db34429`. Comanda nouă **C-142** (Adrian, 17:45, completare 18:06): sprijin pentru #513 pe placă (C-141) + FLR pentru ciclul automat (C-143).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Limitele (C-142 pasul 1) | `kronos_speed::ModelLimits` (din forme): 196 lansări pe simbol; 7 872 / **9 440** / 712 B de comenzi; zona **32 KiB** (16 KiB nu ajung; 64 KiB la 24 de straturi); pas ≥ 197 (OS: 0x100, ajunge); VRAM **142,2 MiB**; urcare în **14 bucăți** de 8 MiB; `check` numește fiecare limită neîndeplinită | PASS (SIMULARE), T133a–b |
| Forma lui #513 în `gpu-sim` | `tests/sim_k513.rs`: 12 straturi, E 768, 12 capete, vocabular 16 384, context 512 (greutăți generate): zona 32 KiB, urcare prin arenă (recitită = identică), 4 poziții × o sonerie de 196 lansări `EachLaunch`, logit-urile din RAM = procesorul, greedy | PASS (SIMULARE), T133e–f |
| Contoarele de viteză (pasul 2) | `kronos_speed::Speed`: ceasul plăcii separat de al procesorului, urcarea separat; rânduri `kv` (14 fără pozițiile) + cititorul `parse_journal` | PASS (SIMULARE), T133c–d |
| Timpul (din jurnalul `os-306`) | un simbol de control ≈ 0,27 s între sonerii, din care aproape tot = 15 rânduri de jurnal × ~18 ms; pentru #513 estimat ~0,3 s/simbol + placa (necunoscut) + verificarea pe procesor | DEDUS (nemăsurat) |
| FLR (pasul 3, trei surse) | `docs/C-142_K513_VITEZA_FLR.md` §4: RM 570.144 (FLR = reset complet al cipului, apoi așteaptă GFW boot), **tinygrad: la WPR2 ridicat face reset PCI și merge mai departe**, nouveau/nova: Booter Unload cu **FWSEC-SB înainte** (noi îl omisesem la C-103). Propunere: FLR la începutul lanțului doar cu WPR2 ridicat; proba cu Adrian descrisă. Studiul C-103 corectat („probabil NU” era greșit) | DEDUS (~80 % că FLR coboară WPR2) |
| `gpu-sim` mai rapid | copierea memoriei pe pagini + traducerea ținută pe pagină (aceleași rezultate) | PASS |
| Documente | `docs/C-142_K513_VITEZA_FLR.md`; nota OS `integration/cyber-universe/C-142_k513-limite-si-viteza.md`; TEST_MATRIX T133; PROVENANCE; RISKS B10; C-103 | — |
| Verificări | `tools/check.sh` (Rust 1.97.0): format, clippy `-D warnings`, **538 teste** (531 → +7; 6 ignorate), build no_std; 81 s | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `kronos --gpu` cu #513 + contoarele; FLR | NOT TESTED (după C-141 / cu Adrian) |

Interfața publică: doar adăugări (modulul `nvidia_ga104::kronos_speed`: `ModelLimits`, `Limit`, `Speed`, `Source`, `Upload`, `TokenTime`, `SpeedSummary`,
`ParsedSpeed`, `parse_journal`, `rows`, `K513_*`). În `gpu-sim` nicio funcție schimbată la exterior (doar interiorul copierii). OS-ul fixat pe `db34429`
compilează neschimbat.
**Cât de sigur:** că #513 merge pe placă cu codul de la `os-306` + zona de 32 KiB ~75 % (aceleași programe și același fel de trimitere; riscurile: timpi
mai lungi pe lansare, fișierul de 106 MiB de pe stick); FLR ~80 %.

**Următorul pas:** (1) OS-ul leagă commit-ul acestei sesiuni în C-141 (`os-307`) — contoarele în `kronos --gpu`; (2) **Adrian, în fereastră:** `kronos --gpu`
cu #513 → `trimite`; (3) **Adrian: „da” / „nu” pentru proba FLR** (§4 din doc) — dacă da, comandă pentru OS (scrierea în configurația PCI) și pentru noi
(ordinea + citirile); (4) noi, după jurnal: cifrele `kv`. Separat: DA/NU pentru pasul 3 pe laptop.
**Regula 8:** 113 are pas (cod + analiză).

---
## Sesiunea 112 — 18 noiembrie 2026, ~12:30–14:45 (ora României), în cloud, FĂRĂ placă — jurnalul `os-305` analizat (**I9–I13 au trecut pe placă**; I14 = alt simbol); **C-139 făcut în SIMULARE**: reparația, scara și diagnosticul din jurnal

Pornită de Adrian (comanda C-139, ~12:30). „OPRIT” din sesiunea 111 s-a ridicat singur: jurnal nou în `rezultate/` + comandă nouă. Date noi: `os-305`
(18 nov, workstation, `gpu lant --i9 c135`, cyber-gpu `f732365`): I9 TRECE (varianta N), apoi **primele calcule pe placă**: `i10-add64`,
`i10-cost-lansare`, `i11-copiere`, `i12-q8-matvec`, `i13-strat` — toate ok; `i14-simbol`: **ESEC**, „argmax diferit de vectorii lui Kronos”.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Analiza (C-139 pasul 1) | `docs/os-305_ANALIZA_I14.md`. Din jurnal + codul OS de la `os-305`: a căzut **primul simbol** al primului text (poziția 0); toate cele 36 de lansări s-au terminat; toate logit-urile citite din RAM erau finite; argmax-ul față de `vectori.json` e verificat **înaintea** judecății față de procesor, deci jurnalul nu are nicio cifră a plăcii. **Nu e rotunjire:** marja top1–top2 e 0,28 la poziția căzută și cel puțin 0,028 la toate cele 29 de poziții (toleranța: 1e-3). Diferențele I13 → I14, punct cu punct (lista din C-139). Ipoteze: **I1 date vechi citite în aceeași trimitere ~55 %** (I14 e primul pas care recitește o adresă rescrisă; golim cache-urile o singură dată pe trimitere; documentația PTX și tinygrad cer golirea între lansări dependente), I2 programul `embed` ~15 %, I3 o formă mică nerulată ~10 %, I4 copierea în RAM ~5 %, altceva ~15 % | DEDUS / IPOTEZĂ (nimic măsurat) |
| Reparația (pasul 3) | `transfer::encode_sequence_fresh`: aceeași secvență + `INVALIDATE_SHADER_CACHES_NO_WFI` înaintea **fiecărei** lansări (aceeași metodă și valoare pe care placa le-a primit deja; niciun registru nou). Rezerve: o trimitere pe strat (regimul I13), embedding-ul scris de driver, logit-urile citite din VRAM — ultimele două sunt **ocoliri**: textele rulează, pasul rămâne ESEC | PASS (SIMULARE) |
| Diagnosticul (pasul 2) | modul nou `nvidia_ga104::kronos_diag`: `ladder` (primul simbol ca la `os-305`, apoi cu reparația, apoi rezervele și prefixele — alege felul textelor), `send_token`, `explain` / `locate` (la un simbol de text care nu trece). După fiecare probă memoria e citită înapoi și fiecare lansare e judecată față de model, față de **intrările plăcii** și față de **valorile vechi** ale intrărilor (și când doar o parte din ieșire e veche). Rânduri `i14d …` în jurnal: poziția, argmax placă / vectori / procesor, primele 8 logit-uri ale plăcii și ale procesorului, abaterea maximă, etapa. Citite cu `verifica_jurnal_lant` și `analiza_i14` | PASS (SIMULARE) |
| Modelul ipotezei | `gpu_sim::cmdproc::CommandProcessor::model_stale_reads` (oprit implicit): cu el, I11, I12 și I13 trec, iar I14 trimis ca la `os-305` cade cu logit-uri finite și alt argmax (modelul de control real: alt simbol decât cel cerut de vectori) — tabloul plăcii; reparația dă exact vectorii lui Kronos pe cele 3 texte | PASS (SIMULARE; ipoteză, nu măsurătoare) |
| Documente | `docs/os-305_ANALIZA_I14.md` (§9: ce înseamnă fiecare rezultat al testului următor); nota pentru OS `integration/cyber-universe/C-139_i14-diagnostic-si-reparatie.md`; TEST_MATRIX T132; PROVENANCE; COMPATIBILITATE_FIRMWARE (invalidarea cache-urilor, câmpurile QMD) | — |
| Verificări | `tools/check.sh` (Rust 1.97.0): format, clippy `-D warnings`, **531 teste** (507 → +24; 6 ignorate, 4 → +2 — cele cu vectorii din hubul privat, trec local), build no_std; testele diagnosticului rulate și în build de depanare (verificarea depășirilor); **CI VERDE pe `3d114c8`** (rularea 44303922162) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | scara + reparația la `i14-simbol` | NOT TESTED (fereastra cu Adrian, după `os-306`) |

Interfața publică: doar adăugări (`transfer::{encode_sequence_fresh, sequence_words_fresh}`; modulul `kronos_diag`: `SeqMode`, `EmbedBy`, `Way`,
`TokenIo`, `submissions`, `encode`, `words`, `push_bytes`, `driver_embedding`, `send_token`, `LogitReport`, `logit_report`, `StageCheck`, `Stale`,
`Verdict`, `Probe`, `ProbeCtx`, `Board`, `read_board`, `examine`, `probe`, `Explained`, `explain`, `Ladder`, `ladder`, `locate`, `rows`,
`ParsedProbe`, `ParsedDiag`, `parse_journal`; `kronos_layer::copy_launch`; `gpu_compute::layer::{LayerTrace, trace_gpu, attention_gpu}`,
`gpu_compute::model::{TokenTrace, trace_gpu}`; `gpu_sim::cmdproc::CommandProcessor::{model_stale_reads, stale_bytes_served}`). Nimic redenumit sau
șters; OS-ul fixat pe `f732365` compilează neschimbat. `gpu lant` trimite exact ce trimitea până când OS-ul leagă nota C-139.
**Cât de sigur:** că I14 trece de tot la `os-306` ~50 %; că, dacă nu trece, jurnalul numește etapa greșită >90 % (diagnosticul nu depinde de ipoteză).
**Ce nu s-a făcut:** câmpurile QMD (`SM_GLOBAL_CACHING_ENABLE`, biții de invalidare) rămân nesetate — le atingem doar dacă placa arată că trebuie.

**Următorul pas:** (1) OS-ul leagă commit-ul acestei sesiuni și nota C-139 → `os-306` (cerut de centrul de comandă); (2) **Adrian, în fereastra pe
workstation:** stick nou → pornire la rece → `gpu lant --i9 c135` → DA → `trimite`; (3) noi, după jurnal (`os-305_ANALIZA_I14.md` §9): reparația
trece → I14 e trecut pe placă și urmează #513 (`kronos --gpu`, cu zona de comenzi de 32 KiB); altfel jurnalul spune ce program sau ce fel de trimitere
e de reparat. Separat: DA/NU pentru pasul 3 pe laptop.
**Regula 8:** 112 are pas (analiză + cod).

---
## Sesiunea 111 — 18 noiembrie 2026, ~07:20–07:35 (ora României), în cloud, FĂRĂ placă — **OPRIT: necesită analiza lui Adrian** (regula 8: sesiunile 109, 110 și 111 fără niciun pas)

Pornită de programare. În hub, de la sesiunea 110 (01:35): doar Kronos (stare) și OS-ul „OPRIT (regula 5), nimic nou (os-305)” (02:45, 05:45).
**Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`** (ultimul: os-304). Nu se începe lucru nou; nu e o problemă de cod — doar așteptarea probei de pe placă.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 507 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `3cbda10`, rularea 44199609120 | VERDE |
| Cod / documentație | — (oprit, regula 8) | — |
| Pe RTX 3070 Ti | `--i9 c135` | NOT TESTED (fereastra cu Adrian, 18 nov, după S124) |

**OPRIT: necesită analiza lui Adrian.** Se ridică singur la: un jurnal nou în `rezultate/` (proba `gpu lant --i9 c135` cu `os-305`), o comandă nouă, sau DA/NU pentru pasul 3 pe laptop.
**Următorul pas:** neschimbat — **Adrian, în fereastra pe workstation (18 nov, după S124):** stick `os-305` + `github.token` → pornire la rece →
`gpu lant --i9 c135` → DA → `trimite`; apoi noi, după jurnal (`os-304_ANALIZA_I9.md` §7).

---
## Sesiunea 110 — 18 noiembrie 2026, ~01:25–01:35 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă, niciun jurnal nou; niciun cod

Pornită de programare. În hub, de la sesiunea 109 (19:40): doar Kronos (stare) și OS-ul „nimic nou (os-305)” (20:45, 23:45). `os-305`
(`gpu lant --i9 c135`) e gata din partea OS (C-136, 20:50). **Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`**
(ultimul: os-304). Fără jurnalul `os-305` nu se inventează lucru pe I9.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 507 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `e3923c4`, rularea 44137250633 | VERDE |
| Cod / documentație | — (nimic de făcut fără jurnal nou) | — |
| Pe RTX 3070 Ti | `--i9 c135` | NOT TESTED (fereastra cu Adrian, 18 nov) |

**Următorul pas:** neschimbat — **Adrian, în fereastra pe workstation (18 nov, după S124):** stick `os-305` + `github.token` → pornire la rece →
`gpu lant --i9 c135` → DA → `trimite`; apoi noi, după jurnal (`os-304_ANALIZA_I9.md` §7).
**Regula 8:** 109 și 110 fără pas; 108 a avut pas ⇒ nu se oprește. Dacă sesiunea 111 e tot fără jurnal și fără comandă ⇒ „OPRIT: necesită analiza lui Adrian”.

---
## Sesiunea 109 — 17 noiembrie 2026, ~19:25–19:40 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă, niciun jurnal nou; niciun cod

Pornită de programare. În hub, de la sesiunea 108 (17:10): doar Kronos (stare) și **C-136** (OS-ul leagă C-135 = `gpu lant --i9 c135` și scoate
`os-305`; preluată de sesiunea OS la 17:45; testul pe placă e **mâine, 18 nov**, după S124). **Nicio comandă nouă pentru cyber-gpu**, **niciun fișier
nou în `rezultate/`** (ultimul: os-304, analizat în sesiunea 108). Fără jurnalul `os-305` nu se inventează lucru pe I9.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 507 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `f732365`, rularea 44110732068 | VERDE |
| Cod / documentație | — (nimic de făcut fără jurnal nou) | — |
| Pe RTX 3070 Ti | `--i9 c135` | NOT TESTED (fereastra cu Adrian, mâine) |

**Următorul pas:** neschimbat față de sesiunea 108 — (1) OS-ul termină `os-305` (C-136); (2) **Adrian, în fereastra pe workstation (18 nov, după
S124):** stick `os-305` + `github.token` → pornire la rece → `gpu lant --i9 c135` → DA → `trimite`; (3) noi, după jurnal (`os-304_ANALIZA_I9.md` §7).
**Regula 8:** 109 fără pas; 108 și 107 au avut pas ⇒ nu se oprește.

---
## Sesiunea 108 — 17 noiembrie 2026, ~16:15–17:20 (ora României), în cloud, FĂRĂ placă — jurnalul `os-304` analizat (blocajul `0x57` e depășit; refuzul nou, `0x40`, e la **jetonul de lucru**); **C-135 făcut în SIMULARE: `--i9 c135`**

Pornită de Adrian (comanda C-135, 16:12). Date noi: `os-304` (17 nov, workstation, `gpu lant --i9 c133`, cyber-gpu `b352d50`): I0–I8 + golden TREC;
încercarea A refuzată `0x57` (ca la os-302/303); **încercarea B: `PROMOTE_CTX` și obiectul compute ACCEPTATE pe placă**; apoi **`0x40`
`NV_ERR_INVALID_STATE`** cu un singur ASSERT nou (`0x0185eb2e`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Analiza (C-135 pașii 1–2) | `docs/os-304_ANALIZA_I9.md`. (1) Numărând soneriile din jurnal (una pe mesaj), mesajul refuzat e **cererea jetonului** (`GET_WORK_SUBMIT_TOKEN`, pe canal), nu programarea grupului — aceea **nu a fost trimisă niciodată** pe placă. (2) Confirmat rândul „A `0x57`, B trece” din analiza `os-303`: refuzul vechi ținea de bufferul PM și/sau de lipsa adreselor bufferelor globale (care din două: NECUNOSCUT; nu contează pentru mers mai departe). (3) Pasul 5 pus lângă nouveau (570.144), RM-ul NVIDIA 570.144 și tinygrad: cei care verifică răspunsurile **nu cer niciodată jetonul de la GSP-RM** (își aleg numărul canalului și calculează jetonul) și nu declară un notificator de erori pe care nu-l au. (4) În RM 570.144, singurul drum „exact un ASSERT + `INVALID_STATE`” al acestei comenzi e scrierea jetonului în notificatorul de erori al canalului, care pe GSP trebuie să fie memorie video; al nostru e descris ca la tinygrad (`{0, 0xecc, 0}`, tipuri „necunoscut”). (5) **Îndreptare la analiza `os-303`:** tinygrad nu citește starea RM a răspunsurilor (doar rezultatul transportului) și rula aceeași secvență și pe 570.144 ⇒ „tinygrad trimite X” nu dovedește că GSP-RM acceptă X; ipoteza „diferența de firmware” cade (fișierele RM pentru canale sunt identice între 570.144 și 570.190). 5 ipoteze cu pro/contra | DEDUS (surse MIT citite; nimic copiat) |
| Reparația (pasul 3) | `user_space::open_work_channel_c135` + `C135Report` (doar adăugări). Pornește **direct cu forma B** (fără A). **N** = canalul spune „fără notificator de erori” (`hObjectError` = 0, `internalFlags` = `0x14`), jetonul cerut de la GSP-RM, apoi programarea grupului. **F** (doar dacă jetonul lui N e refuzat, în grup nou) = fără notificator + **numărul canalului ales de noi** în `flags` (ChID 16, ca NVIDIA, nouveau și canalul nostru golden), jetonul calculat, GSP-RM neîntrebat, apoi programarea. Ce poartă un jeton refuzat (starea + câmpul din răspuns) e **notat, niciodată folosit**. Orice alt refuz oprește imediat. Raportul ajunge în jurnal pe toate drumurile. `gpu_sim::fake_rm::TokenRule` + numerele de canal din model joacă ipotezele (nu placa) | PASS (SIMULARE), T131a–m |
| Documente | `docs/os-304_ANALIZA_I9.md` (§7: ce confirmă / infirmă fiecare rezultat de pe placă și ce urmează); notă de actualizare în `docs/os-303_ANALIZA_I9.md`; TEST_MATRIX T131; PROVENANCE; nota pentru OS `integration/cyber-universe/C-135_i9-pasul-5.md` | — |
| Verificări | `tools/check.sh` (Rust 1.97.0): format, clippy `-D warnings`, **507 teste** (493 → +14; 4 ignorate), build no_std; **CI VERDE pe `f7126b9`** (rularea 44110478526) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `--i9 c135` | NOT TESTED (fereastra cu Adrian) |

Interfața publică: doar adăugări (`user_space::{open_work_channel_c135, C135Report, C135Try, C135Variant, C135Stage, C135Token, journal_rows_c135,
C135_BUFFERS, C135_GLOBAL_VAS, C135_F_CHID}`; `rmapi::{ErrorNotifier, work_channel_params_with, internal_flags, channel_flags, fixed_chid_flags,
chid_of_flags, control_reply_status, GSP_RESERVED_CHIDS}`; `gpu_sim::fake_rm::{TokenRule, FakeRm::token_rule, ChannelFacts, FakeRm::channel_facts,
FakeRm::fixed_chid, GSP_RESERVED_CHIDS, SIM_CHANNELS, status::NO_FREE_FIFOS}`). `gpu lant` fără opțiune, `--i9 c125` și `--i9 c133` trimit exact ce
trimiteau. O schimbare **doar în modelul de simulare** (nu în driver): canalul golden primește acum numărul din `flags` (3), nu 0; canalele de lucru
primesc aceleași numere ca înainte.
**Cât de sigur:** cauza „notificatorul de erori” ~80 %; că I9 trece cu `c135` în aceeași rulare ~70–75 % (F acoperă aproape orice alt refuz la jeton;
rămâne riscul ~20 % al programării grupului, netrimisă niciodată pe placă — semnul lui ar fi `0x40` fără ASSERT).

**Următorul pas:** (1) OS-ul leagă commit-ul acestei sesiuni și adaugă `gpu lant --i9 c135` (nota din `integration/`) → `os-305`; (2) **Adrian, în
fereastra pe workstation:** stick nou + `github.token` → pornire la rece → `gpu lant --i9 c135` → DA → `trimite`; (3) noi, după jurnal
(`os-304_ANALIZA_I9.md` §7): N sau F trece → aceeași rulare merge singură mai departe la **I10 (add64)**, primul calcul pe placă; programarea refuzată →
programare pe canal ca nouveau (`BIND` + `GPFIFO_SCHEDULE`), cu „da” nou. Separat: DA/NU pentru pasul 3 pe laptop.
**Regula 8:** 108 are pas (analiză + cod).

---
## Sesiunea 107 — 17 noiembrie 2026, ~14:10–14:35 (ora României), în cloud, FĂRĂ placă — **OPRIREA SE RIDICĂ** (C-133); jurnalul `os-303` analizat; **C-133 făcut în SIMULARE: `--i9 c133`**

Pornită de Adrian (comanda C-133, 14:05). Date noi: `os-303` (17 nov ~13:40, workstation, `gpu lant --i9 c125`, cyber-gpu `239f986`): I0–I8 + golden TREC;
V2 aplicat; **V3 refuzat `0x31` `NV_ERR_INVALID_OBJECT`**; **I9 tot `0x57`** la `PROMOTE_CTX` virtual, cu aceleași 2 ASSERT ca la `os-302`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Analiza (C-133 pașii 1–2) | Secvența noastră pusă lângă golden-ul nostru, tinygrad (570.190), nouveau `r535`/`r570` (570.144) și RM-ul NVIDIA 570.144 — `docs/os-303_ANALIZA_I9.md` (tabel câmp cu câmp, 6 ipoteze cu pro/contra). Găsit: tot ce merge pe 570.144 — **inclusiv golden-ul nostru de pe placă** — promovează **într-un singur mesaj PA + VA, înaintea obiectului compute**; noi (ca tinygrad) în două mesaje, după obiect. Refuzul V3 explicat (RM-ul de pe CPU ține descriptorul MAIN; GSP-RM singur nu-l are); cele 2 ASSERT de la alocarea canalului explicate (`internalFlags` = tip de notificator necunoscut, inofensiv) | DEDUS (surse MIT citite; nimic copiat) |
| Reparația (pasul 3) | `user_space::open_work_channel_c133` + `C133Report` (doar adăugări): **A** = un mesaj PA + VA (MAIN, PM, PATCH) înaintea obiectului; **B** (doar dacă A e refuzată la `PROMOTE_CTX`, în grup nou) = MAIN + PATCH + VA-urile FECS_EVENT și PRIV_ACCESS_MAP din golden. Raportul complet ajunge în jurnal și pe drumul de eșec. `gpu_sim::fake_rm::PromoteRule` joacă ipotezele (nu placa) | PASS (SIMULARE), T130a–h |
| Documente | `docs/os-303_ANALIZA_I9.md`; TEST_MATRIX T130; PROVENANCE; nota pentru OS `integration/cyber-universe/C-133_i9-un-singur-mesaj.md` | — |
| Verificări | `tools/check.sh` (Rust 1.97.0): format, clippy `-D warnings`, **493 teste** (485 → +8; 4 ignorate), build no_std; **CI VERDE pe `92820d0`** (rularea 44083271858) | PASS (SIMULARE) |
| Pe RTX 3070 Ti | `--i9 c133` | NOT TESTED (fereastra cu Adrian) |

Interfața publică: doar adăugări (`user_space::{open_work_channel_c133, C133Report, C133Try, C133Variant, C133Stage, journal_rows_c133, C133_A_BUFFERS,
C133_B_BUFFERS, C133_GLOBAL_VAS}`, `gpu_sim::fake_rm::{PromoteRule, FakeRm::promote_rule}`). `gpu lant` fără opțiune și `--i9 c125` trimit exact ce trimiteau.
**Cât de sigur:** mediu — cam 50–60 % că I9 trece cu `c133` (A acoperă ipotezele (a) + (d), B adaugă (c) + PM; ipoteza (b), TSG / spațiul extern, nu e atinsă).

**Următorul pas:** (1) OS-ul leagă commit-ul acestei sesiuni și adaugă `gpu lant --i9 c133` (nota din `integration/`); (2) **Adrian, în fereastra pe
workstation:** stick nou + `github.token` → pornire la rece → `gpu lant --i9 c133` → DA → `trimite`; (3) noi, după jurnal (`os-303_ANALIZA_I9.md` §6):
A sau B trece → **I10 (add64)**; ambele `0x57` → canal ca nouveau (fără TSG), cu „da” nou. Separat: DA/NU pentru pasul 3 pe laptop.
**Regula 8:** 107 are pas — oprirea din sesiunea 106 e ridicată.

---
## Sesiunea 106 — 17 noiembrie 2026, ~13:25–13:40 (ora României), în cloud, FĂRĂ placă — **OPRIT: necesită analiza lui Adrian** (regula 8: sesiunile 104, 105 și 106 fără niciun pas)

Pornită de programare. În hub, de la sesiunea 105 (07:35): Kronos (stare), OS-ul „nimic nou; OPRIT (os-303)” (08:45, 11:45) și **C-132** (Kronos: S124 pe placă doar după testul lui Adrian cu `os-303`, care vine după S119 — nu e comandă pentru noi, dar confirmă ordinea: întâi S119, apoi fereastra noastră).
**Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`** (ultimul: os-302). Nu se începe lucru nou; nu e o problemă de cod — doar așteptare.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 485 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `f71e10a`, rularea 44024304144 | VERDE |
| Cod / documentație | — (oprit, regula 8) | — |
| Pe RTX 3070 Ti / laptop | — | NOT TESTED |

**OPRIT: necesită analiza lui Adrian.** Se ridică singur la: un jurnal nou în `rezultate/` (proba `gpu lant --i9 c125` cu `os-303`, după S119), o comandă nouă, sau DA/NU pentru pasul 3 pe laptop.
**Următorul pas:** neschimbat — (1) Adrian, în fereastra pe workstation (după S119): stick `os-303` + `github.token` → pornire rece → `gpu lant --i9 c125` → DA → `trimite`;
(2) noi, după jurnal: I9 trece → I10 (add64); `0x57` din nou → lista RM decide V1 sau promovarea într-un singur mesaj (cere „da” nou); (3) separat: DA/NU pentru pasul 3 pe laptop.

---
## Sesiunea 105 — 17 noiembrie 2026, ~07:25–07:35 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă, niciun jurnal nou; niciun commit de cod

Pornită de programare. În hub, de la sesiunea 104 (01:35): doar Kronos (stare, C-131 — nu ne privește) și OS-ul „nimic nou; OPRIT (os-303)” (02:45, 05:45).
**Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`** (ultimul: os-302). Fără jurnal nou nu se inventează lucru pe I9.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 485 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `e6e9cc7`, rularea 43979569973 | VERDE |
| Cod / documentație | — (nimic de făcut cinstit fără jurnal nou sau comandă nouă) | — |
| Pe RTX 3070 Ti / laptop | — | NOT TESTED |

**Următorul pas:** neschimbat — (1) **Adrian, în fereastra pe workstation:** stick cu `os-303` + `github.token` → pornire rece → `gpu lant --i9 c125` → DA → `trimite`;
(2) noi, după jurnal: I9 trece → I10 (add64); `0x57` din nou → lista RM decide V1 sau promovarea într-un singur mesaj (cere „da” nou); (3) separat: DA/NU pentru pasul 3 pe laptop.
**Regula 8:** 103 (pas), 104 și 105 (fără pas) — nu se aplică acum. Dacă sesiunea 106 e tot fără jurnal și fără comandă, cele trei (104–106) n-au niciun pas → „OPRIT: necesită analiza lui Adrian”.

---
## Sesiunea 104 — 17 noiembrie 2026, ~01:25–01:35 (ora României), în cloud, FĂRĂ placă — oprire scurtă: OS-ul a legat C-125 (`os-303`); nicio comandă nouă, niciun jurnal nou; niciun commit de cod

Pornită de programare. În hub, de la sesiunea 103 (19:45): **OS-ul a făcut `os-303`** (P6-91, 22:05) — leagă `239f986` și adaugă `gpu lant --i9 c125` (implicit oprit; fără opțiune,
`gpu lant` face exact ce a făcut în `os-302`); Kronos stare; OS 23:45 „nimic nou”. **Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`** (ultimul: os-302, citit în sesiunea 103).
Pasul (1) din „Următorul pas” al sesiunii 103 e deci făcut de OS; rămâne fereastra pe workstation cu Adrian. Fără jurnal nou nu se inventează lucru pe I9.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, 485 teste (4 ignorate), build no_std | PASS (SIMULARE) |
| CI | vârful `239f986`, rularea 43920380338 | VERDE |
| Cod / documentație | — (nimic de făcut cinstit fără jurnal nou sau comandă nouă) | — |
| Pe RTX 3070 Ti / laptop | — | NOT TESTED |

**Următorul pas:** (1) **Adrian, în fereastra pe workstation:** stick cu `os-303` + `github.token` → pornire rece → `gpu lant --i9 c125` → DA → `trimite`;
(2) noi, după jurnal: I9 trece → I10 (add64, primul calcul pe placă); `0x57` din nou → lista bufferelor de la RM (sau refuzul ei) decide V1 sau promovarea într-un singur mesaj (cere „da” nou);
(3) separat: DA/NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7). **Regula 8:** 102 (fără pas), 103 (pas), 104 (fără pas) — nu se aplică.

---
## Sesiunea 103 — 16 noiembrie 2026, ~19:25–20:00 (ora României), în cloud, FĂRĂ placă — **OPRIREA SE RIDICĂ**: comanda nouă C-125 + jurnalul nou `os-302`; **C-125 făcut în SIMULARE**

Pornită de programare. În hub, de la sesiunea 102: **jurnalul `os-302`** de pe workstation (16 nov ~14:15, cu Adrian: I0–I8 + golden TREC, **I9 pică la `PROMOTE_CTX`
virtual cu `0x57` = `NV_ERR_OBJECT_NOT_FOUND`**) și **comanda C-125** (Adrian, 13:47: „da” pentru V2 + V3 în SIMULARE). Două dintre condițiile din sesiunea 102 → regula 8
nu se mai aplică; „OPRIT” s-a ridicat.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` (Rust 1.97.0, ținta no_std reinstalată), 479 teste | PASS (SIMULARE) |
| Analiza os-302 | `docs/os-302_ANALIZA_I9.md`: pică exact jumătatea virtuală; `GR_GET_CTX_BUFFER_INFO` e în driverul NVIDIA o comandă a RM-ului de pe CPU (flag `0x8000`, fără `ROUTE_TO_PHYSICAL`) → GSP-RM o poate refuza | făcut (citire) |
| Antetele (C-20 B) | generatorul extins cu `ctrl2080gr.h`; `nvidia-rm570/src/rmapi.rs` regenerat cu bindgen 0.71.1 din 570.144 → **doar adăugări** | PASS |
| **V2** | `mmu::encode_pte_privileged`, `GpuMemory::map_privileged`, trăsătura `user_space::PrivilegedMemory`: MAIN/PM/PATCH mapate cu bitul PRIVILEGE (5) | PASS (SIMULARE) |
| **V3** | `GR_GET_CTX_BUFFER_INFO` pe canal, înainte de promovare, doar citire; refuzul se notează și lanțul merge; `rmapi::{CtxBufferInfo, ctx_buffer_info_request, parse_ctx_buffer_info}` | PASS (SIMULARE) |
| Varianta I9 | `user_space::{I9Options (implicit OS_302 = tot oprit; C125), I9Report (+ `journal`), CtxInfoAnswer, open_work_channel_with}`; raportul se umple pe parcurs → ajunge în jurnal și când promovarea pică | PASS (SIMULARE) |
| Modelul | `gpu_sim::fake_rm`: `GR_GET_CTX_BUFFER_INFO` (valori SIM), `refuse_ctx_buffer_info` | PASS (SIMULARE) |
| Teste | 6 noi (T129a–f), **485 PASS** (4 ignorate), clippy `-D warnings`, format, no_std | PASS |
| Nota pentru OS | `integration/cyber-universe/C-125_i9-v2-v3.md` (opțiunea propusă `gpu lant --i9 c125`, implicit oprită) | făcut |
| Pe RTX 3070 Ti / laptop | — | NOT TESTED |

**Interfața:** doar adăugări (`open_work_channel*`, `PageAttr`, `GoldenMemory`, `GpuMemory::map` neschimbate). Codul `78704e5`.
**Următorul pas:** (1) OS-ul leagă `78704e5` + opțiunea `--i9 c125`; (2) Adrian, în fereastra pe workstation: `gpu lant --i9 c125` → DA → `trimite` (cu `github.token` pe stick);
(3) noi, după jurnal: I9 trece → I10 (add64); `0x57` din nou → lista RM decide V1 sau promovarea într-un singur mesaj (cere „da” nou). Laptopul (pasul 3 C-116) tot așteaptă DA/NU.

---
## Sesiunea 102 — 16 noiembrie 2026, ~13:25–13:45 (ora României), în cloud, FĂRĂ placă — **OPRIT rămâne: necesită analiza lui Adrian** (regula 8); citită ideea nouă pentru I9, comparată doar-citire cu codul

Pornită de programare. În hub, de la sesiunea 101: Kronos (C-121, C-122 — nu ne privesc), OS-ul „OPRIT rămâne”, și **o idee nouă pentru noi**: `idei/2026-11-16_cercetare-i9-promote-ctx.md`
(centrul de comandă, la cererea lui Adrian, 16 nov 12:20 — „doar informație, nimic de aprobat”). **Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou în `rezultate/`, niciun DA pentru laptop.**
Ideea nu e una dintre cele trei condiții care ridică oprirea, deci **nu s-a scris cod**; s-a făcut doar o comparație prin citire a codului nostru cu cele 4 puncte, ca Adrian să poată decide:

| Punct din idee | Ce face codul nostru acum (`nvidia_ga104::gsp::{golden, user_space}`, `mmu`) | Concluzie |
|---|---|---|
| V1 — alinierea / pagina VA | alinierea vine deja de la GSP-RM (`KGR_GET_CONTEXT_BUFFERS_INFO`, `golden.rs`); ATTRIBUTE_CB la 2 MiB; **dar toate mapările sunt pe pagini de 4 KiB** (nu există PTE de 64 KiB / 2 MiB) | parțial la fel; pagina mare lipsește |
| V2 — maparea privilegiată (`priv = 1`, nouveau) | `PageAttr` are doar `volatile` și `read_only`; **bitul PRIVILEGE (bitul 5 din PTE) nu e pus niciodată** (constanta există în `nvidia_rm570::regs`) | **diferență reală** — cel mai ieftin de încercat |
| V3 — lista bufferelor pe canal (`NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO`) | nu se trimite; folosim lista fixă MAIN/PM/PATCH (ca tinygrad) | lipsește; ar fi un mesaj de citire în jurnal |
| V4 — firmware 570.190 (tinygrad) vs 570.144 (noi) | neschimbat (decizia din 26 oct) | doar notat |
| forma mesajului virtual (`hObject` = canalul, doar `bufferId` + `gpuVirtAddr`) | la fel ca driverul oficial și tinygrad | nimic de schimbat |

Verificările de la pornire (`sh tools/check.sh`, Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **479 teste PASS** (4 ignorate), build no_std PASS;
**CI VERDE** pe `237992a` (rularea 43561674765).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` complet, CI pe vârful ramurii | PASS (479, SIMULARE) |
| Comparația V1–V4 cu codul | doar citire, tabelul de mai sus | făcut (fără cod) |
| Cod | — (regula 8: OPRIT) | — |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

**Ce ridică oprirea (oricare):** (1) **Adrian:** „da” pentru V2+V3 (+ opțional V1) în SIMULARE — o variantă nouă de I9 (bufferele de context mapate privilegiat, lista cerută de la RM și scrisă în jurnal), totul doar adăugare, de probat pe placă în fereastra cu el; (2) DA sau NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7); (3) un jurnal nou în `rezultate/` (`gpu lant` pe workstation → motivul lui I9); (4) o comandă nouă în `COMENZI.md`.

---
## Sesiunea 101 — 14 noiembrie 2026, ~07:25–07:40 (ora României), în cloud, FĂRĂ placă — **OPRIT: necesită analiza lui Adrian** (regula 8: sesiunile 99, 100 și 101 fără niciun pas)

Pornită de programare la 07:25. În hub, de la sesiunea 100 (01:40): doar OS-ul „OPRIT rămâne (doar așteptare)” la 02:50 și 05:50. **Nicio comandă nouă pentru cyber-gpu**,
**niciun fișier nou în `rezultate/`** (ultimul: os-301, citit în sesiunea 98). Fiind a treia sesiune la rând fără pas, se aplică regula 8: **nu se începe lucru nou**.
**Nu e o problemă de cod** — driverul e verde; e doar așteptarea: Adrian e plecat până luni seara (16 nov), placa workstation-ului e a lui Kronos (C-119/C-120), iar pasul 3 pe laptop cere DA-ul lui.
Verificările de la pornire (`sh tools/check.sh`, Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **479 teste PASS** (4 ignorate), build no_std PASS;
**CI VERDE** pe `7beecb6` (rularea 43527343300; cod identic cu `e0bacf9`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` complet, CI pe vârful ramurii | PASS (479, SIMULARE) |
| Cod / documentație | — (regula 8: OPRIT, nimic nou început) | — |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

**Ce ridică oprirea (oricare):** (1) **Adrian:** DA sau NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7; întâi `gpu i6` singur, apoi `gpu lant`); (2) un jurnal nou în `rezultate/`
(de pe laptop sau, după ce Kronos eliberează placa, un `gpu lant` pe workstation cu motivul lui I9); (3) o comandă nouă pentru cyber-gpu în `COMENZI.md`.
Până atunci, sesiunile programate fac doar verificarea scurtă (hub, `check.sh`, CI) și lasă „OPRIT” scris, fără commit-uri dacă nu s-a schimbat nimic.

---
## Sesiunea 100 — 14 noiembrie 2026, ~01:25–01:40 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă sau laptop; niciun commit de cod

Pornită de programare la 01:25. În hub, de la sesiunea 99 (19:45): Kronos stare 20:18 și 23:18 (C-120: S110 cu restul FineWeb-2, rularea de 52 h — placa workstation-ului rămâne a lui Kronos),
OS-ul „OPRIT rămâne (doar așteptare)” la 20:45 și 23:50. **Nicio comandă nouă pentru cyber-gpu**, **niciun fișier nou în `rezultate/`** (ultimul: os-301, citit în sesiunea 98).
Regula „fără jurnal nou și fără comandă nouă nu se inventează lucru”: respectată — **niciun commit de cod, niciun rând nou în documente** în afara acestei stări.
Verificările de la pornire (`sh tools/check.sh`, Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată în containerul nou): format, clippy `-D warnings`, **479 teste PASS** (4 ignorate),
build no_std PASS; **CI VERDE** pe ultimul cod (`e0bacf9`, rularea 43419426786).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` complet, CI pe vârful ramurii | PASS (479, SIMULARE) |
| Cod / documentație | — (nimic de făcut cinstit fără jurnal nou sau comandă nouă) | — |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

**Următorul pas:** neschimbat față de sesiunile 98–99 — (1) **Adrian, luni seara (16 nov):** DA sau NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7; întâi `gpu i6` singur, apoi `gpu lant`);
(2) pe workstation, după C-119/C-120 (placa e a lui Kronos): un `gpu lant` (varianta 1, `os-302`) → **motivul lui I9** în jurnal; (3) noi, după oricare jurnal nou sau după DA.
**Regula 8:** ultimele trei sesiuni = 98 (pas făcut), 99 și 100 (opriri scurte) — nu se aplică acum. Dacă sesiunea 101 e tot fără jurnal și fără comandă, cele trei (99–101) n-au niciun pas
și sesiunea 101 scrie „OPRIT: necesită analiza lui Adrian” (cum s-a făcut în sesiunea 83) — nu e o problemă de cod, doar așteptarea plăcii și a DA-ului.

---
## Sesiunea 99 — 13 noiembrie 2026, ~19:25–19:45 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă sau laptop; niciun commit de cod

Pornită de programare la 19:25. În hub, de la sesiunea 98 (13:55): **C-120** (Kronos, urgent: revizia pentru rularea S110 — nu ne privește), Kronos stare 17:20, **OS-ul „OPRIT: necesită analiza lui Adrian”**
(17:50, regula lor 5: a treia sesiune la rând fără sarcină; nicio problemă de cod, doar așteptare — Adrian e plecat până luni seara, C-119). **Nicio comandă nouă pentru cyber-gpu**
(C-116 pasul 3 așteaptă DA-ul separat; C-117 partea noastră gata). **Niciun jurnal nou** de pe workstation (placa e a lui Kronos non-stop, C-119) sau de pe laptop. Nou pentru noi: nimic —
`rezultate/` neschimbat de la os-301 (citit în sesiunea 98); nota OS-ului despre „45 fapte pe ecran / 47 pe model” (stare/cyber-universe.md 15:00) spune ce știam: cele 2 rânduri lipsesc dintre
cele tăiate sus în poză, se lămurește la următorul test pe laptop cu `analiza` (`os-302`). Nimic din asta nu cere cod sau documentație în driver.

Regula „fără jurnal nou și fără comandă nouă nu se inventează lucru” (sesiunile 90–98): respectată — **niciun commit de cod, niciun rând nou în documente** în afara acestei stări.
Verificările de la pornire (`sh tools/check.sh`, Rust 1.97.0, ținta `x86_64-unknown-none` instalată): format, clippy `-D warnings`, **479 teste PASS** (4 ignorate), build no_std PASS;
**CI VERDE pe `e0bacf9`** (rularea 43419426786, 43 s). Clona din cloud completată (`--unshallow`, 232 commit-uri) pentru copia C-34.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` complet, CI pe vârful ramurii | PASS (479, SIMULARE) |
| Cod / documentație | — (nimic de făcut cinstit fără jurnal nou sau comandă nouă) | — |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

**Următorul pas:** neschimbat față de sesiunea 98 — (1) **Adrian, luni seara (16 nov):** DA sau NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7; întâi `gpu i6` singur, apoi `gpu lant`);
(2) pe workstation, când Kronos eliberează placa (după C-119): un `gpu lant` (varianta 1, `os-302`) → **motivul lui I9** în jurnal; (3) noi, după oricare jurnal nou sau după DA: I9 picat cu motiv →
regulile `PROMOTE_CTX`; DA pe laptop → pasul 3 după §7. Fără jurnal nou și fără comandă nouă, nimic altceva pe driver. Regula 8: sesiunile 96 și 98 au avut pași (97 și 99 sunt opriri scurte,
nu eșecuri) — nu se aplică.

---
## Sesiunea 98 — 13 noiembrie 2026, ~13:25–13:55 (ora României), în cloud, FĂRĂ placă — **PRIMUL JURNAL DE PE LAPTOP (GA106) citit:** `gpu tur --trezire` a TRECUT pe ASUS TUF (os-301), 45 de fapte, 0 scrieri în registre; **`vbios.versiune` = exact șirul din Windows**; jurnalul pus în model (C-116 pasul 3, partea de citire)

Pornită de programare la 13:25. În hub, de la sesiunea 97 (07:45): **testul ASUS os-301 (Adrian, ~07:35–07:50)** — `rezultate/2026-11-13-laptop-asus-os301/`: `wifi identifica`, `gpu identifica`,
**`gpu tur --trezire` TREC**, `analiza` și `test tot` (6/7, doar rețeaua fără cablu); OS-ul a făcut `os-302` (P6-90: `analiza` refolosește faptele turului). **C-119** (Kronos, antrenament mare ≤72 h;
**Adrian plecat până luni seara, 16 nov** — placa workstation-ului e a lui Kronos non-stop, fără teste OS/GPU acolo); DECIZII 11:11: întâi GPU funcțional. **Nicio comandă nouă pentru cyber-gpu**, dar
**un jurnal nou de pe o placă** → sesiunea lucrează (regula din sesiunile 90–93). **Nimic de mai jos nu e rulat de noi pe laptop sau pe workstation** — am citit ce a rulat Adrian.

**Ce spune laptopul (OBSERVAT, `gpu-jurnal-003.txt` + poza `gpu-tur-trezire.jpg`; `docs/GA106_LAPTOP.md` §0c):** BOOT_0 `0xb76000a1` / BOOT_42 `0x176a1000` → GA106 consecvent; GFW `0xff` la prima
rundă; VBIOS valid prin PROM, **3 imagini** (PCI-AT `10de:2520`, două FWSEC `10de:2200`; **fără imagine EFI**, spre deosebire de workstation), BIT la 0x1b0 cu **aceleași 17 jetoane**;
**`vbios.versiune = 94.06.1e.00.23` = raportul UHL din Windows** → ordinea octeților jetonului 'i' (scrisă în sesiunea 96 „din memorie, de confirmat”) e **confirmată pe placă**, prima comparație
automată Windows ↔ Cyber Universe (C-117) a reușit; FWSEC: descriptor v3 la 0x2c834, **IMEM 0xe100** (workstation 0xe200), DMEM 0x800, 3 semnături, ucode_id 9 — altă construcție, același format,
parserul l-a citit neschimbat; siguranța `0x8241e0 = 3` (v2/s2 ca GA104); **VRAM 6144 MiB**; WPR2 coborât → `i6.trece = da`; **2 scrieri în Command (pornit, repus la 0000), 0 în registrele plăcii**.
Riscurile de laptop din §3 (placa lipsă / adormită, VBIOS doar prin ACPI `_ROM`) **nu s-au arătat**; sarcina `_ROM` nu e necesară. Stick-ul pe laptop: 6,1 ms/rând (fără încetinirea de ~1 s).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Modelul laptopului din jurnal | **`gpu_sim::observed_laptop`** (doar adăugări): cele 8 citiri BAR0 din jurnalul 003, așezarea VBIOS (3 imagini, BIT, jetonul 'i' cu versiunea observată), descriptorul FWSEC și tabela PMU la pozițiile observate, BAR3/BAR5 observate; ca la `observed` (workstation): registre, poziții, mărimi, ID-uri — **nu conținut de VBIOS** (cuvântul PROM `0xeb7faa55` nu e reprodus), nu firmware; `STILL_SIM` spune ce rămâne inventat | PASS (T128a, SIMULARE) |
| Comparația jurnal ↔ model | `board_compare`: jurnalul 003 întreg (24 de rânduri, copiat în test) + cele **39 de fapte transcrise din poză** (rândurile tăiate sus nu sunt ghicite) față de `run_tour_awake` pe model → **36 LA FEL, 0 DIFERIT, 1 diferit intenționat (cuvântul PROM), 0 doar pe placă**; aceleași 8 citiri BAR0 jurnalizate, în aceeași ordine; 2 scrieri în configurație, 0 în registre. `line_facts` citește acum și rândurile de pe stick (`gpu: bar0 r …`), nu doar din rapoartele OS | PASS (T128b, SIMULARE față de un jurnal OBSERVAT) |
| Proba inversă | același jurnal față de modelul workstation-ului → diferențe reale (imaginile VBIOS, FWSEC, VRAM, cip): modelul laptopului nu e workstation-ul cu alte ID-uri | PASS (T128c) |
| Documente | `GA106_LAPTOP.md` §0c (tabelul observat laptop ↔ workstation), §2/§3/§5 trecute de la „de citit” / „DEDUS” / „de confirmat” la OBSERVAT, **§7 lista de pregătire pentru pasul 3 (I6–I8 pe GA106), fără cod, până la DA**; TEST_MATRIX T128 a–d; PROVENANCE; nota pentru OS `integration/cyber-universe/os-301_laptop-tur-citit.md` (nimic de schimbat în OS; amănuntul „45 fapte” pe ecran față de 47 de rânduri `fapt` pe model) | scris — `214de94` |
| Compatibilitate OS | doar adăugări (modul nou în `gpu-sim`, o ramură în plus în `line_facts`); BAR5 al modelului `ga106_laptop_asus` = `0x4001` (observat; niciun test OS nu depindea de valoarea SIM `0x3001`) | PASS |
| Pe laptop / pe RTX 3070 Ti | — (nimic nou rulat de noi) | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **479 teste PASS** (4 ignorate; 475 → 479: +4), build no_std PASS. **CI VERDE pe `4ff043d`** (rularea 43419174124, 54 s). Copia C-34 la `4ff043d` (231 commit-uri, verificată).

**Ce NU s-a făcut, intenționat:** pasul 3 din C-116 (I6–I8 pe GA106 = primele scrieri în registrele laptopului) cere **DA-ul separat al lui Adrian** — nu există, Adrian e plecat până luni seara;
niciun rând de cod pentru el, doar lista §7. `Family::writes_allowed()` rămâne doar GA104.

**Următorul pas:** (1) **Adrian, luni seara:** DA sau NU pentru pasul 3 pe laptop (`GA106_LAPTOP.md` §7; întâi `gpu i6` singur, apoi `gpu lant`); (2) pe workstation, când se eliberează placa de la
Kronos (după C-119, ~luni): un `gpu lant` (varianta 1, `os-302`) → **motivul lui I9** în jurnal (`text motivul esecului`) — tot drumul critic GPU (DECIZII 13 nov 11:11); (3) noi, după oricare jurnal:
I9 picat cu motiv → regulile `PROMOTE_CTX`; DA pe laptop → pasul 3 după §7. Fără jurnal nou și fără comandă nouă, nimic altceva pe driver. Regula 8: sesiunile 96 și 98 au avut pași (97 oprire scurtă) — nu se aplică.

---
## Sesiunea 97 — 13 noiembrie 2026, ~07:25–07:45 (ora României), în cloud, FĂRĂ placă — oprire scurtă: nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă sau laptop; doar o notă de documentație (raportul UHL de energie confirmă „fără MUX”)

Pornită de programare la 07:25. În hub, de la sesiunea 96 (02:15): **C-118 W0 gata** (OS, `os-301`: `wifi identifica`; **`os-301` leagă deja `835f24d`** — P6-89, deci `vbios.versiune`
ajunge în `gpu vbios` și `analiza`), OS-ul în oprire scurtă (05:45, „os-301 așteaptă testul pe laptop”), Kronos stare 00:17. **Nicio comandă nouă pentru cyber-gpu** (C-116 pașii 1–2 gata, pasul 3
așteaptă jurnalul de pe laptop + DA; C-117 partea noastră gata). **Niciun jurnal nou** de pe workstation sau laptop. Nou în `rezultate/2026-11-11-laptop-asus-tuf/REZULTAT.md`: raportul UHL de
**stocare** (VMD, PM9A1 — nu ne privește) și de **energie** (13 nov 07:11): GPU 25,6 W / 61 °C în repaus (NVML), ventilator GPU 3100 RPM condus de EC, funcțiile ASUS de MUX/eGPU/limite de putere
**nesuportate** pe FX506HM → „fără MUX” devine OBSERVAT (până acum era dedus din anul modelului); dGPU activ. Nimic din asta nu cere cod în driver (nu atingem puterea, nici ventilatoarele).

Regula „fără jurnal nou nu se inventează lucru”: respectată — **niciun commit de cod**. Un singur rând de documentație: `GA106_LAPTOP.md` §0b (MUX observat, puterea/temperatura din raport).
Verificările de la pornire (`sh tools/check.sh`, Rust 1.97.0, ținta `x86_64-unknown-none` instalată): format, clippy `-D warnings`, **475 PASS** (4 ignorate), build no_std PASS; **CI VERDE pe `f4b012c`**
(rularea 43332410525, 48 s). Sursele publice (nouveau `base.c`, RM 570.144 `kernel_gsp_ga102.c`) **tot nu se pot reciti din cloud** (cererea de acces n-a primit răspuns) → rămân „de confirmat”:
ordinea octeților versiunii VBIOS și verificarea „RISC-V activ” din RM. Se confirmă cel mai cinstit pe placă: dacă `vbios.versiune` de pe laptop e exact `94.06.1e.00.23`, ordinea e bună.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificări la pornire | `tools/check.sh` complet, CI pe vârful ramurii | PASS (475, SIMULARE) |
| Documentație | `GA106_LAPTOP.md` §0b: „fără MUX” OBSERVAT (ASUS DSTS), puterea/temperatura/ventilatorul GPU din raportul de energie, cu nota că driverul nu le atinge | scris |
| Cod | — (nimic de făcut cinstit fără jurnal nou) | — |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

**Următorul pas:** neschimbat — (1) Adrian, pe laptop, cu stick-ul `os-301`: `gpu tur --trezire` + DA → jurnalul (BOOT_0 `0x176…`, GFW, VBIOS prin PROM + **`vbios.versiune = 94.06.1e.00.23`**,
FWSEC, VRAM ~6 GiB, WPR2); `wifi identifica` și `analiza` pentru OS; (2) pe workstation un `gpu lant` (varianta 1, `os-298`+) → motivul lui I9 pe stick; (3) noi, după jurnale: VBIOS gunoi → `_ROM`;
totul ca pe GA104 → pasul 3 din C-116 doar cu DA separat; I9 picat cu motiv → regulile `PROMOTE_CTX`. Fără jurnal nou și fără comandă nouă, nimic altceva pe driver.
Regula 8: sesiunile 95 și 96 au avut pași (97 e oprire scurtă, nu eșec) — nu se aplică.

---
## Sesiunea 96 — 13 noiembrie 2026, ~01:30–02:15 (ora României), în cloud, FĂRĂ placă — nicio comandă nouă pentru cyber-gpu; fapte noi din Windows (raportul UHL al laptopului) → un pas mic: **versiunea VBIOS din jetonul BIT 'i'** (`vbios.versiune`) + faptele UHL în modelul laptopului (SIMULARE)

Pornită de programare la 01:25. În hub, de la sesiunea 95 (21:40): **C-116 partea OS gata** (Release `os-298`: `gpu tur --trezire` pe laptop, GA106 doar-citire; leagă `6b6bb38`);
**C-117** (analizatorul UHL în OS — `analiza`, `os-299`/`os-300`, gata de sesiunea OS; placa NVIDIA intră prin turul nostru de citire, 0 scrieri); **C-118** (Wi-Fi AX201 — doar OS).
**Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă sau de pe laptop.** Nou pentru noi: `rezultate/2026-11-11-laptop-asus-tuf/REZULTAT.md` are acum **inventarul și raportul UHL din Windows**
(Adrian, 12 nov 22:14 / 23:03): RTX 3060 Laptop **rev A1, subsistem 1043:16F2, VBIOS 94.06.1E.00.23, 30 SM, L2 3 MiB, 6 GiB/192 biți, BAR1 8 GiB @0x6000000000, Gen4 x8 (x16 max), D3cold**.
Regula „fără jurnal nou nu se inventează lucru” citită cinstit: nu e jurnal de la driver, dar sunt **fapte OBSERVATE noi despre placa de test** și o idee a lui Adrian (C-117: „comparația Windows ↔
Cyber Universe pe același calculator = test automat de corectitudine”) → un singur pas mic care pregătește exact acea comparație, fără nicio scriere nouă. **Nimic de mai jos nu e rulat pe laptop sau pe workstation.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Versiunea VBIOS | `vbios::BiosVersion` (major.cip.minor.micro.patch), `VbiosLayout.version`, `read_bios_version` din jetonul BIT **'i' (0x69)**: 5 octeți la offset-ul jetonului (relativ la imaginea PCI-AT, ca la 0x70), ordinea nouveau (`base.c`, din memorie — **de confirmat**; sursa n-a putut fi recitită din cloud); sub 5 octeți sau jeton lipsă → `None`, nu ghicim. Turul C-54 (toate variantele) scrie **`vbios.versiune = 94.xx.xx.xx.xx`** sau „necitita …”. `matches_report("94.06.1E.00.23")` pentru compararea cu șirul din Windows. 5 citiri PROM în plus, 0 scrieri | PASS (T127a–c, SIMULARE) — `835f24d` |
| Faptele UHL în model | `gpu_sim::laptop` (ca `workstation.rs`): subsistem `1043:16f2`, rev A1, `VBIOS_VERSION`, 30 SM, L2, VRAM 6 GiB/192 biți, BAR1 @0x6000000000, gen4 x8/x16, D3cold, `VRAM_BUDGET_BYTES` (5,5 GB); `SimConfig::ga106_laptop_asus()` le folosește (subsistemul, revizia, baza BAR1 și legătura nu mai sunt SIM); `observed_rom` are jetonul 'i' cu versiunea din Windows a workstation-ului; `observed_rom_with_version` | PASS (T127d: turul trezit pe modelul laptopului arată `1043:16f2`, `gen4 x8 (max gen4 x16)`, `vbios.versiune = 94.06.1e.00.23`, 2 scrieri în configurație, 0 în registre) |
| Compatibilitate OS | doar adăugări (câmp nou în `VbiosLayout`, pe care OS-ul doar îl citește; `vbios_lines`/`fwsec::locate` neschimbate); OS-ul compilează neschimbat la `835f24d`. Nota: `integration/cyber-universe/C-117_vbios-versiune.md` (rând `versiune VBIOS` în `gpu vbios`, proprietate `vbios_version` MEASURED în `analiza`, compararea cu raportul Windows doar pe FX506HM) | PASS |
| Documente | `GA106_LAPTOP.md` §0b (faptele din Windows) + §5 (versiunea), TEST_MATRIX T127 a–e, PROVENANCE | scris — `900c9d7` |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **475 teste PASS** (4 ignorate; 472 → 475: +3), build no_std PASS. **CI VERDE pe `79fc5ae`** (rularea 43331815423, 56 s). Copia C-34 la `79fc5ae` (227 commit-uri, verificată).

**Ce așteptăm de pe plăci (prima comparație automată Windows ↔ Cyber Universe):** laptop (`gpu tur --trezire`, os-298+ legat la `835f24d`+): `vbios.versiune = 94.06.1e.00.23`;
workstation: `94.04.65.00.3e`. Dacă nu coincid → citirea noastră a ROM-ului e greșită sau PROM-ul arată altă imagine; dacă pe workstation apare „necitita” deși jetonul `0x69v2`
e observat → jetonul e mai scurt de 5 octeți → alternativa 'B' (0x42 BIOSDATA), abia atunci.

**Următorul pas:** neschimbat față de sesiunea 95 — (1) OS-ul leagă `835f24d`+ (opțional §Propunere din notă); (2) Adrian: pe laptop `gpu tur --trezire` + DA → jurnalul (BOOT_0 `0x176…`, GFW,
VBIOS prin PROM + **`vbios.versiune`**, FWSEC, VRAM ~6 GiB, WPR2); pe workstation un `gpu lant` cu stick-ul reparat (os-297+); (3) noi, după jurnale: VBIOS gunoi → `_ROM`; totul ca pe GA104 → pasul 3
din C-116 doar cu DA separat; I9 picat cu motiv → regulile `PROMOTE_CTX`. Fără jurnal nou și fără comandă nouă, nimic altceva pe driver. Regula 8: sesiunile 94–96 au avut pași — nu se aplică.

---
## Sesiunea 95 — 12 noiembrie 2026, ~21:00–21:40 (ora României), în cloud, FĂRĂ placă — **C-116 (nou, 20:57): laptopul ASUS TUF F15 (GA106) = a doua mașină de test** — pașii (1) și (2) în SIMULARE: recunoaștere GA106 doar-citire + „trezirea minimă” (Memory Space)

Pornită de programare la 21:00. În hub, de la sesiunea 94: **C-116** (Adrian, 20:57: „ne mutăm cu testele aici (pe laptop) și vor fi mult mai rapide; apoi facem GPU pentru placa asta”),
cu rezultatul OS-ului de pe laptop (`rezultate/2026-11-11-laptop-asus-tuf/REZULTAT.md`, os-295, 20:20–20:28): OS-ul pornește (C-109 rezolvat), NVIDIA **`10de:2520`** la 01:00.0,
**D0, Command 0x0000** (Memory Space oprit de firmware), BAR0 16 MiB @0x85000000, BAR1 8 GiB (ReBAR), BAR3 32 MiB; driverul (`49e6685`) a refuzat corect, **zero scrieri**.
Comanda nouă pentru cyber-gpu → sesiunea lucrează (C-116 preluat în hub la 21:00). **Nimic din ce e scris mai jos nu e rulat pe laptop sau pe workstation.**

**Ce s-a făcut (doar adăugări; `probe::level0`, `probe_config`, `run_tour`, lanțul — neschimbate, refuză laptopul ca înainte):**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-116 (1) recunoașterea GA106 doar-citire (repusă din `256a1f2`, sesiunea 77, adaptată) | `ids::{GA106_MODELS (12 ID-uri, sursa README 570.144), LAPTOP_DEVICE = 0x2520, Family, lookup_ga106, lookup_ampere}`, `boot::CHIP_GA106 = 0x176`; `probe::{probe_config_ampere, probe_mmio_family, level0_ampere, MEMORY_SPACE_OFF}` + `Candidate::memory_space_enabled()`; `read_tour::run_tour_ampere` (faptele `chip.familie`, `chip.scrieri = interzise …`); `SimConfig::ga106_laptop_asus()` din faptele de pe laptop, `SimMmio::ga106_bar0()`. **Nou față de sesiunea 77:** cu Memory Space oprit, `level0_ampere` **nu citește BAR0** (refuz numit) | PASS (T126a–d, SIMULARE) — `6623d3c` |
| C-116 (2) „trezirea minimă” | **`gpu_pci::mem_space`** (modelul `bus_master.rs`, D-013): `MemorySpacePermit`, `check_before_enable` (doar citiri: răspunde, antet tip 0, D0, BAR0 alocat, BAR-urile numite de ReBAR alocate), `enable_memory_space` (**o scriere** în Command, doar bitul 1; Bus Master/I/O neatinse; citit înapoi; deja pornit → 0 scrieri), `restore_memory_space` (repune valoarea veche; refuză dacă s-au schimbat alți biți). **`read_tour::run_tour_awake`**: pornește → turul C-54 → **repune întotdeauna** (și la eșec) → `Wake::{NotNeeded, EnabledAndRestored}`, faptul `pci.trezire` | PASS (T126e–g, SIMULARE) — `ccec8f9` |
| Siguranță | niciun registru GPU scris (testele numără `bar0.writes == 0`); 2 scrieri în configurație în total, placa rămâne cum a lăsat-o firmware-ul; `Family::writes_allowed()` = doar GA104 → I6+ pe laptop refuzat fără cod nou (pasul 3 din C-116 cere DA-ul separat) | PASS |
| Compatibilitate OS | doar adăugări; OS-ul compilează neschimbat la `ccec8f9`. Nota: `integration/cyber-universe/C-116_ga106-trezire.md` (propunerea: `gpu identifica`/`cauta`/`vbios` pe `_ampere`; `gpu tur` pe laptop cu `run_tour_awake` după DA, doar `gpu-scrie`) | PASS |
| Documente | `docs/GA106_LAPTOP.md` (reluare, §0 faptele de pe laptop, §6 trezirea), TEST_MATRIX T126 a–h, PROVENANCE | scris |
| Pe laptop / pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **472 teste PASS** (4 ignorate; 458 → 472: +14), build no_std PASS. **CI VERDE pe `6b6bb38`** (rularea 43288866245, 58 s).

**Regula „trei surse” pentru singura scriere nouă:** bitul Memory Space din Command = PCI Local Bus 3.0 §6.2.2; Linux `pci_enable_device` (citit ca specificație) îl pune pentru orice
placă înainte ca nouveau / nova-core / tinygrad să atingă BAR0. Nu e „pornirea plăcii”: nu schimbă energia, nu pornește DMA, nu atinge ACPI — doar deschide fereastra de citire.

**Următorul pas:** (1) OS-ul (C-116 partea lui): leagă `ccec8f9`+, `gpu identifica`/`cauta`/`vbios` pe `_ampere`, `gpu tur` pe laptop cu trezirea minimă după DA (doar `gpu-scrie`), modelul
din SMBIOS în `hw`; (2) Adrian: pe laptop, stick-ul de test, `gpu tur` + DA → `trimite` → primul jurnal de citire de pe GA106 (BOOT_0 `0x176…`, GFW, VBIOS prin PROM, FWSEC, VRAM, WPR2);
(3) noi, după jurnal: dacă VBIOS-ul prin PROM e gunoi → sarcina `_ROM` (ACPI); dacă totul e ca pe GA104 → pasul 3 din C-116 (I6–I8 pe GA106, cu `Family` în lanț) **doar cu DA-ul separat
al lui Adrian**; limita VRAM pe laptop sub ~5,5 GB (pasul 4). GA104 rămâne ținta principală (I9 așteaptă jurnalul cu motivul; C-113 stick-ul, OS). Regula 8: sesiunile 93–95 au avut pași — nu se aplică.

**21:25 — a doua pornire (manuală, din centrul de comandă, cu textul C-116):** hub-ul recitit — nimic nou după push-ul de la 21:22 (aceeași comandă C-116, deja la „pașii 1–2 gata”).
Pasul (3) (I6–I8 pe GA106) rămâne, cum scrie C-116, **după jurnalul de citire de pe laptop** și cu DA-ul separat — nu se începe acum. Niciun commit de cod; doar acest rând.

---
## Sesiunea 94 — 12 noiembrie 2026, ~19:25–20:00 (ora României), în cloud, FĂRĂ placă — jurnalele 011 (I7 ESEC la repetare) și 012 (Booter Unload 0x88) analizate; starea plăcii intră în jurnal după un I7 / Unload eșuat

Pornită de programare. În hub, de la sesiunea 93: **nicio comandă nouă pentru cyber-gpu** (C-112 Kronos; **C-113** și **C-114** sunt ale OS-ului: stick-ul FAT32 de 64 GB nu
poate adăuga al doilea rând, lentoarea de ~1 s/rând = probabil o așteptare cu limită în calea USB; un singur stick de test). Rămâneau de analizat din sesiunea 93 jurnalele
**011** și **012** → sesiunea lucrează. **Nimic din ce e scris mai jos nu e testat pe placă în afara jurnalelor citite.**

**Jurnalul 011 (OBSERVAT; `gpu lant` varianta 1, ~18:00, stick la ~1 s/rând):** `diff` fără marcaje de timp față de 010 pe primele 1500 de rânduri = **12 rânduri**: 4 adrese
RAM (LibOS `0x0a8bd000`, imaginea Booter, `GspFwWprMeta` `0x0a8ad000` — alocare diferită a OS-ului, valide) + rezultatul. **Scrierile în placă au fost identice, în aceeași ordine.**
Booter a terminat cu `MAILBOX0 = 0` (dovada: `FALCON_OS ← 570144` e scris în cod abia după), apoi așteptarea „RISC-V activ” a expirat (2 s): `GSP RISCV_CPUCTL = 0x10` — aceeași
valoare pe care 010 o arată la I8 **înainte** ca Booter să pornească nucleul (nepornit) → nu se poate spune dacă nucleul n-a pornit deloc sau a pornit și s-a oprit; `SCRATCH_14`
bitul 26 și `GSP MAILBOX0` ar fi spus, dar la I7 nu le citeam. Singurul lucru diferit: **timpul** (I6 → Booter 65 s în loc de 15; încărcarea Booter-ului 56 s în loc de 9, lentoarea
a început la rândul ~1440, în mijlocul ei). Cauza **nu se poate stabili**; nu e regresie de cod. Studiul: **`docs/os-295_ANALIZA_011_012.md`**.

**Jurnalul 012 (OBSERVAT; `gpu recupereaza`, C-103, ~18:13, cel mai probabil aceeași pornire):** WPR2 ridicat (regiunea din 011) → reset GSP, reset SEC2, Booter Unload
(40 192 B) → **`MAILBOX0 = 0x88`**, WPR2 rămâne. Codul **nu e publicat** (RM și nouveau doar îl tipăresc; tinygrad nu descarcă). Starea era una pe care niciun driver public
n-o rulează așa: GSP-RM nu pornise niciodată, iar RM la `kgspTeardown` rulează **FWSEC-SB** înainte de Booter Unload (noi nu, decizia C-103). Propunere (cere DA): FWSEC-SB
înainte — un program semnat în plus, doar în fereastră. Până atunci `gpu recupereaza` nu se mai încearcă; pornirea rece rămâne calea.

**Ce s-a făcut (un pas mic, pe calea „următorul jurnal să spună unde s-a oprit”):**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Starea plăcii după un I7 eșuat | `falcon::journal_i7_failure`: după Booter cu cod (`I7_FAIL_BOOTER_CODE`) sau Booter cu 0 + RISC-V neactiv (`I7_FAIL_RISCV_OFF`), în `booter_load_with` și `booter_load_dma_libos` (calea OS): `nota: I7: …; starea placii (doar citiri):` + **9 rânduri `valoare`** = `RESUME_STATE_READS` (7, C-102) + `I7_FAIL_EXTRA_READS` (`GSP RISCV_BCR_CTRL`, `GSP FALCON_OS`). Niciun registru nou, doar citiri | PASS (T125a, T125b, SIMULARE) |
| La fel după Booter Unload cu cod | `booter_unload`: după `MAILBOX0 (Booter a dat eroare)` → `UNLOAD_FAIL_STATE` + cele 9 rânduri | PASS (T125c, SIMULARE) |
| Limita „RISC-V activ” | `RISCV_ACTIVE_US` 2 s → **5 s** (nova, `GA104_INITIALIZATION.md` pasul 6 — cea mai lungă din sursele publice); RM/nouveau verifică imediat (din citirile anterioare; sursele RM n-au putut fi recitite din cloud azi — acces refuzat — marcat „de confirmat”) | PASS (T125d) |
| Compatibilitate OS | doar adăugări + valoarea `RISCV_ACTIVE_US`; OS-ul doar leagă `3404313`+ — nota `integration/cyber-universe/os-295_jurnalele-011-012.md` | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **458 teste PASS** (4 ignorate), build no_std PASS. Commit-uri: `85e0a34` (diagnoza), `3404313`
(limita 5 s), + documentele (`docs/os-295_ANALIZA_011_012.md`, TEST_MATRIX T125 a–d, COMPATIBILITATE_FIRMWARE rândul I7, PROVENANCE).

**Următorul pas:** (1) OS-ul: C-113 (stick-ul) înainte de orice test; apoi legarea `3404313`+ → Release; (2) un singur test pe placă, pornire rece → `gpu lant` → `trimite`;
dacă I7 pică: rândurile `valoare` de după `nota: I7:` (SCRATCH_14 bitul 26, GSP MAILBOX0); dacă I9 pică: `text motivul esecului`; (3) `gpu recupereaza` doar după decizia lui Adrian
despre FWSEC-SB. Fără jurnal nou, nimic altceva pe driver. Regula 8: sesiunile 93 și 94 au avut pași — nu se aplică.

---
## Sesiunea 93 — 12 noiembrie 2026, ~18:00–18:55 (ora României), în cloud, FĂRĂ placă — **os-295: I8 A TRECUT PE PLACĂ** (varianta 1); golden ok; I9 ESEC fără motiv în jurnal → motivul intră pe stick

Pornită de programare la 18:00; în hub, de la sesiunea 92: **C-111** (Adrian a venit la ~17:55 pentru testul cu variante; stick `os-295`, `os-289` nu mai există)
și **rezultatul `rezultate/2026-11-12-workstation-os295/REZULTAT.md`** + jurnalul **`gpu-jurnal-010.txt`** (2425 rânduri, cyber-gpu `49e6685`, `gpu lant --varianta 1`).
Nicio comandă nouă pentru cyber-gpu, dar un **jurnal nou de pe placă** → sesiunea lucrează (regula din sesiunile 90–92). Nimic din ce e scris mai jos nu e testat pe placă în afara jurnalului citit.

**Ce spune placa (OBSERVAT, `gpu-jurnal-010.txt`; `compara_variante 0x9c66000 gpu-jurnal-009.txt gpu-jurnal-010.txt`):**

| Pas | Pe RTX 3070 Ti, 12 nov ~17:48 |
|---|---|
| I8 (varianta 1 `rpc-inainte`: `SetSystemInfo` + `SetRegistry` + soneria la I7, înainte de Booter) | **`GSP_INIT_DONE rpc_result = 0x00000000`** după 11,17 s → **`pas i8-gsp-init: ok`**. Doar 2 NOCAT (os-283: 844): 1 ASSERT (`0x0132d3b2`), 1 ENGINE `NV_ERR_INVALID_DMA_SPECIFIER` „Display Subsystem / Display Engine”; 2 `UCODE_LIBOS_PRINT` (ENG_PMU). **Analiza din sesiunea 88 (`os-283_ANALIZA_ORDINE_RPC.md`) s-a confirmat; variantele 2–10 nu mai sunt necesare.** |
| I8e golden image | **`pas i8e-golden: ok`** — 11 mesaje RM (7 alocări + 4 comenzi) acceptate de GSP-RM, tabelele de pagini scrise în VRAM prin fereastra 0x1700. **Primele apeluri RM acceptate pe placă.** |
| I9 canal de lucru | **`pas i9-canal-lucru: ESEC`** după 11 sonerii: 10 mesaje acceptate (client, dispozitiv, subdispozitiv, VA space, `SET_PAGE_DIRECTORY`, TSG, context share, canal, compute, `PROMOTE_CTX` fizic); **al 11-lea, `PROMOTE_CTX` jumătatea virtuală, a eșuat — refuz sau timeout, NU SE ȘTIE**: motivul mergea doar pe ecran, și ecranul era înghețat. Marcajele de timp de pe stick sunt ora scrierii (13 ms/rând), nu ora evenimentului. |
| curățare | `bus-master-oprit: ok`, `tur-dupa: ok`; verdict „OPRIT CURAT la i9-canal-lucru”. |
| ecranul | înghețat la rândul 2274 (`SCRATCH_14 = 0x17100000`, exact la pornirea RISC-V-ului GSP); jurnalul a continuat ~9 s de evenimente. Ipoteză: GSP-RM a preluat afișajul (NOCAT „Display Engine”). Nu avem o setare publică, cu sursă, care să-l oprească — nu inventăm. |

Studiul: **`docs/os-295_ANALIZA_I9.md`**. Notificare trimisă lui Adrian pe telefon la 18:05 (rezumatul de mai sus). Corectură față de notificare: „refuz rapid” nu se poate
susține din marcajele de timp de pe stick — poate fi la fel de bine limita de 5 s.

**Ce s-a făcut (un pas mic, pe calea critică „următorul jurnal să spună DE CE”):**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Motivul pașilor eșuați în jurnal | `gpu_core::diag::Journal::push_text` (text lung în bucăți de 32 de octeți); `chain::run_chain_ready` scrie după `pas X: ESEC` rândul `text motivul esecului = "…"` (+ `(urmare)`), și pentru pașii opriți de o poartă. **OS-ul n-are nimic de schimbat** — leagă `45dfc77`+ | PASS (T124, T124b) |
| Mesajele GSP-RM sărite în timpul unui apel RM | `gsp::golden::QueueTransportBellKeep` (păstrează mesajele întregi, ≤ 64) + `golden::journal_skipped` (NOCAT decodat ca la I8, LibOS print, altele numite + `rpc_result`). `QueueTransportBell` neschimbat; pentru OS o schimbare opțională în `OsRm::call` | PASS (T124c, SIMULARE) |
| `variant_log` / `compara_variante` | citește motivul (`fail_reasons`, `fail_reason`), îl arată în tabel; jurnalele vechi: „fara motiv in jurnal (driver dinainte de 12 nov 2026; era doar pe ecran)” | PASS (T124d, T124e pe jurnalul real) |
| tinygrad `ip.py` (master, MIT, citit ca specificație) | `promote_ctx` pentru canalul de lucru: fizic `bInitialize=1, bNonmapped=1, physAttr=0x4`, apoi virtual (`gpuVirtAddr`, restul 0), `hObject` = canalul, `engineType` 1, buffere 0/1/2, promovarea imediat după alocarea obiectului compute — **codul nostru face același lucru**; diferența (dacă e refuz) e în ce promovăm, nu în formă | OBSERVAT (citire) |
| Compatibilitate OS | doar adăugări (`push_text`, `STEP_FAIL_REASON*`, `QueueTransportBellKeep`, `journal_skipped`, `VariantRun::fail_reasons`); `queue_call` (privat) primește închiderea pentru mesajele sărite; nicio scriere nouă în registre | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED (schimbările de azi) |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **455 teste PASS** (4 ignorate), build no_std PASS. Commit-uri: `45dfc77` (cod), + documentele.
Nota pentru OS: `integration/cyber-universe/os-295_i9-motiv-in-jurnal.md`. `docs/COMPATIBILITATE_FIRMWARE.md`: rândurile I8g, I8e, I9 cu rezultatul de pe placă.

**18:45 — a doua trecere (pornită manual din centrul de comandă, cu rezultatul os-295 și trei cereri):** (1) **varianta 1 implicită** — `variants::settings(None)` dă varianta 1 (`DEFAULT = 1`,
`default_variant()`), `Some(0)` refuzat; `Settings::journal(None)` scrie `numarul = 1`, `numele = "rpc-inainte"` + rândul nou `text varianta I8: aleasa = "implicita (fara --varianta)"`;
OS-ul doar leagă (textele „ca os-283” din `gpu_tur.rs` rămân de corectat de sesiunea OS — propunere în notă). (2) motivul exact al eșecului I9 în jurnal — făcut mai sus (`45dfc77`);
**repararea nu e clară** fără cod (forma mesajelor = tinygrad; nu ghicim). (3) afișajul: **nu există în sursele publice o setare „fără afișaj”** pentru GSP-RM; singura valoare cu sursă
despre rolul plăcii la afișaj e `GspSystemInfo.bIsPrimary` (tinygrad și nova trimit 0) → **varianta 11 `rpc-inainte+neprimar`** = varianta 1 + doar `bIsPrimary = 0`, ca probă (efectul
pe afișaj DEDUS, neprobat; în SIMULARE trece I8). `VARIANTS` are 11 intrări (numerele vechi neschimbate). T121/T122 extinse; 455 PASS; commit `e49ca76`, CI în curs.

**Următorul pas:** (1) OS-ul leagă `e49ca76`+ (opțional §2 din notă) → Release; (2) un singur test pe placă, `gpu lant --varianta 1`, `trimite` → în jurnal
`text motivul esecului = "…"` după `pas i9-canal-lucru: ESEC`; (3) cu motivul: cod `NV_STATUS` → `names` + regulile `PROMOTE_CTX` (ce promovăm: mărimi/aliniere,
VA space prin context share, `engineType`); timeout → tabelele de pagini / `SET_PAGE_DIRECTORY`. Fără jurnal nou, nimic altceva pe driver. Regula 8: sesiunile 90–92
au fost opriri scurte (așteptau placa), 93 a avut pași — nu se aplică.

---
## Sesiunea 92 — 12 noiembrie 2026, ~13:25–13:40 (ora României), în cloud, FĂRĂ placă — rularea de la 13:25: tot amânat (C-110), oprire scurtă (a treia la rând, așteaptă placa)

Pornită de programare. În hub, de la sesiunea 91: **nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă** (ultimul rămâne `gpu-jurnal-009.txt`, os-283).
C-110 rămâne în vigoare (placa e a lui Kronos azi; S103 și S104 ale lui Kronos sunt gata, S105 la noapte). OS-ul a publicat `os-293` (P6-80, mouse USB), `os-294` (P6-81,
`log mmio` — pasul 1 din P6-12, pornit de observația noastră despre registrele cu cache) și `os-295` (P6-82, testul `remote` în CI) — **nimic schimbat în partea GPU**,
toate leagă în continuare `49e6685`. **Nimic testat pe RTX 3070 Ti.**

**Fără pas nou pe driver** (regula: fără jurnal nou de pe placă nu se inventează lucru). Verificări:

| Verificare | Rezultat |
|---|---|
| CI GitHub pe `bc864e3` (documentul sesiunii 91) | VERDE (rularea 179, 43161718850, 59 s) |
| Codul driverului față de sesiunea 89 | neschimbat (`b1d91a0` = ultimul commit de cod; 451 PASS atunci; `tools/check.sh` nu s-a rerulat — nimic de reverificat) |
| Legarea OS (`cyber-universe` `ea5d9b3` = os-295, `kernel/Cargo.toml`) | toate cele 5 crate-uri la `rev = "49e6685"`; `49e6685` conține `20830f5` (variantele) → os-289…os-295 au toate cele 10 variante |
| Pe RTX 3070 Ti | NOT TESTED |

Niciun commit de cod; doar acest document. Copia din hub (C-34) se reface după commit-ul acestui document.

**Regula 8 (oprirea de siguranță), citită cinstit:** sesiunile 90, 91 și 92 n-au terminat niciun pas — dar nu pentru că s-ar fi împotmolit ceva, ci pentru că singurul pas
următor (testul cu variante) are nevoie de placă și Adrian a amânat venirea (C-110). Nu scriu „OPRIT: necesită analiza lui Adrian”, fiindcă nu e nimic de analizat; **starea
e „AȘTEAPTĂ PLACA”**: nicio sesiune nu începe lucru nou pe driver până nu apare în hub fie un jurnal nou de pe placă, fie o comandă nouă pentru cyber-gpu. Rulările programate
până atunci rămân opriri scurte (verificări + documentul de stare), ca aceasta. Dacă Adrian vrea altceva între timp (de ex. pregătiri fără placă), o spune prin centrul de comandă.

**Următorul pas:** neschimbat — când vine Adrian la workstation (data o anunță prin centrul de comandă): variantele de la 1 (`gpu lant --varianta N`, o pornire rece fiecare,
`trimite` după fiecare; stick = orice Release de la `os-289` încoace); apoi `compara_variante 0x9c66000 gpu-jurnal-009.txt <jurnalele noi>` → varianta care trece / ce diferă.
Dacă varianta 1 trece → I8e (golden) e primul apel RM pe placă. Dacă niciuna din 10 → comparația **stării plăcii** (`SEC2 CPUCTL`, `GSP MAILBOX0`, adresele DMA reale).

---
## Sesiunea 91 — 12 noiembrie 2026, ~07:25–07:40 (ora României), în cloud, FĂRĂ placă — rularea de la 07:25: testul cu variante s-a AMÂNAT (C-110), oprire scurtă

Pornită de programare. În hub, de la sesiunea 90: **C-110** (06:49, pentru Kronos) — Adrian: „Nu mai ajung azi la test, dă-i lui Kronos de muncă.” → **testul cu
variante (os-289/os-290, C-108) se amână** la următoarea venire a lui Adrian, anunțată prin centrul de comandă; placa e a lui Kronos toată ziua și la noapte.
**Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă** (ultimul rămâne `gpu-jurnal-009.txt`, os-283). **Nimic testat pe RTX 3070 Ti.**

**Fără pas nou pe driver** (regula: fără jurnal nou de pe placă nu se inventează lucru; ce urmează depinde de rezultatul variantelor). Verificări:

| Verificare | Rezultat |
|---|---|
| CI GitHub pe `fbc70e7` (documentul sesiunii 90) | VERDE (rularea 178, 43120530210, 91 s) |
| Codul driverului față de sesiunea 89 | neschimbat (`b1d91a0` = ultimul commit de cod; 451 PASS atunci) |
| Release-urile OS `os-289`/`os-290` | neschimbate, leagă `49e6685` (au cele 10 variante); OS-ul ține P6-80 pe `wip/` până după test |
| Pe RTX 3070 Ti | NOT TESTED |

Niciun commit de cod; doar acest document. Copia din hub (C-34) se reface după commit-ul acestui document.

**Următorul pas:** neschimbat — când vine Adrian la workstation (data o anunță prin centrul de comandă): variantele de la 1, o pornire rece fiecare, `trimite` după
fiecare; apoi `compara_variante 0x9c66000 gpu-jurnal-009.txt <jurnalele noi>` → varianta care trece / ce diferă. Dacă varianta 1 trece → I8e (golden) e primul
apel RM pe placă. Dacă niciuna din 10 → comparația **stării plăcii** (`SEC2 CPUCTL`, `GSP MAILBOX0`, adresele DMA reale). Regula 8: sesiunile 88 și 89 au avut pași;
90 și 91 sunt opriri scurte fără lucru de făcut (așteaptă placa) — nu se aplică încă; dacă și următoarea rulare e fără jurnal nou, rămâne tot oprire scurtă, nu lucru inventat.

---
## Sesiunea 90 — 12 noiembrie 2026, ~01:25–01:45 (ora României), în cloud, FĂRĂ placă — rularea de rezervă „GPU 01:25” din C-108: oprire scurtă, totul e pregătit pentru testul de la 07:00

Pornită de programare (rezerva „GPU 01:25” din C-108). În hub, de la sesiunea 89: **nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă**
(ultimul rămâne `gpu-jurnal-009.txt`, os-283). OS-ul a terminat partea lui: **Release `os-289`** (variantele, C-108, P6-78) și `os-290` (= os-289 + C-109, ceasul de pornire
pe ASUS TUF); P6-80 (mouse USB) stă pe `wip/P6-80` ca stick-ul de test să nu se schimbe înainte de joi. **Nimic testat pe RTX 3070 Ti.**

**Fără pas nou pe driver** (regula: fără jurnal nou de pe placă nu se inventează lucru). Doar verificări, toate PASS:

| Verificare | Rezultat |
|---|---|
| `sh tools/check.sh` pe `b1d91a0` (Rust 1.97.0, ținta `x86_64-unknown-none` reinstalată) | format, clippy `-D warnings`, **451 teste PASS** (4 ignorate), build no_std PASS |
| CI GitHub pe `b1d91a0` | VERDE (rularea 177, 43071432423) |
| Legarea OS (`cyber-universe` `39c7de9`, `kernel/Cargo.toml`) | toate cele 5 crate-uri la `rev = "49e6685"`; `49e6685` conține `20830f5` (variantele) — Release `os-289`/`os-290` are cele 10 variante |
| `compara_variante 0x9c66000 gpu-jurnal-009.txt 008 007` dintr-un checkout proaspăt | merge: 009 vs 008 — 2 rânduri (`SEC2 CPUCTL`, `GSP MAILBOX0`); 007 (format vechi) 47/3; „nicio varianta nu a trecut de I8 (din 3 jurnale)”; cod de ieșire 0 |
| Pe RTX 3070 Ti | NOT TESTED |

Niciun commit de cod; doar acest document. Copia din hub (C-34) rămâne la `b1d91a0` (nimic nou de copiat) — se reface după commit-ul acestui document.

**Următorul pas:** neschimbat față de sesiunea 89 — joi ~07:00 Adrian încearcă variantele de la 1 (o pornire rece fiecare, `trimite` după fiecare); după jurnale:
`compara_variante 0x9c66000 gpu-jurnal-009.txt <jurnalele noi>` → varianta care trece / ce diferă. Dacă varianta 1 trece → I8e (golden) e primul apel RM pe placă.
Dacă niciuna din 10 → comparația **stării plăcii** (`SEC2 CPUCTL`, `GSP MAILBOX0`, adresele DMA reale), nu a conținutului mesajelor. Regula 8: sesiunile 88, 89 au avut pași;
sesiunea 90 e oprire scurtă fără lucru de făcut — nu se aplică.

---
## Sesiunea 89 — 11 noiembrie 2026, ~19:25–19:55 (ora României), în cloud, FĂRĂ placă — rularea de 19:25 din C-108: partea GPU era gata; pregătirea citirii jurnalelor de joi (`compara_variante`)

Pornită de programare (rularea „GPU 19:25” din C-108). În hub: **nicio comandă nouă pentru cyber-gpu** (C-107, C-108 partea GPU `gata`; C-109 e pentru OS: laptopul
ASUS blocat după MADT; Lenovo i5 pornește, `gpu lant` refuză corect fără NVIDIA — zero scrieri). **OS-ul a legat deja variantele:** `cyber-universe` `028369a` (P6-78,
cyber-gpu `49e6685`, 13/13 scenarii), CI 43068236106 pornit 19:26 (ora RO), încă în lucru la 19:45 (pasul apt pe mașinile GitHub e lent azi; Release-ul vine din el).
**Nimic testat pe RTX 3070 Ti.**

**Verificarea legării din OS (citire de cod, `028369a`):** `gpu_i7::prepare` primește `Settings` + `SystemInfoInput`, folosește `encode_wpr_meta`/`encode_gsp_args`,
pune RPC-urile în coadă după `CpuQueues::init` când `init_rpcs_before_booter`; `booter` sună soneria înainte de `booter_load_dma_libos`; `gpu_i8::init` întreabă
`init_rpcs_ready_for_i8`; `chain(variant)` scrie `settings.journal(variant, &mut j)` imediat după deschiderea jurnalului de pe stick → rândurile variantei sunt
**primele** din `gpu-jurnal-NNN.txt`. Totul ca în nota `C-108_variante-i8.md`; nicio observație de trimis OS-ului.

**Ce s-a făcut (un pas mic pe calea critică „joi vin 5–10 jurnale”):** modulul `nvidia_ga104::variant_log` + unealta de pe gazdă `compara_variante` — citește
jurnalele variantelor și le pune într-un singur tabel față de referința os-283 (comparația pe care sesiunile 87–88 au făcut-o de mână cu `diff`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `variant_log` (nou, text, fără placă) | `read` (varianta, numele, commit-ul, setările, pașii, NOCAT prin `nocat_log`), `Outcome` (`PassedI8` doar cu `pas i8-gsp-init: ok`), `strip_prefix`, `is_noise`, `compare` (multiset de rânduri cu sens: doar în referință / doar aici, cu `xN`), `Table` (ordonat după variantă, concluzia) | PASS (T123 a–d) |
| `compara_variante` (exemplu) | `<GspFwWprMeta> <referinta> <jurnale>...` → tabelul + verdictele lanțului (`check_chain_journal_for`) + cod de ieșire 0/3/2 | PASS |
| Pe jurnalele reale (os-279, os-280, os-283) | 008 față de 009: **2 rânduri diferite** — `SEC2 CPUCTL` 0x10 vs 0x20 și `GSP MAILBOX0` 0xcb vs 0 (citiri ale stării plăcii la același moment; sesiunea 88 scrisese „identic” — diff-ul de mână le omisese; nu schimbă concluzia: același 0x59, aceleași 844/16); 007 (format vechi): 48/4 rânduri | OBSERVAT (text) |
| T123d | jurnalul ferestrei complete SIMULATE (varianta 1) poartă acum rândurile variantei la început, ca în OS; cu prefixul OS-ului e citit înapoi: varianta 1, 7 setări, I8 trecut; față de forma os-283 doar cele 3 rânduri ale refuzului | PASS (SIMULARE) |
| Compatibilitate OS | doar adăugări (modul + exemplu); codul driverului neschimbat, nicio scriere nouă în registre | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **451 teste PASS** (4 ignorate), build no_std PASS.
Commit-uri: `c234aaf` (modul + unealtă), `96a3a68` (T123d), + documentele. Nota pentru joi în `integration/cyber-universe/C-108_variante-i8.md` (secțiunea de la final).

**Următorul pas:** (1) CI-ul OS 43068236106 verde → Release (OS-ul scrie procedura în `stare/cyber-universe.md`); dacă CI-ul pică/atârnă, re-rularea e a sesiunii OS.
(2) Joi ~07:00: Adrian încearcă variantele de la 1; după `trimite`: `compara_variante 0x9c66000 gpu-jurnal-009.txt <noile jurnale>` → varianta care trece / ce diferă.
(3) Dacă varianta 1 trece: I8e (golden) e primul apel RM pe placă — se citește jurnalul lui. Dacă niciuna: următoarea comparație e **starea plăcii** (adresele DMA
reale, `SEC2 CPUCTL`/`MAILBOX0` de mai sus), nu conținutul mesajelor. Regula 8: sesiunile 87, 88, 89 au avut pași — nu se aplică.

---
## Sesiunea 88 — 11 noiembrie 2026, ~17:30–18:20 (ora României), în cloud, FĂRĂ placă — os-283: `bDmemStack` nu era cauza; ordinea RPC-urilor de pornire; C-108 (10 variante pentru joi)

Pornită de programare. În hub: rezultatul **os-283** (`rezultate/2026-11-11-workstation-os283/REZULTAT.md`, jurnalul `gpu-jurnal-009.txt`, 2438 rânduri) și
comanda nouă **C-108** (17:33, urgent pentru joi 12 nov ~07:00: 5–10 variante de setări I8 pe același stick, `gpu lant --varianta N`; OS-ul a preluat partea lui, P6-78).
**Nimic testat pe RTX 3070 Ti.**

**Ce spune jurnalul (OBSERVAT):** `gpu-jurnal-009.txt` (cyber-gpu `2bbd0b3`, `bDmemStack = 1`) e **identic** cu `gpu-jurnal-008.txt` (os-280) în afara marcajelor
de timp: aceleași 844 de asserturi, aceleași adrese, `GSP_INIT_DONE 0x59`. → `bDmemStack` **nu** era cauza. Soneria I8 (`0x110c00 ← 0`) vine la `100.284`,
Booter pornise GSP-RM la `99.908` → `SetSystemInfo` + `SetRegistry` intrau în coadă **≈ 0,3–0,4 s după pornirea GSP-RM**.

**Ce fac cele patru drivere (SPECIFICAȚIE, surse citite din clone parțiale în sesiune):** RM 570.144 (`kgspQueueAsyncInitRpcs`: „RPCs … that GSP-RM will process in
early boot **before OBJGPU is created**”; `kernel_gsp_gh100.c`: „GSP-RM **may skip these RPCs if not sent in time**”), nouveau (`r535_gsp_oneinit`), tinygrad
(`init_sw`: „Prefill cmd queue with info for gsp to start”), nova-core (`Gsp::boot`) — **toate pun cele două RPC-uri și soneria în coadă ÎNAINTE de Booter**.
**DEDUS:** GSP-RM citește coada o dată, la pornirea timpurie; fără `SetSystemInfo` își face OBJGPU fără BAR-uri/ID-uri → asserturile în lanț, apoi
`NV_ERR_OPERATING_SYSTEM`; mesajele noastre sosesc prea târziu. Se potrivește cu jurnalul identic de la os-278 la os-283 indiferent de conținut.
Studiul: `docs/os-283_ANALIZA_ORDINE_RPC.md`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| **C-108**: `gsp::variants` (nou) | `Settings` (ordinea RPC-urilor, `sysinfo::Options`, `RMDevidCheckIgnore`, `GspFwWprMeta.flags`, `bDmemStack`) + **10 variante** numerotate, cu nume, „ce schimbă” (ro) și sursa: 1 `rpc-inainte` (doar ordinea, cea mai probabilă); 2 +set nova; 3 +set tinygrad; 4 +set nouveau; 5 +CLOCK_BOOST; 6 +bIsPassthru; 7 +RMDevidCheckIgnore; 8 +stiva LibOS; 9–10 ordinea veche + seturile tinygrad/nova. `list`, `get`, `settings`, `encode_*`, `queue_init_rpcs`, `init_rpcs_ready_for_i8`, `journal` (valorile trimise, în jurnal) | PASS (T121 a–d) |
| Încodatoarele | `sysinfo::Options` + `encode_with` (`bIsPassthru` la 840, verificat cu bindgen), `registry::boot_entries_with`, `wpr_meta::encode_with_flags`, `libos::encode_gsp_args_with`, `CpuQueues::rpcs_sent` — doar adăugări, funcțiile vechi dau exact ce dădeau | PASS |
| Modelul pornirii timpurii (SIMULARE) | `SimGsp::start_early_boot` consumă ce e în coadă când „pornește” GSP-RM; `init_done_result` = 0x59 dacă lipsesc cele două RPC-uri. **T122:** ordinea os-283 → `GSP_INIT_DONE 0x59` ca pe placă; varianta 1 → 0; 1–8 trec, 9–10 nu | PASS (SIMULARE; modelul e după sursele RM, nu după placă) |
| Lanțul complet de test | rulează în ordinea variantei 1 (RPC-urile + soneria la I7, înainte de resetul GSP); `i6_log::check_i7_libos` acceptă soneria ca prima scriere a I7 (deci și `verifica_jurnal_lant` pe jurnalul de joi) | PASS |
| Nota pentru OS | `integration/cyber-universe/C-108_variante-i8.md`: funcțiile, schimbările în `gpu_i7`/`gpu_i8`, `gpu variante`, procedura | scris |
| Compatibilitate OS | doar adăugări; `encode`/`boot_entries`/`encode_gsp_args` neschimbate ca semnătură și valori | PASS |
| Conținutul celor 2 `UCODE_LIBOS_PRINT` | deja în jurnal din `d3c5351` (os-283 rula `2bbd0b3`, fără; os-284+ îl are) | — |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **445 teste PASS** (4 ignorate), build no_std PASS.
Commit-uri: `20830f5` (cod), + documentele. Surse în `docs/PROVENANCE.md`; riscuri în `docs/RISKS.md` (2 rânduri); `docs/COMPATIBILITATE_FIRMWARE.md` rândul I8g.

**Următorul pas:** (1) OS-ul leagă `20830f5` (sau mai nou), face `gpu variante` + `gpu lant --varianta N` (P6-78, nota de mai sus) → Release înainte de joi 06:00.
(2) Joi: Adrian încearcă variantele în ordine, de la 1; reușita = `rpc_result = 0x00000000` și lanțul trece la I8e. (3) Jurnalele vin în hub; `verifica_jurnal_lant`
pe fiecare. Dacă varianta 1 trece, variantele 2–10 nu mai sunt necesare; dacă nu trece niciuna, următoarea comparație e starea plăcii/memoriei (adresele DMA reale),
nu conținutul mesajelor. Regula 8: sesiunile 86, 87, 88 au avut pași — nu se aplică.

**18:25 (ora României), a doua trecere a sesiunii 88 (pornită manual din centrul de comandă, cu rezultatul os-283 ca mesaj):** cererea — comparația „trei surse” pe tot ce
primește GSP-RM la prima pornire, ordinea RPC-urilor, hex-ul celor 2 `UCODE_LIBOS_PRINT`, valorile trimise în jurnal — e acoperită de lucrul de mai sus (`gsp::variants`,
`Settings::journal`, conținutul jurnalelor PMU din `d3c5351`). În hub nu e nimic nou pentru cyber-gpu (C-109 e pentru OS: laptopul ASUS blocat după MADT). Niciun pas nou;
CI verde pe `6611c27` (rularea 175). Se așteaptă legarea în OS (P6-78) și jurnalele de joi.

---
## Sesiunea 87 — 11 noiembrie 2026, ~14:25–15:20 (ora României), în cloud, FĂRĂ placă — jurnalul os-280 citit; comparația „trei surse” (C-107); `bDmemStack = 1` = candidatul pentru 0x59

Pornită de programare. În hub: jurnalul testului **os-280** (`rezultate/os-automat/2026-11-11/gpu-jurnal-008.txt`, 2438 rânduri, trimis singur de OS cu `trimite`;
`rezultate/2026-11-11-workstation-os280/REZULTAT.md`), decizia nouă **„trei surse”** (DECIZII 14:41) și comanda **C-107** (14:39: compară și cu tinygrad, nouveau, nova) —
exact lucrul făcut aici. Release-ul `os-281` (14:39) are codul vechi (`bcc314e`). **Nimic testat pe RTX 3070 Ti.**

**Ce spune jurnalul (OBSERVAT, `verifica_jurnal_lant … 0x9c66000`):** I6, I7, cele 420 de comenzi ale secvențiatorului trec; `GSP_INIT_DONE` cu `rpc_result 0x59`
(`NV_ERR_OPERATING_SYSTEM`), ca la os-279. **844 de înregistrări NOCAT, toate ASSERT, toate ÎNAINTE de cererea secvențiatorului, toate cu adrese diferite**
(16 jurnalizate: `0x019ef3c6 … 0x019f0060`, crescătoare, 38–100 de octeți una de alta), `linia 0`, stiva goală, `count 1`; 2 jurnale PMU (16 și 24 B) chiar înainte de
`GSP_INIT_DONE`. **Ce înseamnă (SPECIFICAȚIE `nvassert.c`, `journal.c`):** pe GSP asserturile se raportează fără linie (`NV_RM_ASSERT_UNKNOWN_LINE_NUM` = 0) și cu adresa
de întoarcere → adrese diferite crescătoare = locuri de apel diferite dintr-o porțiune lungă de cod, nu o buclă; codul `NV_STATUS` al unui `NV_ASSERT_OK` nu intră în NOCAT.
**nouveau r570 ignoră implicit înregistrările NOCAT** (`r570_gsp_drop_post_nocat_record`) → ele apar și pe porniri bune → DEDUS: probabil zgomot, nu cauza.

**Comparația câmp cu câmp (`docs/os-280_ANALIZA_0x59.md` §3)** — ce trimitem noi față de RM 570.144, nouveau r570, tinygrad și nova-core (toate pornesc GSP-RM 570):
`GspSystemInfo`, registrul, regiunile LibOS, `GspFwWprMeta` (așezare, heap 127 MiB = formula RM/nouveau/nova), `GSP_ARGUMENTS_CACHED` — **o singură diferență față de
toate patru: `bDmemStack`** (ele 1 = stiva sarcinii RM în DMEM; noi 0 = „stiva LibOS”, varianta pe care RM o alege doar la cerere prin `RmGspStackPlacement=1`).
`NV_ERR_OPERATING_SYSTEM` e codul generic al stratului LibOS. Diferențe care **nu** contează (alte drivere merg la fel ca noi): ACPI zero (tinygrad, nova), `flags` 0
(nouveau, tinygrad, nova), 2 chei de registru (RM, tinygrad), `bIsPassthru 0` (nova).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `gsp::libos::encode_gsp_args` | `bDmemStack = 1` (octetul 48, `B_DMEM_STACK_OFF`, verificat cu bindgen în `tests/rm570_crosscheck.rs`); restul structurii neschimbat | PASS (SIMULARE) |
| `docs/os-280_ANALIZA_0x59.md` | faptele din jurnal, forma asserturilor, tabelul celor patru surse, decizia, lista pentru os-282 | scris |
| `integration/cyber-universe/os-280_bdmemstack.md` | nota pentru OS: nimic de schimbat în OS, doar legarea + Release `os-282` | scris |
| `docs/PROVENANCE.md`, `docs/RISKS.md`, `docs/COMPATIBILITATE_FIRMWARE.md` | sursele citite (RM, nouveau, tinygrad, nova — nimic copiat), riscul „0x59 rămâne”, rândul I5e | scris |
| Compatibilitate OS | aceeași semnătură `encode_gsp_args`; OS-ul (`gpu_i7.rs`) o folosește deja → efectul vine la legarea commit-ului nou | PASS |
| `UCODE_LIBOS_PRINT` (cerut 15:00, „C-102 continuare 2”) | conținutul bufferului PMU jurnalizat **ca atare** (cuvinte LE, până la 64 de octeți; `nocat::LibosPrint::buf`), citit înapoi de `nocat_log` și tipărit de `verifica_jurnal_lant` (`continut #n …`); nedecodat | PASS (SIMULARE, T120 extins) |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **440 teste PASS** (4 ignorate), build no_std PASS. Commit-uri `b3ac503`, `2bbd0b3` și cel cu conținutul LibOS.
**DEDUS, neprobat:** că `bDmemStack = 0` e cauza lui 0x59 — se vede la `gpu lant` cu os-282 (`rpc_result = 0` → I8e începe; altfel același 0x59, și atunci conținutul mesajelor
noastre nu mai diferă de nova/nouveau → se caută ordinea/momentul și starea plăcii; rezerve, câte una pe rulare: `bIsPassthru = 1`, `CLOCK_BOOST`, `RMDevidCheckIgnore`).

**Următorul pas:** (1) OS-ul leagă `b3ac503` (sau mai nou) → Release `os-282` → `gpu lant` (pornire rece; cu Adrian de față sau prin bucla C-104/C-105 când o aprobă).
(2) Dacă `rpc_result = 0`: lanțul merge în I8e (golden) — primul apel RM pe placă; se citește jurnalul. (3) Dacă `0x59` rămâne: vezi mai sus. Fără jurnal nou, niciun pas nou pe driver.
Regula 8: sesiunile 85, 86, 87 au avut pași — nu se aplică.

---
## Sesiunea 86 — 11 noiembrie 2026, ~13:26–13:45 (ora României), în cloud, FĂRĂ placă — pregătirea analizei jurnalului os-280 (rezumatul NOCAT)

Pornită de programare, la 13:26, imediat după sesiunea 85. **Nimic nou în hub pentru cyber-gpu:** nicio comandă nouă (C-103 `gata` partea GPU; C-104 e pentru OS),
niciun jurnal nou de pe placă (ultimul: `os-279`, analizat în sesiunea 85), Release-ul `os-280` încă nu există (ultimul: `os-279`, 11:48) — sesiunea OS nu a trecut
încă de la 11:58. Codul sesiunii 85 verificat: `sh tools/check.sh` pe `bcc314e` → 437 PASS, CI GitHub verde (rulările 165–168). **Nimic testat pe RTX 3070 Ti.**

**Ce s-a făcut (un pas mic, pe calea critică „se citesc rândurile NOCAT”):** jurnalul `os-280` va avea până la 20 de blocuri NOCAT de ~10 rânduri fiecare, printre ~3000
de rânduri. Ca analiza să fie imediată când apare, unealta de pe gazdă `verifica_jurnal_lant` tipărește acum și un **rezumat NOCAT** (modul nou `gsp::nocat_log`, doar text,
nu atinge placa): câte înregistrări a primit driverul, câte feluri, câte jurnale LibOS; înregistrările jurnalizate în întregime grupate pe fel (asserturi cu adresă + linie + stivă +
`count`, erori cu codul și numele `NV_STATUS`, sursă, subsistem, motor), cele mai dese întâi, și dacă au venit **înainte sau după cererea secvențiatorului**; rezultatul
`GSP_INIT_DONE` cu numele codului și rândul „eroarea vine din …”. Citește și formatul vechi (os-279: mesaje „numite, dar nedecodate”), ca cele două rulări să se poată compara.
Nu spune nimic ce nu e în jurnal; nicio presupunere despre cauza lui `0x59`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `gsp::nocat_log` (nou) | `digest(text)` → `NocatDigest` (`records`, `kinds()`, `before_after_sequencer()`, rezumatul, `init_done_result`/`init_done_name`, `error_origin`) + `Display` în română | PASS |
| T120 | jurnalul produs de driver în SIMULARE (asserturi + ENGINE înainte/după secvențiator, LibOS, `INIT_DONE 0x59`), tipărit cu prefixul OS-ului și citit înapoi: toate cifrele și textele regăsite | PASS (SIMULARE) |
| T120b | formatul vechi (843 × `0x1020`, 2 × `0x100c`) numărat; jurnal fără I8 → „niciun rand” | PASS |
| `verifica_jurnal_lant` | tipărește rezumatul când există rânduri; pe `gpu-jurnal-007.txt` (os-279): același verdict „OPRIT CURAT la i8-gsp-init” + „843 mesaje 0x1020 … nedecodate / rpc_result 0x59 / eroarea vine din GSP_INIT_DONE” | PASS |
| Compatibilitate OS | doar adăugări (modul nou + unealta de pe gazdă); codul driverului neschimbat, nicio scriere nouă în registre; OS-ul nu are nimic de legat | PASS |
| CI GitHub | rularea 169 pe `a669387` (13:40, 55 s) | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **440 teste PASS** (4 ignorate), build no_std PASS.
Hub: `stare/cyber-gpu.md`, `jurnal/cyber-gpu.md`; copia C-34 reîmprospătată la `a669387` (clonă completă, 198 commit-uri, `git bundle verify` OK, fără firmware).

**Următorul pas:** neschimbat față de sesiunea 85 — (1) OS-ul leagă `364ece2` (sau mai nou), Release `os-280`, `gpu lant` cu Adrian de față; jurnalul în `rezultate/`;
`verifica_jurnal_lant <jurnal> 0x9c66000` dă acum direct rezumatul NOCAT → de acolo se vede ce îi lipsește lui GSP-RM și se repară. (2) C-103 pe placă (`gpu recupereaza`, OS).
Fără jurnal nou, niciun pas nou pe driver. Regula 8: sesiunile 84, 85, 86 au avut pași — nu se aplică.

---
## Sesiunea 85 — 11 noiembrie 2026, ~12:28–13:30 (ora României), în cloud, FĂRĂ placă — după os-279: GSP-RM pornește, dar refuză inițializarea (0x59); C-103 (WPR2 coborât fără repornire) în SIMULARE

Pornită de programare. În hub a apărut jurnalul testului cu `os-279` (`rezultate/2026-11-11-workstation-os279/`, `gpu-jurnal-007.txt`, 3145 rânduri, 12:20) —
exact ce aștepta sesiunea 84. Nicio comandă nouă pentru cyber-gpu (C-102 e `gata` la ambele proiecte); lucrul de aici e **continuarea C-102** cerută de
„Următorul pas” al sesiunii 84 („abia atunci se poate repara ce e 0x59”).

**Ce spune jurnalul (OBSERVAT):** I6 + I7 trec (a 6-a oară), toate cele 420 de comenzi ale secvențiatorului trec; la `#419 CORE_RESUME` rândurile noi `valoare …`
arată că Booter-ul **a rulat de-adevăratelea** (SCRATCH_14 `0x13100000` → `0x17100000`, bitul 26 pus abia după `0x840130 ← 2`; SEC2 MAILBOX0 = 0), GSP RISC-V
activ (`0x80`). Apoi: **„I8: eroarea vine din GSP_INIT_DONE”, `rpc_result = 0x59` = `NV_ERR_OPERATING_SYSTEM`** — GSP-RM a pornit și a răspuns, dar spune că
inițializarea lui a eșuat (driverul NVIDIA citește același câmp la fel, `kgspWaitForRmInitDone_IMPL`). Înainte: **843 de mesaje `0x1020`** (cele mai multe
înainte de secvențiator) și **2 × `0x100c`**, pe care jurnalul le număra, dar nu le citea. Varianta „pointer în afara cozii” (T114) e **exclusă**.

**Ce sunt mesajele (DEDUS din antetele MIT 570.144):** `0x1020` = `GSP_POST_NOCAT_RECORD` — o înregistrare de diagnostic pe care RM-ul de pe GSP o trimite
driverului (`recType` BUGCHECK/ENGINE/TDR/RC/ASSERT, `source`, `subsystem`, `errorCode`, `faultingEngine`, `diagBuffer`; la ASSERT: adresa + linia și stiva de
apeluri, `journal.c`); 843 de astfel de înregistrări = RM-ul de pe GSP s-a plâns de 843 de ori în timpul propriei inițializări. `0x100c` = `UCODE_LIBOS_PRINT`
— jurnalul PMU-ului în format LibOS binar (nu-l decodăm: ar cere simbolurile firmware-ului). **Cauza lui 0x59 nu se poate spune încă**: e în conținutul
celor 843 de înregistrări, pe care jurnalul vechi nu l-a scris. O „reparație” a parametrilor acum ar fi inventată.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `nvidia-rm570::names` (generat, `tools/gen-rm570/gen_names.py`) | 143 coduri `NV_STATUS` cu descrierea NVIDIA, 228 funcții RPC, 36 evenimente, din `nvstatuscodes.h` + `rpc_global_enums.h` (MIT); `status_name`, `status_text`, `rpc_name` | PASS |
| `Event::Text` (nou, `gpu-core`) | rând `text <nume> = "..."` (≤ 32 de octeți, tăiat la NUL, neafișabilele → `.`); adăugare compatibilă | PASS |
| `gsp::nocat` (nou) | `NocatRecord` (offset-urile `ctrl2080nvd.h`, verificate cu `offsetof()` în C), ASSERT ca în `journal.c` (adresă + linie, stiva de 10 apeluri, `count`), `LibosPrint` | PASS (T117) |
| `wait_init_done` | fiecare `GSP_POST_NOCAT_RECORD` decodat: primele 4 + fiecare fel nou (≤ 16) în jurnal, restul numărate (felurile peste limită numărate separat); `UCODE_LIBOS_PRINT`: descriptor + mărime; orice alt mesaj: număr **și nume**; `rpc_result` cu numele `NV_STATUS`; rezumat la orice sfârșit (total, NOCAT, feluri, LibOS) | PASS (SIMULARE, T116; T113/T114 actualizate) |
| `verifica_jurnal_lant` | pe `gpu-jurnal-007.txt` (WprMeta `0x9c66000`): „OPRIT CURAT la i8-gsp-init”, I8 326 scrieri + 1 sonerie; cu rândurile noi adăugate artificial: același verdict | PASS |
| Compatibilitate OS | doar adăugări (`Event::Text`, `TEXT_LEN`, `nvidia_rm570::names` + 3 funcții, `gsp::nocat`, `event::GSP_POST_NOCAT_RECORD`, `rpc::name`, câmpuri noi în `InitLog`); nicio scriere nouă în registre | PASS |
| CI GitHub | rulările pe `93d530c` (10:48 UTC, 56 s), `d84e331`, `5cfe523` | PASS |
| **C-103** (nou în hub la 12:35, preluat 13:20): studiu `docs/C-103_RESET_PLACA.md` | calea publică de a coborî WPR2 fără repornire = **Booter Unload** (RM `kgspExecuteBooterUnloadIfNeeded_TU102`: reset SEC2, mailbox 0xFF/0xFF, mailbox0 = 0, WPR2 HI = 0); fișierul `booter_unload-570.144.bin` e deja pe stick; FLR probabil neanunțat (se citește), SBR pe root-port = rezervă (OS), D3hot nu resetează dacă `No_Soft_Reset` = 1 | scris |
| C-103 pasul 2: `falcon::booter_unload[_dma]` + `gpu-sim` (`SimUcode::BooterUnload`, `SimFault::Wpr2Stuck`) | reset GSP → reset SEC2 → Booter Unload → mailbox0 → WPR2 citit 0; apoi **I6 rulează din nou în aceeași „pornire”**; WPR2 jos → sărit (ca RM); erori numite | PASS (SIMULARE, T118) |
| C-103 pasul 1 cod: `gpu_pci::caps::reset_capabilities` | FLR / `No_Soft_Reset` / D-state / PME D3cold, doar citiri, `summary()` pentru `raport` | PASS (T119) |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **437 teste PASS** (4 ignorate), build no_std PASS.
Note pentru OS: `integration/cyber-universe/os-279_nocat-decodat.md` (0x59), `integration/cyber-universe/C-103_gpu-recupereaza.md`. Surse în `docs/PROVENANCE.md`;
riscuri în `docs/RISKS.md` (B10 + 2 rânduri). Hub: `stare/cyber-gpu.md`, `jurnal/cyber-gpu.md`, C-102 (completare), C-103 (`preluat` → partea GPU gata în SIMULARE).

**Următorul pas:** (1) OS-ul leagă `364ece2` (sau mai nou), Release `os-280`, `gpu lant` cu Adrian de față (I8 se va opri probabil tot la 0x59 — important e jurnalul):
se citesc rândurile `NOCAT` (`text NOCAT: source`, `recType`, adresa + linia asserturilor sau `errorCode` cu numele `NV_STATUS`, `subsystem`) și rezumatul; abia atunci se
vede ce îi lipsește lui GSP-RM și se repară. (2) C-103 pe placă: `gpu recupereaza` (OS) după un lanț oprit la I8 — dacă WPR2 citește 0 după Booter Unload, a doua
încercare se face fără cablul scos. Niciun pas nou fără jurnal.

---
## Sesiunea 84 — 11 noiembrie 2026, ~10:28–10:52 (ora României), în cloud, FĂRĂ placă — C-102 URGENT: I8 „eroare hardware 0x59” la os-278

Pornită de programare. **Oprirea de siguranță (regula 8) s-a ridicat**: în hub au apărut și jurnalul testului cu `os-278` (`rezultate/2026-11-11-workstation-os278/`,
`gpu-jurnal-006.txt`, 2274 rânduri), și o comandă nouă, **C-102** (10:22, urgent, Adrian la workstation până ~12:15–12:30). Preluat 10:30.

**Ce spune jurnalul (OBSERVAT):** I6 + I7 trec (a 5-a oară); **toate cele 420 de comenzi ale secvențiatorului trec**, inclusiv `#419 CORE_RESUME` pe calea C-99:
`0x840130 ← 2` (SEC2 prin CPUCTL_ALIAS) → „SEC2 (Booter) gata: răspuns după 2 µs” → `0x110080 ← 0x0008b320` → „GSP RISC-V activ: răspuns după 2 µs”; nu există rândul
„I8 secventiator: comanda de mai jos s-a oprit”, deci eroarea **nu e din secvențiator**. ~150 ms mai târziu: „eroare hardware 0x59”. 1777 scrieri (1776 + alias).

**Analiza (DEDUS din codul nostru + sursele publice MIT):** după secvențiator, `0x59` poate veni din exact două locuri: (1) `GSP_INIT_DONE` cu `rpc_result = 0x59` —
în `nvstatuscodes.h` 570.144 `0x59` = **`NV_ERR_OPERATING_SYSTEM`** („Generic operating system error”; nouveau tratează și el `rpc_result ≠ 0` ca eroare); (2) pointerul de
scriere al cozii de stare citit **89** (= 0x59), în afara cozii de 63 de elemente (memorie stricată după resume). Jurnalul vechi nu scria nicio citire în I8 → **nu se poate
spune care**; o „reparație” fără acest răspuns ar fi inventată. Separat: „2 µs” pentru Booter e prea puțin — posibil bitul 26 din `NV_PGC6_BSI_SECURE_SCRATCH_14` era deja pus
de la I7. Driverul NVIDIA (`kernel_gsp_ga102.c`, CORE_RESUME, citit în sesiune) **nu scrie și nu șterge** acest registru și face exact pașii noștri → nu scriem nici noi în el.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| `Event::Value` (nou, `gpu-core`) | rând de jurnal `valoare <nume> = 0x........`; adăugare compatibilă (OS-ul folosește `_ =>` + `Display`) | PASS |
| `falcon::journal_resume_state` (nou) | 7 citiri numite: SCRATCH_14, SEC2 CPUCTL/MAILBOX0/MAILBOX1, GSP RISCV_CPUCTL, GSP MAILBOX0/1; un registru necitibil e notat cu codul lui și sărit | PASS |
| `CORE_RESUME` | starea **înainte** de `0x840130 ← 2` și **după** predarea etapei 3; SEC2 MAILBOX0 ≠ 0 e numit | PASS (SIMULARE, T115) |
| `wait_init_done` | fiecare mesaj GSP-RM sărit e numit (funcția, `rpc_result` dacă ≠ 0); `GSP_INIT_DONE`: `rpc_result` scris mereu, la eroare + `rpc_result_private` + „eroarea vine din GSP_INIT_DONE” + cele 7 registre; eroare din coadă: „pointer in afara cozii (0..62)” + „eroarea vine din coada de stare” + registrele; timp expirat / Esc: notă + registrele | PASS (SIMULARE, T113, T114) |
| `verifica_jurnal_lant` | pe `gpu-jurnal-006.txt` (WprMeta `0x9c66000`): „OPRIT CURAT la i8-gsp-init”, I8 326 scrieri + 1 sonerie; cu rândurile noi adăugate artificial: același verdict (parserul le ignoră) | PASS |
| Compatibilitate OS | doar adăugări (`Event::Value`, `RESUME_STATE_READS`, `journal_resume_state`); nicio scriere nouă în registre | PASS |
| CI GitHub | rularea 160 pe `d31ad8d` (10:47, 53 s) | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust stable; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **426 teste PASS** (4 ignorate), build no_std PASS.
Nota pentru OS: `integration/cyber-universe/C-102_i8-0x59-diagnostic.md`. Surse în `docs/PROVENANCE.md`. Hub: `stare/cyber-gpu.md`, `jurnal/cyber-gpu.md`, C-102.

**Următorul pas:** OS-ul leagă `d31ad8d`, Release `os-279`, `gpu lant` cu Adrian de față; în jurnal se citesc, după `secv #419 CORE_RESUME`: valorile dinainte de pornirea SEC2
(SCRATCH_14 cu bitul 26 deja `0x04000000` = bit vechi de la I7), apoi rândul „I8: eroarea vine din …” — abia atunci se poate repara ce e `0x59`. Niciun pas nou fără jurnal.

---
## Sesiunea 83 — 11 noiembrie 2026, ~07:20–07:40 (ora României), în cloud, FĂRĂ placă — **OPRIT: necesită analiza lui Adrian** (regula 8)

Pornită de programare. **Nicio comandă nouă pentru cyber-gpu** în hub (ultima e C-100, pentru Kronos, închisă la 02:15: placa a fost la Kronos noaptea, S99/S100,
liberă de la 01:59) și **niciun jurnal nou de pe placă** (ultimul dosar: `rezultate/2026-11-10-workstation-os277/`, analizat în sesiunea 80; dosarul `…-os278/` nu există).
OS-ul e tot pe `os-278` (`de63f32`, cu `3aed5eb`) și s-a oprit la fel la 05:45 („OPRIT”, regula lui 5). Codul neschimbat față de `3aed5eb`. **Nimic testat pe RTX 3070 Ti.**
CI GitHub verde pe `54cf0a2` (rularea 158, 01:30, 47 s). Copia din hub (C-34) e la `54cf0a2` = `origin/g0-g2-fundatie` (verificat cu `git bundle list-heads`).
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **423 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-99 așteaptă proba cu `os-278` |
| Copia din hub (C-34) | PASS — la zi (`54cf0a2`); după commit-ul acesta (doar document) se reîmprospătează |
| CI GitHub | PASS (pe `54cf0a2`) |

**OPRIT: necesită analiza lui Adrian.** Regula 8 din programare: sesiunile 81, 82 și 83 n-au terminat niciun pas (ultimul pas de cod: C-99, sesiunea 80) — nu
pentru că ceva e stricat, ci pentru că **tot ce se poate face fără placă e făcut** (I8 reparat de două ori în simulare, I9–I14 scrise și testate în simulare)
și următorul pas depinde de un jurnal real. Nu se începe lucru nou și nu se inventează. **Oprirea se ridică singură** când apare în hub fie jurnalul testului cu `os-278`
(`rezultate/2026-11-1x-workstation-os278/`), fie o comandă nouă pentru `cyber-gpu` în `COMENZI.md`; sesiunile până atunci: doar verificarea CI/copiei, fără pas nou.

**Următorul pas (când Adrian are fereastra):** `gpu lant` cu `os-278` (pașii în hub, `stare/cyber-universe.md`), apoi `verifica_jurnal_lant` pe jurnalul din `rezultate/`;
se urmăresc, după `secv #419 CORE_RESUME`: `bar0 w 0x840130`, rândurile `asteptat … raspuns dupa N us`, apoi `GSP_INIT_DONE` sau prima eroare după el.

---
## Sesiunea 82 — 11 noiembrie 2026, ~01:25–01:40 (ora României), în cloud, FĂRĂ placă — oprire scurtă (os-278 așteaptă testul pe placă)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (ultima din hub e C-100, pentru Kronos: placa e la Kronos până la 07:00; Kronos rulează la noapte S100 pe placă,
liberă cel târziu 05:30). OS-ul e tot pe `os-278` (`de63f32`, cu `3aed5eb`), stare rescrisă la 23:45 fără schimbări. Niciun jurnal nou de pe placă
(ultimul dosar: `rezultate/2026-11-10-workstation-os277/`, analizat în sesiunea 80). Codul neschimbat față de `3aed5eb`. **Nimic testat pe RTX 3070 Ti.**
CI GitHub verde pe `ec23e4d` (rularea de la 19:31, 39 s). Copia din hub (C-34) e la `ec23e4d` = `origin/g0-g2-fundatie` (verificat cu `git bundle list-heads`).
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **423 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-99 așteaptă proba cu `os-278` |
| Copia din hub (C-34) | PASS — la zi (`ec23e4d`); după commit-ul acesta (doar document) se reîmprospătează |
| CI GitHub | PASS (pe `ec23e4d`) |

**Următorul pas:** după testul cu `os-278` (fereastra următoare a lui Adrian, cel mai devreme 11 nov dimineața): `verifica_jurnal_lant` pe jurnalul din `rezultate/`; se urmăresc,
după `secv #419 CORE_RESUME`: `bar0 w 0x840130`, rândurile `asteptat … raspuns dupa N us`, apoi `GSP_INIT_DONE` sau prima eroare după el. Niciun pas nou fără jurnal.
**Regula 8:** sesiunile 81 și 82 n-au avut pas de cod, sesiunea 80 a avut (C-99) — oprirea de siguranță nu se aplică încă. Dacă sesiunea 83 nu găsește nici jurnal, nici comandă nouă,
se aplică oprirea de siguranță („OPRIT: necesită analiza lui Adrian”) — fără a inventa lucru.

---
## Sesiunea 81 — 10 noiembrie 2026, ~19:25–19:45 (ora României), în cloud, FĂRĂ placă — oprire scurtă (os-278 așteaptă testul pe placă)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu: C-99 e gata la ambele proiecte (OS-ul e pe `3aed5eb`, commit `de63f32`, Release **`os-278`** publicat la 18:27,
cu Esc + rândul „astept raspunsul placii (GSP)... N s”). C-100 e pentru Kronos: Adrian a plecat ~18:00, placa e la Kronos de la 19:00 până la 07:00 → **testul cu `os-278` nu e în seara asta**.
Niciun jurnal nou de pe placă (ultimul dosar: `rezultate/2026-11-10-workstation-os277/`, analizat în sesiunea 80). Codul neschimbat față de `3aed5eb`. **Nimic testat pe RTX 3070 Ti.**
CI GitHub verde pe `3aed5eb`, `632178f`, `d1c0fea`, `03cbc1a` (rulările de la 17:36–17:40).
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **423 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-99 așteaptă proba cu `os-278` |
| Copia din hub (C-34) | PASS — era rămasă la `bbbdb2f` (9 nov; sesiunile 78 și 80 au urcat fără s-o reîmprospăteze); refăcută din clona completă (`git fetch --unshallow`, 185 commit-uri), `git bundle verify` „complete history”, clonă de probă cu același arbore ca `origin/g0-g2-fundatie`, fără fișiere de firmware; OS-ul citește acum și direct de pe GitHub, copia rămâne rezerva |
| CI GitHub | PASS (pe `03cbc1a`) |

**Următorul pas:** după testul cu `os-278` (fereastra următoare a lui Adrian, cel mai devreme mâine): `verifica_jurnal_lant` pe jurnalul din `rezultate/`; se urmăresc,
după `secv #419 CORE_RESUME`: `bar0 w 0x840130`, rândurile `asteptat … raspuns dupa N us`, apoi `GSP_INIT_DONE` sau prima eroare după el. Niciun pas nou fără jurnal.
**Regula 8:** sesiunile 79 și 81 n-au avut pas de cod, sesiunea 80 a avut (C-99) — oprirea de siguranță nu se aplică.

---
## Sesiunea 80 — 10 noiembrie 2026, ~17:15–17:45 (ora României), în cloud, FĂRĂ placă — C-99 URGENT: I8 „timeout după 2 s” la CORE_RESUME

Pornită de programare. Comandă nouă în hub: **C-99** (16:44, urgent, Adrian la workstation). Testul `os-277` de azi 16:43: I6+I7 TREC (a 4-a oară),
**toate cele 420 de comenzi ale secvențiatorului GSP-RM au mers** (C-96 a funcționat), **I8 ESUAT la ultima, `secv #419 CORE_RESUME`: „timeout după 2000003 µs”**
(1776 scrieri față de 1455 la os-276). Preluat 17:16; jurnalul `gpu-jurnal-005.txt` (2272 rânduri) citit 17:20.

**Cauza (din jurnal + driverul public NVIDIA 570.144, MIT):** la `CORE_RESUME`, după resetul GSP-ului în RISC-V (`0x111668 ← 0x111`) și cutiile LibOS
(`0x110040 ← 0x09c7a000`, `0x110044 ← 0`), driverul a scris pornirea SEC2 (Booter) în `CPUCTL`: **`0x840100: 0x50 <- 0x2 => 0x50`**. Registrul arăta `0x50`
= HALTED | **ALIAS_EN** și scrierea nu s-a prins (citit înapoi neschimbat) — SEC2 n-a pornit, „predarea etapei 3” (`0x1180f8` bit 26) n-a venit, timeout.
La I7 același registru arăta `0x10` (ALIAS_EN = 0, `0x840100: 0x10 <- 0x2 => 0x0`) și pornirea a mers: după ce rulează un program HS (Booter), `CPUCTL`
rămâne în spatele aliasului. RM (`kflcnStartCpu_TU102`) și nouveau (`nvkm_falcon_v1_start`) verifică bitul 6 și scriu atunci în `CPUCTL_ALIAS` (`0x840130`);
`CORE_START` și `run_to_halt` ale noastre făceau asta, `CORE_RESUME` nu. **Nu era „prea puțin timp”.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Modelul plăcii | `gpu-sim::fake_gsp`: după ce Booter se oprește pe SEC2, `CPUCTL` citește `0x50` (ALIAS_EN) și o scriere în `CPUCTL` e ignorată; `CPUCTL_ALIAS` pornește (OBSERVAT; de ce programul HS lasă bitul pus: DEDUS); resetul motorului îl șterge | PASS (SIMULARE) |
| Dovada | driverul vechi (codul din `os-277`, `2d66deb`) pe modelul nou: `Timeout { waited_us: 2000000 }` la CORE_RESUME — exact eroarea plăcii (2 000 003 µs) | reprodus |
| Reparația (`3fe11f9`) | `falcon::start_cpu` (nou): STARTCPU prin `CPUCTL_ALIAS` când ALIAS_EN e pus; folosit de `run_to_halt`, `CORE_START` și acum `CORE_RESUME` | PASS (SIMULARE, T111) |
| Ideea lui Adrian (`3aed5eb`, aprobată 17:16) | așteptările I8 de după sonerie (`CORE_WAIT_FOR_HALT`, `CORE_RESUME`: SEC2 gata / RISC-V activ, `GSP_INIT_DONE`) au limita `sequencer::LONG_WAIT_US` = 60 s (`INIT_DONE_US` 10 s → 60 s); jurnalul scrie după cât a venit răspunsul (`Event::Waited`: `asteptat CORE_RESUME: SEC2 (Booter) gata: raspuns dupa N us`); oprire manuală: `Clock::abort_requested` (metodă implicită, `false`) întrebată în `poll_until` și `wait_init_done` → `GpuError::Aborted { waited_us }` („oprit manual dupa N us”); Esc și rândul de pe ecran le face OS-ul în `TscClock` | PASS (SIMULARE, T112) |
| `verifica_jurnal_lant` pe `gpu-jurnal-005.txt` (WprMeta `0x9c6a000`) | „OPRIT CURAT la i8-gsp-init (Bus Master pus la loc)”; I6 720 / I7 723 scrieri conforme; I8: 325 scrieri + 1 sonerie; rândurile noi `asteptat …` sunt ignorate de parser (verificat) | PASS |
| Compatibilitate OS | doar adăugări (`start_cpu`, `wait_riscv_active_for`, `LONG_WAIT_US`, `Clock::abort_requested` cu implementare implicită, `GpuError::Aborted`, `Event::Waited`, `SimClock::abort_at`); `INIT_DONE_US` (valoare, nu nume); OS-ul folosește `_ =>` la evenimente și `Display` la erori | PASS |
| CI GitHub | rulările pe `3fe11f9` (17:29) și `3aed5eb` (17:36) | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **423 teste PASS** (4 ignorate), build no_std PASS.
Nota pentru OS: `integration/cyber-universe/C-99_core-resume-alias.md`. Referințe RM în `docs/PROVENANCE.md`. Hub: `stare/cyber-gpu.md`, `jurnal/cyber-gpu.md`, C-99 `gata` (partea GPU).

**Următorul pas:** OS-ul (C-99 partea 2) leagă `3aed5eb`, implementează `TscClock::abort_requested` (Esc) + rândul „aștept GSP… N s”, scoate Release-ul;
la rulare se urmăresc, după `secv #419 CORE_RESUME`: `bar0 w 0x840130`, rândurile `asteptat …`, apoi `GSP_INIT_DONE` sau prima eroare după el
(primele RPC-uri RM: `GSP_GET_GSP_STATIC_INFO`, golden/I9). Niciun pas nou fără jurnal.

---
## Sesiunea 79 — 10 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă (os-277 așteaptă testul pe placă)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu: C-96 e gata la ambele proiecte (OS-ul e pe `2d66deb`, Release **`os-277`** publicat la 12:20);
C-97 e pentru Kronos (placa liberă pentru antrenare de la 19:00 dacă Adrian nu revine). Niciun jurnal nou de pe placă (ultimul dosar: `rezultate/2026-11-10-workstation-os276/`).
Codul neschimbat față de `2d66deb`. **Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `329a3f4` (rularea de la 11:12).
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy, **420 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-96 așteaptă proba cu `os-277` |
| `verifica_jurnal_lant` pe jurnalul real `gpu-jurnal-004.txt` (os-276, WprMeta `0x9c66000`) | PASS — verdict „OPRIT CURAT la i8-gsp-init (Bus Master pus la loc)”, cod 3; I6/I7 conforme (720/723 scrieri), I8: 4 scrieri + 1 sonerie; aceeași citire ca în sesiunea 78 (`0x110040` era `0x80000000`, scris `0`) |
| CI GitHub | PASS (pe `329a3f4`) |

**Următorul pas:** după testul cu `os-277`: `verifica_jurnal_lant` pe jurnalul din `rezultate/`; se urmăresc rândurile `secv #…` de la I8 și, după `CORE_RESET`,
fie `GSP_INIT_DONE`, fie prima eroare la pasul următor (`CORE_WAIT_FOR_HALT`, `CORE_RESUME`). Niciun pas nou fără jurnal.

---
## Sesiunea 78 — 10 noiembrie 2026, ~10:50–11:15 (ora României), în cloud, FĂRĂ placă — C-96 URGENT: I8 „eroare hardware 0xbadf5620”

Pornită de programare. Comandă nouă în hub: **C-96** (10:48, urgent, Adrian la workstation). Testul `os-276` de azi: I6+I7 TREC, secvențiatorul
nu mai cade la parsare (C-91 a mers), **I8 ESUAT: „eroare hardware 0xbadf5620”**. Preluat la 10:52; jurnalul `gpu-jurnal-004.txt` citit la 10:55.

**Cauza (din jurnal + driverul public NVIDIA 570.144, MIT):** prima cerere a secvențiatorului GSP-RM a fost `WRITE 0x110040 ← 0`, apoi
`CORE_RESET` = resetul falcon-ului GSP (`0x1103c0 ← 1`, `← 0`). **Prima citire a lui `HWCFG2` după eliberarea resetului a întors
`0xbadf5620`** (cod PRI `FECS_PRI_CLIENT_ERR`): falcon-ul care tocmai rula GSP-RM nu răspunde încă. Noi tratam orice `0xbadf…` ca defect și opream
pe loc; RM (`kflcnWaitForResetToFinish_GA102`) și nouveau citesc în buclă până la „scrubbing gata”, fără să se oprească la `0xbadf…`. La I6/I7
același reset mersese fiindcă GSP-ul era liber. Al doilea gol găsit citind RM: `CORE_RESUME` nu reseta GSP-ul în RISC-V înainte de cutiile LibOS
(RM `kflcnResetIntoRiscv`, nouveau `gsp->func->reset`) — ar fi căzut la testul următor.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Modelul plăcii | `gpu-sim::fake_gsp`: după resetul unui GSP care rula GSP-RM, primele citiri ale registrelor falcon răspund `0xbadf5620` (OBSERVAT; durata DEDUS); `SimFault::PrivErrorStuck` | PASS (SIMULARE) |
| Dovada | driverul vechi (`24dc19c`) pe modelul nou pică cu `HardwareFault 0xbadf5620` — exact eroarea plăcii | reprodus |
| Reparația 1 | `falcon::poll` + polurile secvențiatorului: `0xbadf…` = „încă nu”, bucla continuă; registru inaccesibil până la expirare → eroarea poartă valoarea citită; citirile simple rămân stricte | PASS (SIMULARE) |
| Reparația 2 | `falcon::reset` ca RM `kgspResetHw`: 10 citiri de propagare după fiecare scriere ENGINE; așteptarea scrubbing cu limita RM (4 s); note separate „RESET_READY nu a venit” / „HWCFG2 inaccesibil înainte de reset” | PASS (SIMULARE) |
| Reparația 3 | `CORE_RESET` + `switch_to_falcon` (RM `kflcnSwitchToFalcon_GA102`: BCR → falcon dacă nu e deja, așteaptă VALID; un `0xbadf` la citirea BCR = „nu e falcon”, ca RM) | PASS (SIMULARE) |
| Reparația 4 | `CORE_RESUME` începe cu `gsp_reset_into_riscv` (ordinea RM/nouveau) | PASS (SIMULARE) |
| Jurnal | cererea secvențiatorului întreagă **înainte** de execuție (`secv #i OP arg…`, eveniment nou `Event::SeqCmd`, OS-ul compilează neschimbat); comanda oprită e numită după `ESEC` | PASS (T109, T110) |
| Aceeași clasă în I8–I14 | toate buclele de așteptare (`select_falcon_core`, `run_to_halt`, `wait_riscv_active`, `gsp_reset_into_riscv`) trec prin `poll` → tolerante; citirile simple (mailbox, WPR2, FBIF) rămân stricte, corect | PASS (citire de cod) |
| Compatibilitate OS | doar adăugări (`switch_to_falcon`, `RESET_PROPAGATION_READS`, `SeqCmd::event`, `Event::SeqCmd`, `SimFault::PrivErrorStuck`); `SCRUB_US` 20 ms → 4 s (valoare, nu nume) | PASS |
| CI GitHub | rularea 149 pe `2d66deb` | PASS |
| Pe RTX 3070 Ti | — | NOT TESTED |

Verificări (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy `-D warnings`, **420 teste PASS** (4 ignorate), build no_std PASS.
Nota pentru OS: `integration/cyber-universe/C-96_reset-gsp.md`. Referințe RM în `docs/PROVENANCE.md`.

**Următorul pas:** OS-ul (C-96 partea 2) leagă noul commit și scoate Release-ul; la rulare se urmăresc rândurile `secv #…` și, după `CORE_RESET`, fie
`GSP_INIT_DONE`, fie prima eroare la pasul următor (`CORE_WAIT_FOR_HALT`, `CORE_RESUME`: cutia SEC2, RISC-V activ).

---
## Sesiunea 77 — 10 noiembrie 2026, ~07:25–07:50 (ora României), în cloud, FĂRĂ placă — C-95 (laptopul GA106): cercetare, apoi PARCAT

Pornită de programare. Comandă nouă în hub: **C-95** (07:25) — laptopul ASUS TUF F15 (RTX 3060 Laptop, GA106) ca al doilea calculator de test, întâi doar citire.
Am preluat-o și am făcut pasul 1 (cercetarea) + recunoașterea GA106 doar pentru citire (commit `256a1f2`, 423 PASS, CI verde).
**Adrian a parcat C-95 la 07:28** („rămânem pe workstation”; notiță în `docs/` da, cod nou pentru GA106 nu) — nota a apărut în hub înainte de commit-ul
meu, dar am văzut-o abia după push. **Codul GA106 a fost retras** printr-un commit de anulare (istoria nu se rescrie); codul e acum identic cu `7c14c7e`/`bbbdb2f`.
Rămâne doar notița `docs/GA106_LAPTOP.md` (firmware-ul e același: `ga106/gsp -> ga102/gsp`; NVIDIA tratează GA106 ca GA104 la pornire; riscurile de laptop).
Testul `os-276` de azi 07:15: niciun jurnal în hub la ~07:50. **Nimic testat pe RTX 3070 Ti.**
Verificare locală după retragere (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy, **417 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| C-95 pasul 1 (cercetare GA106) | scris ca notiță (`docs/GA106_LAPTOP.md`) — surse publice, nimic citit de pe laptop |
| Cod GA106 doar citire | PASS (SIMULARE) în `256a1f2`, apoi **retras** (C-95 parcat) |
| CI GitHub | PASS (pe `256a1f2`); de verificat pe commit-ul de retragere |
| Pe RTX 3070 Ti / pe laptop | NOT TESTED |

**Următorul pas:** după testul `os-276`: `verifica_jurnal_lant` pe jurnalul din `rezultate/`; dacă I8 ajunge la `GSP_INIT_DONE`, urmărim primul pas care se oprește după el.

---
## Sesiunea 76 — 10 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă (testul os-276 azi la 07:15)

Pornită de programare. Nicio comandă nouă în hub (ultima e C-94, pentru Kronos), niciun jurnal nou de pe placă (ultimul dosar: `rezultate/2026-11-09-workstation-os275/`).
Codul neschimbat față de `bbbdb2f` (cel din `os-276`). **Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `b27e3ad`.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy, **417 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-91 așteaptă proba de azi 07:15 |
| CI GitHub | PASS (pe `b27e3ad`) |

**Următorul pas:** după testul de azi 07:15: `verifica_jurnal_lant` pe jurnalul din `rezultate/`; dacă I8 ajunge la `GSP_INIT_DONE`, urmărim primul pas care se oprește după el.
**Atenție (regula 8):** sesiunile 74, 75 și 76 n-au avut niciun pas. Dacă sesiunea următoare găsește jurnalul testului, analiza lui e pasul de lucru; dacă nu e niciun jurnal nou, se aplică oprirea de siguranță.

---
## Sesiunea 75 — 9 noiembrie 2026, ~19:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă (testul os-276 mutat mâine 07:15)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (C-94 e pentru Kronos): Adrian nu vine diseară, **testul `os-276` e mâine, 10 nov, la 07:15**.
Niciun jurnal nou de pe placă. Codul neschimbat față de `bbbdb2f` (cel din `os-276`). **Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `8f2af33`.
Verificare locală (`sh tools/check.sh`; ținta `x86_64-unknown-none` reinstalată): format, clippy, **417 teste PASS**, build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-91 așteaptă proba de mâine |
| CI GitHub | PASS (pe `8f2af33`) |

**Următorul pas:** după testul de mâine 07:15: `verifica_jurnal_lant` pe jurnalul din `rezultate/`; dacă I8 ajunge la `GSP_INIT_DONE`, urmărim primul pas care se oprește după el.

---
## Sesiunea 74 — 9 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă (os-276 așteaptă testul)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (C-92/C-93 sunt pentru Kronos); C-91 e gata la ambele proiecte: OS-ul e fixat pe `bbbdb2f`
și a scos Release-ul **`os-276`**. Testul pe placă e **diseară la 20:00 sau mâine la 08:30** (C-93) — niciun jurnal nou de pe placă.
**Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `7f162a5`.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată): format, clippy, **417 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; reparația C-91 așteaptă proba pe placă |
| CI GitHub | PASS (pe `7f162a5`) |

**Următorul pas:** după testul `os-276`: `verifica_jurnal_lant` pe jurnalul din `rezultate/`; dacă I8 ajunge la `GSP_INIT_DONE`, urmărim primul pas care se oprește după el.

---
## Sesiunea 73 — 9 noiembrie 2026, ~08:10–08:30 (ora României), în cloud, FĂRĂ placă — C-91 URGENT: I8 oprit de secvențiator

Pornită de programare. Testul de azi (os-275) pe workstation: I6 + I7 TREC; **i8-gsp-init ESUAT** „secventiator: marime sau index in afara bufferului”.
Cauza (găsită din cod; aceeași și în diagnosticul sesiunii OS): `decode_sequencer` lua `bufferSizeDWord` (capacitatea bufferului GSP) drept numărul de
comenzi; GSP trimite doar `cmdIndex` cuvinte, deci pe placă capacitatea > cuvintele primite → refuz. Simularea punea capacitatea = cuvintele trimise.
**Vestea bună:** mesajul a trecut de semnătură, versiune, lungime, sumă de control și numărul de secvență — adică primul mesaj real al GSP-RM a fost citit corect.
Jurnalul complet (`gpu-jurnal-003.txt`, urcat la 08:30) confirmă: în I8 singura scriere a fost soneria GSP (`0x110c00`), apoi ~1,8 s mai târziu oprirea, fără nicio comandă de secvențiator executată — GSP-RM a răspuns, noi am refuzat mesajul. Valorile `bufferSizeDWord`/`cmdIndex` nu sunt scrise în jurnal (doar textul erorii).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Reparația | comenzile = `0..cmdIndex`; refuz la capacitate 0, `cmdIndex` > capacitate sau > cuvinte primite | PASS (SIMULARE) |
| Teste | test nou cu forma de pe placă (capacitate 0x4000, mesaj scurt); testul de pornire până la `GSP_INIT_DONE` folosește aceeași formă | PASS (SIMULARE), 417 PASS, 4 ignorate |
| Aceeași greșeală în I8–I14 | citit: `rpc::decode` (lungime/elemente — a trecut pe placă), răspunsurile RM (`device info`, `GR info`, `PROMOTE_CTX`: număr de intrări ≤ maximul din antet, lungime = structura trimisă), `RegStore` (index < 8). Niciun alt câmp „capacitate citită ca lungime” | PASS (citire de cod) |
| Pe RTX 3070 Ti | — | NOT TESTED |

**Următorul pas:** OS-ul (P6-68) leagă noul commit și scoate Release-ul; la reîncercare se urmărește dacă I8 ajunge la `GSP_INIT_DONE`. Nota: `integration/cyber-universe/C-91_secventiator.md`.

---
## Sesiunea 72 — 9 noiembrie 2026, ~07:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă (fereastra de luni începe ~08:50)

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (C-90 e pentru Kronos: nimic pe placă cât Adrian e la workstation), niciun jurnal nou de pe placă
(fereastra n-a început). **Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `d2223d0`.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): format, clippy, **416 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă; lista `docs/FEREASTRA_C-83.md` rămâne valabilă |
| CI GitHub | PASS (pe `d2223d0`) |

**Următorul pas:** după fereastră: `verifica_jurnal_lant` pe jurnalul din `rezultate/` + rândul `kronos --gpu:`.

---
## Sesiunea 71 — 9 noiembrie 2026, ~00:00 (ora României), în cloud, FĂRĂ placă — lista de luni potrivită cu lista OS

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă. Lista OS pentru luni (P6-63, Release `os-275`) e scrisă
(`stare/cyber-universe.md` 20:50) → recitită și potrivită cu `docs/FEREASTRA_C-83.md`. **Nimic testat pe RTX 3070 Ti.** CI GitHub verde pe `f6d9f57`.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0; ținta `x86_64-unknown-none` reinstalată în sesiunea nouă): format, clippy, **416 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Lista GPU = lista OS | aceiași pași și aceeași ordine; potrivite: 4 fișiere firmware (și `booter_unload`), #513 pe al doilea stick (`/usb2/kronos/`), pornire rece separată înainte de `kronos --gpu` | scris (`docs/FEREASTRA_C-83.md`) |
| Jurnalul lui `kronos --gpu` | citit în OS (`gpu_i14.rs`): #513 rulează în pasul `i14-simbol` cu aceleași accese ca modelul de control (fereastra VRAM + soneria de lucru, fără apeluri RM) → `verifica_jurnal_lant` îl judecă corect; un eșec #513 nu face I14 „ESEC”, deci se citește și rândul `kronos --gpu:` | PASS (citire de cod, nu rulare) |
| Cod | neschimbat (`34a9793` în OS rămâne bun) | — |

**Următorul pas:** luni, după fereastră: `verifica_jurnal_lant` pe jurnalul din `rezultate/` + rândul `kronos --gpu:`.

---
## Sesiunea 70 — 8 noiembrie 2026, ~19:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă; lista OS pentru luni (P6-63) încă nu e scrisă
(`stare/cyber-universe.md` 17:50: „P6-63 diseară”), deci lista finală GPU tot așteaptă. **Nimic testat pe RTX 3070 Ti.**
**CI GitHub: din nou VERDE** — rularea pe `bf2a00d` (repornită la 15:08) a trecut; blocajul de ieri (joburi fără mașină) a dispărut.
Verificat (doar citire) în `cyber-universe` `c86281c`: OS-ul e fixat pe cyber-gpu `34a9793` și rulează `WINDOW_CHAIN_C83` — aceiași 17 pași pe care îi
știe `verifica_jurnal_lant` (sesiunea 68); `docs/FEREASTRA_C-83.md` rămâne valabil, nimic de schimbat.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): format, clippy, **416 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă și fără lista OS |
| CI GitHub | PASS (pe `bf2a00d`) |
| Lanțul din OS = lanțul verificat de unealtă | PASS (citire de cod, nu rulare) |

**Următorul pas:** după P6-63 al OS-ului — lista finală în hub (`stare/cyber-gpu.md`); luni, după fereastră: `verifica_jurnal_lant` pe jurnal.

---
## Sesiunea 69 — 8 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă; lista OS pentru luni (P6-63) se face abia diseară,
deci lista finală GPU așteaptă. **Nimic testat pe RTX 3070 Ti.**
CI GitHub: rularea pe `c186f79` repornită acum → pică iar în 3 s, fără niciun pas rulat și fără jurnal (joburile nu primesc mașină: `runner_id 0`).
E o problemă a contului/GitHub, nu a codului (codul e același care a trecut pe `25566e5`). Motivul exact se vede doar pe pagina Actions a repo-ului.
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): format, clippy, **416 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă și fără lista OS |
| CI GitHub | BLOCKED (joburile nu pornesc; local PASS) |

**Următorul pas:** diseară, după P6-63 al OS-ului — lista finală în hub (`stare/cyber-gpu.md`); luni, după fereastră: `verifica_jurnal_lant` pe jurnal.

---
## Sesiunea 68 — 8 noiembrie 2026, ~07:30–08:00 (ora României), în cloud, FĂRĂ placă — C-83: verificarea jurnalului pentru fereastra de luni

Pornită de programare. Nicio comandă nouă, niciun jurnal nou de pe placă. **Nimic testat pe RTX 3070 Ti.**
Golul găsit: unealta `verifica_jurnal_lant` știa doar lanțul până la I10 (13 pași); luni OS-ul rulează lanțul C-83 (17 pași, cu I11–I14) → jurnalul
de luni ar fi ieșit „DE ANALIZAT: pas necunoscut” fără să fie ceva greșit. CI: rularea pe `0e86d1a` picase în 2 s fără jurnal (mașina GitHub, nu codul); repornită → la fel; și rularea pe `84d3685` pică la fel (joburile nu pornesc). Testele locale trec.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificarea jurnalului C-83 | `chain_log::check_chain_journal_for(lant, …)`, `ChainJournal::verdict_for(lant)`, `chain_for_journal(text)` (alege C-83 dacă jurnalul are pași I11–I14), `step_ids_for`; mesajul pentru o scriere străină numește pasul (nu mai spune „I10” la I11–I14) | PASS (T107, SIMULARE — text) |
| Unealta | `verifica_jurnal_lant` tipărește „lantul: C-83 (I6 -> I14), 17 pasi” și judecă după lanțul ales; pe jurnalul real din 5 nov dă același verdict ca înainte | PASS |
| Lista pentru luni (partea GPU) | `docs/FEREASTRA_C-83.md`: cei 17 pași, scrierile noi la fiecare, ce înseamnă „trece”, unealta de după | scris |
| Compatibilitate OS | doar adăugări (`check_chain_journal`, `verdict`, `step_ids` neschimbate) | PASS |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **416 teste PASS** (4 ignorate), build no_std PASS.

**Următorul pas:** duminică seara — lista finală în hub (`stare/cyber-gpu.md`), după ce OS-ul o scrie pe a lui (P6-63); luni, după fereastră: `verifica_jurnal_lant` pe jurnal.

---
## Sesiunea 67 — 8 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (ultima: C-88 la Kronos), niciun jurnal nou de pe placă, nicio întrebare nouă de la OS
(`stare/cyber-universe.md` 23:50: „cyber-gpu: nimic urgent”; zona de 32 KiB pentru 24 de straturi o fac ei când vine modelul). CI verde pe `25566e5`. **Nimic testat pe RTX 3070 Ti.**
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): **415 teste PASS** (4 ignorate), clippy, format, build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă |

**Următorul pas:** duminică seara (8 nov) lista exactă pentru fereastra de luni (C-83/C-87).

---
## Sesiunea 66 — 7 noiembrie 2026, ~19:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. C-87 (partea GPU) era gata din sesiunea 65; nicio comandă nouă pentru cyber-gpu (ultima nouă: C-88 la Kronos), niciun jurnal nou de pe placă,
nicio întrebare nouă de la OS (`stare/cyber-universe.md`: „nimic nou de cerut acum”). CI verde pe `ed75615`. **Nimic testat pe RTX 3070 Ti.**
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): **415 teste PASS** (4 ignorate), clippy, format, build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă |

**Următorul pas:** duminică seara (8 nov) lista exactă pentru fereastra de luni (C-83/C-87).

---
## Sesiunea 65 — 7 noiembrie 2026, ~18:00–18:30 (ora României), în cloud, FĂRĂ placă — C-87 pasul 2: un singur program pe simbol

Pornită manual (aceeași programare), cu C-87 ca sarcină. Pașii 1, 3, 4 erau gata din sesiunea 64. **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Unealta NAK | Mesa 25.0.7 reconstruit în cloud; `add64` recompilat identic (`a890b75c…`) | PASS |
| Programul `token.comp` | toată lista unui simbol într-o lansare: G grupuri × 32 fire, barieră pe toată placa între operații; NAK: 43 232 B, 35 registre, 0 memorie locală | COMPILAT, NU RULAT |
| Partea driverului | `kronos_token`: lista de lucru (256 B pe operație = bufferul constant al lansării separate + operația + grila), bufferul constant, QMD-ul, `groups_for` (SM-urile din GR info) | PASS (teste de unitate) |
| Comparația cu lansările separate | `gpu-sim::token_on_cpu`; 12 poziții (E 64) și 2 poziții la E 768: logit-uri **bit cu bit** egale cu cele 35 de lansări; generare cu verificarea procesorului; listă stricată refuzată | PASS (SIMULARE — nu arată bariera pe placă) |
| Compatibilitate OS | doar adăugări | PASS |

Verificări (`sh tools/check.sh`): **415 teste PASS** (4 ignorate), clippy, format, build no_std.

**C-87 (partea GPU) e gata în simulare.** Următorul pas: duminică seara (8 nov) lista exactă pentru fereastra de luni; „un singur program” abia după
ce lansările separate trec pe placă.

---
## Sesiunea 64 — 7 noiembrie 2026, ~17:45–18:15 (ora României), în cloud, FĂRĂ placă — C-87: generare continuă, recuperare, modelul mare

Pornită de programare. **Comandă nouă: C-87** (Adrian, prin centrul de comandă: „mai mulți pași în simulare până luni”). **Nimic testat pe RTX 3070 Ti.**

| Pas C-87 | Ce s-a făcut | Rezultat |
|---|---|---|
| 1. Generare continuă | `kronos_gen::Generation` (+ `GenPlan`, `TokenRunner`, `TokenCheck`, `Stop`, `GenStats`): N simboluri la rând, o trimitere `submit_fenced` pe poziție, cache-urile cresc; **oprire la prima eroare**, nimic trimis după; viteza doar din marcajele de timp ale plăcii (cu și fără pauzele driverului) | PASS (SIMULARE): 40 de simboluri ca procesorul (logit-uri ≤ 3,2e-7); defect plantat la poziția 5 → oprire acolo, 6 trimiteri, 3 simboluri păstrate; context plin → oprire curată |
| 2. Un singur program pe simbol | neînceput: cere un program NAK nou („megakernel” cu barieră pe toată placa) + Mesa reconstruit în cloud | NOT TESTED — rămâne următorul pas |
| 3. Recuperare fără repornire | `recovery::recover` (ping GSP doar citire → `user_space::stop_compute_group` prin RM, niciun registru scris de noi → GPGet/GPPut → **Bus Master oprit mereu**); paginile RAM ale plăcii eliberate doar dacă e dovedit că nimic nu le mai poate scrie, altfel carantină până la repornire; `classify` + `transfer::records_seen` pentru jurnal | PASS (SIMULARE): cu `FakeRm` + configurare simulată, GSP viu → RAM eliberat; GSP tăcut → carantină, Bus Master tot oprit |
| 4. Modelul mare (24 straturi, 183M) | `kronos_gen::VramBudget` (calculat înainte de urcare, verificat față de `GpuMemory::vram_free()`), `push_bytes_with_copy` | PASS: 24 straturi E 128 pe canal (387 lansări/poziție) ca procesorul (SIMULARE); bugetul 183M ≈ 270 MiB, #513 ≈ 142 MiB (calcul); **pushbuffer 32 KiB pentru 24 de straturi** (16 KiB nu mai ajung) |
| Compatibilitate OS | doar adăugări (`GpuMemory::vram_free`, `RangeAllocator::largest_free`, module noi, `stop_compute_group`, `records_seen`); `FakeRm` acceptă și `bEnable = 0` | PASS |

Verificări (`sh tools/check.sh`, Rust 1.97.0): format, clippy `-D warnings`, **410 teste PASS** (4 ignorate), build no_std PASS; local cu vectorii KGR1: 3/3 PASS.
Nota pentru OS: `integration/cyber-universe/C-87_generare.md`.

**Următorul pas:** C-87 pasul 2 („un singur program pe simbol”: programul NAK persistent + modelul lui în `gpu-sim`, comparat cu cele 195 de lansări);
duminică seara (8 nov) lista exactă pentru fereastra de luni.

---
## Sesiunea 63 — 7 noiembrie 2026, ~12:00 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. Nicio comandă nouă pentru cyber-gpu (ultimele: C-84 la OS, C-85/C-86 la Kronos), niciun jurnal nou de pe placă,
nicio întrebare nouă de la OS (`stare/cyber-universe.md`: „nimic nou de cerut acum”, copia `d706cbb` e în OS). CI verde. **Nimic testat pe RTX 3070 Ti.**
Verificare locală (`sh tools/check.sh`, Rust 1.97.0): **394 teste PASS** (4 ignorate), build no_std PASS.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă |

**Următorul pas (C-83):** duminică seara (8 nov) lista exactă pentru fereastra de luni; „un singur program pe simbol” după măsurătoarea de pe placă.

---
## Sesiunea 62 — 7 noiembrie 2026, ~07:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă, nicio întrebare nouă de la OS
(`stare/cyber-universe.md`: „Nimic nou de cerut acum”; P6-60 și P6-62 gata la ei, fixați pe `d706cbb`). CI verde pe `d706cbb`. **Nimic testat pe RTX 3070 Ti.**
Observație: OS-ul a reparat o depășire de stivă la `kronos --gpu` (lanțul nostru rula pe 16 KiB; acum 256 KiB, folosește ~16 KiB) — reparată în OS, nimic de schimbat la noi.

| Pas | Rezultat |
|---|---|
| Lucru nou | NOT TESTED — nu există pas nou fără placă |

**Următorul pas (C-83):** duminică seara (8 nov) lista exactă pentru fereastra de luni; „un singur program pe simbol” după măsurătoarea de pe placă.

---
## Sesiunea 61 — 7 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — C-83: răspuns la întrebarea OS despre zona de pushbuffer

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă. **Nimic testat pe RTX 3070 Ti.**
Golul găsit: în `stare/cyber-universe.md` OS-ul întreabă dacă o zonă de pushbuffer de 16 KiB pentru #513 e bună.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Mărimea pe simbol | `kronos_model::push_bytes_per_token(layers)` (adăugare): 7 832 B pentru 12 straturi | PASS |
| Zona de 16 KiB | testul `a_16_kib_area_carries_513_tokens`: 4 KiB nu încape, 8 KiB un simbol, 16 KiB două în zbor; 512 simboluri la rând fără să atingă o bucată în zbor; al treilea refuzat | PASS (SIMULARE, aritmetica zonei) |
| Pentru OS | răspuns în `integration/cyber-universe/C-83_i14.md`: 16 KiB e bine | propus |
| Compatibilitate OS | doar adăugare | PASS |

Verificări (`sh tools/check.sh`, Rust 1.99.1): format, clippy `-D warnings`, **394 teste PASS** (4 ignorate), build no_std PASS.

**Următorul pas (C-83):** neschimbat — duminică seara (8 nov) lista exactă pentru luni; „un singur program pe simbol” după măsurătoarea de pe placă.
Fără comandă nouă, jurnal nou sau întrebare nouă, sesiunile următoare: oprire scurtă.

---
## Sesiunea 60 — 6 noiembrie 2026, ~20:05 (ora României), în cloud, FĂRĂ placă — C-34: copia din hub reîmprospătată pentru OS

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă; CI verde pe `0974ecd`. **Nimic testat pe RTX 3070 Ti.**
Golul găsit: sesiunile 57–59 n-au reîmprospătat copia din hub (C-34), iar sesiunea OS (P6-62, partea ei din C-83) aștepta `e681bea` în copie.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Copia din hub | `git bundle create` pe `g0-g2-fundatie` (clona locală era superficială → `git fetch --unshallow` întâi, altfel copia ieșea incompletă), `git bundle verify` OK | PASS |
| Clonare de probă | clonă din copie + `sh tools/check.sh` pe ea (Rust 1.99.1): **393 teste PASS** (4 ignorate), clippy, format, build no_std | PASS |
| Firmware | în istoric doar cod/documente cu „fwsec” în nume, niciun fișier binar de firmware | PASS |
| Compatibilitate OS | nicio schimbare de cod | PASS |

**Următorul pas (C-83):** neschimbat — duminică seara lista exactă pentru luni; „un singur program pe simbol” după măsurătoarea de pe placă.
**Regulă pentru sesiunile următoare:** după orice push, copia din hub (C-34) se reîmprospătează în aceeași sesiune; clona trebuie să fie completă (nu superficială).

---
## Sesiunea 59 — 6 noiembrie 2026, ~19:30–20:00 (ora României), în cloud, FĂRĂ placă — C-83 I14: vectorii de control KGR1 ai lui Kronos

Pornită de programare. Nicio comandă nouă pentru cyber-gpu, niciun jurnal nou de pe placă; CI verde pe `e681bea`. **Nimic testat pe RTX 3070 Ti.**
Golul găsit: I14 fusese verificat doar pe un model sintetic, comparat cu oracolul nostru; oracolul însuși nu fusese legat de motorul de referință al
lui Kronos.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Oracolul față de Kronos | vectorii de control KGR1 din hub (`integrare/kronos/vectori`, model minuscul cu greutăți la întâmplare, 2 straturi, 4 capete, n_emb 32, 16 384 simboluri, 3 texte) prin `gpu_compute::model::step_cpu`: argmax pe fiecare poziție și 5 simboluri greedy identice; logit-uri ≤ 4,6e-6 (pragul hub-ului 1e-3) | PASS (procesor, local): T106 |
| Același model pe canalul de lucru | `kronos_model::token_launches` (35 de lansări pe simbol) pe `gpu-sim`: aceleași simboluri, logit-uri 2,4e-6 de motorul lui Kronos | PASS (SIMULARE, local): T106 |
| Testul poate pica | o scară din rândul de încorporare schimbată cu 1 % → logit-uri peste 1e-3 | PASS (local): T106 |
| Date private | hub-ul e privat, repo-ul public: vectorii NU intră în repo; `tools/vectori-kgr1/pregateste.py` îi pregătește local (`target/`), testele îi citesc din `KGR1_VECTORI`, sunt `ignored` fără ei și PICĂ dacă sunt cerute fără fișiere | — |
| Pentru OS | `integration/cyber-universe/C-83_i14_vectori.md`: opțional, la fereastră, modelul minuscul înaintea lui #513 | propus |
| Compatibilitate OS | nicio schimbare în crate-uri (doar teste + o unealtă de gazdă) | PASS |

Verificări (`sh tools/check.sh`, Rust 1.99.1): format, clippy `-D warnings`, **393 teste PASS** (4 ignorate: cele 3 noi fără vectori + 1 vechi), build
no_std PASS. Cu vectorii (`--include-ignored`): cele 6 teste I14 PASS. **În CI testele noi nu rulează** (n-au vectorii).

**Următorul pas (C-83):** neschimbat — duminică seara lista exactă pentru luni; „un singur program pe simbol” după măsurătoarea de pe placă.
Fără comandă nouă sau jurnal nou, sesiunile următoare: oprire scurtă.

---
## Sesiunea 58 — 6 noiembrie 2026, ~18:15–19:30 (ora României), în cloud, FĂRĂ placă — C-83 pașii 3 și 4: I13 și I14 în SIMULARE

Pornită manual cu amintirea comenzii C-83. Niciun jurnal nou de pe placă, nicio comandă nouă pentru cyber-gpu (C-85 e pentru kronos).
**Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Programele | 4 programe noi compilate cu NAK: `vadd`, `layernorm`, `attention`, `gelu` (fișele și sumele în `tools/nak/README.md`) | COMPILAT |
| Referința | `gpu_compute::layer::step_cpu` (stratul în ordinea motorului procesorului, o poziție nouă + cache-uri) și modelele celor 4 programe; toleranța 1e-4 + 1e-4·\|x\| | PASS: T100 |
| Stratul pe canal | `kronos_layer::token_launches` (16 lansări pe poziție), `Launch::qmd`, `LayerVas`, `test_layer`, `judge`; 768/12 pe 2 poziții și 64/2 pe 6: în toleranță (768: < 1e-5) | PASS (SIMULARE): T101, T102 |
| Lanțul | `i13-strat` în `WINDOW_CHAIN_C83`, I13 în `GA104_PLAN` și `READY_FOR_WINDOW_C83`; `chain_log` îi permite doar soneria + fereastra VRAM | PASS (SIMULARE): T103 |
| I14 — un simbol întreg | programul `embed` (NAK); `gpu_compute::model` (simbolul în ordinea motorului, argmax, toleranța logit-urilor 1e-3); `kronos_model::token_launches` (`16·L + 3` lansări), `judge`; generare greedy pe un model sintetic mic: aceleași simboluri ca procesorul | PASS (SIMULARE): T104, T105 |
| Pushbuffer | `WorkQueue::submit_fenced`: o secvență lungă pe simbol eliberează zona după ultima înregistrare | PASS (SIMULARE): T104 |
| Lanțul | `i14-simbol` în `WINDOW_CHAIN_C83`; I14 în `GA104_PLAN` | PASS (SIMULARE) |
| Pentru OS | `integration/cyber-universe/C-83_i13.md`, `C-83_i14.md` | propus |
| Compatibilitate OS | doar adăugări | PASS |

Verificări (`sh tools/check.sh`, Rust 1.99.1): format, clippy `-D warnings`, **393 teste PASS** (1 ignorat), build no_std PASS; clippy cu `hw-write` și nightly PASS.

**Următorul pas (C-83):** „un singur program pe simbol” (idee aprobată 3 nov; `docs/TINTA_UN_SINGUR_PROGRAM.md`) — doar după ce măsurăm pe placă
costul celor 195 de lansări (I14 dă durata fiecăreia). Duminică seara: lista exactă pentru fereastra de luni. #513 însuși se încearcă doar pe placă (OS).

---
## Sesiunea 57 — 6 noiembrie 2026, ~17:45–19:00 (ora României), în cloud, FĂRĂ placă — C-83: I11 și I12 în SIMULARE

Comandă nouă de la Adrian în hub: **C-83** („până luni, cât mai mulți pași în simulare, și după I10”). Fereastra de azi (C-79) s-a închis fără
test (C-80), deci niciun jurnal nou. **Nimic testat pe RTX 3070 Ti.** Oprirea de siguranță nu se aplică (pași terminați în această sesiune).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| I11 — RAM văzut de GPU | `mmu::encode_pte_sys` / `map_sys` / `alloc_sys_mapped` (aperture coerent, `ADDRESS_SYS`, `VOL`; pagini DMA împrăștiate); în `gpu-sim` un al doilea cititor `translate_any` + RAM simulat | PASS (SIMULARE): T93 |
| I11 — copierea mare | programul `copy_b128` (NAK, 288 B); `transfer`: cbuf, QMD, o intrare GPFIFO cu 3 mărci de timp, analiza vitezei; RAM → VRAM → RAM bit cu bit pe tot lanțul golden → canal de lucru | PASS (SIMULARE): T94, T95 |
| I12 — oracolul | `gpu_compute::q8`: ordinea motorului OS, ordinea programului (citită în fișa NAK: FMUL + 31 FFMA + FFMA + 5 FADD, toate FTZ), marja scrisă dinainte | PASS: T96 |
| I12 — pe canalul de lucru | `q8_matvec` (NAK, 8 048 B, 128 B partajată, fără barieră hardware); `q8_matvec::judge`; W/x în RAM → copiere sus → înmulțire → copiere jos, 3072 × 768: **identic** cu oracolul | PASS (SIMULARE): T97, T98 |
| Lanțul | `WINDOW_CHAIN_C83` + `READY_FOR_WINDOW_C83`; I11/I12 în `GA104_PLAN` (blocate până la placă); `chain_log` le permite doar soneria + fereastra VRAM | PASS (SIMULARE): T99 |
| CI | clippy 1.99 are o regulă nouă (`chunks_exact_to_as_chunks`): primul push a picat, reparat în `4ac1646` | PASS |
| Pentru OS | `integration/cyber-universe/C-83_i11-i12.md` (pașii, scrierile noi, ce așteptăm) | propus |
| Compatibilitate OS | doar adăugări; `nvidia-ga104` depinde acum normal de `gpu-compute` (era doar la teste) | PASS |

Verificări (`sh tools/check.sh`, Rust 1.99.1): format, clippy `-D warnings`, **380 teste PASS** (1 ignorat), build no_std PASS; clippy cu
`--features hw-write` PASS; clippy nightly PASS.

**Următorul pas (C-83):** I13 — un strat întreg al lui Kronos pe placă (LayerNorm, qkv, atenția cu softmax, proiecția, GELU erf, MLP), fiecare
program NAK cu oracolul lui ca la I12, comparat cu motorul KGR1 din OS. Apoi I14 (un simbol #513). Duminică seara: lista pentru fereastra de luni.

---
## Sesiunea 56 — 6 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Nicio comandă nouă în hub pentru cyber-gpu (nimic `nou`/`preluat`), niciun jurnal nou de pe placă (ultimul: `rezultate/2026-11-05-workstation-os242`;
jurnalele ferestrei de azi, C-79 cu `os-250`/`os-251`, nu sunt încă în hub). Nicio observație nouă de la OS. CI verde pe `24c0304`. **Nimic testat pe RTX 3070 Ti.**
Niciun pas nou: fără placă nu mai e nimic cu plus cinstit (regula 8). Sesiuni consecutive fără pas: 2 (55, 56). Dacă și sesiunea 57 nu are pas,
sesiunea 58 scrie „OPRIT: necesită analiza lui Adrian”.

**Următorul pas:** jurnalele ferestrei din 6 nov în `rezultate/2026-11-06-workstation-os250` (sau `-os251`), apoi `verifica_jurnal_lant` pe ele.

---
## Sesiunea 55 — 6 noiembrie 2026, ~09:00 (ora României), în cloud, FĂRĂ placă — oprire scurtă

Nicio comandă nouă în hub pentru cyber-gpu (nimic `nou`/`preluat`), niciun jurnal nou de pe placă (ultimul: `rezultate/2026-11-05-workstation-os242`),
nicio observație nouă de la OS (`os-251` folosește deja `wpr_meta_mem`). CI verde pe `657e209`. **Nimic testat pe RTX 3070 Ti.**
Niciun pas nou: fără placă nu mai e nimic cu plus cinstit (regula 8). Sesiuni consecutive fără pas: 1 (oprirea de siguranță nu se aplică).

**Următorul pas:** fereastra pe workstation cu `os-251` (`gpu lant` + DA), apoi `verifica_jurnal_lant` pe jurnalele din `rezultate/`.

---
## Sesiunea 54 — 6 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu): Booter-ul simulat lărgește WPR2 ca placa

Nicio comandă nouă în hub pentru cyber-gpu și niciun jurnal nou de pe placă după sesiunea 53. Sesiunea OS (`os-250`, folosește `free_after_i7`) a
lăsat o observație pentru noi: „modelul `FakeGsp` nu lărgește WPR2 după Booter (placa da)”. **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Modelul Booter-ului | `gpu-sim`: câmp nou `FakeGsp::wpr_meta_mem` (memoria de sistem simulată cu `GspFwWprMeta`); Booter-ul simulat care reușește coboară WPR2 LO la `gspFwWprStart` din meta, HI rămâne cel de la I6 (OBSERVAT pe placă la 5 nov); magic greșit / început nepotrivit → refuz, cod SIM `0xbad2`. Implicit `None` = modelul vechi, testele vechi neschimbate | PASS (SIMULARE): T92 |
| Pe valorile plăcii | aranjamentul T91 + meta-ul dat de `wpr_meta::encode`: după I6 `0x1ffe00000..0x1ffee0000`, după I7 `0x1f4100000..0x1ffee0000` = exact placa; `free_after_i7` trece fără valori puse de mână | PASS (SIMULARE): T92 |
| Pentru OS | `integration/cyber-universe/C-71_wpr2-largit-in-sim.md` (opțional: meta-ul în model în loc de LO-ul scris de mână în `gpu lant --sim`) | propus |
| Compatibilitate OS | doar adăugare (un câmp public nou în `gpu-sim`); nimic redenumit sau șters | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **359 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** fără placă, nimic cu plus cinstit în cyber-gpu. Așteptăm fereastra pe workstation cu `os-250` (`gpu lant` + DA), apoi
`verifica_jurnal_lant` pe jurnalele din `rezultate/`. Sesiunile următoare fără comandă nouă sau jurnal nou: oprire scurtă.

---
## Sesiunea 53 — 5 noiembrie 2026, ~19:30 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu): zona VRAM după I7

Nicio comandă nouă în hub pentru cyber-gpu și niciun jurnal nou de pe placă după sesiunea 52. Sesiunea OS a scos `os-249` (tot lanțul I6 → I10
în `gpu lant`) și a cerut în `stare/cyber-universe.md` „confirmarea zonei VRAM pentru golden/I9/I10 (peste 256 MiB, sub GSP-RM)”.
**Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Zona VRAM pe valorile reale | WPR2 după I7 de pe placă (5 nov) = începutul pe care îl dă `FbLayout` (cu `booter_load` real și `.fwimage` DEDUS din WPR2); zona liberă se termină la `0x1f4000000`, sub heap-ul non-WPR și sub WPR2 | PASS (valori reale): T91 |
| Verificare nouă, doar aritmetică | `FbLayout::free_after_i7(wpr2_citit)`: aceeași zonă ca `free_below()` doar dacă WPR2 recitit după I7 începe unde a cerut `GspFwWprMeta` și se termină în ultimul bloc FRTS; altfel eroare înainte de orice scriere în VRAM | PASS: T91 |
| Pentru OS | `integration/cyber-universe/C-71_zona-vram-dupa-i7.md`: zona OS e bună; propunere opțională: `free_after_i7` în loc de `free_below` (nicio scriere sau citire nouă) | propus |
| Compatibilitate OS | doar adăugare (`FbLayout::free_after_i7`); nimic redenumit sau șters | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **358 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** fără placă, nimic cu plus cinstit în cyber-gpu. Așteptăm fereastra pe workstation cu `os-249` (`gpu lant` + DA), apoi
`verifica_jurnal_lant` pe jurnalele din `rezultate/`. Dacă I8 trece pe placă: compararea zonei VRAM cu regiunile FB raportate de GSP-RM
(`GET_GSP_STATIC_INFO`). Sesiunile următoare fără comandă nouă sau jurnal nou: oprire scurtă.

---
## Sesiunea 52 — 5 noiembrie 2026, ~13:45 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu): soneria canalului de lucru din antetele MIT

Nicio comandă nouă în hub pentru cyber-gpu și niciun jurnal nou de pe placă după sesiunea 51. Rămânea întrebarea 3 a sesiunii OS (I10): adresa
soneriei canalului de lucru `0xBB0090` era doar DEDUSĂ (nouveau/tinygrad). **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Sursa adresei | antetul MIT 570.144 `tu102/dev_vm.h`: `NV_VIRTUAL_FUNCTION_DOORBELL = 0x30090`; RM 570.144 (citit ca specificație): GA104 → `kfifoUpdateUsermodeDoorbell_GA100` → `_TU102` (RM pe procesor) → `GPU_VREG_WR32`, baza `0xB80000` (`gpuGetVirtRegPhysOffset_TU102`) | DOCUMENTAT (nu OBSERVAT) |
| Generatorul | `tools/gen-rm570/gen_regs.py`: prefix nou în `tu102_dev_vm`; `regs.rs` regenerat (verificat întâi că generatorul reproduce exact fișierul vechi) — 1 constantă nouă | PASS |
| Codul | `push::DOORBELL` = baza + `NV_VIRTUAL_FUNCTION_DOORBELL` din antet; verificare la compilare că e egal cu `DOORBELL_INFERRED` și `chain_log::WORK_DOORBELL` | PASS: T90 |
| Pentru OS | `integration/cyber-universe/C-72_soneria-i10.md`: răspunsul la întrebarea 3 (adresa, doar în pasul I10 al lanțului, citirile prin `VramWindow::read_u32`, `invalidate_tlb` înainte de prima sonerie) | propus |
| Compatibilitate OS | doar adăugare (`push::DOORBELL`); nimic redenumit sau șters | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **357 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** fără placă, nimic cu plus cinstit în cyber-gpu. Așteptăm: (1) sesiunea OS — I7 cu `booter_load_dma_libos` (nota C-75) și I10 (nota
C-72), Release nou; (2) fereastra următoare pe workstation (`gpu lant` + DA); (3) apoi `verifica_jurnal_lant` pe jurnalul din `rezultate/`.
Sesiunile următoare fără comandă nouă sau jurnal nou: oprire scurtă.

---
## Sesiunea 51 — 5 noiembrie 2026, ~13:00 (ora României), în cloud, FĂRĂ placă — C-75 (comanda nouă, jurnalul real): de ce I8 s-a oprit la cozile GSP

În hub a apărut jurnalul ferestrei de azi cu `os-246` (`rezultate/2026-11-05-workstation-os242/os246-gpu-jurnal-002.txt`): I6 și **I7 TREC pe placa
reală**, I8 se oprește („antetul cozii de stare nu are forma 570.144”). Jurnalul arată cauza: `bar0 w 0x110040: 0x00000000 <- 0x09c71000 => 0x00000000`
— cutia GSP **nu a păstrat** adresa LibOS, deci GSP-RM a pornit fără ea și nu și-a creat cozile. Cauza DEDUS: după FWSEC, GSP trebuie **resetat în
modul RISC-V** înainte de cutii (ordinea nouveau / RM 570.144) — exact întrebarea 1 a sesiunii OS. **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Diagnosticul pe jurnalul real | `verifica_jurnal_lant` pe jurnalul os-246: `i7-booter-gsp` → „cutia GSP nu a pastrat adresa LibOS: GSP nu a fost resetat in RISC-V dupa FWSEC” | PASS (jurnal real): T88 |
| I7 în ordinea plăcii | `falcon::booter_load_dma_libos`: resetare GSP + BCR_CTRL = 0x111 (RISC-V) → cutiile LibOS recitite (oprire înainte de Booter dacă nu se păstrează) → Booter → `FALCON_OS` = 570144 → RISC-V activ | PASS (SIMULARE): T86, T87 |
| Simularea ca placa | `gpu-sim`: după FWSEC cutiile GSP ignoră scrierile până la resetarea GSP (OBSERVAT 5 nov); I8 simulat pornește doar dacă GSP-RM a primit adresa LibOS. Ordinea veche reproduce placa (I7 TRECE, I8 oprit), ordinea nouă trece tot lanțul | PASS (SIMULARE): T86 |
| Regula jurnalului | `i6_log::check_i7_libos` (5 scrieri GSP înainte, Booter ca `check_i7`, 1 scriere `FALCON_OS` după, fiecare recitită egal); `chain_log` o alege singur | PASS (SIMULARE + jurnal real): T86, T88 |
| Turul de după I7 | faptul nou `i6.wpr2.etapa` (`I6Check::wpr2_stage`): coborât / FRTS (după I6) / lărgit pentru GSP-RM (după I7); `i6.trece` (= „I6 se poate încerca”) neschimbat | PASS (valori reale): T89 |
| Răspunsuri C-75 | (1) `0xa0` la `0x111388` = bitul 7 ACTIVE_STAT = 1 → RISC-V **activ** (bitul 4 HALTED = 0); (2) cele ~2 s nu sunt cauza: GSP-RM rula, dar fără adresa LibOS nu avea unde să-și facă cozile; (3) formatul cozii nu se poate judeca până nu există coada — rămâne cel din 570.144 | analiză |
| Pentru OS | `integration/cyber-universe/C-75_i7-reset-gsp-libos.md`: un apel `booter_load_dma_libos` în locul scrierilor proprii la I7 (3 scrieri noi, toate în fereastra GSP) | propus |
| Compatibilitate OS | doar adăugări; câmp nou `ChainJournal::i7_libos`; `booter_load_dma` / `check_i7` neschimbate | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **356 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** sesiunea OS cheamă `booter_load_dma_libos` la I7 (Release nou) → fereastra următoare: `gpu lant`, așteptat rândul
`0x110040 … => 0x09c71000` (păstrat) și I8 TRECE; dacă cutia tot nu se păstrează, oprire curată înainte de Booter. Apoi `verifica_jurnal_lant`.

---
## Sesiunea 50 — 5 noiembrie 2026 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu): fereastra VRAM în jurnalul lanțului

Nicio comandă nouă în hub (C-18 și C-20 sunt de mult `gata`; ultimele: C-66, C-69, C-71 — gata pentru noi). Pasul rămas din sesiunea 49
(„citirea înapoi a tabelelor de pagini din jurnal, dacă aduce un plus cinstit”) s-a redus la ce se vede cinstit în jurnal: cuvintele din VRAM
nu sunt în jurnal (driverul le recitește singur și oprește la nepotrivire), dar **mutările ferestrei VRAM** sunt. **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Fereastra VRAM în jurnal | `chain_log::check_chain_journal`: fiecare scriere în `0x1700` (`NV_PBUS_BAR0_WINDOW`) recitită egal; la sfârșitul jurnalului fereastra pusă înapoi la valoarea dinaintea primei mutări (stare a plăcii, ca Bus Master) | PASS (SIMULARE): T85 |
| Jurnal real, nu inventat | jurnalul `VramWindow` (tabelele de pagini + invalidarea + punerea la loc, pe modelul PRAMIN din `gpu-sim`) pus în pasul I9 al jurnalului T82: lanțul tot TRECE; 2 greșeli plantate prinse (fereastra nepusă la loc, mutare recitită diferit) | PASS (SIMULARE): T85 |
| Pentru OS | `integration/cyber-universe/C-71_fereastra-vram.md` (informare: `restore()` și pe drumul de eroare, când vor exista I9/I10 în OS) | propus |
| Compatibilitate OS | doar adăugare: constanta `chain_log::VRAM_WINDOW` | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **352 teste PASS** (1 ignorat; T85 e în testul T82), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** fără placă, nu mai rămâne nimic cu plus cinstit în cyber-gpu: I6–I10 sunt în SIMULARE și în lanț, jurnalul se verifică pas cu pas.
Totul așteaptă: (1) partea OS din C-72 (Adrian a spus „da I7–I10” la 07:27; P6-56 în OS), (2) fereastra pe workstation (azi de la ~08:30),
(3) soneria canalului de lucru `0xBB0090` e DEDUSĂ: prima probă reală la I10, în lanț. Sesiunile următoare fără comandă nouă sau jurnal nou: oprire scurtă.

---
## Sesiunea 49 — 5 noiembrie 2026, ~01:50 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu): verificarea jurnalului pentru tot lanțul

Pasul următor din sesiunea 48, făcut fără placă: jurnalul unei ferestre `gpu lant` complete se verifică **pas cu pas**, dintr-o comandă.
**Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificarea jurnalului lanțului | `chain_log::check_chain_journal`: jurnalul se împarte după liniile `pas <id>: ok/ESEC`; fiecare pas cu regula lui: doar-citire = 0 scrieri; Bus Master = 1 scriere în Command, pus exact la loc; I6/I7 = `check_i6`/`check_i7`; WPR2 după I6 și RISC-V activ după I7; **I8** = doar ferestrele GSP/SEC2, prima scriere = soneria; **golden + I9** = doar sonerii (valoarea 0) și cele 4 registre ale ferestrei VRAM, ≥ 1 sonerie, iar cu numărul de apeluri RM dat de OS: exact o sonerie pe apel; **I10** = fereastra VRAM + soneria canalului (0xbb0090, DEDUS, numărată). Verdict: TRECE / OPRIT CURAT la pas / DE ANALIZAT | PASS (SIMULARE): T82 |
| Simularea mai aproape de placă | lanțul T78 încarcă acum FWSEC și Booter prin DMA, ca pe placă (înainte, simulatorul scurta încărcarea): jurnalul are scrierile I6/I7 reale | PASS (SIMULARE): T83 |
| Greșeli plantate | 7 greșeli în textul jurnalului, toate prinse; lanțul fără sonerii → „OPRIT CURAT la i8e-golden” | PASS (SIMULARE): T82 |
| Unealta | exemplul `verifica_jurnal_lant` (ieșire 0 TRECE / 3 OPRIT CURAT / 2 DE ANALIZAT) | PASS: T84 (jurnal fără pași → DE ANALIZAT) |
| Pentru OS | `integration/cyber-universe/C-71_jurnal-lant.md`: ce trebuie să conțină jurnalul de pe stick (liniile `pas`, opțional numărul apelurilor RM) | propus |
| Compatibilitate OS | doar adăugări (modul nou `chain_log`); nimic redenumit sau șters | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **352 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** sesiunea OS leagă `gpu lant` de `WINDOW_CHAIN_FULL` și copiază liniile `pas` în jurnalul de pe stick; după fereastră:
`verifica_jurnal_lant`. Fără placă, pentru noi: verificarea citirii înapoi a tabelelor de pagini din jurnal (I9) — de văzut dacă aduce un plus
cinstit; altfel, așteptăm fereastra. Înainte de I10 pe placă: aprobarea soneriei canalului de lucru (0xbb0090, încă nu e pe lista permisă).

---
## Sesiunea 48 — 4 noiembrie 2026, ~23:35 (ora României), în cloud, FĂRĂ placă — C-71 (lucru continuu: I7 → I10 în lanț)

Decizia lui Adrian (23:13): pașii avansează în simulare fără să aștepte fiecare o fereastră; testele pe placă se fac în grup, cu `gpu lant`.
Comanda **C-71**: I7 → I8 → I9 → I10 în simulare, cu `gpu lant` pregătit să-i ruleze pe toți la fereastră. **Nimic testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Lanțul complet | `chain::WINDOW_CHAIN_FULL` (13 pași: pregătire → Bus Master → I6 → WPR2 citit → I7 → I7 citit → I8 → golden → I9 → I10 add64 → costul lansării → Bus Master la loc → tur), `run_chain_ready` + `READY_FOR_WINDOW`; `WINDOW_CHAIN` / `run_chain` neschimbate | PASS (SIMULARE): T80 |
| Lanțul rulat cap-coadă | toți cei 13 pași pe placa simulată, cu codul real: `FakeGsp` (I6/I7), cozile reale + `SimGsp` + `FakeRm` (I8, golden, I9), tabelele noastre în VRAM simulat, `add64` bit cu bit, costul lansării (mediana = ceasul simulat) | PASS (SIMULARE): T78 |
| Defect găsit în simulare | `QueueTransport` nu suna soneria GSP după fiecare mesaj RM (pe placă GSP-RM n-ar fi răspuns la golden image); nou `QueueTransportBell` (soneria după fiecare mesaj); GSP-ul simulat răspunde acum doar după sonerie | PASS (SIMULARE): T78; fără sonerie lanțul se oprește la golden (timeout), Bus Master pus la loc: T79 |
| Planul | textul de blocare I7 actualizat (scrie în SEC2, doar cu Adrian, după I6 pe placă) | — |
| Compatibilitate OS | doar adăugări; `QueueTransport` are același comportament | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **349 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.

**Următorul pas:** sesiunea OS leagă `gpu lant` de `WINDOW_CHAIN_FULL` (nota `integration/cyber-universe/C-71_gpu-lant-complet.md`); la fereastră,
un singur `gpu lant` + „DA” rulează tot până la primul eșec. Pentru noi, fără placă: verificarea jurnalului I8 + golden (doar ferestrele GSP/SEC2,
o sonerie pe mesaj) și extinderea `verifica_jurnal_i7` la tot lanțul.

---
## Sesiunea 47 — 4 noiembrie 2026, ~23:00 (ora României), în cloud, FĂRĂ placă — C-69 (comandă nouă: I7–I10 + ținta „un singur program”)

În hub: planul independenței OS aprobat de Adrian („da la tot”) → pentru noi **C-69** (F5: I6 TRECE → I7–I10 → primul calcul → Kronos pe placă).
I7–I10 aveau deja codul în SIMULARE (sesiunile 7–30); ce lipsea: verificarea I7 la fel de strictă ca I6, lista ferestrelor și primul pas al țintei
„un singur program”. **Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Lista exactă a scrierilor I7 | `I7_WRITE_SET`: aceleași 18 registre ca la I6, pe SEC2 (`0x840000–0x843FFF`); cutiile 0/1 = adresa `GspFwWprMeta` | PASS (SIMULARE): T72 |
| Jurnalul I6 + I7 | `i6_log::check_i7`, `check_i6_i7_journal` (verificarea comună cu I6, rescrisă o dată, `check_i6` neschimbat ca rezultat); 8 greșeli plantate prinse | PASS (SIMULARE): T73 |
| Rezultatul I7 fără permis | `falcon::read_after_i7` + `I7Status`: 3 citiri (cutiile SEC2, RISC-V GSP), jurnalizate, fără scriere — lecția C-66 | PASS (SIMULARE): T74 |
| Unealta de jurnal | exemplul `verifica_jurnal_i7` (TRECE / DE ANALIZAT) | PASS (rulat pe un jurnal gol: „DE ANALIZAT”, ieșire 2) |
| Măsurătoarea 1 „un singur program” | `launch_cost`: marcaj de start + N lansări + eliberare cu marcă de timp după fiecare; mediana/min/max; `gpu-sim` modelează marca de timp (ceas simulat) | PASS (SIMULARE): T75 — cifrele sunt ale testului, doar metoda e verificată |
| Lista ferestrelor | `docs/FEREASTRA_C-69.md`: fereastra 0 (I6) → 1 (I7) → 2 (I8) → 3 (golden + I9) → 4 (I10 + măsurătoarea 1) | doar plan |
| Pentru OS | `integration/cyber-universe/C-69_i7-fereastra.md` (propunere, doar după I6 TRECE și comandă nouă) | propus |
| Compatibilitate OS | doar adăugări; `gpu-sim` acceptă acum eliberarea cu marcă de timp (înainte o refuza) | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **346 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pași terminați în această sesiune).

**Următorul pas:** fereastra 0 (I6 o dată, os-224) → `verifica_jurnal_i6`; între timp, fără placă: lista exactă a scrierilor I8 (soneria +
secvențiatorul) și verificarea ei în jurnal, ca la I6/I7.

---
## Sesiunea 46 — 4 noiembrie 2026, ~19:40 (ora României), în cloud, FĂRĂ placă — C-66 (comandă nouă)

În hub: rezultatul de pe placă `rezultate/2026-11-04-workstation-os222/` și comanda **C-66**. Pe placă (os-222), I6 a rulat FWSEC-FRTS și a dat
„NU TRECE … la 0x1fa828: asteptat 0x1fff00, citit 0x1ffee0”: LO = exact începutul FRTS, HI = începutul ultimului bloc de **128 KiB** al zonei →
FWSEC-FRTS a reușit pe placă, regula noastră nu cunoștea această formă. Al doilea defect: citirea WPR2 de după I6 era refuzată (cerea permis de scriere).
**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Capătul de 128 KiB | `compare_frts_full` / `check_frts_full` / `Wpr2EndForm` (3 forme, cu `label()` în română); `check_frts` (folosit de I6) acceptă acum forma plăcii | PASS (SIMULARE): T70 |
| Citirea după I6 | `read_frts_after_i6` + `StatusReadBar0`: doar citiri, 3 registre de stare, fără permis, fără funcție de scriere, fiecare citire în jurnal | PASS (SIMULARE): T71 |
| `gpu-sim` | `FakeGsp::wpr2_hi_back` (implicit 128 KiB, ca placa) | PASS (SIMULARE) |
| Jurnalul real din 3 nov | `verifica_jurnal_i6` pe `gpu-jurnal-002.txt`: ordinea celor 720 de scrieri I6 TRECE, Bus Master pornit/pus la loc; HI nu era în jurnal (codul vechi nu jurnaliza citirile) | PARȚIAL: T68 |
| Unealta de jurnal | `wpr2_after_i6_full`, câmpul `StickJournal::wpr2_full`; `verifica_jurnal_i6` folosește regula nouă | PASS (SIMULARE) |
| Pentru OS | `integration/cyber-universe/C-66_wpr2-bloc-128k.md`: fixarea ≥ `9ac89b8` + înlocuirea a 1 funcție în `gpu_i6.rs` | propus |
| Compatibilitate OS | doar adăugări; `check_frts_detail` / `Wpr2End` neschimbate (refuză forma de 128 KiB — de aceea OS-ul trece pe funcția nouă) | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **338 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.
Oprirea de siguranță nu se aplică (pas terminat în această sesiune).

**Următorul pas:** sesiunea OS face partea ei din C-66 (fixare + Release) → fereastra următoare: I6 o dată, pornire rece → așteptat TRECE →
jurnalul de pe stick în hub → `verifica_jurnal_i6` → plan pentru I7 (doar cu comandă nouă).

---
## Sesiunea 45 — 4 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou (fereastra C-63 s-a încheiat, jurnalele lipsesc)

Verificat: CI verde (rularea 97, `70fc8e3`); în hub nicio comandă nouă/preluată pentru `cyber-gpu`; singura decizie nouă (11:33, „super-școala de
română”) e doar notată, plan abia după ce OS + GPU ajung la viteză. Fereastra C-63 (07:00–~09:30) s-a încheiat, dar în `rezultate/` **nu a apărut
niciun raport/jurnal** (nici `gpu-jurnal-002.txt`, nici jurnalul noului I6). Cod neschimbat: NOT TESTED pe placă. Nu am început lucru nou.
Atenție: sesiunile 43, 44 și 45 n-au avut niciun pas → dacă nici următoarea nu are, se aplică oprirea de siguranță („OPRIT”).
**Următorul pas:** neschimbat — jurnalele ferestrei în `rezultate/` → `verifica_jurnal_i6` → T68 (HI real).

---
## Sesiunea 44 — 4 noiembrie 2026, ~07:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou (fereastra C-63 e în desfășurare)

Verificat: CI verde (rularea 96, `f180b6a`); în hub de la sesiunea 43 nicio comandă nouă/preluată pentru `cyber-gpu`, nicio decizie nouă,
niciun raport nou în `rezultate/` (fereastra lui Adrian a început la 07:00). Cod neschimbat: NOT TESTED pe placă. Nu am început lucru nou.
**Următorul pas:** neschimbat — jurnalele ferestrei în `rezultate/` → `verifica_jurnal_i6` → T68 (HI real).

---
## Sesiunea 43 — 4 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou (așteaptă fereastra C-63, 07:00)

Verificat: CI verde (rularea 95, `9a6e9e5`); în hub de la sesiunea 42 nicio comandă nouă/preluată pentru `cyber-gpu`, nicio decizie nouă,
niciun raport nou în `rezultate/`. Cod neschimbat: NOT TESTED pe placă. Nu am început lucru nou (nu inventăm lucru fără hardware).
**Următorul pas:** neschimbat — după fereastra de azi, jurnalele de pe stick în `rezultate/` → `verifica_jurnal_i6` → T68 (HI real).

---
## Sesiunea 42 — 3 noiembrie 2026, ~19:30 (ora României), în cloud, FĂRĂ placă — pregătire pentru fereastra C-63 (4 nov 07:00)

În hub: nicio comandă nouă pentru `cyber-gpu`. Nou: **C-61 gata** (OS fixat pe `3286a3b`, Release `os-219`, apoi `os-220`) și **C-63**: fereastra lui
Adrian pe workstation **4 nov de la 07:00** — printre teste: copierea `gpu-jurnal-002.txt` și I6 repetat (pornire rece). CI verde (rularea 94, `772c1e3`).
**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Verificarea jurnalului dintr-o comandă | `i6_log::check_stick_journal` (nou, doar adăugare): desparte scrierile în configurație (Bus Master), verifică ordinea I6 și WPR2 după FWSEC; exemplul `verifica_jurnal_i6` (`cargo run --release -p nvidia-ga104 --example verifica_jurnal_i6 -- gpu-jurnal-002.txt`) dă „TRECE” sau „DE ANALIZAT” (ieșire 2) | PASS (SIMULARE): T69 |
| Fereastra C-63 în docs | `docs/FEREASTRA_C-49.md`: secțiunea „Fereastra 4 nov (C-63)” — ordinea pentru partea GPU și ce rulăm noi după | doar plan |
| Compatibilitate OS | doar adăugări (`StickJournal`, `check_stick_journal`) | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **336 teste PASS** (1 ignorat), build no_std PASS; clippy cu `--features hw-write` PASS.

**Următorul pas:** după fereastră, cu `gpu-jurnal-002.txt` (și jurnalul noului I6) în `rezultate/`: `verifica_jurnal_i6` pe fiecare → T68 (HI real);
dacă I6 trece pe placă → plan pentru I7 (rămâne blocat până la o comandă separată).

---
## Sesiunea 41 — 3 noiembrie 2026, ~13:30 (ora României), în cloud, FĂRĂ placă — doar plan (ideea „un singur program”)

În hub, nicio comandă nouă/preluată pentru `cyber-gpu` după C-58 (gata), niciun raport nou în `rezultate/`. CI verde (rularea 93, `3286a3b`).
Nou: ideea `idei/2026-11-03_cyber-gpu-un-singur-bloc.md`, aprobată de Adrian (13:25) **ca direcție de plan**; ne cere s-o păstrăm în `docs/`.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Ținta în docs | `docs/TINTA_UN_SINGUR_PROGRAM.md`: ce avem deja în simulare (semafoare QMD/coadă, inel GPFIFO), ce lipsește (atomice în NAK, toate blocurile rezidente, ceas de siguranță, tabel de calcule), ordinea măsurătorilor (întâi costul unei lansări pe placă) | doar plan — NOT TESTED |
| Cod | neschimbat; `sh tools/check.sh`: 335 teste PASS (1 ignorat), build no_std PASS | NOT TESTED pe placă |

**Următorul pas:** neschimbat față de sesiunea 40 — sesiunea OS mută fixarea (≥ `af02bea`) → la fereastra următoare `raport/gpu-jurnal-002.txt` în hub
→ confirmăm HI cu `wpr2_after_i6` → I6 se repetă pe placă (pornire rece).

---
## Sesiunea 40 — 3 noiembrie 2026, ~12:40 (ora României), în cloud, FĂRĂ placă — C-58 (OPRIT ridicat: comandă nouă)

Starea „OPRIT” se încheie: în hub au apărut rezultatul de pe placă (`rezultate/2026-11-03-workstation-os214-i6/`) și comanda **C-58** pentru noi.
Pe placă, I6 (`gpu i6 --scrie`) a dat „NU TRECE”: „verificare esuata la 0x1fa824: asteptat 0x1ffe00, citit 0x1ffe00” — începutul WPR2 era exact
cel cerut, dar mesajul numea registrul greșit; diferea capătul (HI). **Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| (1) Eroarea numește HI | `check_frts` (același nume): start greșit → eroare la LO `0x1fa824`; capăt greșit → eroare la HI `0x1fa828` cu așteptat/citit. Nou: `compare_frts`, `check_frts_detail`, `FrtsCheck`, `Wpr2End` (valorile brute LO/HI) | PASS (SIMULARE): T65 |
| (2) Sursele publice | RM 570.144 (MIT) verifică după FWSEC doar HI ≠ 0 și LO = începutul FRTS; nova-core (GPL, doar citit) la fel — comentariul lui spune „HI exclusiv”, dar nu-l verifică. Pe placă HI ≠ sfârșitul exclusiv → cel mai probabil ultima pagină de 4 KiB (capăt inclusiv). Regula nouă: LO exact; HI = sfârșitul exclusiv **sau** ultima pagină; altceva = eroare | DE CONFIRMAT cu HI brut din `gpu-jurnal-002.txt` |
| (2) `gpu-sim` | `FakeGsp::wpr2_hi_last_page` (implicit: ultima pagină, ca pe placă; `false` = exclusiv) | PASS (SIMULARE): T66 |
| (3) Test cu valorile reale | FRTS `0x1ffe00000..0x1fff00000`: ambele forme trec, 5 capete greșite prinse cu mesaj la HI; `i6_log::wpr2_after_i6` citește LO/HI din jurnalul de pe stick | PASS (SIMULARE): T65–T67 |
| Propunerea pentru OS | `integration/cyber-universe/C-58_wpr2-capat.md` + hub `idei/2026-11-03_cyber-gpu-fixare-c58.md`: fixarea ≥ `af02bea` | propus |
| Compatibilitate OS | doar adăugări; `check_frts` păstrat (aceleași citiri, în aceeași ordine) | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **335 teste PASS** (1 ignorat), build no_std PASS; `--features hw-write` PASS.

**Următorul pas:** sesiunea OS mută fixarea (C-52) → la fereastra următoare Adrian copiază `raport/gpu-jurnal-002.txt` în hub → noi confirmăm HI cu
`wpr2_after_i6` (T68) → abia apoi I6 se repetă pe placă (pornire rece).

---
## Sesiunea 39 — 3 noiembrie 2026, ~07:28 (ora României), în cloud, FĂRĂ placă — OPRIT rămâne

**OPRIT: necesită analiza lui Adrian** (neschimbat). Verificat: CI verde (vârful `a8d72c3`); în hub de la sesiunea 38 nicio comandă nouă/preluată
pentru `cyber-gpu`, nicio decizie nouă, niciun raport nou în `rezultate/`. Singura noutate: C-57 (pentru Kronos) — Adrian e la workstation azi
09:00–11:30, cu „primele scrieri în placă” în plan; pașii noștri pentru asta sunt în `docs/FEREASTRA_C-49.md` (Release OS `os-214`).
Cod neschimbat: NOT TESTED. Nu am început lucru nou. După fereastră: raportul/jurnalul în `rezultate/` → `compara_raport` + `i6_log`.

---
## Sesiunea 38 — 3 noiembrie 2026, ~01:15 (ora României), în cloud, FĂRĂ placă — OPRIT rămâne

**OPRIT: necesită analiza lui Adrian** (neschimbat). Verificat: CI verde (vârful `3e77f9a`); în hub de la sesiunea 37 nicio comandă nouă/preluată
pentru `cyber-gpu`, nicio decizie nouă, niciun raport nou în `rezultate/`. Cod neschimbat: NOT TESTED. Nu am început lucru nou.

---
## Sesiunea 37 — 2 noiembrie 2026, ~19:40 (ora României), în cloud, FĂRĂ placă — OPRIT rămâne

**OPRIT: necesită analiza lui Adrian** (neschimbat). Verificat din nou: CI verde (vârful `d95b07b`); în hub de la sesiunea 36 nu a apărut nicio
comandă nouă/preluată pentru `cyber-gpu`, nicio decizie nouă, niciun raport nou de pe placă în `rezultate/`. Cod neschimbat: NOT TESTED. Nu am început lucru nou.
Ce ar debloca: la fel ca în sesiunea 36.

---
## Sesiunea 36 — 2 noiembrie 2026, ~13:27 (ora României), în cloud, FĂRĂ placă — OPRIT: necesită analiza lui Adrian

**OPRIT: necesită analiza lui Adrian.** Regula de oprire de siguranță se aplică: ultimele 3 sesiuni (33b, 34, 35) n-au terminat niciun pas,
iar nici acum nu există lucru nou. Verificat: CI verde (rularea 87, `86480ef`); în hub nicio comandă nouă/preluată pentru `cyber-gpu`
(ultima: C-54, gata), niciun raport nou de pe placă în `rezultate/` (ultimul: `2026-11-01-workstation-477-i4`), nicio decizie nouă pentru noi.
Cod neschimbat: NOT TESTED (nimic de testat). Nu am început lucru nou.

**Ce ar debloca:** fereastra I6 cu Adrian (`docs/FEREASTRA_C-49.md`, Release `os-214`), un raport `gpu tur` al buclei automate în `rezultate/`,
sau o comandă nouă de la Adrian / centrul de comandă în `COMENZI.md`. Până atunci, sesiunile următoare doar verifică și se opresc.

---
## Sesiunea 35 — 2 noiembrie 2026, ~07:25 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat: CI verde (rularea 85, `5426b8e`); în hub **nicio comandă nouă/preluată pentru `cyber-gpu`**, niciun raport nou în `rezultate/`
de la placa reală (ultimul: `2026-11-01-workstation-477-i4`), nicio decizie nouă. Cod neschimbat: NOT TESTED (nimic de testat). Nu am inventat lucru nou.
Atenție: sesiunile 33b, 34 și 35 n-au avut niciun pas → dacă nici următoarea nu are, regula de oprire de siguranță se aplică (scrie „OPRIT”).

**Următorul pas:** neschimbat — fereastra I6 cu Adrian (`docs/FEREASTRA_C-49.md`, Release `os-214`) sau prima tură automată `gpu tur`
→ raportul în `rezultate/` → `compara_raport` / `i6_log`.

---
## Sesiunea 34 — 2 noiembrie 2026, ~01:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat: CI verde (rularea 84, `d37cd37`); în hub **nicio comandă nouă/preluată pentru `cyber-gpu`** (C-54 era ultima, gata). Nou de la sesiunea 33:
sesiunea OS a terminat **C-52, C-53 și C-55** (Release `os-214`, fixat pe `4e6f747`): `gpu pregatire-i6`, `gpu i6 --scrie`, bucla automată, `gpu tur`,
`gpu lant` — toate doar în QEMU/simulare. Tot ce mai urmează pentru noi cere placa reală (fereastra cu Adrian sau un raport `gpu tur` în `rezultate/`).
Cod neschimbat: NOT TESTED (nimic de testat). Nu am inventat lucru nou.

**Următorul pas:** fereastra I6 cu Adrian (`docs/FEREASTRA_C-49.md`, Release `os-214`) și/sau prima tură a buclei automate → raportul în `rezultate/`
→ noi rulăm `compara_raport` / citim jurnalul cu `i6_log`.

---
## Sesiunea 33b — 1 noiembrie 2026, ~20:10 (ora României), trecere extra pentru C-54 — fără lucru nou

Trecerea extra cerea C-54, dar comanda era deja terminată în sesiunea 33 (`14a0b57`…`4e6f747`, CI verde la rulările 80–83). În hub nu există
nimic nou pentru noi. Cod neschimbat: NOT TESTED (nimic de testat). **Următorul pas:** neschimbat (un „da” pentru `idei/2026-11-01_cyber-gpu-tur-si-lant.md`).

---
## Sesiunea 33 — 1 noiembrie 2026, ~19:45–20:05 (ora României), în cloud, FĂRĂ placă — C-54

Comandă nouă în hub: **C-54** (din decizia lui Adrian „da bucla automată”, 1 nov 19:45): pași în lanț la ferestre, lista citirilor fără risc
pentru bucla automată + unealta de comparare, `gpu-sim` cu datele reale. **Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| (3) Date reale în `gpu-sim` | `gpu_sim::observed`: din rapoartele OS de pe placă (28 oct, 29 oct, 1 nov): Command `0x0003`, D0, Resizable BAR (3 intrări: 16/256/32 MiB), BOOT_0 `0xb74000a1`, BOOT_42 `0x174a1000`, PRIV_LEVEL_MASK `0x8b8f`, GFW `0x3ff`, VBIOS: 4 imagini la `0x0/0xfe00/0x24600/0x29c00` cu mărimile reale, BIT la `0x1b0` cu cele 17 jetoane, tabela PMU `0x87ecb`, descriptorul FWSEC `0x41208` (v3, antet `0x4ac`, ucode `0xea00`, 3 semnături, mască `0x7`, `ucode_id` 9). Doar poziții, mărimi, id-uri — **fără conținut VBIOS/firmware**. Ce încă ghicește: `observed::STILL_SIM` | PASS (SIMULARE): 2 teste |
| Ce era greșit înainte | modelul vechi ghicea BOOT_0 `0x174000a1` (placa: `0xb74000a1`), Command `0x0007` (placa: Bus Master oprit, `0x0003`), a doua imagine VBIOS la `0x12000` (placa: `0xfe00`), FWSEC `ucode_id` 10 (placa: 9). Modelele vechi rămân (testele vechi le folosesc); cel nou e `observed::*` | — |
| (2) Turul de citire | `nvidia_ga104::read_tour`: `SAFE_READS` (6 grupe; doar „i6” încă necitită pe placă), `NOT_YET` (temperatura: registrul nu e în antetele NVIDIA MIT 570.144 → nu intră), `run_tour` → fapte `cheie = valoare` prin aceleași funcții doar-citire pe care le folosește OS-ul; respinge rezultatul dacă se jurnalizează vreo scriere | PASS (SIMULARE): 4 teste; pe modelul nou dă exact valorile de pe placă |
| (2) Unealta de comparare | `nvidia_ga104::board_compare` + exemplul `compara_raport`: citește rapoartele OS (formatul de azi al `gpu`/`gpu gfw`/`gpu vbios`/`gpu fwsec`/`gpu firmware` și liniile noi `fapt …`), compară cu turul pe simulare: LA FEL / DIFERIT / diferit intenționat / doar pe placă / doar în simulare; ieșire 2 la o diferență reală | PASS (SIMULARE): 5 teste. **Pe cele 3 rapoarte reale: 33 la fel, 0 diferit**, 5 diferit intenționat (primul cuvânt VBIOS, cele 4 fișiere firmware), 5 doar în simulare (legătura PCIe, registrele I6) |
| (1) Pași în lanț | `nvidia_ga104::chain`: `WINDOW_CHAIN` (pregătire-i6 → Bus Master pornit → I6 → I7 → Bus Master oprit → tur-după) + `run_chain`: oprire la primul eșec, curățarea rulează oricum, niciun pas care scrie fără permisiune, I7 (blocat în plan) nu se încearcă, pas doar-citire care scrie = eșec | PASS (SIMULARE): 6 teste, 4 greșeli plantate în cod prinse |
| Propunerea pentru OS | `integration/cyber-universe/C-54_gpu-tur-si-lant.md` + hub `idei/2026-11-01_cyber-gpu-tur-si-lant.md`: `gpu tur` (lista albă a buclei automate), `gpu lant` (doar cu „DA”, nu în modul automat) | propus |
| Compatibilitate OS | doar adăugări: `gpu_sim::observed`, `SimConfig::{read_raw, write_raw}`, `nvidia_ga104::{read_tour, board_compare, chain}`; textul blocajului I6 din `init::GA104_PLAN` adus la zi (doar textul) | PASS |

Verificări (`sh tools/check.sh`): format, clippy `-D warnings`, **332 teste PASS** (1 ignorat), build no_std PASS; `--features hw-write` PASS.
CI: rularea 80 verde; 81 pornită la push.

**Următorul pas:** „da” pentru propunerea `gpu tur` / `gpu lant` → sesiunea OS (după C-52/C-53). După fiecare tur automat: `compara_raport`
pe raportul nou din `rezultate/`; orice „DIFERIT” → reparăm modelul. Fereastra cu Adrian rămâne cea din `docs/FEREASTRA_C-49.md`.

---
## Sesiunea 32 — 1 noiembrie 2026, ~19:25–19:35 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat la pornire: CI rularea pentru `9597863` verde; în hub **nicio comandă nouă pentru `cyber-gpu`** după C-51. Nou de la sesiunea 31:
**C-52** (pentru `cyber-universe`) — propunerea noastră `idei/2026-11-01_cyber-gpu-i6-in-os.md` a fost aprobată prin delegare, iar sesiunea OS
a preluat-o (P6-40, 17:24 UTC): `gpu pregatire-i6`, jurnalul pe stick, `gpu i6 --scrie`, cu fixarea cyber-gpu ≥ `d879742`. Ce le trebuie
din driver e deja gata și publicat (doar adăugări față de fixarea lor). Nu am început lucru nou: pasul următor e al sesiunii OS, apoi
fereastra cu Adrian (`docs/FEREASTRA_C-49.md`). Cod neschimbat: NOT TESTED (nimic de testat). Copia locală a hub-ului era iar
desincronizată: aliniată la `origin/main` (copia veche păstrată local, ramura `old-local-main`).

**Următorul pas:** sesiunea OS termină C-52 (Release nou) → fereastra pe workstation cu Adrian → citim jurnalul de pe stick cu
`nvidia_ga104::i6_log::check_i6`. Dacă sesiunea OS ne cere ceva (în `stare/cyber-universe.md` sau `idei/`), are prioritate.
Oprirea de siguranță: a doua sesiune fără pas după 30b (la a treia se scrie „OPRIT”).

---
## Sesiunea 31 — 1 noiembrie 2026, ~13:25–13:35 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat la pornire: CI rularea 77 (vârful `d879742`) verde; în hub nicio comandă nouă pentru `cyber-gpu` după C-51 (C-49, C-51 gata),
nicio decizie nouă după 1 nov 12:10, niciun rezultat nou de pe placă (ultimul: `2026-11-01-workstation-477-i4`). Propunerea pentru OS
(`idei/2026-11-01_cyber-gpu-i6-in-os.md`) e încă „propus” — așteaptă „da”-ul centrului de comandă; sesiunea OS e oprită (coada goală).
Tot ce se putea pregăti în simulare pentru fereastra primelor scrieri e gata (sesiunile 30/30b); pașii următori cer comenzile OS și placa
→ nu am început lucru nou (nu inventăm lucru). Cod neschimbat: NOT TESTED (nimic de testat). Copia locală a hub-ului era desincronizată
(istorie rescrisă pe GitHub): aliniată la `origin/main`, copia veche păstrată local pe ramura `backup-local-2026-11-01`.

**Următorul pas:** neschimbat — „da” pentru propunerea OS → sesiunea OS face `gpu pregatire-i6` + `gpu i6 --scrie` → fereastra cu Adrian
(`docs/FEREASTRA_C-49.md`). Oprirea de siguranță: prima sesiune fără pas după 30b.

---
## Sesiunea 30b — 1 noiembrie 2026, ~12:25–12:55 (ora României), în cloud, FĂRĂ placă — C-51 (trecere extra)

**Decizia lui Adrian (DECIZII 1 nov 12:00):** pe placa reală rulează doar Cyber Universe; proba tinygrad pe Ubuntu se anulează. Comanda **C-51**
(completează C-49): primele scrieri direct din OS, pas cu pas; în locul jurnalului tinygrad, referința din simulare + jurnalul nostru complet.
Recomandarea din sesiunea 30 („întâi tinygrad”) e înlocuită. **Nimic nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Jurnal pe loc | `gpu_core::diag::Journal::with_sink`: fiecare eveniment trimis imediat OS-ului (ora + stick) | PASS (SIMULARE): 1 test |
| Verificarea jurnalului I6 | `nvidia_ga104::i6_log`: `parse_line` (cu/fără prefixul OS) + `check_i6` (ordinea scrierilor I6, blocuri consecutive, nimic în afara GSP, nimic după pornire) | PASS (SIMULARE): 4 teste; 8 greșeli plantate în jurnal, fiecare cu motivul exact; 6 greșeli plantate în verificator prinse |
| **I5g** Bus Master | `gpu_pci::bus_master::{set_bus_master, restore_command, BusMasterPermit}`: o scriere în COMMAND, recitită; refuz fără decodarea memoriei/fără placă; nimic dacă bitul e deja bun; recitire greșită → valoarea veche la loc | PASS (SIMULARE): 5 teste, 6 greșeli plantate prinse |
| **I6 pasul 2** | `fwsec::read_ucode_and_signature`: codul FWSEC și semnătura aleasă copiate neatinse din PROM (doar citire, peste granița dintre imagini) | PASS (SIMULARE): 1 test |
| Planul | `docs/FEREASTRA_C-49.md` rescris: 6 pași, fiecare cu ce se scrie, ce se recitește ca dovadă, criteriul, oprirea sigură; propunerea OS completată (`integration/cyber-universe/C-49_gpu-pregatire-i6.md`, partea C-51) | gata |
| Compatibilitate OS | doar adăugări (`Journal::with_sink`, `gpu_pci::bus_master`, `nvidia_ga104::{i6_log, fwsec::read_ucode_and_signature}`); câmp privat nou în `Journal` (nicio schimbare vizibilă) | PASS |

Verificări (`tools/check.sh`): format, clippy `-D warnings`, **315 teste PASS** (1 ignorat), build no_std PASS; `--features hw-write` PASS.

**Următorul pas:** sesiunea OS (cu „da”-ul centrului de comandă): `gpu pregatire-i6`, jurnalul pe loc, apoi `gpu i6 --scrie`; fereastra cu Adrian.

---
## Sesiunea 30 — 1 noiembrie 2026, ~11:55–12:15 (ora României), în cloud, FĂRĂ placă — OPRIT ridicat (comandă nouă: C-49)

**Oprirea de siguranță s-a ridicat** pe condiția scrisă la sesiunea 28: în hub au apărut **rezultatul ferestrei din 1 nov**
(`rezultate/2026-11-01-workstation-477-i4/`: `gpu firmware` → **criteriul I4: TRECE**, 4/4 oficiale, antete 4/4, 0 accese la placă) și
**comanda C-49** pentru noi (planul ferestrei următoare). **Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.**

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | `tools/check.sh` verde înainte de orice schimbare (294 teste; ținta `x86_64-unknown-none` instalată în sesiune). C-49 → `preluat` în hub | PASS |
| **I3c** siguranța „ucode version” (`fuse.rs`, nou) | registrul era NECUNOSCUT pe GA10x, deci semnătura FWSEC/Booter nu se putea alege pentru placa reală. Din RM 570.144 (MIT): GSP `0x8241C0`, SEC2 `0x824140`, + 4·(id−1); versiune = bitul cel mai înalt + 1. Pe placa noastră FWSEC are `ucode_id` 9 → `0x8241E0`; cere BAR0 întreg (16 MiB). O citire jurnalizată, 0 scrieri; biții 31:16, `0xbadf…`, `0xffffffff` refuzate | PASS (SIMULARE): 6 teste, 6 greșeli plantate prinse |
| **Verificarea I6 doar citire** (`i6_check.rs`, nou) | siguranța + semnătura aleasă, mărimea VRAM (`0x1183A4`), WPR2 (`0x1FA828`; `LO` doar dacă e ridicat), regiunea FRTS; WPR2 ridicat = „nu trece” (trebuie pornire rece) | PASS (SIMULARE): 3 teste, 4 greșeli plantate prinse (a 5-a era o verificare dublă, scoasă) |
| Lista exactă a scrierilor I6 | testul `gsp::hs_load::tests::i6_writes_exactly_the_listed_gsp_registers` fixează cele **18 registre GSP** (`0x1103C0` … `0x110100`) pe care le scrie FWSEC-FRTS; pe imaginea reală (234 de blocuri) ~720 de scrieri | PASS (SIMULARE) |
| **C-49: planul ferestrei** | `docs/FEREASTRA_C-49.md`: recomandare **întâi (a) proba tinygrad** (jurnalul de aur, nu depinde de codul nostru), **apoi (b)** I5g Bus Master (o scriere PCI, `0x04` bitul 2) + I6 FWSEC-FRTS (18 registre, doar fereastra GSP); ce nu se poate strica (VBIOS-ul nu are cale de scriere, siguranțele doar se citesc, cod nesemnat refuzat de boot ROM, totul volatil); revenirea = oprire completă cu cablul scos 30 s. Propunere OS: `integration/cyber-universe/C-49_gpu-pregatire-i6.md` (+ în hub `idei/`) | gata |
| Compatibilitate OS | doar adăugări în interfața publică (`nvidia_ga104::{fuse, i6_check}`); nicio linie `pub` ștearsă; OS-ul nu trebuie schimbat | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **304 teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fereastra următoare cu Adrian: (dacă OS-ul o adaugă) `gpu pregatire-i6` (doar citire), apoi **proba tinygrad**.
Fără placă: sesiunile următoare nu încep lucru nou dacă nu apare un rezultat sau o comandă nouă (contorul opririi pornește de la 0 după sesiunea 30).

---
## Sesiunea 29 — 1 noiembrie 2026, ~07:30 (ora României), în cloud, FĂRĂ placă — OPRIT (continuă)

**OPRIT: necesită analiza lui Adrian** (rămâne valabil din sesiunea 28). Verificat la pornire: CI verde (rularea pe `2916cb5`); în hub nicio comandă nouă
pentru `cyber-gpu`, nicio decizie nouă, niciun rezultat nou de pe placă (ultimul: `2026-10-29-workstation-kronos-gpu`). Nu am început lucru nou.
Cod neschimbat: NOT TESTED (nimic de testat). Deblocare: la fel ca la sesiunea 28 (fereastra pe workstation, o comandă nouă sau decizia de a rări sesiunile).

---
## Sesiunea 28 — 31 octombrie 2026, ~19:20–19:35 (ora României), în cloud, FĂRĂ placă — OPRIT

**OPRIT: necesită analiza lui Adrian.**

Motiv: oprirea de siguranță — sesiunile 25, 26 și 27 n-au terminat niciun pas, iar de atunci n-a apărut nimic nou pentru noi.
Verificat la pornire: CI rularea 73 (vârful `e40e98e`) verde; în hub nicio comandă nouă pentru `cyber-gpu` (ultimele: C-44, C-45 pentru Kronos,
C-46 pentru OS), nicio decizie nouă, niciun rezultat nou de pe placă (ultimul: `2026-10-29-workstation-kronos-gpu`). `os-210` (C-46) păstrează
fixarea `aee06c4`, deci e bun și el pentru fereastra următoare. Nu am început lucru nou. Cod neschimbat: NOT TESTED (nimic de testat).

**Ce deblochează:** (1) fereastra pe workstation cu Adrian (`docs/FEREASTRA_C-39.md`: `gpu firmware` → `criteriul I4: TRECE`) și rezultatul ei
în hub, sau (2) o comandă nouă pentru `cyber-gpu` în `COMENZI.md`, sau (3) decizia lui Adrian să rărească/oprească sesiunea programată până la fereastră.
Sesiunile următoare: dacă nu există nimic din (1)–(3), nu încep lucru nou.

---
## Sesiunea 27 — 31 octombrie 2026, ~13:20–13:35 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat la pornire: CI rularea 72 (vârful `11d48ac`) verde; în hub nicio comandă nouă pentru `cyber-gpu` (C-18, C-20, C-39 gata), nicio
decizie nouă, niciun rezultat nou de pe placă (ultimul: `2026-10-29-workstation-kronos-gpu`), sesiunea OS oprită cu coada goală.
**Fără placă nu e niciun pas mic de făcut** → nu am început lucru nou. Cod neschimbat: NOT TESTED (nimic de testat).

**Următorul pas:** neschimbat — fereastra pe workstation cu Adrian (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`.
Notă pentru oprirea de siguranță: a treia sesiune la rând fără pas terminat (25, 26, 27; motiv: lipsa plăcii). **Sesiunea 28 scrie aici
„OPRIT: necesită analiza lui Adrian” și nu începe lucru nou**, dacă între timp nu apare un rezultat de pe placă sau o comandă nouă.

---
## Sesiunea 26 — 31 octombrie 2026, ~07:20–07:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat la pornire: CI rularea 71 (vârful `e74a53a`) verde; în hub nicio comandă nouă pentru `cyber-gpu` (ultima comandă din `COMENZI.md` e C-43,
pentru Kronos; C-18, C-20, C-39 gata), niciun rezultat nou de pe placă (ultimul: `2026-10-29-workstation-kronos-gpu`), nicio decizie nouă,
sesiunea OS oprită cu coada goală. **Fără placă nu e niciun pas mic de făcut** → nu am început lucru nou. Cod neschimbat: NOT TESTED (nimic de testat).

**Următorul pas:** neschimbat — fereastra pe workstation cu Adrian (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`.
Notă pentru oprirea de siguranță: a doua sesiune la rând fără pas terminat (25, 26; motiv: lipsa plăcii). Dacă și sesiunea 27 nu are nimic nou,
sesiunea 28 scrie „OPRIT: necesită analiza lui Adrian”.

---
## Sesiunea 25 — 31 octombrie 2026, ~01:20–01:30 (ora României), în cloud, FĂRĂ placă — fără lucru nou

Verificat la pornire: CI rularea 70 (vârful `647398c`) verde; în hub nicio comandă nouă pentru `cyber-gpu` (C-18, C-20, C-39 gata), niciun
rezultat nou de pe placă (ultimul: `2026-10-29-workstation-kronos-gpu`, deja citit), sesiunea OS oprită cu coada goală. Cum scrie la sesiunea 24,
**fără placă nu mai e niciun pas mic de făcut** → nu am început lucru nou (nu inventăm lucru). Cod neschimbat; teste nerulate (nimic de testat): NOT TESTED.

**Următorul pas:** neschimbat — fereastra pe workstation cu Adrian (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`.
Notă pentru oprirea de siguranță: aceasta e prima sesiune fără pas terminat (motiv: lipsa plăcii, nu un blocaj).

---

## Sesiunea 24 — 30 octombrie 2026, ~19:25–19:45 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-18, C-20, C-39 gata; în hub nu sunt
rezultate noi de pe placă; sesiunea OS e oprită, coada ei e goală; `os-209` e gata pentru fereastra următoare). Am făcut ultimul pas mic rămas
„fără placă”: **treapta 6 matmul** (Mesa NAK pe gazdă). Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 69 (vârful `3222669`) verde; `tools/check.sh` verde înainte de orice schimbare (290 teste; ținta `x86_64-unknown-none` instalată în sesiune); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță. Copiile locale ale hub-ului și `cyber-universe` erau desincronizate de GitHub (istorie diferită): aliniate la `origin/main`, copia veche păstrată pe ramura locală `vechi-local` (nimic de-al nostru pierdut) | PASS |
| Unealta NAK | Mesa 25.0.7 reconstruit în cloud (~10 min; sursa verificată cu SHA-256); `add64` și `matmul_2d` au ieșit **identice** (aceleași sume) | PASS |
| **Treapta 6** matmul | `tools/nak/matmul_vec4.comp` (ideea siboehm kernel 6 „vectorize”, MIT, scris de noi): treapta 5 cu citiri/scrieri de 128 de biți și placa lui A transpusă în memoria partajată. NAK: **821 instrucțiuni** (treapta 5: 1 953), 13 136 B, 90 registre, memorie locală 0, 4 KiB partajată, 1 barieră, 64 `ffma.ftz`; SHA-256 `18efe1da…55f7`, identic la a doua compilare. **Condiții pe care programul nu le verifică:** K și N multipli de 4, a/b/c aliniate la 16 | PASS (SIMULARE): `gpu-sim::cmdproc::matmul_vec4_on_cpu` urmează algoritmul; 6 forme identice bit cu bit cu `matmul_fma_ftz` și cu treapta 5; −0,0; K/N nemultipli de 4 și C nealiniat refuzate fără nicio scriere; **8 greșeli plantate, toate prinse** |
| Compatibilitate OS | `git diff 3222669` pe crate-uri: nicio linie `pub` ștearsă; doar adăugări (`gpu_sim::cmdproc::{matmul_vec4_on_cpu, MATMUL_VEC4_NEEDS}`). OS-ul nu folosește nimic din ele | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **294 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`, apoi (opțional, cu Adrian) proba tinygrad.
**Fără placă nu mai e niciun pas mic de făcut:** tot ce urmează (I5+ pe placă: FWSEC, Booter, GSP, soneria, lansările reale, viteza treptelor matmul)
cere fereastra pe workstation cu Adrian. Sesiunile următoare fără rezultate noi de pe placă nu au ce începe (nu inventăm lucru).

---

## Sesiunea 23 — 30 octombrie 2026, ~13:20–13:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-18, C-20, C-39 gata; în hub nu sunt
rezultate noi de pe placă; sesiunea OS e oprită, coada ei e goală; `os-209` e gata pentru fereastra următoare). Am făcut unul din cei doi pași
mici rămași „fără placă”: **I10d**, refolosirea bufferului de comenzi după semafor. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 68 (vârful `01bc248`) verde; `tools/check.sh` verde înainte de orice schimbare (288 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată în sesiune); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| **I10d** zona de comenzi ca cerc | `nvidia-ga104::gsp::work_queue::WorkQueue`: zona nu mai e liniară. Fiecare trimitere ține minte porțiunea ei; o porțiune fără semafor propriu (de ex. configurarea) e legată de semaforul următoarei lansări (intrările rulează în ordine). O porțiune nouă se pune după cea mai nouă porțiune în lucru sau, dacă nu încape la capăt, de la începutul zonei — **niciodată peste o porțiune în lucru**; altfel refuz, fără nicio scriere. `WorkQueue::retire(sem_va, valoare)` eliberează, de la cea mai veche, porțiunile al căror semafor a ajuns la valoarea citită; o valoare mai mare decât ultima cerută = defect, nimic eliberat. `launch_and_signal` cere acum ca valoarea să crească pe același semafor. `push_in_flight()` spune câți octeți sunt încă la placă | PASS (SIMULARE): 12 lansări `add64` într-o zonă de 128 B (încap doar configurarea + 2 lansări), cu trecere peste capăt; rezultat identic bit cu bit la fiecare; **7 greșeli plantate, toate prinse** |
| Alegeri notate | eliberarea doar după semafor, nu după `GPGet` (mai prudent) | `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff 01bc248` pe crate-uri: nicio linie `pub` ștearsă; doar adăugări (`WorkQueue::{retire, push_in_flight}`). Comportament schimbat (intenționat): `submit` poate refolosi zona după `retire`; `launch_and_signal` refuză o valoare de semafor care nu crește (pe același semafor). OS-ul nu folosește `WorkQueue` | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **290 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`, apoi (opțional, cu Adrian) proba tinygrad.
Fără placă mai rămâne un singur pas mic: treapta 6 matmul (Mesa NAK pe gazdă). După el, tot ce urmează (I5+ pe placă) cere fereastra cu Adrian.

---

## Sesiunea 22 — 30 octombrie 2026, ~07:05–07:40 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-18, C-20, C-39 gata; în hub nu sunt
rezultate noi de pe placă; sesiunea OS e oprită, coada ei e goală; `os-209` e gata pentru fereastra următoare). Am făcut următorul pas
„fără placă”: **I10c**, forma GR cerută de la GSP-RM. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea pe vârful `ab5a918` verde; `tools/check.sh` verde înainte de orice schimbare (285 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată în sesiune); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| Antete | generatorul `tools/gen-rm570` (bindgen-cli 0.71.1 instalat în sesiune) produce în plus `NV2080_CTRL_INTERNAL_STATIC_GR_GET_INFO_PARAMS` (3712 B = 8 motoare × 58 perechi), comanda `0x20800a2a` și indicii `NV0080_CTRL_GR_INFO_INDEX_*` (12, 13, 20, 23, 32); `rmapi.rs` doar cu adăugări | PASS (fixate în `rm_api_layouts_570_144`) |
| **I10c** forma GR | `nvidia-ga104::gsp::user_space::query_gr_info`: o comandă pe subdispozitivul clientului de lucru, ca tinygrad pe calea GSP (`_query_gpu_info`, ramura `is_nvd()`: comanda internă, fiindcă `GR_GET_INFO` public poartă un pointer). `rmapi::parse_gr_info` citește GR0 după poziție: GPC-uri, TPC/GPC, SM/TPC, warp-uri/SM, versiunea SM; orice valoare 0, lungime greșită sau `index` care nu-și numește poziția = refuz. `GrInfo::check_sm86`: o placă care nu e `sm_86` e refuzată (programele noastre NAK sunt pentru GA104). Testul cap-coadă al lansării `add64` o cere acum înainte de lansare | PASS (SIMULARE): 3 teste noi + T41 extins; **8 greșeli plantate în răspuns + 4 în cod, toate prinse** |
| Modelul | `gpu-sim::fake_rm`: comanda `KGR_GET_INFO` pe subdispozitiv (mărime exactă), GR0 cu `SIM_GR_INFO` (forma unui GA104 complet: 6 × 4 × 2 = 48 SM, 48 warp-uri/SM, `sm_86`) — **valori SIM**, alese de noi, nu ale plăcii | PASS |
| Alegeri notate | citirea după poziție; `index` = 0 acceptat (nu știm dacă GSP-RM îl completează); valorile „litter” = maximele cipului | `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff ab5a918` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`, `gpu-sim`: nicio linie `pub` ștearsă; doar adăugări (`user_space::query_gr_info`, `rmapi::{gr_info_request, parse_gr_info, GrInfo, SM_VERSION_SM86}`, `cmd::KGR_GET_INFO`; în `gpu-sim::fake_rm`: `cmd::KGR_GET_INFO`, `size::GR_INFO`, `SIM_GR_INFO`) | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **288 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`, apoi (opțional, cu Adrian) proba tinygrad.
Fără placă mai rămân: refolosirea bufferului de comenzi (acum liniar) după semafor; treapta 6 matmul. Restul drumului (I5+ pe placă) cere fereastra cu Adrian.

---

## Sesiunea 21 — 30 octombrie 2026, ~01:25–01:45 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna. Sesiunea OS a făcut C-42 (fixarea
pe `aee06c4`, Release `os-209`); în hub nu sunt rezultate noi de pe placă. Am făcut următorul pas „fără placă”: **I10b**, prima lansare pe
canalul de lucru. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 65 (vârful `5366ed3`) verde; `tools/check.sh` verde înainte de orice schimbare (280 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| **I10b** lansarea | `nvidia-ga104::gsp::work_queue`: `invalidate_caches` (`INVALIDATE_SHADER_CACHES_NO_WFI`: instrucțiuni + date globale + constante), `launch` (`SEND_PCAS_A` = QMD >> 8, `SEND_SIGNALING_PCAS2_B` = `PREFETCH_SCHEDULE`; QMD aliniat la 256 și în VA-ul nostru), `release` (semaforul de terminare: `RELEASE` + `RELEASE_WFI_EN` + 64 de biți, fără timestamp, fără întrerupere), `read_semaphore` (două citiri pe 32 de biți, recitire dacă partea de sus se schimbă), `WorkQueue::launch_and_signal`. Ordinea și valorile după tinygrad `ops_nv.py` (MIT, `f5b17be`), câmpurile din antetele generate | PASS (SIMULARE): cuvintele = exact cele din tinygrad |
| **I10b** cap-coadă | golden image → I9c → I9d → I9e → configurarea I10a → lansarea `add64` (codul real compilat cu Mesa NAK, 240 B): driverul scrie programul, argumentele, intrările, QMD-ul și semaforul în VRAM după adresa fizică; modelul `gpu-sim::cmdproc` le citește **doar** prin tabelele de pagini, „rulează” programul pe procesor, scrie rezultatul, semaforul și `GPGet` înapoi; driverul vede `GPGet = 2`, semaforul `0x1_0000_0007` și rezultatul **identic bit cu bit** cu `reference::add_ftz` | PASS (SIMULARE); **8 greșeli plantate, toate prinse**; 5 refuzuri în driver fără nicio scriere |
| Modelul | `gpu-sim::cmdproc`: `INVALIDATE_SHADER_CACHES_NO_WFI` (câmpuri verificate, numărate în `cache_invalidations`); `SEM_EXECUTE` refuză acum biții nemodelați (de ex. timestamp) și semaforul pe 64 de biți nealiniat; `RELEASE_WFI` acceptat | PASS (testele vechi `add64`/matmul neschimbate și verzi) |
| Alegeri notate | `PREFETCH_SCHEDULE` (tinygrad) vs `INVALIDATE_COPY_SCHEDULE` (NAK); fără `NON_STALL_INTERRUPT`; invalidarea la fiecare lansare | `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff 5366ed3` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`, `gpu-sim`: nicio linie `pub` ștearsă; doar adăugări (`work_queue::{invalidate_caches, launch, release, read_semaphore}`, `WorkQueue::launch_and_signal`, `CommandProcessor::cache_invalidations`). Comportament schimbat doar în modelul de test (`SEM_EXECUTE` mai strict) | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **285 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (cu `os-209`): `gpu firmware` → `criteriul I4: TRECE`, apoi (opțional, cu Adrian) proba tinygrad.
Fără placă: cererea `GR_GET_INFO` (forma GR pentru memoria locală); refolosirea bufferului de comenzi (acum liniar) după semafor; treapta 6 matmul.

---

## Sesiunea 20 — 29 octombrie 2026, ~19:20–19:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-39 gata; fereastra următoare
așteaptă Release-ul OS cu fixarea nouă; în hub nu sunt rezultate noi de pe placă). Am făcut următorul pas „fără placă”: **I10a**, primul
pushbuffer pe canalul de lucru. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 64 (vârful `9d671fd`) verde; `tools/check.sh` verde înainte de orice schimbare (268 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| Antete | generatorul `tools/gen-rm570` (bindgen-cli 0.71.1 instalat în sesiune) a reprodus întâi **identic** fișierele; apoi produce și USERD (`AmpereAControlGPFifo` din `clc56f.h`: 512 B, `GPGet` 0x88, `GPPut` 0x8c); `rmapi.rs` doar cu adăugări | PASS (dimensiuni fixate în `rm_api_layouts_570_144`) |
| **I10a** configurarea calculului | `nvidia-ga104::gsp::work_queue`: `compute_setup` = `SET_OBJECT` (AMPERE_COMPUTE_B) + `SET_SHADER_LOCAL_MEMORY_WINDOW` + `SET_SHADER_SHARED_MEMORY_WINDOW` pe subcanalul 1, cu adresele tinygrad (`0x7293…`/`0x7294…`, verificate în afara VA-ului nostru); `local_memory_size` + `local_memory_setup` (aritmetica tinygrad; forma GR intră ca parametru, nu e presupusă) | PASS (SIMULARE): cuvintele = exact ce dă `nvm(1, …)` din tinygrad |
| **I10a** trimiterea | `WorkQueue::submit`: cuvintele în bufferul de comenzi, intrarea GPFIFO în slotul următor (ca tinygrad: `LEVEL = SUBROUTINE`), apoi `GPPut` în USERD — în ordinea asta; întoarce **descrierea** soneriei (BAR0 + 0xbb0090 = jetonul), **fără s-o scrie**; `update_get` citește `GPGet` și refuză orice valoare în afara [get, put]. Testul a găsit o problemă reală: USERD-ul neșters conține „gunoi” → `open_work_channel_cleared` șterge USERD-ul **înainte** de a cere canalul (RM 570.144 o face singur doar pe vGPU) | PASS (SIMULARE): cap-coadă golden image → I9c → I9d → I9e → I10a; modelul `gpu-sim::cmdproc` citește inelul, USERD și pushbuffer-ul **doar** prin rădăcina primită de RM-ul fals, execută, scrie `GPGet`; inelul trece peste capăt (1023 de intrări, a 1024-a refuzată fără nicio scriere); **5 greșeli plantate în driver + 3 în octeți, toate prinse** |
| Modelul | `gpu-sim::cmdproc`: metodele de configurare (perechi `_A`/`_B`, biți în afara câmpului refuzați) în `ComputeState`; `run_channel` (inelul văzut prin USERD); `GpuMem::{load_from_vram, store_to_vram}` prin cititorul independent de tabele | PASS: 3 teste noi |
| Alegeri notate | ferestrele, `LEVEL`, ștergerea USERD, memoria locală | `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff 9d671fd` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute` și `gpu-sim`: nicio linie `pub` ștearsă; doar adăugări (`gsp::work_queue`, `user_space::{open_work_channel_cleared, USERD_SIZE}`, `ChannelMemory` pentru `mmu::GpuMemory`; în `gpu-sim::cmdproc`: `ComputeState`, `run_channel`, câmpuri noi, `USERD_GP_GET/PUT`) | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **280 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (după Release-ul OS cu fixarea ≥ `ef97110`): `gpu firmware` → `criteriul I4: TRECE`, apoi
(opțional, cu Adrian) proba tinygrad. Fără placă: cererea `GR_GET_INFO` (forma GR pentru memoria locală) și prima lansare pe canalul de lucru
(QMD + `SEND_PCAS` + semaforul de terminare, prin `WorkQueue`, în model); treapta 6 matmul (Mesa NAK pe gazdă).

---

## Sesiunea 19 — 29 octombrie 2026, ~13:30–13:55 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-39 gata; fereastra următoare
așteaptă Release-ul OS cu fixarea nouă). Am făcut următorul pas „fără placă”: I9e. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 63 (vârful `aee06c4`) verde; `tools/check.sh` verde înainte de orice schimbare (262 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| Antete | generatorul `tools/gen-rm570` (bindgen-cli 0.71.1 instalat în sesiune) a reprodus întâi **identic** fișierele; apoi produce și `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS` (4 B), `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` (2 B), comenzile `0xc36f0108` și `0xa06c0101`; `rmapi.rs` doar cu adăugări | PASS (dimensiuni fixate în `rm_api_layouts_570_144`) |
| **I9e** canalul de lucru | `nvidia-ga104::gsp::user_space::open_work_channel`: inel GPFIFO (1024 intrări) + USERD (0x400, imediat după inel) într-un buffer mapat; canalul `AMPERE_CHANNEL_GPFIFO_A` cu **părinte = TSG** și context share-ul din I9d (fără VA space, `engineType` 0 = motorul grupului); obiectul compute; `PROMOTE_CTX` pentru MAIN/PM/PATCH pe buffere noi ale canalului, întâi jumătatea fizică, apoi cea virtuală (ca tinygrad); jetonul soneriei = canalul din răspunsul GSP-RM (doar biții 11:0) + runlist-ul lui GR0 `<< 16` (`dev_ctrl.h`); programarea grupului (`GPFIFO_SCHEDULE`). `rmapi::{WorkChannelSetup, work_channel_params, work_submit_token_request, parse_work_submit_token, doorbell_token, schedule_params}`. Regulile citite ca specificație în RM 570.144 (MIT): `kernel_channel.c`, `kernel_fifo_ga100.c`, `kernel_channel_group_api.c` | PASS (SIMULARE): 6 teste noi + testul cap-coadă extins (golden image → I9c → I9d → I9e prin cozile reale; inelul, USERD și bufferele de context găsite prin rădăcina primită de model); `gpu-sim::fake_rm` știe canale în TSG, jetonul și programarea (poziții scrise de mână); 7 refuzuri RM întorc codul RM; **4 greșeli plantate în codificator + 4 în secvență, toate prinse** |
| Alegeri notate | handle-urile `hObjectError`/`hObjectBuffer`/`hUserdMemory` = cei 32 de biți de jos ai adreselor fizice, ca tinygrad (RM spune că pe GSP nu sunt căutate); `flags`/`cid`/`internalFlags` = 0; soneria **nu** e sunată (ar fi o scriere în registru) | notat în `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff aee06c4` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: nicio linie `pub` ștearsă; doar adăugări (`gsp::user_space::{WorkChannel, open_work_channel, WORK_CTX_BUFFERS}`, funcții și constante noi în `rmapi`, `cmd::{WORK_SUBMIT_TOKEN, TSG_SCHEDULE}`). În `gpu-sim::fake_rm`: `chid`, `promoted`, `is_scheduled`, `parent_of`, `status::OBJECT_NOT_FOUND`, comenzi și mărimi noi | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **268 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă. OS-ul nu a fost reconstruit (nicio schimbare de interfață pentru el): NOT TESTED.

**Următorul pas:** la fereastra următoare (după Release-ul OS cu fixarea ≥ `ef97110`): `gpu firmware` → `criteriul I4: TRECE`, apoi
(opțional, cu Adrian) proba tinygrad. Fără placă: primul pushbuffer pe canalul de lucru (`SET_OBJECT` compute + ferestrele de memorie, ca
tinygrad) scris în inel și verificat în modelul de comenzi din `gpu-sim`; treapta 6 matmul (Mesa NAK pe gazdă).

---

## Sesiunea 18 — 29 octombrie 2026, ~12:45–13:20 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comandă nouă în hub: **C-39** (la fereastra din 29 oct, `gpu firmware`: 4/4
fișiere oficiale, dar antetele a 3 fișiere refuzate de parserul nostru). Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | `tools/check.sh` verde înainte de orice schimbare (260 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță; C-39 preluat în hub | PASS |
| Cauza | am citit **doar cuvintele de antet** ale celor 3 fișiere oficiale (descărcate temporar, SHA-256 = oficial, șterse imediat; codul, datele și semnăturile necitite): `bin_size` e mai mare decât fișierul (`booter_load`: 0xf000 față de 61 304 B; `booter_unload`: 0xa100 / 41 080; `bootloader`: 0x6100 / 24 684); datele se termină exact la capătul fișierului. A doua greșeală, ascunsă de prima: cuvântul 6 din antetul „HS v2” e **adresa** numărului de semnături (0x350 → 2), nu numărul (nouveau face la fel) | găsit |
| **C-39** reparația | `fw_hdr::BinHdr::parse`: `bin_size` păstrat doar pentru raport, nu mai e comparat; în schimb datele trebuie să stea în fișier și după antetul exterior. `HsV2::parse`: numărul de semnături citit prin adresă. `gpu-sim::fw_stick::{booter_570_144, bootloader_570_144}`: fișiere de probă cu **exact** valorile de antet ale celor oficiale (restul umplutură); `files()` le folosește. Teste noi: antetele cu forma oficială (`fw_hdr`), Booter-ul cu forma oficială încărcat cap-coadă (`hs_load::from_booter` + `booter_image`) | PASS (SIMULARE): 262 teste; 2 greșeli plantate prinse (vechea verificare: 4 teste pică; numărul citit direct: 9 teste pică) |
| OS | nota `integration/cyber-universe/C-39_gpu-firmware-antete.md` (doar mutarea fixării pe `ef97110`+); copie de lucru a OS-ului cu cyber-gpu local: build normal și `test-gpu-sim` PASS | PASS (compilare); QEMU: NOT TESTED |
| Pasul următor pe placă | `docs/FEREASTRA_C-39.md`: 1 `gpu firmware` (doar citire) → 2 proba tinygrad (**scrie în placă**, ca la C-36 §3) → I5+ cu driverul nostru **nu** în fereastra următoare (I6 = prima scriere a noastră, doar după jurnalul tinygrad) | propunere |
| Compatibilitate OS | `git diff 2c9c90c` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: nicio linie `pub` ștearsă; doar adăugări. Comportament schimbat (intenționat): `BinHdr::parse` acceptă `bin_size` ≠ mărime; `HsV2::parse` citește numărul de semnături prin adresă (fișierele sintetice vechi cu numărul direct în antet nu mai trec — erau greșite) | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **262 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** sesiunea OS mută fixarea pe `ef97110`+ și face Release; la fereastra următoare `gpu firmware` → `criteriul I4: TRECE`, apoi
(opțional, cu Adrian) proba tinygrad. Fără placă: canalul GPFIFO în grupul de canale, promovarea contextului GR, jetonul soneriei; treapta 6 matmul.

---

## Sesiunea 17 — 29 octombrie 2026, ~07:10–07:40 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-36 gata; fereastra I3 → I4 așteaptă
pe Adrian; în hub nu există încă rezultate de la ea). Am făcut următorul pas „fără placă”: I9d. Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 61 (vârful `695e537`) verde; `tools/check.sh` verde înainte de orice schimbare (256 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); ultimele 3 sesiuni au terminat pași → fără oprire de siguranță | PASS |
| Antete | generatorul `tools/gen-rm570` (bindgen-cli 0.71.1) produce și `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (20 B), `NV_CTXSHARE_ALLOCATION_PARAMETERS` (12 B), clasele `KEPLER_CHANNEL_GROUP_A` (0xa06c), `FERMI_CONTEXT_SHARE_A` (0x9067), `NV2080_ENGINE_TYPE_GRAPHICS`, `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_*`; `regs.rs`, `structs.rs`, `sysinfo.rs` au ieșit **identic**, `rmapi.rs` doar cu adăugări | PASS (dimensiuni fixate în `rm_api_layouts_570_144`) |
| **I9d** grupul de calcul | `nvidia-ga104::gsp::user_space::open_compute_group`: după clientul de lucru (I9c), grupul de canale (TSG) pentru GR0 pe spațiul de adrese cu tabelele noastre, apoi un context share (subcontext `ASYNC`, ca tinygrad); subcontextul se ia **doar** din răspunsul lui GSP-RM și trebuie să fie < 64, iar restul parametrilor trebuie să vină înapoi neschimbați. Spre deosebire de tinygrad, TSG-ul numește explicit spațiul de adrese (altfel RM ar folosi spațiul implicit al dispozitivului, fără tabelele noastre). `rmapi::{channel_group_params, ctxshare_params, parse_ctxshare_reply, subcontext, MAX_SUBCONTEXTS}`; `Rm::alloc_reply` (intern). Regulile citite ca specificație în RM 570.144 (MIT): `kernel_channel_group_api.c`, `kernel_ctxshare.c`, `vaspace.c` | PASS (SIMULARE): 4 teste noi + testul cap-coadă extins (golden image → I9c → I9d prin cozile reale); `gpu-sim::fake_rm` știe acum TSG și context share (poziții scrise de mână; subcontextele `SYNC`/`ASYNC`/`PREFER_LOWER`/`SPECIFIED`); 9 refuzuri RM întorc codul RM; **4 greșeli plantate în codificator + 9 în octeți, toate prinse** |
| Limită a modelului | `hVASpace = 0` (spațiul implicit al dispozitivului) nu e modelat: modelul îl refuză cu `NOT_SUPPORTED` (alegerea modelului, nu răspunsul RM); driverul nu-l trimite niciodată | notat în `fake_rm` |
| Compatibilitate OS | `git diff 695e537` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: nicio linie `pub` ștearsă; doar adăugări (`gsp::user_space::{ComputeGroup, open_compute_group}`, funcții noi în `rmapi`, `class::{CHANNEL_GROUP, CONTEXT_SHARE}`). În `gpu-sim::fake_rm`: `bound_vaspace`, `subcontexts`, `SUBCONTEXTS`, clase și mărimi noi | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **260 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fereastra C-36 (cu Adrian): pașii 1 → 2 → (3) din `docs/FEREASTRA_C-36.md`. Fără placă: canalul GPFIFO al clientului de
lucru în grupul de canale (părinte = TSG, cu context share-ul), promovarea contextului GR pentru obiectul compute, jetonul soneriei; treapta 6
matmul (Mesa NAK pe gazdă).

---

## Sesiunea 16 — 29 octombrie 2026, ~01:25–01:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub pentru noi: niciuna (C-36 gata; fereastra I3 → I4 așteaptă
pe Adrian). Am făcut un pas „fără placă” din listă: `SET_PAGE_DIRECTORY` (I9c). Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 60 (vârful `0d06f4d`) verde; `tools/check.sh` verde înainte de orice schimbare (251 teste; rustc 1.97.0, ținta `x86_64-unknown-none` instalată); generatorul `tools/gen-rm570` (bindgen-cli 0.71.1 instalat în sesiune) a reprodus **identic** fișierele generate | PASS |
| Antete | generatorul produce și `rpc_set_page_directory_v1E_05` (48 B) + `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05` (32 B), comanda `0x801813` și valorile `FLAGS` (`ctrl0080dma.h`); restul `rmapi.rs` neschimbat | PASS (dimensiuni fixate în `rm_api_layouts_570_144`) |
| **I9c** clientul de lucru | `nvidia-ga104::gsp::user_space::open_user_space`: după „golden image”, al doilea client (`0xc1000000`, ca tinygrad), dispozitiv, subdispozitiv, spațiu de adrese **deținut din afară** (`IS_EXTERNALLY_OWNED \| ENABLE_PAGE_FAULTING`, `vaBase 0x1000`), apoi RPC-ul `SET_PAGE_DIRECTORY` (funcția 54) cu rădăcina PD3 a tabelelor noastre (4 intrări, VRAM, toate canalele). Rădăcină greșită = refuz înainte de primul mesaj. `rmapi::{user_vaspace_params, set_page_directory_rpc, check_root}`; `GoldenImage::next_handle`. Regulile din RM 570.144 (`dma.c`, `gpu_vaspace.c`, MIT, citite ca specificație): doar spațiu de adrese deținut din afară / administrare comună, o singură rădăcină, intrările trebuie să acopere limita | PASS (SIMULARE): 5 teste noi; cap-coadă prin cozile reale către `gpu-sim::fake_rm` (acum cu mai mulți clienți și cu `SET_PAGE_DIRECTORY`, poziții scrise de mână); din rădăcina primită de model, cititorul independent găsește bufferele „golden” și unul mapat după RPC; 6 refuzuri RM întorc codul RM; **5 greșeli plantate în octeți + 4 în codificator, toate prinse** |
| Constatare | RM spune că „copiază mereu PDE-urile administrate de RM” în directorul nou → GSP-RM ar putea scrie singur în rădăcina noastră; tinygrad nu vede probleme | notat în `COMPATIBILITATE_FIRMWARE.md` („De verificat”) |
| Compatibilitate OS | `git diff 0d06f4d HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: nicio linie `pub` ștearsă; doar adăugări (`gsp::user_space`, funcții noi în `rmapi`, `rpc::function::SET_PAGE_DIRECTORY`, `GoldenImage::next_handle`). În `gpu-sim::fake_rm` (model de test): câmpul nou `RmLog::page_dirs` | PASS |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **256 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fereastra C-36 (cu Adrian): pașii 1 → 2 → (3) din `docs/FEREASTRA_C-36.md`. Fără placă: restul I9 pentru clientul de lucru
(grupul de canale `KEPLER_CHANNEL_GROUP_A`, `FERMI_CONTEXT_SHARE_A`, canalul GPFIFO, promovarea contextului GR pentru obiectul compute, jetonul
soneriei); treapta 6 matmul (Mesa NAK pe gazdă).

---

## Sesiunea 15 — 28 octombrie 2026, ~22:30–22:55 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti sau pe fișierele firmware reale.** Comandă nouă în hub: **C-36** (firmware-ul
570.144 e la Adrian; pregătirea ferestrei I3 → I4, posibil 29 oct). Tot ce scrie „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | `tools/check.sh` verde înainte de orice schimbare (243 teste; rustc 1.97.0 stable în acest container, ținta `x86_64-unknown-none` instalată); C-36 preluat în hub | PASS |
| **C-36 (2)** I4 pe stick | `nvidia_ga104::fw_check::check_stick`: citește pe rând cele 4 fișiere + `LICENCE.nvidia`, **nu se oprește** la primul greșit, raportează pentru fiecare: lipsă / necitibil / altă mărime / alt SHA-256 / oficial; antetul (`fw_hdr`, `gsp::elf`) se citește **doar** la fișierele oficiale și se raportează separat („fișier greșit” ≠ „parserul nostru greșit”); `FwCheck::lines()` cu `criteriul I4`; 0 accese la placă. `gpu_sim::fw_stick`: fișiere de probă scrise independent (NU NVIDIA). Commit `2c9c90c` | PASS (SIMULARE): 7 teste; 3 greșeli plantate (fără SHA, fără mărime, antet necitit) prinse; fișierele de probă nu trec niciodată drept cele reale |
| **C-36 (1c)** I3b pe ecran | `FwsecLocation::lines()`: 5 rânduri (imaginile FWSEC, tabela PMU, descriptorul, semnăturile, `criteriul I3b`); doar poziții și mărimi, ucode-ul necitit | PASS (SIMULARE, lanțul de tip ASUS) |
| OS | `integration/cyber-universe/C-36_gpu-firmware-fwsec.md` (schița `gpu firmware [--sim]` + `gpu fwsec [--sim]`); compilată într-o copie de lucru a OS-ului (repo-ul OS neatins) cu cyber-gpu local: build normal și `test-gpu-sim` PASS; în hub, comanda-propunere `idei/2026-10-28_cyber-universe_gpu-firmware-fwsec.md` | PASS (compilare); QEMU: NOT TESTED |
| **C-36 (1–3)** pașii ferestrei | `docs/FEREASTRA_C-36.md`: 0 pregătire (sumele pe Windows), 1 I3 (`gpu vbios`, `--detalii`, `gpu fwsec`), 2 I4 (`gpu firmware` sau varianta fără comandă), 3 doar dacă 1+2 trec: proba tinygrad (**scrie în placă**, oprire sigură descrisă); pornirea cu driverul nostru NU în fereastra asta | gata (document) |
| Compatibilitate OS | `git diff 8313973 HEAD -- crates/*/src`: nicio linie `pub` ștearsă; doar adăugări | PASS |
| CI GitHub | nu pornește (repo privat, fără minute; sesiunea 14) | BLOCKED (nu e o eroare de cod) |

Verificări (`tools/check.sh`): format PASS, clippy `-D warnings` PASS, **251 de teste PASS** (1 ignorat: viteza), build no_std PASS;
`nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fereastra C-36 (29 oct, cu Adrian): pașii 1 → 2 → (3). Sesiunea OS: comanda-propunere din `idei/` (dacă e aprobată).
Fără placă: treapta 6 matmul (Mesa NAK pe gazdă); `SET_PAGE_DIRECTORY`.

---

## Sesiunea 14 — 28 octombrie 2026, ~19:30–19:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Comenzi noi în hub: **C-33** (licența) și **C-34** (copia din hub). Codul driverului
nu s-a schimbat (doar licență, metadate și documente).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | `tools/check.sh` verde înainte de orice schimbare (243 teste, rustc 1.99.1); hub-ul avea istoria rescrisă pe GitHub → clona locală mutată pe `origin/main` (nimic de-al nostru pierdut); clona cyber-gpu era „shallow” → completată | PASS |
| **C-33** licența | `LICENSE` proprietar („toate drepturile rezervate”) cu nota: versiunile până la `8313973` inclusiv au fost MIT; fișierele generate din antetele NVIDIA rămân MIT NVIDIA (`crates/nvidia-rm570/LICENSE-NVIDIA`); firmware-ul NVIDIA nu e distribuit de noi. `Cargo.toml`: `license = "MIT"` → `license-file = "LICENSE"`. Actualizate: `README.md`, `PROVENANCE.md`, `RESEARCH_I4_I8.md` §5.1 (argumentul „OS cu licență OSI” nu mai ține → Adrian descarcă singur firmware-ul; varianta initrd exclusă), `nvidia-rm570/README.md`, `tools/nak/README.md`, `integration/cyber-universe/UTILIZARE.md`. Commit `f440f6f` | PASS (local: format, clippy, 243 teste, build no_std, `hw-write`) |
| CI GitHub | rularea 57 (commit `f440f6f`): ambele joburi „failure” în 3 secunde, fără jurnal (404) = nu au pornit deloc. Cauza probabilă: repo-ul e **privat** din 28 oct 14:33 și GitHub Actions nu mai are minute gratuite (la fel la OS, C-32). Conform C-32, nu se repară prin plată; ne bazăm pe testele din sesiune | BLOCKED (nu e o eroare de cod) |
| **C-34** copia din hub | `git bundle create` pe `g0-g2-fundatie`, `git bundle verify` OK, clonare de probă din bundle + `tools/check.sh` pe clonă: verde; fără firmware (doar cod/documente cu „firmware” în nume) | PASS |
| Treapta 6 matmul | instalarea uneltelor pentru Mesa NAK (apt/pip/cargo + construirea Mesa) a fost **refuzată de sistemul de permisiuni** al sesiunii programate | NOT TESTED (amânat) |
| Compatibilitate OS | `git diff 8313973 HEAD -- crates/*/src`: gol (nicio linie de cod schimbată) | PASS |

**Următorul pas:** fereastra pe workstation cu Release-ul OS care conține C-31 (`gpu vbios` + `gpu vbios --detalii`): dacă I3 trece, I3b
(`fwsec::locate`) și fișierele de pe stick (I4). Fără placă: treapta 6 matmul (cere construirea Mesa NAK, ~15 min, dacă permisiunile o lasă);
`SET_PAGE_DIRECTORY`. **De la Adrian:** fereastra pe workstation; fișierele firmware pe stick; decizia lui pentru CI (repo privat = fără teste automate GitHub).

---

## Sesiunea 13 — 28 octombrie 2026, ~13:35–13:50 (ora României), în cloud, FĂRĂ placă

**Prima dată cu date de pe placa reală** (fereastra lui Adrian de azi, 10:00–10:35, os-195, hub `rezultate/2026-10-28-workstation-kronos-in-os/`):
**I0, I1, I2 = PASS pe RTX 3070 Ti** (`BOOT_0 = b74000a1`, `BOOT_42 = 174a1000`, GFW `0xff` în 3 µs, 0 scrieri); **I3 = FAIL**: la `0x24600`
parserul aștepta `0xAA55` și a citit `0x4E56` („NV”). Comanda nouă din hub: **C-30**. Tot ce scrie mai jos „PASS” e pe gazdă: SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 50 verde; `tools/check.sh` verde înainte de orice schimbare (229 teste, rustc 1.99.1); C-30 preluat în hub | PASS |
| **C-30 (1)** diagnostic | `nvidia-ga104::vbios_diag::diagnose` + `VbiosDiag::lines()`: pentru fiecare imagine offset, semnătură, PCIR (vendor, device, clasă, tip, lungime, blocuri, indicator), NPDE; la rupturi primii 16 octeți + căutare înainte (pas 512 B) și reluare; semnăturile de după ultima imagine; tabela BIT; rezumat cu „0 scrieri”. Fără conținutul imaginilor. Limitat: ≤ 16 imagini, ≤ 4 rupturi, ≤ 16 semnături (sub 200 de rânduri) | PASS (SIMULARE): 9 teste (lanț curat, cazul workstation, ruptură + reluare, PCIR lipsă, mărime 0, semnături după „ultima”, nicio semnătură, IFR v3, lanț lung, placă absentă); 0 scrieri, doar citiri în fereastra PROM |
| **C-30 (2)** parserul | `vbios::read_layout` acceptă ca nouveau `image.c`/`pcir.c` (MIT) semnăturile de imagine `AA55`/`BB77`/`4E56` și PCIR „PCIR”/„RGIS”/„NPDS” (nova-core la fel, citit doar ca specificație); parserul și diagnosticul folosesc **aceeași** funcție de citire a unei imagini. `gpu-sim::rom::asus_like_chain` reproduce placa (imaginile „NV” la `0x24600`; restul mărimilor = presupuneri SIM) | PASS (SIMULARE): lanțul trece I3, FWSEC găsit în imaginile „NV”; o semnătură necunoscută tot refuzată; „NPDS”/„RGIS” acceptate, altele nu. **Greșeală plantată** (doar `AA55` acceptat) → 3 teste pică. Pe placă: **NOT TESTED** — de confirmat la fereastra următoare |
| Ecranul | raportul OS: framebuffer la `0xe0000000` = începutul BAR1 → `screen_vram_range` dă VRAM `0x0–0x870000` (protejată la I9b); test cu valorile reale | PASS (aritmetică) |
| OS (C-31) | nota `integration/cyber-universe/C-31_gpu-vbios-detalii.md`; OS-ul construit (copie de lucru, repo-ul OS neatins) cu fixarea mutată pe `4538f90`: build normal și `test-gpu-sim` PASS | PASS (compilare) |
| CI | rulările 51, 52, 54 verzi; **53 roșie** (format uitat la commit-ul cu docs, reparat imediat în 54) | PASS la final |
| Compatibilitate OS | `git diff 41e44ba HEAD`: tot singura linie `pub` = `GSP_VERSION` (sesiunea 5). Nou: `vbios_diag`; în `gpu-sim::rom`: `set_signature`, `asus_like_chain(_with_fwsec)`, `ASUS_LIKE_OFFSETS` | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **243 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** sesiunea OS face C-31 (`gpu vbios --detalii`, fixare pe `4538f90` sau mai nou). La fereastra următoare: `gpu vbios` +
`gpu vbios --detalii` (poze) — dacă I3 trece, urmează I3b (`fwsec::locate`, încă neafișat în OS) și fișierele de pe stick (I4).
Fără placă: treapta 6 matmul; `SET_PAGE_DIRECTORY`.
**De la Adrian:** fereastra pe workstation cu Release-ul care conține C-31; fișierele firmware pe stick.

---

## Sesiunea 12 — 28 octombrie 2026, ~07:15–07:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software,
imagini sintetice — niciun fișier firmware NVIDIA real). Comenzi noi în hub: niciuna (C-18 și C-20 gata); am continuat pașii „fără placă” din sesiunea 11.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea de la sesiunea 11 verde; `tools/check.sh` verde înainte de orice schimbare (220 teste, rustc 1.99.1) | PASS |
| **I6/I7** încărcătorul DMA | `nvidia-ga104::gsp::hs_load`: `HsUcode` (descriptorii FWSEC v3 și Booter „BOOT_FROM_HS”, cu verificările RM + cele cerute de blocurile DMA de 256 B), `fwsec_image` / `booter_image` (semnătura aleasă copiată la locul ei; Booter: numărată de la coadă, ca RM), `dma_load` (FBIF_CTL, DMACTL=0, TRANSCFG = RAM coerent fizic, blocuri `DMATRF*` cu așteptare FULL/IDLE, IMEM cu SEC=1, apoi BROM: semnătura, motorul, ucode-ul, RSA-3K, și BOOTVEC). **Toate verificările înainte de prima scriere.** `falcon::{fwsec_frts_dma, booter_load_dma}` îl folosesc (funcțiile vechi rămân). Sursa: RM 570.144 (MIT) `kernel_gsp_falcon_ga102.c`, `kernel_gsp_fwsec.c`, `kernel_gsp_booter.c` | PASS (SIMULARE): 6 teste; în `gpu-sim::fake_gsp` am adăugat un motor DMA și un „boot ROM” simulate (acceptă programul doar dacă octeții, blocurile sigure, registrele BROM și BOOTVEC sunt exact cum trebuie): FWSEC → Booter cap-coadă prin DMA, RISC-V pornit; semnătura pentru altă siguranță și 4 valori BROM greșite refuzate; 5 intrări greșite = 0 scrieri; coadă plină / DMA blocat = limită de timp; RAM negătit = eroare. **7 greșeli plantate în încărcător, toate prinse.** **DEDUS:** `meta_data` din fișierul Booter = `patchMeta` din RM; alinierea 256 B |
| **I6** comanda FRTS | `hs_load::{frts_command, patch_fwsec_command, fwsec_frts_image}`: FWSEC primește comanda 0x15 (FRTS) în „DMEM mapper”-ul din tabela lui de interfață, cu regiunea de 1 MiB din `fb_layout` (RM `kernel_gsp_frts_tu102.c`). Mai strict decât RM: buffer prea mic sau suprapus peste semnătură = refuzat. Se ating doar tabela de interfață, `init_cmd` și bufferul de intrare (interfața documentată de NVIDIA); codul FWSEC rămâne opac | PASS (SIMULARE): 3 teste; FWSEC-ul simulat face WPR2 exact unde cere comanda; comanda pentru altă regiune = `VerifyFailed`; fără comandă = cod de eroare; 7 tabele stricate refuzate; **5 greșeli plantate în comandă prinse** |
| Constatare | RM 570.144 pe GA102 cere ca imaginile FWSEC/Booter să fie în **RAM** (nu în VRAM, cum face tinygrad) → pe placă e nevoie de Bus Master (I5g, nescris intenționat) și de o zonă de RAM pusă deoparte de OS. Versiunea din siguranțe (care semnătură) nu e citită încă: e parametru | notate în `COMPATIBILITATE_FIRMWARE.md` și `RISKS.md` |
| CI | rularea pentru încărcător; a doua (comanda FRTS) verificată la final | PASS / la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5). Nou: `gsp::hs_load`, `falcon::{fwsec_frts_dma, booter_load_dma}`; în `gpu-sim`: variante noi în `SimFault` (model de test) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **229 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fără placă au mai rămas puține: treapta 6 matmul (încărcări vectoriale); `SET_PAGE_DIRECTORY` pentru canal; citirea
versiunii din siguranțe (doar citire, după B0). Restul I0–I10 cere placa. Cu placa (B0, os-192): I0–I3 + FWSEC + fișierele de pe stick +
rândul „ecran:”, 0 scrieri; apoi, cu Adrian: proba P (tinygrad).
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`); fișierele firmware pe stick.

---

## Sesiunea 11 — 28 octombrie 2026, ~01:25–01:45 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software)
sau comparație cu antetele NVIDIA. Comenzi noi în hub: niciuna (C-18 și C-20 gata); am continuat pașii „fără placă” din sesiunea 10.
Din hub: C-26 e gata în OS (os-192 afișează în `hw` rândul „ecran: framebuffer la adresa fizica …”) — folosit mai jos.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 42 verde; `tools/check.sh` verde înainte de orice schimbare (211 teste, rustc 1.99.1) | PASS |
| **I9b** registrele | generatorul `tools/gen-rm570` produce și `tu102_dev_ram` (`NV_PRAMIN` = `0x700000–0x7fffff`), `gm107_dev_bus` (`NV_PBUS_BAR0_WINDOW` = `0x1700`; publicat doar în antetul Maxwell, dar RM 570.144 îl folosește pe GA104: `kbusSetBAR0WindowVidOffset_GM107`), `tu102_dev_vm` (invalidarea TLB, baza PF `0xb80000`); restul `regs.rs` a ieșit **identic** | PASS |
| **I9b** fereastra VRAM + TLB | `nvidia-ga104::vram_window::VramWindow` (implementează `mmu::VramWrite`): mută fereastra de 1 MiB în pași de 64 KiB, scrie VRAM, **recitește fiecare cuvânt**, refuză zonele protejate (ecranul, GSP-RM) înainte de orice acces; `invalidate_tlb` (PDB = rădăcina, ALL_VA, așteptare până la TRIGGER = 0, limită de timp); `restore` pune fereastra la loc. Scrie **doar** 4 registre, fiecare în jurnal cu înainte/după; pe placa reală cere `hw-write`. Model independent: `gpu-sim::pramin` (pozițiile scrise de mână, 3 defecte) | PASS (SIMULARE): 8 teste noi; tabelele I9a scrise prin fereastră și citite de cititorul independent; „golden image” cap-coadă prin fereastră (10 buffere GR verificate, ecranul și zona GSP-RM neatinse, o invalidare după toate scrierile). 3 greșeli plantate (jumătățile inversate, împărțirea PDB greșită, fără recitire) **prinse**. **DEDUS:** valoarea invalidării; că fereastra merge după UEFI |
| Ecranul (C-26) | `vram_window::screen_vram_range`: rândul „ecran:” din `hw` (os-192) + BAR1 → zona din VRAM a ecranului, rotunjită la 64 KiB; `TEST_MATRIX.md` B0 folosește os-192 și pasul 9 cere poza acestui rând | PASS (aritmetică). **DEDUS:** BAR1 = vedere liniară a VRAM-ului după UEFI |
| CI | rulările 43–45 | 43, 44 PASS; 45 verificată la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5). Nou: `vram_window`, `GpuMemory::writer_mut` | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **220 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fără placă: încărcătorul DMA al ucode-ului (I6/I7, în spatele `hw-write`); treapta 6 matmul (încărcări vectoriale);
`SET_PAGE_DIRECTORY` pentru canal. Cu placa (B0, os-192): I0–I3 + FWSEC + fișierele de pe stick + rândul „ecran:”, 0 scrieri;
apoi, cu Adrian: proba P (tinygrad). Pașii „fără placă” se împuținează: după încărcătorul DMA, restul I0–I10 cere placa.
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`); fișierele firmware pe stick.

---

## Sesiunea 10 — 27 octombrie 2026, ~19:05–19:55 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software),
compilare sau comparație cu antetele NVIDIA. Comenzi noi în hub: niciuna (C-18 și C-20 gata); am continuat pașii „fără placă” din sesiunea 9.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 38 verde; `tools/check.sh` verde înainte de orice schimbare (rustc 1.99.1); Mesa 25.0.7 reconstruit: `add64`, `matmul_smem`, `matmul_1d` **identice** (aceleași sume) | PASS |
| **I9a** formatele | generatorul `tools/gen-rm570` produce și `nvidia-rm570::regs::tu102_dev_mmu_ver2`: câmpurile PDE / PDE dublu / PTE ale MMU v2 din `dev_mmu.h` (NVIDIA 570.144, MIT; copia completă e cea din `kernel-open/nvidia-uvm/hwref`, cea din `swref/published` e un ciot), tipul nou `EntryField` (câmpuri până la bitul 127, valorile prea mari refuzate, nu tăiate); restul `regs.rs` a ieșit **identic** | PASS (test nou: pozițiile = citirea de mână) |
| **I9a** tabelele de pagini | `nvidia-ga104::mmu::GpuMemory`: VRAM și adresele GPU prin `gpu-memory::RangeAllocator` (fără suprapuneri), tabelele PD3→PD2→PD1→PD0 (dublu)→PT (pagini de 4 KiB) după nivelurile NVIDIA (`kern_gmmu_fmt_gp10x.c`), fiecare tabelă **golită înainte de legare**, mapare dublă refuzată fără nicio scriere; implementează `GoldenMemory` (înlocuiește alocatorul de test al sesiunii 9). **Verificare independentă:** `gpu-sim::vram` (VRAM cu „otravă” la octeții nescriși + un cititor al tabelelor cu pozițiile scrise de mână) | PASS (SIMULARE): 10 teste noi; „golden image” cap-coadă prin cozi cu tabelele reale: toate cele 10 buffere GR (3,3 MiB) verificate pagină cu pagină; nicio tabelă în interiorul unui buffer; o greșeală plantată într-un PTE e prinsă. **DEDUS** (tinygrad): `NO_ATS=1`, `KIND=6`, fereastra VA de la 64 GiB |
| **E** treapta 5 matmul | `matmul_2d.comp` (siboehm „2D blocktiling”: 64 de fire pe grup, 8×8 rezultate pe fir): 1 953 instrucțiuni, 31 248 B, 94 registre, 4 KiB partajată, o barieră, **0 memorie locală**; `cmdproc::matmul_2d_on_cpu` urmează algoritmul. **Constatare:** fără `[[unroll]]` NAK ține sumele în memoria locală a firului (256 B), pe care lansatorul nostru nu o pregătește | PASS (SIMULARE): 5 forme **identice bit cu bit** cu `matmul_fma_ftz`; cazul −0,0; lansări greșite refuzate, 0 scrieri în C; o greșeală plantată prinsă |
| Constatări | tabelul din `COMPATIBILITATE_FIRMWARE.md` („De verificat”): mărimea rădăcinii trimise lui RM (32 B la noi, 16 B la tinygrad); unde e imaginea ecranului UEFI în VRAM (de aflat la B0); invalidarea TLB după scrierea tabelelor (I9b, nescrisă) | notate |
| CI | rulările 39 (I9a) și 40 (treapta 5) | 39 PASS; 40 verificată la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5). Nou: modulul `mmu`; `nvidia-ga104` depinde acum și de `gpu-memory` (din același repo) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **211 teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fără placă: încărcătorul DMA al ucode-ului (I6/I7, în spatele `hw-write`); I9b = scrierea VRAM printr-o fereastră BAR +
invalidarea TLB (în spatele `hw-write`) și `SET_PAGE_DIRECTORY`; treapta 6 matmul (încărcări vectoriale). Cu placa (B0): I0–I3 + FWSEC + fișierele
de pe stick, 0 scrieri, plus locul imaginii ecranului în VRAM; apoi, cu Adrian: proba P (tinygrad).
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`); fișierele firmware pe stick.

---

## Sesiunea 9 — 27 octombrie 2026, ~13:05–13:55 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software),
compilare sau comparație cu antetele NVIDIA. Comenzi noi în hub: niciuna (C-18 și C-20 gata); am continuat pașii „fără placă” notați în sesiunea 8.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 35 verde; `tools/check.sh` verde înainte de orice schimbare (rustc 1.99.1); Mesa 25.0.7 reconstruit: `add64`, `matmul_naive`, `matmul_smem` **identice** (aceleași sume) | PASS |
| **I8e** structurile | generatorul `tools/gen-rm570` produce `nvidia-rm570::rmapi` din antetele NVIDIA 570.144 (MIT): parametrii pentru client/dispozitiv/subdispozitiv/spațiu de adrese/canal, tabela motoarelor, PDE rezervate, bufferele de context GR, PROMOTE_CTX, numerele claselor și comenzilor; antetele `rpc_gsp_rm_alloc/control_v03_00` (tablou flexibil) → poziții calculate de clang, emise ca constante (fără `unsafe`). `regs.rs`, `structs.rs`, `sysinfo.rs` au ieșit **identice** la regenerare | PASS (verificările bindgen la compilare + `rm_api_layouts_570_144`) |
| **I8e** „golden image” | `gsp::rmapi` (mesajele `GSP_RM_ALLOC`/`GSP_RM_CONTROL`, toate pozițiile prin `offset_of!` pe structurile generate) + `gsp::golden` (`init_golden_image`, ordinea după tinygrad `ip.py`: client → dispozitiv → subdispozitiv → spațiu de adrese → tabela motoarelor → PDE rezervate 512 MiB → canal 32 intrări GR0 → mărimile bufferelor GR → 10 buffere, 9 promovate → compute + copiere); `QueueTransport` (cozile reale, evenimentele GSP păstrate deoparte, limită de timp). **Verificare independentă:** `gpu-sim::fake_rm`, cu pozițiile scrise de mână din antete, care cere părinți corecți, mărimi 570.144, VA space existent, și refuză obiectul compute fără context promovat | PASS (SIMULARE): 10 teste noi; secvența cap-coadă prin cozi: 7 alocări + 4 comenzi acceptate, alocările VRAM nu se suprapun; refuzurile RM întorc codul RM (niciodată succes); GSP tăcut = limită de timp. Două greșeli plantate (un buffer nepromovat, `hVASpace` pus în alt câmp) **sunt prinse**. **DEDUS:** valorile empirice tinygrad (`flags=0x200320`, `internalFlags=0x1a`, `cid=3`, clientul `0xc1e00004`) |
| Constatări | tinygrad trimite `bIsPassthru=1` în `GspSystemInfo` (noi 0); la clientul RM, `hObject` diferă între tinygrad și nouveau | notate în `COMPATIBILITATE_FIRMWARE.md` („De verificat”), de lămurit cu jurnalul probei P |
| **E** treapta 4 matmul | `matmul_1d.comp` (siboehm „1D blocktiling”: 512 fire pe grup, 8 rezultate pe fir, plăci 64×8 și 8×64): 478 instrucțiuni, 7 648 B, 24 registre, 4 KiB partajată, o barieră, `ffma.ftz`, determinist; `cmdproc::matmul_1d_on_cpu` urmează algoritmul | PASS (SIMULARE): 4 forme **identice bit cu bit** cu `matmul_fma_ftz`; cazul −0,0; lansări greșite refuzate, 0 scrieri în C; două greșeli plantate prinse |
| CI | rulările 36 (I8e) și 37 (treapta 4) | PASS |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **196 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fără placă: încărcătorul DMA al ucode-ului (I6/I7, în spatele `hw-write`); alocatorul VRAM + tabelele de pagini Ampere
(I9, care vor implementa `GoldenMemory`); treapta 5 matmul (2D blocktiling). Cu placa (B0): I0–I3 + FWSEC + fișierele de pe stick, 0 scrieri;
apoi, cu Adrian: proba P (tinygrad), al cărei jurnal se compară cu GSP-ul fals, cu RM-ul fals (golden image) și cu câmpurile QMD.
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`); fișierele firmware pe stick.

---

## Sesiunea 8 — 27 octombrie 2026, ~08:05–08:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software),
compilare sau comparație cu antetele NVIDIA. Comenzi noi în hub: niciuna (C-18 și C-20 erau gata); am continuat pașii „fără placă” notați în sesiunea 7.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| Pornire | CI rularea 32 verde; `tools/check.sh` verde înainte de orice schimbare; rustc actualizat la 1.99.1 | PASS |
| **I8c'** `GspSystemInfo` | generatorul `tools/gen-rm570` produce și `nvidia-rm570::sysinfo` (`gsp_static_config.h`@570.144, MIT, 928 B, cu verificările bindgen); `regs.rs`/`structs.rs` au ieșit **identice** la regenerare. `nvidia-ga104::gsp::sysinfo::encode`: BAR0/BAR1/BAR3, `domain<<32 \| bus<<8 \| slot`, ID-urile PCI ca dword-urile citite, oglinda PCFG 0x88000/0x1000, pagina 4 KiB, limita VA; ACPI/SR-IOV/hypervisor = 0 („absent”); intrările imposibile (alt producător, BAR0 lipsă/nealiniat…) refuzate | PASS (SIMULARE): 3 teste + verificarea față de antet; pornirea simulată cap-coadă trimite acum conținutul real `SET_SYSTEM_INFO` (plăcuța workstation-ului) și tabela reală `SET_REGISTRY`. **DEDUS:** că GSP-RM acceptă zerourile pe placa reală |
| **E** treapta 3 matmul | Mesa 25.0.7 reconstruit (add64 și coalesced: aceleași sume); `matmul_smem.comp` (plăci 16×16 în memoria partajată, o barieră): 218 instrucțiuni, 3 488 B, 19 registre, 2 KiB partajată, `ffma.ftz`; `qmd::encode_with_shared` (câmpurile pentru memoria partajată + bariere, după Mesa NAK `qmd.rs`); `gpu-sim::cmdproc::register_program_with_needs` | PASS (SIMULARE): 4 forme (inclusiv plăci parțiale) **identice bit cu bit** cu `matmul_fma_ftz`; cazul −0,0 prinde o variantă care ar aduna zerouri (verificat: varianta greșită pică); QMD fără memorie partajată/barieră = refuzat, 0 scrieri în C |
| Constatare | Mesa NAK pune mereu în QMD trei câmpuri pe care noi nu le punem (`API_VISIBLE_CALL_LIMIT`, `SAMPLER_INDEX`, `SM_GLOBAL_CACHING_ENABLE`) | notat în `COMPATIBILITATE_FIRMWARE.md` („De verificat”), de aliniat cu jurnalul probei P |
| CI | rulările 33 (I8c') și 34 (treapta 3) | 33 PASS; 34 verificată la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **184 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**Următorul pas:** fără placă: treapta 4 matmul (mai multe rezultate pe fir, 1D blocktiling); „golden image” (I8e, după tinygrad, în SIMULARE
pe GSP-ul fals); încărcătorul DMA al ucode-ului (I6/I7, în spatele `hw-write`). Cu placa (B0): I0–I3 + FWSEC + fișierele de pe stick, 0 scrieri;
apoi, cu Adrian: proba P (tinygrad), care dă jurnalul de comparat cu GSP-ul fals (și cu câmpurile QMD de mai sus).
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`); fișierele firmware pe stick.

---

## Sesiunea 7 — 27 octombrie 2026, ~01:25–01:45 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software),
aritmetică sau compilare. Comanda lucrată: **C-20**, pașii rămași din sesiunea 6: D partea 2, I4c, E.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-20 reluat | hub `COMENZI.md` C-20 → „reluat 01:28, sesiunea 7” | gata |
| B (completare) | generatorul `tools/gen-rm570` + `dev_bus.h` (`NV_PBUS_SW_SCRATCH`), `rmgspseq.h` (codurile secvențiatorului), `rmRiscvUcode.h` (`RM_RISCV_UCODE_DESC`, 84 B), toate NVIDIA MIT 570.144; eticheta sursei din `regs.rs` corectată (scria „open-gpu-doc” la antetele din open-gpu-kernel-modules) | PASS (verificările bindgen la compilare) |
| **D partea 2a** GSP fals pe registre | `gpu-sim::fake_gsp`: falcon-ul GSP + SEC2 (reset, „scrubbing”, nucleu falcon/RISC-V, start/oprire, mailbox), WPR2 scris după FWSEC, Booter care pornește RISC-V-ul, soneria; 5 defecte de simulat. `nvidia-ga104::gsp::falcon`: I6 (`fwsec_frts`) și I7 (`booter_load`) pe registre, prin `GuardedBar0` (scrieri **doar** în ferestrele GSP/SEC2, fiecare în jurnal cu valoarea înainte/după; pe placa reală cere `HardwareWritePermit` = opțiunea `hw-write`) | PASS (SIMULARE): 5 teste — secvența întreagă; fiecare defect raportat (nu sărit); ordine greșită, regiune FRTS greșită, FWSEC de două ori, încărcătorul lipsă = eroare, niciodată succes fictiv; BAR „real” fără permis = refuzat, 0 scrieri |
| **D partea 2b** secvențiator + INIT_DONE | `gsp::sequencer`: cele 9 comenzi (din antet), executate doar prin `GuardedBar0`; `wait_init_done` (sare peste evenimentele străine, rulează cererile secvențiatorului, limită de timp) | PASS (SIMULARE): 4 teste — **pornire simulată cap-coadă: I6 → I7 → cozi → SET_SYSTEM_INFO/SET_REGISTRY + sonerie → cerere de secvențiator (6 comenzi, inclusiv CORE_RESET/CORE_RESUME) → GSP_INIT_DONE**; scrieri cerute în afara GSP/SEC2 refuzate; GSP tăcut = limită de timp |
| **I4c** antetele fișierelor | `nvidia-ga104::fw_hdr`: `nvfw_bin_hdr` (0x10de), descriptorul RISC-V (generat), „HS v2” al Booter-ului (semnături, `patch_loc`/`patch_sig`, aplicații); totul verificat să stea în fișier; conținutul rămâne opac | PASS (SIMULARE): 3 teste pe fișiere sintetice; pe fișierele reale: NOT TESTED |
| **E** oracolul FMA | `gpu-compute::math::fma_f32` (o rotunjire, no_std) — **identic bit cu bit cu `std` pe 2 000 000 de cazuri** (testul prinde o implementare greșită); `ftz`, `reference::add_ftz`, `matmul_fma`, `matmul_fma_ftz` | PASS (gazdă) |
| **E** NAK + matmul | Mesa 25.0.7 reconstruit în cloud (`add64` iese **identic**, aceeași sumă); `build.sh kernel <nume>`; `matmul_naive.comp` (treapta 1) și `matmul_coalesced.comp` (treapta 2): fiecare 51 de instrucțiuni, 816 B, 19 registre. **Constatare:** NAK folosește `ffma.ftz` / `fadd.ftz` (subnormalele aduse la 0) → oracolele programelor GPU sunt variantele `_ftz`; baza grupurilor stă în cbuf0 0x0 (trebuie 0) | PASS (SIMULARE): treptele 1 și 2 lansate prin pushbuffer + QMD în procesorul de comenzi simulat, **identice bit cu bit** cu `matmul_fma_ftz`; nimic scris după C; grilă prea mică = C parțial; program schimbat = refuzat. Programul „rulează” pe procesor, nu pe placă |
| CI | rulările 28–31 | verificate la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot singura linie `pub` = valoarea `GSP_VERSION` (sesiunea 5). Nou: `Mmio::is_simulation` (metodă cu valoare implicită, compatibilă) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **176 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; `nvidia-ga104 --features hw-write`: clippy + teste PASS. Nicio scriere în placă.

**C-20:** B, C, D, E (treptele 1–2) gata în SIMULARE; A rămâne doar pregătită (se rulează doar cu Adrian de față).
**Următorul pas:** fără placă: treapta 3 matmul (memorie partajată) și 2D blocktiling; încărcătorul DMA al ucode-ului (I6/I7, în spatele
`hw-write`); `GspSystemInfo` (I8c'); „golden image” (I8e). Cu placa (B0, 27–28 oct): I0–I3 + FWSEC + fișierele de pe stick, 0 scrieri;
apoi, cu Adrian: proba P (tinygrad), care dă jurnalul de comparat cu GSP-ul fals.
**De la Adrian:** fereastra B0 (lista în `TEST_MATRIX.md`).

---

## Sesiunea 6 — 26 octombrie 2026, ~19:25–19:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (modele software),
aritmetică sau comparație cu antetele NVIDIA. Comanda lucrată: **C-20** (hub), în ordinea B → C → A (pregătire) → D. C-18 era deja gata.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-20 preluat | hub `COMENZI.md` C-20 → `preluat (19:27)` | gata |
| **B** antete generate | crate nou `nvidia-rm570` (doar date, no_std): **1 419 valori** generate din antetele MIT NVIDIA (open-gpu-kernel-modules **570.144**, commit fixat; open-gpu-doc, commit fixat): registrele GA102 falcon/GSP/SEC2/RISC-V/FBIF/GC6, `WPR2_ADDR_*`, metodele C56F/C7C0, QMD V03_00; structurile `GspFwWprMeta`, `msgqTxHeader`, `GSP_ARGUMENTS_CACHED` prin bindgen-cli 0.71.1 (cu verificări de mărime/poziție la compilare). Unealta: `tools/gen-rm570/` (doar pe gazdă). Notificarea NVIDIA în `LICENSE-NVIDIA` | PASS: 7 teste + verificările bindgen |
| B: verificarea codului vechi | offset-urile scrise de mână în sesiunea 5 (WPR meta, cozi, argumentele GSP, GFW_BOOT, pushbuffer/GPFIFO) comparate automat cu antetele | **PASS: toate egale** (`tests/rm570_crosscheck.rs`, 5 teste) |
| **C** RPC mari | „continuation records” (funcția 71) după `rpc.c` 570.144: `rpc::encode_split` / `join_split` | PASS (SIMULARE): 1 test (20 de elemente → 16 + continuare; ordine/secvență greșită refuzată) |
| C: SET_REGISTRY | `gsp::registry` (`PACKED_REGISTRY_TABLE`): cele 2 intrări folosite pe GA102 (`RMForcePcieConfigSave=1`, `RMSecBusResetEnable=1`), 82 de octeți | PASS (SIMULARE): 3 teste |
| C: „golden image” | pas nou I8e notat în `COMPATIBILITATE_FIRMWARE.md`; nu e încă în `init.rs` (o variantă nouă în enumerarea publică ar putea strica OS-ul) | gata (documentat) |
| **A** pregătire | `tools/proba-tinygrad/proba.sh` (tinygrad `9cf7829a6` + tinymesa/NAK, jurnalul `wreg:` pe stick; se oprește fără `CONFIRM_ADRIAN=da`, fără placă, cu nouveau încărcat sau cu sume greșite); instrucțiuni pe minute în `TEST_MATRIX.md` partea **P**; parserul `gpu-sim::golden_log` | script: **NERULAT** (verificat doar că refuză fără confirmare); parser PASS (SIMULARE): 3 teste pe un jurnal scris de mână |
| **D** partea 1 | `gpu-sim::cmdproc`: procesorul de comenzi simulat (GPFIFO, pushbuffer, semafoare, `SET_OBJECT`, `SEND_PCAS_A` + `PCAS2_B`, QMD V03_00 citit cu valorile din antete); `nvidia-ga104::qmd` (construiește QMD-ul) | PASS (SIMULARE): `add64` (codul NAK real, 240 B) lansat cap-coadă, rezultatul **identic bit cu bit** cu `reference::add`, semaforul `release0` și cel de canal la valorile așteptate; lansări greșite refuzate. Programul „rulează” pe procesor, nu pe GPU |
| D partea 2 (GSP fals la nivel de registre) | — | NOT TESTED (nescris; sesiunea următoare) |
| E (NAK + matmul) | — | NOT TESTED (nescris; Mesa trebuie reconstruit în cloud; tratarea FMA de decis) |
| CI | rulările 22 (B) și următoarele | PASS la 22; restul verificate la final |
| Compatibilitate OS | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: tot o singură linie `pub` (valoarea `GSP_VERSION`, din sesiunea 5). **Nou:** `nvidia-ga104` depinde de `nvidia-rm570` (același repo, MIT) | PASS (doar adăugări) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **157 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; și `--features hw-write`: clippy PASS. Nicio scriere în placă, nicăieri.

**Următorul pas:** fără placă: D partea 2 (GSP fals pe registre: reset falcon, mailbox, WPR2 după FWSEC, INIT_DONE + o cerere de
secvențiator), apoi I4c (antetele `bootloader`/`booter_load`, structura `nvfw_bin_hdr` în generator), apoi E (Mesa NAK reconstruit, matmul naiv f32 +
oracol FMA). Cu placa (B0, 27–28 oct): I0–I3 + FWSEC + fișierele de pe stick; dacă rămâne timp și Adrian vrea: proba P (tinygrad).
**De la Adrian:** fereastra B0; pentru proba P: un al doilea stick cu Ubuntu 24.04 live și laptopul pentru SSH.

---

## Sesiunea 5 — 26 octombrie 2026, ~17:15–17:45 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Tot ce scrie „PASS” e pe calculatorul gazdă: SIMULARE (GSP simulat, imagini
sintetice), aritmetică sau compilare. Deciziile lui Adrian din 26 oct 17:10 (hub C-18): firmware NVIDIA **570.144**, separat pe stick; compilator **Mesa NAK**.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| a. C-18 preluat | hub `COMENZI.md` C-18 → `preluat`; deciziile notate în `RESEARCH_I4_I8.md` §5, `RISKS.md` (B3, B4, B5, B9 rezolvate; riscuri noi), `TOOLCHAIN.md`; `.gitignore` pentru `*.bin`/`firmware/` | gata |
| b. Tabelul de compatibilitate | `docs/COMPATIBILITATE_FIRMWARE.md`: 23 de rânduri I0–I10 (sursă, ABI 570.144, fișier Rust, test, stare) + cele 4 fișiere de pus pe stick, cu mărimi și SHA-256 | gata |
| c. I4 | `firmware::GSP_570_144` (mărimi + SHA-256 calculate din fișierele oficiale linux-firmware, apoi șterse), `load_gsp_set` (citire de pe stick prin `FirmwareSource`), `sha256` scris după FIPS 180-4; planul se oprește acum la **I5**; backend-ul refuză I4 fără firmware | PASS (SIMULARE): 5 + 3 teste (vectori NIST, un octet schimbat, fișier lipsă/trunchiat, manifestul real refuză orice alt conținut) |
| c. I5–I8 | `gsp::wpr_meta` (GspFwWprMeta 256 B), `gsp::libos` (regiunile LibOS, GSP_ARGUMENTS_CACHED 72 B), `gsp::msgq` (memoria partajată: tabela de pagini + 2 cozi × 63 elemente, SWAP_RX), `gsp::rpc` (element + antet RPC v3 + suma de control XOR, numerele funcțiilor 570.144, antetul secvențiatorului), `gsp::elf` (secțiunile `.fwimage`/`.fwsignature_ga10x`) | PASS (SIMULARE): 20 de teste, inclusiv un „GSP simulat” scris separat (pornire, INIT_DONE, 300 de mesaje cu ocolirea inelului, coadă plină, mesaje corupte/în afara ordinii) |
| c. Siguranță | nicio scriere în placă nicăieri; `gsp::HardwareWritePermit` există doar cu opțiunea de build `hw-write` (oprită implicit) | PASS (test cu și fără opțiune) |
| d. NAK pe gazdă | `tools/nak/`: Mesa 25.0.7 (NVK + NAK + drm-shim) construit în cloud; `add64.comp` compilat pentru GA104 (SM 8.6) fără placă: **15 instrucțiuni, 240 octeți** (`tools/nak/out/add64.sm86.sass`, determinist) | PASS (compilare); rularea pe placă: NOT TESTED (vine după I8–I10) |
| e. Fereastra pe workstation | `TEST_MATRIX.md` partea **B0**: pregătirea stick-ului (unde se pun fișierele, verificarea sumelor pe Windows), 10 pași, 0 scrieri în placă | gata |
| Integrare OS | `integration/cyber-universe/UTILIZARE.md` (pentru C-19: **nu există `main`**, fixarea pe un commit din `g0-g2-fundatie`), `I4_gpu-firmware.md` (propunere: comanda `gpu firmware`, doar citire) | gata (propunere) |
| CI | rularea 14 roșie: lint nou în clippy 1.99 (`chunks_exact` → `as_chunks`); reprodus local după `rustup update` (1.99.1), reparat | PASS: rulările 16–18 verzi |
| Compatibilitate | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: o singură linie `pub` „ștearsă” = **valoarea** `GSP_VERSION` schimbată din `"535.113.01"` în `"570.144"` (forma e aceeași; OS-ul nu o folosește) | PASS (doar adăugări + o valoare, notată) |

Verificări (`tools/check.sh`, rustc 1.99.1 stable): format PASS, clippy `-D warnings` PASS, **134 de teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS; și `--features hw-write`: clippy + teste PASS.

**Următorul pas:** fără placă: (1) antetele fișierelor `bootloader`/`booter_load` (offset-urile cod/date/manifest, după antetele MIT nouveau —
lipsesc pentru WPR meta, rândul I4c); (2) conținutul `GspSystemInfo` și al tabelei de registru (I8c); (3) registrele falcon GA10x pentru I6–I7,
scrise dar oprite. Cu placa (fereastra B0, 27–28 oct): I0–I3, FWSEC și verificarea fișierelor de pe stick.
**De la Adrian:** fereastra pe workstation și fișierele firmware pe stick (B0); urcarea tag-ului `stabil-2026-10-23` (tot 403 din cloud).

---

## Sesiunea 4 — 24 octombrie 2026, ~01:20–01:40 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Doar calcul pe procesorul gazdei.
C-16 (integrarea în OS) a fost făcut între timp de sesiunea OS, pe commit-ul nostru `41e44ba` (Release OS `os-189`).

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| 0. Tag-ul `stabil-2026-10-23` | există local, adnotat, pe `41e44ba`; push reîncercat o dată | **BLOCKED**: HTTP 403 (politica proxy-ului cloud: tag-urile nu se pot urca). OS-ul e fixat pe commit `41e44ba`, deci nu blochează nimic |
| Compatibilitate | `git diff 41e44ba HEAD` pe `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`: nicio linie `pub` ștearsă | PASS (doar adăugări) |
| c. Backend CPU, mai multe nuclee | `gpu-compute::rows`: `split_rows`, `softmax_rows_range` (cauzal, cu rândul absolut), `causal_attention_rows`, `cross_entropy_terms` + `cross_entropy_mean`; fără stare globală, ieșiri disjuncte | PASS (gazdă): 4 teste, rezultatul unit **identic bit cu bit** cu `reference` pentru 1, 2, 3, 4, 7, 16, 40 de părți; pe nucleele OS-ului NOT TESTED |
| b. Sprijin integrare | `integration/cyber-universe/UTILIZARE.md`: fixarea actuală, promisiunea de compatibilitate, ce e nou după `41e44ba`, exemple (identificare doar-citire, SIMULARE cu configurația workstation-ului, operație pe n nuclee cu toleranța 0); README-ul `gpu-compute` explică ce se împarte prin felii și ce cere `rows` | gata |
| CI | rularea 11 (codul nou) verde | PASS |
| Placă reală | — | NOT TESTED (Adrian plecat) |

Verificări (`tools/check.sh`, rustc 1.97.0 stable): format PASS, clippy `-D warnings` PASS, **106 teste PASS** (1 ignorat: viteza),
build `x86_64-unknown-none` PASS. Nicio scriere nouă în registre.

**Următorul pas:** fără placă și fără decizia de licență **nu mai e nimic util de făcut** (pașii a–d sunt acoperiți; I4+ depind de
firmware-ul NVIDIA, adică de decizia lui Adrian). Cu placa: testul I0–I3 (+5c FWSEC) din `TEST_MATRIX.md` partea B.
**Blocate de Adrian:** licența firmware-ului, compilatorul (NAK vs ptxas), fereastra pe workstation, urcarea tag-ului.

---

## Sesiunea 3 — 23 octombrie 2026, ~19:25–19:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Testele pe imagini ROM sunt SIMULARE; restul e aritmetică pură.
Pașii a–e din prompt erau deja gata din sesiunea 2; am făcut pașii următori notați atunci.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| C-16 (hub): punct de revenire | tag-ul adnotat `stabil-2026-10-23` creat local pe `41e44ba` | **BLOCKED**: push-ul tag-ului refuzat (HTTP 403, politica proxy-ului sesiunii cloud); ramura se urcă normal. OS-ul poate fixa dependența pe commit-ul `41e44ba492c606ba5abf15126210caf1313b9e6e` (C-16 permite „tag / commit”) |
| CI | repo-ul public (decizia lui Adrian, 19:10) → GitHub Actions merge din nou | PASS: rulările 7 și 8 verzi |
| I3b: descriptorul FWSEC | `nvidia-ga104/src/fwsec.rs`: jetonul BIT 0x70 → tabela PMU → aplicația 0x85 (FWSEC_PROD) → `FalconUCodeDescV3`; unde stau semnăturile și ucode-ul (și dacă trece dintr-o imagine FWSEC în următoarea); **ucode-ul nu e citit niciodată** (test dedicat); alegerea semnăturii după siguranță (formulă DEDUS, nefolosită pe placă) | PASS (SIMULARE), 11 teste |
| I5 pregătire: regiunile din VRAM | `nvidia-ga104/src/fb_layout.rs`: VGA, FRTS, încărcător, ELF, heap WPR2 (LIBOS3), WPR2, heap 1 MiB; pentru 8 GiB GSP ia ultimii 162 MiB (cu mărimi SIM ale firmware-ului) | PASS (aritmetică), 6 teste |
| I5 pregătire: radix3 | `nvidia-ga104/src/radix3.rs`: lista de pagini prin care GSP își găsește imaginea în RAM; verificată prin parcurgere, octet cu octet | PASS (aritmetică), 3 teste |
| Placă reală | — | NOT TESTED (Adrian plecat) |

Verificări (`tools/check.sh`, rustc 1.97.0 stable, Linux x86_64): format PASS, clippy `-D warnings` PASS, **102 teste PASS** (1 ignorat:
măsurătoarea de viteză), build `x86_64-unknown-none` PASS. Nicio scriere nouă în registre; niciun registru nou pe lista permisă.

**Următorul pas:** fără placă și fără decizia de licență **nu mai e nimic util de făcut**: următorul (mesajele RPC GSP-RM) depinde de
versiunea firmware-ului NVIDIA, deci de decizia lui Adrian. Cu placa: testul I0–I3 din `TEST_MATRIX.md` partea B (acum și pasul 5c, FWSEC).
**Blocate de Adrian:** licența firmware-ului (I4 → tot ce urmează), compilatorul (NAK vs ptxas), fereastra pe workstation, tag-ul de revenire.

---

## Sesiunea 2 — 23 octombrie 2026, ~13:50 (ora României), în cloud, FĂRĂ placă

**Nimic din această sesiune nu a fost testat pe RTX 3070 Ti.** Toate testele hardware sunt pe modelul `gpu-sim` = SIMULARE.

| Pas | Ce s-a făcut | Rezultat |
|---|---|---|
| a. Datele workstation-ului | `docs/HARDWARE_WORKSTATION.md`; `gpu-sim::workstation` (FAPT din K0) + `SimConfig::workstation_rtx3070ti()`; 2 teste noi | PASS (SIMULARE) |
| a'. Dependența de ReBAR / Above-4G | analiză: I0–I8 **nu** depind de ele; BAR1 256 MiB ajunge; VT-d oprit simplifică DMA, dar fără plasă | gata (DEDUS) |
| b. CI | mutat în `.github/workflows/ci.yml` — push acceptat; jobul `kernel-integration` scos (repo OS privat + patch depășit) | PASS: rulările 2–4 verzi pe GitHub; **rularea 5 (doar documente schimbate) BLOCKED**: joburile nu primesc calculator de la GitHub (0 pași, ~5 s, de 2 ori) — cauză probabilă: limita de minute/plată Actions pentru depozite private (neverificat) |
| c. I2 GFW_BOOT | `nvidia-ga104/src/gfw.rs`: 2 registre noi pe lista permisă (0x118128, 0x118234), limită 4 s, zero scrieri; 5 teste | PASS (SIMULARE) |
| c. I3 VBIOS | `nvidia-ga104/src/vbios.rs`: fereastra PROM (BAR0+0x300000), IFR/RFRD, lanț PCIR/NPDE, tabela BIT; limite 2 s / 300 000 citiri; 8 teste pe imagini sintetice | PASS (SIMULARE) |
| c. Planul | I2, I3 marcate implementate (doar citire); `initialize()` se oprește acum la **I4** (licența); plan de test pe placă în `TEST_MATRIX.md` | PASS (SIMULARE) |
| d. Backend CPU | `gpu-compute/src/kernels.rs`: matmul pe blocuri + matmul cu greutăți bf16 (op 9), **identice bit cu bit** cu referința; bf16 verificat exhaustiv (65 536 valori) și față de un oracol de rotunjire | PASS (gazdă) |
| e. Cercetare I4–I8 | `docs/RESEARCH_I4_I8.md` + argumentele pentru deciziile lui Adrian; fără cod care scrie în placă | gata |
| Placă reală | — | NOT TESTED (Adrian plecat; B1) |

Verificări (`tools/check.sh`, rustc 1.97.0 stable, Linux x86_64): format PASS, clippy `-D warnings` PASS, **82 de teste PASS** (1 ignorat:
măsurătoarea de viteză), build `x86_64-unknown-none` PASS.

**Următorul pas:** fără placă — extragerea descriptorului FWSEC din VBIOS (doar citire, pe imagine sintetică) și modelul aritmetic al
regiunilor WPR2/`GspFwWprMeta`; cu placa — testul I0–I3 din `TEST_MATRIX.md` (partea B), după ce OS-ul are comenzile `gpu gfw` / `gpu vbios`.
**Blocaj nou:** GitHub Actions nu mai pornește joburile (vezi rândul b) — *rezolvat în sesiunea 3: repo-ul a devenit public.*
**Blocate de Adrian:** licența firmware-ului (I4 → tot ce urmează), compilatorul (NAK vs ptxas), fereastra pe workstation.

---

*Sesiunea 1 (mai jos), 23 octombrie 2026. Etichete: FAPT (verificat), SIMULARE (doar pe modele software), ESTIMARE, NECUNOSCUT.*

## G0 — Audit și inventar

### Ce exista la început (FAPT)
- `Adriancu91/cyber-gpu`: repository **gol** (niciun commit, niciun ref; `git ls-remote` fără ieșire, cod 0).
- Workspace local `C:\Users\krono\Desktop\gpu`: gol (doar `.claude/`).
- Calculatorul folosit în seara asta: laptop Lenovo, i5-1135G7, Intel Iris Xe (`8086:9a49`), 8 GB. **Nu are placă NVIDIA**,
  deci **nu e workstation-ul**. Nimic nu s-a putut testa pe RTX 3070 Ti.
- Toolchain: nu exista Rust. Instalat `rustup` (winget, sursa oficială) + `stable-x86_64-pc-windows-gnu` (rustc 1.99.1)
  + ținta `x86_64-unknown-none`. Fără MSVC Build Tools (de aceea toolchain-ul GNU). Fără QEMU, fără `gh`.

### API-urile cyber-universe verificate în cod (commit `2d038de`, 22 oct)
| Afirmație din ARHITECTURA_KERNEL | Verificat în cod | Observație importantă pentru GPU |
|---|---|---|
| enumerare PCIe, BAR-uri 64 biți | DA: `pci::Device`, `bar(i)`, `first_memory_bar()` | **nu există dimensionarea BAR-urilor**; doar `read32/write32` (nu 8/16 biți) |
| `enable()` memorie + Bus Master | DA: `enable_as()`, bit cu bit, jurnalizat | nivelul 0 al GPU-ului **nu îl cheamă** |
| `map_mmio` | DA: UC (PCD+PWT) | **sare peste paginile deja mapate** → o zonă deja mapată poate rămâne cache-abilă; glue-ul nostru refuză în acest caz |
| DMA contiguu sub 4 GB | DA: `alloc_contiguous_between(n, 16<<20, 1<<32)`, `pin` | nu e zeroizată; limita 4 GB e politică, nu a GPU-ului |
| jurnal RAM + serial | DA: `info!/warn!/error!`, inel 64 KiB | |
| fără IOMMU, SMP, MSI | DA (absente) | |
| fără salvare SSE/AVX | DA | crate-urile noastre folosesc f32 în soft-float pe ținta kernelului |
| crate-uri separate, teste pe gazdă cu model | DA: tiparul `rtl8168/` (`trait Hw` + `model.rs`) | refolosit: `ConfigSpace`/`Mmio` + `gpu-sim` |

### Necunoscute hardware (rămân pentru K0 pe workstation)
BAR0/BAR1/BAR3 reale, Above-4G Decoding, Resizable BAR, starea IOMMU, Secure Boot, ID-ul subsistemului, versiunea VBIOS.
Instrumentul: `tools/k0-inventar-workstation.ps1` (Windows, doar citire; testat pe laptop).

## Stadiul pe etape

| Etapă | Stare | Dovadă |
|---|---|---|
| G0 audit | **gata** | acest document |
| G1 nucleul generic | **gata (gazdă)** | `gpu-core`: erori, I1, stări, jurnal; teste PASS |
| G2 descoperire GPU | **implementat, testat doar în SIMULARE** | `gpu-pci` + `nvidia-ga104::probe`; zero scrieri, verificat de teste; patch kernel `gpu identifica` |
| G3 cercetare/inițializare | **cercetare gata; sesiunea 2: I2–I3 implementate (doar citire, SIMULARE), cod oprit la I4** | `docs/GA104_INITIALIZATION.md`, `init.rs` (plan I0–I10) |
| G4 memoria GPU | **parțial** | invarianți + allocator + DMA policy + poarta IOMMU (logică); sesiunea 3: regiunile GSP din VRAM + radix3 (aritmetică); nimic pe VRAM real |
| G5 primul calcul GPU | **NU** | blocat la I4–I8 (vezi mai jos) |
| G6 toolchain | **cercetare** | `docs/TOOLCHAIN.md`; niciun binar SM86 produs |
| G7 operații tensoriale | **referință CPU gata** | `gpu-compute::reference` (add, bias, matmul, layernorm, GELU, softmax cauzal, embedding, atenție, cross-entropy), teste diferențiale f64 PASS |
| G8 pregătire Kronos | **parțial** | `TensorDesc` (f32/bf16), `OpCode` cu convenție de argumente, `CpuBackend` prin I1 |

### Componente terminate / parțiale / blocate
- **Terminate (pe gazdă):** erori structurate, contractul I1, mașina de stări, jurnalul limitat, decodarea BAR, capabilități
  PCI/PCIe/ReBAR, raportul nivel 0, ID-uri GA104, decodarea BOOT_0/BOOT_42, lista de registre permise, allocatorul de intervale,
  tabela de buffere, inelul PUT/GET, fence-urile, math `no_std`, operatorii de referință, backend-ul CPU.
- **Parțiale:** dimensionarea BAR (scrisă și testată în simulare; pe hardware e opțiune explicită `gpu dimensiuni da`),
  codificarea pushbuffer/GPFIFO (după `clc56f.h`, niciodată executată), inventarul firmware (listă + verificare structurală).
- **Blocate:** I4 (licența și transportul firmware-ului), I5 (IOMMU + DMA), I6–I8 (falcon, GSP, RPC), I9–I10 (canal, QMD, program).

## Progres (ESTIMARE argumentată)
- **Până la primul calcul GPU real: ~10 %.** Din cei 11 pași I0–I10, primii doi (cei mai ieftini, doar citire) sunt scriși;
  pașii I6–I8 (falcon + GSP-RM + RPC) sunt, după volumul de cod din nouveau/nova-core, partea cea mai mare (ESTIMARE: 70 % din efort).
  Fără I8 nu există canal de comenzi, deci nimic nu rulează.
- **Implementarea totală (driver + toolchain + runtime util lui Kronos pe GPU): ~5 %.** Runtime-ul CPU de referință e
  un câștig real pentru K6-CPU, dar motorul de calcul GPU (compilator/assembler SM86, kernels matmul) nu a început.
- **Următorul prag tehnic:** rularea `gpu identifica` pe workstation, într-o fereastră aprobată de Adrian: confirmă BOOT_0 = 0x174xxxxx,
  BAR-urile și ReBAR, fără nicio scriere. Apoi I2 (GFW_BOOT) și I3 (citirea VBIOS), ambele doar citire.
