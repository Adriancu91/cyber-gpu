Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
jos, la „Ultimele sesiuni”, iar când trece de limită se arhivează (`REGULI.md` §9 din hub). Coada unică: `docs/COADA.md`.

**Etichete:** MĂSURAT = cifră de pe placa reală (RTX 3070 Ti din workstation, prin Cyber Universe OS); SIMULARE = modelul
`gpu-sim` pe gazdă (nu e dovadă pe placă); PROCESOR / CALCUL = socoteli pe gazdă. Sesiunile Cyber-GPU rulează în cloud, FĂRĂ placă.

## 1. Ce merge pe placa reală (MĂSURAT, prin OS)

| Ce | Unde e în cod | Stare |
|---|---|---|
| Pornirea plăcii: PCI, VBIOS, FWSEC-FRTS, GSP-RM (firmware NVIDIA 570.144 de pe stick, verificat SHA-256), canal de calcul | `gpu-pci`, `nvidia-ga104`, `nvidia-rm570` | PASS pe placă (nov 2026) |
| Reset FLR (placa readusă fără repornirea calculatorului), ceas termic, paza 80 / 85 / 70 °C, alarma 0x20 | `nvidia-ga104` | PASS pe placă |
| Antrenarea Kronos #513 (pasul întreg pe placă, programe proprii SM86 compilate cu Mesa NAK) | `nvidia-ga104::train_*`, `Plan` | PASS pe placă |
| Pasul pe 8 biți `--pas-q8` (lanțul implicit, §2) | `nvidia-ga104` | PASS pe placă |
| Adunarea loturilor (`--pas-q8-adunare-2`), lotul mare 8 / 9 (`--lot-513`) | `grad_accum`, `Plan` | PASS pe placă (os-611, os-620) |
| FlashAttention F7 (`--pas-atentie-fa`) | `attn_fwd_fa`, `attn_dsum`, `attn_back_kv_fa`, dQ, `Plan::with_flash` | rulează pe placă (os-630, os-647: 63,9 ms/pas), **oprit**: pachetul F7 PICĂ (§4) |
| Citirea mecanică a rândurilor de pe placă (`f7_verdict`, `parse_bench_row`) | `nvidia-ga104::f7_verdict` | PASS (CALCUL pe cifre MĂSURATE) |

## 2. Lanțul implicit și cifra martor

- **Lanțul implicit:** `--pas-q8` (pasul pe 8 biți) cu `-wq` (copiile greutăților în 3 lansări), atenția A1 (fără zerourile de
  deasupra diagonalei), `-wqa` (perechile dX / dW lipite), `-cst` (a doua trecere a sumelor pe coloane într-o lansare),
  `-pmax` (maximele făcute de producători, implicit sub `-wqa`), `xent_r3`, `--pas-v10-opt2`.
- **Martorul (MĂSURAT, os-630, lot 6, date reale, 8 dec 07:40 și 08:13, identic la toate zecimalele):** **70,334 ms pe pas**
  = 43 675 simb/s (OS-ul raportează 70,2 ms = 43 753 simb/s, ~112 % din Windows).
- **Recordul oficial** stă doar în `placa/record.json` din hub (azi: 46 016 simb/s, lot 9, date sintetice, os-620). Reperul
  Windows unic e o sarcină din coadă (nr. 3).
- **F7 pe placă (MĂSURAT, os-630, 07:56):** 63,907 ms pe pas (48 069 simb/s, ~122 % din Windows), atenția 14,46 → 8,04 ms.

## 3. Componentele (crate-urile)

| Crate | Ce face | Stare |
|---|---|---|
| `gpu-core` | contractul I1 (dispozitiv, memorie, cozi), erori | stabil; interfață publică doar prin adăugare |
| `gpu-pci` | PCI, BAR-uri, FLR | stabil |
| `gpu-memory`, `gpu-command` | alocator, invarianții M1–M6, cozi de comenzi | stabil |
| `nvidia-ga104` | backendul GA104: pornirea, GSP, programele SM86, pasul de antrenare, `Plan`, profilul pasului, verdictele | lucru curent (≈ 270 de fișiere de test; suita întreagă o rulează CI-ul) |
| `nvidia-rm570` | valori generate din antetele NVIDIA 570.144 (MIT, notificarea păstrată) | generat, neatins de mână |
| `gpu-compute` | tensori, operatorii Kronos în f32 (oracolul pe procesor), oracolul F7 (`attn_flash`) | stabil (129 de teste) |
| `gpu-sim` | modelul plăcii pentru teste pe gazdă — **doar SIMULARE** | unealtă |

Punct de revenire: commit-ul `41e44ba` (tag-ul `stabil-2026-10-23` **nu există pe GitHub** — depozitul n-are niciun tag; din cloud
nu se poate urca). Punctul stabil nou propus: `89632df` (driverul din os-630), de pus de centru — `docs/C-192_NR5_PUNCT_STABIL_P7.md`.
Toate scrierile în placă stau în spatele opțiunii `hw-write`, oprită implicit. Firmware-ul NVIDIA nu e în repo.

## 4. F7 (FlashAttention) — unde suntem

- Rândul F7 de pe placă: −6,4 ms pe pas, dar pierderea pasului 8 se abate cu **1,31e-3 > 1e-3** (regula §13.4 din
  `docs/C-173_ATENTIA_PROPRIE_PLAN.md`, scrisă înainte) → **F7 nu intră** (sesiunea 443).
- Cauza: la pasul 4 norma gradientului F7 e **+9,86 %** față de martor, cu aceleași greutăți → alt gradient pe același lot.
  În SIMULARE atenția F7 singură rămâne ≤ 9,1e-4 de lanțul de azi (T458) → ipoteza I1 slăbește; rămân **I2** (rotunjirea pe 8
  biți a perechii qkv pe lotul real) și **I3** (placa ≠ modelul). Doar o probă pe placă le deosebește (§28.4).
- Decizia lui Adrian (SG-1, 8 dec): F7 devine implicit doar dacă trec **(a) proba de cauză** și **(b) proba lungă** (1 000 de pași
  martor + 1 000 F7, lot 6, date reale), judecată după regula **LL-1…LL-3** (§29.3, scrisă înainte). Apoi lot 12.
- Partea noastră din pachet e gata în cod (sesiunea 446, §30): `nvidia_ga104::f7_long` — `judge_long` (LL-1…LL-3),
  `grad_groups` + `judge_cause` (normele pe 75 de grupuri la pașii 1–10, unde pornește abaterea pe drumul înapoi),
  `f16_small_share` („dO lângă subnormale”). Nota OS: `integration/cyber-universe/C-192_F7_pachet.md`.
- **Verdictul (sesiunea 448, MĂSURAT os-647, 10 dec; `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §31, T460):** proba lungă **PICĂ** —
  LL-1 0,014 % și LL-2 +0,06 % trec, LL-3 pică (mediana 1,0005, dar 61 de pași ieșiți din ±5 % > 20); proba de cauză: **AltGrup**
  la toți pașii 1–10 (nu atenția înapoi). **F7 rămâne oprit.** Observație (nu regulă): F7 schimbă și drumul înainte (pierderea
  pasului 1 deja alta, −3,8e-4), deci proba de cauză nu putea izola atenția înapoi. Orice continuare = plan nou, doar cu comandă.

## 5. Direcții închise — nu se reiau

| Ce | De ce (cifra de pe placă) |
|---|---|
| Atenția A2 (dP recalculat), B (dS niciodată în memorie) | os-576: A2 +1,14 ms; B = același schimb |
| F1 (S păstrat), D1 (dS direct în f16) | os-624: +1,65 ms / +0,55 ms |
| `--pas-q8-rw` (un warp pe rând) | os-593 / os-595: V4, V5 ratate în sens opus |
| `--pas-q8-lns` | os-588: nu |
| `--pas-q8-pp` (programul persistent `mm_s8`), `--mm-s8-d3` | os-590: −0,135 ms (prezis −0,4…−1,0) → doar opțiune |
| `--pas-q8-pmax2` | os-596: −0,66 ms, Q4 ratat → rămâne opțiune, nu implicit |
| `--pas-q8-rcm`, `--pas-q8-dy`, `--pas-q8-pf` | os-566 / os-567 / os-568: mai lente sau prea mici |
| Înregistratorul de pas (C-173 3a) | golul pe placă 1,44 µs < pragul de 2 µs |
| Capul înapoi cu sume f16 (`mm_tc_d3q`, C-180 pasul 1b) | 192 de registre → 2 blocuri pe SM → nu intră (regula scrisă înainte) |
| Rotunjirile activărilor înainte | ≤ 0,35 ms, nu se lipesc cu aceiași biți |

**Parcate [SG-8, SG-12]** (rămân în cod, nu se lucrează): C-180, „maximele” 2b, a doua coadă de comenzi, `-wsf` / `-wsu`,
`--proba-gol-lansari`, Adam bf16, reglorul automat, scrierile pe GA106 (laptop).

## 6. Documentele care contează (se citesc doar la nevoie)

- `docs/COADA.md` — coada unică.
- `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §27–§29 — F7: rândul de pe placă, norma pasului 4, regula LL.
- `integration/cyber-universe/` — notele pentru OS (ce e de legat, rândurile pentru placă).
- `docs/PROVENANCE.md` — sursele și licențele (clean-room); `docs/COMPATIBILITATE_FIRMWARE.md` — firmware-ul 570.144.
- `docs/TEST_MATRIX.md` — tabelul vechi al testelor; istoria sesiunilor: `docs/arhiva/2026-12-08/`.

## 7. Teste și CI

- Verificarea: `sh tools/check.sh` (fmt, clippy `-D warnings`, testele pe gazdă, build `x86_64-unknown-none`); în sesiune se
  rulează doar partea atinsă, suita întreagă o rulează CI-ul (stable + nightly).
- CI pe `g0-g2-fundatie`: **verde la `8cddaf3`** (stable + nightly, citit 20 dec 03:05).
- De știut: clippy 1.97 local găsește `needless_range_loop` în `tests/sim_c183_g2_patch_step.rs:342` și
  `tests/sim_c168_p3_treapta_pe_lansare.rs:12141` (rânduri vechi; CI-ul e verde).

## 8. Ultimele sesiuni (cele mai noi jos)

- **445–452** (8–13 dec): întregi în `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md` (curățenia C-192, F7 PICĂ, 0x20 / C-197,
  verdictele 3A bis, P6-442, treapta 4).
- **453–458** (13–14 dec): întregi în `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md` (treapta 4 P1 DA; C-198 1.4 `c198_lot`, 2.4
  `c198_ecran`, 3.8 `c198_noapte`; copiile în hub; noaptea 13→14 `c197_lent`).

- **459–463** (14–15 dec): întregi în `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md` (scurgerea din profilul pasului, reparată; R-S1, R-S2 DA pe
  `cand-691c`; regula K1 `c201_k1`; cererile mari 457 → 53 pe pas; G1 NU pe `cand-708c`, `AdamW::scalars` reparat în `5cfb7fa`).

- **464** (16 dec 03:05–, nota centrului C-201 din 16 dec 00:55): CI pe `5cfb7fa` verde (stable + nightly); verificat în codul OS:
  `31cf17b` (`cand-708a`, lista C = 1.6) are rev-ul `5cfb7fa`, iar `9f9280c` (`cand-708d`, listele A / B) are `0fc1265` → G1 se
  citește doar pe 1.6. Niciun rezultat nou de pe placă; fără cod, fără regulă sau predicție schimbată. Pe placă, `5cfb7fa`: NOT TESTED.

- **465** (16 dec 12:06–, probele A+B și C din 16 dec, `docs/C-198_PROBA_16DEC_VERDICT.md`): verdicte pe rânduri MĂSURATE, reguli scrise
  înainte. **1.4: PASS** (R1 DA, ~906 MiB rămași; R2 DA, 200 / 200; R3 271 974 µs, în bandă). **2.4: FAIL pe E2** (E1 DA 1 002 ‰, E3 DA,
  E4 în bandă, dar 82 din 149 de cadre): scrierea pe ecran merge cu ~92 MB/s, cauza e ipoteză. **1.6: n-a făcut niciun pas** → BLOCKED la
  OS: rezerva timpurie de RAM contiguă (73 728 KiB) e sub cererea formei 6 × 4 (89 184 KiB); alocatorul e identic în cele două candidate.
  T476–T478 3/3 PASS (CALCUL pe rânduri MĂSURATE). Niciun cod de bibliotecă schimbat, nicio regulă schimbată. Nota OS
  `integration/cyber-universe/C-198_proba_16dec_ram_si_ecran.md`. Pe placă, `5cfb7fa`: NOT TESTED pe #513. Nimic nou pentru placă.

- **466** (16 dec 21:05–, rezultatul 1.6 pe `cand-708e`, nota centrului 20:25, `docs/C-201_1.6_CAND708E_VERDICT.md`): rularea K1 la 2 ore a
  ajuns la bugetul rețetei (**pasul 32 990**, în banda prezisă), apoi OS-ul s-a blocat înainte să scrie raportul. După regula scrisă
  înainte: **R-S3 DA** (281 W), **N1, N2, N3, R-S1, R-S2, G1 NEDECIS**; `gate_for_night` = NEDECIS. Heap-ul din citirile live (MĂSURAT): +575
  KiB în toată rularea → nu seamănă cu P6-444. Rândurile pentru G1 erau doar în memorie și s-au pierdut. Cod: `c201_taiat` (nou, doar adăugat);
  T479 4/4 PASS (CALCUL pe citiri MĂSURATE + rânduri SINTETICE marcate), T471, T476–T478 PASS; biblioteca 622 PASS; fmt; clippy `-D warnings`
  (lib + T479); build `x86_64-unknown-none` PASS. Nota OS `integration/cyber-universe/C-201_1.6_raport_pierdut.md`. Pe placă: codul de
  azi NOT TESTED (doar citește text). Nimic nou pentru placă.

- **467** (17 dec 00:05–, raportul 1.6 de pe stick + nota centrului 16 dec 23:59, `docs/C-201_1.6_RAPORTUL_DE_PE_STICK.md`): predicțiile din
  466 pe rândurile `pe parcurs` (MĂSURAT): `rs1_progress` **DA** (331 → 332 MiB); viteza 891 ‰, împlinită, dar prima fereastră e mai lentă din alt
  motiv → cinstit 999 ‰ (a doua → ultima). Verdictul K1 **neschimbat** (R-S3 DA, restul NEDECIS; 1.7 NEDECIS). `gpu-jurnal-549` gol (DEDUS din
  codul OS): memoria s-a eliberat, iar scrierea jurnalului pe stick nu s-a încheiat → P6-507 trebuie pe discul propriu. T480 3/3, T479 4/4 PASS
  (CALCUL pe rânduri MĂSURATE); fmt; clippy `-D warnings` (T480). Niciun cod de bibliotecă schimbat. Nota OS
  `integration/cyber-universe/C-201_jurnalul_gol.md`. Pe placă: nimic nou.

- **468** (17 dec 09:05–, probele F și 2.4 din 17 dec, `docs/C-201_PROBE_17DEC_VERDICT.md`): verdicte pe rânduri MĂSURATE, reguli scrise înainte.
  **G1: PASS** (3 219 → 3 222 µs = 100,1 %; `5cfb7fa` confirmat pe placă). **2.4: PASS** (E1 1 002 ‰, E2 144 din 144 de cadre, E3 DA).
  **Blocajul 1.6, cauza foarte probabilă (DEDUS din cifre MĂSURATE):** jurnalul plăcii are 361 764 431 de octeți; la 6 × 4 un pas are 142 de
  rânduri, peste limita noastră de 64 (`GEN_MAX_PENDING`), deci fiecare pas ajungea pe disc (~11 KB), iar copia pe stick nu încape în cele 300 s ale
  ceasului de siguranță. Predicția din 467 (jurnal ≤ 1,1 MB): greșită. **Reparat la noi:** `kronos_fast::step_routine`, `step_rows` (doar adăugate; la
  1 micro-lot = `gen_routine`). T481–T484 4/4 PASS (CALCUL), T471, T474, T476–T480, T205 și `gpu-core` PASS; biblioteca 622 PASS; fmt; clippy `-D warnings`
  (lib + testul nou); build `x86_64-unknown-none` PASS. Pe placă: `step_routine` NOT TESTED. Nota OS `integration/cyber-universe/C-201_jurnalul_de_361_MB.md`.
  Nimic nou pentru placă.

- **469** (17 dec 12:05–, nr. 8 din coadă + proba D pe `cand-739c`, `docs/C-198_1.9_BUCATI_PRIN_RAM.md`): **1.9, partea noastră: gata în SIMULARE.**
  `Plan::with_batch_slots_patches` și `batch_ram::via_ram_patches` (doar adăugate; `via_ram` împărțit intern, aceiași octeți). T485a–e 5/5 și
  T485f (lanțul OS pe 8 biți) PASS, bit cu bit; T209, T425, T426, T204, T202, T424, T241 PASS; biblioteca 622 PASS; fmt; clippy `-D warnings` pe
  partea atinsă (în afară de `needless_range_loop` vechi, linia 12141 din testul mare, vezi §7); build `x86_64-unknown-none` PASS. Pe placă:
  NOT TESTED. **Jurnalul: PASS pe placă** (MĂSURAT: 777 707 octeți la 400 de pași 6 × 4, regula ≤ 2 000 000, înainte 5 036 161). Observație
  pentru OS: la D antrenarea a pornit de la pasul 1, nu de la 400 (semnătura a refuzat punctul altui rând). Nota OS
  `integration/cyber-universe/C-198_1.9_bucati_prin_ram.md`. Nimic nou pentru placă.

- **470** (18 dec 00:05–, raportul 1.7, `docs/C-201_1.7_VERDICT.md`): verdict pe rânduri MĂSURATE, regula din 15 dec. **N1, N2, N3, R-S1, R-S3: PASS**
  (67 °C; 0 valori greșite; 66 480 / 66 480 la bugetul rețetei; heap +1 MiB; ~281 W după 2 h) → prima noapte din cele 7 ale lui 3.8. **R-S2: NEDECIS**:
  rândurile `procesorul in pasul` de după pasul 22 100 sunt tăiate din raport. Găsit la noi: citirea lua sferturile din rândurile rămase și spunea
  DA → reparat (`c197_scurgere::rows_cut`, `parse_run_steps`, doar adăugate; `judge` spune acum NEDECIS). Informativ: ultima fereastră 998 ‰ din a doua.
  Predicția mea „jurnalul ≤ 2 MB la orice număr de pași”: greșită (5 006 480 octeți; crește cu timpul, ~0,75 MB pe oră). T486 4/4 PASS (CALCUL);
  T467, T468, T470–T472, T474, T476–T484 PASS; biblioteca 622 PASS; fmt; clippy `-D warnings` (lib + T486); build `x86_64-unknown-none` PASS.
  Nota OS `integration/cyber-universe/C-201_1.7_randurile_taiate.md`. Nimic nou pentru placă.

- **471** (18 dec 03:05–, rândurile lipsă ale lui 1.7, `docs/C-201_1.7_VERDICT.md` §6): CI pe `ecb84f8` verde. **R-S2: PASS** (MĂSURAT: 273 580 → 273 102 µs
  = 998 ‰, pragul 1 100), D1–D3 fără obiect; cu cele din sesiunea 470, **toate răspunsurile nopții 1.7 sunt DA**. Predicțiile scrise înainte: împlinite.
  Cod: `c201_k1::with_rows_file` (doar adăugat): pune rândurile din fișierul mic la loc în raport, refuză altă rulare. T487 4/4 PASS (CALCUL pe rânduri
  MĂSURATE), T486 și testele `calc_c197*`, `calc_c198*`, `calc_c201*` PASS; biblioteca 622 PASS; fmt; clippy `-D warnings` (lib + T487); build
  `x86_64-unknown-none` PASS. Nimic nou pentru placă.

- **472** (19 dec 00:06–, noaptea 2 din 7, `docs/C-198_3.8_NOPTILE.md`): CI pe `1260b76` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (68 °C; 66 474 / 66 474 la buget; heap +1 MiB; 273 736 → 273 095 µs = 997 ‰; 282 W după 2 h) → **2 din 7, amândouă bune**.
  Fișierul mic de rânduri scris de OS (P6-534) merge: predicția de 95 % împlinită, predarea închisă. `e475dbb` pe placă: PASS pe drumul obișnuit (1.9, loturile pe
  bucăți: NOT TESTED pe placă). Predicțiile pentru nopțile 3–7 scrise. Cod: doar T488 (4/4 PASS, CALCUL) și rândurile ei; nicio schimbare în bibliotecă; T467, T471,
  T486, T487 PASS; fmt; clippy `-D warnings` (T488). Suita întreagă: CI-ul. Nimic nou pentru placă.

- **473** (19 dec 06:05–, noaptea 3 din 7, `docs/C-198_3.8_NOPTILE.md` §4): CI pe `1796529` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (66 °C; 66 544 / 66 544 la buget; heap +1 MiB; 273 429 → 273 023 µs = 998 ‰; 279 W după 2 h) → **3 din 7, toate bune**.
  Predicțiile scrise în sesiunea 472: toate opt împlinite. Cod: doar T489 (4/4 PASS, CALCUL) și rândurile ei; nicio schimbare în bibliotecă; testele `calc_c197*`,
  `calc_c198*`, `calc_c201*` PASS; fmt; clippy `-D warnings` (T489). Suita întreagă: CI-ul. Nimic nou pentru placă.

- **474** (19 dec 12:05–, noaptea 4 din 7, `docs/C-198_3.8_NOPTILE.md` §5): CI pe `06b1f1c` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (68 °C; 66 472 / 66 472 la buget; heap +1 MiB; 273 372 → 273 560 µs = 1 000 ‰; 280 W după 2 h) → **4 din 7, toate bune**.
  Prima noapte cu lista combinată (examenul, apoi antrenarea). Predicțiile din sesiunea 472: toate opt împlinite. Cod: doar T490 (4/4 PASS, CALCUL) și rândurile ei;
  nicio schimbare în bibliotecă; testele `calc_c197*`, `calc_c198*`, `calc_c201*` PASS; fmt; clippy `-D warnings` (T490). Suita întreagă: CI-ul. Nimic nou pentru placă.

- **475** (19 dec 21:05–, noaptea 5 din 7, `docs/C-198_3.8_NOPTILE.md` §6–§7): CI pe `58ff1f0` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (67 °C; 66 458 / 66 458 la buget; heap +1 MiB; 273 630 → 273 108 µs = 998 ‰; 282 W după 2 h) → **5 din 7, toate bune**.
  Predicțiile din sesiunea 472: toate opt împlinite. Predicțiile pentru nopțile 6–7 pe `cand-766a` (același rev `e475dbb`) scrise; noaptea 6 rula deja. Cod: doar T491
  (4/4 PASS, CALCUL) și rândurile ei; nicio schimbare în bibliotecă; testele `calc_c197*`, `calc_c198*`, `calc_c201*` PASS; fmt; clippy `-D warnings` (T491). Suita
  întreagă: CI-ul. Nimic nou pentru placă.

- **476** (20 dec 03:05–, noaptea 6 din 7, `docs/C-198_3.8_NOPTILE.md` §8): CI pe `8cddaf3` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (67 °C; 66 444 / 66 444 la buget; heap +1 MiB; 273 574 → 273 554 µs = 999 ‰; 280 W după 2 h) → **6 din 7, toate bune**.
  Predicțiile: toate opt împlinite. Raportul listei din coadă e tăiat la 400 KiB; finalul e în raportul propriu al probei (nota OS
  `integration/cyber-universe/C-198_raportul_cozii_taiat.md`). Cod: doar T492 (5/5 PASS, CALCUL) și rândurile ei. Nimic nou pentru placă.

## 9. Următorul pas

Verdictul pe noaptea 7 (Q-4 din coada hub-ului, `cand-766a`; pornită 20 dec 01:54): rândurile `pe parcurs` din `ciclu-….txt`, finalul din `ciclu-auto-….txt`,
fișierul mic; puterea de pe ramura `os/live`, la 2 h de la pornirea antrenării; `c201_k1::with_rows_file` + `judge`. Nimic liber în coadă: nr. 4 și nr. 8
așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 noaptea 7. F7: Adrian / centrul.
