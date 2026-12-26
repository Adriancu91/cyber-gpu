Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 24 dec (sesiunile 478–497): `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 25 dec (sesiunile 498–509): `docs/arhiva/2026-12-25/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026); adus la zi 26 dec 2026 (sesiunea 522). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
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
- CI pe `g0-g2-fundatie`: **verde la `151bad4`** (C-209, stable + nightly, citit 23 dec 09:12); pe `1599999` (C-210 M-1) pornit 23 dec, vezi §8 la 482.
- De știut: clippy 1.97 local găsește `needless_range_loop` în `tests/sim_c183_g2_patch_step.rs:342` și
  `tests/sim_c168_p3_treapta_pe_lansare.rs:12141` (rânduri vechi; CI-ul e verde).

## 8. Ultimele sesiuni (cele mai noi jos)

- **445–452** (8–13 dec): întregi în `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md` (curățenia C-192, F7 PICĂ, 0x20 / C-197,
  verdictele 3A bis, P6-442, treapta 4).
- **453–458** (13–14 dec): întregi în `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md` (treapta 4 P1 DA; C-198 1.4 `c198_lot`, 2.4
  `c198_ecran`, 3.8 `c198_noapte`; copiile în hub; noaptea 13→14 `c197_lent`).

- **459–463** (14–15 dec): întregi în `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md` (scurgerea din profilul pasului, reparată; R-S1, R-S2 DA pe
  `cand-691c`; regula K1 `c201_k1`; cererile mari 457 → 53 pe pas; G1 NU pe `cand-708c`, `AdamW::scalars` reparat în `5cfb7fa`).

- **464–469** (16–17 dec): întregi în `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md` (1.4 PASS; 2.4 PASS la proba repetată; G1 PASS;
  blocajul 1.6 = jurnalul de 361 MB, reparat cu `kronos_fast::step_routine`, PASS pe placă; `c201_taiat`; 1.9 pe bucăți prin RAM: gata în
  SIMULARE, NOT TESTED pe placă).

- **470–477** (18–20 dec): întregi în `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md` (noaptea 1.7: toate DA; nopțile 3.8: **7 din 7 bune**, N1–N3,
  R-S1–R-S3 PASS pe rânduri MĂSURATE; `c201_k1::with_rows_file`, `c197_scurgere::rows_cut`; N4 NOT TESTED, niciun E10).

- **478–483** (22–23 dec): întregi în `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md` (C-205 p. 2 mărimile și zonele comune; C-206 p. 5 `card_view`;
  C-209 `model_mare`; C-210 M-1 p. 1 starea în RAM, G-1; drumul de mărire T500). Tot acolo, întregi, și sesiunile 484–497.

- **484–490** (23–24 dec; întregi în `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`): K1 / K4 (T501), K2 / K5 / K3 (T502), VITEZA nr. 4 `weights_once` (T503),
  M-1 / M-2 `admit`, `gate`, P comun (T504), G-1a TRECE (Kronos), VITEZA nr. 5 pașii (1)–(3) (T505–T507). Toate SIMULARE / CALCUL, oprite implicit.
- **491–497** (24 dec; întregi în `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`): K1 pe placă R-K1a DA / R-K1b NEDECIS (T508); VITEZA nr. 5 (4a) + (4b) fără `acc`
  −325,96 MiB, la bit (T509, T510, SIMULARE); CI roșu clippy 1.100 reparat (493); 16 × 768 6 × 4 (T511); M-1 oprit de ceas + rândurile de listă (496, 497, doar documente).

- **498–503** (24 dec; întregi în `docs/arhiva/2026-12-25/IMPLEMENTATION_STATUS.md`): NaN-ul A2 (`locate`, CEREREA (a) / (b), `probe_scale`), M-1 MĂSURATĂ
  (M-1a DA, M-1c NEDECIS), ECONOMIA MOTORULUI (T515, R-3 ~390 MiB), V4 + zonele comune pe `cand-834b` (1 117 MiB), R-3 partea sigură (T517, −228,0005 MiB).
- **504** (25 dec 08:10–, nota centrului 07:51 la C-210: verdictul probei (a) `--nefinit-unde`; `docs/C-210_NAN_VERDICT_A.md`, predicțiile în `935645f` înaintea codului): „mai jos” **DA** (straturile 1 și 0, `in_proj_bias`), capul **NU**, un singur micro-lot **NEDECIS** (unul din 0…2). Bănuiala centrului (suma pe coloane) **NU** (CITIT: `Colsum` e f32; CALCUL: ar trebui > 1,1e35). Probabil dS f16 într-un cap al stratului 1 (128 = q + k), stratul 0 prin K3.
  Nou, oprit implicit, doar adăugat: `nefinit::qkv_columns` (capul și partea q / k / v → dS sau dO) și `ScaleGuard::after_norm_redo` (P3: pasul refăcut de la micro-lotul 0 la S / 2). **T518 2 / 2 PASS (PROCESOR): Q1–Q4, R1–R4 DA**; T512 3 / 3; fmt, clippy `-D warnings`, no_std.
  Proba (b) `--scara-513 8192` rămâne următoarea (gata pe `3955688`). Nota OS: `integration/cyber-universe/C-210_nota0751/README.md`. NOT TESTED pe placă.
- **505** (25 dec 09:10–, PREDAREA e25-revizie-motor `R3-LEGAT-OS.md`, `docs/C-210_R3_ZONE_MOARTE.md` §6): CI nu e roșu (`43c9d92`, `c90ad41` în lucru). Doar adăugat:
  `with_dead_zones_out` cere și `loss_rows <= dtmp` (toată zona `dlogits` sub `dwide`) → refuz, nu mutare greșită; drumul nopții neschimbat (228,0005 MiB). **T517 2/2 PASS (PROCESOR)**, caz nou
  „dwide sub dlogits” DA (fără îndreptare pică — verificat); T504 7/7, T512 / T518 la fel; fmt, clippy `-D warnings`, no_std. §3 = verdictul 504; L-1 / L-2 = cod OS (observația în
  `integration/cyber-universe/C-210_R3_zone_moarte.md`); L-3 (R-3 pe bucăți) AȘTEAPTĂ nota centrului. NOT TESTED pe placă (nimic nou pentru placă). Proba (b): încă fără raport.
- **506** (25 dec 10:09–, nota centrului 10:05 la C-210: trei predări ale reviziilor; `docs/C-210_GARDA_REFACERE.md`, predicțiile în `101b718` înaintea codului): CI nu e roșu
  (`43c9d92`, `c90ad41` în lucru). Doar adăugat, oprit implicit, în `nefinit`: **GR-1** `InvScaleWord` + `check_scale_pair_read_back` (1/(S·n) rescris la fiecare S, confirmat din
  octeții citiți), **GR-2 / GR-6** `ScaleGuard::after_step` (norma pe S-ul pasului; pierdere nefinită = NaN), **GR-3** `meta` / `resumed` (`scara`, `garda_buni`, `garda_refaceri`),
  **GR-7 / 8** `guard_flags_ok`. **T519 G1–G6 PASS** (G1–G3 SIMULARE, G4–G6 PROCESOR; G2: fără rescriere 1 149 727 / 1 150 720 valori w greșite, în tăcere). G5 a picat la
  prima rulare din vina codului (refuz greșit la plafon) — cod îndreptat, regula neschimbată. T512 / T513 5/5, T518 2/2, `--lib nefinit`; fmt, clippy `-D warnings`, no_std.
  R25-1 / L-1 = cod OS. NOT TESTED pe placă (nimic nou pentru placă). Nota OS: `integration/cyber-universe/C-210_nota1005/README.md`.
- **507** (25 dec 12:08–, nota centrului 11:54 la C-210: proba M / Z / O / Z-R3 MĂSURATĂ pe `cand-834e`, `docs/C-210_R3_V4A_VERDICT.md`): CI nu e roșu (`43c9d92`, `c90ad41`, `a35449e` în lucru,
  ~4 h pe rulare). Verdicte pe regulile scrise înainte (citite în rapoarte: `compara_pas_lung` 200 / 200 IDENTICE, aceeași SHA-256 RP-1 la toate patru): **R-V4a DA**, R-V4b DA (−5,5 ms),
  **R3a-1 DA, R3a-2 DA (+228 MiB)**, R3a-3 DA (−0,03 %): **R-3 sigur TRECE, VITEZA nr. 4 TRECE**. Răspunsul nota 10:37 (CITIT, OS `738dd068`): pe noapte (faza a doua) `--zone-comune` nerefuzată (sigur), merge reluată (probabil);
  `--greutati-o-data` oprită la reluare (sigur, R25-1); R-3 refuzat de nume (sigur) → L-3 la noi. Doar documente. NOT TESTED pe placă (nimic nou).
- **508** (25 dec 14:10–, COADA nr. 35: NEFINIT-A §5.4 + R-8, doar socoteala; `docs/C-210_K3_CONTOR_R8_TRIUNGHI.md`, predicțiile în `417f2ed` înaintea testului): nimic nou din hub;
  CI nu e roșu (`a35449e` în lucru). **T520 2/2 PASS (CALCUL)**: K3C-1 DA (97 de lansări cu scări pe micro-lot), K3C-2 DA (737 280 de scări), **K3C-3 NU** (contorul costă +0,042 ms pe pas,
  nu < 0,01: scara o fac toate firele blocului — greșeala mea de socoteală); contorul pe scară vede doar ±inf, nu NaN izolat. R8-1…R8-4 DA: P 72 MiB pe strat; jumătatea de sus ținută,
  nescrisă (zero doar pe plăcile diagonalei); triunghiul pe plăci 256 × 576 −378 MiB la 12 straturi (~0 ms PRESUPUS), pe 4 coloane −428,6; forma fișei 256 × 513 nealiniată.
  Recomandat: triunghiul A înaintea „P comun” (nu se adună cu el; se adună cu `act` din `u`). Propuneri K3-N (contorul, 4 variante `-DK3CNT`) și K3-Z (scara NaN, după P3). Doar test + documente. NOT TESTED pe placă (nimic nou).
- **509** (25 dec 16:12–, PREDAREA e25-revizie-motor `GARDA-GR-CITIRE.md` GG-1…GG-5 + RP-7; `docs/C-210_GARDA_GG.md`, predicțiile în `8a1d617` înaintea codului): CI nu e roșu (`58ec899` în lucru). Doar adăugat, oprit implicit, în `nefinit`: `require_step_scales` (GG-1: listele, tăierea și cuvântul la S-ul pazei), `confirm_at` (GG-2: cuvântul lui `plan0`), `scale_key_without_guard` (GG-4), `guard_start` (GG-5: plafonul = S-ul lui `--scara-513`).
  **T521 4/4 PASS (PROCESOR)**, toate 7 predicțiile DA; T519 G4–G6, `--lib nefinit`; fmt, clippy `-D warnings`, no_std. GG-3, RP-7 = cod OS. Nota OS: `integration/cyber-universe/C-210_nota1005/GG.md`. NOT TESTED pe placă (nimic nou).
- **510** (25 dec 18:10–, COADA nr. 37 L-3; `docs/C-210_L3_R3_PE_BUCATI.md`, predicțiile în `daf97b6` înaintea testului): CI nu e roșu. Nimic schimbat în bibliotecă:
  `with_dead_zones_out` + `dead_zones::check` merg pe planul pe bucăți. **T522 3/3 PASS:** L3-1 **NU la literă** (−59 769 344, nu 59 768 832: golurile de 256 uitate; −57,0005 MiB la #513),
  L3-2 DA (w, g, m, v la aceleași adrese la trecere), L3-3 / L3-4 / L3-5 DA (SIMULARE: lanțul OS pe bucăți + zone comune + `weights_once`, n = 4, 3 pași, la bit; `check` DA, fereastra fără pagini),
  L3-6 DA. fmt, clippy `-D warnings` pe `nvidia-ga104`; no_std neverificat aici (ținta lipsește în container; biblioteca neatinsă). Nota OS: `integration/cyber-universe/C-210_L3_R3_pe_bucati.md`. NOT TESTED pe placă.
  **Proba (b) `--scara-513 8192` (`cand-834f`, MĂSURAT, citită în raport): TRECE — predicția DA** (65 %): 88.001…97.927 toate numere (și 90.290…90.400),
  `aceeasi S: DA`, 0 puncte scrise; informativul (media 88.001–90.289) NEDECIS. `docs/C-210_NAN_VERDICT_B.md`.
- **511** (25 dec 20:08–, COADA nr. 39 R-8 pasul 1; `docs/C-210_R8_TRIUNGHI.md`, predicțiile în `0424037` înaintea codului): CI nu e roșu (`9f871de` în lucru). Doar adăugat, oprit implicit:
  `-DFOLD` în `attn_fwd_tc.comp`, `attn_back_tile_tc16_v4.comp`, `attn_back_tile0_tc_v4.comp` → `attn_fwd_tc_pm_fold` (`62ba1a4c…`), `attn_back_tile_tc16_v4_pm_fold` (`b1bdb142…`), `attn_back_tile0_tc_v5_fold` (`4f5eb6b8…`);
  `gpu_compute::p_fold` (harta), `nvidia_ga104::attn_fold`, `gpu-sim` `attn_*_fold_on_cpu`. **T523 4/4 PASS (SIMULARE)** + 5 teste de bibliotecă: R8T-1 DA (programele de azi ies identice), R8T-2 DA, **R8T-3 NU** (înainte 128 de registre),
  R8T-4…R8T-8 DA (lanțul înainte → dS → dqkv la bit, și la #513 B 1 H 12; refuzurile nu scriu nimic; −31,5 MiB pe strat, −378 la 12). fmt, clippy `-D warnings`, no_std. Memoria se câștigă la pasul 2 (`Plan::with_folded_p` + legarea). NOT TESTED pe placă.
- **512** (25 dec): verdictul reluării P-1…P-3 DA (`docs/C-210_RELUARE_VERDICT.md`); R-8 pasul 1b: `attn_fwd_tc_fold`, `attn_back_tile_tc16_v4_fold` (noaptea are `-pmax`); T524 4/4 SIMULARE. **514** (COADA nr. 40, `docs/C-210_GARDA_PROBA_VERDICT.md`): proba pazei G1 DA, G2 NU (3 refaceri, 2.048), G3 DA, G4 NEDECIS (→ DA la 515); T526 3/3 PROCESOR.
- **513** (26 dec 00:07–, COADA nr. 39 R-8 pasul 2; predicțiile R8T-15…20 în `11f5e29` înaintea codului): CI nu e roșu (`ffbcffb` în lucru, ~4 h pe rulare). Adăugat, oprit implicit:
  `Plan::with_folded_p` (zonele `p` împăturite, arena mutată în jos; `resident()` o păstrează; merge cu R-3 în orice ordine) și `attn_fold::finish_folded` (în QMD-urile atenției doar adresa programului
  + 128 de registre la cel înainte; refuz dacă altă lansare / tabel numește P). **T525 6/6 PASS:** R8T-15 DA (−378,0000 MiB la #513), R8T-16 / 17 DA (CALCUL pe cele 487 QMD-uri ale nopții: 36 rescrise,
  nimic altceva), **R8T-18 DA (SIMULARE: pasul întreg, mini T 128, 5 pași la bit)**, R8T-19 DA (+ R-3: 606 MiB), R8T-20 DA (refuzurile, zona neschimbată). fmt, clippy `-D warnings`, no_std.
  PREDARE → OS: `integration/cyber-universe/C-210_R8_P_impaturit.md` (proba R8P-1…3 scrisă înainte). NOT TESTED pe placă.
- **515** (26 dec 06:08–, COADA nr. 41, nota 05:06; `docs/C-210_L3_VERDICT.md`): CI nu e roșu (`bfcf930` în lucru, ca de obicei ~3–4 h).
  **Probele L-3** (`cand-834i`, MĂSURAT de centru): **G4 DA** (sha256 `e01eb2b4…94fde9a` al punctului 88.000 la ambele citiri) → proba pazei: G1 DA, G2 NU, G3 DA, G4 DA.
  **Întrebarea centrului (CITIT pe `dec23d7`):** lipsa rândului `check … DA` din L3-B e firească — `check` rulează pe lista pasului 88.001 (R25-1) și ar fi oprit rândul
  cu `NU A RULAT`; rândul se scrie doar în rezumat, iar oprirea la NaN iese înainte (la fel lipsește `greutati o data`). Cifra VRAM pe faza a doua: neprobată.
  Nota OS `integration/cyber-universe/C-210_L3_check_la_NaN.md` (rândul scris după prima listă; predicția +228 ± 4 MiB). R3b: NEDECIS (altă formă). Doar documente, niciun cod.
- **516** (26 dec 08:08–, COADA nr. 42, nota 07:06; `docs/C-210_R8P_VERDICT.md`): CI nu e roșu (`bfcf930` în lucru). **Proba R8P** (`cand-834j`, MĂSURAT de centru, rapoartele citite de noi): **R8P-1 DA** (RP-1 `49ac83a9…` / `33b6bf2d…` la ambele, 13 rânduri de pas identice), **R8P-2 DA** (liber 2.024 → 2.402 = +378 MiB), **R8P-3 DA** (−0,10 %) → **TRECE**; cele 3 programe împăturite merg pe placă.
  CITIT `8e6c77a`: `finish_folded` înaintea tăieturii pazei (bine); rândul `p-impaturit` se scrie doar la capăt (ca la L-3) → nota OS `C-210_R8_rand_dupa_prima_lista.md`. Predicția R8N-1…4 scrisă. Doar documente.
- **517** (26 dec 10:06–, COADA nr. 43, notele C-210 09:15 / 09:25 / 09:31 / 09:44; `docs/C-210_NOAPTEA2_PREDICTII.md`, predicțiile în `b032239` înaintea testului): CI verde (`bfcf930`).
  **P624** (MĂSURAT de centru): P624-1 DA (la bit), P624-2 DA (+0,67 %; socoteala mea 0,1–1 ms a fost prea mică, costul e la gazdă). R8N-1…4 neschimbate (absolut: 2.630 ± 10 MiB).
  **T527 1/1 PASS (CALCUL):** 16 × 768 6 × 4 cu zone comune + R-3 (−228,0005) + R-8 (−504,0000) → ÎNCAPE, marja +1.015 MiB, liber socotit 1.271; I16-1…4 DA, I16-5…7 pentru placă.
  **Reparația țintită (CALCUL / PRESUPUS):** f32 la straturile 0–1: +0 MiB; A (tot f32) +1…+5 ms, altă matematică la fiecare pas; B (ocolire doar la depășire) +0,1…+0,8 ms, la bit fără depășire. Nimic nou pentru placă.
- **518** (26 dec 12:15): doar rânduiala rândurilor din `COMENZI.md` (hub). **519** (26 dec 14:08–, COADA nr. 44, nota C-210 13:48; `docs/C-210_P626_VERDICT.md`, predicțiile FS `10175bc` înainte): CI verde (`3bf1cf6`).
  **P626b** (MĂSURAT de centru): **R8N NEDECIS** (fără RP-1 și fără rândul de capăt; 2 rânduri de pas și NaN-ul la 90.290 identice cu L3-B), R8N-4 NU (+3,3 %). **De ce +3 %:** `placa` aceeași, costul e pe procesor:
  `finish_folded` pe fiecare din cele 4 liste ale pasului (~11 ms; pe forma de bază ascuns sub placă). **T528 2/2 PASS (CALCUL):** cercetarea zonelor P sortată + căutare binară, aceeași pază:
  **FS-1 DA** (2.000 / 2.000 la fel ca vechea), **FS-2 DA** (2,38 → 0,28 ms pe listă, cloud); FS-3 NOT TESTED (placa). Interfața neschimbată; T525 trec; fmt, clippy `-D warnings`, no_std. Nota OS `C-210_R8_cercetarea_rapida.md`.
- **520** (16:08, nr. 45): predicția N2-1…N2-6 înaintea raportului (`docs/C-210_NOAPTEA2_REFACERI_PREDICTII.md`). **521** (26 dec 18:08–, COADA nr. 46, nota C-210 17:10; `docs/C-210_NOAPTEA2_VERDICT.md`, predicțiile T529 în `d4e5eef` înaintea testului): CI nu e roșu (`cb9f0e6` în lucru; `3bf1cf6` verde).
  **Noaptea 2** (`cand-857a`, MĂSURAT de centru): **N2-1 DA** (`compara_pas_lung` 92 / 92 identice 88.100–97.200), **N2-2 DA** (3 refaceri la 90.290, 2.048 bun), **N2-3 DA**, **N2-4 DA** (0 după 97.297),
  **N2-5 DA** (oprită la buget, 117.064), N2-6 NEDECIS; R8N-3 DA, pasul 272 ms = A2 (cei +3 % ai P626b erau ai probei cu `--nefinit-unde`); FS-3 NEDECIS (OS pe `b6f38fa`).
  Vârful 90.290: 16–32 nescalat (4×–8× peste f16 la 16.384), izolat (1 pas din ~111.000 la plafon). **T529 4/4 PASS (CALCUL):** M = k · G (G = 2.000 → 6.000; G ≤ 968 ca M ≤ N / 10);
  propus G = 250 (M 750), oprit implicit, biblioteca neschimbată (`ScaleGuard::new` primește G); reluarea cu alt G doar din punct la plafon (GR-3). Nota OS `integration/cyber-universe/C-210_garda_urcarea.md`. NOT TESTED pe placă (nimic nou).
- **522** (26 dec 22:10–, COADA nr. 47, nota C-210 20:52 = „da”-ul lui Adrian pentru G = 250, oprit implicit; OS a legat `--garda-creste N` în P6-633 `71eb14a`): predicția și regula probei scurte pe placă **GC-1…GC-5** scrise ÎNAINTEA cifrei (`docs/C-210_GARDA_CRESTE_PROBA.md`, `1178405`): o singură listă ca `cand-834i` + `--garda-creste 250`, din 88.000, nimic scris; (i) = 88.001–90.539 la bit cu proba pazei (25 / 25), (ii) = urcări după 90.539 / 90.789 / 91.039, toate numere; trece doar cu GC-1…3 DA. **T530 4/4 PASS (CALCUL):** W5–W8 DA. Biblioteca neschimbată. NOT TESTED pe placă. CI: `2ed1c25` „stable” agățat (în lucru de la 16:35 UTC, nu e roșu; nightly verde).
## 9. Următorul pas

**Urcarea pazei:** G = 250 are „da” (20:52); proba scurtă GC-1…GC-5 (centrul, după I16) → verdictul nostru; G-ul nopții îl fixează Kronos în pre-înregistrare. **Noaptea 2:** verdict dat (521); proba de încăpere 16 × 768 (I16-5…7); FS-3 după ce OS-ul ia biblioteca `cb9f0e6` (`C-210_R8_cercetarea_rapida.md`). Reparația țintită (B) doar dacă paza lucrează des (pragul: Kronos).
**Paza:** A / B-ul lui Kronos (S239 / S248). L-3: proba R3b. K3-N / K3-Z: așteaptă „da”. M-1 / M-2, VITEZA nr. 4 / 5, K2 / K5, drumul de mărire (DP), C-206 p. 5: legarea în OS, apoi probele scrise.
Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: Adrian / centrul.
