Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`; din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 24 dec (sesiunile 478–497): `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 25 dec (sesiunile 498–509): `docs/arhiva/2026-12-25/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 29 dec (sesiunile 491–544): `docs/arhiva/2026-12-29/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026); adus la zi 30 dec 2026 (sesiunea 552). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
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
| FlashAttention F7 (`--pas-atentie-fa`) | `attn_fwd_fa`, `attn_dsum`, `attn_back_kv_fa`, dQ, `Plan::with_flash` | rulează pe placă (os-630, os-647: 63,9 ms/pas), **oprit**: pachetul F7 PICĂ (§4); C-217 D: pe noapte refuzat de R-8 / R-3, câștig −9,8 % CALCUL, regula F7N (`docs/C-217_F7_RASPUNS.md`) |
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
- **504–509** (25 dec; întregi în `docs/arhiva/2026-12-25/IMPLEMENTATION_STATUS.md`): verdictul (a), `qkv_columns`, `after_norm_redo`; R-3 L-1 / L-2;
  paza GR-1…GR-8 (T519) și GG-1…GG-5 (T521); R-3 + V4 TREC pe `cand-834e`; K3 contorul / R-8 socoteala (T520). Toate SIMULARE / CALCUL, oprite implicit.
- **510–514** (25–26 dec; întregi în `docs/arhiva/2026-12-29/IMPLEMENTATION_STATUS.md`): L-3 (R-3 pe bucăți, T522); proba (b) `--scara-513 8192` TRECE;
  R-8 pașii 1, 1b, 2 (`attn_*_fold`, `Plan::with_folded_p`, T523–T525, −378 MiB la #513, SIMULARE); reluarea P-1…P-3 DA; proba pazei G1–G4 (T526). Oprite implicit.
- **515–524** (26–27 dec; întregi în `docs/arhiva/2026-12-29/IMPLEMENTATION_STATUS.md`): L-3 G4 DA; R8P TRECE; P624, T527 (16 × 768 6 × 4 cu toate economiile ÎNCAPE);
  P626b / FS (T528); noaptea 2 N2-1…N2-5 DA (T529, G = 250 propus); GC, cheia G (T530–T531); I16-5…7 DA pe `cand-857e`. Toate SIMULARE / CALCUL sau verdicte pe cifre MĂSURATE.
- **525–526** (27 dec): ZERO-ACC în SIMULARE (T532 16/16, nota OS `C-210_zero_acc.md`); ERATĂ la cheia G (CGQ-2 → CGQ-2′, `docs/C-210_CHEIA_G_ERATA.md`). NOT TESTED pe placă atunci.
- **527** (27 dec 12:10–, COADA nr. 52, nota centrului C-210 11:07, `centru/PLAN-5-IANUARIE.md` partea A): CI verde (`c849731`). Răspunsul Cyber-GPU (`docs/C-210_PLAN_5_IANUARIE.md`): partea noastră din A1–A8, **ce lipsește**: L-1 tokenizerul — biblioteca primește doar V 16 384 / ctx 512 / E 768 / 12 capete (`model_mare::check_shape`, `xent_r` ≤ 16 384), alt V = muncă nouă; L-2 faza pe bucăți la 16 × 768 nemăsurată (R3b, FS-3 în A3); L-3 paza în primii pași ai unei linii noi; L-4 ZERO-ACC doar cu `--zone-comune` sau lungimea = `ctx`; L-5 notele pe placă? Ordinea: A1 verdict → L-1 → A2 → A3 → A4 / A6. Deoparte până după 5 ian: K3, K3-N, M-1 / M-2, V5, C-206 p. 5, C-209, DP (dacă 16 din prima). Fără cod, NOT TESTED pe placă.
- **528** (27 dec 14:08–, COADA nr. 53, nota centrului C-210 12:55, proba GC pe `cand-857g`, MĂSURAT de centru, raportul citit de noi): CI verde (`c849731`). **Verdictul GC (regula scrisă înainte, `1178405`): GC-1 DA** (`compara_pas_lung` rulat și de noi: 25 / 25 identice 88.100–90.500; aceleași 3 încercări la 90.290, același loc `straturi.1.atentie.in_proj_bias`), **GC-2 DA** (urcări după 90.539 / 90.789 / 91.039, cuvântul de 7 ori, `aceeasi S: DA`), **GC-3 DA** (97.119 / 97.119 numere, 0 puncte scrise, `e01eb2b4…`), GC-4 DA (nicio depășire nouă, 6.080 buni), GC-5 DA (66 / 66 diferite, abaterea max 0,0125; media +0,0012) → **PASS pe placă (TRECE)**; **CGQ-2′ DA** (`punct lipsa, rand 250: DA`). **T533 1/1 PASS (CALCUL):** `ScaleGuard` neschimbat dă la caracter cele 7 rânduri ale pazei de pe placă; M = 750. Reper ZQ-3: `cuvinte VRAM negolite: 98032138` pe `cand-857g`. Biblioteca neschimbată; fmt, clippy `-D warnings`, no_std. `docs/C-210_GC_VERDICT.md`.
- **529–531** (27 dec): predicția A3 (`146a9b6`, T534); **verdictul A3 TRECE** (530, `docs/C-210_A3_VERDICT.md`; A3-5 DEDUS, confirmat de A4 la 533), P-A + `model_mare::worst_fit` (T535);
  predarea OS `bdca408` (R45-1) verificată (531, T536 CALCUL, `docs/C-210_R45-1_VERIFICARE.md`), predicția A4 PF-1R / PF-2 / PF-4 scrisă înainte (`2bdb316`).
- **532–534** (28 dec): ZERO-ACC TRECE (`docs/C-210_ZERO_ACC_VERDICT.md`); A4 TRECE (`docs/C-210_A4_VERDICT.md`); placa următoare: GA102, ~1–1,5 săpt. + ~5 probe, DEDUS (`docs/C-210_PLACA_NOUA.md`).
- **535** (28 dec 15:03–, COADA nr. 60, nota centrului C-210 / C-205 14:58): CI `2bdb316` verde; nicio cifră nouă de pe placă (verdicte rămase: 0). PF-4 într-o probă: (a) / (c) NU, (b) comutator doar de probă DA, cu condiții;
  predicția PT-1…PT-5 + regula înainte (`docs/C-210_PF4_PROBA_TRECERII.md`); **T537 1/1 PASS (CALCUL):** T51-1 2.713 / 5.986 MiB, simboluri 6.182 INCAPE +1.035, liber după arenă 1.291 (I16 1.280), S = 600 s → pasul ~5.169. NOT TESTED pe placă.
- **536** (C-215 C): **T538 PASS (CALCUL)**, MC-1…MC-5 5 / 5, `docs/C-215_MAI_MARE.md`. **537** (C-216 E a + c + d): **T539 PASS 11 / 11** (fără `acc` −434 / −542 / −650 MiB; 24 × 768 la 3 × 8 +833), `docs/C-216_E_ECONOMII_24.md`.
- **538** (28 dec, COADA nr. 63 pasul 1, R-4): 4 / 4 CALCUL — `gelu_tr` mod 0 = coada GELU a `geluf_pm` / `geluf` (64 / 64, `compara_gelu_q8.py`), `act` citit doar de `proj+rez` / `proj-dW` (T540). `docs/C-216_R4_REFAC.md`.
- **539** (28 dec, COADA nr. 64): proba PF-4 pe `cand-857q` (MĂSURAT): **PT-1…PT-4 DA → PF-4 TRECE** (trecerea după 5.175, simboluri INCAPE marja 1.035, 8.000 / 8.000 numere). `docs/C-210_PF4_VERDICT.md`.
- **540** (28 dec 19:40–, COADA nr. 65, pornirea centrului 19:17): „fără `acc`” pe placă la 16 × 768 — lista (martorul I16 + V16), condițiile C-1…C-5, predicția FA-1…FA-5 înainte (`32c16aa`);
  **T541 PASS (CALCUL)**: +434,1 MiB, 194 de semne, poarta 6.182 → 5.748 (+1.469). `docs/C-216_E_FARA_ACC_PROBA.md`. NOT TESTED pe placă (opțiunea nu e încă legată în OS).
- **541** (28 dec 20:08–, COADA nr. 63 pasul 2, C-216 (E) b R-4): CI nu e roșu. Predicțiile R4-4…R4-8 înainte (`1761ff3`); codul `891ce57`: `Plan::with_act_recompute()` (oprit implicit, doar adăugat). **T542 5 / 5 PASS**
  (CALCUL: #513 lot 6 −415.238.912 B, 412 → 423 lansări, lanțul nopții 487 → 498 QMD-uri, R-3 compus; SIMULARE: 3 straturi, 5 pași la bit, fără refacere gradientul diferă). `docs/C-216_R4_REFAC.md` §3–§4. NOT TESTED pe placă.
- **542** (28 dec 22:08–, COADA nr. 63 pasul 3, C-216 (E) b R-4): CI nu e roșu (`891ce57` … în lucru). Predicțiile R4-9…R4-14 înainte (`f7dd433`); `Plan::with_ln_recompute()` (oprit implicit, doar adăugat): `h1` / `h2` comune, `refacere:ln2` / `refacere:ln1` = `ln_fwd`. **T543 6 / 6 PASS**
  (CALCUL: #513 lot 6 −207.623.680 B, cu `act` −622.862.592 B; 412 → 434 / 445 lansări; 487 → 509 / 520 QMD-uri; `h` citit înapoi prin `dyx` / `pmax`, în ordine; SIMULARE: 3 straturi, 5 pași la bit, singur și cu `act`; fără refacere diferă exact W `qkv` / `fc` 0–1). Regula LP-1…LP-4. R60-1 (heap-ul la 24 × 768) notat în `C-216_E_ECONOMII_24.md` §7. fmt, clippy, no_std. NOT TESTED pe placă.
- **543** (29 dec 00:10–, COADA nr. 66, verdictul e25-revizie-motor P662 §4): CI nu e roșu. Predicțiile LN-1…LN-4 înainte (`883ad67`); unealta nouă `tools/nak/compara_ln_fwd.py` (rulează listările NAK pe un bloc întreg, numere întregi exacte, virgula mobilă ca arbori). **3 / 3 DA (CALCUL):** `ln_fwd` (refacerea) = `ln_fwd_q8` (lanțul nopții) pe toate cuvintele `y` / `mean` / `rstd`, c = 768 / 1.024 / 512 / 100; martorii (a)(b)(c) prinși; LN-4 inf.: și `ln_fwd_q8_w`. Refacerea LN e la bit și pe lanțul nopții. Fără cod Rust. `docs/C-216_R4_REFAC.md` §8–§9. NOT TESTED pe placă.
- **544** (29 dec 04:10–, C-217 (D), COADA nr. 67): CI nu e roșu. Predicțiile F7C-1…F7C-5 înainte (`ccb73eb`); **T544 5 / 5 DA (CALCUL)**: F7 refuzat pe planul nopții (R-8), R-3 pierdut tăcut dacă e pus înainte, primit după; arena F7 −417,6 MiB față de noapte (−645,6 cu R-3); lista adunată pe 4: 544 lansări. Câștigul la 16 × 768: **−9,8 % (banda −7,4 … −9,8 %, CALCUL pe os-630 + PF-4)** ≥ 5 % → regula nouă F7N-1…F7N-6 scrisă înainte (`docs/C-217_F7_RASPUNS.md` §4). NOT TESTED pe placă.
- **545** (29 dec 06:08–, COADA nr. 68, nota centrului C-216 04:11: proba-24 pe `cand-886b`, 0 pași — „comenzile unui pas nu incap in zona de comenzi (P6-307)”): CI nu e roșu (`91fe4a7` în lucru, `842fcc5` verde).
  Predicțiile ZC-1…ZC-7 înainte (`3330f81`). Adăugat: `gsp::work_queue::{StepCut, part_bytes, ZoneRun, simulate_guard_steps}` (pasul tăiat ca în OS, trecut prin `place` al cercului).
  **T545 (CALCUL):** ZC-1 DA (367.376 / 124.080 / 123.888 / 94.528 la octet), ZC-2 DA, ZC-3 DA (128 KiB, PF-4: 0 amânate, ca pe placă), ZC-4 DA (1 MiB, orice tăietură), ZC-5 NU inf. (minimul cercului 360 KiB; doar refuzul OS pe `need` oprește), ZC-6 DA (≤ 31 intrări din 1.023).
  **ZC-7 DA (SIMULARE):** `VramWindow` nu mai scrie 0x1700 peste o citire 0xffffffff (pe placă: `0xffffffff <- 0xfc013388`), `LOST_READ_NOTE`. De ce n-a prins-o simularea: în SIMULARE OS-ul face pasul pe modelul mic. Propus: 1 MiB + rândul în poarta formei; ZR-1…ZR-4 pentru proba reluată. `docs/C-216_ZONA_COMENZI.md`. NOT TESTED pe placă.
- **546** (29 dec 10:10–, COADA nr. 69, nota centrului C-216 09:32: proba „fără `acc`” pe `cand-886c`, MĂSURAT): CI nu e roșu (`e9c4ba4` în lucru, `91fe4a7` verde). Verdictul după regula 540:
  **FA-1 NU** (la bit doar pașii 1–2; ratele după ceasul de perete diferă de la pasul 2 — lista noastră din 540 n-avea `--rata-pe-pas`), **FA-2 DA** (+434 MiB), FA-3 DA, FA-4 DA → **NU TRECE** (opțiunea nu intră în noapte).
  Regula reluării FA′-0…FA′-5 înainte (`099f1de`), pe lista centrului cu `--rata-pe-pas`. **T546 1 / 1 PASS (CALCUL):** ratele 25 dec reproduse exact (FA′-0), 9 / 9 rânduri cu pierderea împotriva ratei. Biblioteca neschimbată. `docs/C-216_FARA_ACC_VERDICT.md`.
- **547** (29 dec 14:08–, COADA nr. 70 + 71, notele centrului C-216 12:10 și 13:15): CI verde (`cda72cc`). **Nr. 70:** „fără `acc`” reluată (MĂSURAT): FA′-0…FA′-4 **DA** → **TRECE la 16 × 768** (12 / 12 rânduri identice, +434 MiB); ce deschide, CALCUL: 20 × 768 6 × 4 doar +218 LA LIMITĂ (cu R-4 +1.298).
  **Nr. 71:** proba-24 reluată oprită la partea 12 a pasului 11 — jurnalele au **`MMU_FAULT_QUEUED` + `RC_TRIGGERED`** la ambele rânduri (defect MMU, canal resetat). Predicțiile P11 / RC înainte (`ccbedb8`). Adăugat: `work_queue::{trace_guard_steps, PartPlace}`,
  `nocat::RcTriggered` + `journal_skipped` cu Xid-ul și adresa defectului. **T547 (CALCUL) P11-1…P11-4 DA** (15 pași, toate tăieturile: aceleași locuri de la pasul 2, cel mult 367.376 o. din 1 MiB) — nu e zona de comenzi; **P11-5 DA (SIMULARE)**.
  Lib 635 / 635, T545 + T547, fmt, clippy `-D warnings`, no_std. Nota OS `integration/cyber-universe/C-216_proba24_pasul11.md`. NOT TESTED pe placă.
- **548** (29 dec 18:08–, COADA nr. 72, nota centrului C-216 18:00: proba R-4 pe `cand-886f`, MĂSURAT de centru, rapoartele citite de noi): CI verde (`76a804e`).
  Verdictul (regula §5 / §7 scrisă înainte): **LP TRECE** (`--ln-comun`: la bit, +270); **R4P NU TRECE** (`--act-comun`: la bit, dar +557 față de +540 ± 2).
  Cei 17 MiB = zona `-pmax`: 32 → 17 producători (cu `act` comun maximele lui X făcute de `fc+gelu` nu mai sunt bune la întoarcere; biblioteca, corect, le lasă pe `q8_wmax`).
  Predicțiile V-1…V-5 înainte (`ab392a7`); **T548 (CALCUL): V-1, V-2, V-4, V-5 DA, V-3 NU** (n-am numărat 15 tabele de 128 B: 17.696.512 B, nu 17.694.720). **T548b:** tabelul
  „fără `acc`” + R-4 la 16 / 20 / 24 × 768 6 × 4 cu costurile MĂSURATE (act 0,225 ms, LN 0,165 ms pe strat și lanț): 20 × 768 +560 (fără `acc` + LN) / +1.265 (+ act), pas ~451 ms DEDUS.
  Regula probei noi R4P′ / RL scrisă înainte (`docs/C-216_R4_VERDICT.md` §4). Doar test + documente; fmt, clippy `-D warnings` pe testul nou. NOT TESTED pe placă (nimic nou pentru ea).
- **549** (29 dec 20:08–, COADA nr. 73, nota centrului C-216 18:30: proba-24 a treia pe `cand-908c`, MĂSURAT de centru): CI `76a804e` verde, `ab9273e` în lucru.
  **T549 (CALCUL):** pasul probei refăcut cu biblioteca, în ordinea OS-ului — 955 QMD pe lanț, 7661 / **7633 = MĂSURAT**; lansarea 2868 = micro-lotul 3, al 5-lea QMD =
  `inainte:incorporari` pe `emb_fwd_k`, după cele 4 copii ale lotului; adresa (indice pe 32 de biți extins cu semn, din SASS) cere un „simbol” ≥ 2 796 202. **T549b:** tranzitul
  primului lot 20 480 B (MĂSURAT) = `a_stage`, rezervă 0; un micro-lot 0…5 cu ≥ 769 distincte își scrie pierderile peste ferestrele următorului (cauza propusă, PRESUPUS până la PRE-1).
  Adăugat: `grad_accum::{SharedStepLayout, StepSpot}`, `batch_ram::staging_len_max` (26 880 → 28 672 B). Regula PRE-1…3 / RP-1…4 înainte. fmt, clippy `-D warnings`, no_std. NOT TESTED pe placă.
- **550** (29 dec 22:08–, COADA nr. 74, nota centrului C-216 21:59: proba a doua R-4 pe `cand-908d`, MĂSURAT de centru, rapoartele citite de noi): CI nu e roșu (`76a804e` verde; `ab9273e`, `29fecfc` în lucru).
  Verdictul (regula 548 §4): **R4P′-1…4 DA → `--act-comun` TRECE; RL-1…4 DA → perechea `--act-comun --ln-comun` TRECE** (la bit, +557 / +827, `-pmax` 17 / 17). R68-1…3 ale reviziei motorului: DA (zona de 1 MiB vizibilă în `VRAM liber` 7.473; 200 / 200 pe ea).
  Predicțiile T550 înainte (`0c45f37`); **T550 (CALCUL) 3 / 4** (T550-1 NU: greșeală de adunare în predicția noastră). Tabelul formelor: 20 × 768 6 × 4 cu fără `acc` + act + ln **+1.265 INCAPE**, pas ~449 ms DEDUS. `docs/C-216_R4_A_DOUA_VERDICT.md`. Doar test + documente. NOT TESTED pe placă (nimic nou).
- **551** (30 dec 00:10–, predarea `e25-revizie-motor` P680 §2, cererea OS `e4c4413` = proba-24 a patra): CI nu e roșu (`0330b8e`, `29fecfc` în lucru, `ab9273e` verde). **R69-1 primit:** RP-4 ar fi ieșit NU la o probă reușită
  (`punct-proba.ck` e scris la capătul fazei) → precizat **înaintea probei**: RP-4a (`punct.ck`, copia, modelul, pachetul neatinse) + RP-4b informativ; regula PRE-1 + RP-1 neschimbată. **T551 PASS (CALCUL):** `staging_len_max` pe planul cu două locuri = 26 880 B,
  ca pe un loc (R69-3 închis). R69-2: predicția N-1 (70 %), proba doar la cerere. `docs/C-216_PROBA24_LANSAREA_2868.md` §6. Doar test + documente; fmt, clippy. NOT TESTED pe placă.
- **552** (30 dec 02:07–, COADA nr. 75, nota centrului C-216 01:43: proba-24 a patra pe `cand-908e`, MĂSURAT de centru, rapoartele citite de noi): CI nu e roșu (`29fecfc` verde; `0330b8e`, `9b57f13` în lucru).
  Verdictul (regula 549 §4 / 551 §6): **PRE-1…3, RP-1…4a DA → cauza lansării 2868 CONFIRMATĂ, P6-680 TRECE**; 24 × 768 rulează 4.000 / 4.000 pași (încăpere + mers). Micro-lotul 6 (pașii 1 și 4, 20 992 B) n-are vecin (ultimul e la 0).
  Predicțiile T552 înainte (`87a0506`); **T552 (CALCUL) 7 / 8** (T552-2 NU: distinctele primului lot al nopții 1.217…1.343, nu 1.400…): biblioteca reface la octet tranzitul MĂSURAT; **pragul nopții 16 × 768 = 1.473 distincte** (spațiul vechi 61 440) → P6-680 trebuie în candidatul de 5 ian; 24 × 768 3 × 8 cu fără `acc` + act + ln: liber **2.363 MiB**. `docs/C-216_PROBA24_A_PATRA_VERDICT.md`. Doar test + documente; fmt, clippy. NOT TESTED pe placă.
## 9. Următorul pas

**Planul 5 ianuarie (527):** A1 închis (528, TRECE); L-1 închis (Kronos: V = 16.384 / 512, nimic la bibliotecă); A3 TRECE (530); poarta pe faze: OS-ul a luat R45-1 (`bdca408`), verificat (531, T536); **PF-4 TRECE (539, `cand-857q`: trecerea bucăți → simboluri văzută pe placă)**; **A4 TRECE (533: PF-1R, PF-2 DA, A3-5 DA MĂSURAT)**; PF-4 la proba trecerii (535: comutator doar de probă, PT-1…PT-5) sau la prima noapte; P-A pasul 1 doar dacă PF-4 NU; ordinea A2 → A3 → A4 / A6; nimic în afara listei până pe 5 ian.
**Urcarea pazei:** G = 250 are „da” (20:52); proba GC TRECE (528, 5 / 5 DA, CGQ-2′ DA) — fixarea lui G în pre-înregistrare e a lui Kronos / Adrian; cheia G (`C-210_garda_cheia_g.md`): legarea în OS, apoi CGQ-1, CGQ-2′ (la proba GC), CGQ-3 (erata 526); o noapte cu G = 250 din greutățile 117.064 = pachet nou Kronos + `punct-nou` (alegerea Kronos / Adrian); G-ul nopții îl fixează Kronos în pre-înregistrare. **Noaptea 2:** verdict dat (521); proba de încăpere 16 × 768 PASS pe placă (524: 1.280 MiB liberi, 349,5 ms) → cifra pentru brațul B (Kronos / Adrian); FS-3 după ce OS-ul ia biblioteca `cb9f0e6` (`C-210_R8_cercetarea_rapida.md`). Reparația țintită (B) doar dacă paza lucrează des (pragul: Kronos).
**ZERO-ACC:** proba TRECE (532, ZQ-1…3 DA); implicitul e hotărârea OS / centrului. **Paza:** A / B-ul lui Kronos (S239 / S248). L-3: proba R3b. K3-N / K3-Z: așteaptă „da”. M-1 / M-2, VITEZA nr. 4 / 5, K2 / K5, drumul de mărire (DP), C-206 p. 5: legarea în OS, apoi probele scrise.
**Nr. 63 și nr. 66 închise (R-4: `act` + `h1` / `h2`, 594 MiB la #513 lot 6, SIMULARE; LN-ul refăcut = LN-ul nopții pe listări, CALCUL); legarea și proba: OS + centrul. R-4 pe bucăți doar la o comandă.** Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: regula F7N scrisă (544); proba: OS (rândul F7 pe forma nopții, punctul) + centrul, după 5 ian.
**Proba-24 (552): TRECE** — cauza confirmată (PRE-1 + RP-1 DA), P6-680 în OS; 24 × 768 merge pe placă (237,7 / 566,9 ms pe faze, liber 1.079 MiB la 3 × 8). Noaptea 16 × 768: P6-680 în candidatul de 5 ian (pragul 1.473 distincte, T552); N-1 se judecă pe rândul „tranzitul pe procesor” al primei rulări. Antrenarea peste 16 straturi: „da”-ul lui Adrian.
**„Fără `acc`” (547): TRECE la 16 × 768**; noaptea doar cu hotărârea lui Adrian (~3 ian), doar pe faza pe simboluri.
**R-4 (550):** `--ln-comun`, `--act-comun` și perechea TREC la 16 × 768 (proba a doua, `cand-908d`). 20 × 768 6 × 4: +560 (fără `acc` + LN), **+1.265** cu `act` (pas ~449 ms DEDUS). Proba de încăpere la 20 × 768 doar la o comandă; noaptea: Adrian (~3 ian).
