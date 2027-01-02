Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`; din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 24 dec (sesiunile 478–497): `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 25 dec (sesiunile 498–509): `docs/arhiva/2026-12-25/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 29 dec (sesiunile 491–544): `docs/arhiva/2026-12-29/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026); adus la zi 2 ian 2027 (sesiunea 577). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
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
- **540–546** (28–29 dec): „fără `acc`” lista + FA-1…5 (T541); R-4 `with_act_recompute` / `with_ln_recompute` (T542, T543, SIMULARE, oprite implicit); LN refăcut = LN-ul nopții (543, `compara_ln_fwd.py`); F7 pe noapte F7N (T544, `C-217_F7_RASPUNS.md`);
  zona de comenzi `StepCut` / `ZoneRun` (T545, `C-216_ZONA_COMENZI.md`); „fără `acc`” FA-1 NU → reluarea FA′ (T546). Detaliile: documentele numite și `git log`.
- **547–549** (29 dec): „fără `acc`” FA′ TRECE la 16 × 768; proba-24 oprită de `MMU_FAULT_QUEUED` + `RC_TRIGGERED` (T547); R-4: LP TRECE, R4P NU (−pmax, T548 / T548b); lansarea 2868 (T549 / T549b, `staging_len_max`). Detaliile: `docs/C-216_*.md` și `git log`.
- **550** (29 dec 22:08–, COADA nr. 74, nota centrului C-216 21:59: proba a doua R-4 pe `cand-908d`, MĂSURAT de centru, rapoartele citite de noi): CI nu e roșu (`76a804e` verde; `ab9273e`, `29fecfc` în lucru).
  Verdictul (regula 548 §4): **R4P′-1…4 DA → `--act-comun` TRECE; RL-1…4 DA → perechea `--act-comun --ln-comun` TRECE** (la bit, +557 / +827, `-pmax` 17 / 17). R68-1…3 ale reviziei motorului: DA (zona de 1 MiB vizibilă în `VRAM liber` 7.473; 200 / 200 pe ea).
  Predicțiile T550 înainte (`0c45f37`); **T550 (CALCUL) 3 / 4** (T550-1 NU: greșeală de adunare în predicția noastră). Tabelul formelor: 20 × 768 6 × 4 cu fără `acc` + act + ln **+1.265 INCAPE**, pas ~449 ms DEDUS. `docs/C-216_R4_A_DOUA_VERDICT.md`. Doar test + documente. NOT TESTED pe placă (nimic nou).
- **551** (30 dec 00:10–, predarea `e25-revizie-motor` P680 §2, cererea OS `e4c4413` = proba-24 a patra): CI nu e roșu (`0330b8e`, `29fecfc` în lucru, `ab9273e` verde). **R69-1 primit:** RP-4 ar fi ieșit NU la o probă reușită
  (`punct-proba.ck` e scris la capătul fazei) → precizat **înaintea probei**: RP-4a (`punct.ck`, copia, modelul, pachetul neatinse) + RP-4b informativ; regula PRE-1 + RP-1 neschimbată. **T551 PASS (CALCUL):** `staging_len_max` pe planul cu două locuri = 26 880 B,
  ca pe un loc (R69-3 închis). R69-2: predicția N-1 (70 %), proba doar la cerere. `docs/C-216_PROBA24_LANSAREA_2868.md` §6. Doar test + documente; fmt, clippy. NOT TESTED pe placă.
- **552** (30 dec 02:07–, COADA nr. 75, nota centrului C-216 01:43: proba-24 a patra pe `cand-908e`, MĂSURAT de centru, rapoartele citite de noi): CI nu e roșu (`29fecfc` verde; `0330b8e`, `9b57f13` în lucru).
  Verdictul (regula 549 §4 / 551 §6): **PRE-1…3, RP-1…4a DA → cauza lansării 2868 CONFIRMATĂ, P6-680 TRECE**; 24 × 768 rulează 4.000 / 4.000 pași (încăpere + mers). Micro-lotul 6 (pașii 1 și 4, 20 992 B) n-are vecin (ultimul e la 0).
  Predicțiile T552 înainte (`87a0506`); **T552 (CALCUL) 7 / 8** (T552-2 NU: distinctele primului lot al nopții 1.217…1.343, nu 1.400…): biblioteca reface la octet tranzitul MĂSURAT; **pragul nopții 16 × 768 = 1.473 distincte** (spațiul vechi 61 440) → P6-680 trebuie în candidatul de 5 ian; 24 × 768 3 × 8 cu fără `acc` + act + ln: liber **2.363 MiB**. `docs/C-216_PROBA24_A_PATRA_VERDICT.md`. Doar test + documente; fmt, clippy. NOT TESTED pe placă.
- **553** (30 dec 04:08–, COADA nr. 76, predarea `e25-revizie-motor` P680-RAPORT §2–§3: faza pe bucăți a nopții, R70-1 / R70-3): CI nu e roșu (`b8ea7c2`, `9b57f13` în lucru, stable `9b57f13` verde). **Greșeala noastră:** 552 socotise pragul nopții doar pe simboluri.
  Predicțiile T553 înainte (`e9a060e`); **T553 (CALCUL) 6 / 7**: calibrarea 8 / 8 cu simbolurile amestecate; pragul depinde doar de **câte** distincte (0 / 3.072 diferențe, ambele faze); **pe bucăți (t) 1.600 / (p) 1.601**, spațiul nou 53 248 B; pe simboluri (t) 1.473; T553-5 NU: (p) pe simboluri = 1.536 (doar blocul normei iese între 1.473 și 1.535).
  Criteriul strict = (t) (norma scrisă de placă cade pe primele simboluri ale vecinului). Predicția candidatului completată: **N-1b** (inf.) și **N-3b** (`spatiul fiecaruia 53248 B` pe bucăți, 90 %); trece cu N-2, N-3, N-3b DA. `docs/C-216_R70_BUCATI.md`. Doar test + documente. NOT TESTED pe placă.
- **554** (30 dec 06:07–, COADA nr. 77, nota centrului C-216 06:00: proba P6-680 pe forma nopții, `cand-908f`, MĂSURAT de centru, raportul citit de noi): CI nu e roșu (`b625b05`, `b8ea7c2` în lucru, `9b57f13` verde).
  Verdictul (regula 552 / 553): **N-2 DA** (sumele RP-1 identice cu martorul I16), **N-3 DA** (77 824 B, verificarea pe pas DA) → **P6-680 TRECE**; N-3b NECITIT (fără `--faza-bucati`), la noaptea de 5 ian. Liber 1.280 MiB, 348,1 ms.
  Predicțiile T554 înainte (`7a36d31`); **T554 (CALCUL) 5 / 5**: 73 728 B (rândul plăcii) față de 61 440 B (552) = aceeași formă, alte date: spațiul vechi era primul lot rotunjit la 4 KiB (sintetic ~2.800 distincte, real ~1.300); spațiul nou 77 824 B e al formei. `docs/C-216_P6-680_NOAPTE_VERDICT.md`. Doar test + documente. NOT TESTED pe placă.
- **555** (30 dec 10:08–, COADA nr. 78, predarea `e25-revizie-motor` P683-RAPORT §2: confirmarea independentă a lui T554, formula închisă a tranzitului): CI nu e roșu (`61b75ce`, `b625b05`, `b8ea7c2` verzi).
  Predicțiile T555 înainte (`7ba9f0f`); programul reviziei rulat aici pe raportul 0554: 48 / 48, 74.240, 3.009 / 1.473, 1.536, media 2.802,3 (T555-2 DA); **T555 (CALCUL) 3 / 3**: formula lor = biblioteca pentru **orice** d = 1…3.072 (3.072 / 3.072 la octet, T555-1 DA), pragurile 3.009 / 1.473 / 1.536 (T555-3 DA). Confirmarea primită. `docs/C-216_P683_CONFIRMARE.md`. Doar test + documente; fmt, clippy. NOT TESTED pe placă.
- **556** (30 dec, COADA nr. 79): regula și lista probei 20 × 768 la 6 × 4 (fără `acc` + R-4); T556 (CALCUL) 5 / 5: zona de 1 MiB necesară, poarta ~559 / ~1.243. `docs/C-216_PROBA20_REGULA.md`. NOT TESTED pe placă.
- **557** (30 dec 16:08–, COADA nr. 80, nota centrului C-216 15:28 + predarea `e25-revizie-motor` R73-2…4): CI nu e roșu (`f869f20` verde, `e1006ac` în lucru).
  **Regula probei candidatului `7cfb89d`** (C7-0…C7-7, scrisă înainte, `7b1ab51`): repetarea rândului martor I16 (`LISTA-NOAPTE-P6-680.txt`), TRECE cu sumele `b1e75b68…` / `e212f0c1…`, 200 / 200, 77.824 B, liber 1.280 ± 2, `punct.ck` neatins.
  **R73-2 / R73-3 primite (greșelile noastre):** lista 20 × 768 v2 (`--adunare-fara-acc` la capăt, `29342b8c…`); mărirea 12 → 16 → 20. **T557 (CALCUL / SIMULARE) 6 / 6.** `docs/C-216_CANDIDAT_7cfb89d_REGULA.md`. NOT TESTED pe placă.
- **558** (30 dec 18:08–, COADA nr. 81, rezultatul centrului 17:54: proba candidatului `7cfb89d` pe `cand-908g`, MĂSURAT de centru, ciclul 1744 citit de noi): CI nu e roșu (`e1006ac` verde, `c579fd3` în lucru).
  Verdictul (regula C7, `7b1ab51`): **C7-0…C7-5 DA → TRECE** — sumele RP-1 `b1e75b68…` / `e212f0c1…` ca martorul, 200 / 200, 77.824 B verificat pe pas, liber 1.280, `punct.ck` neatins (C7-4 / C7-5 pe citirea centrului; raportul brut nu e în hub); C7-6 347.994 µs, C7-7 max 72.448 B, rândurile pașilor 1–12 la octet ca 0554.
  **T558 (CALCUL) PASS.** `docs/C-216_CANDIDAT_7cfb89d_VERDICT.md`. Doar test + documente. Pentru placă nimic nou.
- **559** (30 dec 22:10–, COADA nr. 82, nota centrului C-216 20:31 (3) + lista OS `LISTA-PROBA-200-PACHET-NOU.txt`: candidatul nopții 1 devine `c00fdea`, proba lui pe pachetul nou): CI nu e roșu (`c579fd3` verde, `cd06ce0` în lucru).
  Pentru placă nimic nou (`drivers/` gol față de `b976dc1`, și pe `08988c7`); nou e drumul „16 straturi din rețetă” (P6-605 L5, fără `--mareste-16`), niciodată pe placă. **Regula PN-0…PN-8 scrisă înainte** (TRECE cu PN-0…PN-6 DA, dacă `verifica-pachet` = BUN; altfel NEDECIS).
  **T559 (CALCUL) 3 / 3:** forma din rețetă = forma mărită; poarta 5.985 → 5.253, total 6.182, marja 1.035; tranzitul 77.824 B. `docs/C-216_PROBA_PACHET_NOU_REGULA.md`. Doar test + documente. NOT TESTED pe placă.
- **560–561** (31 dec, COADA nr. 83–84): predicția e25 față de regula PN, nicio contrazicere; prima trecere a probei pe pachetul nou **NEDECIS** (PN-P neîndeplinit, PN-5 DA), T561 PASS, PN-0′ propus înaintea cifrelor. `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §6. Pe placă: NOT TESTED.
- **562** (31 dec 14:08–, COADA nr. 85, nota centrului C-216 13:44 (1): proba pe pachetul nou, a doua trecere, `cc24ac5` / `cand-908k`, ciclul 1334 citit de noi): CI nu e roșu (`ae47fab` verde).
  **Verdict după regula PN: TRECE** — PN-P, PN-5, PN-6 DA (rândurile centrului; raportul brut nu e în hub), PN-0′ DA (PN-0 literal NU: mouse / USB), PN-1…PN-4 DA citite de noi; PN-7 349,0 ms, tranzitul 1–12 la octet ca 1744; PN-8 sume noi.
  **Martorul pachetului nou:** RP-1 `77f87f4ffe48ba64` / `26fefcac764d1510`. **T562 (CALCUL) PASS.** `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §7. Doar test + documente. Pentru placă nimic nou.
- **563–566** (31 dec – 1 ian): N-3b / N-1b DA → P6-680 TRECE (T563); rezerva procesorului pe bucăți MĂSURATĂ, W 27,1 / 17,8 ms, regula V80P (T564); R81-1 / R81-2 DA, PW-1…3 scrise înainte (T565). `docs/V80-1_REZERVA_PROCESORULUI.md`, `docs/C-216_NOAPTEA1_N3B_VERDICT.md`. 566: rândul 7 al nopții 1, N-1 / N-3 DA → P6-680 toate DA (T566). `docs/C-216_NOAPTEA1_N1_VERDICT.md`.
- **567** (1 ian 2027 06:10–, COADA nr. 90, C-221 (A) + (D), nota centrului 05:47): CI nu e roșu (`c8c13a4` verde, `2005e99` în lucru). **Drumul RAM → placă, pe hârtie:** la 16 × 768 pe simboluri legătura ia cel mult 1,784 din 349,462 ms (0,51 %, MĂSURAT); loturile ~0,3 MB pe pas (~0,025 ms); câștigul de viteză pe legătură e **mic** azi.
  Punctul (~58 s, legătura ~0,11 s) = 4,2 % din timp pe simboluri, ~11 % pe bucăți: cel mai mare câștig (puncte mai rare / punctul prin RAM, cod OS). Mărime: m, v pe 16 biți pe placă +482 MiB; textul pe placă NU (920 MiB, câștig ~0). Predicțiile PR / PB / PM / PT scrise înainte. Îndreptare V80-1 §6 (126,4 M parametri). **T567 (CALCUL) 5 / 5 PASS.** `docs/C-221_DRUMUL_RAM_PLACA.md`. Pe placă: NOT TESTED (nimic nou).
- **568** (1 ian 2027 08:07–, COADA nr. 91, C-221 (D), nota centrului 08:03: studiul lui Adrian, material de citit): CI nu e roșu (`2005e99` verde, `a8ee9e6` în lucru). Răspunsul la §7: **v pe u8.8 cu zar**, nu bf16 (la cea mai apropiată treaptă bf16 înțepenește 128 / 128 valori); îndreptare: **m pe bf16, nu f16** (la 16 × 768 v ≤ 7,9e-9, m în subnormalele f16). B doar dacă starea rămâne în RAM. **P-1 gata la noi: `gpu_pci::payload`** (doar citire; predicția P1-a…c scrisă înainte). **T568 (CALCUL) 5 / 5 PASS, `gpu_pci::payload` (SIMULARE) 4 / 4 PASS; NOT TESTED pe placă.** `docs/C-221_STUDIUL_ADRIAN.md`.
- **569–570** (1 ian, COADA nr. 92–93, predările `e25-revizie-motor` `C221D-CITIRE.md` și `PB1-569.md`): copia punctului ~0,87 s MĂSURAT (nu 0,11 s), PR-2 neschimbată; **PB-1 în pereche** (PB-1a |d| ≤ 0,15 %, PB-1b mediana v_braț / v_f32 în [0,90; 1,10], PB-1c 0 NaN), T569 5 / 5. 570: SIM-PB1 refăcut (T570-3, SIMULARE, doar v: fără zar 1,34 / 1,93, cu zar 0,9995, predicția `deba049` DA); un rând terminat se rescrie și la capătul nopții rata e 0 → montajul nou (start din `punct.ck`, rată fixă 3e-4, cod OS la comanda PB); martorul pozitiv C; T570 3 / 3. `docs/C-221_CITIREA_REVIZIEI.md`, `docs/C-221_PB1_MARTOR_POZITIV.md`. Pe placă: NOT TESTED.
- **571–574** (1 ian 22:10 – 2 ian, COADA nr. 94–97, predările `e25-revizie-motor` `PB1-570-CITIRE.md` și `N2-RAND2-a51a464f.md` §5–§6): 571: R88-1 primit (îndreptare la 570 §3 c); **B′** luat (|d(B) − d(B′)| > 0,15 % → NEDECIS; B′ trece și PB-1b, PB-1c); încălzire 200 de pași + rândul pazei pe braț; regula în **`nvidia_ga104::pb1_verdict::judge`**, ~97 min pe placă, T571 3 / 3. **572: R89-2** refăcut din P-5 (3 din 9 brațe bune cu |d| > 0,15 %, 0,281 % între două bune pe sămânța 2, brațul stricat înăuntru; T572-2); predicția reviziei trecută lângă a noastră, a noastră neschimbată. **R89-3 luat prin adăugare:** M cu nefinite → NEDECIS (`Why::ControlNonFinite`, pasul 1b), înaintea oricărei cifre PB-1; pragurile neschimbate. **T572 (CALCUL) 2 / 2 PASS**, T571 3 / 3, `--lib` 635 / 635; fmt, clippy, no_std trec; suita întreagă: CI. `docs/C-221_PB1_570_CITIRE.md`, `docs/C-221_PB1_N2_RAND2.md`. **573** (2 ian 04:08, nr. 96, `PB1-572-S271.md` §3): **R90-1** C „vede” doar cu mediana citită, finită, în afara benzii (altfel `Why::ControlUnread`, NEDECIS, și când C a divergent); **R90-2** pierderea nefinită la B / B′ → NU (PB-1c), la M NEDECIS, la C necitită; **R90-3** B / B′ fără v citit → `Why::VUnread`, NEDECIS (nu „v a plecat”). Pragurile neschimbate; T573 (CALCUL) 4 / 4, T571 / T572 trec (T571-3 un rând îndreptat dinadins). `docs/C-221_PB1_572_S271.md`. **574** (2 ian 06:08, nr. 97, `S271-NOTE-573.md` §4, R91-1): B / B′ oprit de pază sau de un nefinit → **NU** (PB-1c), nu „incomplet”; ceasul / lista și M / C scurte → NEDECIS; motivul față de pași (`Why::StopUnclear`); rândul `pb1 brat …` citit câmp cu câmp (`FIELD_SOURCES`, `parse_report`, `judge_stops`); NaN-ul prins de pază doar în `refaceri` (exemplul reviziei → NEDECIS, o singură citire). Pragurile și predicțiile neschimbate; T574 (CALCUL) 4 / 4 PASS, T570–T573 trec. `docs/C-221_PB1_R91_1.md`. Pe placă: NOT TESTED (nimic nou). **575** (2 ian 08:08, nr. 98, nota centrului C-221 07:03 (1)): P-5 (laboratorul) citit — B (m bf16 + v u8.8 cu zar) nu strică pierderea pe modelul mic, m pe f16 0,17 % zero / bf16 0 (568 confirmat), zarul păstrat; pasul următor pe hârtie: P-6 (Kronos) → PB-1 la comanda rândului 3 → PB-2 (+482 MiB, CALCUL). Pragurile și predicțiile neschimbate. Doar document. `docs/C-221_P5_PASUL_URMATOR.md`. Pe placă: NOT TESTED (nimic nou). **576** (2 ian 10:06, nr. 99, `e25-revizie-motor` `R91-574.md` §2 R92-1, R92-3, §3): **R92-1 luat, înaintea cifrelor:** B / B′ oprit de pază sau de un nefinit → **NU** (PB-1c) imediat după pasul 0, dacă M a făcut 4.000 de pași curați (0 nefinite, pierderea finită > 0), înaintea lui C și a celuilalt braț B (E1 / E2 ieșeau NEDECIS); fără M curat ca în 574. `judge_stops` = regula nouă (aceeași semnătură), `judge_stops_574` păstrată (T574 pe ea); pe 864 de combinații singura schimbare e B stricat + M curat → NU. R92-3 textul `FIELD_SOURCES` îndreptat. Pragurile și predicțiile neschimbate. **T576 (CALCUL) 4 / 4 PASS**, T570–T574 trec; fmt, clippy `-D warnings`, no_std trec; suita întreagă: CI. `docs/C-221_PB1_R92_1.md`. Pe placă: NOT TESTED (nimic nou). **577** (2 ian 12:08, nr. 100, `e25-revizie-motor` `R92-576.md` §2 R93-1, §1, §3): **R93-1 luat, înaintea cifrelor:** B / B′ `gata` la 4.000 cu PB-1c picat (nefinit numărat sau pierderea nefinită) → **NU** lângă un M curat, înaintea lui C și a celuilalt braț B (F5 / F5b / F6 / F6b ieșeau NEDECIS); fără M curat sau fără motivul de oprire (`judge`) nimic schimbat. `judge_stops` = regula nouă (aceeași semnătură), `judge_stops_576` nou și păstrat (T576 pe el); pe 1.370.520 de combinații singura schimbare e R93-1, doar NEDECIS → NU, TRECE la fel. Pragurile și predicțiile neschimbate. **T577 (CALCUL) 4 / 4 PASS**, T570–T576 trec; fmt, clippy, no_std: `tools/check.sh`. `docs/C-221_PB1_R93_1.md`. Pe placă: NOT TESTED (nimic nou).
## 9. Următorul pas

**Planul 5 ianuarie (527):** A1 închis (528, TRECE); L-1 închis (Kronos: V = 16.384 / 512, nimic la bibliotecă); A3 TRECE (530); poarta pe faze: OS-ul a luat R45-1 (`bdca408`), verificat (531, T536); **PF-4 TRECE (539, `cand-857q`: trecerea bucăți → simboluri văzută pe placă)**; **A4 TRECE (533: PF-1R, PF-2 DA, A3-5 DA MĂSURAT)**; PF-4 la proba trecerii (535: comutator doar de probă, PT-1…PT-5) sau la prima noapte; P-A pasul 1 doar dacă PF-4 NU; ordinea A2 → A3 → A4 / A6; nimic în afara listei până pe 5 ian.
**Urcarea pazei:** G = 250 are „da” (20:52); proba GC TRECE (528, 5 / 5 DA, CGQ-2′ DA) — fixarea lui G în pre-înregistrare e a lui Kronos / Adrian; cheia G (`C-210_garda_cheia_g.md`): legarea în OS, apoi CGQ-1, CGQ-2′ (la proba GC), CGQ-3 (erata 526); o noapte cu G = 250 din greutățile 117.064 = pachet nou Kronos + `punct-nou` (alegerea Kronos / Adrian); G-ul nopții îl fixează Kronos în pre-înregistrare. **Noaptea 2:** verdict dat (521); proba de încăpere 16 × 768 PASS pe placă (524: 1.280 MiB liberi, 349,5 ms) → cifra pentru brațul B (Kronos / Adrian); FS-3 după ce OS-ul ia biblioteca `cb9f0e6` (`C-210_R8_cercetarea_rapida.md`). Reparația țintită (B) doar dacă paza lucrează des (pragul: Kronos).
**ZERO-ACC:** proba TRECE (532, ZQ-1…3 DA); implicitul e hotărârea OS / centrului. **Paza:** A / B-ul lui Kronos (S239 / S248). L-3: proba R3b. K3-N / K3-Z: așteaptă „da”. M-1 / M-2, VITEZA nr. 4 / 5, K2 / K5, drumul de mărire (DP), C-206 p. 5: legarea în OS, apoi probele scrise.
**Nr. 63 și nr. 66 închise (R-4: `act` + `h1` / `h2`, 594 MiB la #513 lot 6, SIMULARE; LN-ul refăcut = LN-ul nopții pe listări, CALCUL); legarea și proba: OS + centrul. R-4 pe bucăți doar la o comandă.** Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: regula F7N scrisă (544); proba: OS (rândul F7 pe forma nopții, punctul) + centrul, după 5 ian.
**Proba pe pachetul nou (559): regula PN; prima trecere (561) NEDECISĂ, a doua (562) TRECE cu PN-0′ — `cc24ac5` bun de noaptea 1 pe pachetul nou din partea noastră; martorul RP-1 `77f87f4f…` / `26fefcac…`. N-3b / N-1b DA în noaptea 1 (563), N-1 / N-3 DA în rândul 7 (566): P6-680 TRECE, nimic deschis.**
**„Fără `acc`” (547): TRECE la 16 × 768**; noaptea doar cu hotărârea lui Adrian (~3 ian), doar pe faza pe simboluri.
**R-4 (550):** `--ln-comun`, `--act-comun` și perechea TREC la 16 × 768 (proba a doua, `cand-908d`). 20 × 768 6 × 4: +560 (fără `acc` + LN), **+1.265** cu `act` (pas ~449 ms DEDUS). Proba 20 × 768 (556; îndreptată la 557: lista v2, mărirea 12 → 16 → 20): regula P20 și lista scrise; OS: `--mareste-20` cu zona de 1 MiB, după candidatul de 5 ian; noaptea: Adrian (~3 ian).
