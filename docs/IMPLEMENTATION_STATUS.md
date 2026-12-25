Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 24 dec (sesiunile 478–497): `docs/arhiva/2026-12-24/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026); adus la zi 25 dec 2026 (sesiunea 504). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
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
- **491** (24 dec 01:09–, verdict pe placă, COADA nr. 19, `docs/C-210_K1_VERDICT_M-A.md`): CI pe `253b531` … `5717db2` în lucru (nu roșu). Raportul noii nopți M-A,
  faza întâi (`cand-801k` = OS `36dee32`, `f4cc9ec`; MĂSURAT): **R-K1a DA** (tăierea la 1,000 pe media celor 4 micro-loturi, `check_clip: DA`, jurnalul x1000 = 1000);
  **R-K1b NEDECIS** (K-C1 a pornit din alt `start_f32.kgr`, `c014…` ≠ `cf92…`: nu e „aceeași rulare fără reparație”). Citirea: `k1_verdict` (doar adăugare), **T508 3/3 PASS**.
  fmt; clippy `-D warnings` pe fișierele atinse; no_std. Nimic nou pentru placă.
- **492** (24 dec 02:10–, COADA nr. 21b pasul (4a), `docs/C-210_V5_ADUNAREA_IN_COADA.md` §4, predicțiile în `4c637b9` înaintea codului): CI pe `e163d45` … `4d5e237`
  în lucru (nu roșu). **Aleasă varianta A** (biți neschimbați, 1 program nou): `g` devine locul sumei, `tab` (48 MiB) doar pentru tabelul de simboluri → −325,96 MiB față
  de `acc`. Biblioteca (doar adăugări): `grad_accum::{NoGRole, no_g_role, NoGMap, no_g_map, NoG}`. **T509 4/4 PASS** (V5-17…V5-20 DA, CALCUL): pe #513 lot 6, 151 de
  lansări numesc `g`, toate cu rol, acoperire 100 %; listele 1 … n−1: 3 lansări schimbate + `vadd` pe tabel + 146 de semne pentru `finish`. fmt; clippy `-D warnings`;
  no_std; lib 624; T501 (K1), T495, T503, T505–T508 PASS. Planul NU e întreg până la (4b): nu se leagă, nimic nou pentru placă. NOT TESTED pe placă.
- **493** (24 dec 03:05–, **CI roșu pe `a94799b`**, reparat): Rust stable a trecut la 1.100, iar clippy are o regulă nouă (`chunks_exact_to_as_chunks`) care
  refuza `chunks_exact(8)` din `grad_accum::named` (singurul loc din spațiul de lucru). Înlocuit cu `as_chunks::<8>()` — aceleași cuvinte de 64 de biți, același rest
  ignorat, nicio schimbare de interfață. Cu clippy 1.100 local: `-D warnings` curat pe tot spațiul de lucru; fmt; no_std; lib 624 + T509 4/4 PASS (singurii care trec prin `named`); din suita întreagă, primele 177 de fișiere de test (1 513 teste) PASS, restul îl rulează CI-ul. NOT TESTED pe placă (nimic nou pentru placă).
- **494** (24 dec 04:10–, COADA nr. 21b pasul (4b), `docs/C-210_V5_ADUNAREA_IN_COADA.md` §5, predicțiile în `2edbf4c` înaintea codului): CI pe `896d974` în lucru
  (nu roșu). Biblioteca (doar adăugări): `q8_train::{NoGPrograms, NoGAdd, finish_no_g, check_no_g}` (ultimul pas al lanțului pentru lista 1 … n−1: 48 dW → `rs_res`
  cu `res = C`, `colsum_tab` → `colsum_tab_add` pe un tabel „adună”; paza semnelor), `gpu_sim::CommandProcessor::replace_program`. **T510 2/2 PASS** (V5-21…V5-25 DA):
  pasul întreg n = 4, 3 pași, 12 loturi, `cap + -wqa -cst -pmax` **la bit** cu azi (SIMULARE); #513: 49 de QMD schimbate, nimic altceva, 146 de semne (CALCUL); fără (4b)
  suma se șterge. clippy 1.100 `-D warnings`; fmt; no_std; lib 624; T505–T509 PASS. **Planul fără `acc` întreg în SIMULARE**; predat la OS
  (`integration/cyber-universe/C-210_V5_fara_acc.md`). Nou pentru placă (la probă): `colsum_tab_add` (`8620f24a…`). NOT TESTED pe placă.
- **495** (24 dec 08:15–, nota centrului 07:44 la C-210 (a)–(c), `docs/C-210_B16_6x4.md`, predicțiile în `e99f9b9` înaintea testului): CI pe `e90974f` în lucru (stable verde, nightly în lucru;
  nu roșu). **T511 1/1 PASS (CALCUL, B16-1…B16-7 DA):** 16 × 768 la 6 × 4, starea pe placă, la 7 372 MiB liberi: ca azi −1 193 (NU ÎNCAPE), zonele comune +201 (LA LIMITĂ),
  + P comun +1 281, + fără `acc` +635, 3 × 8 comune +2 322 (ÎNCAPE). Pe `cand-801m`: NU (L2 + fără zone comune). Doar un test nou; fmt; clippy `-D warnings`. NOT TESTED pe placă.
- **496** (24 dec 12:08–, nota centrului 11:42 la C-210: M-1 pe `cand-801n` OPRIT DE CEAS, `docs/C-210_M1_CEAS.md`): CI verde pe `ec9ead9`. Doar documente (BLOCKED de nimic, NOT TESTED pe placă):
  la ~42 min proba încă trimitea lucru (MĂSURAT, agentul); fără `pe parcurs` și fără rutina jurnalului (DEDUS, cod OS `1017dd3`) → ~30–55 min (CALCUL) > ceas 60; propunerea OS + R-C1 / R-C2; brațul B: 3 × 8 + zone comune.
- **497** (24 dec 13:07–, nota centrului 12:57 la C-210, `docs/C-210_M1_RANDURI_LISTA.md`): CI verde pe `ec9ead9`. Doar documente (NOT TESTED pe placă): rândurile de listă
  pentru reluare — drumul A `cand-801n`: M-1 `ceas 120`, M-2 `ceas 120` doar după verdictul M-1 (aceeași lipsă de `pe parcurs`, CITIT `p_only_probe`), V4 `ceas 30`; drumul B `ceas 45`; R-C3 (M-2 ≤ 65 min, 70 %).

- **498** (24 dec 16:10–, nota centrului 15:49 la C-210: A2 oprită la pasul 90.290 cu norma NaN, `docs/C-210_NAN_A2.md`): CI verde pe `ec9ead9`. Biblioteca (doar adăugări,
  oprit implicit): `nefinit::{locate, backward_order, place, Located, Micro}` (unde apare primul nefinit în `g` / `acc`, în ordinea drumului înapoi) și
  `nefinit::{opt_split, ScaleGuard, Verdict}` (pas sărit fără program nou: lista tăiată înaintea lui `opt_step`; S / 2, creștere × 2 după 2.000, plafon = S de azi).
  **T512 2/2 PASS (SIMULARE, N1–N5 DA):** lista tăiată = cea de azi la bit (3 pași × 4); nefinitul PLANTAT (modelul plăcii refuză f16 nefinite) e găsit (tensorul,
  micro-lotul), pasul sărit nu atinge w, m, v, pasul următor = pasul 1 al unei rulări noi la S / 2, la bit; lib `nefinit` 4/4; fmt; clippy pe partea atinsă; no_std.
  Patch OS (NETESTAT în QEMU, `cargo check` trece): `budget_513_line` / `phase_513_line` cu pașii rulați; coada repornită prin rândul centrului `coada: REPORNITA dupa Q-<nr>`.
  NOT TESTED pe placă. Matematica gărzii după o depășire = Kronos (regula A / B).
- **499** (24 dec 18:08–19:05, nota centrului 18:01 la C-210, `docs/C-210_NOTA1801_CERERE.md`): CERERE DE PROBĂ pentru NaN-ul lui A2 — rândurile (a) `--nefinit-unde`
  (= CERERE be9219b a OS-ului, legată la 18:16: fără punct, fără pas trimis înainte — CITIT, bun) și (b) `--nefinit-unde --scara-513 8192` (nimic scris), predicțiile și regulile scrise înainte.
  Nou în bibliotecă (oprit implicit): `nefinit::probe_scale`, `check_scale_pair` / `ScalePair` (PAZA-NAN §1b: pragul tăierii și 1/(S·n) din aceeași S).
  **T513 SIMULARE:** S1 DA, S2 DA, S3 DA (norma la S / 2: 1,04e-5), **S4 NU** (‖Δw‖ / ‖w‖ 1,48e-4 > 1e-5 la bias-uri: P5 nu dă aceiași biți);
  T512 3/3 la fel; lib `nefinit` 5/5; lib `nvidia-ga104` 629/629; fmt; clippy pe partea atinsă; no_std. Propunerea OS (doar `--scara-513 <S>` după `--nefinit-unde`):
  `integration/cyber-universe/C-210_nota1801/` (NETESTAT în QEMU).
  NOT TESTED pe placă.
- **500** (24 dec 21:07–, nota centrului 20:53 la C-210: M-1 MĂSURATĂ pe `cand-834a`, `docs/C-210_M1_VERDICT.md`): CI nu e roșu (`1951888` în lucru). Citirea mecanică
  (doar adăugări): `model_mare::{judge_state_ram_probe, StateRamRun, StateRamProbe, speed_ratio_on, M1A_TOL…}`, **T514 3/3 PASS** (CALCUL pe cifre MĂSURATE): **M-1a DA**
  (4,639295 în toate formele), **M-1c NEDECIS** (175 / 200, liberul formei lipsește), M-1b pe pasul probei DA literal (99 %), **pe pasul rapid V 81,6 % DA / MV 68,8 % NU** (CALCUL);
  R4 DA la MiB, R5 DA (+61,5 / +124,0 ms în benzi), R-C2 NU. Pasul de 7,2 s: proba folosește `pack_mixed` (`mm_tc` vechi, 1,03 TFLOP/s) → 7,20 TFLOP / 1,03 = 6,99 s (în 3 %).
  fmt; clippy `-D warnings` pe `nvidia-ga104`; no_std. DP (17:59) NU A RULAT (pachetul cu faza pe bucăți): predicțiile DP neschimbate. NOT TESTED pe placă (nimic nou).
- **501** (24 dec 21:35–, notele centrului 21:18 / 21:27 la C-210, ECONOMIA MOTORULUI, `docs/C-210_ECONOMIA_MOTORULUI.md`, predicțiile în `c7c4f7a` înaintea testului):
  **T515 2/2 PASS (CALCUL):** lista nopții (487 de comenzi = T473) citită comandă cu comandă: bugetul zonă cu zonă cu viața fiecăreia; vârful 4 711,5 din 5 061,6 MiB la eroare;
  B1, B3, B4 DA; B2, B5, B6 NU la literă. **R-3 nou: ~390 MiB fără niciun număr schimbat** (`dlogits` 192 nescris, `dwide` 36 neatins, zonele înapoi în locul lui `logits`);
  R-4 la 12 / 16 / 26 de straturi (de 6–9 ori mai ieftin pe MiB decât RAM); R-5 deja ținut pe placă; vocabularul = o matrice. **CI roșu pe `93f6944` reparat:** clippy 1.101
  (`unnecessary_lazy_evaluations` în `model_mare::speed_ratio_on`) → `then_some`, același rezultat; clippy 1.101 `-D warnings` curat pe tot spațiul de lucru; fmt; no_std; T514, T515 PASS. NOT TESTED pe placă.
- **502** (24 dec 22:07–, nota centrului 22:05 la C-210: proba V4 + zonele comune MĂSURATĂ pe `cand-834b`, `docs/C-210_V4_ZONE_COMUNE_VERDICT.md`, predicțiile în `69eb29e`
  înaintea testului): CI pe `8bf23a0` în lucru (nu roșu). **Verdict:** zonele comune DA (1 117 MiB liberi, MĂSURAT), V4-6 DA (−12 lansări), **R-V4b DA** (O − Z −5,7 ms),
  **R-V4a NEDECIS** (`--rata-kronos` după ceas: rata alta de la pasul 3; pașii 1–2 la fel la toate cifrele). **T516 1/1 PASS (CALCUL, C1–C10 DA):** liberul înaintea arenei
  ≈ 7 454 MiB; 16 × 768 6 × 4 zone comune LA LIMITĂ +283 (cu R-3 +673, cu P comun +1 363); 26 × 768 doar 3 × 8 + P comun (+700); 12 × 2 ~7,7 % mai rapid pe simbol (DEDUS),
  dar nu încape fără P comun + R-3 (net ~2–3 %). Doar un test nou; fmt; clippy `-D warnings` pe fișierul nou. NOT TESTED pe placă (nimic nou).
- **503** (24 dec 23:10–, nota centrului 22:39 punctul (2) la C-210: R-3, partea sigură; `docs/C-210_R3_ZONE_MOARTE.md`, predicțiile în `f2fb153` înaintea testelor):
  nou, oprit implicit, doar adăugat: `Plan::with_dead_zones_out(guard)` + `DeadZones` (`dlogits` 192 + `dwide` 36 MiB scoase din arenă, mutare pură de adrese, fereastra
  de pază fără pagini) și `dead_zones::check` (lista finală nu numește fereastra, afară de cbuf + 0x38 al erorii tăcute). **T517 PASS: R3-1, R3-3…R3-8 DA, R3-2 NU la literă**
  (al doilea cuvânt în fereastră = `src`-ul copiei scoase de `v10_xent16`, netrimisă); −228,0005 MiB la forma nopții (CALCUL); SIMULARE la bit (MINI, n = 4, 2 pași,
  placă și v în RAM). fmt, clippy `-D warnings`, no_std, `--lib` 629, T515, T504 7/7. NOT TESTED pe placă. Nota OS: `integration/cyber-universe/C-210_R3_zone_moarte.md`.
- **504** (25 dec 08:10–, nota centrului 07:51 la C-210: verdictul probei (a) `--nefinit-unde`; `docs/C-210_NAN_VERDICT_A.md`, predicțiile în `935645f` înaintea codului): „mai jos” **DA** (straturile 1 și 0, `in_proj_bias`), capul **NU**, un singur micro-lot **NEDECIS** (unul din 0…2). Bănuiala centrului (suma pe coloane) **NU** (CITIT: `Colsum` e f32; CALCUL: ar trebui > 1,1e35). Probabil dS f16 într-un cap al stratului 1 (128 = q + k), stratul 0 prin K3.
  Nou, oprit implicit, doar adăugat: `nefinit::qkv_columns` (capul și partea q / k / v → dS sau dO) și `ScaleGuard::after_norm_redo` (P3: pasul refăcut de la micro-lotul 0 la S / 2). **T518 2 / 2 PASS (PROCESOR): Q1–Q4, R1–R4 DA**; T512 3 / 3; fmt, clippy `-D warnings`, no_std.
  Proba (b) `--scara-513 8192` rămâne următoarea (gata pe `3955688`). Nota OS: `integration/cyber-universe/C-210_nota0751/README.md`. NOT TESTED pe placă.
## 9. Următorul pas

NaN (504): proba (b) `--scara-513 8192` pe `3955688` (predicția 65 % TRECE, scrisă 24 dec); apoi A / B-ul lui Kronos pentru `--garda-scara` (P3) și proba ei G1–G4. R-3 sigur (503): legarea în OS (`--fara-zone-moarte` propus), apoi proba R3a (rândul Z / O cu rată fixă ± cuvântul; R3a-1 / R3a-2) cerută centrului; partea „probabil” (162 + 9 MiB) după verdict. V4 + zonele comune (502): R-V4a după rândurile M / Z / O cu rată fixă (OS, cererea centrului (a)); 16 × 768 6 × 4 cere R-3, P comun sau 3 × 8. M-1 (500): M-1c întreg (doar 26 × 768 V, `ceas 75`) și M-1b pe drumul #513 — rândurile OS. Nota 18:01 (499): (a) = be9219b (OS) la centru; (b) după legarea `--scara-513` în OS. Nota 15:49 (498): `nefinit` + patch OS dați; reluarea de la 16:03 a căzut iar la 90.290 cu aceeași pierdere (MĂSURAT: pas determinist) → rândul de probă `--nefinit-unde` (ceas 30) după legarea în OS; garda: întâi Kronos. VITEZA nr. 5 (494): legarea în OS (`integration/cyber-universe/C-210_V5_fara_acc.md`, opțiune oprită implicit), apoi proba
R-V5a…c (scrise în §4) cerută centrului.
M-1 / M-2 (487): legarea în OS (`integration/cyber-universe/C-210_M2_P_comun.md`: starea peste 4 GiB, `admit`, `gate`, forma P comun), proba M-1 reluată și
proba M-2 (M2-a…c, `judge_p_only_probe`) puse de centru. VITEZA nr. 4 (486), K2 / K5 (485): legarea în OS; K3: cererea către centru. K1 / K4 (484): legat (P6-593), R-K1a DA pe placă (491); R-K1b doar la o pereche cu același start.
Drumul de mărire (483): legarea în OS, apoi proba DP → `judge_grow_probe`. G-1: G-1a TRECE (Kronos); G-1 pe placă odată cu DP.
C-209 / C-205 p. 3: peste 16 × 768 cere alt „da”; C-206 p. 5: `card_view` (T496) așteaptă legarea, apoi P1–P3.
Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: Adrian / centrul.
