Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`.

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

- **478** (22 dec 00:05–, C-205 p. 2, `docs/C-205_MARIMEA_PE_PLACA.md`): CI pe `7eb5a21` verde. Comanda nouă C-205 preluată. Partea noastră: ce mărimi de
  model Kronos încap în forma lui (lot 6 × 4) și cât ține pasul — CALCUL pe `Plan::bytes` (verificat pe arena MĂSURATĂ la lot 6 și lot 2) + zonele MĂSURATE
  întinse (DEDUS). **Doar 12 straturi × E 768 încape azi** (~670 MiB peste rezervă); 16 straturi: −1,1 GiB; cu zonele lanțului pe rând (cod nou OS): +0,3 GiB;
  plus 3 × 8: 20 de straturi +1,4 GiB. T494 7/7 PASS (CALCUL); fmt; clippy `-D warnings` (T494). Biblioteca neschimbată. Nimic nou pentru placă. NOT TESTED pe placă.

- **479** (22 dec 09:05–, C-205 p. 2, completarea cerută de Kronos în `stare/kronos.md` 08:17, `docs/C-205_ZONE_COMUNE.md`): CI pe `8929894` verde.
  Biblioteca (doar adăugări): `Accum::micro_mixed_shared` + `Accum::first_copy` — micro-lotul 0 pe același plan, apoi copia `acc = g` → aceeași listă la toate
  micro-loturile, deci OS-ul poate folosi un singur set de zone ale lanțului (fără cele 3 copii; 16 straturi încape la limită, ~300 MiB). **T495 4/4 PASS
  (SIMULARE)**: Z1–Z4 DA, aceleași greutăți la bit ca drumul de azi. Codul OS estimat: ~60–120 de rânduri + un scenariu QEMU; pasul la 16 straturi ~356 ms (DEDUS).
  fmt; clippy `-D warnings`; no_std; T415, T494 PASS. Nimic nou pentru placă. NOT TESTED pe placă.

- **480** (22 dec 21:10–, C-206 p. 5, comanda nouă, `docs/C-206_PLACA_PUNTE.md`): CI pe `0387067` verde. Biblioteca (doar adăugări): `gsp::card_view` —
  ce poate spune puntea OS-ului despre placă din copia în RAM a ultimei citiri a tabloului (fără comandă, fără registru): LUCREAZA (MASURAT, ≤ 10 s),
  TABLOU MUT, ODIHNA (temperatura de acum nu se vede), LIPSESTE. **T496 9/9 PASS (SIMULARE)**; fmt; clippy `-D warnings`; no_std; lib 622 PASS.
  Nota OS (~30–50 de rânduri, DEDUS) și P1–P3 scrise înainte. Nimic nou pentru placă. NOT TESTED pe placă.

- **481** (23 dec 00:08–, C-209, comanda nouă, `docs/C-209_MODEL_MARE.md`): CI pe `2c9524d` în lucru la pornire (nu roșu). Biblioteca (doar adăugări):
  `model_mare` — `check_shape` (doar straturile se schimbă la E 768), `budget` (memoria: arena CALCUL + zonele DEDUS, = T494 la 1 MiB), `preflight`
  (INCAPE / LA LIMITĂ sub 512 MiB / NU ÎNCAPE), `may_start`, `choose`, `step_us`. **T497 6/6 PASS**: M1, M2 SIMULARE (zonele comune la bit la n = 8 și
  la 8 / 16 straturi), M3 listele la 16 × 768 și 20 × 768, M4–M6 CALCUL / DEDUS (16 și 20 de straturi încap la 3 × 8 cu zonele comune: +2 424 / +1 382 MiB,
  pas ~411 / ~504 ms). fmt; clippy `-D warnings`; no_std; lib 622 PASS; T494 PASS. Nota OS. Nimic nou pentru placă. NOT TESTED pe placă.
- **482** (23 dec 09:14–, C-210 M-1 p. 1, comanda nouă, `docs/C-210_M1_STAREA_IN_RAM.md`): CI pe `151bad4` verde. Biblioteca (doar adăugări): starea AdamW
  în RAM pe pasul lui Kronos (pasul mixt, adunarea, zonele comune) — forma **MV** (m, v în RAM, `RamMv`) și **V** (doar v, `RamV`); `Accum::new_ram`,
  `micro_mixed_shared_ram`, `Plan::new_mv_ram`, `step_mixed_accum_until_opt`, `model_mare::{State, budget_state, step_us_state, choose_state}` (până la
  28 de straturi cu starea în RAM). **T498 6/6 PASS**: R1, R2 SIMULARE (aceiași biți ca azi, n = 4 / 8), R3 listele / ordinea / greșelile, R4–R5 CALCUL /
  DEDUS (26 × 768 = 197 M încape la 3 × 8: V +523, MV +1 226 MiB; viteza la 12 × 768: V 0,82, MV 0,69), R6 ratată în parte (alege V, nu MV). fmt;
  clippy `-D warnings`; no_std; lib 622; T193, T415, T494, T495, T497 PASS. Nota OS. Nou pentru placă: ordinea copiere ↔ calcul într-o trimitere. NOT TESTED pe placă.
- **482 / 483** (23 dec, C-210 G-1 și drumul de mărire pe placă): `model_mare::grow` / `grow_map` (T499 5/5) și `model_mare::{ProbeRun, GrowProbe,
  judge_grow_probe}` (T500 5/5), toate SIMULARE / CALCUL, la bit; notele OS / Kronos; amănuntele în `docs/C-210_G1_MARIREA.md`, `docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md` și în acest fișier la `253b531`. NOT TESTED pe placă.
- **484** (23 dec 18:06–, predarea `e25-revizie-motor` din hub, `docs/C-210_K1_TAIEREA_LA_ADUNARE.md`, predicțiile în `0ecbc62` înaintea codului): CI pe
  `6fd4dce` verde. **K1 confirmat în SIMULARE**: lista OS-ului (`step_mixed_accum(…, 2)` scris de mână la 4 micro-loturi) taie norma mediei la 0,5, nu la 1,0
  (la 3 × 8: 0,25); lista noastră taie la 1,0. Biblioteca (doar adăugări): `Accum::check_clip` (paza), `grad_accum::clip_threshold` (pragul pentru
  raport), `Accum::micro_mixed_shared_all` (K4: copia `acc = g` lipită de micro-lotul 0). **T501 4/4 PASS** (K1-1…K4-2, toate DA). fmt; clippy
  `-D warnings` pe fișierele atinse; no_std; lib 622; T495, T498 PASS. Nota OS `integration/cyber-universe/C-210_K1_taierea.md`. Nimic nou pentru placă
  (reparația e în OS și schimbă drumul implicit → un singur lucru nou pe Release). NOT TESTED pe placă.
- **485** (23 dec 19:08–, COADA nr. 20, nota centrului 18:06: K2, K5, K3, `docs/C-210_K2_K5_K3.md`, predicțiile în `fd15b3d` înaintea codului): CI pe
  `f4cc9ec` în lucru (nu roșu). Biblioteca (doar adăugări): `nvidia_ga104::ckpt_guard` (K2: `NonFinite`, `write_target`, `resume_check`; K5:
  `with_data`, `data_of`, `resume_data_verdict`, `sha256_hex`) și `q8_step::*_board` + `count_nonfinite` (K3: modelul programelor de azi pe
  orice intrare). **T502 3/3 PASS** (K2-1…K3-4, toate DA): K2 real (NaN în m primit azi la reluare); K3 reprodus în MODEL (NaN și ±inf → −127,
  ieșirea produsului 0 nefinite). fmt; clippy `-D warnings` pe fișierele atinse; no_std; lib 624; gpu-compute lib 97; T501 PASS. Nota OS
  `integration/cyber-universe/C-210_K2_K5_K3.md`. Nimic nou pentru placă (K3 pe placă = cerere, cu `q8_rows` neschimbat). NOT TESTED pe placă.
- **486** (23 dec 20:08–, COADA nr. 21, nota centrului 18:06: `VITEZA.md` nr. 4 și nr. 5, `docs/C-210_V4_GREUTATI_O_DATA.md`, predicțiile în `9c8a0bc`
  înaintea codului): CI pe `f4cc9ec` / `2a59e80` în lucru (nu roșu). Biblioteca (doar adăugări): `grad_accum::weights_once` + `weight_copy_mask_q8` /
  `weight_copy_mask_tags`, `StepProfile::tags` — la zonele comune, micro-loturile 1 … n−1 fără copiile greutăților (q8 și `f16_copy`). **T503 4/4 PASS**:
  V4-1 SIMULARE la bit (n = 4, 3 pași, 12 loturi), V4-2 9 QMD mai puțin pe pas la modelul mic, V4-3 paza (pe drumul vechi saritul strică greutățile),
  V4-4 refuzurile, V4-5 semnele, V4-6 CALCUL #513 6 × 4: 12 QMD, ~−5,4 ms (−2,0 %, DEDUS). Nr. 5 verificat: −374 MiB CALCUL, dar ≥ 3 programe noi →
  COADA nr. 21b. fmt; clippy `-D warnings` pe fișierele atinse; no_std; lib 624; T416, T428d, T495, T501 PASS. Nota OS. Nimic nou pentru placă în afară
  de lansări mai puține (după legare: proba R-V4a/b, cerere). NOT TESTED pe placă.

- **487** (23 dec 21:08–, COADA nr. 22, nota centrului 18:40: proba M-1 NU A RULAT; `docs/C-210_M2_P_COMUN.md`, predicțiile în `02c0955` înaintea codului):
  CI pe `f4cc9ec` / `2a59e80` / `05cd07d` în lucru (nu roșu). **G-1a TRECE** (Kronos S221, pe procesor: Δ 0 la toate notele; predicția noastră „diferența 0”, 85 %, împlinită).
  Biblioteca (doar adăugări): `model_mare::{Form, budget_form, gate, admit, Admitted, Skip, choose_form, judge_p_only_probe, POnlyProbe}` — (2) fiecare formă cu
  memoria ei, (3) „NU INCAPE (lipsesc 282 MiB)” în loc de „argument invalid”, M-2 „P comun” (`new_p_only_tiles3`). **T504 8/8 PASS**: M2-S1 P comun = azi la bit
  (n = 4, 8), M2-S2 doar L − 1 lansări `attn_p_tile` în plus, M2-S3 și cu v / m, v în RAM, M2-S4 paginile stării la 6 / 64 / 127 GiB (SIMULARE), M2-C1 CALCUL
  26 × 768 3 × 8 cu P comun +618 MiB la 7 372 MiB (socoteala cercetașului, +720 la 7 474, confirmată la MiB). fmt; clippy `-D warnings` pe fișierele atinse; no_std;
  T498 PASS. (clippy nou, 1.97, semnalează `needless_range_loop` în `sim_c183_g2_patch_step.rs`, fișier neatins.) Nota OS. Nimic nou pentru placă. NOT TESTED pe placă.
- **488** (23 dec 22:10–, COADA nr. 21b pasul (1), VITEZA nr. 5, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §1, predicțiile în `a96baaa` înaintea codului):
  CI pe `f4cc9ec` … `253b531` în lucru (nu roșu). Mesa 26.3.1 reconstruit în cloud: `colsum_tab` iese identic (`ae2e021d…`); programul nou `colsum_tab_add`
  (aceeași sursă cu `-DADD`, `8620f24a…`, 24 de registre): cuvântul 7 al intrării = 0 scrie / 1 adună la `dst` (un `fadd.ftz`, ca `vadd`). Biblioteca (doar
  adăugări): `colsum_tab::{COLSUM_TAB_ADD, SumInto, AddTable, add_read_bytes}`, `gpu_sim::cmdproc::colsum_tab_add_on_cpu`. **T505 5/5 PASS** (V5-1…V5-5 DA):
  n = 4 micro-loturi direct în `acc` = `colsum_tab` → `g` + `vadd` de azi, la bit (SIMULARE). fmt; clippy `-D warnings` pe fișierele atinse; no_std; T378, T379b
  PASS. Nimic nou pentru placă (programul nu e în nicio listă, oprit implicit). NOT TESTED pe placă.

- **489** (23 dec 23:08–, COADA nr. 21b pasul (2), `docs/C-210_V5_ADUNAREA_IN_COADA.md` §2, predicțiile în `9d254af` înaintea codului): CI pe `05cd07d` …
  `e163d45` în lucru (nu roșu). **Fără program nou:** coada dW pe 8 biți adună în `acc` cu `mm_s8_v9n_nt_rs_res` de azi, cu `res = C` (pe listare fiecare fir
  citește elementul pe care apoi îl scrie). Biblioteca (doar adăugări): `mm_s8_v9::{fits_rs_add, cbuf_rs_add, dw_into}`, modelul `rs_res_acc` (primește `res` exact la C;
  modelul strict de azi neschimbat). **T506 4/4 PASS** (V5-6…V5-9 DA): n = 4 la bit cu `rs` → `g` + `vadd` (SIMULARE), 339 738 624 B citiți în plus pe
  micro-lot la #513 (CALCUL). fmt; clippy `-D warnings` pe fișierele atinse; no_std; lib 624; gpu-sim lib 19; T323–T327d (q8_pas), desparte PASS. Nimic nou pentru placă. NOT TESTED pe placă.

## 9. Următorul pas

La noi: COADA nr. 21b pasul (3) (`cap-dW` + regula tabelului de simboluri; predicția înaintea codului), apoi (4) planul fără `g` + cererea de probă.
M-1 / M-2 (487): legarea în OS (`integration/cyber-universe/C-210_M2_P_comun.md`: starea peste 4 GiB, `admit`, `gate`, forma P comun), proba M-1 reluată și
proba M-2 (M2-a…c, `judge_p_only_probe`) puse de centru. VITEZA nr. 4 (486), K2 / K5 (485): legarea în OS; K3: cererea către centru. K1 / K4 (484): legat (P6-593).
Drumul de mărire (483): legarea în OS, apoi proba DP → `judge_grow_probe`. G-1: G-1a TRECE (Kronos); G-1 pe placă odată cu DP.
C-209 / C-205 p. 3: peste 16 × 768 cere alt „da”; C-206 p. 5: `card_view` (T496) așteaptă legarea, apoi P1–P3.
Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: Adrian / centrul.
