Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 23 dec (sesiunile 464–481): `docs/arhiva/2026-12-23/IMPLEMENTATION_STATUS.md`.

# Starea implementării — cyber-gpu

Rezumat scurt, rescris la curățenia C-192 (8 dec 2026); adus la zi 24 dec 2026 (sesiunea 497). Cel mult 200 de rânduri; ce s-a făcut în fiecare sesiune se adaugă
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
- **484** (23 dec, K1 / K4, `docs/C-210_K1_TAIEREA_LA_ADUNARE.md`): K1 confirmat în SIMULARE (lista OS taia norma la 0,5); `Accum::check_clip`, `clip_threshold`,
  `micro_mixed_shared_all`; T501 4/4 PASS. **485** (K2 / K5 / K3, `docs/C-210_K2_K5_K3.md`): `ckpt_guard`, `q8_step::*_board`; T502 3/3 PASS. NOT TESTED pe placă.
- **486** (23 dec, COADA nr. 21, VITEZA nr. 4, `docs/C-210_V4_GREUTATI_O_DATA.md`): `grad_accum::weights_once` + semnele; T503 4/4 PASS (SIMULARE la bit, ~−5,4 ms DEDUS);
  nr. 5 → COADA nr. 21b. Nimic nou pentru placă în afară de lansări mai puține. NOT TESTED pe placă.
- **487** (23 dec 21:08–, COADA nr. 22, nota centrului 18:40: proba M-1 NU A RULAT; `docs/C-210_M2_P_COMUN.md`, predicțiile în `02c0955` înaintea codului):
  CI pe `f4cc9ec` / `2a59e80` / `05cd07d` în lucru (nu roșu). **G-1a TRECE** (Kronos S221, pe procesor: Δ 0 la toate notele; predicția noastră „diferența 0”, 85 %, împlinită).
  Biblioteca (doar adăugări): `model_mare::{Form, budget_form, gate, admit, Admitted, Skip, choose_form, judge_p_only_probe, POnlyProbe}` — (2) fiecare formă cu
  memoria ei, (3) „NU INCAPE (lipsesc 282 MiB)” în loc de „argument invalid”, M-2 „P comun” (`new_p_only_tiles3`). **T504 8/8 PASS**: M2-S1 P comun = azi la bit
  (n = 4, 8), M2-S2 doar L − 1 lansări `attn_p_tile` în plus, M2-S3 și cu v / m, v în RAM, M2-S4 paginile stării la 6 / 64 / 127 GiB (SIMULARE), M2-C1 CALCUL
  26 × 768 3 × 8 cu P comun +618 MiB la 7 372 MiB (socoteala cercetașului, +720 la 7 474, confirmată la MiB). fmt; clippy `-D warnings` pe fișierele atinse; no_std;
  T498 PASS. (clippy nou, 1.97, semnalează `needless_range_loop` în `sim_c183_g2_patch_step.rs`, fișier neatins.) Nota OS. Nimic nou pentru placă. NOT TESTED pe placă.
- **488–490** (23–24 dec, COADA nr. 21b pașii (1)–(3), `docs/C-210_V5_ADUNAREA_IN_COADA.md` §1–§3, predicțiile înaintea codului): `colsum_tab_add` (program nou,
  `8620f24a…`, T505 5/5), coada dW cu `rs_res` și `res = C` (fără program nou, T506 4/4), `mm_tc_v10_tn_add` (program nou, `e770b1bb…`, T507 4/4; tabelul în 2 ulp ale
  sumei termenilor, la limită). Toate SIMULARE / CALCUL, oprite implicit, doar adăugări. NOT TESTED pe placă.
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

## 9. Următorul pas

La noi: nimic liber în coadă. Nota 12:57 (497): rândurile de listă + ceasul date (`docs/C-210_M1_RANDURI_LISTA.md`). Nota 11:42 (496): răspunsul dat; proba M-1 se reia cu ceas 120 min sau cu propunerea OS (`integration/cyber-universe/C-210_M1_progres_si_rutina.md`). Nota 07:44 (495): răspunsul dat; cifra liberului vine din proba M-1. VITEZA nr. 5 (494): legarea în OS (`integration/cyber-universe/C-210_V5_fara_acc.md`, opțiune oprită implicit), apoi proba
R-V5a…c (scrise în §4) cerută centrului.
M-1 / M-2 (487): legarea în OS (`integration/cyber-universe/C-210_M2_P_comun.md`: starea peste 4 GiB, `admit`, `gate`, forma P comun), proba M-1 reluată și
proba M-2 (M2-a…c, `judge_p_only_probe`) puse de centru. VITEZA nr. 4 (486), K2 / K5 (485): legarea în OS; K3: cererea către centru. K1 / K4 (484): legat (P6-593), R-K1a DA pe placă (491); R-K1b doar la o pereche cu același start.
Drumul de mărire (483): legarea în OS, apoi proba DP → `judge_grow_probe`. G-1: G-1a TRECE (Kronos); G-1 pe placă odată cu DP.
C-209 / C-205 p. 3: peste 16 × 768 cere alt „da”; C-206 p. 5: `card_view` (T496) așteaptă legarea, apoi P1–P3.
Coada: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10. F7: Adrian / centrul.
