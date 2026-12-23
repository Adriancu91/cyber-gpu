Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 17 dec (sesiunile 459–467): `docs/arhiva/2026-12-17/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 20 dec (sesiunile 464–476): `docs/arhiva/2026-12-20/IMPLEMENTATION_STATUS.md`.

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
- CI pe `g0-g2-fundatie`: **verde la `0387067`** (stable + nightly); pe `2c9524d` în lucru, pe `151bad4` (C-209) pornit 23 dec 00:21 (citit 00:22).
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

- **477** (20 dec 09:05–, noaptea 7 din 7, `docs/C-198_3.8_NOPTILE.md` §9): CI pe `72b8144` verde. Verdict pe rânduri MĂSURATE, regula din 15 dec neschimbată:
  **N1, N2, N3, R-S1, R-S2, R-S3: PASS** (67 °C; 66 490 / 66 490 la buget; heap +1 MiB; 273 443 → 273 295 µs = 999 ‰; 279 W după 2 h) → **7 din 7, toate bune**:
  ținta pasului 3.8 atinsă. Predicțiile: toate opt împlinite. Informativ: la a doua antrenare din aceeași pornire lista liberă a OS-ului e mai fărâmițată
  (1 364 de blocuri față de 32), fără efect pe pas. N4 (reîncercarea E10): NOT TESTED (niciun E10 în cele 7 nopți). Cod: doar T493 (5/5 PASS, CALCUL) și
  rândurile ei; nicio schimbare în bibliotecă; testele `calc_c197*`, `calc_c198*`, `calc_c201*` PASS; fmt; clippy `-D warnings` (T493). Suita întreagă: CI-ul.
  Nimic nou pentru placă.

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

## 9. Următorul pas

C-205 p. 2: tabelul mărimilor și completarea „zone comune” (T495) sunt la Kronos (copii în hub); codul OS pentru 16 straturi e al OS-ului, cu „da”; o mărime nouă așteaptă alegerea lui Adrian, apoi predicția și regula înaintea probei.
C-209: partea noastră pentru modelul mare (T497) e gata în SIMULARE; așteaptă limita de învățare semnalată de Kronos și „da”-ul lui Adrian.
C-206 p. 5: `card_view` (T496) așteaptă legarea în OS, apoi proba (P1–P3). C-205 p. 3 / p. 5 (rețete, viteze) așteaptă o limită de învățare semnalată. Nimic liber în coadă: nr. 4 și nr. 8 așteaptă OS-ul, nr. 5 tag-ul (centrul), nr. 10 primul E10 pe placă și poarta 3.10 (apoi vitezele). Antrenarea K-1 a lui
Kronos din OS (C-203 p. 5) o judecă Kronos și centrul; regula noastră de noapte nu se aplică ei fără o comandă. F7: Adrian / centrul.
