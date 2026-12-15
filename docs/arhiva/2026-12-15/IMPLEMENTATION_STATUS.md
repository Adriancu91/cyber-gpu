Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`.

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
- CI pe `g0-g2-fundatie`: verde la `91db36b` (10 dec, `os_rows` + T460); sesiunea 449 adaugă `observe_c197` + T461 (CI după push).
- De știut: clippy 1.97 local găsește `needless_range_loop` în `tests/sim_c183_g2_patch_step.rs:342` (fișier neatins; CI-ul e verde).

## 8. Ultimele sesiuni (cele mai noi jos)

- **445–452** (8–13 dec): întregi în `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md` (curățenia C-192, F7 PICĂ, 0x20 / C-197,
  verdictele 3A bis, P6-442, treapta 4).
- **453** (13 dec 09:10–, C-197 + C-198): verdictul predicției 1 a treptei 4 pe nota centrului 07:25 (MĂSURAT, din hub:
  punctul de pe `CYBERDATE` după pasul 400 000 din 400 000, citit cu `antrenare model-513`) → **P1 DA** (predicția 85 %
  împlinită); P2 / P3 NEDECISE; regula C-197 NEDECLANȘATĂ, rămâne pentru noaptea repetată. Notă: regula numea rândul
  `antrenare punct-513`; în hub e doar nota centrului (§5 din `docs/C-197_TREAPTA4_VERDICT.md`). C-198 preluat: pașii 1.4, 1.9,
  2.4, 3.8 trecuți în `docs/COADA.md` (nr. 7–10). Fără cod; fmt + T464 PASS (arborele de cod neschimbat). Nimic nou pentru placă.

- **454** (13 dec 12:10–, C-198 pasul 1.4, `docs/C-198_1.4_LOT6_ADUNARE4.md`): forma lui Kronos (24 de ferestre pe pas) ca
  lot 6 × adunare 4 (OS P6-447, `0253da9`). CALCUL pe cifre MĂSURATE (7 dec 11:05, 11 dec 18:03): o copie a zonelor lanțului =
  372,5 MiB la lot 6 (OS-ul a socotit 260, cifra lotului 2) → 3 copii, ~903 MiB rămași, ~647 peste rezervă → încape (~6,4 GiB);
  `acc` 374 MiB, același la n = 2 și 4; pasul prezis 271,1 ms (~45 300 simb/s, ~116 % din Windows). Predicția și regula R1–R3
  scrise înaintea probei (`fd5f0b7`). Cod: `c198_lot` (adăugat: `parse_accum_row`, `parse_run`, `judge`, `step_us_for`,
  `symbols_per_s`), T465 5/5 PASS (CALCUL; 9 greșeli plantate prinse); T462–T464 PASS; biblioteca `nvidia-ga104` 621 PASS; fmt;
  clippy `-D warnings` (lib + T464 + T465); build `x86_64-unknown-none` PASS. Nota OS `integration/cyber-universe/C-198_1.4_lot6_adunare4.md`.
  Pe placă: NOT TESTED (așteaptă proba OS de 200 de pași). Nimic nou pentru placă de la noi.

- **455** (13 dec 15:10–, C-198 pasul 2.4, `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md`): ecranul viu cât antrenează placa, partea
  fără placă. Ce împarte ecranul (1920 × 1080 în BAR1, MĂSURAT) cu pasul: memoria plăcii — afișarea 818 ppm (deja în martor),
  scrierile desktopului cel mult 136 ppm (CALCUL) → placa nu-l simte; riscul real e pe procesor: rafalele în BAR1 întârzie
  citirile pasului peste PCIe (un cadru întreg ≈ 4,1 ms la 2 000 MB/s PRESUPUS; așteptat ~85 µs pe pas = 0,12 % la martor) și
  firele ecranului pe procesorul antrenării. Propuneri OS: fără citiri BAR1 / registre, rafale ≤ 64 KiB, firul antrenării legat
  și rezervat (P6-386), „oprește” = calea Esc. Proba A/B (8 × 50 de pași) și regula E1–E4 scrise înainte. Cod: `c198_ecran`
  (adăugat: `ScreenLoad`, `tiles`, `scanout_share_ppm`, `budget_us`, `delay_per_step_us`, `parse_blocks`, `judge`), T466 4/4
  PASS (CALCUL); T465 PASS; biblioteca `nvidia-ga104` 621 PASS; fmt; clippy `-D warnings` (lib + T466; vechile T183/T168 dau
  `needless_range_loop` pe clippy 1.97 local, CI verde pe ele); build `x86_64-unknown-none` PASS. Nota OS
  `integration/cyber-universe/C-198_2.4_ecran_in_antrenare.md`. Pe placă: NOT TESTED. Nimic nou pentru placă de la noi.

- **456** (13 dec 18:15–, C-198 pasul 3.8, `docs/C-198_3.8_VERDICT_NOAPTE.md`): verdictul fiecărei nopți în OS, scris ÎNAINTEA
  nopții repetate 13→14 (`cand-673b`). Regula N1 căldura (rezumatul termic, ≤ 79 °C, fără oprire), N2 memoria (arena lotului
  cerut cu ≥ 256 MiB rămași, 0 nenumere, heap-ul ≤ +64 MiB), N3 erorile plăcii (n = M pași, `TRECE`, lanțul trecut), N4 E10
  (reîncercarea P6-413); „cu verdict” = N1–N3 DA sau NU → poarta „7 nopți cu verdict”. Predicții: N1 DA 90 %, N2 DA 75 %, N3 DA
  70 %, fără E10 85 %. Cod: `c198_noapte` (adăugat: `parse_night`, `parse_thermal`, `judge`, `tally`), T467 7/7 PASS (CALCUL;
  rândurile 11 dec 18:03 MĂSURATE + linii SINTETICE în formatul OS); biblioteca `nvidia-ga104` 621 PASS; fmt; clippy
  `-D warnings` pe fișierele noi; build `x86_64-unknown-none` PASS. Pe placă: NOT TESTED. Nimic nou pentru placă.
- **457** (13 dec 21:10–21:35): cererea OS (`stare/cyber-universe.md` 21:00: sesiunea OS programată nu citește repo-ul) →
  notele predărilor 1.4 / 2.4 / 3.8 + propunerea C-197 copiate **la octet** în hub, `integrare/cyber-gpu/C-198/` (index cu
  originalul, commit-ul și SHA-256; doar numele schimbate, fără perechi care diferă doar prin litere mari pe Windows). Fără cod.
  NOT TESTED (nimic de testat; `cmp` PASS pe cele 6 copii). Nimic nou pentru placă.
- **458** (14 dec 06:15–, nota centrului C-197 14 dec 04:50, `docs/C-197_NOAPTE_1314_PUTERE_MICA.md`): de ce trage placa ~106 W
  în noaptea 13→14 (`cand-673b`). Din clipele agentului și istoria `live/os-agent.md` (doar citite): P0, memoria 9 501 MHz,
  motive 0x0, puterea scade lin de la ~45 min (283 → 106 W) → nu e mod redus și nu e pas mai lent pe placă: placa **așteaptă
  procesorul** (o parte care crește cu pasul a depășit rezerva de ~50 ms a pregătirii, MĂSURATĂ pe 12 dec). Estimare din heap:
  ~200 000 de pași la 05:30, ~8 700 / oră → mai sunt ~30–45 h. Regula D1–D3 + predicții scrise ÎNAINTEA raportului; N2 (3.8) va
  ieși NU (heap +680 MiB; predicția mea greșită). Cod: `c197_lent` (adăugat: `parse_cpu_rows`, `judge`, `slow_onset_step`,
  `busy_permille`), T468 6/6 PASS (CALCUL; rândurile 12 dec 07:46 MĂSURATE + SINTETICE). Nota OS
  `integration/cyber-universe/C-197_noapte_1314_putere_mica.md`. Pe placă: NOT TESTED. Nimic nou pentru placă.

- **459** (14 dec 09:08–, nota centrului 14 dec 07:40: „găsiți și reparați scurgerea din bucla #513”,
  `docs/C-197_SCURGEREA_513.md`): creșterea heap-ului din noaptea 13→14 (+75 MiB / 20 000 de pași = 3 932 o pe pas) e **la noi**:
  `StepProfile::add_step` ținea fiecare pas ca bloc propriu de 494 × 8 = 3 952 o (CALCUL; 494 de lansări MĂSURAT). Era și în
  `os-673` (12 dec, 20 000 de pași: heap +90 MiB, MĂSURAT); de ce a încetinit doar `cand-673b` = ipoteză (alocatorul „primul
  care încape” + găurile mici; P6-444 a scos textele mici care le umpleau). **Reparat:** cel mult `PROFILE_KEEP_STEPS` = 2 048 de
  pași păstrați într-un singur bloc rezervat la primul pas, răspândiți egal pe rulare; ≤ 2 048 de pași = exact ca înainte;
  adăugate `with_keep`, `keep`, `steps_seen` (interfața doar adăugată). T469 4/4 PASS (CALCUL: 50 000 de pași fără alocare pe
  pas, cu alocator care numără) + testul din modul; suita gazdei, fmt și build `x86_64-unknown-none`: PASS. Verdictele nopții
  13→14 (reguli scrise înainte): D1–D3 NEDECISE (fără raport final); 3.8: N1 NEDECIS, **N2 NU**, N3 NEDECIS → fără verdict.
  Regula R-S1…R-S3 pentru noaptea cu reparația, scrisă înainte. Nota OS `integration/cyber-universe/C-197_scurgerea_513.md`
  (rev-ul nou în `kernel/Cargo.toml` + vectorii OS rezervați). Pe placă: NOT TESTED. Nimic nou pentru placă.

- **460** (14 dec 21:12–, proba `cand-691c` = OS `8cd624c` cu rev-ul `31c1349`, nota centrului 18:25,
  `docs/C-197_CAND691C_VERDICT.md`): verdictul R-S1…R-S3 (regula din sesiunea 459, scrisă înainte) pe rândurile MĂSURATE din
  hub (`ciclu-auto-20261214-1809.txt`): **R-S1 DA** (heap 766 → 774 MiB pe 20 000 de pași = blocul unic al profilului),
  **R-S2 DA** (70 529 → 70 516 µs, primul / ultimul sfert), **R-S3 NEDECIS** (25 min, fără citire după 2 h) → scurgerea
  noastră e reparată pe placă; verdictul pe noapte rămâne deschis. Ce mai crește e alocatorul OS (pregătirea 7,8 → 11,4 ms,
  nodurile 0,73 → 1,29 M pe pas), reparat de OS în P6-470; CALCUL: fără el, încetinirea ar fi început pe la pasul ~242 000.
  Predicțiile G1–G3 pentru proba P6-470 scrise înainte. Observație OS: antetul spune `cyber-gpu 408c69c` (constantă veche).
  Cod: `c197_scurgere` (nou: `parse_heap`, `rs1`, `rs2`, `rs3`, `judge`, `catch_up_step`), `c197_lent::window` (adăugat);
  T470 4/4 PASS (CALCUL pe rânduri MĂSURATE + SINTETICE marcate), T468 PASS; fmt; clippy `-D warnings` (lib + T470); build
  `x86_64-unknown-none` PASS. Nota OS `integration/cyber-universe/C-197_cand691c_verdict.md`. Nimic nou pentru placă.

- **461** (15 dec 00:08–, C-201 p.3, `docs/C-201_P3_K1_REGULA.md`): regula Cyber-GPU re-înregistrată pentru K1 (1.6 / 1.7),
  scrisă ÎNAINTEA oricărei rulări K1: N1 / N2 ca la 3.8; **N3 nou** (capătul obișnuit = bugetul rețetei; `oprita de urgenta`
  / `ore-max` = NU, pe care N3 vechi l-ar fi numărat DA); R-S1…R-S3 neschimbate; D1–D3 pe sferturi, întrebate doar după R-S2
  NU; sfatul înaintea nopții din 1.6 + G1 (`gate_for_night`); predicțiile scrise înainte. Nicio rulare în plus cerută: 1.6 e
  rularea minimă (decide și R-S3). **Găsit:** pachetul S181 de pe stick are rețeta de 152 min și ferestre pentru 36 446 de
  pași → 1.7 cere un pachet de noapte (304 min); `--pasi-513` ≤ ferestrele pachetului. Cod: `c201_k1` (nou, doar adăugat);
  T471 5/5 PASS (CALCUL: SINTETIC + rândurile MĂSURATE `cand-691c`); fmt; clippy `-D warnings` (lib + T471). Pe placă: NOT
  TESTED. Nimic nou pentru placă.

- **462** (15 dec 09:06–, proba `cand-708a` = OS `a2cb3b9` cu P6-470, `docs/C-197_CAND708A_VERDICT.md`): verdictul G1…G3 (scrise
  înainte, 460) pe rânduri MĂSURATE: **G1 NU** (pregătirea 10,46 → 12,03 ms = 115 %), **G2 NU**, **G3 DA** → sfatul pentru noaptea
  1.7: NU ÎNCĂ. Cauza: P6-470 ajută doar blocurile ≤ 4 KiB, iar crate-ul nostru cerea 457 de blocuri mai mari pe pas (un bloc pe
  produs în `q8_train`). **Reparat la noi: 457 → 53**, aceiași octeți trimiși (SHA-256 fixate), interfața doar adăugată
  (`c197_scurgere::g1`, `g2`). T472 3/3, T473 1/1 (CALCUL); biblioteca 622 PASS; `sim_c168` 22 de scenarii PASS (SIMULARE: 19 #513 + mini T353, T364, T376; T403a neterminat local → CI); fmt; clippy
  `-D warnings` (lib + T472, T473); build `x86_64-unknown-none` PASS. Predicțiile H1, H2, G1 scrise înaintea probei următoare.
  Nota OS `C-197_cand708a_lista_libera.md`. Pe placă: rev-ul nou NOT TESTED. Nimic nou pentru placă.

- **463** (15 dec 18:06–, proba `cand-708c` = OS `c9ccd3a` cu rev-ul `0fc1265`, `docs/C-197_CAND708C_VERDICT.md`): verdictul pe
  rânduri MĂSURATE, reguli scrise înainte: **H1 DA** (0 noduri), **H2 DA** (pregătirea 3,28 ms), **G2 DA, G3 DA, G1 NU** (3 275 →
  3 670 µs = 112,1 %) → sfatul pentru 1.7 rămâne NU ÎNCĂ. Cauza (foarte probabilă, neconfirmată pe placă): `AdamW::scalars(t)`
  făcea `t` înmulțiri pe pas, ~26 ns în plus la fiecare pas. **Reparat la noi**, aceleași numere la bit la pașii 1–60 000. Scris
  înainte: G1 se poate citi chiar pe 1.6; D1–D3 neschimbate. T474 3/3, T475 1/1 (CALCUL); `gpu-compute` întreg PASS; biblioteca
  `nvidia-ga104` 622 PASS; SIMULARE `sim_c183_g2_resident` 7/7, `sim_c160_p6_train_step` 3/3 (restul suitei: CI); fmt; clippy `-D warnings` (`gpu-compute` + lib + T474);
  build `x86_64-unknown-none` PASS. Nota OS `C-197_cand708c_pregatirea.md`. Pe placă: rev-ul nou NOT TESTED. Nimic nou pentru placă.

## 9. Următorul pas

Rev-ul nou în candidatul pentru 1.6 → raportul 1.6: `c201_k1::judge` + `c197_scurgere::g1` → `gate_for_night` = sfatul pentru 1.7.
Nr. 7 (1.4): `c198_lot::judge`; nr. 9 (2.4): `c198_ecran::judge`; nr. 8 așteaptă 1.6; nr. 4 OS-ul; nr. 5 tag-ul (centrul). F7:
Adrian / centrul.
