Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri).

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

- **445** (8 dec 10:12–10:40): regula probei lungi LL-1…LL-3 scrisă înainte (§29); nota pentru OS
  `integration/cyber-universe/C-173_F7_proba-lunga.md`; predarea pentru ședința C-190. Fără cod. NOT TESTED (nimic de testat).
- **446** (8 dec 15:08–, C-192): (1) curățenia — istoria întreagă în `docs/arhiva/2026-12-08/` (verificată la octet), acest
  rezumat, `docs/COADA.md` nou; în hub starea scurtă și jurnalul pe luni. (2) Pachetul F7, partea fără placă: regulile și
  predicțiile §30 scrise întâi (`92ee02a`), apoi `f7_long` + T459 (`ab1478c`). Teste: T459 10/10, biblioteca `nvidia-ga104`
  620, T456 / T457 PASS; fmt; clippy `-D warnings` (lib + T459); build `x86_64-unknown-none` PASS. Cifrele: NOT TESTED (așteaptă placa).
- **447** (8 dec 18:05–, C-192 nr. 5, partea din cloud): `docs/C-192_NR5_PUNCT_STABIL_P7.md`. (a) Tag-ul `stabil-2026-10-23` nu
  există pe GitHub (niciun tag). (b) Propus pentru tag-ul nou: `89632df` = driverul din os-630 (martorul MĂSURAT), CI verde; interfața
  publică față de `41e44ba` doar prin adăugare (excepția știută `GSP_VERSION`) — CALCUL pe text, PASS. (c) P7: aprobat 21 nov,
  niciodată început; plafonul la antrenare 0,71–2,47 ms din 70,3 (1–3,5 %, CALCUL) → recomandat să rămână nefăcut. Fără cod;
  fmt + build `x86_64-unknown-none` PASS (arborele neschimbat). Tag-ul: AȘTEAPTĂ centrul.

- **448** (10 dec 09:08–, C-192 nr. 2): verdictul pachetului F7 pe rândurile os-647 (§31): (b) PICĂ la LL-3, (a) AltGrup la
  pașii 1–10 → F7 oprit. Cod: `f7_long::os_rows` (adăugat; cititorul rândurilor cu prefixul OS-ului), T460 cu rândurile de pe placă
  în `tests/date/os647_*.txt`. Teste: T460 2/2, T459 10/10, biblioteca `nvidia-ga104` 620 PASS; fmt; clippy `-D warnings` (lib +
  T459 + T460); build `x86_64-unknown-none` PASS. Nimic nou pentru placă.

- **449** (11 dec 18:12–, 2026-12-11, C-197 nota 15:30, `docs/C-197_0X20.md`): ce înseamnă 0x20 la 60 °C. NVML: 0x20 ține sub
  maxim **și memoria**; GDDR6X nu are temperatură în tablou → „alarmă falsă” nedovedit. Propunere (decizia lui Adrian): 0x20 notat,
  oprire la 5 min la rând / ceasul sub 50 % / fără temperatură. Cod: `Watch::observe_c197` (adăugat, oprit cât OS-ul nu-l cheamă),
  T461 PASS (SIMULARE), 5 greșeli plantate prinse; biblioteca `nvidia-ga104` 621 PASS; fmt; clippy `-D warnings` (lib); build
  `x86_64-unknown-none` PASS. Nota OS `integration/cyber-universe/C-197_0x20_nota.md`. Pe placă: NOT TESTED; predicția §4.

- **450** (12 dec 03:08–, C-197, verdictul după treapta 3A bis, `docs/C-197_3A_BIS_VERDICT.md`): MĂSURAT (din hub) 100 000 /
  100 000 de pași, 70,75 ms, 67 °C, nicio oprire → P3 DA, regula NU e declanșată → regula C-197 rămâne pentru treapta 4.
  P1 / P2 NEDECISE: rândul de rezumat C-197 din raportul de pe `D:` nu e în hub (cerut centrului). Cod: `c197_verdict`
  (`parse_report`, `judge`, adăugat), T462 4/4 PASS (CALCUL), 7 greșeli plantate prinse; biblioteca `nvidia-ga104` 621 PASS;
  fmt; clippy `-D warnings` (lib + T462); build `x86_64-unknown-none` PASS. Nimic nou pentru placă.

- **451** (12 dec 09:12–, C-197, rândul de rezumat din proba P6-442 `cand-668b`, `docs/C-197_P6-442_REZUMAT.md`): MĂSURAT (din
  hub, primul rând de rezumat C-197 ajuns acolo): 1 întindere 0x20, 144 ms, ceasul minim 992 ‰, nicio oprire → P1 DA, P3 DA,
  P2 NEDECIS (rândul pe întindere lipsește). Cauza în OS: la rulările lungi rândul pe întindere cade în tamponul aruncat al
  pașilor neafișați → propunerea `integration/cyber-universe/C-197_rand_intindere.md` (nu pentru noaptea de azi). Cod:
  `C197Run::stretch_lines_missing` (adăugat), T463 3/3 PASS (CALCUL pe rândul de pe placă); biblioteca `nvidia-ga104` PASS;
  fmt; clippy `-D warnings` (lib + T462 + T463); build `x86_64-unknown-none` PASS. NOT TESTED pe placă: nimic nou trimis.
  De știut: clippy local 1.97 se plânge de `sim_c168_p3_treapta_pe_lansare` (neatins, CI-ul era verde).

- **452** (13 dec 06:20–, C-197, treapta 4 = prima noapte în OS fără raport final, `docs/C-197_TREAPTA4_VERDICT.md`): MĂSURAT
  (din hub, agentul OS): 46 de stări 18:34→02:41, 62–66 °C, doar 0x4, placa la 99 % la 02:41, apoi tăcere (cauza după OS: P6-444).
  Verdict PARȚIAL: nicio gardă văzută, regula NEDECLANȘATĂ → C-197 rămâne pentru noaptea repetată (`61c14bd`); predicțiile 1–3
  NEDECISE; pasul mediu din ceas 67,25…72,40 ms (în ±5 %, nedecis la ±1 %). Regula pentru `antrenare punct-513` scrisă înaintea
  cifrei (400000 din 400000 → predicția 1 DA; altfel nedecis); predicția mea: 400 000 — 85 %. Cod: `parse_point_513`,
  `night_no_guard`, `mean_step_bounds_us`, `within_permille`, `parse_progress_rows`, `median_window_step_us` (adăugate), T464 6/6
  PASS (CALCUL); T462 / T463 PASS; biblioteca `nvidia-ga104` 621 PASS; fmt; clippy `-D warnings` (lib + T463 + T464); build
  `x86_64-unknown-none` PASS. Propunerea OS completată (punctul 3: contoarele C-197 în rândul `pe parcurs`). NOT TESTED pe placă.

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

## 9. Următorul pas

Nr. 10 (3.8): verdictul nopții 13→14 cu `c198_noapte::judge(…, 6)` (și C-197 cu `c197_verdict`, încetinirea cu `c197_lent::judge`), când raportul întreg e în hub;
apoi câte un verdict pe noapte până la 7. Nr. 7 (1.4): verdictul probei OS de 200 de pași cu `c198_lot::judge`. Nr. 9 (2.4):
proba A/B cu `c198_ecran::judge`, când OS-ul o face (notele în hub: `integrare/cyber-gpu/C-198/`). Nr. 8 așteaptă 1.6; nr. 4 OS-ul; nr. 5 tag-ul (centrul). F7: Adrian / centrul.
