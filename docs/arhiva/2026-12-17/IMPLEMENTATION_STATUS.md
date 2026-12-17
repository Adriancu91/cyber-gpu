Istoria până la 2026-12-08: `docs/arhiva/2026-12-08/IMPLEMENTATION_STATUS.md` (sesiunile 1–445, întregi, 9 871 de rânduri);
versiunea întreagă din 14 dec (sesiunile 445–458): `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md`;
versiunea întreagă din 15 dec (sesiunile 453–463): `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md`.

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
- CI pe `g0-g2-fundatie`: **verde la `f402f73`** (stable + nightly, citit 17 dec 00:06).
- De știut: clippy 1.97 local găsește `needless_range_loop` în `tests/sim_c183_g2_patch_step.rs:342` (fișier neatins; CI-ul e verde).

## 8. Ultimele sesiuni (cele mai noi jos)

- **445–452** (8–13 dec): întregi în `docs/arhiva/2026-12-14/IMPLEMENTATION_STATUS.md` (curățenia C-192, F7 PICĂ, 0x20 / C-197,
  verdictele 3A bis, P6-442, treapta 4).
- **453–458** (13–14 dec): întregi în `docs/arhiva/2026-12-15/IMPLEMENTATION_STATUS.md` (treapta 4 P1 DA; C-198 1.4 `c198_lot`, 2.4
  `c198_ecran`, 3.8 `c198_noapte`; copiile în hub; noaptea 13→14 `c197_lent`).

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

## 9. Următorul pas

G1 din proba F (20 000 de pași, rev-ul `5cfb7fa`, planificată de centru pe 17 dec) → sfatul pentru 1.7 (azi: NEDECIS). Nr. 9 (2.4): proba
repetată (`cand-708f`), aceeași regulă. Cele două citiri cerute centrului (jurnalul de pe discul propriu, `chkdsk` fără reparare). Nr. 8
așteaptă 1.6 încheiat; nr. 4 OS-ul; nr. 5 tag-ul (centrul). F7: Adrian / centrul.
