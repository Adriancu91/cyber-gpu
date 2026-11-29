# C-168 p.3 — treapta de 100 KiB a memoriei comune pentru `mm_tc_v9` (propunerea și predicțiile, sesiunea 298, 29 nov 2026)

Stare: **PROPUNERE, scrisă înainte de cod.** Nimic din ce e aici nu e trimis la placă. Codul (pașii 1–2 din §5) e doar adăugare și
rămâne oprit implicit; pe placă intră doar prin proba OS-ului, după comparația os-517 (`--mm-tc-v9`, nota P3h).

## 1. De ce

`docs/C-168_P3_V9_LISTARE.md` (X2) a arătat: la treapta de azi (64 KiB din cei 128 KiB de L1 + memorie comună ai unui SM), memoria
comună lasă **2 blocuri pe SM la `mm_tc_v9n`** (30 720 B pe bloc) și **1 la `mm_tc_v9`** (40 960 B), deși registrele ar lăsa 3 / 2.
`mm_tc_v8n`, pe care îl înlocuiește, are 3. În pasul #513 lot 6 toate cele 86 de înmulțiri `mm_tc_v8n` ar trece pe `mm_tc_v9n`
(`docs/C-168_P3_V9_IN_PAS.md`, Y3) — deci, dacă v9n pierde la proba os-517, motivul cel mai probabil e ocuparea (8 grupuri de 32 de fire
pe SM în loc de 12), iar leacul e o treaptă mai mare.

## 2. Ce spun sursele publice (doar ca specificație)

- **Ghidul de programare CUDA (NVIDIA, public), tabelul capabilității 8.6:** memoria comună pe SM se alege dintre 0, 8, 16, 32, 64 și
  **100 KiB**; cel mult 99 KiB pe bloc; „1 KiB pe bloc rezervat” pe 8.x (de aceea modelul nostru socotește ambele cazuri, `Reserve`).
- **Antetele NVIDIA (MIT), QMD V03_00:** câmpurile `MIN_` / `MAX_` / `TARGET_SM_CONFIG_SHARED_MEM_SIZE` — le scriem deja la fiecare
  lansare (`qmd::encode_with_shared`, `encode_with_sm_config`).
- **Mesa NAK (MIT), `gv100_sm_config_smem_size`:** unitatea = KiB / 4 + 1, dar se oprește la 96 KiB (treapta lui Volta) și NVK nu
  cere niciodată peste 48 KiB pe bloc; de aceea `SM_CONFIG_STEPS` are azi doar 8/16/32/64 KiB, iar `MAX` = 17 (64 KiB).
- **tinygrad (MIT), `tinygrad/runtime/ops_nv.py`, QMD V03 (plăcile Ampere / Ada), citit pe 29 nov 2026 la commit-ul `d57b3ec`:**
  treptele alese sunt 32 / 64 / **100** KiB, unitatea tot KiB / 4 + 1 (100 KiB → **26 = 0x1a**), `MIN = TARGET =` treapta, iar
  `MAX = 0x1a` la **fiecare** lansare. tinygrad rulează așa pe plăcile RTX 30xx — dovada publică cea mai bună că valoarea 26 e primită de
  GA10x. Nu e dovadă pe placa noastră: o dă doar proba (Z4).

Nimic copiat: doar valorile câmpurilor și regula unității; codul nostru e scris de noi (rândul nou în `docs/PROVENANCE.md`).

## 3. Socoteala ocupării (CALCUL, modelul `occupancy::blocks_per_sm`, SM 8.6)

| Program | fire / bloc | registre | memorie comună / bloc | blocuri la 64 KiB (R0 / R1) | blocuri la 100 KiB (R0 / R1) | după registre |
|---|---|---|---|---|---|---|
| `mm_tc_v9n` (`_nn` / `_nt` / `_tn`) | 128 | 168 / 160 / 160 | 30 720 B | 2 / 2 | **3 / 3** (102 400 / 30 720 = 3,3; / 31 744 = 3,2) | 3 |
| `mm_tc_v9` `_nt` / `_tn` | 256 | 128 | 40 960 B | 1 / 1 | **2 / 2** (2,5 / 2,4) | 2 |
| `mm_tc_v9` `_nn` | 256 | 136 | 40 960 B | 1 / 1 | 1 / 1 (registrele) | 1 |
| `mm_tc_v8n` (azi în pas, martor) | 128 | 144 | ≤ 20 KiB | 3 | 3 (registrele) | 3 |

Grupuri de 32 de fire pe SM: v9n 8 → **12** (= v8n), v9 `_nt` / `_tn` 8 → **16**. Niciun program al pasului nu pierde blocuri la o
treaptă mai mare (blocurile după memoria comună doar cresc); ce pierde e **L1**: 128 − 100 = **28 KiB** în loc de 64 KiB pe SM
(cifra de 128 KiB: documentația publică NVIDIA a arhitecturii Ampere GA10x).

## 4. Predicțiile (scrise ÎNAINTE de cod)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| Z1 | CALCUL | funcția nouă (`encode_with_sm_config_ga10x`, doar adăugare) la 8 / 16 / 32 / 64 KiB scoate **aceiași octeți** ca `encode_with_sm_config`, pentru toate programele de azi; la 100 KiB diferă doar cele 3 câmpuri `*_SM_CONFIG_SHARED_MEM_SIZE` (26 / 26 / 26) | 95 % |
| Z2 | CALCUL | modelul: v9n 2 → 3, v9 `_nt` / `_tn` 1 → 2, v9 `_nn` 1 → 1, la ambele rezerve; în lista #513 lot 6 nicio lansare nu are mai puține blocuri ca la 64 KiB | 95 % |
| Z3 | SIMULARE | pasul #513 lot 2 / 6 cu toate QMD-urile la 100 KiB: aceiași biți (treapta nu schimbă aritmetica); `gpu-sim` refuză treptele care nu sunt în listă | 95 % |
| Z4 | placa | placa primește `MIN = TARGET = MAX = 26` fără eroare / blocaj de canal; aceiași biți ca la 64 KiB pe toate seturile probei | 85 % |
| Z5 | placa | v9n pe qkv / dX / dW lot 6: la 100 KiB **−10…−25 %** din timpul de la 64 KiB **dacă** os-517 arată v9n mai lent ca v8n; dacă v9n e deja ≥ v8n la 64 KiB, câștigul e mai mic (0…−10 %). Sub −3 % în primul caz = ocuparea nu era frâna (atunci următorul candidat: așteptarea citirilor, proba de diagnostic din `docs/C-168_OS500_V8.md` §4) | 40 % |
| Z6 | placa | restul programelor pasului (atenția, LayerNorm, `colsum`, cozile) la 100 KiB: în **±3 %** față de 64 KiB, deși L1 scade la 28 KiB (ele citesc puțin și o dată); peste +5 % pe vreunul = L1 conta → treapta de 100 KiB doar pe lansările v9 | 55 % |
| Z7 | placa, pasul lot 6 | față de pasul cu v9 la 64 KiB (rândul P3i): încă −(0,10…0,25) × timpul celor 86 de lansări v9n, adică **−5…−13 ms** dacă ele au ~50 ms ca v8n azi | 35 % |

## 5. Ordinea pașilor (fiecare cu testul lui)

1. **Cod, doar adăugări, oprit implicit:** `qmd::SM_CONFIG_STEPS_GA10X` (8/16/32/64/100 KiB), `qmd::sm_config_units_ga10x` (exact
   KiB / 4 + 1), `ComputeQmd::encode_with_sm_config_ga10x` (la 100 KiB și `MAX` = 26); `SM_CONFIG_STEPS`, `sm_config_shared_units` și
   `encode_with_sm_config` rămân neschimbate (OS-ul se leagă de ele). Teste: Z1, Z2.
2. **SIMULARE:** `gpu-sim` primește treapta nouă; pasul #513 lot 2 / 6 cu QMD-urile la 100 KiB → Z3.
3. **Nota pentru OS (PREDARE), după os-517:** proba `--mm-tc-v9 --treapta-100k` (v9n / v9 la 64 și la 100 KiB, aceleași seturi,
   biții + timpii) → Z4, Z5; abia apoi rândul pasului → Z6, Z7. Nou pentru placă: o singură valoare nouă (26) în trei câmpuri pe care
   le scriem deja; nicio scriere în registre, niciun firmware.

Riscuri: (a) placa poate cere un SM gol ca să schimbe treapta — de aceea propun **o singură treaptă pe tot pasul** (ca în C-165), nu
alternanță 64 / 100; (b) treapta mai mare scade L1 și poate încetini citirile altor programe (Z6); (c) dacă os-517 arată că v9n câștigă
deja la 64 KiB, treapta de 100 KiB e un câștig în plus, nu o condiție — ordinea rămâne: întâi pasul cu v9 (P3i), apoi treapta.
