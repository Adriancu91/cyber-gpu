# C-210 M-1 p. 1 — starea de antrenare în RAM, ca să încapă pe 8 GB un model de ≥ 196 de milioane de parametri

Sesiunea Cyber-GPU 482, 23 dec 2026, de la 09:14 (ora României), în cloud, **FĂRĂ placă**. Comanda: **C-210** (Adrian, 23 dec 09:06
„Da”, prin centru); pragurile probei sunt ale centrului, scrise dinainte în hub: `studiu/2026-12-23_programul-x10/PROBE-1.md` (M-1a,
M-1b, M-1c — nu le schimbăm). Partea noastră (pasul 1): varianta „starea în RAM” în `model_mare`, **în SIMULARE și oprită implicit**,
mecanismul ales și de ce. Testul nou: **T498** (`crates/nvidia-ga104/tests/sim_c210_starea_in_ram.rs`). Nimic de aici n-a rulat pe placă.

## 1. Ce e „starea de antrenare” și cât ocupă (CALCUL)

AdamW ține pentru fiecare greutate două numere f32: media gradientului (`m`) și media pătratelor lui (`v`) = 8 octeți pe greutate.
Azi stau pe placă, lângă greutăți (`w`), gradient (`g`) și suma loturilor (`acc`). Le folosește **doar** ultima lansare a pasului
(`opt_step`), o dată pe pasul lui Kronos (după cele 24 de ferestre).

| Forma | Greutăți | m + v pe placă | Ce spune `model_mare` azi (3 × 8, zonele comune, m, v pe placă) |
|---|---|---|---|
| 12 × 768 (Kronos de azi) | 98 032 128 | 748 MiB | INCAPE |
| 24 × 768 | 183 086 592 | 1 397 MiB | LA LIMITĂ (+341 MiB) |
| **26 × 768** | **197 262 336** | **1 505 MiB** | (peste 24 de straturi: nu era primit) |

**De știut pentru prag:** „≥ 196 de milioane” cere **26 de straturi** (197,3 M = 2,01 × 98,0 M); 24 de straturi au doar 183,1 M. Deci
forma mare a probei e **26 × 768** (nu 24 × 768, cum scrie „ce cred eu dinainte” al centrului — pragul M-1c rămâne neschimbat).

## 2. Mecanismul ales și de ce

Ordinea centrului: (1) actualizare la fiecare N pași adunați, cu starea în RAM; (2) starea pe 8 sau 16 biți pe placă; (3) actualizare
pe rând, pe straturi.

- **Aleg (1), în forma „o actualizare pe pasul lui Kronos, strat cu strat”** — adică (1) cu (3) în el: cele N = 4 sau 8 micro-loturi se
  adună pe placă, ca azi (`Accum`, zonele comune C-205), iar la sfârșit, pentru fiecare bucată (tabelele; fiecare strat; LN-ul final),
  motorul de copiere aduce starea din RAM într-un loc mic pe placă, `opt_step` lucrează pe bucată, starea se întoarce în RAM. Bucățile
  și copierile există din C-157 (`adam_ram`, T193, SIMULARE); **lipsea pasul lui Kronos** (pasul mixt pe 16 biți cu adunarea loturilor),
  care refuza un plan cu m, v în RAM. Asta adăugăm acum.
- **De ce (1) întâi:** starea rămâne f32 și `opt_step` lucrează element cu element → **aceiași biți** ca azi (M-1a nu are de ce să se
  miște); niciun program nou pe placă (aceleași `opt_step`, `vadd`, copierile motorului deja trimise plăcii în os-* `ram_vram`).
- **(2) nu acum:** cere un program nou (`opt_step` cu m, v pe 8 / 16 biți), deci biți noi și o probă nouă pe placă; „Adam bf16” e și în
  lista parcată (SG-8). Rămâne pasul următor dacă (1) iese „încape, dar scump” în ambele forme de mai jos.
- **Prețul lui (1):** la fiecare pas al lui Kronos starea trece de două ori prin legătura PCIe (MĂSURAT pe placă, sesiunea 207, slotul
  x16: sus **12,4 GB/s**, jos **13,5 GB/s**). La 12 × 768: 784 MB sus + 784 MB jos ≈ **121 ms** la un pas de 273 ms → ~69 % din viteză:
  sub pragul M-1b (75 %). De aceea dau **două forme** ale lui (1), amândouă cu aceiași biți:
  - **MV** — `m` și `v` în RAM: economisește 8 octeți pe greutate, costă ~121 ms pe pas la 12 × 768;
  - **V** — doar `v` în RAM, `m` rămâne pe placă: economisește 4 octeți pe greutate, costă **jumătate** (~61 ms → ~82 %).

## 3. Ce adăugăm (doar adăugări; drumul de azi nu se schimbă)

- `Plan::new_mv_ram` (planul simplu al probelor mici, fără m, v pe placă; perechea lui `Plan::new_tiles3_mv_ram`) și
  `Plan::step_mixed_accum_until_opt` — pasul mixt cu adunare **fără** ultima lansare (`opt:pas`), plus argumentele ei cu m, v = 0
  (ca `step_until_opt` din C-157, dar pentru pasul lui Kronos). Merge pe orice plan.
- `grad_accum::Accum::new_ram` (adunarea pe un plan cu m, v în RAM) și `Accum::micro_mixed_shared_ram` — micro-lotul i, ca
  `micro_mixed_shared`; la ultimul micro-lot dă și argumentele optimizatorului, pe care `adam_ram` le împarte pe bucăți.
- `adam_ram::RamV` + `encode_opt_v` (forma V: doar `v` urcă și coboară; `m` pe placă, în zona de după `acc`) și `encode_opt` (forma MV,
  doar optimizatorul, fără lansările dinainte — pasul mixt urcă separat, ca azi).
- `model_mare`: `State` (pe placă / V / MV), `check_shape_state` (cu starea în RAM până la 28 de straturi; pe placă tot 24),
  `budget_state`, `step_us_state` (pasul + legătura, DEDUS din cifrele MĂSURATE de mai sus, fără suprapunere), `choose_state`.
- **Oprit implicit:** nimic din drumul de azi nu cheamă ce e nou; OS-ul îl leagă doar sub o opțiune de probă nouă, oprită implicit.

## 4. Predicțiile R1–R6 (scrise ÎNAINTEA codului; nu se schimbă după cifre)

Forma mini a SIMULĂRII = cea din T495 (vocabular 16 384, context 32, E 64, 4 capete, lot 2 × 32, AdamW, S = 1024).

| Nr. | Ce | Regula | Predicția |
|---|---|---|---|
| R1 | MV = azi, la bit | 2 straturi, n = 4 și 8, 2 pași, planurile `Plain` și `Fused`, zonele comune: pierderile, normele, greutățile, `acc` și m, v (din RAM față de cele de pe placă) identice la bit | DA, 85 % |
| R2 | V = azi, la bit | la fel, n = 4, `m` de pe placă și `v` din RAM identice cu cele de azi | DA, 80 % |
| R3 | listele și ordinea | până la tăietură aceleași lansări ca azi la toate micro-loturile; la ultimul: azi minus `opt:pas`, plus L + 2 bucăți; fiecare bucată: copierea sus înainte de lansare, copierea jos după; greșeli plantate prinse (o copiere jos pierdută, o bucată sărită) | DA, 85 % |
| R4 | memoria (CALCUL / DEDUS), la liberul MĂSURAT 7 474 MiB | 12 × 768 6 × 4 comune: MV câștigă 620 … 680 MiB, V 300 … 350 față de „pe placă”; **26 × 768 3 × 8 comune**: pe placă NU ÎNCAPE (−250 … −100), V +450 … +600, MV +1 150 … +1 300 | DA, 80 % |
| R5 | pasul (DEDUS, fără suprapunere) | 12 × 768 6 × 4: MV +115 … +127 ms (raport 0,66 … 0,72); V +58 … +64 ms (0,79 … 0,85) | DA, 85 % |
| R6 | poarta | `check_shape_state`: pe placă 25 de straturi refuzat, în RAM 26 și 28 primite, 29 refuzat, E 1024 refuzat; `choose_state(26)` = 3 × 8 cu MV; `choose_state(12)` = 6 × 4 pe placă | DA, 85 % |

## 5. Ce cred eu dinainte despre proba de pe placă (M-1, pragurile centrului; doar predicție)

- **Toleranța noastră pentru M-1a, mai strictă** (o cere PROBE-1: „dacă Cyber-GPU are o toleranță mai strictă, o scrie înainte”):
  starea rămâne f32 și programele sunt aceleași, deci **pierderea după 200 de pași trebuie să fie identică cu referința la toate
  cifrele din raportul OS (|Δ| ≤ 1e-5)**, la ambele forme. Orice abatere mai mare = greșeală de ordine între copiere și calcul → se
  oprește (ca la M-1a).
- **M-1a:** trece la MV și la V (90 %).
- **M-1b:** **MV pică** (~69 %, banda 66–72 %); **V trece** (~82 %, banda 79–85 %) — 75 %.
- **M-1c:** 26 × 768 la 3 × 8 cu zonele comune și MV: ~1,2 GiB liberi, pierderea în scădere → trece (80 %). Cu V: la limită (~0,5 GiB),
  trece probabil (60 %). Pasul DEDUS la 26 × 768: vezi tabelul din §6.
- Verdictul pe care îl aștept: **„încape ×2” cu forma V** (M-1a, M-1b, M-1c la V) — 55 %; altfel „încape, dar scump” (MV) și mecanismul (2).

## 6. Rezultatul (după rulare)

`cargo test --release -p nvidia-ga104 --test sim_c210_starea_in_ram -- --nocapture` (sesiunea 482, 23 dec, ~222 s): **6 / 6 PASS**.
Pe drum: pasul mixt pe un plan fără m, v se rupea la construirea lansării `opt:pas` (m = 0 refuzat), iar o trimitere doar cu bucățile
optimizatorului e refuzată de `encode_sequence_fresh` („secvență fără lansări”) → lista se oprește acum înaintea lui `opt:pas`, iar
ultimul micro-lot și bucățile pleacă **într-o singură trimitere** (`encode_step` / `encode_step_v`), cum le-ar trimite și OS-ul.

| Nr. | Rezultat | Predicția |
|---|---|---|
| R1 | **DA** (SIMULARE) — MV, n = 4 și 8, 2 pași, `Plain` și `Fused`: pierderile, normele, greutățile, `acc`, m și v identice la bit cu azi | împlinită |
| R2 | **DA** (SIMULARE) — V, n = 4, 2 pași, ambele planuri: identice la bit (m de pe placă, v din RAM) | împlinită |
| R3 | **DA** — până la tăietură listele de azi; ultimul micro-lot = azi minus `opt:pas`; ordinea fiecărei bucăți (v sus, înregistrarea, așteptarea, lansarea, înregistrarea, v jos); greșelile plantate (bucată repetată, copiere jos pierdută) prinse la MV și la V; refuzurile | împlinită |
| R4 | **DA** (CALCUL / DEDUS) — 12 × 768 6 × 4: V +324, MV +649 MiB față de azi; 26 × 768 3 × 8: pe placă −179, **V +523, MV +1 226 MiB**; RAM: V 752, MV 1 504 MiB | împlinită |
| R5 | **DA** (DEDUS) — 12 × 768 6 × 4: pasul 275,3 ms; V +60,7 ms (**0,819**), MV +121,3 ms (**0,694**) | împlinită |
| R6 | **NU, în parte** — poarta exact ca în predicție; dar `choose_state(26)` dă **V** la 3 × 8 (+523 MiB ≥ 512, pasul mai scurt), nu MV. Regula (cel mai scurt pas dintre formele care INCAPE, banda de 512 MiB din C-209) e cea scrisă înaintea codului; predicția mea n-a socotit că V trece de bandă cu 11 MiB | ratată |

Tabelul formelor mari (la liberul MĂSURAT 7 474 MiB; pasul DEDUS, fără suprapunere; 3 × 8, zonele comune):

| Straturi | Greutăți | Starea | Marja (MiB) | Verdict | Pasul |
|---|---|---|---|---|---|
| 24 | 183,1 M | pe placă | +341 | LA LIMITĂ | ~597 ms |
| 24 | 183,1 M | V | +990 | INCAPE | ~711 ms |
| **26** | **197,3 M** | **V** | **+523** | **INCAPE (la 11 MiB de bandă)** | **~766 ms** |
| **26** | **197,3 M** | **MV** | **+1 226** | **INCAPE** | **~888 ms** |
| 28 | 211,4 M | V | +56 | LA LIMITĂ | ~822 ms |
| 28 | 211,4 M | MV | +813 | INCAPE | ~952 ms |

**Ce înseamnă:** în SIMULARE, starea în RAM dă **aceiași biți** ca azi, în ambele forme. Un Kronos de 2 × (26 de straturi, 197 M) încape
pe 8 GB cu starea în RAM: cu MV larg (+1,2 GiB), cu V la limită (+0,5 GiB). Prețul (DEDUS): la 12 × 768, V ~82 % din viteză, MV ~69 %.
Pe placă: NOT TESTED.

## 7. Ce cer pentru proba scurtă (pentru OS și centru; ≤ 30 min de placă)

Un pachet de măsurătoare (DECIZII 10: martorul + cel mult 2 variante), toate la 6 × 4 cu zonele comune, 200 de pași, aceleași date și
aceeași sămânță: (1) **12 × 768, starea pe placă** (referința); (2) **12 × 768, V**; (3) **12 × 768, MV**; apoi (4) **26 × 768 la 3 × 8**
cu forma pe care o dă `choose_state` (V), și cu MV doar dacă (4) iese sub 300 MiB liberi. Timpul DEDUS: ~4 × 1–3 min + pornirile.
Rândul de raport: simboluri pe secundă, pierderea la pasul 200 (toate cifrele), memoria liberă pe placă după arenă, ms pe pas.
