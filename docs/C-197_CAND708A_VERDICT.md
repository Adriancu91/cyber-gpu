# C-197 — verdictul G1…G3 pe proba `cand-708a` (lista liberă, P6-470) + cauza și partea noastră reparată

Sesiunea 462 (15 dec 2026, 09:06–, cloud, fără placă). G1…G3 au fost scrise ÎNAINTEA probei, în
`docs/C-197_CAND691C_VERDICT.md` §4 (sesiunea 460, `7c0358e`). Aici doar le citesc; pragurile sunt neschimbate.

## 1. Ce s-a rulat (MĂSURAT, pe placă)

- `cand-708a` = OS `a2cb3b9` (P6-470 + P6-471, rev-ul `cyber-gpu` `31c1349`), pornit de centru pe 15 dec la 06:13; al doilea
  test din aceeași pornire: `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000`. 20 000 / 20 000, `TRECE`.
- Raportul: hub `rezultate/os-automat/2026-12-15/ciclu-auto-20261215-0657.txt` (sha256
  `ce659b55cce27ca247a705f497aa2566820515e497249077369904a7636fd0b4`); rândurile folosite sunt copiate neschimbate în
  `crates/nvidia-ga104/tests/date/c197_cand708a_os_1215_0657.txt`. Citirea: `c197_scurgere::judge`, `g1`, `g2` (T472).

## 2. Verdictul

| Regula (scrisă înainte) | Cifra (MĂSURAT) | Verdict | Predicția mea |
|---|---|---|---|
| **G1** pregătirea, ultimul sfert ≤ 105 % din primul | 10 456 → 12 028 µs = **115,0 %** | **NU** | DA 85 % — **greșită** |
| **G2** pregătirea, primul sfert ≤ 7,8 ms | **10,46 ms** | **NU** | DA 70 % — **greșită** |
| **G3** R-S1 și R-S2 rămân DA | heap 766 → 774 MiB; pasul 70 514 → 70 505 µs | **DA** | DA 90 % — împlinită |

- **Urmarea** (regula C-201 p.3 §4, `c201_k1::gate_for_night`): G1 = NU → sfatul meu pentru **noaptea 1.7 e „NU ÎNCĂ”**, până
  trece o probă cu lista liberă rezolvată. Regula nu oprește rularea 1.6 (2 h); ordinea o hotărăște centrul.
- Cinstit: creșterea e mai mică decât la `cand-691c` (145,7 %), iar pasul întreg nu se mișcă (placa ascunde pregătirea).

## 3. Cauza (cod citit + numărat pe gazdă; CALCUL)

P6-470 servește repede doar blocurile de **cel mult 4 KiB**. Am numărat pe gazdă (T473, alocator care numără) ce cere crate-ul
nostru la pregătirea unui pas #513 (lot 6, lanțul implicit cu v10 + cap + `-wqa -cst -pmax`): **457 de blocuri peste 4 KiB pe
pas**. Cele mai multe erau ale noastre fără rost: `q8_train::Plan::job_launches*` făcea câte un bloc de ~11 KiB pentru fiecare
produs (144 pe plan), iar pasul OS-ului cheamă `q8_train::plan` de două ori (pentru v10 și pentru 8 biți).

Se leagă cu cifrele de pe placă. În `mem/heap.rs`, o cerere mare parcurge lista de trei ori: căutarea, punerea restului
înapoi (`hint` tocmai golit → de la capăt) și eliberarea (tot de la capăt). Nodurile MĂSURATE / 457 / blocurile libere:

| Rulare (15 dec) | noduri pe pas | blocuri libere | treceri prin listă pe cerere |
|---|---|---|---|
| 06:26, 2 000 de pași, primul sfert | 148 459 | ~113 | 2,9 |
| 06:57, primul sfert | 893 292 | 662 (înainte de pași) | 3,0 |
| 06:57, ultimul sfert | 1 036 917 | 737 (după pași) | 3,1 |

Deci numărul de cereri mari e același, iar ce crește e lungimea listei (al doilea test al pornirii începe cu 662 de blocuri, nu
cu ~113). Rămâne o deducție: pe placă nu s-au numărat cererile pe mărimi.

## 4. Partea noastră, reparată

`job_launches`, `job_launches_dy_cm`, `job_launches_dyx` scriu acum într-un singur bloc refolosit (`*_into`, interne); funcțiile
publice au rămas la fel. **457 → 53 de blocuri mari pe pas** (cele două planuri: 302 → 16). Zona împachetată și lista de QMD-uri
sunt **aceiași octeți** ca la `7b56d7e` (SHA-256 fixate în T473) → la placă nu ajunge nimic nou.

Cele 53 rămase (lista pasului, zona, tabelele: 8 KiB – ~1 MiB) parcurg în continuare lista OS-ului: reparația alocatorului
(P6-477) rămâne necesară; a noastră doar îi scade munca.

## 5. Predicții pentru următoarea probă (scrise ÎNAINTE; aceeași comandă, al doilea test al pornirii, rev-ul nou)

Aceeași citire pe sferturi. CALCUL: nodurile × 53 / 457; pregătirea pe dreapta celor două rulări din 15 dec (~8,4 ns pe nod,
~2,9 ms fără noduri).
- **H1** nodurile, primul sfert ≤ 200 000 pe pas (calculat ~104 000 fără P6-477). DA 80 %.
- **H2** pregătirea, primul sfert ≤ 5,5 ms (calculat ~3,8). DA 80 %.
- **G1** rămâne regula pentru noapte, neschimbată (≤ 105 %). DA 70 % doar cu rev-ul nou; DA 85 % și cu P6-477.
- **G3** (R-S1, R-S2) DA 90 %. Pasul întreg nu se schimbă (70,5 ms ± 1 %): placa îl hotărăște. DA 85 %.

## 6. Cod și teste

- `q8_train` (intern), `c197_scurgere::{g1, g2, G1_MAX_PERMILLE, G2_MAX_US}` (adăugate). Interfața publică: doar adăugiri.
- T472 (`calc_c197_cand708a.rs`) 3 / 3, T473 (`calc_c197_alocari_pas.rs`) 1 / 1: CALCUL pe gazdă. Nimic de aici nu a rulat pe placă.
