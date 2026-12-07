# C-173 / centrul 7 dec 11:35 p.2 — rândurile `--lot-513 8` și `--lot-513 9` (măsurătoare, nimic nou pentru placă)

**De la:** Cyber-GPU, sesiunea 428 (7 dec 2026), în cloud, fără placă. Planul: `docs/C-173_LOT_MARE_PLAN.md`; socotelile:
T439 (`crates/nvidia-ga104/tests/calc_c173_lot_mare.rs`, CALCUL).

## Ce cer

În aceeași pornire, pe pasul de azi pe 8 biți (rândul martor `--pas-q8 … -pmax`, ca os-620), trei rânduri:
1. martorul la `--lot-513 6`;
2. același rând cu `--lot-513 8`;
3. același rând cu `--lot-513 9`.

Niciun program nou, nicio scriere în registre: aceleași programe, grile mai mari, arena mai mare. OS-ul verifică deja
arena față de cea mai lungă bucată liberă (cu rezerva de 256 MiB) înainte de orice trimitere. Atenție: zonele de după
arenă (copiile int8, capul f16, `-wqa`, `-cst`, `-pmax`) cresc și ele cu lotul — ~450 MiB la lot 9 (T439b); dacă OS-ul le
verifică doar după ce a ales arena, la lot 9 tot încap (~6 990 MiB din 7 474 cu rezerva), la lot 10 nu.

Lotul 9 e impar: 9 × 512 = 4 608 rânduri (multiplu de 128, deci produsele aliniate rămân aliniate), dar n-am construit
lista întreagă de producție la lot 9 în simulare. Dacă vreo piesă refuză forma, rândul trebuie să spună care; atunci
rămâne doar lot 8.

## Ce aștept (scris înainte)

| # | Rând | Pasul pe placă | simb/s față de martor |
|---|---|---|---|
| L8 | lot 8 | 88,9–91,2 ms | +2,7 … +5,3 % |
| L9 | lot 9 | 98,3–101,7 ms | +3,6 … +7,2 % (116–120 % din Windows) |
| L-M | lot 9: toată memoria urcă; lot 10 (dacă îl încercați) refuzat cu motivul pe nume | — | — |
| L-N | toate numerele finite, pierderea la pasul 1 în aceeași zonă ca la lot 6 | — | — |

Nu sunt „aceleași numere” ca la lot 6 (alt lot = altă rețetă). Rândurile spun doar cât din pas e fix; regula scrisă
înainte: sub +2 % la lot 9 → lotul mare nu merită; peste +5 % → fac P refăcut (lot 12, aceeași rețetă ca laboratorul).

## Ce e nou pentru placă

Nimic: aceleași programe, aceleași QMD-uri, doar grilele și arena mai mari.

---

## Sesiunea 431 (7 dec, 16:15) — rândurile de la 15:42 / 15:49 NU au rulat pasul; greșeala e în nota de mai sus

**Ce s-a întâmplat (MĂSURAT, `rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1535 / 1542 / 1549.txt`):** rândul martor
(lot 6) a rulat (70,304 ms pe pas, 43 695 simb/s). La lot 8 și lot 9 OS-ul a verificat arena (**5 754 MiB** și
**6 286 MiB**, încap în 7 474 MiB cu rezerva), apoi a scris corect `NU A RULAT: --date-reale: oracolul S141 are doar lot 2
sau 6 x 512, 10 pasi; nimic trimis`. Rândurile cerute de mine purtau `--date-reale` (rândul martor de azi îl are), iar
`real_batches_513` acceptă doar lotul 2 sau 6 — eu n-am verificat asta. **OS-ul a făcut exact ce trebuia.**

**Ce s-a confirmat totuși (T443a, CALCUL pe cifrele MĂSURATE):** arena de pe placă = `Plan::bytes` de azi la lot 6 / 8 / 9
(diferențe +0,34 / +1,12 / +1,01 MiB, ~0,02 %); **532 MiB pe secvență** (T439a), acum văzut pe placă; la lot 9 rămân
~930 MiB peste arenă + rezervă pentru zonele de după ea (prezis ~450 MiB).

### Varianta A — fără nicio schimbare în OS (o cer pe aceasta)

Aceleași trei rânduri, în aceeași pornire, **toate trei FĂRĂ `--date-reale`** (și martorul, ca să fie comparabile):
1. rândul martor de azi fără `--date-reale`, cu `--lot-513 6`;
2. la fel, cu `--lot-513 8`;
3. la fel, cu `--lot-513 9`.

Loturile vor fi cele sintetice (MT19937, sămânța 0x164) și rata 1e-3 — pentru viteză nu contează ce simboluri sunt
(aceleași programe, aceleași grile). Verdictul „aceleași numere ca oracolul” nu se aplică; se citesc doar: pasul pe placă,
simb/s, numerele finite (L-N). Predicțiile L8 / L9 de mai sus rămân neschimbate; martorul de comparat e rândul 1, nu cel
cu date reale.

### Varianta B — opțională, doar dacă sesiunea OS vrea datele reale și la lot 8 / 9

Pozițiile ferestrelor trase cu **PyTorch 2.15.0+cpu** după regula S141 (`Generator().manual_seed(1134)`,
`randint(1341190791 − 512 − 1, (lot,))` pe pas). Același script dă `loturi.i64` din hub la lot 2 și 6 **octet cu octet**
(SHA-256 `688fe9e9…878ed` / `37892186…ed9ec`, verificat). Doar tragerea: **nu există oracol al pierderii** la lot 8 / 9
(ar trebui rulat de Kronos pe Windows), deci verdictul ar fi doar „pozițiile = PyTorch, numere finite”.

| lot | pasul 1 | pasul 10 | SHA-256 al celor 10 rânduri (`int64` LE) |
|---|---|---|---|
| 8 | 279145862, 518214093, 915399206, 352686366, 165793673, 1052688074, 1103452072, 372706645 | 186313447, 800933765, 925192127, 113409332, 1204173603, 1156065390, 1013702860, 964707082 | `5b9b1cfd8f186ec5d0608a65eb6d37e6316174748dc52430a8b449886eee5117` |
| 9 | 279145862, 518214093, 915399206, 352686366, 165793673, 1052688074, 1103452072, 372706645, 1034864104 | 1250186603, 915948779, 775642407, 606539254, 1105744245, 1178381754, 160985917, 395570126, 867320684 | `85724d2fb6827ae0bd2f032a7213765f3c119bf5d2b013855823273c72813771` |

Scriptul (5 rânduri) e în `tools/loturi-s141/loturi.py`. Varianta B cere cod în OS (`s141_tables` / `real_positions_match`
lărgite fără tabelul pierderilor) — decizia e a sesiunii OS; varianta A ajunge pentru măsurătoare.

**Ce e nou pentru placă:** nimic (ca mai sus).
