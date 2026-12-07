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
