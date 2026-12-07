# C-173 / centrul 7 dec 11:35, punctul 2 — lotul mai mare pe 8 biți (planul + predicțiile, scrise ÎNAINTE de cod și de rânduri)

**Sesiunea 428, 7 decembrie 2026, ~13:10–14:00 (ora României), în cloud, FĂRĂ placă.** Comanda: `COMENZI.md` din hub,
nota centrului de la 11:35 (C-173 p.2–3, deja aprobate): „(2) Lotul mai mare pe 8 biți (memoria eliberată; acum lotul
6 × 512 folosește sub o treime din placă)”, cu predicția scrisă înainte. Punctul 1 (atenția proprie) a fost dus cât se
poate fără placă în sesiunea 427 (F1, D1 gata de legat). Testul cu toate socotelile: **T439**
(`crates/nvidia-ga104/tests/calc_c173_lot_mare.rs`, CALCUL; mărimile arenei vin din `Plan::bytes`, aceeași funcție pe care
o folosește OS-ul la `--lot-513 N`).

## 1. Memoria: cifra „sub o treime” nu se potrivește

Măsurat în os-620 (martorul de la 10:45): VRAM liber înainte de arenă **7 474 MiB**; arena la lot 6 = **4 689 MiB**
(`Plan::bytes` dă 4 688,7 — T439a), plus zonele de după ea (copiile int8 ale greutăților 181, capul f16 28 + 96, `-wqa` 19,
`-cst` 25, `-pmax` 15, lansările 3 MiB). Împreună **~5,06 GiB din 8 GiB = 62 %** (T439b). Rămân ~2,1 GiB peste rezerva
de 256 MiB — loc pentru câteva secvențe în plus, nu pentru dublu. (Probabil centrul s-a uitat la memoria lui Kronos în
Windows sau la „încărcarea memoriei 72 %” din tablou, care e altceva: cât de ocupată e magistrala, nu cât e plină placa.)

Pe secvență (T439a): arena crește cu **532 MiB**; din ei, **144 MiB** sunt probabilitățile atenției P păstrate pentru
fiecare din cele 12 straturi (12 capete × 512² × 4 B), restul activările. Cu zonele, ~559 MiB pe secvență.

| Lot | Trebuie (cu rezerva) | Încape în 7 474 MiB? |
|---|---|---|
| 6 (azi) | 5 312 MiB | da |
| 8 | 6 431 MiB | da |
| **9** | 6 990 MiB | **da — cel mai mare pe drumul de azi** |
| 10 | 7 549 MiB | nu (lipsesc ~75 MiB) |
| 12 | 8 668 MiB | nu |
| 12 cu **P refăcut** (un singur P comun, refăcut la întoarcere) | 7 083 MiB | **da** (~390 MiB liberi) |
| 13 cu P refăcut | 7 510 MiB | nu |

„P refăcut” e o idee deja scrisă și probată la noi (`docs/C-160_P7_P_RECALCULAT.md`, `Plan::new_p_recalc` / `new_p_only`):
un singur P pentru toate straturile, iar la întoarcere fiecare strat își reface P-ul din `qkv` cu exact programul de la
dus — **aceiași biți**. Economisește 11 × 12 × 512² × 4 B = **132 MiB pe secvență** (T439a). Azi există doar pe drumul
vechi (`attn_p`), nu pe programele rapide `attn_fwd_tc`; aici e lucrul de cod.

FlashAttention întreg (varianta F din sesiunea 427) ar elibera și el ~163 MiB pe secvență, dar dă **alte cifre** → rămâne
la „da”-ul lui Adrian; planul de mai jos nu depinde de el.

## 2. Timpul: cât din pas nu crește cu lotul

Pasul de azi la lot 6: **70 254 µs** (os-620, 494 lansări). Bucățile care nu depind de lot (măsurate): optimizatorul
5 525 µs, copiile int8 ale greutăților 1 624 µs, copia f16 a capului 173 µs = **7 322 µs (10,4 %)**. Peste asta, fiecare
lansare are o parte care nu se împarte pe mai multe secvențe (pornirea, ultimul val neplin). Pe 2 decembrie, același
drum pe 8 biți la lot 2 și lot 6 (aceeași versiune, 827 lansări) a dat partea fixă **~17,5 ms = 20,2 %** din pasul la lot 6
(T439c). Deci azi partea fixă e între **7,3 ms și 14,2 ms**; restul crește în linie cu lotul.

## 3. Predicțiile (scrise înainte de orice rând pe placă)

Simbolurile pe secundă față de martorul de azi (43 727 simb/s pe ceasul plăcii; Windows 39 115):

| # | Ce | Pasul pe placă | Câștig simb/s | Față de Windows | Încredere |
|---|---|---|---|---|---|
| L8 | lot 8, drumul de azi, **niciun cod nou** | 88,9–91,2 ms | **+2,7 … +5,3 %** | 115–118 % | 70 % |
| L9 | lot 9, drumul de azi, **niciun cod nou** | 98,3–101,7 ms | **+3,6 … +7,2 %** | 116–120 % | 70 % |
| L12 | lot 12 cu P refăcut (cod nou, aceiași biți) | 129,2–139,0 ms | **+1,1 … +8,7 %** | 113–122 % | 55 % |
| L-M | memoria: lot 9 urcă tot (arenă 6 285 MiB, zonele ~450), lot 10 e refuzat de verificarea OS sau rămâne fără loc pentru zone | — | — | — | 85 % |
| L-N | numerele: pierderea la pasul 1 finită, în aceeași zonă ca la lot 6 (~1,0 pe datele reale), toate finite, ultima pierdere sub prima nu e garantată în 10 pași (e alt lot, nu aceleași numere) | — | — | — | 90 % |

L12 are banda cea mai largă fiindcă refacerea lui P costă între ~0,5 și 1 × atenția înainte (2,9–5,8 ms pe pas la lot 12).
Față de adunarea de azi (lot 6 × 2, măsurat +2,42 %, dar cu pauzele procesorului încă nelămurite), L12 e mai bun în
cea mai mare parte a benzii și nu are `vadd`-ul și a doua copiere a greutăților.

**Regula scrisă înainte:** dacă L9 iese sub **+2 %**, lotul mare nu merită (partea fixă e mai mică decât cred) și nu mai
fac codul pentru L12. Dacă L9 iese peste +5 %, L12 merită făcut întâi (aceeași rețetă ca laboratorul, vezi §4).

## 4. Rețeta lui Kronos: de ce lotul 12 e ținta, nu 9

Schimbarea lotului **nu e un câștig cu aceleași numere**: antrenarea vede alt număr de secvențe pe pas, deci e o schimbare
de rețetă — o hotărăsc Kronos și Adrian, nu eu. Rețeta laboratorului care a atins ținta are **96 de rânduri pe pasul
optimizatorului** (lot 12 × adunare 8), iar adunarea noastră merge doar cu puteri ale lui 2 (T414 A6). Cu 96 de rânduri:
lot 6 × 16 (azi), **lot 12 × 8** sau lot 3 × 32 — **lotul 8 și 9 nu se potrivesc** (T439e). De aceea L8 / L9 sunt doar
**rânduri de măsurat** (spun cât e partea fixă); ținta pentru antrenarea adevărată e L12, cu P refăcut.

## 5. Pașii

1. **Acum (fără cod):** rândurile pentru OS `--lot-513 8` și `--lot-513 9` pe pasul de azi (`-pmax`), lângă martorul la lot 6,
   în aceeași pornire. Nimic nou pentru placă: aceleași programe, alte grile. Verificarea memoriei o face deja OS-ul.
   Nota: `integration/cyber-universe/C-173_LOT_lot-8-9.md`.
2. **Cod (sesiunea următoare, SIMULARE):** P refăcut pe drumul rapid — un singur P comun, iar înaintea programului dS al
   fiecărui strat (în afară de ultimul) o relansare a lui `attn_fwd_tc` (sau `_f1`, dacă F1 intră) pe `qkv`-ul păstrat.
   Proba: pe modelul mic, pasul cu P refăcut = pasul cu P păstrat **bit cu bit** (pierderi, norme, greutățile după 3 pași).
3. **Proba de corectitudine a lotului mare (propunere pentru OS, opțională):** „lot dublat” — lotul 2k făcut din aceleași
   k secvențe de două ori; cu `dlogits` împărțit la 2k (putere a lui 2 față de k, deci exact), pierderea și gradientul ies
   ca la lotul k până la ordinea sumelor (≤ 1e-6). Pe 8 biți rămâne adevărat: rotunjirile pe rânduri nu depind de lot, iar
   maximele pe coloane ale lui dY / X au aceleași valori la dublare.
4. Abia după L12 pe placă: rândul cu rețeta (lot 12 × adunare 8) — la cererea lui Kronos.

## 6. Ce e nou pentru placă

La pasul 1: **nimic** (aceleași programe, grile mai mari, arena mai mare — deja verificată de OS înainte de orice
trimitere). La pasul 2: tot nimic nou ca program (aceeași `attn_fwd_tc`, lansată încă o dată pe strat), doar ordinea.

## 7. Rândurile de pe placă (sesiunea 431, 7 dec 16:15) — NU au rulat pasul

MĂSURAT (`Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1535 / 1542 / 1549.txt`): martorul lot 6 a rulat
(70,304 ms, 43 695 simb/s, date reale). Lot 8 și 9: OS-ul a verificat arena (5 754 / 6 286 MiB, încap) și apoi a refuzat
corect: `--date-reale` există doar la lot 2 / 6 (oracolul S141). Greșeala e a notei mele (rândurile cu `--date-reale`).

- **T443a (CALCUL pe cifre MĂSURATE): arena prezisă = arena de pe placă** la 6 / 8 / 9 (+0,34 / +1,12 / +1,01 MiB);
  532 MiB pe secvență confirmat. Partea de memorie a lui L-M e deci CONFIRMATĂ (lot 9 încape); viteza L8 / L9 rămâne
  NOT TESTED.
- **T443b:** pozițiile S141 la lot 8 / 9 trase de PyTorch 2.15 (același script dă `loturi.i64` de la lot 2 / 6 octet cu
  octet) — pentru varianta B din nota OS-ului.
- Rândurile noi (varianta A): toate trei fără `--date-reale`, aceeași pornire. Nota:
  `integration/cyber-universe/C-173_LOT_lot-8-9.md`, secțiunea „Sesiunea 431”.

## 8. Rezultatul: lotul 6 / 8 / 9 pe placă (sesiunea 432, 7 dec 2026, ~17:13, citit din cloud) — L8 și L9 CONFIRMATE, record

MĂSURAT (os-620, aceeași pornire, loturi sintetice MT19937 0x164, varianta A fără `--date-reale`;
`Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1626 / 1634 / 1641.txt`), mediana a 10 pași:

| Lot | Pasul întreg | Simb/s | Față de lot 6 (aceeași pornire) | Față de Windows | Predicția (scrisă înainte) | Verdict |
|---|---|---|---|---|---|---|
| 6 (martor) | 70,469 ms | 43 593 | — | 111,4 % | — | martor (+0,3 % față de 70,254 ms din plan: zgomot între porniri) |
| 8 | **90,058 ms** | **45 481** | **+4,33 %** | 116,3 % | L8: 88,9–91,2 ms, +2,7…+5,3 % | **CONFIRMAT** |
| 9 | **100,138 ms** | **46 016** | **+5,56 %** | **117,6 %** (record) | L9: 98,3–101,7 ms, +3,6…+7,2 % | **CONFIRMAT** |

Și față de martorul din plan (43 727) ambele rămân în benzi (+4,0 % / +5,2 %). T444a–e (CALCUL pe cifre MĂSURATE):

- **Partea fixă a pasului, potrivită pe cele trei rânduri:** **11,17 ms** (15,9 % din pasul la lot 6) + **9,88 ms pe secvență**;
  dreapta explică toate trei rândurile la ≤ 0,15 %. E în banda din §2 (7,3–14,2 ms) — aproape la mijloc.
- **L-M CONFIRMAT:** lot 9 urcă tot (arena 6 286 MiB, ~930 MiB rămași peste arenă + rezervă); 532 MiB pe secvență.
- **L-N (cât se poate verifica):** pierderile finite la toți pașii, 0 greutăți care nu sunt numere la sfârșit; pierderea la
  pasul 1 aceeași la cele trei loturi (9,871–9,873). „~1,0 pe datele reale” nu se poate verifica: loturile au fost sintetice.
  Pe date sintetice (simboluri la întâmplare) pierderea stă lângă ln 16 384 = 9,70 — normal, nu e nimic de învățat.
- **Regula scrisă înainte:** L9 a ieșit peste +5 % (+5,56 %) → **lotul 12 merită făcut întâi.** Cum: nu cu „P refăcut” (§5 pasul 2),
  ci cu **FlashAttention F7** (aprobat 13:15; `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13), care face loc lotului 12 (T440b).
  Cu partea fixă măsurată, banda lotului 12 cu F7 se strânge: **116,2–125,2 ms, +12,6…+21,4 % față de lot 6, 125–135 % din
  Windows** (T440c dădea +9,2…+24,5 %). „P refăcut” ar fi dat 132,6–135,5 ms — mai lent decât F7 la ambele capete, deci
  codul pentru el nu se mai face.
- **Rețeta (§4):** lot 8 / 9 rămân doar rânduri de măsurat (96 de rânduri pe pasul optimizatorului nu se împart la 8 sau 9).
  Ținta antrenării rămâne lot 12 × adunare 8 — hotărârea lui Kronos și a lui Adrian, după ce F7 e pe placă.

Nimic nou pentru placă în acest pas (doar citire și calcul). Ce urmează: C-173 F pasul F-c (`attn_dsum` + `attn_back_kv_fa`).
