# C-221 (D) — PB-1 după a doua citire a reviziei (`e25-revizie-motor` `N2-RAND2-a51a464f.md` §5–§6), sesiunea 572, 2 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 89, 1 ian 23:32): „PREDARE → cyber-gpu (prin centru):
`N2-RAND2-a51a464f.md` §5–§6 (R89-2, predicția PB-1; regula la fel; R89-3)”.

**Doar hârtie și o regulă în cod (T572, CALCUL).** Nimic pe placă, nimic simulat. Nicio cifră PB-1 nu există încă, deci regula se
poate întregi acum fără să încalce „regula se scrie înaintea cifrelor”. Pragurile nu se schimbă (0,15 %; [0,90; 1,10]; 0 NaN).

## 1. §5 — P-5 (TUF) și R89-2: primite, refăcute la fel
- Am refăcut din tabelul P-5 (`integrare/laborator-tuf/C-221/P-5.md` §2) diferențele pe aceeași sămânță față de f32, în procente
  (T572-2, CALCUL): brațul (1) −0,211 / −0,101 / −0,020; (3) −0,186 / +0,155 / −0,070; (4) −0,113 / −0,126 / +0,044.
  **3 din 9 au |d| > 0,15 %** (sigur). Pe sămânța 2, (3) și (4) sunt la **0,281 %** unul de altul (sigur).
- Brațul stricat (2): +0,027 / +0,075 / +0,104 % — mai slab la 3 / 3, dar **înăuntrul** împrăștierii brațelor bune (sigur).
- Citirea reviziei e corectă: pe modelul mic, diferența de pierdere nu desparte brațul stricat de cele bune; doar v-ul (PB-1b) ar
  despărți. Asta întărește exact cele două pârghii deja puse în regulă: **martorul pozitiv C** (proba valabilă doar dacă C pică
  PB-1b) și **B′** (zgomot > 0,15 % → NEDECIS, nu NU). Nu schimbăm nimic la ele.
- **Predicția revizuirii** (TRECE ~40 %, NEDECIS ~45 %, NU ~15 %; |d(B) − d(B′)| ≤ 0,15 % ~50 %; C în afara benzii ~85 %) e
  scrisă înaintea cifrelor; o trecem în predare lângă a noastră. **A noastră rămâne cum e scrisă în 571 §5** (TRECE 65 %;
  |d(B) − d(B′)| ≤ 0,15 % 85 %; C mediana > 1,10 85 %): nu o mutăm după ce am citit argumentul altcuiva; după probă se văd amândouă.
  Notăm cinstit: P-5 ne arată că 85 % al nostru pentru zgomot e probabil optimist (regimul e altul: 1.500 de pași pe octeți,
  capăt de cosinus; PB-1 e la vârf, pe simbolurile lui Kronos).
- **Propunerea pentru laborator** (mediana `v_(2) / v_(0)` și `v_(1) / v_(0)` pe aceeași sămânță, dacă v s-a păstrat): bună, ar fi
  prima măsură PB-1b pe un model adevărat. Nu e a noastră de pornit (TUF, prin centru); o sprijinim în predare.

## 2. §6 — regula în cod: la fel; R89-3 luată
- Revizia a urmărit `judge` de două ori și a găsit ordinea 1 → 6 la fel cu textul 571 §4. De acord.
- **R89-3 (sigur):** `nonfinite` al martorului M nu era citit. Un M cu NaN în m, v sau greutăți, dar cu pierderea încă finită,
  ar fi fost reperul pentru d. **Luat, prin adăugare** (interfața rămâne compatibilă):
  - variantă nouă `Why::ControlNonFinite`, textul „NEDECIS (martorul M are valori nefinite)”;
  - pasul **1b** în `judge`, imediat după 1 (brațe complete, pierderi finite): `m.nonfinite > 0` → **NEDECIS**, înaintea oricărei
    judecăți pe B / B′;
  - C rămâne informativ: nefinitele lui nu sunt citite (cum a propus revizia).
- T572-1 (CALCUL) verifică: M cu nefinite → NEDECIS chiar dacă B pică tot; ordinea 1 → 1b (incomplet / pierdere rea vin întâi);
  C cu nefinite → TRECE neschimbat. T571-3 trece neschimbat.

## 3. Regula întreagă PB-1 (după 572)
1. toate brațele 4.000 de pași, pierderile finite, a lui M pozitivă — altfel NEDECIS;
1b. M fără valori nefinite — altfel NEDECIS (R89-3);
2. C trebuie să pice PB-1b — altfel NEDECIS;
3. PB-1c la B și B′ — altfel NU; PB-1b la B și B′ — altfel NU;
4. paza a refăcut la fel în M, B, B′ — altfel NEDECIS;
5. |d(B) − d(B′)| ≤ 0,15 % — altfel NEDECIS;
6. |d(B)| ≤ 0,15 % → TRECE, altfel NU.

Timpul pe placă neschimbat (~97 min, T571-2). Proba rămâne la comanda rândului 3 (C-221), după forma OS „start din punct,
încălzire 200, rată fixă”.

## 4. Teste
T572-1, T572-2 (CALCUL) 2 / 2; T571 3 / 3; `nvidia-ga104 --lib` 635 / 635; fmt, clippy `-D warnings`, no_std pe tot spațiul de lucru
trec local. Suita întreagă a `nvidia-ga104` o rulează CI-ul.
