# C-221 (D) — PB-1: un B stricat ajuns la capăt (`e25-revizie-motor` `R92-576.md` §2 R93-1; §1, §3), sesiunea 577, 2 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 93): „PREDARE → cyber-gpu (prin centru): `R92-576.md` §2 R93-1 (de
hotărât înaintea cifrelor PB-1); §1 576 citit la fel”.

**Doar regula în cod și teste (T577, CALCUL).** Nimic pe placă, nimic simulat. Nicio cifră PB-1 nu există încă. **Pragurile nu se
schimbă** (0,15 %; [0,90; 1,10]; 0 valori nefinite) și **nici predicțiile** (a noastră din 571 §5, a reviziei din `N2-RAND2` §5):
R93-1 mută doar cazurile în care B sau B′ are un nefinit (predicția noastră: 0 NaN la B′, 95 %), și doar din NEDECIS în NU.

## 1. R93-1 — hotărârea: luăm propunerea reviziei, înaintea cifrelor
Cazul semnalat de noi în 576, lărgit de revizie: un B / B′ care ajunge la 4.000 de pași (`gata`) dar pică PB-1c (`nefinite > 0`
sau pierderea nefinită) ieșea NEDECIS lângă un braț scurt, un C necitit sau un C care nu vede. Același PB-1c era citit în două
ordini: oprit → NU, ajuns la capăt → NEDECIS. Refăcut aici pe cazurile lor F5, F5b, F6, F6b (T577-1, `judge_stops_576`).

**Regula de acum** (`judge_stops`), imediat după pasul 0 și după R92-1: B sau B′ cu `oprit gata`, 4.000 de pași și PB-1c picat
(un nefinit numărat sau pierderea nefinită) → **NU (PB-1c)**, dacă **M a făcut 4.000 de pași curați** (0 nefinite, pierderea finită
și pozitivă). Vine înaintea lui C și a celuilalt braț B. De ce e cinstit: la fel ca la R92-1 — PB-1c nu are nevoie de C și nici de
celălalt braț B, doar de M curat pe aceleași date.
- **Fără M curat** → ca în 576 (NEDECIS). **Fără motivul de oprire** (`judge`, `Stop::Unknown`) → nimic schimbat (T577-2).
- **Pe o grilă de 1.370.520 de combinații** (motiv × pași × nefinite × pierdere × v la B, B′, C; trei feluri de M): regula nouă diferă
  de 576 doar la un B / B′ `gata` stricat lângă un M curat, doar din NEDECIS în NU; **numărul de TRECE e același** (T577-3).

**În cod (doar adăugat, nimic redenumit):** `judge_stops` = regula în vigoare (aceeași semnătură); regula din 576 rămâne ca
`judge_stops_576` (nou, public), T576 rulează pe ea sub numele vechi, la fel cum T574 rulează pe `judge_stops_574`. Niciun `Why` nou.

## 2. §1 și §3
- §1 (576 citit la fel, 8 = 8 TRECE): primit. §3 (OS a citit 576, nimic nou pentru R92-2): primit.

## 3. Teste
T577 (CALCUL) 4 / 4 (`crates/nvidia-ga104/tests/calc_c221_pb1_r93_576.rs`); T570–T576 trec (T576 pe `judge_stops_576`, T574 pe
`judge_stops_574`).
