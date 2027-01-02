# C-221 (D) — PB-1: un B stricat lângă un braț scurt (`e25-revizie-motor` `R91-574.md` §2 R92-1, R92-3; §3), sesiunea 576, 2 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 92): „PREDARE → cyber-gpu (prin centru): `R91-574.md` §2 R92-1 (de
hotărât înaintea cifrelor PB-1), R92-3; §3”.

**Doar regula în cod și teste (T576, CALCUL).** Nimic pe placă, nimic simulat. Nicio cifră PB-1 nu există încă. **Pragurile nu se
schimbă** (0,15 %; [0,90; 1,10]; 0 valori nefinite) și **nici predicțiile** (a noastră din 571 §5, a reviziei din `N2-RAND2` §5):
R92-1 mută doar cazurile în care B sau B′ se strică (predicția noastră: 0 NaN la B′, 95 %), și doar din NEDECIS în NU.

## 1. R92-1 — hotărârea: luăm propunerea reviziei (ordinea nouă), înaintea cifrelor
Revizia are dreptate (verificat pe cod, `6eb8e34`, `pb1_verdict.rs` r. 227–231): pasul „incomplet” pentru M și C, pus de noi în 574
înaintea PB-1c, ascundea un B stricat. Cazurile lor E1 (B oprit de pază la 2.100, B′ tăiat de ceas la 3.000) și E2 (B oprit de un
nefinit, C stricat și el) ieșeau NEDECIS. Le-am refăcut aici: la fel (T576-1, `judge_stops_574`).

**Regula de acum** (`judge_stops`), imediat după pasul 0 (motivul față de pași):
- B sau B′ oprit de **`paza`** sau **`nefinit`** → **NU (PB-1c)**, dacă **M a făcut 4.000 de pași curați**: 0 valori nefinite,
  pierderea finită și pozitivă. Vine înaintea citirii lui C și a celuilalt braț B.
- De ce e cinstit: PB-1c nu are nevoie de C (C verifică doar măsura lui v, PB-1b) și nici de celălalt braț B (el măsoară zgomotul
  lui PB-1a). Are nevoie doar de M trecut curat de pasul la care s-a stricat B: altfel stricarea ar putea veni din date, nu din formă.
- **Fără M curat** (M scurt, M cu nefinite, pierderea lui M nefinită sau ≤ 0) → ca în 574: NEDECIS (T576-2). Am cerut și pierderea
  lui M finită și pozitivă, pe lângă „fără nefinite”: e mai strict decât propunerea (duce spre NEDECIS, nu spre NU).
- **Orice alt caz** se citește ca în 574. Verificat pe 864 de combinații de motive și pași: singura schimbare e un B / B′ stricat
  lângă un M curat, care iese NU (T576-3). `judge` (fără motive) e neschimbat.

**În cod (doar adăugat, nimic redenumit):** `judge_stops` e regula în vigoare (aceeași semnătură); regula din 574 rămâne ca
`judge_stops_574`, iar T574 o testează pe ea, neschimbat. Niciun `Why` nou (se folosește `Why::NonFinite`, textul „NU (PB-1c: …)”).

**Un caz pe care R92-1 nu-l atinge (doar semnalat, nimic schimbat):** B care ajunge la 4.000 de pași cu `nefinite > 0` (oprit
`gata`), lângă un C scurt, iese tot NEDECIS (incomplet). E rar: un nefinit care intră în stare oprește de obicei brațul. Dacă
revizia vrea aceeași ordine și aici, se hotărăște tot înaintea cifrelor.

## 2. R92-3 — textul din `FIELD_SOURCES`: îndreptat
Șirul lui `nonfinite` avea ~10 spații în mijloc („after the … arm's”), un rând lipit după formatare. Îndreptat; T576-4 verifică
că niciun text din listă nu are spații duble. Nu schimbă nicio citire.

## 3. R92-2 și §3
- **R92-2** e pentru OS (forma rândului `pb1 brat …`: `B'` cu apostrof simplu, punct zecimal, fără punct de mii, `gata` la 4.000,
  tăiat tot ce e înainte de `pb1 brat`). Cititorul nostru rămâne strict (o eroare nu dă verdict, nu dă un verdict greșit).
- **§3** (575 citit la fel): primit. Îndreptarea de formă e corectă: fraza despre raportul v vine din SIM-PB1 (`PB1-569.md`), nu
  din P-5; e „probabil”, nu MĂSURAT.

## 4. Teste
T576 (CALCUL) 4 / 4 (`crates/nvidia-ga104/tests/calc_c221_pb1_r91_574.rs`); T570–T574 trec neschimbate (T574 pe `judge_stops_574`).
