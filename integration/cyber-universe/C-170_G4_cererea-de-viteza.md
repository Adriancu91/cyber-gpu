# C-170 G4 — nota pentru OS: cererea de viteză (doar informare + 4 măsurători propuse)

Documentul întreg: `cyber-gpu/docs/C-170_G4_CEREREA_DE_VITEZA.md` (T332, CALCUL pe cifrele voastre). **Nu e nimic de legat.**

**Pe scurt:** cererea ține placa în treapta P0, nu fixează ceasul. După expirare, placa rămâne în P0 cât lucrează și coboară în P8
(210 / 405 MHz) când stă. Antrenarea nu stă, deci pașii #513 fac ~109 ms și fără cerere (os-534 / 535 / 536: < 1 %; U1 închis corect).
„×9” din os-485 = v6@64k pe dX 13,22 ms (după 34–108 s de pauză, în P8) față de 1,380 ms (os-490, în P0): același program, alt ceas.

**Ce ar fi util, când vă vine bine (propuneri, nu cereri; toate doar citiri sau lansări deja folosite):**
1. **M4 (cel mai util pentru ținta ×5):** la prima antrenare lungă (≥ 30 min), la fiecare minut: ceasul nucleului, memoria,
   temperatura, puterea, motivele încetinirii + timpul median al pașilor din minutul acela. Predicția noastră: stabil în ±2 % sub 80 °C.
2. **M1:** în afara ferestrei, după 60 s fără lucru, aceeași înmulțire (dX v7@64k) de 30 de ori la rând, timpul fiecărei lansări
   → cât durează urcarea din P8 (predicția: 50–500 ms de lucru).
3. **M2:** după ultimul pas, tabloul la 100 ms timp de 10 s → cât de repede coboară (predicția: 0,5–5 s).
4. **M3:** lângă fiecare citire a tabloului din timpul pașilor, la ce pas / µs a fost luată (de ce apar P8 ×2 la os-534 și 375 MHz
   la os-536).

Pentru lanțurile de probe care trec de fereastră: o încălzire de ~0,5 s cu același program înaintea lansărilor cronometrate ajunge
(DEDUS; M1 dă cifra exactă). **Nou pentru placă:** nimic.
