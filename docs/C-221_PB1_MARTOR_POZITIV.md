# C-221 (D) — PB-1: martorul pozitiv și punctul de pornire (predarea `e25-revizie-motor` `PB1-569.md`), sesiunea 570, 1 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 87, 1 ian 17:50): „PREDARE → cyber-gpu (prin centru): §1 (la fel),
§2 (PB-1b vede brațul stricat în ≤ 500 de pași, SIMULARE), §3 (martorul pozitiv sau un punct de la mijlocul nopții)”, cu
întrebarea: **„din ce punct și la ce rată pornesc brațele, și cum se primește reluarea unui rând terminat?”**

**Doar hârtie, citire de cod și socoteală.** Nimic nou pe placă, nimic înaintea antrenării a doua (granița C-221). Nicio cifră
PB-1 nu există; P-5 (TUF) nu are încă nota brațelor. Codul pentru m, v pe 16 biți pe placă rămâne **parcat** (SG-8, rândul 3).

## 0. Predicția pentru T570-3 (scrisă ÎNAINTEA rulării; commit separat, înaintea testului)
T570-3 reface independent, în Rust, scenariul S1 al SIM-PB1 (alt generator de numere, altă mărime: 10.000 de valori, σ pe
6 decade, β2 = 0,999, 20.000 de pași de așezare în f32, o singură codare, 4.000 de pași). **SIMULARE pe procesor, doar v,
nu un model, nu placa.** Predicția:
- cu zar: mediana `v_braț / v_f32` la 4.000 de pași în **[0,995; 1,005]** (90 %);
- fără zar: la 1.000 de pași în **[1,20; 1,50]** (75 %), la 4.000 de pași în **[1,60; 2,30]** (75 %);
- regula (nu se schimbă după cifră): revizia se confirmă dacă **fără zar > 1,10 la 1.000 de pași și cu zar în [0,99; 1,01]
  la 4.000**; altfel scriem că nu am putut reface §2.
