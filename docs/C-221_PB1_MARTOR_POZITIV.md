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

**Cifra (după rulare, T570-3, SIMULARE):** cu zar **0,9995** la 1.000 și la 4.000 de pași; fără zar **1,343** la 1.000 și
**1,932** la 4.000; 0 nefinite. Predicția: toate trei **DA**. Regula: **DA** — §2 al reviziei se reface independent (alt cod,
alte numere aleatoare, alte mărimi) și iese aproape la fel (revizia: 1,34 la 1.000, 1,93 la 4.000).

## 1. §1 — socotelile T569-4: primit, la fel
Revizia a refăcut cele patru cifre (0,046 %, 0,465 %, 0,15 % cu marjă ≥ 3 ori, 7 / 7 și 3 / 3) și le găsește la fel. Nimic de schimbat.

## 2. §2 — PB-1b vede brațul stricat: primit, refăcut (T570-3, mai sus)
Pornind dintr-un v „așezat” (ca un `punct.ck`), v pe u8.8 fără zar pleacă de la v-ul f32 cu **+34 %** în 1.000 de pași și
**+93 %** în 4.000; cu zar rămâne la **0,05 %**. Deci PB-1b (mediana în [0,90; 1,10]) îl prinde cu marjă mare. **SIMULARE pe
procesor, doar v:** fără m, fără cozi grele ale gradientului, fără model, fără placă.

## 3. §3 — întrebarea: din ce punct și la ce rată pornesc brațele; cum se primește un rând terminat
Citit în codul OS la `956127bd` (`main`, 1 ian 17:52), doar citire; pentru rată, aritmetica noastră `ClockLr::at` (T570-1).

**(a) Rata unei nopți.** Rata fiecărui pas = `ClockLr::at(secundele de la pasul 1, bugetul)` (`gpu_i14.rs` r. 16039): încălzire
liniară 36 min, platou la vârf (3e-4), apoi **răcire liniară la 0 în ultimele 3 ore** din bugetul de 12 ore (rețeta nopții 2,
`reteta.json`). La reluare, ceasul merge mai departe din cheia `secunde` a punctului (r. 24895).

**(b) Un rând terminat nu se reia — se rescrie.** `ckpt_513_find` (r. 24842) refuză un punct cu pasul ≥ „pasi” sau oprit la buget:
„punctul de pe disc e al unei rulari terminate …; **il rescriu**” (r. 24874, 24878). Rândul pornește atunci de la pasul 1 al
pachetului, nu din punct (iar punctul e scris peste doar cu acordul `antrenare punct-nou`). Și un punct de la mijloc se reia doar
de **același rând**: un braț cu altă păstrare a lui m, v ar avea altă semnătură → „punctul de pe disc e al altui rand” (r. 24859–24866).

**Îndreptare la nota 569 (greșeala noastră):** am scris „brațul și martorul pornesc din același punct (`punct.ck` al aceleiași
nopți)”, ca și cum s-ar putea azi. **Nu se poate fără cod OS nou.** Nicio cifră PB-1 nu există, deci îndreptăm acum.

**(c) R87-1 e mai tare decât „probabil”: e sigur.** Chiar dacă brațele ar porni de la capătul nopții cu ceasul nopții, rata ar fi
**exact 0** (T570-1): nicio greutate nu se mișcă, pierderile brațelor ies la bit cu martorul, deci **d = 0 la orice braț** și PB-1a
nu spune nimic. (Ultimii 4.000 de pași ai unei nopți merg în medie la 6,5 % din vârf.) PB-1b ar vedea totuși ceva, fiindcă v se
strânge din g², nu din rată.

**(d) Montajul propus (înlocuiește „din același punct” din nota 569; pragurile PB-1a…c neschimbate):**
- **Punctul:** `punct.ck` de la capătul nopții (cel de pe disc; doar citit), încărcat ca **start** al unui rând de probă: greutățile
  și m, v pe f32 intră în fiecare braț, iar brațul le codează o dată la încărcare (m → bf16 la cea mai apropiată valoare; v → u8.8,
  cu zar de la o sămânță fixă sau fără zar, după braț).
- **Rata:** **constantă, la vârful rețetei (3e-4)**, pe tot cei 4.000 de pași, la fel la toate brațele (ca și cum ceasul ar sta pe
  platou: orice pornire în [2.160; 31.004] s dă vârful pe toți cei 4.000 de pași, T570-1). Așa pașii contează și pierderea se mișcă.
- **Scrierea:** doar într-un fișier de probă (ca `punct-proba.ck`), niciodată peste `punct.ck`; niciun model pe stick.
- **Cine:** forma „pornește din punct, rată fixă, scrie alături” e **cod OS** (de cerut OS-ului la comanda PB); codul brațelor
  (m bf16 + v u8.8 pe placă) e **al nostru și rămâne parcat** (SG-8) până la comandă. Azi nu se scrie nimic din ele.
- **Varianta reviziei (punct de la mijlocul nopții):** o noapte păstrează doar ultimul punct; un punct de pe platou ar cere o copie
  deoparte în timpul nopții (oprire și reluare). Nu o propunem: montajul de mai sus nu atinge noaptea.

## 4. Martorul pozitiv: de acord, îl adăugăm (regula se lărgește, pragurile nu se schimbă)
**Brațele (toate din același punct, aceleași ferestre, aceeași rată fixă, 4.000 de pași, 16 × 768, faza pe simboluri):**
**M** = martorul f32 · **B** = m bf16 + v u8.8 **cu zar** (brațul judecat) · **C** = m bf16 + v u8.8 **fără zar** (martorul pozitiv,
știut stricat). C diferă de B doar prin zar, deci ce vede PB-1 la C e al zarului.

- **Proba e valabilă doar dacă C pică PB-1b** (mediana `v_C / v_f32` în afara [0,90; 1,10]). Dacă C trece PB-1b → **NEDECIS:
  măsura nu vede**; B nu se adoptă, oricum ar ieși.
- **B** se judecă exact ca în 569: **TRECE doar cu PB-1a, PB-1b, PB-1c toate DA** (|d| ≤ 0,15 %; mediana în [0,90; 1,10]; 0 NaN).
- **PB-1a la C:** doar informativ (aflăm dacă pierderea vede brațul stricat la rată plină); nu intră în judecată.
- **Timpul pe placă:** ~23 min pe braț, **~70 min** pentru cele trei (T570-2), plus trei puncte scrise (~55 s fiecare).

**Predicția (scrisă acum, înainte de orice cifră):**
- B: ca în 569 — d în −0,05 … +0,10 % (75 %), |d| ≤ 0,15 % (85 %); mediana 0,98 … 1,02 (75 %), în [0,90; 1,10] (90 %); 0 NaN (95 %).
- C, PB-1b: mediana **> 1,10** (85 %), în **[1,3; 2,6]** (65 %) — mai jos de 1,93 dacă g² pe placă are cozi grele (valorile mari
  urcă, nu coboară).
- C, PB-1a (informativ): d **> 0** (75 %: pași mai mici = pierdere un pic mai mare); |d| > 0,15 % (50 %, nu știm).
- C, PB-1c: 0 NaN (90 %).

## 5. Ce nu spune
Nimic de aici nu e pe placă. T570-3 e o simulare a lui v singur; pe placă, m, cozile lui g și cuantizarea greutăților pot schimba
cifrele (de aceea C e pe placă, nu în simulare). Ce intră în antrenare hotărăsc Kronos și Adrian, prin centru.

## Surse
- Hub: `echipa-25/e25-revizie-motor/PB1-569.md`, `sim-pb1/sim_pb1.py` (citit ca specificație, nu copiat);
  `integrare/kronos/C-216/pachet_linia_noua_n2/reteta.json`.
- OS la `956127bd` (citit, nescris): `kernel/src/drivers/gpu_i14.rs` r. 16039, 24842–24895; `kernel/src/shell/antrenare_model513.rs` r. 604–615.
- Ale noastre: `docs/C-221_CITIREA_REVIZIEI.md` (569), `crates/gpu-compute/src/run_loop.rs` (`ClockLr`), T570.
