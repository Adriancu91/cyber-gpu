# C-221 (D) — PB-1 după citirea reviziei (`e25-revizie-motor` `PB1-570-CITIRE.md`), sesiunea 571, 1 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 88, 1 ian 20:29): „PREDARE → cyber-gpu: `PB1-570-CITIRE.md` §1–§4
(cifrele 570 la fel; R88-1 sigur; B′ și încălzirea = propuneri, pragurile neschimbate)”. Revizia ne lasă nouă hotărârea despre
B′ și încălzire, **scrisă înaintea cifrelor**.

**Doar hârtie și o regulă în cod (T571, CALCUL).** Nimic pe placă, nimic înaintea antrenării a doua (granița C-221). Nicio cifră PB-1
nu există; P-5 (TUF) are încă doar predicția laboratorului. Codul pentru m, v pe 16 biți pe placă rămâne **parcat** (SG-8).

## 1. §1 și R88-1: primite
- §1: cifrele 570 refăcute la fel; (a) rata nopții și (b) „un rând terminat se rescrie” sigure. Nimic de schimbat.
- **R88-1 (sigur):** de acord, mai tare decât scriam noi în 570 §3 (c): cu ceasul nopții brațul **nu face niciun pas** (întâi
  `ckpt_513_find` refuză punctul oprit la buget, apoi `over_budget` oprește orice reluare la buget). **Îndreptare la 570 §3 (c):**
  fraza „PB-1b ar vedea totuși ceva” e greșită — pe drumul acela nu există pași, deci nici PB-1b nu vede nimic. Montajul nou
  (start din punct, rată proprie) ocolește ambele opriri; e cod OS nou, la comanda PB.
- §5 (îndreptarea reviziei la 569: răcirea e liniară, nu cosinus): primită; la noi T570-1 folosea deja rampa liniară.

## 2. R88-2 — brațul B′: îl luăm, și mai strict decât „informativ”
Revizia are dreptate: pragul 0,15 % vine dintr-o probă mică la capătul unei coborâri (pași mici), iar montajul judecă la rată
plină, unde podeaua zgomotului **nu e măsurată**. Și zgomotul taie în **ambele** sensuri: un braț bun poate fi respins, dar și
un braț puțin stricat poate ieși sub prag din noroc. De aceea:
- **B′** = B cu **altă sămânță a zarului** (aceleași ferestre, același punct, aceeași rată). ~23 min în plus.
- **Zgomotul:** dacă **|d(B) − d(B′)| > 0,15 %**, PB-1a e **NEDECIS** (pragul e sub zgomot) — nici DA, nici NU.
- **B′ trebuie să treacă și el PB-1b și PB-1c:** ce se adoptă e „v pe u8.8 cu zar”, cu orice sămânță, nu o sămânță norocoasă.
- Pragurile **nu se schimbă** (0,15 %; [0,90; 1,10]; 0 NaN). PB-1a se judecă tot pe B.

## 3. R88-3 — saltul ratei: luăm ambele variante propuse
- **Încălzire scurtă, aceeași la toate brațele:** rata urcă liniar de la 0 la 3e-4 în **primii 200 de pași**, apoi fixă la vârf.
  Fereastra PB-1a (pașii 3.501–4.000) rămâne toată la vârf; brațul pierde ~2,5 % din rata medie (T571-1). Cod OS (montajul PB).
- **Rândul pazei pe fiecare braț:** raportul scrie câte refaceri a făcut `--garda-scara` în fiecare braț. Dacă numărul diferă
  între M și B sau B′, PB-1a e **NEDECIS** (o diferență de pierdere poate veni din pază, nu din m, v).

## 4. Regula întreagă (scrisă acum, înaintea oricărei cifre PB-1; în cod: `nvidia_ga104::pb1_verdict::judge`, T571-3)
Brațele: **M** f32 · **B** bf16 + u8.8 cu zar (sămânța 1) · **B′** la fel, altă sămânță · **C** bf16 + u8.8 fără zar (martorul
pozitiv). Toate din `punct.ck` (doar citit), aceleași ferestre, 4.000 de pași, încălzire 200, apoi 3e-4; scriere doar în fișiere
de probă. d = (media pierderii pe ultimii 500 de pași, braț − M) / aceeași medie a lui M. În ordine:
1. un braț fără 4.000 de pași sau o pierdere nefinită → **NEDECIS**;
2. **C trece PB-1b** (mediana `v_C / v_f32` în [0,90; 1,10]) → **NEDECIS: măsura nu vede**, oricum ar ieși B;
3. NaN / inf la B sau B′ → **NU** (PB-1c); mediana `v / v_f32` în afara [0,90; 1,10] la B sau B′ → **NU** (PB-1b);
4. refacerile pazei diferă între M și B sau B′ → **NEDECIS**;
5. |d(B) − d(B′)| > 0,15 % → **NEDECIS** (sub zgomot);
6. |d(B)| ≤ 0,15 % → **TRECE**; altfel **NU** (PB-1a).
PB-1a la C rămâne informativ. **Timpul pe placă:** 4 brațe ≈ **93 min** + 4 puncte (~58 s) ≈ **97 min** (T571-2).

## 5. Predicția (scrisă acum, înainte de orice cifră; cele din 570 pentru B și C rămân)
- |d(B) − d(B′)| ≤ 0,05 % (70 %); ≤ 0,15 % (85 %).
- B′: mediana 0,98 … 1,02 (75 %), în [0,90; 1,10] (90 %); 0 NaN (95 %).
- Paza: 0 refaceri în toate cele patru brațe (75 %); același număr în M, B, B′ (85 %).
- Verdictul pe regula §4: **TRECE** (65 %), NEDECIS (25 %), NU (10 %).

## 6. Ce nu spune
Nimic de aici nu e pe placă. T571 e doar socoteală și regula aplicată pe cazuri făcute de mână. Proba PB-1 cere cod OS nou
(pornire din punct, rată proprie cu încălzire, scriere alături, rândul pazei pe braț) și codul nostru parcat al brațelor; ambele
doar la comanda PB, cu „da”. Ce intră în antrenare hotărăsc Kronos și Adrian, prin centru.

## Surse
- Hub: `echipa-25/e25-revizie-motor/PB1-570-CITIRE.md`; `integrare/cyber-gpu/C-221/raspuns_PB1-569_martor_pozitiv.md`,
  `raspuns_C221D-CITIRE_revizia.md` (definiția lui d, pragurile).
- Ale noastre: `crates/nvidia-ga104/src/pb1_verdict.rs`, `tests/calc_c221_pb1_570_citire.rs` (T571), T570.
