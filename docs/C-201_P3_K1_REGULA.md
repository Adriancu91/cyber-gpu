# C-201 punctul 3 — regula Cyber-GPU re-înregistrată pentru rulările K1 (1.6 la 2 ore și 1.7 de noapte)

Sesiunea Cyber-GPU 461 (cloud, FĂRĂ placă), 15 dec 2026, 00:08–. Scris **ÎNAINTEA** oricărei rulări K1 în OS (la ora scrierii:
nicio listă 1.6 / 1.7 scrisă de OS, proba P6-470 nepornită). Regula de mai jos nu se schimbă după ce se văd cifrele; o regulă
nouă se scrie doar pentru rulările de după, cu data ei. Citirea în cod: `nvidia_ga104::c201_k1` (`parse_end`, `slow_quarters`,
`judge`, `gate_for_night`, `predicted_steps`; nou, doar adăugat), T471 (`crates/nvidia-ga104/tests/calc_c201_k1.rs`: CALCUL;
rândurile `cand-691c` MĂSURATE pe placă, restul SINTETICE în formatul OS-ului). Nimic nou pentru placă.

## 1. Ce cere C-201 p.3 și răspunsul scurt

Centrul (14 dec 20:00): noaptea de stabilitate nu se mai repetă separat; **1.7 (K1 de noapte) ține loc și de ea**. Cyber-GPU
„re-înregistrează D1–D3 / N1 pentru rularea 1.7 înainte să pornească, sau scrie exact ce rulare minimă îi mai trebuie”.

**Răspunsul:** nu cer nicio rulare în plus. Îmi ajung (1) proba P6-470 deja în plan (`cand-691f`, G1) și (2) **rularea 1.6
însăși**, judecată cu aceeași regulă ca 1.7: are peste 2 ore, deci decide și R-S3 (puterea după 2 h), pe care proba de 25 min
n-a putut-o decide. Dacă 1.6 iese bine după §3, de la mine noaptea 1.7 poate porni (§4). Hotărârea rămâne a centrului.
**Dar:** pentru 1.7 lipsește pachetul de noapte (rețeta de 304 min); cel de pe stick (S181) e de 152 min — §6.1.

## 2. Ce e diferit la K1 față de noaptea de stabilitate (de ce regula veche nu se poate lua neschimbată)

| | Noaptea de stabilitate (13→14) | K1 (1.6 / 1.7) |
|---|---|---|
| Forma | lot 6, un lot pe pas, ~70,6 ms | lot 6 × adunare 4 = 24 de ferestre pe pas (1.4), **~271,1 ms** (CALCUL) |
| Capătul obișnuit | toți cei 400 000 de pași | **bugetul rețetei** (152 / 304 min): rândul `… (oprita la bugetul retetei dupa pasul R din M, P6-435 f)` |
| Pași | 400 000 | **~33 600 (1.6) / ~67 300 (1.7)** (CALCUL `predicted_steps`, fără punctele de control); pachetul S181 are ferestre doar pentru 36 446 (§6.1) |
| Rândurile `procesorul in pasul` | fiecare al 1 000-lea | fiecare al **100**-lea (sub 100 000 de pași, `TRAIN_513_STEPS_2H`) |
| Datele | generatorul S141 | `ferestre.bin` al pachetului S181, pregătite pentru toți pașii înaintea pasului 1 |

Două găuri ale regulii vechi pe K1: (a) N3 (3.8) cere `n / R` cu n = R, dar OS-ul scrie n = R și după o **oprire de urgență /
`ore-max`** (aceeași cale, C-200) — N3 ar ieși DA pe o noapte tăiată; (b) D1–D3 se întreabă doar peste 150 % și pe ferestre
fixe (pașii 11–20 000 față de ≥ 100 000), care la 67 000 de pași nu există.

## 3. Regula (pe raportul de pe stick, copiat întreg de centru în `rezultate/os-automat/<data>/`)

### 3.1 N1–N3 (pasul 3.8), lotul cerut = 6
- **N1 căldura:** neschimbat (`kw ceas termic rezumat`: fără `; oprirea ceasului:` și cel mult 79 °C = DA; 80–84 °C = DA cu
  atenție; oprire sau ≥ 85 °C = NU; rândul lipsă = NEDECIS).
- **N2 memoria:** neschimbat (arena lot 6, ≥ 256 MiB rămași, 0 greutăți / valori de punct care nu sunt numere, `numere: DA`,
  heap-ul `pe parcurs` crescut ≤ 64 MiB).
- **N3 erorile plăcii (NOU pentru K1):** DA dacă există raportul final, rularea s-a terminat **la bugetul rețetei** (sau cu toți
  pașii), n = R, partea #513 `TRECE` și lanțul trecut; **NU** dacă rândul spune `oprita de urgenta` (C-200 sau `ore-max`), dacă
  n < R, `NU TRECE` sau lanțul oprit în alt loc; NEDECIS fără raport final (`== INTRERUPT` / fără `REZULTAT`).
- **Pentru 3.8:** doar 1.7 intră în numărătoarea celor 7 nopți (N1, N2, N3 fiecare DA sau NU); 1.6 nu e noapte.

### 3.2 R-S1…R-S3 (scurgerea #513), aceleași praguri ca în `C-197_SCURGEREA_513.md` §7
- **R-S1** heap-ul de dinainte → de după pași ≤ 0,5 KiB × pași (la 67 000 de pași: ≤ 32,7 MiB).
- **R-S2** pasul întreg (rândurile `procesorul in pasul`, medianele) în ultimul sfert ≤ 110 % din primul sfert (pașii 11…n/4).
- **R-S3** prima citire a puterii plăcii la cel puțin 2 h de la pornirea rulării (rândurile agentului OS) ≥ 250 W.
  Nicio citire după 2 h = NEDECIS.

### 3.3 D1–D3 (de ce încetinește), re-înregistrate
Se întreabă **doar dacă R-S2 = NU** (nu la 150 % ca înainte). Timpurii = primul sfert, târzii = ultimul sfert (rândurile cu punct
de control lăsate deoparte). Pragurile rămân cele din `C-197_NOAPTE_1314_PUTERE_MICA.md` §4: **D1** placa așteaptă procesorul
(așteptarea târzie ≤ max(25 %, 2 ms) din cea timpurie și pregătirea târzie ≥ pregătirea + așteptarea timpurii; NU dacă
așteptarea târzie ≥ cea timpurie); **D2** nodurile alocatorului ≥ 10 ×; **D3** pregătirea poartă ≥ 70 % din creștere.
R-S2 = DA → D1–D3 „fără obiect”.

### 3.4 Informativ (nu decide nimic)
Pașii făcuți în buget față de CALCUL (33 640 / 67 281 la 271,1 ms); mediana pașilor `pe parcurs`; cea mai mare temperatură.

## 4. Sfatul meu înaintea nopții 1.7 (`gate_for_night`)

- **GATA de la Cyber-GPU** dacă pe 1.6: N1, N2, N3, R-S1, R-S2, R-S3 toate DA **și** G1 (proba P6-470, lista liberă) = DA.
- **NU ÎNCĂ** dacă oricare e NU: atunci numesc rândul care a dat NU, iar OS-ul îl rezolvă înainte de noapte.
- **NEDECIS** (lipsește raportul 1.6 sau verdictul G1): centrul hotărăște fără sfatul meu.

## 5. Predicțiile (scrise ÎNAINTE)

Pe o construcție OS cu P6-470 (lista liberă) și P6-471 (punctul păzit), rândul K1 lot 6 × adunare 4, `--start-pachet
--ferestre-pachet --rata-kronos`:

| | 1.6 (152 min) | 1.7 (304 min) |
|---|---|---|
| N1 DA, cel mult 72 °C | 90 % | 90 % |
| N2 DA | 80 % | 80 % |
| N3 DA (capătul la buget e dovedit doar în QEMU) | 75 % | 75 % |
| R-S1 DA | 85 % | 85 % |
| R-S2 DA | 80 % | 75 % |
| R-S3 DA (placa lucrează ~100 % din pas: 4 micro-loturi la rând) | 80 % | 80 % |
| D1–D3 „fără obiect” | 80 % | 75 % |
| pașii în buget | 31 000–34 500 (70 %) | 62 000–69 000 (70 %), doar cu un pachet de noapte (§6.1) |
| sfatul §4 = GATA (cu G1 DA) | 60 % | — |

## 6. Pentru OS, centru și Kronos (fără nicio schimbare la placă)

1. **Lipsește pachetul de noapte (cel mai important; pentru centru și Kronos):** pe stick / `CYBERDATE` e doar pachetul
   `S181_R0_t152_s1163_start`: rețeta lui are bugetul de **152 min** și ferestre pentru **36 446 de pași** (874 704 ferestre,
   `PACHET_OS.md` §S181). OS-ul primește doar pachete fără bucăți din acel dosar (`antrenare_mini.rs`, `package_windows_513`).
   Cu el, „1.7” s-ar opri la bugetul de 152 min — ar fi încă o rulare 1.6, nu noaptea. Noaptea K1 (comparată cu
   `S184_R0_t304_s1163`) cere un pachet cu rețeta de 304 min și ferestre pentru ~67 300 de pași OS (CALCUL); la Kronos scrie
   „niciun pachet nou din S184 … doar dacă îl cere centrul, separat”. **Întrebare pentru centru:** cereți pachetul de noapte
   înainte de 1.7 (altfel regula de aici rămâne doar pentru 1.6).
2. **`--pasi-513 N` = cel mult ferestrele pachetului, nu 400 000:** ferestrele pentru toți cei N pași (× 4 micro-loturi) se
   pregătesc în memorie **înaintea** pasului 1 (`gpu_i14.rs` → `package_windows_513(…, per_step, steps)`). Pentru 1.6:
   N = 36 446 (tot pachetul S181); CALCUL: 152 min ajung pentru ~33 640 de pași, deci oprirea vine la buget, cu ~8 % rezervă.
   Dacă pasul iese sub ~250 ms, rularea se oprește la capătul ferestrelor înainte de buget (capăt „toți pașii”, tot N3 DA;
   comparația cu Kronos o judecă Kronos în 1.8).
3. `ore-max` peste buget (de ex. 4 pentru 1.6, 7 pentru 1.7): o oprire la `ore-max` = N3 NU.
4. Centrul: pe lângă raport, prima citire a puterii la ≥ 2 h (rândul agentului) în aceeași notă — e R-S3.
