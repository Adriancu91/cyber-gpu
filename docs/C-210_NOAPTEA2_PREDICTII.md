# C-210, notele centrului 26 dec 09:15 / 09:25 / 09:31 / 09:44 — P624, noaptea 2, 16 × 768 cu toate economiile, reparația țintită

Sesiunea Cyber-GPU 517, 26 dec 2026, 10:06– (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă, din rapoartele centrului), SIMULARE (`gpu-sim`), CALCUL (socoteala bibliotecii, test pe gazdă),
DEDUS (adunare de cifre), PRESUPUS (fără temei măsurat). Ce am citit: hub `rezultate/2026-12-26-workstation-p624/REZULTAT.md`,
notele C-210 / C-205 din `COMENZI.md` (09:15, 09:25, 09:31, 09:44), `idei/2026-12-26-adrian-a-doua-parere-proiectul-de-idei.md` (doar
titlul notei), sursele `tools/nak/attn_back_tile_tc16_v4.comp`, `attn_back_tile0_tc_v4.comp`, `nvidia_ga104::model_mare`.

**Ordinea commit-urilor:** §1–§4 (verdictul P624 și toate predicțiile) urcă ÎNAINTEA testului T527 (§5, scris după). Regulile nu se
schimbă după cifre.

## 1. Verdictul P624 (paza pe două locuri de lot, `cand-834l`, 08:44–09:03, MĂSURAT de centru)

| | Ce scrisesem înainte | A ieșit | Verdict |
|---|---|---|---|
| P624-1 (aceiași biți) | paza nu schimbă nimic fără NaN (`C-210_NAN_VERDICT_A.md` §3: „fără depășire, fiecare pas e exact cel de azi”) | RP-1 `d9d420c775fca441` / `056b0e56f741d082` la ambele | **DA** |
| P624-2 (costul) | ~0,1–1 ms pe pas, DEDUS (§3 al aceluiași document; nu o predicție cu regulă) | 273,472 → 275,307 ms = **+1,835 ms (+0,67 %)** | **DA** la pragul probei (5 %) și sub pragul lui Kronos (2 %); **socoteala mea a fost prea mică** (de ~2×) |

**De unde vin cei +1,8 ms (DEDUS din tabelul centrului):** `placa ms pe pas` nu crește (273,661 → 273,161), deci placa nu lucrează mai
mult; costul e la gazdă: cele 7.992 de părți se trimit **după** verdictul pasului dinainte (citirea normei + hotărârea), nu cât placa
lucra pasul dinainte. Ce nu se mai ascunde e trimiterea însăși (pregătirile sunt gata, 0 aruncate). Nu propun nimic: +0,67 % e sub 2 %.
**Neprobat** (cum scrie și centrul): refacerea unui pas și reluarea dintr-un punct scris la S < 16.384 în forma cu două locuri.

**„Întrebarea rămasă” (rândul `check` de la L3-B):** răspunsă la sesiunea 515 (`docs/C-210_L3_VERDICT.md`): lipsa e firească (rândul se scrie
doar în rezumatul de la capăt, iar oprirea la NaN iese înainte); `check` a rulat pe pasul 88.001 și a trecut. Nota OS:
`integration/cyber-universe/C-210_L3_check_la_NaN.md` + `C-210_R8_rand_dupa_prima_lista.md` (rândul scris după prima listă, ca să nu se mai piardă).

## 2. Proba scurtă a rândului de noapte (R8N-1…4) — îndreptarea centrului de la 09:25

Centrul: 2.402 MiB (R8P) = R-1 + D-1 + R-8, **fără** R-3; 2.252 = R-1 + D-1 + R-3; toate patru, socotit ~2.630. **Se potrivește cu predicția
mea** (`docs/C-210_R8P_VERDICT.md` §3, scrisă la 516): R8N-1 cere +378 ± 4 MiB între rândul cu și fără `--p-impaturit` și +606 ± 6 față de
rândul fără R-3 / R-8 (2.024 + 606 = **2.630**; 2.252 + 378 = 2.630). Regulile R8N-1…4 rămân **neschimbate**, cuvânt cu cuvânt. Adaug doar
forma absolută, ca ajutor de citire (nu e o regulă nouă): rândul de noapte cu toate patru și paza pe două locuri → `liber dupa arena`
**2.630 ± 10 MiB** pe faza pe simboluri. Paza pe două locuri nu ia memorie în plus (DEDUS: martorul P624 avea deja cele două locuri de lot,
`7.992 părți trimise cât placa lucra pasul dinainte`).

## 3. Încăperea 16 × 768 cu toate economiile (probă de încăpere, fără puncte) — predicțiile

Forma: 16 × 768 (mărit din modelul antrenat, G-1), lot **6 × 4**, starea AdamW pe placă, `--zone-comune --greutati-o-data
--fara-zone-moarte --p-impaturit` + paza pe două locuri, un rând scurt fără puncte (`ceas` scurt, nimic scris). Liberul înaintea arenei:
**7.454 MiB** (DEDUS la T516 C1 din rândul Z; între cele două cifre MĂSURATE vechi 7.372 / 7.474). Socoteala porții: `model_mare::gate`
(rezerva 256 MiB; „ÎNCAPE” = cel puțin 512 peste rezervă), neschimbată.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| I16-1 | R-3 la 16 straturi (CALCUL, `with_dead_zones_out`) | arena scade cu **228,0 ± 0,1 MiB**, ca la 12 (`dlogits` și `dwide` nu țin de straturi) | DA, 85 % |
| I16-2 | R-8 la 16 straturi (CALCUL, `with_folded_p`) | arena scade cu **504,0 ± 0,1 MiB** (31,5 pe strat × 16) | DA, 90 % |
| I16-3 | R-3 + R-8 împreună la 16 (CALCUL) | economia = I16-1 + I16-2 exact (în orice ordine) | DA, 90 % |
| I16-4 | poarta cu toate patru, la 7.454 | **ÎNCAPE**: marja peste rezervă între +850 și +1.150 MiB | DA, 80 % |
| I16-5 | **pe placă:** `liber dupa arena` pe faza pe simboluri | între **1.100 și 1.450 MiB** (socotit 7.454 − 6.915 + 228 + 504 ≈ 1.271) | DA, 70 % |
| I16-6 | **pe placă:** rândul pornește și ține | niciun refuz al porții / R-3 / R-8, `check: DA`, `p-impaturit: DA, rescrise 16/16/16`, toate pierderile și normele numere | DA, 80 % |
| I16-7 | **pe placă (informativ):** pasul | 300 … 405 ms (~356 ms DEDUS la T511, −~7 ms greutăți o dată, +0,67 % paza, ± 15 %) | DA, 75 % |

Proba de încăpere **trece doar cu I16-5 și I16-6 DA**. Dacă rândul se oprește înainte ca rândul `liber dupa arena` să fie scris (vezi nota OS
a rândului după prima listă), I16-5 e NEDECIS, nu NU. Ce nu se probează aici: calitatea (pierderea scade?) — e a nopții, nu a încăperii.
**Ce e nou pentru placă:** forma de 16 straturi cu toate economiile (aceleași programe ca noaptea de 12; de 16 ori pe strat, `rescrise 16/16/16`).
Rămâne de văzut de sesiunea OS dacă bucla nopții primește un pachet de 16 straturi (L2 din `DRUMUL-B.md`); asta nu e la noi.

## 4. Reparația țintită (nota 09:44): produsul din atenția înapoi pe 32 de biți doar la straturile 0 și 1 — CALCUL / PRESUPUS

**Ce e azi (CITIT):** atenția înapoi a unui strat = două programe. `attn_back_tile0_tc_v5` (în noapte: `_fold`) face dP = dO·Vᵀ pe circuitele
f16 și scrie dS pe **32 de biți** în zona [B, H, T, T]; `attn_back_tile_tc16_v4` (`_fold`) face dQ = dS·K, dK = dSᵀ·Q, dV = Pᵀ·dO: citește
dS, P, dO **pe 32 de biți**, le rotunjește la f16 (`packFloat2x16`) în memoria comună și înmulțește pe circuitele f16 cu sumă pe 32 de biți.
Depășirea (514: între 16 și 32 nescalat, de 4–8× peste f16 la S = 16.384) se naște **la rotunjirea în f16** a lui dS·S sau dO·S.
Toate zonele din memoria plăcii sunt deja pe 32 de biți → reparația nu cere zone noi.

**Două forme (alegerea e a lui Kronos):**
- **A — tot produsul pe 32 de biți la straturile 0 și 1** (FFMA, fără circuitele f16). Fiecare pas al acestor straturi dă alți biți decât
  azi (sumele f32 au altă rotunjire decât produsele f16), deci **schimbă matematica la fiecare pas**, nu doar la o depășire.
- **B — f16 ca azi, cu ocolirea pe 32 de biți doar pe plăcile care ar depăși:** maximul |v|·S al plăcii (64 × 64) se ia din registrele pe
  care le rotunjim oricum; dacă trece de 65.504, placa aceea se face pe FFMA. Fără depășire: **exact lanțul de azi** (aceleași cuvinte f16,
  aceleași produse).

**Socoteala (CALCUL pe forma nopții: lot 6 × 4, 12 capete, T 512, d 64, 36 de plăci 64 × 64 pe cap sub diagonală):** un produs pe strat
și micro-lot = 72 · 36 · 2 · 64³ = **1,359·10⁹** operații; patru produse (dP, dQ, dK, dV) = 5,44·10⁹; straturile 0 și 1 × 4 micro-loturi
= **4,35·10¹⁰ pe pas**. La vârful FFMA al plăcii (6.144 de nuclee × 2 × ~1,77 GHz ≈ 21,7·10¹² pe s, din fișa publică) = 2,0 ms; programele
noastre (NAK) ating PRESUPUS 25–50 % → 4–8 ms. Azi aceste lansări durează ~7,5 ms pe pas (DEDUS din os-576: atenția înapoi 11,32 ms pentru
12 straturi pe micro-lot → 2 / 12 × 4) și stau mai ales după citiri, nu după produse.

| | A (tot pe 32 de biți, straturile 0–1) | B (ocolire doar la depășire) |
|---|---|---|
| Memoria plăcii | **+0 MiB** (zonele sunt deja f32); memoria comună a blocului ~2× (plăci f32: 16 KiB în loc de 8), mai puține blocuri pe SM | **+0 MiB**; memoria comună ca A doar dacă ocolirea e în același program |
| Programe noi | 2 variante (dS și produsele), în forma `_fold` (R-8 e în noapte), doar pe straturile 0 și 1: 16 QMD-uri pe pas cu altă adresă (și altă memorie comună) | aceleași 2 variante, cu ramura de ocolire; aceleași 16 QMD-uri |
| ms pe pas (PRESUPUS) | **+1 … +5 ms** (0,4–1,8 %) | **+0,1 … +0,8 ms** fără depășire (maximul plăcii: un FMNMX pe valoare + o reducere pe placă); pe o placă ocolită ca A |
| La bit, același pas | gradientele straturilor 2–11 și ale capului **la bit** (drumul înapoi coboară; 0–1 sunt ultimele); 0, 1 și tabelul simbolurilor altfel; dacă tăierea normei lucrează la pasul acela, factorul ei se schimbă și atinge toate actualizările | **tot pasul la bit** când nicio placă nu trece de 65.504 |
| La bit, pașii următori | **nu** (greutățile 0–1 diferă după pasul 1 → tot drumul înainte diferă) | da, până la prima depășire; după ea, altfel (cum ar fi și cu paza, care reface pasul la S / 2) |
| Ce acoperă | depășirile f16 din atenția straturilor 0–1 | aceleași; **nu** dX-ul pe 8 biți al liniarei qkv (K3), nici altă depășire în afara atenției |

**Recomandarea mea:** dacă paza lucrează des, **B** înaintea lui A: nu schimbă nimic din noaptea bună și costă puțin; A are nevoie de un A / B de
calitate (altă matematică la fiecare pas). Amândouă rămân în spatele unei opțiuni oprite implicit și trec întâi prin SIMULARE la bit.

**Predicțiile pentru o probă viitoare a lui B** (scrise acum; de judecat doar dacă Kronos o cere): TR-1 liberul ± 2 MiB față de rândul fără B
(90 %); TR-2 rândul martor din 88.000 (ca P624), 1.000 de pași fără depășire: RP-1 la bit (85 %); TR-3 pasul +0,1 … +0,8 ms (60 %);
TR-4 din 88.000, la pasul 90.290 cu S = 16.384: norma număr, **fără refacere** a pazei (55 %: urma `v 1` din 514 spune că poate fi și dO
dinaintea atenției, pe care B nu-l acoperă). Pentru A: TR-A1 pasul +1 … +5 ms (60 %); TR-A2 la pasul 1 gradientele straturilor 2–11 la bit
cu martorul (90 %), pierderile diferite de la pasul 2 (95 %). Trece (B) doar cu TR-1, TR-2 și TR-4 DA.

## 5. Rezultatul T527 (CALCUL, scris DUPĂ test)

`cargo test --release -p nvidia-ga104 --test calc_c210_i16_toate` (`crates/nvidia-ga104/tests/calc_c210_i16_toate.rs`): **1 / 1 PASS.**
Metoda reface întâi cifrele de la 12 straturi (R-3 239.075.840 B = T517, R-8 396.361.728 B = T525), apoi la 16:

| # | Cifra (CALCUL) | Verdict |
|---|---|---|
| I16-1 | arena 5.986,7861 MiB; R-3 **−228,0005 MiB** | **DA** |
| I16-2 | R-8 **−504,0000 MiB** | **DA** |
| I16-3 | împreună −732,0005 MiB = suma, aceeași în ambele ordini | **DA** |
| I16-4 | poarta: zone comune 6.915 MiB (LA LIMITĂ, ca la T511); cu R-3 + R-8 **6.183 MiB → marja +1.015 MiB, ÎNCAPE**; liber după arenă socotit **1.271 MiB** | **DA** |

I16-5…I16-7 rămân pentru placă. Pe scurt: **16 × 768 la 6 × 4 cu toate economiile încape** după bibliotecă (de la „la limită” +303 la
„încape” +1.015), fără starea în RAM și fără P comun. Liberul de 1.271 MiB e o socoteală, nu o măsurătoare.

## 6. Verdictul pe placă (sesiunea 524, 27 dec 02:10)

I16-5 **DA** (1.280 MiB), I16-6 **DA**, I16-7 **DA** (349,5 ms) → proba de încăpere **trece**; amănuntele: `docs/C-210_I16_VERDICT.md`.
