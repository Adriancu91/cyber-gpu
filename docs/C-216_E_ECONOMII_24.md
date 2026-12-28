# C-216 (E) a + c + d — „fără `acc`” la 16 / 20 / 24 de straturi, porțile pe ambele faze, ce cere lanțul la 3 × 8

Sesiunea Cyber-GPU 537, 28 dec 2026, 18:06– (ora României), în cloud, **FĂRĂ placă**. Ordinul: C-216 (E) din `COMENZI.md`
(Adrian, 28 dec 17:45 / 17:46; centrul 17:48): (a) „fără `acc`” (VITEZA nr. 5) → regula de trecere la bit și predicția pentru 16, 20
și 24 de straturi; (c) predicțiile de poartă pe ambele faze pentru 20 × 768 și 24 × 768 la 3 × 8 și, cu economiile, la 6 × 4; (d) ce
cere lanțul la lotul 3 × 8. Partea (b) (R-4 „refac în loc să țin”, program + probă în SIMULARE) e cod și rămâne pentru sesiunea următoare.
**Nimic de aici nu e pentru 5 ianuarie și nimic nu merge pe placă din această sesiune.**

**Etichete:** MĂSURAT = cifră din raportul plăcii; SIMULARE = modelul `gpu-sim`; CALCUL = socoteală pe gazdă cu biblioteca noastră;
DEDUS = estimare / judecată; NECUNOSCUT.

## 0. Ce am găsit citind codul (înaintea predicțiilor)

1. **„Fără `acc`” nu scoate 4 B / greutate întregi, ci 4 B / greutate − 48 MiB.** Varianta A (aleasă în sesiunea 492) păstrează locul `tab`
   pentru tabelul de simboluri (16.384 × 768 × 4 B = 50.331.648 B, aceeași mărime la orice număr de straturi; `NoG::extra_bytes`).
   Socoteala noastră din C-215 (T538, sesiunea 536) și cea a reviziei (`MAI-MARE.md` r. 65: −482 / −590 / −698 MiB) au scăzut tot `acc`:
   **amândouă cu 48 MiB prea mult** la fiecare formă. Verdictele C-215 nu se schimbă (§3 de mai jos le reface), dar cifrele corecte sunt
   −434 / −542 / −650 MiB la 16 / 20 / 24 de straturi.
2. **„Fără `acc`” există doar pe faza pe simboluri.** Pe faza pe bucăți, `inapoi:simboluri` e programul `EmbBackK` (suma ori 1 / K), nu
   `EmbBack`; harta lui `g` (`no_g_map`) nu-i știe rolul și refuză lista (corect: o lansare care atinge `g` fără rol = greșeala K4). Deci
   pe faza pe bucăți `acc` rămâne. Nu contează pentru poartă: faza pe bucăți are mereu loc (+2.000 MiB și peste).
3. **Biții nu depind de numărul de straturi.** La micro-loturile 1 … n−1 se schimbă doar trei feluri de lansări, fiecare strat având
   aceleași: 4 produse dW pe 8 biți (pe `rs_res` cu `res = C`, același `fadd.ftz` ca `vadd`), 8 sume pe coloane (`colsum_tab_add`, același
   `fadd.ftz`), plus o singură dată capul, pozițiile și tabelul (cu `vadd` doar pe tabel, ordinea de azi). Mai multe straturi = mai multe
   lansări de aceleași feluri, nu altă aritmetică. Ce se poate verifica pe gazdă: harta la 16 / 20 / 24 (CALCUL) și adunarea la n = 8
   (SIMULARE, modelul mic) — T510a a mers doar la n = 4.
4. **Lotul 3 × 8 n-a rulat niciodată pe placă.** În `rezultate/` din hub nu e niciun rând `lot 3 x 128`; rândul (m) al probei DP
   (memoria 12 × 768 la 3 × 8) și noaptea B (16 × 768 la 3 × 8) au rămas nerulate. OS-ul îl are (`--adunare-loturi-8`, P6-602, doar cu
   `--zone-comune`), iar poarta îl primește (`model_mare::budget`: n ∈ {1, 2, 4, 8}, lot × n ≤ 24). Pasul la 3 × 8 e DEDUS (revizia: ~+15 %).
5. **R-4 la poartă:** `act` (rows × 3.072 × 4 B pe strat) și `h1`, `h2` (2 × rows × 768 × 4 B) sunt zone separate pe fiecare strat
   (`Layer::act`, `h1`, `h2`); R-3 scoate doar `dlogits` / `dwide`, R-8 doar strânge P, deci R-4 nu se suprapune cu ele. La lot 6:
   36 + 18 = 54 MiB pe strat; la lot 3: 27 MiB. R-4 **nu e scris** (partea b): economia lui la poartă e CALCUL pe mărimea zonelor,
   dar că arena chiar le poate scoate e DEDUS până la program.

## 1. Predicțiile (scrise ÎNAINTEA testului T539; regula nu se schimbă după cifre)

Liberul: 7.474 MiB (MĂSURAT, A4), rezerva 256 MiB, „la limită” sub 512 MiB (`model_mare`). Poarta = drumul OS-ului ca în T538
(`model_mare::budget` − R-8 − R-3 pe simboluri; pe bucăți planul pe bucăți după R-3). Marjele în MiB peste rezervă.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| VA-1 | Harta lui `g` pe faza pe simboluri, 16 / 20 / 24 × 768, la 6 × 4 și 3 × 8 (CALCUL) | `no_g_map` primește lista; dW = 4 L, sume = 8 L + 2, câte 1 `cap-dW` / `pozitii` / `simboluri`; zonele scrise acoperă **tot** `g` (4 · greutăți); semnele „adună” = 12 L + 2 (194 / 242 / 290); `NoG::new` primește n = 4 și n = 8 | DA, 85 % |
| VA-2 | Câștigul (CALCUL) | `saved_vs_accum` = 4 · greutăți − 50.331.648 B **exact**, la n = 4 și la n = 8: **455.202.816 / 568.608.768 / 682.014.720 B** (434,1 / 542,3 / 650,4 MiB) | DA, 95 % |
| VA-3 | Faza pe bucăți (CALCUL) | `no_g_map` **refuză** lista planului pe bucăți (6 × 4 și 3 × 8, la toate trei formele), cu motivul „atinge g si nu are rol” | DA, 80 % |
| VA-4 | Adunarea la n = 8 (SIMULARE, modelul mic 2 × 128 al T510a, 1 pas, 8 loturi diferite) | fără `acc` = calea de azi **la bit**: cele 8 pierderi, norma, suma din `g`, greutățile; paza: 0 la micro-lotul 0, același număr la 1 … 7; fără semne: greutăți diferite și paza refuză | DA, 85 % |
| PG-1 | 20 × 768 la 3 × 8, azi (fără economii noi) | simboluri **+1.811 ± 5**, bucăți **+3.398 ± 5** → ambele INCAPE | DA, 90 % |
| PG-2 | 24 × 768 la 3 × 8, azi | simboluri **+832 ± 5** (INCAPE), bucăți **+2.707 ± 5** | DA, 90 % |
| PG-3 | 20 × 768 la 6 × 4, cu „fără `acc`” | simboluri **+218 ± 5** → LA LIMITĂ (doar probă) | DA, 85 % |
| PG-4 | 20 × 768 la 6 × 4, „fără `acc`” + R-4 (`act`, `h1`, `h2`) | simboluri ≥ 512 → INCAPE (socotit **+1.298 ± 10**) | DA, 85 % |
| PG-5 | 24 × 768 la 6 × 4, „fără `acc`” + R-4 | simboluri între 0 și 511 → LA LIMITĂ (socotit **+263 ± 10**); fără R-4: NU ÎNCAPE (**−1.033 ± 5**) | DA, 70 % |
| PG-6 | Faza pe bucăți la 6 × 4 (cu `acc`, VA-3) | 20 × 768 **+2.848 ± 5**, 24 × 768 **+2.065 ± 5** → INCAPE: economiile nu sunt cerute pe bucăți | DA, 90 % |
| CL-1 | Lanțul la 3 × 8 (CALCUL, 16 / 20 / 24) | planul pe simboluri la lot 3 se construiește cu opțiunile nopții; lista cu n = 8 (`step_mixed_accum`) trece prin `attn_tc_list` / `attn0_tc_list` / `attn_fwd_tc_list` și prin `q8_train::plan` (8 biți); planul pe bucăți la lot 3 se construiește; poarta primește (3, 8) | DA, 80 % |

Rezultatul: §3 (scris după rulare).

## 2. Regula probei pe placă pentru „fără `acc`” la 16 / 20 / 24 (scrisă acum, înaintea oricărei cifre; după legarea în OS)

Regula de la 12 × 768 (R-V5a … R-V5c, sesiunea 492) se întinde așa, fără altă toleranță:
- **Unde se judecă la bit:** doar unde martorul (același candidat, același rând fără opțiune) încape. Deci **16 × 768 la 6 × 4**, **20 × 768 la
  3 × 8** și **24 × 768 la 3 × 8**. La 20 × 768 și 24 × 768 pe 6 × 4 martorul NU ÎNCAPE: acolo nu există comparație la bit (vezi PG-3 … PG-5).
- **Rândul:** 200 de pași pe faza pe simboluri, aceeași pornire, doar `punct-proba.ck` (sau nimic); opțiunea OS „fără acc” pe rândul-probă.
- **R-V5a-L:** cele 200 de pierderi **la bit** cu martorul (85 % la fiecare formă).
- **R-V5b-L:** memoria liberă raportată după arenă = martorul **+434 / +542 / +650 MiB ± 2 MiB** (16 / 20 / 24; 90 %).
- **R-V5c-L** (de informare): pasul cel mult egal cu al martorului (DEDUS: adunările mută ~0,42 din octeții de azi).
- **Trece doar cu R-V5a-L și R-V5b-L DA, la fiecare formă separat.** O formă care pică nu o oprește pe alta; 12 × 768 rămâne proba de bază.

## 3. Rezultatul T539 (după rulare; predicțiile de la §1 neschimbate)

`cargo test --release -p nvidia-ga104 --test calc_c216_economii_24 -- --nocapture` (CALCUL, 1 / 1 PASS) și
`cargo test --release -p nvidia-ga104 --test sim_c168_p3_treapta_pe_lansare -- t539_` (SIMULARE, 1 / 1 PASS; T510a trece și el).

| # | Cifra | Verdict |
|---|---|---|
| VA-1 | 16 / 20 / 24 × 768, la 6 × 4 și 3 × 8: dW **64 / 80 / 96**, sume **130 / 162 / 194**, câte 1 cap / poziții / simboluri; acoperit **100 %** din `g` (505.534.464 / 618.940.416 / 732.346.368 B); semne **194 / 242 / 290**; `NoG` primește n = 4 și n = 8 | **DA** |
| VA-2 | câștigul **455.202.816 / 568.608.768 / 682.014.720 B** = 434,1 / 542,3 / 650,4 MiB, același la n = 4 și n = 8; `tab` = 50.331.648 B | **DA** |
| VA-3 | faza pe bucăți refuzată la toate 6: „fara g: o lansare atinge g si nu are rol” (`EmbBackK`) | **DA** |
| VA-4 | n = 8 (SIMULARE): cele 8 pierderi, norma, `g` și greutățile **la bit** cu calea de azi; paza 0, apoi 26 la micro-loturile 1 … 7; fără semne: 393.796 din 2.502.144 de greutăți greșite, paza refuză „semn neaplicat” | **DA** |
| PG-1 | 20 × 768, 3 × 8: simboluri **+1.811**, bucăți **+3.398** | **DA** (INCAPE / INCAPE) |
| PG-2 | 24 × 768, 3 × 8: simboluri **+833**, bucăți **+2.707** | **DA** (INCAPE / INCAPE) |
| PG-3 | 20 × 768, 6 × 4, fără `acc`: **+218** | **DA** (LA LIMITĂ) |
| PG-4 | 20 × 768, 6 × 4, fără `acc` + R-4: **+1.298** | **DA** (INCAPE) |
| PG-5 | 24 × 768, 6 × 4: fără `acc` **−1.033** (NU), + R-4 **+263** | **DA** (LA LIMITĂ) |
| PG-6 | 6 × 4 pe bucăți (cu `acc`): 20 × 768 **+2.848**, 24 × 768 **+2.065** | **DA** |
| CL-1 | lot 3: lista nopții cu n = 8 trece prin cele trei rescrieri ale atenției (544 / 676 / 808 lansări) și prin `q8_train::plan`; planul pe bucăți se construiește; poarta primește (3, 8) | **DA** |

Predicțiile: **11 / 11.** Pragurile nu s-au schimbat. Marjele în MiB peste rezerva de 256, la liberul MĂSURAT 7.474 MiB (CALCUL).

**Tabelul porții (simboluri; bucățile cu `acc`, neatinse de economii):**

| Forma, lotul | Azi | Fără `acc` | Fără `acc` + R-4 (`act`, `h1`, `h2`) | Bucăți |
|---|---|---|---|---|
| 16 × 768, 6 × 4 | +1.035 INCAPE | +1.469 | +2.333 | +3.631 |
| 16 × 768, 3 × 8 | +2.790 INCAPE | +3.224 | +3.656 | +4.088 |
| 20 × 768, 3 × 8 | **+1.811 INCAPE** | +2.354 | +2.894 | +3.398 |
| 24 × 768, 3 × 8 | **+833 INCAPE** | +1.483 | +2.131 | +2.707 |
| 20 × 768, 6 × 4 | −324 NU | +218 LA LIMITĂ | **+1.298 INCAPE** | +2.848 |
| 24 × 768, 6 × 4 | −1.683 NU | −1.033 NU | **+263 LA LIMITĂ** | +2.065 |

## 4. Pe scurt (pentru Adrian și centru)

- **24 × 768 încape azi pe placă, fără nicio economie nouă, la lotul 3 × 8** (+833 MiB peste rezervă pe faza strâmtă; +2.707 pe bucăți). La fel 20 × 768
  (+1.811). Asta e calea cea mai scurtă spre 24 de straturi: nu cere cod nou în bibliotecă, doar lista formelor din OS (e25-drum24) și probele.
- **Cu lotul de azi (6 × 4), 20 × 768 cere ambele economii** (fără `acc` + R-4 → +1.298), iar **24 × 768 ajunge doar la limită** (+263, doar ca probă),
  tot cu ambele. 6 × 4 e mai iute pe simbol decât 3 × 8 (revizia: ~15 %, DEDUS), deci economiile cumpără viteză, nu loc.
- **Corectură la C-215 (a noastră și a reviziei):** „fără `acc`” câștigă cu 48 MiB mai puțin decât am scris (tabelul de simboluri rămâne): 434 / 542 / 650 MiB.
  Niciun verdict din C-215 nu se schimbă.
- **„Fără `acc`” e la bit și la 16 / 20 / 24 de straturi și la adunarea în 8** (CALCUL pe hartă + SIMULARE la n = 8), dar doar pe faza pe simboluri. Regula
  probei pe placă: §2. Nimic MĂSURAT; OS-ul n-a legat încă opțiunea.

## 5. (d) Ce cere lanțul la lotul 3 × 8

1. **În bibliotecă: nimic nou.** Planurile la lot 3 (ambele faze) se construiesc cu opțiunile nopții; lista cu 8 micro-loturi trece prin rescrierile atenției
   și prin lanțul pe 8 biți (CL-1); poarta îl primește; `Accum` / `NoG` primesc n = 8; tăierea normei urmează cele 8 micro-loturi (P6-602, K1).
2. **În OS: lista formelor** (`model_mare::check_shape` primește deja 1 … 24 de straturi la E 768; rețeta pachetului, L2, primește azi doar 12 sau 16) —
   lărgirea la 20 / 24 e a sesiunii e25-drum24 + OS, doar pe rând-probă. `--adunare-loturi-8` cere `--zone-comune` (cum e azi).
3. **Pe placă: lotul 3 × 8 n-a rulat niciodată** (niciun rând `lot 3 x 128` în `rezultate/`). Primul lucru de măsurat la 3 × 8, înaintea oricărei probe de 4.000
   de pași la 24 × 768: rândul scurt (m) din proba DP (12 × 768 la 3 × 8, 20 de pași) sau direct poarta + 200 de pași la 24 × 768 cu `punct-proba.ck`.
   Predicția pentru acea probă (scrisă acum, înaintea cifrei): rândul porții `24 x E 768 la 3 x 8 … -> INCAPE (marja 833 ± 40)` la liber 7.474 ± 40;
   toate pierderile și normele numere; `punct.ck` neatins. Pasul: NECUNOSCUT (DEDUS ~597 ms, revizia).
4. **Faza pe bucăți la 3 × 8 cu zonele comune** n-are scenariu în OS (R6-1 al reviziei OS) — rămâne de probat în QEMU înaintea plăcii (OS).

## 6. Nevăzut și ce n-am făcut

- R-4 (partea b) nu e scris: economia lui la poartă e mărimea zonelor (CALCUL), nu o arenă construită. Următoarea sesiune: programul + proba în SIMULARE.
- Nimic legat în cod: T539 doar citește biblioteca. Nicio cerere de probă nouă; proba „fără `acc`” cere întâi legarea în OS.

## 7. Adăugire (sesiunea 542, după `E-CYBERGPU-541.md` al reviziei motorului, R60-1): heap-ul procesorului la punctele de control

Tabelul de încăpere de mai sus și poarta `model_mare` numără **doar VRAM-ul plăcii**. Revizia (`e25-revizie-motor`, din `PF4-RAPORT.md` R60-1) arată
că la 24 × 768 **heap-ul procesorului** poate fi plafonul la scrierea unui punct de control, dacă **două rânduri rulează în aceeași pornire**: vârful e
~3 × punctul (punctul de 24 × 768 ≈ 2.095 MiB), adică ~8,1 din 8,2 GiB (CALCUL al reviziei, nu al nostru; nemăsurat). E cod OS (`punct_control.rs`),
nu al bibliotecii — noi nu-l schimbăm. Ce înseamnă pentru proba de 24 × 768: verdictul „INCAPE” de la §3 / §5 e despre placă; pentru o pornire cu
două rânduri de 24 × 768 contează și heap-ul OS-ului. **Lista aleasă de centru (28 dec 21:51,
`echipa-25/e25-drum24/gata/LISTA-PROBA-24-marire.txt`) are chiar două rânduri `--mareste-24` în aceeași pornire**, deci grija se pune: e de verificat
de OS (în QEMU / pe cod) înaintea probei, nu de noi. Nu schimbă nicio predicție scrisă a noastră. Predat centrului și OS-ului în `stare/cyber-gpu.md`.
