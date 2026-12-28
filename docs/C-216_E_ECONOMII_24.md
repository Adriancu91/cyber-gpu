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

## 3. Rezultatul T539

(după rulare)
