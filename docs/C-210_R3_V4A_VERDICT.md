# C-210, nota centrului 11:54 — verdictele R-V4a, R3a-1, R3a-2 (proba M / Z / O / Z-R3) și răspunsul despre `--faza-bucati`

Sesiunea Cyber-GPU 507, 25 dec 2026, 12:08– (ora României), în cloud, **FĂRĂ placă**. Proba: `cand-834e` (OS `3c7a01a`, P6-612 `--rata-pe-pas`
+ P6-613 `--fara-zone-moarte`), 25 dec 11:14–11:36, patru rânduri 6 × 4, 200 de pași, loturi sintetice, fără punct de control, fără faza pe bucăți.
Cifrele: `rezultate/2026-12-25-workstation-r3/REZULTAT.md` din hub și rapoartele `rezultate/os-automat/2026-12-25/ciclu-auto-20261225-1119`
(M), `-1125` (Z), `-1130` (O), `-1135` (Z-R3). Nimic din ce e aici n-a rulat la noi pe RTX 3070 Ti: cifrele sunt MĂSURATE de centru pe placă,
eu doar le-am citit și am aplicat regulile scrise înainte.

**Etichete:** MĂSURAT = cifră din rapoartele plăcii; CITIT = cod citit (OS `738dd068`, biblioteca `2970fab`); DEDUS = estimare.

## 1. Ce am verificat eu în rapoarte (nu doar în rezumatul centrului)

- `compara_pas_lung.py` (unealta e25-revizie-motor) pe rândurile pașilor, M față de fiecare: **1119 / 1125, 1119 / 1130, 1119 / 1135: 200 din 200
  identice ca text, REZULTAT: IDENTICE**, niciun rând „nu e un numar”.
- Rândul RP-1 la toate patru (r. 528 / 514 / 514 / 514): pierderile și normele celor 200 de pași **SHA-256 `49ac83a913f43a5e`**, greutățile de la
  capăt **SHA-256 `33b6bf2d358577d0`** — aceleași sume la toate. Asta e „la bit” pe biți, nu pe cifrele tipărite (lipsa de la `cand-834b`).
- Rata: rândul `--rata-pe-pas` (P6-612) la toate patru — „pasul k ia rata de la (k − 1) × 0,275 s”: rata nu mai depinde de ceas.
- Liberul după arenă (rândul RP-1): M **904**, Z **2 024**, O **2 024**, Z-R3 **2 252** MiB. Rândul R-3 (`-1135`, r. 531):
  `-228,0 MiB (dlogits + dwide) … check: 1965 QMD, 4 tacute … dead_zones::check: DA`.
- Mediana pasului (pașii 2–200): M 272,853, Z 274,867, O 269,368, Z-R3 274,779 ms.

## 2. Verdictele pe regulile scrise înainte (nu se schimbă după cifre)

Regulile: `docs/C-210_V4_GREUTATI_O_DATA.md` §2 (R-V4a / R-V4b; martorul lui O = Z), `docs/C-210_R3_ZONE_MOARTE.md` și nota OS
`integration/cyber-universe/C-210_R3_zone_moarte.md` (R3a-1…3; martorul lui Z-R3 = Z; „trece doar cu R3a-1 și R3a-2 DA”).

| Ce | Regula / predicția (scrise înainte) | Cifra (MĂSURAT) | Verdict |
|---|---|---|---|
| **R-V4a** (greutățile o dată: pierderile) | toate cele 200 de pierderi la bit cu martorul (90 %) | O = Z = M: 200 / 200 identice; aceeași SHA-256 a pierderilor + normelor și a greutăților de la capăt | **DA** (era NEDECIS la `cand-834b`) |
| R-V4b (pasul, a doua oară) | mediana −4 … −6 ms față de Z (60 %) | O − Z = **−5,499 ms** | **DA** (confirmă `cand-834b`: −5,712) |
| **R3a-1** (R-3: numerele) | pierderile și normele celor 200 de pași la bit (95 %) | Z-R3 = Z = M: aceeași SHA-256, 200 / 200 identice | **DA** |
| **R3a-2** (R-3: memoria) | liberul MĂSURAT +228 ± 4 MiB față de Z (85 %) | 2 252 − 2 024 = **+228 MiB** | **DA** |
| R3a-3 (informativ) | pasul ±1 % față de Z (90 %) | 274,779 / 274,867 = **−0,03 %** | DA (informativ) |
| Zonele comune (a doua oară) | ~1,1 GiB eliberați (verdictul `cand-834b`: 1 117 MiB) | Z − M = **+1 120 MiB** | DA (confirmă) |

**R-3, partea sigură: TRECE** (R3a-1 și R3a-2 DA). **VITEZA nr. 4: TRECE** (R-V4a și R-V4b DA). Față de azi (M), rândul cu tot ce a trecut
eliberează **1 348 MiB** (1 120 + 228) și, cu `--greutati-o-data`, pasul e cu **3,5 ms mai scurt** (−1,3 %). Niciuna nu schimbă vreun număr.

Ce nu spune proba (cinstit, ca și centrul): rândul O + R-3 împreună n-a rulat ca un singur rând (fiecare bucată e la bit față de M, deci DEDUS
că și împreună, dar nedovedit); doar 200 de pași, loturi sintetice, fără punct și **fără faza pe bucăți** — vezi §3.

## 3. Răspunsul la nota 10:37: merg `--zone-comune` și `--greutati-o-data` azi cu `--faza-bucati`?

Rândul nopții (`ciclu-auto-20261225-0737`, antetul) are `--faza-bucati --punct-513 4000 --ferestre-pachet --adunare-loturi-4`, iar la 88.000
e în **faza pe SIMBOLURI după faza pe bucăți** (r. 223 al raportului): în OS `patch_k = 0`, `after_k = 4`. Planul acestei faze e planul
obișnuit (`Plan::new_tiles3`, rezident), aceeași formă ca la proba de azi.

| Opțiunea | În faza a doua (azi, noaptea de la 88.000) | În faza pe bucăți (o rulare nouă de la pasul 0) |
|---|---|---|
| `--zone-comune` | **Nu are lipsa lui R-3. Sigur:** OS-ul o refuză doar fără adunare (`gpu_i14.rs` r. 15922), nu pe faza pe bucăți; semnătura punctului (`ckpt_513_signature`, r. 22659) nu o conține, deci punctul 88.000 e primit. **Merge la reluare: probabil** — nu am găsit nicio legare de `k == 0` pentru zonele comune (lista R25-1 nu le are), dar nicio rulare (QEMU sau placă) n-a combinat-o cu `--punct-513` reluat sau cu `--ferestre-pachet` (R6-1 al reviziei OS). | Nerefuzată de nume (sigur, CITIT). Pe planul pe bucăți (`new_patches_resident_tiles3`) zonele comune n-au niciun test la noi: **neprobat** (probabil merge: e aceeași schimbare în OS, nu în plan). |
| `--greutati-o-data` | **Altă lipsă decât R-3, dar tot blochează. Sigur:** semnele copiilor se iau doar la `k == 0` (r. 19766); la reluare din 88.000 primul pas iese „NU A RULAT: greutati o data: lipsesc semnele copiilor” — nimic stricat, dar noaptea nu pornește. Se rezolvă cu **R25-1** (`k == start`), nu în bibliotecă. | La fel la orice reluare. Pe planul pe bucăți `weights_once` n-are test la noi: **neprobat**. |
| `--fara-zone-moarte` (R-3) | **Refuzat de nume. Sigur:** r. 15963 (`patch_k > 0 \|\| after_k > 0`). În faza a doua planul e același ca la proba de azi, deci după R25-1 (L-1: `dead_now` cu `start +`) refuzul pentru `after_k > 0` se poate scoate în OS — probabil fără nimic nou în bibliotecă. | **L-3:** de făcut la noi — `with_dead_zones_out` pe planul pe bucăți (aceleași mutări de adrese; capul pe bucăți scrie altfel eroarea, de citit) + un test SIMULARE. |

Pe scurt pentru centru: **azi, pe rândul nopții, nu intră niciuna dintre cele trei fără R25-1** — `--zone-comune` probabil da (nimic nu o
refuză, dar n-a rulat niciodată reluată), `--greutati-o-data` sigur nu (R25-1), `--fara-zone-moarte` sigur nu (refuzul de nume + L-1).
De aceea rândul scurt cerut OS-ului (toate trei, cu `--punct-513` oprit și reluat, pe un dosar NOU) e proba potrivită, după R25-1.
Pentru faza pe bucăți a unei rulări noi: L-3 la noi (R-3 pe planul pe bucăți), plus un test SIMULARE care pune zonele comune și
`weights_once` pe același plan pe bucăți.

## 4. Ce urmează la noi

1. L-3: `with_dead_zones_out` pe planul pe bucăți + testul SIMULARE (zone comune + `weights_once` + R-3 pe planul pe bucăți, la bit cu martorul),
   predicțiile scrise înainte. Ordinea centrului rămâne: întâi paza NaN (proba (b) și A / B-ul lui Kronos), R25-1 la OS, apoi L-3.
2. Partea „probabil” a lui R-3 (162 + 9 MiB) acum că partea sigură a trecut.
