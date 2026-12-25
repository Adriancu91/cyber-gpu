# C-210 — verdictul probei (b) a erorii de calcul: S / 2 din punctul 88.000 (`cand-834f`, 25 dec 17:19–18:20)

Sesiunea 510 (25 dec 2026, cloud, fără placă). Sursa: `rezultate/2026-12-25-workstation-nefinit-b/REZULTAT.md` (hub, `00a8b77`) și raportul
OS `rezultate/os-automat/2026-12-25/ciclu-auto-20261225-1819*.txt`, citite rând cu rând. Regula și predicția au fost scrise înainte
(sesiunea 499, `docs/C-210_NOTA1801_CERERE.md` §4; în starea hub-ului din 24 dec): **TRECE = pașii 90.290 … 90.400 cu normă și pierdere număr
(65 %); CADE → nu e scara, rândurile `--nefinit-unde` spun unde.**

## Ce scrie raportul (MĂSURAT, citit)
- `REIAU … dupa pasul 88000 din 170000, pierderea 2.319762` — reluat din punctul cerut.
- `scara erorii S = 8192 (--scara-513 …; azi 16384)` și `scara S = 8192 …: taierea la 1.000 pe media celor 4 micro-loturi (2 lansari ale normei)
  si 1/(S*n) = 3.0517578e-5 la res + 16 (biti 0x38000000), aceeasi S: DA` — exact rândul așteptat (pragul tăierii și 1/(S·n) din aceeași S).
- `rularea lunga … 97927 / 97927 pasi …, toate pierderile si normele numere: DA` — deci și pașii 90.290 … 90.400 (la proba (a), cu S = 16.384,
  pasul 90.290 dăduse norma NaN).
- `--nefinit-unde: puncte de control scrise in aceasta rulare: 0` și `OPRITA DE URGENTA … dupa pasul 97927 … niciun punct de control scris`
  (`ore-max 1`, cum prezisese revizia, B3). Punctul 88.000: prima citire `e01eb2b4…` (aceeași ca la (a)); a doua nu a rulat (lista închisă de oprire).

## Verdictul
**TRECE — predicția DA** (65 %). Cu S / 2 depășirea de la 90.290 nu mai apare, cel puțin 9.927 de pași. Împreună cu (a) („mai jos” DA:
straturile 1 și 0, `in_proj_bias`), pricina e o depășire f16 legată de scară (cea mai probabilă rămâne dS f16 × S în atenția înapoi), nu
date stricate și nu suma pe coloane.

Informativ (aceeași §4): „pierderea medie pe 88.001–90.289 în ±0,002 de cea de la (a)” (80 %) — **NEDECIS**: raportul dă pierderea
doar la fiecare 1.000 de pași (89.000 2,5563 · 90.000 2,3406), nu media pe interval; nu se poate judeca din ce e scris.

## Ce NU spune
- Nu spune dacă S = 8192 ține până la 170.000, nici costul la calitate față de S = 16.384 (altă scară: pierderile nu se compară la bit).
- Nu e o probă a pazei `--garda-scara` (P3): paza reface doar pasul stricat la S / 2; proba arată că S / 2 trece de acel pas, deci P3 are
  temei. Între „paza P3” și „noaptea întreagă la S = 8192” hotărăște regula A / B a lui Kronos (S239), nu noi.

## Ce urmează
Legarea `--garda-scara` în OS (GR-1…GR-8 + GG-1…GG-5, sesiunea OS) și proba G1–G4 (predicțiile noastre, scrise în 24–25 dec, neschimbate):
G1 88.001–90.289 IDENTICE cu (a) (95 %), G2 o refacere la 90.290, S → 8.192 (65 %), G3 90.291–90.400 număr (60 % — acum, după (b), aș spune
mai mult, dar regula și cifra scrisă rămân), G4 0 puncte, sha256 neatins (99 %).
