# C-215 (C), STUDIUL „MAI MARE” — socoteala Cyber-GPU (8 / 24 / 48 GB, lucrurile puse deoparte)

Sesiunea Cyber-GPU 536, 28 dec 2026, 16:09– (ora României), în cloud, **FĂRĂ placă**. Ordinul: C-215 (C) din `COMENZI.md`
(Adrian, 28 dec 15:22). **Doar hârtie:** nimic de aici nu intră în noaptea de 5 ianuarie, nimic nu se leagă în cod, nimic nu
merge pe placă. De pus față în față cu `echipa-25/e25-revizie-motor/MAI-MARE.md` (sesiunea 57, predarea către noi).

**Etichete:** MĂSURAT = cifră din raportul plăcii; CALCUL = socoteală pe gazdă cu biblioteca noastră (sigură pentru codul nostru);
DEDUS = estimare / judecată; NECUNOSCUT.

## 1. Predicțiile (scrise ÎNAINTEA testului T538; regula nu se schimbă după cifre)

Testul T538 (`crates/nvidia-ga104/tests/calc_c215_mai_mare.rs`) socotește poarta **pe drumul pe care îl cheamă OS-ul**
(`model_mare::budget` = arena fără economiile lanțului, apoi minus R-8 + R-3 pe simboluri, ca T536; pe bucăți arena planului pe
bucăți după R-3, ca R45-1), nu după formula rescrisă de revizie. Liberul: 7.474 MiB (MĂSURAT), 23.856 și 48.430 MiB (DEDUS, ca revizia).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| MC-1 | aceleași cifre ca revizia | la toate formele E 768 cu 12 … 24 de straturi și loturile 6 × 4, 3 × 8, 12 × 2, ce ține placa pe fiecare fază diferă de `IESIRE.txt` al reviziei cu cel mult 5 MiB | DA, 90 % |
| MC-2 | Adam pe 16 biți (m, v bf16, parcat) | singur face 20 × 768 la 6 × 4 să încapă pe simboluri pe 8 GB (marja ≥ 0) | DA, 80 % |
| MC-3 | fără `acc` (V5) + Adam pe 16 biți | împreună fac 24 × 768 la 6 × 4 să încapă pe 8 GB | NU, 70 % |
| MC-4 | aceleași două, la 3 × 8 | fac să încapă pe 8 GB și 28 × 768, și 32 × 768 (ambele faze) | DA, 70 % |
| MC-5 | cel mai mare model E 1.024 (16 capete) la 6 × 4 pe 24 GB, fără economii noi | numărul cel mai mare de straturi care încape pe ambele faze e între 42 și 44 | DA, 70 % |

Rezultatul: §3 (scris după rulare).
