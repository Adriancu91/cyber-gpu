# C-210, notele centrului 21:18 și 21:27 — ECONOMIA MOTORULUI: bugetul pasului, R-1, R-3, R-4, R-5, vocabularul

Sesiunea Cyber-GPU 501, 24 dec 2026, ~21:35–23:30 (ora României), în cloud, **FĂRĂ placă**. Ordinul: Adrian, 21:14 („calcule în bucle și
refolosire de calcule”), planul centrului `studiu/2026-12-23_programul-x10/ECONOMIA-MOTORULUI.md`. Nimic de aici n-a rulat pe RTX 3070 Ti.
Testul nou: **T515** (`crates/nvidia-ga104/tests/calc_c210_bugetul_pasului.rs`, CALCUL: construiește pe gazdă exact lista de comenzi a
pasului de noapte — aceleași octeți ca T473 — și citește din fiecare comandă ce zone de memorie atinge).

**Etichete:** MĂSURAT = cifră din rapoartele plăcii; CALCUL = socoteală pe gazdă din codul nostru (sigură pentru codul nostru, nu pentru
ce face OS-ul în jurul lui); DEDUS = estimare; „sigur / probabil” = cât ne bizuim.

## 1. Predicțiile T515 (scrise ÎNAINTEA testului; regula nu se schimbă după cifre)

Forma nopții: 12 × 768, lot 6 × 512, lanțul implicit (`--pas-q8` + v10 + capul f16 + `-wq -wqa -cst -pmax`), un micro-lot (cele 4
micro-loturi repetă aceeași listă). „Atinge” = adresa zonei apare în argumentele comenzii (cbuf) sau într-un tabel citit de ea.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| B1 | arena | `Plan::bytes` = 4 689 MiB (± 1) și lista are 487 de comenzi (ca T473) | DA, 95 % |
| B2 | `dlogits` (192 MiB, f32) | nicio comandă a lanțului nu-l atinge (capul o16 scrie doar copia f16 a lui dY) | DA, 75 % |
| B3 | `logits` (192 MiB, f32) | ultima comandă care îl atinge e eroarea (`xent_o16`), înaintea primei comenzi „inapoi” | DA, 70 % |
| B4 | vârful memoriei vii | cea mai mare sumă a zonelor vii la aceeași comandă ≤ totalul alocat − 300 MiB (adică R-3 poate câștiga ≥ 300 MiB) | DA, 65 % |
| B5 | vocabularul | comanda logit-urilor citește `emb_token.weight` (aceeași matrice ca intrarea); nu există altă matrice de ieșire | DA, 95 % |
| B6 | zonele de după arenă | fiecare (copiile int8, scratch-ul q8, copiile f16, dY f16, tabelele -wq / -wqa / -cst / -pmax) e atinsă de cel puțin o comandă (niciuna moartă) | DA, 85 % |

Rezultatul e la §7 (scris după rulare).
