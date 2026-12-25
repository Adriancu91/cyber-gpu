# C-210, COADA nr. 37 — L-3: R-3 (`dlogits` și `dwide` scoase din arenă) și pe planul pe bucăți

Sesiunea 510 (25 dec 2026, cloud, fără placă). Ordinul: nota centrului 10:37 la C-210 („DA, fă R-3 și pe planurile de bucăți”), ordinea
din nota 16:11 („paza NaN (ce mai cere sesiunea OS la --garda-scara) → L-3 → triunghiul”). Sesiunea OS nu mai cere nimic de la noi pentru
`--garda-scara` (o leagă ea, starea OS 12:34, rândul „Paza `--garda-scara` cu GR-1…GR-8”); R25-1 e în `main` (`c579448`). Sursa constatării:
`echipa-25/e25-revizie-motor/gata/economie-motor/R3-LEGAT-OS.md` §2 L-3 (hub): rândul nopții are `--faza-bucati`, iar OS-ul refuză
`--fara-zone-moarte` pe planul pe bucăți (`patch_k > 0`) și în faza a doua (`after_k > 0`).

**Etichete:** CALCUL = socoteală pe gazdă; SIMULARE = modelul `gpu-sim`; MĂSURAT = doar de pe placă. Nimic de aici nu a rulat pe RTX 3070 Ti.

## 1. Ce verificăm (în cuvinte)

- `Plan::with_dead_zones_out(guard)` a fost scrisă și probată doar pe planul obișnuit (pe simboluri). Planul pe bucăți
  (`new_patches_resident_tiles3`) are aceeași arenă de la `build_cap` (aceeași ordine `logits` → `dlogits` → `loss_rows` … `dwide` → `dwide2`),
  plus lista de ferestre și listele de simboluri ale bucăților **după** capătul ei. Mutarea de adrese ar trebui deci să meargă neschimbată.
- Capul pe bucăți scrie altfel eroarea: `xent_k` (citește și scrie `dlogits` f32), rescrisă de `v10_xent_ko16` în `xent_ko16` (scrie doar
  copia f16 pe care o citește capul). `xent_ko16` e deja în lista „tăcută” a lui `dead_zones::check` (T517 R3-5: listarea NAK nu citește
  `c[0x0][0x38]`). Trebuie arătat pe lista finală a fazei pe bucăți, cu zonele comune și `weights_once`, cum cere nota 10:37.
- La trecerea bucăți → simboluri, w, g, m, v stau la aceleași adrese în cele două planuri (T431a W1); R-3 mută doar ce e după `dlogits`, deci
  trebuie să rămână așa și cu R-3 pe amândouă.

## 2. Predicțiile T522 (scrise ÎNAINTEA testelor; regula nu se schimbă după cifre)

| # | Ce | Regula | Predicția |
|---|---|---|---|
| L3-1 | CALCUL: #513 pe bucăți (lot 6, n = 128, K = 4, forma `--faza-bucati`) și MINI pe bucăți (K = 4) | `with_dead_zones_out` primită; `bytes()` scade cu exact `dead_zones().saved()`; la #513 = `dlogits` 768 × 16 384 × 4 + `dwide` 768 × 3 072 × 4 = **59 768 832 octeți (57,0 MiB)** — un sfert din cei 228 MiB ai fazei pe simboluri (de 4 ori mai puține rânduri) | DA, 95 % |
| L3-2 | CALCUL: trecerea bucăți → simboluri, #513, R-3 pe ambele planuri cu aceeași pază | w, g, m, v la aceleași adrese în cele două planuri R-3 (și aceleași ca fără R-3); fereastra planului pe bucăți (57 MiB) e începutul ferestrei planului pe simboluri (228 MiB) | DA, 95 % |
| L3-3 | SIMULARE: MINI pe bucăți K = 4, lanțul OS (cap v10 + f16, `xent_ko16`, `-wqa -cst -pmax`), adunarea n = 4 pe **zonele comune** + **`weights_once`**, 3 pași, 12 seturi de ferestre diferite | R-3 = fără R-3 (martorul: aceleași zone comune + `weights_once`, fără R-3) la bit: cele 12 pierderi, cele 3 norme, greutățile, `acc`, m, v | DA, 90 % |
| L3-4 | SIMULARE, aceeași rulare | `weights_once` scoate aceleași QMD-uri cu și fără R-3 (aceleași liste, doar alte adrese); martorul = zonele comune fără `weights_once` la bit (V4-1 pe bucăți) | DA, 85 % |
| L3-5 | SIMULARE, aceeași rulare cu R-3 | `dead_zones::check` pe lista finală a fiecărui micro-lot (zona + tabelele `-wqa` / `-cst` / `-pmax`, `quiet = [xent_ko16]`) trece, cu exact 1 lansare tăcută; după cei 3 pași fereastra de pază **nu are nicio pagină** în model (nimeni n-a scris acolo; o citire ar fi oprit pasul cu „citire din memorie GPU nemapată”) | DA, 85 % |
| L3-6 | SIMULARE / CALCUL: același plan R-3 fără capul f16 (eroarea rămâne `xent_k`) | `check` refuză lista: `Qmd` la cbuf + 0x38 al lansării `xent_k`, cuvântul = paza — cazul Z-2 pe bucăți | DA, 90 % |

## 3. Rezultatele

(se scriu după test)
