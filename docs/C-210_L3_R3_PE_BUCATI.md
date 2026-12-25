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

## 3. Rezultatele (T522, `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`, 3 / 3 PASS)

| # | Rezultat | Verdict |
|---|---|---|
| L3-1 | #513 pe bucăți: arena 2 119,27 → 2 062,27 MiB, **−59 769 344 octeți (57,0005 MiB)** = `dlogits` 50 331 904 + `dwide` 9 437 440; MINI pe bucăți −8 651 264 = `saved()`; `with_dead_zones_out` primită, `patch_k` = 4 păstrat | **NU la literă** (+512 octeți: am uitat golul de 256 de după fiecare zonă, pe care R3-1 îl numărase pe simboluri — greșeala mea de socoteală); mutarea însăși DA |
| L3-2 | w, g, m, v la aceleași adrese în planul R-3 pe bucăți, în cel R-3 pe simboluri și în cele fără R-3; fereastra pe bucăți `0x101000000000 + 59 769 344` = începutul celei pe simboluri (`+ 239 075 840`) | DA |
| L3-3 | MINI pe bucăți K = 4, lanțul OS (cap v10 + f16, `xent_ko16`, `-wqa -cst -pmax`), n = 4 pe zonele comune + `weights_once`, 3 pași, 12 seturi de ferestre: cele 12 pierderi (9,748480 … 9,737851), 3 norme, greutăți, `acc`, m, v la bit cu martorul fără R-3 | DA (SIMULARE) |
| L3-4 | `weights_once` scoate 9 QMD-uri pe pas (3 × (n − 1)) cu și fără R-3; zonele comune fără `weights_once` = la bit | DA (SIMULARE) |
| L3-5 | `check` trece pe toate cele 12 liste finale, câte 1 lansare tăcută (`xent_ko16`); după rulare fereastra de pază **nu are nicio pagină** în model (nimeni n-a scris acolo; o citire ar fi oprit pasul) | DA (SIMULARE) |
| L3-6 | fără capul f16: `R-3 REFUZAT: QMD-ul 24 (program xent_k) numeste zona moarta la cbuf + 0x38: 0x101000000000` | DA |

**Ce a ieșit pe drum (de știut pentru OS):** la prima rulare paza testului era la `VA + 4 GiB` (`0x11_0000_0000`); `check` a refuzat
tabelul `-cst`: două numere mici vecine, 0x80 și 0x11, citite ca un singur cuvânt de 64 de biți aliniat la 4, arată ca `paza + 0x80`. Nu e o
greșeală a lanțului: `check` refuză „în orb”, cum e scris (o potrivire falsă oprește pasul, nu strică nimic). Cu adresa OS-ului
(`DEAD_GUARD_513` = `VA_BASE + VA_SIZE` = `0x101000000000`, jumătatea de sus 0x1010) nu apare aici; dacă vreodată apare pe placă un
„R-3 REFUZAT: tabelul … numește zona moartă”, întâi se verifică dacă cuvântul e o pereche de numere mici, nu o adresă.

**Nimic schimbat în bibliotecă:** `with_dead_zones_out` și `dead_zones::check` merg pe planul pe bucăți așa cum sunt. Testul a primit doar
câmpul `kinds` la zona harnașamentului (pentru masca lui `weights_once`).

## 4. Ce înseamnă pentru OS (nota: `integration/cyber-universe/C-210_L3_R3_pe_bucati.md`)

- Refuzul `patch_k > 0 || after_k > 0` al lui `--fara-zone-moarte` (`gpu_i14.rs` r. 15963 pe `e96a8e5`) poate fi scos: biblioteca dă aceeași
  mutare pe planul pe bucăți, iar `dead_quiet` din OS are deja `xent_ko16`.
- Pe bucăți economia e doar **57 MiB** (de 4 ori mai puține rânduri); cei 228 MiB vin în faza a doua (planul pe simboluri). Noaptea reluată
  din 88.000 e în faza a doua: acolo contează partea `after_k > 0` a refuzului (L-1 / R25-1 la OS).
- La trecerea bucăți → simboluri se face alt plan, deci altă listă: `dead_zones::check` trebuie rulat și pe prima listă de după trecere
  (azi OS-ul îl rulează pe lista pasului 1 și a locului 2 de lot), cu aceeași pază.
