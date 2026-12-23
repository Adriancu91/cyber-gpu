# VITEZA nr. 5, în pași (COADA nr. 21b): adunarea în coada produselor

Din `docs/C-210_V4_GREUTATI_O_DATA.md` §3 (sesiunea 486): dacă fiecare producător de gradient **adună** direct în `acc`, bufferul `g`
separat dispare (−374 MiB la 12 × 768, CALCUL). Pașii, fiecare oprit implicit: (1) `colsum_tab` cu „adună”; (2) coada dW pe 8 biți;
(3) `cap-dW` + regula tabelului de simboluri; (4) planul fără `g` separat și proba pe placă cerută centrului.
**Nimic de aici n-a rulat pe placă.** Sesiunea Cyber-GPU rulează în cloud, fără placă.

## 1. Pasul (1) — `colsum_tab_add` (sesiunea 488)

**Ce se face:** a doua trecere a sumelor pe coloane (biasuri, γ / β; azi un singur `colsum_tab`, 98 de sume la #513) primește un
program soră, `colsum_tab_add` = aceeași sursă `tools/nak/colsum_tab.comp` compilată cu `-DADD`. Al 8-lea cuvânt al intrării din
tabel (azi mereu 0, iar modelul îl cere 0) devine semnul intrării: **0 = scrie** suma (ca azi), **1 = adună** suma la ce e deja la
`dst` (`dst = dst + s`, un singur `fadd.ftz`, aceeași adunare ca `vadd`). Programul de azi, `colsum_tab`, și sumele lui SHA-256
rămân neschimbate; nicio listă de pas nu folosește încă programul nou.

**De ce aceiași biți (DEDUS):** azi, la micro-loturile 1 … n−1, suma s e scrisă în `g` (f32), apoi `vadd` face `acc + g` cu
`fadd.ftz`. Cu „adună”, același s (aceleași adunări, aceeași ordine) intră într-un singur `fadd.ftz` cu `acc`: același număr.
`fadd` cu doi operanzi e comutativ, iar rezultatele `.ftz` nu sunt niciodată subnormale, deci nici `acc`, nici s nu se schimbă la
citire.

### Predicțiile (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma: cele 8 sume ale T378 (G = 55 la c = 768 / 2 304 / 3 072, plus marginile G = 1, c = 5, 257, 300, 513), cu coloanele de margine
(±0, subnormale, ±3·10³⁸ care se anulează sau dau ∞, 10⁷), **n = 4** micro-loturi cu parțiale diferite.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V5-1 | Listarea NAK (Mesa 26.3.1, SM 8.6) a lui `colsum_tab_add` | adunările sunt `fadd.ftz`; fără `ffma`; fără memorie locală sau partajată; registre ≤ 32 | DA, 90 % |
| V5-2 | Tabelul cu toate semnele 0 | `colsum_tab_add` = `colsum_tab` **la bit** pe toate cele 8 sume, nimic scris după sumă | DA, 95 % |
| V5-3 | n = 4, drumul nou față de cel de azi | azi: `colsum_tab` → `g`, micro-lotul 0 `acc = g`, 1–2 `acc = acc + g`, 3 `g = acc + g` (`vadd`). Nou: `colsum_tab_add` direct în `acc`, semnul 0 la micro-lotul 0, 1 la 1–3. Suma finală **identică la bit** pe toate coloanele, și la margini | DA, 90 % |
| V5-4 | Refuzurile | semn ∉ {0, 1}; o intrare „adună” cu `dst` peste parțialele oricărei intrări sau peste altă sumă → refuzată, **nimic scris**; modelul vechi `colsum_tab` refuză în continuare un tabel cu un semn 1 (un tabel „adună” nu poate ajunge din greșeală la programul vechi) | DA, 95 % |
| V5-5 | CALCUL la #513, lot 6 | citirile în plus ale lui „adună”: Σ c = 121 344 de coloane × 4 B = **485 376 B pe micro-lot** (față de 374 MiB ai lui `g`); nicio lansare în plus | DA, 95 % (aritmetică) |

**Pentru placă:** nimic acum (programul nu e în nicio listă). Programul nou intră pe placă abia la pasul (4), cu predicția și regula
lui scrise atunci; sumele SHA-256 noi se trec în nota pentru OS de atunci.

### Rezultatul pasului (1) (T505, SIMULARE / CALCUL, `tests/sim_c210_v5_colsum_tab_add.rs`, sesiunea 488)

Mesa 26.3.1 reconstruit în cloud; `colsum_tab` din aceeași sursă, fără `-DADD`, a ieșit **identic** (`ae2e021d…`, aceeași listare).
`colsum_tab_add.sm86.sass`: SHA-256 `8620f24a5e1493fd805f4f13aa76975ab4a01d294a7b3d7240bcd1622800908c`, 1 728 B, 24 de registre,
108 instrucțiuni (față de 95). Adunarea cea nouă e `fadd.ftz r1 r6` (valoarea veche de la `dst` + suma), doar când cuvântul 7 ≠ 0.

| # | Rezultat | Cum s-a judecat |
|---|---|---|
| V5-1 | **DA** — `fadd.ftz`, fără `ffma`, fără memorie locală / partajată, 24 de registre (≤ 32) | listarea NAK (t505a) |
| V5-2 | **DA** — toate semnele 0: aceiași biți ca `colsum_tab` pe cele 8 sume; tabelul = octeții lui `Table::encode` | SIMULARE (t505b) |
| V5-3 | **DA** — n = 4: suma finală în `acc` = drumul de azi (`acc = g`, `vadd` × 3) la bit pe toate coloanele; marginile chiar au fost margini (G = 1 la 3·10³⁸ → +∞ pe ambele drumuri, subnormalele → 0); martorul: doar micro-lotul 3 ≠ rezultatul | SIMULARE (t505c) |
| V5-4 | **DA** — lungime greșită, „adună” peste parțiale / peste altă sumă → refuzate; semnul 2 refuzat de model; tabelul „adună” trimis la `colsum_tab` refuzat; nimic scris; același tabel primit de `colsum_tab_add` | SIMULARE (t505d) |
| V5-5 | **DA** — 474 de blocuri, 121 344 de coloane, **485 376 B** citiți în plus pe micro-lot | CALCUL (t505e) |

Biblioteca (doar adăugări): `colsum_tab::{COLSUM_TAB_ADD, COLSUM_TAB_ADD_SHA256, COLSUM_TAB_ADD_REGISTERS, SumInto, AddTable,
add_read_bytes}`; `gpu_sim::cmdproc::colsum_tab_add_on_cpu` (modelul vechi și cel nou au aceeași citire a tabelului; cel vechi cere în
continuare cuvântul 7 = 0). **Următorul: pasul (2)**, coada dW pe 8 biți, cu predicția scrisă înaintea codului.
