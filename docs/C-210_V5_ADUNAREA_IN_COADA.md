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

## 2. Pasul (2) — coada dW pe 8 biți cu „adună” (sesiunea 489)

**Ce am găsit citind codul (înaintea predicțiilor):** cele 48 de produse dW pe 8 biți ale pasului (`qkv/out/fc/proj-dW`) se termină
în `mm_s8_v9n_nt_rs` (scara în coadă, fără bias). Există deja programul soră `mm_s8_v9n_nt_rs_res` (S3b, sesiunea 315, SHA-256
`c55daace…`, folosit azi la `out` / `proj` înainte): `C = y + res[r, c]`, cu un singur `fadd.ftz` (adunarea lui `vadd`). Dacă
`res` = `C` = `acc` (aceeași adresă), programul face exact „adună în `acc`”. **Nu e nevoie de program nou** pentru pasul (2) — dacă
programul de azi e corect când citește și scrie același loc. Pe listarea NAK (citită, nu rulată): fiecare dintre cele 16 scrieri în
C (`st.global … [rX..+ur0..2]`, C de la 0x710) are chiar înainte citirea de 16 octeți din `res` (`ld.global.a64.constant …
[rX..+ur8..10]`, `res` de la 0x740) **cu același registru de deplasare**, iar valoarea scrisă e suma cu valoarea citită (dependență de
date: citirea vine înaintea scrierii). Fiecare element al lui C e scris de un singur fir, o singură dată, și citit de el înainte.
Citirea pe calea „constant” (necoerentă) nu strică: niciun fir nu citește un element după ce a fost scris. Biblioteca și modelul
`gpu-sim` refuză azi `res` suprapus peste C (orice suprapunere); se adaugă doar cazul exact `res = C`, iar suprapunerea parțială
(o cursă reală) rămâne refuzată. Ce rămâne program nou pentru nr. 5: `colsum_tab_add` (pasul 1) și coada `cap-dW` (pasul 3).

### Predicțiile (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma: cele 4 produse dW ale unui strat la scară mică, cu raporturile lui #513 (m × n × K = 384 × 128, 128 × 128, 512 × 128,
128 × 512, K = 64), plus marginile în `acc` (±0, subnormale, ±3·10³⁸ care dau ∞, 10⁷), **n = 4** micro-loturi cu dY și X diferite.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V5-6 | Listarea NAK a lui `mm_s8_v9n_nt_rs_res` (neschimbat, `c55daace…`) | 16 scrieri globale; fiecare are înainte, fără altă scriere globală între ele, o citire de 16 B de la `res` (0x740) cu același registru de deplasare ca scrierea; adunările `fadd.ftz`, fără `ffma`, fără memorie locală; `y` = aceleași înmulțiri (`fmul.ftz`, 128) ca în `mm_s8_v9n_nt_rs` | DA, 90 % |
| V5-7 | n = 4, drumul nou față de cel de azi (SIMULARE) | azi: `rs` → `g`, micro-lotul 0 `acc = g`, 1–2 `vadd` `acc = acc + g`, 3 `g = acc + g`. Nou: micro-lotul 0 `rs` direct în `acc`, 1–3 `rs_res` cu `res = C = acc`. Suma finală **identică la bit** pe toate cele 4 forme, și la margini | DA, 90 % |
| V5-8 | Refuzurile | biblioteca (`cbuf_rs_add`) refuză: `acc` nealiniat la 16, BIAS pus (dW n-are bias), K prea mare; modelul `rs_res` refuză `res` = C + 16 B (suprapunere parțială) și `res` peste A / B / scări, **nimic scris**; `cbuf_tail` de azi refuză în continuare `res` = C (contractul vechi nu se schimbă) | DA, 95 % |
| V5-9 | CALCUL la #513, lot 6 | 48 de produse dW, 84 934 656 de parametri; `rs_res` citește în plus 4 × 84 934 656 = **339 738 624 B pe micro-lot** (1 … n−1), cât scrierea în `g` pe care o înlocuiește; nicio lansare în plus, **niciun program nou** | DA, 95 % (aritmetică) |

**Pentru placă:** nimic acum (nicio listă de pas nu folosește calea nouă). Ce e nou pentru placă la pasul (4): `rs_res` rulat cu
`res = C` — program cunoscut, folosire nouă; se probează odată cu planul fără `g`, cu predicția lui scrisă atunci.

### Rezultatul pasului (2) (T506, SIMULARE / CALCUL, `tests/sim_c210_v5_dw_into_acc.rs`, sesiunea 489)

**Niciun program nou:** `mm_s8_v9n_nt_rs_res` (`c55daace…`) și `mm_s8_v9n_nt_rs` (`4671a8ce…`) au rămas octet cu octet cei de azi.

| # | Rezultat | Cum s-a judecat |
|---|---|---|
| V5-6 | **DA** — 16 scrieri în C; fiecare are înainte (fără altă scriere globală între ele) citirea de 16 B de la `res` cu același registru de deplasare, iar valoarea scrisă e `fadd.ftz(_, valoarea citită)`; baza lui `res` (de la 0x740 / 0x744) nu mai e rescrisă după ce e citită; 128 de `fmul.ftz` și aceleași `i2f` ca `rs`; fără `ffma`, fără memorie locală | listarea NAK (t506a) |
| V5-7 | **DA** — n = 4, pe cele 4 forme: micro-lotul 0 `rs` direct în `acc`, 1–3 `rs_res` cu `res = C = acc` = drumul de azi (`rs` → `g`, `acc = g`, `vadd` × 3) la bit pe toate elementele; marginile chiar au fost margini (4 × 3·10³⁸ → ∞, scara subnormală → ±0, rândul zero → 0, rândul de ~10⁷); nimic scris după matrice; martorul: doar micro-lotul 3 ≠ rezultatul | SIMULARE (t506b) |
| V5-8 | **DA** — biblioteca refuză `acc` nealiniat, BIAS, K prea mare, `acc` peste A; `cbuf_tail` refuză în continuare `res = C`; modelul refuză `res = C + 16 B` și `res` peste A, nimic scris; `res = C` exact e primit | SIMULARE (t506c) |
| V5-9 | **DA** — 48 de produse, 84 934 656 de parametri, toate primite de `fits_rs_add` la t = 3 072, aceeași grilă ca `rs`; **339 738 624 B** citiți în plus pe micro-lot, niciun program nou | CALCUL (t506d) |

Biblioteca (doar adăugări): `mm_s8_v9::{fits_rs_add, cbuf_rs_add, dw_into}` și modelul nou `gpu_sim::cmdproc::mm_s8_v9n_nt_rs_res_acc_on_cpu`
(același program; primește în plus `res` exact la C, suprapunerea parțială rămâne refuzată). Modelul strict de azi,
`mm_s8_v9n_nt_rs_res_on_cpu`, a rămas neschimbat (T327d îl fixează: el e contractul lui `cbuf_tail`); t506c verifică și că el refuză în
continuare `res = C`. Locul unde se leagă pasul: registrul de programe al simulării folosește modelul nou acolo unde dW se adună în `acc`. **Ce rămâne program nou pentru nr. 5:**
`colsum_tab_add` (pasul 1) și coada `cap-dW` (pasul 3) — două, nu trei. **Următorul: pasul (3)**, `cap-dW` + regula tabelului de
simboluri, cu predicția scrisă înaintea codului.
