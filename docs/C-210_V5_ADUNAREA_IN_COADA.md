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

## 3. Pasul (3) — `cap-dW` cu „adună” și regula tabelului de simboluri (sesiunea 490)

**Ce am găsit citind codul (înaintea predicțiilor):** `inapoi:cap-dW` = `mm_tc_v10_tn` (`C[v, c] = dlogitsᵀ · hf`, ambii operanzi f16,
coada `v = rezultat (+ bias); C = v`, fără citirea lui C). Nu există un program soră care să citească C: aici chiar trebuie un
**program nou**, `mm_tc_v10_tn_add` = aceeași sursă `tools/nak/mm_tc_v9.comp` cu `-DOPA_T -DOPF16 -DADD`: în coadă, fiecare fir citește
elementul pe care îl va scrie și scrie `fadd.ftz(C vechi, v)` (adunarea lui `vadd`). Fără BIAS (dW n-are bias). `mm_tc_v10_tn` de azi
rămâne neschimbat. Apoi `emb_back simboluri` (modul `Add`, de azi) adună suma s a rândurilor dX: `s` se calculează de la 0, apoi un singur
`fadd.ftz(g, s)`. Azi, la micro-loturile 1 … n−1: `g = cap`, `g = g + s`, `acc = acc + g` → **`acc + (cap + s)`**. Pe calea nouă:
`acc = acc + cap`, apoi `acc = acc + s` → **`(acc + cap) + s`**: altă ordine, deci biți diferiți **doar** pe rândurile simbolurilor
care apar în micro-lotul 1 … n−1 (s ≠ 0 doar acolo). Rândurile neatinse (sau atinse doar în micro-lotul 0, unde ambele căi scriu
`cap + s`) rămân la bit. Mai e și o cale **fără program nou** (varianta A): `g` păstrat doar pentru tabel (cap-dW și `emb_back` ca azi,
`vadd` doar pe tabel) — aceiași biți peste tot, dar economia scade cu mărimea tabelului.

**Regula „2 ulp relativ” din sesiunea 486, făcută precisă acum (înaintea codului):** pentru o sumă, eroarea se măsoară față de mărimea
termenilor, nu față de rezultat (la anulare, rezultatul poate fi oricât de mic). Pentru fiecare element e al tabelului:
S_e = Σ pe micro-loturi (|cap_i,e| + |s_i,e|) (calculat în f64), ulp(x) = distanța dintre două f32 vecine la x. Ambele căi fac
aceleași adunări, cu câte două rotunjiri pe micro-lot: marginea sigură (DEDUS, cel mai rău caz) e |Δ_e| ≤ 16 · 2⁻²⁴ · S_e
(≤ 4u · (|acc| + |cap| + |s|) pe fiecare din cele 3 micro-loturi, |acc| ≤ S_e).

### Predicțiile (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma (SIMULARE): tabelul legat la scară mică — v = 1 024 de simboluri × c = 128, t = 128 de simboluri pe micro-lot (cap-dW cu
k = 128), **n = 4** micro-loturi cu dlogits, hf, dX și simboluri diferite (unele simboluri doar în micro-lotul 0, unele în mai multe),
plus marginile în `acc` (±0, subnormale, 10⁷).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V5-10 | Listarea NAK a lui `mm_tc_v10_tn_add` (Mesa 26.3.1, SM 8.6) | `mm_tc_v10_tn` recompilat iese identic (SHA-256 de azi); în cel nou fiecare scriere globală în C are înainte o citire globală de la aceeași adresă (același registru și deplasare), fără altă scriere globală între ele, iar valoarea scrisă e `fadd.ftz(_, valoarea citită)`; aceleași `hmma` ca `mm_tc_v10_tn`, fără memorie locală, fără `ffma` în coadă | DA, 80 % |
| V5-11 | n = 4, rândurile fără simbol în micro-loturile 1–3 (SIMULARE) | azi: cap-dW → `g`, `emb_back` adună în `g`, micro-lotul 0 `acc = g`, 1–2 `acc = acc + g`, 3 `g = acc + g`. Nou: micro-lotul 0 cap-dW de azi direct în `acc` + `emb_back` în `acc`; 1–3 `mm_tc_v10_tn_add` în `acc` + `emb_back` în `acc`. Pe toate rândurile fără simbol la 1–3 (și cele doar la 0): **identic la bit**, și la margini | DA, 95 % |
| V5-12 | Aceeași rulare, rândurile cu simbol la 1–3 | pe fiecare element: \|Δ_e\| ≤ **2 ulp(S_e)** | DA, 85 % |
| V5-13 | Aceeași, marginea sigură | pe fiecare element: \|Δ_e\| ≤ 16 · 2⁻²⁴ · S_e; și cel puțin un element cu Δ ≠ 0 (altfel testul n-a atins ordinea nouă) | DA, 95 % |
| V5-14 | Aceeași, față de rezultat (de informare, nu oprește pasul) | cel puțin 99 % din elementele rândurilor cu simbol la 1–3 au \|Δ_e\| ≤ 2 ulp(\|rezultatul de azi\|) | DA, 75 % |
| V5-15 | Refuzurile | biblioteca (cbuf pentru „adună”) refuză BIAS, C nealiniat, C peste A / B; modelul nou refuză C suprapus parțial peste A / B, nimic scris; modelul `mm_tc_v10_tn` de azi neschimbat; programul nou are alt SHA-256 decât cel vechi (nu se confundă în registrul simulării) | DA, 95 % |
| V5-16 | CALCUL la #513, lot 6 | tabelul: 16 384 × 768 = 12 582 912 parametri = **50 331 648 B** citiți în plus de cap-dW „adună” pe micro-lot (1 … n−1); varianta B (programul nou): `g` dispare întreg, **−373,97 MiB**, 2 programe noi la nr. 5 (`colsum_tab_add`, `mm_tc_v10_tn_add`); varianta A (fără program nou): `g` rămâne doar pentru tabel, **−325,97 MiB**, 1 program nou | DA, 95 % (aritmetică) |

**Pentru placă:** nimic acum (nicio listă de pas nu folosește programul nou). Alegerea A / B se face la pasul (4), după cât îi trebuie
lui M-1; acolo se scriu predicția și regula probei, cu SHA-256 noi.

### Rezultatul pasului (3) (T507, SIMULARE / CALCUL, `tests/sim_c210_v5_cap_dw_add.rs`, sesiunea 490)

Mesa 26.3.1 reconstruit în cloud; din sursa schimbată, `mm_tc_v10_tn` (`73e5d194…`), `mm_tc_v10_nt`, `mm_tc_v10n_tn_t2` și `mm_tc_v9n_nt`
au ieșit **identice**. `mm_tc_v10_tn_add.sm86.sass`: SHA-256 `e770b1bb0d3fa2d85c605e49a029f0f985f757e15aa7622bc0c1aa9ea8c575a7`, 26 880 B,
112 registre (ca `mm_tc_v10_tn`). În coadă, fiecare din cele 64 de scrieri are chiar înainte `ld.global.a64.strong.gpu.b32` de la aceeași
adresă (calea coerentă, nu „constant”) și scrie `fadd.ftz(valoarea citită, v)`.

| # | Rezultat | Cum s-a judecat |
|---|---|---|
| V5-10 | **DA** — vechiul identic; 64 de scrieri, fiecare cu citirea lui C de la aceeași adresă înainte și `fadd.ftz` cu ea; 32 de `hmma` ca la `mm_tc_v10_tn`; fără `ffma`, fără memorie locală; 112 registre | listarea NAK (t507a) |
| V5-11 | **DA** — toate rândurile fără simbol la micro-loturile 1–3 (și cele doar la 0) identice la bit, cu marginile (coloana 0 = ±0, coloana 1 subnormală → 0, coloana 2 ~10⁷) | SIMULARE (t507b) |
| V5-12 | **DA, la limită** — 33 664 de elemente pe rândurile atinse, niciunul peste 2 ulp(S_e); cel mai mare: **exact 2,000 ulp(S_e)** (rândul 131, coloana 93) | SIMULARE (t507b) |
| V5-13 | **DA** — niciunul peste 16 · 2⁻²⁴ · S_e; 9 046 de elemente cu Δ ≠ 0 (ordinea nouă chiar a fost atinsă) | SIMULARE (t507b) |
| V5-14 | **NU** (de informare) — doar **96,12 %** (32 359 din 33 664) în 2 ulp ale rezultatului de azi, sub pragul de 99 %: la anulare rezultatul e mai mic decât termenii, deci „ulp relativ la rezultat” nu e măsura potrivită pentru o sumă; regula V5-12 rămâne cea care judecă | SIMULARE (t507b) |
| V5-15 | **DA** — biblioteca refuză BIAS, C nealiniat, C peste A, C peste ultimul element al lui B, alt tipar; C lipit sub B e primit; modelul refuză BIAS și C peste A, nimic scris; programul nou nu e în `PROGRAMS_ALL` (`layout` = `None`), alt cod și alt SHA-256; pe zerouri, „adună” = scrierea de azi | SIMULARE (t507c) |
| V5-16 | **DA** — 50 331 648 B citiți în plus pe micro-lot; cap-dW la #513 (16 384 × 768, k = 3 072) primit, aceeași grilă. Varianta B −373,96 MiB, varianta A −325,96 MiB (în predicție scrisesem 373,97 / 325,97: rotunjire greșită cu 0,007 MiB, aceeași ca în §3 din `C-210_V4_GREUTATI_O_DATA.md`; octeții sunt exacți) | CALCUL (t507d) |

Biblioteca (doar adăugări): `mm_tc_v10::{MM_TC_V10_TN_ADD, V10_TN_ADD, fits_tn_add, cbuf_tn_add, tn_add_read_bytes}`; modelul
`gpu_sim::cmdproc::{mm_tc_v10_tn_add_on_cpu, MM_TC_V10_TN_ADD_NEEDS}`. Nimic de azi schimbat. **Ce înseamnă pentru pasul (4):** varianta B
(−374 MiB) costă 2 programe noi (`colsum_tab_add`, `mm_tc_v10_tn_add`) și schimbă biții doar pe rândurile tabelului de simboluri
(în 2 ulp ale sumei termenilor); varianta A (−326 MiB) costă 1 program nou și păstrează biții peste tot. Alegerea se face la pasul (4),
după cât îi trebuie lui M-1, cu predicția și regula probei scrise atunci. **NOT TESTED pe placă.**

## 4. Pasul (4a) — alegerea A, harta producătorilor lui `g` și planul fără `g` (sesiunea 492)

**Alegerea: varianta A** (−326 MiB, 1 program nou: `colsum_tab_add`; biți neschimbați peste tot). De ce, nu B:
- **Proba se judecă la bit.** Cu A, pierderile celor 200 de pași trebuie să iasă identice cu martorul (aceeași regulă ca la VITEZA nr. 4).
  Cu B, tabelul de simboluri iese altfel (în 2 ulp ale sumei termenilor, T507, la limită), deci proba ar avea nevoie de o regulă cu
  toleranță, iar o abatere n-ar spune singură dacă e ordinea sumei sau o greșeală.
- **Un singur lucru nou pe probă** (`REGULI.md` §6): A aduce pe placă 1 program nou (`colsum_tab_add`, `8620f24a…`) + o folosire nouă a
  unui program vechi (`rs_res` cu `res = C`); B ar aduce 2 programe noi.
- **Ajunge pentru M-1:** lui M-1 îi lipseau 282 MiB (nota 18:40, `gate`); A dă 326 MiB la 12 × 768 și, la 26 × 768, ~704 MiB (DEDUS:
  g ~752 MiB minus tabelul de 48 MiB). Cei 48 MiB în plus ai lui B rămân o probă separată, mai târziu, dacă va fi nevoie.

**Ce am găsit citind codul (înaintea predicțiilor), ideea planului:** nu e nevoie de un `acc` separat. **`g` însuși devine locul sumei**:
micro-lotul 0 scrie gradientul în `g` (lista de azi, neschimbată), micro-loturile 1 … n−1 **adună** în `g`, iar optimizatorul rulează pe
`g` ca azi (partea de după tăietură, neschimbată). Memoria în plus față de un pas fără adunare: doar un loc mic `tab` pentru tabelul de
simboluri (16 384 × 768 × 4 = 48 MiB), în loc de `acc` (374 MiB). Cine scrie în `g` (lista #513 lot 6, citită cu „cine numește o adresă
din `g`”, ca T324): 48 de produse dW (`*-dW`, pe 8 biți), 1 `cap-dW`, 98 de sume `colsum` (biasuri, γ / β), 2 `emb_back`
(`pozitii` scrie, `simboluri` adună peste `cap-dW`); `gnorm` și `opt:pas` doar citesc. La micro-loturile 1 … n−1:
- dW → `mm_s8_v9::dw_into(…, Add)` (`rs_res` cu `res = C = g`, pasul 2) și sumele → `colsum_tab_add` cu semnul 1 (pasul 1): **se fac la
  `finish_*`** (acolo se nasc programele pe 8 biți și tabelul `-cst`) — **pasul (4b)**;
- `emb_back pozitii`: modul `Add` (programul de azi, cuvântul de la 0x54 = 1): `g + s` = `acc + g` de azi, aceiași biți;
- tabelul (varianta A): `cap-dW` scrie în `tab`, `emb_back simboluri` adună în `tab`, apoi `vadd` doar pe tabel: `g_tab = g_tab + tab`
  = `acc + (cap + s)` de azi, aceiași biți. Lansările astea trei se schimbă **în lista dinaintea lui `finish`** — pasul (4a), acum.

**Contractul (locul greșelii K4):** micro-lotul 0 trebuie să fie lista care **scrie**; o listă 1 … n−1 trimisă fără modul „adună” la dW
și la sume ar șterge suma. De aceea (4a) întoarce lângă listă și **semnele** lansărilor pe care `finish` trebuie să le treacă la „adună”,
iar (4b) va refuza o listă la care vreun semn n-a fost aplicat. Până la (4b) planul nu e întreg: **nu se leagă și nu merge la placă**.

### Predicțiile pasului (4a) (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Numărătorile producătorilor le-am văzut deja (lista de mai sus, din citirea listei); acoperirea, octeții și rescrierea, nu.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V5-17 | Harta lui `g` pe #513 lot 6 (CALCUL) | fiecare lansare care numește `g` are un rol (altfel refuz); 48 dW, 98 sume, 1 `cap-dW`, 1 `pozitii`, 1 `simboluri` (în `cap-dW`), 2 cititori, toți producătorii înaintea optimizatorului, cititorii după; zonele scrise nu se suprapun și **acoperă tot `g`** (4 · 98 032 128 B) | DA, 80 % |
| V5-18 | Memoria (CALCUL) | `tab` = 50 331 648 B; față de `Accum`: **−341 796 864 B = −325,96 MiB** la n = 4 | DA, 95 % |
| V5-19 | Rescrierea listelor (CALCUL) | i = 0: lista = `micro_mixed_shared(0)` la octet (fără copia `acc = g`); i = 1, 2: aceeași listă cu exact 3 lansări schimbate (`cap-dW` c → `tab`, `simboluri` g → `tab`, `pozitii` modul 1) + 1 `vadd` pe tabel; semnele „adună” = 48 + 98 = 146; i = n − 1: în plus partea optimizatorului **identică** cu cea de azi; n = 1 = `step_mixed` | DA, 85 % |
| V5-20 | Refuzurile | o lansare în plus care numește `g` fără rol; un producător după optimizator; două zone scrise care se suprapun; `simboluri` în afara `cap-dW`; n care nu e putere a lui 2; i ≥ n → refuzate | DA, 90 % |

**Predicția probei pe placă (după (4b) și SIMULAREA întregului pas; scrisă acum, înaintea oricărei cifre):** forma lui Kronos 6 × 4,
200 de pași, aceeași pornire, martor = același candidat fără opțiune. **R-V5a:** cele 200 de pierderi **la bit** cu martorul (85 %).
**R-V5b:** memoria liberă raportată **+326 MiB ± 2 MiB** față de martor (90 %). **R-V5c** (de informare): pasul −3 … −8 ms (50 %;
DEDUS: `vadd` pe tot `g` la 3 micro-loturi ≈ 3 × 1,18 GB mutați, înlocuit de ≈ 3 × 0,49 GB). Trece doar cu R-V5a și R-V5b DA.

### Rezultatul pasului (4a) (T509, CALCUL, `tests/calc_c210_v5_fara_g.rs`, sesiunea 492)

| # | Rezultat | Cum s-a judecat |
|---|---|---|
| V5-17 | **DA** — 412 lansări, 151 numesc `g`, toate cu rol: 48 dW, 98 sume, 1 `cap-dW`, 1 `pozitii`, 1 `simboluri` (în tabelul `cap-dW`), 2 cititori (după optimizator); zonele scrise nu se suprapun și acoperă **392 128 512 din 392 128 512 B (100 %)** | CALCUL (t509a) |
| V5-18 | **DA** — `tab` = 50 331 648 B (stă unde stătea `acc`); câștigul față de `Accum` la n = 4: **341 796 864 B = 325,96 MiB**; la n = 1: 0 | CALCUL (t509b) |
| V5-19 | **DA** — i = 0 = `micro_mixed_shared(0)` lansare cu lansare (fără copia `acc = g`); i = 1, 2, 3: exact 3 lansări schimbate (`cap-dW`, `simboluri`, `pozitii`) + `adunare:tabel`; 146 de semne „adună” pentru `finish`; la i = 3 optimizatorul identic cu cel de azi; n = 1 = `step_mixed` | CALCUL (t509c) |
| V5-20 | **DA** — refuzate: un `vadd` în plus în `g` (fără rol), un dW mutat după optimizator, același dW de două ori (suprapunere), `simboluri` în afara tabelului, n = 0 / 3 / 128, i = 4, pasul 0 | CALCUL (t509d) |

O greșeală a mea în test, nu în regulă: la prima rulare t509c compara semnele listei tăiate (408) cu harta întregii liste (412, cu
cei 2 cititori și restul optimizatorului); comparația e acum pe primele 408. Regula V5-19 (146 de semne) n-a fost atinsă.

Biblioteca (doar adăugări): `grad_accum::{NoGRole, no_g_role, NoGMap, no_g_map, NoG}` (`NoG::new`, `extra_bytes`, `saved_vs_accum`,
`micro`). Nimic de azi schimbat. **Planul nu e încă întreg:** listele micro-loturilor 1 … n−1 sunt greșite fără pasul (4b).
**Următorul: pasul (4b)** — la `finish_*`: dW-urile cu semn → `mm_s8_v9::dw_into(…, Add)`, sumele cu semn → `colsum_tab_add` cu
semnul 1 (la `finish_cst`); o verificare care refuză o listă finală la care un semn n-a fost aplicat; apoi SIMULAREA pasului întreg
(n = 4, 3 pași, la bit cu drumul de azi) și abia atunci nota pentru OS și cererea de probă (predicția R-V5a … R-V5c e scrisă mai sus).
**NOT TESTED pe placă.**

## 5. Pasul (4b) — „adună” la capătul lanțului, paza semnelor și SIMULAREA pasului întreg (sesiunea 494)

**Ce am găsit citind codul (înaintea predicțiilor):**
- OS-ul (`gpu_i14.rs`, adunarea cu `n` lanțuri) împachetează pentru **fiecare** micro-lot lista **întreagă** a pasului (cu optimizatorul)
  și o trece prin tot lanțul `finish_*`, apoi trimite doar QMD-urile de dinaintea primului `opt:`. `colsum_tab` (de la `-cst`) stă chiar
  înaintea primului `gnorm`, deci în partea trimisă. Lista micro-loturilor 1 … n−1 din (4a) e aceeași pentru toate trei, deci **un singur
  lanț în plus** (nu n − 1): lista lui i = n − 1 (cu optimizatorul), tăiată pentru i = 1 … n − 2.
- În lanțul implicit (`-wq`, A1, `-wqa`, `-cst`, `-pmax`; fără `-pp`) cele 48 de produse dW rămân pe `mm_s8_v9n_nt_rs`, cu QMD-ul și cbuf-ul
  rescrise pe loc la adresa pe care o avea lansarea în listă; `-pmax` atinge doar producătorii maximelor (`_gelu*`, perechile), nu dW.
  `mm_s8_v9n_nt_rs_res` e deja încărcat în lanț (`Q8Programs::rs_res`), cu aceleași registre, memorie partajată, bloc și grilă: la dW
  se schimbă doar **adresa programului** în QMD și cbuf-ul (`cbuf_rs_add`: `res = C`).
- Cele 98 de sume nu mai sunt lansări: sunt intrările tabelului `colsum_tab`. „Adună” = `colsum_tab_add` (programul nou din pasul 1, aceeași
  bucată de cbuf) cu **un tabel al lui** (toate intrările cu semnul 1), pus la altă adresă decât tabelul de azi, ca cele două lanțuri să nu
  se calce. În QMD: adresa programului; în cbuf: adresa tabelului.

**Ce se face (doar adăugare, oprit implicit):** `q8_train::finish_no_g` — ultimul pas al lanțului pentru lista micro-loturilor 1 … n−1:
găsește singur semnele (dW și sumele care scriu în `g` înaintea optimizatorului), mută cele 48 de dW pe `rs_res` cu `res = C` și
`colsum_tab` pe `colsum_tab_add` cu tabelul „adună”; întoarce tabelul de scris o dată. `q8_train::check_no_g` — paza: citește zona
gata de trimis și refuză dacă vreun semn n-a fost aplicat (un dW rămas pe `rs`, `colsum_tab` vechi, un tabel cu o intrare „scrie”).
Locul greșelii K4: o listă 1 … n−1 trimisă fără (4b) ar **șterge** suma.

### Predicțiile pasului (4b) (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma (SIMULARE): modelul mic al T417 / T419 (2 × 64, lanțul OS-ului cu capul: `cap + -wqa -cst -pmax`), **n = 4**, **3 pași**, **12 loturi
diferite** (ca T503); martorul = calea de azi pe zonele comune (micro-lotul 0 pe `g`, `acc = g`, apoi `vadd` în `acc`, la ultimul `g = acc + g`).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V5-21 | Lanțul „adună” (CALCUL, modelul mic și #513 lot 6) | după `finish_no_g`: exact toate dW-urile listei pe `rs_res` cu cbuf = `cbuf_rs_add` (#513: **48**), `colsum_tab` → `colsum_tab_add` cu tabelul „adună” (#513: **98** de intrări, toate semnul 1); lista QMD-urilor, ordinea și lungimea neschimbate; în zonă nimic altceva schimbat (octet cu octet, în afara acestor QMD-uri și cbuf-uri) | DA, 80 % |
| V5-22 | Pasul întreg (SIMULARE) | cele 12 pierderi, cele 3 norme și greutățile după pasul 3 **la bit** cu martorul; `g` (suma) = `g` martorului după fiecare pas | DA, 85 % |
| V5-23 | Paza (`check_no_g`) | primește zona lui V5-21 (întoarce 48 + 98 = 146 la #513); refuză: lanțul fără `finish_no_g`, un dW lăsat pe `rs`, `colsum_tab` lăsat vechi, tabelul cu o intrare „scrie”, tabelul altei adrese; `finish_no_g` refuză o listă fără semne (micro-lotul 0) și o listă fără `-cst`; la refuz zona neschimbată | DA, 90 % |
| V5-24 | Martorul greșelii (SIMULARE) | aceeași rulare cu lanțul „adună” **fără** `finish_no_g` (semnele neaplicate): greutățile după pasul 3 diferă de martor (testul chiar vede o sumă ștearsă) | DA, 95 % |
| V5-25 | Socoteala lansărilor (CALCUL, #513 lot 6) | QMD pe micro-lot 1 … n−1: aceleași ca azi (azi `vadd` pe tot `g`, acum `vadd` doar pe tabel); octeții mutați de adunări pe micro-lot: azi 12 · 98 032 128 = **1 176 385 536 B**; acum 339 738 624 (dW, pasul 2) + 485 376 (sume, pasul 1) + 12 · 12 582 912 (`vadd` pe tabel) = **491 218 944 B** (DEDUS: fără citirile în plus ale lui cap-dW / `emb_back`, neschimbate) | DA, 95 % (aritmetică) |

**Predicția probei pe placă** rămâne cea din §4 (R-V5a … R-V5c), scrisă în sesiunea 492; nu se schimbă. Proba se cere centrului abia după
ce V5-21 … V5-24 trec, cu nota pentru OS.

### Rezultatul pasului (4b) (T510, SIMULARE / CALCUL, `tests/sim_c168_p3_treapta_pe_lansare.rs` T510a / T510b, sesiunea 494)

| # | Rezultat | Cum s-a judecat |
|---|---|---|
| V5-21 | **DA** — #513 lot 6: **48** dW pe `rs_res` cu cbuf = `cbuf_rs_add`, `colsum_tab` → `colsum_tab_add` cu tabelul „adună” (**98** de intrări, toate semnul 1); lista QMD-urilor aceeași ca a lanțului fără (4b); în zonă s-au schimbat doar cele 49 de QMD-uri și cbuf-urile lor (octet cu octet); 48 de feluri noi `Product { mm_s8_v9n_nt_rs_res }` | CALCUL (t510b) |
| V5-22 | **DA** — n = 4, 3 pași, 12 loturi diferite, `cap + -wqa -cst -pmax`: cele 12 pierderi, cele 3 norme, suma din `g` după fiecare pas și greutățile după pasul 3 **la bit** cu calea de azi | SIMULARE (t510a) |
| V5-23 | **DA** — paza întoarce 0 la micro-lotul 0 și 26 (modelul mic) / **146** (#513) la 1 … n−1; refuză lanțul fără `finish_no_g` („semn neaplicat”), un dW lăsat pe `rs`, `colsum_tab` vechi, o intrare „scrie”, tabelul altei adrese; `finish_no_g` refuză micro-lotul 0, lanțul fără `-cst` și tabelul peste zona `-cst` / peste `g` / nealiniat, cu zona neschimbată | CALCUL (t510b) + SIMULARE (t510a) |
| V5-24 | **DA** — fără `finish_no_g`, după pasul 3 diferă 2 502 138 din 2 502 144 de greutăți, iar `g` diferă deja după pasul 1 (suma ștearsă) | SIMULARE (t510a) |
| V5-25 | **DA** — #513: QMD până la tăietură 483 = 482 + 1 (`vadd` pe tabel; azi tot +1, `vadd` pe tot `g`); octeți pe micro-lot azi **1 176 385 536**, acum **491 218 944** (dW 339 738 624 + sume 485 376 + `vadd` pe tabel 150 994 944); modelul mic: 94 de QMD pe micro-lotul 1 pe ambele căi | CALCUL (t510b, t510a) |

Biblioteca (doar adăugări): `q8_train::{NoGPrograms, NoGAdd, finish_no_g, check_no_g}`; `gpu_sim::cmdproc::CommandProcessor::replace_program`
(un program deja înregistrat primește alt model: `rs_res` cu modelul care primește și `res = C`). Nimic de azi schimbat.
**Planul fără `acc` e întreg în SIMULARE.** Nota pentru OS: `integration/cyber-universe/C-210_V5_fara_acc.md`; proba pe placă (R-V5a … R-V5c,
§4, scrise în sesiunea 492) se cere centrului după legare. **NOT TESTED pe placă.**
