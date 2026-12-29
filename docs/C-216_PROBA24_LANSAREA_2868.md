# C-216 — proba-24 a treia (`cand-908c`): ce e lansarea 2868, de unde își ia adresa, de ce la pasul 11, ce cerem

Sesiunea Cyber-GPU 549 (29 dec 2026, 20:08–, cloud, FĂRĂ placă). Comanda: nota centrului 18:30 la C-216 („CYBER-GPU: (1) ce program
e lansarea 2868 … și din ce își calculează adresa; (2) de ce la pasul 11 și nu la pașii 1–10; (3) cererea următoare (reparație sau
încă o probă care citește), cu regula scrisă înainte”). Am citit: `rezultate/2026-12-29-workstation-proba-24/REZULTAT-a-treia.md`,
`rezultate/os-automat/2026-12-29/ciclu-auto-20261229-1813.txt` (rândurile 219–357: harta P6-674, oprirea P6-672, `RC_TRIGGERED`),
OS `e8a798c` (doar citit: `gpu_i14.rs` r. 15630–15690, 16740–16760, 19540–19560, 19870–19935, 19960–20830, 21199, 21590–21750),
`tools/nak/emb_fwd_k.comp` și `out/emb_fwd_k.sm86.txt`. Etichete: MĂSURAT (de pe placă, din rapoarte), CALCUL (aritmetică pe gazdă,
cu biblioteca), PRESUPUS.

## 0. Ce știm de pe placă (MĂSURAT, ambele rânduri)

Oprirea la lansarea **2868 din 7633** a pasului 11 (a 63-a a părții 12, lansările 2806…3060); Xid 31 `FIFO_ERROR_MMU_ERR_FLT`,
canalul 1, nivel fatal, `mmuFaultType` 0; adresa defectului **0xf49313000** (rândul 1) / **0xf66b45000** (rândul 2), nemapată, sub
arenă. Tranzitul lotului prin RAM: **„zona de tranzit 20480 B”**. 7633 QMD pe pas (7661 fără `--greutati-o-data`). Tabelul simbolurilor
`w` începe la 0x1034bab000.

## 1. Ce e lansarea 2868 (CALCUL, T549 `t549_proba24_launch_2868`)

OS-ul a scris „lanțul micro-lotului ~4, lansarea 438 din 810”: 810 e lungimea listei **neîmpachetate** (808 + 2). Pe placă un lanț are
mai multe QMD-uri (copiile lotului, copiile greutăților, rotunjirile pe 8 biți). Am refăcut pe gazdă pasul probei cu aceeași bibliotecă,
în ordinea OS-ului: planul pe bucăți 24 × 768, 3 × 128, K = 4, aceleași rescrieri, același împachetor, aceleași finisări (v10, capul,
capul pe bucăți `xent_ko16`, `-wq -wqa -cst -pmax`), aceleași 4 copii ale lotului prin RAM și 2 înapoi. Apoi l-am așezat cum îl trimite
OS-ul pe zonele comune (`SharedStepLayout`, nou în `grad_accum`):

- un lanț = **955 QMD** până la tăietură (4 copii ale lotului + 4 copii ale greutăților + 947), coada = 6 (2 copii înapoi + 4 ale
  optimizatorului);
- micro-lotul 0 = 955 + copia `acc = g` + copia pierderilor; micro-loturile 1…6 = 951 (fără cele 4 copii ale greutăților) +
  `adunare:acc` + copia pierderilor; micro-lotul 7 = 951 + `adunare:final` + coada;
- **total 7661 fără `--greutati-o-data`, 7633 cu ea = exact cifra MĂSURATĂ.**

Lansarea 2868 = **micro-lotul 3 (al 4-lea din 8), al 5-lea QMD al lui** = `inainte:incorporari` pe **`emb_fwd_k`** (intrarea fazei pe
bucăți), imediat după cele 4 copii RAM → VRAM ale lotului acestui micro-lot (lansarea 2867, terminată, e a 4-a copie). Argumentele ei:
`tok` = ferestrele micro-lotului (zona lui de lot), `emb` = `w` (tabelul simbolurilor).

## 2. Din ce își calculează adresa (CALCUL, citit din programul compilat)

`emb_fwd_k` (`out/emb_fwd_k.sm86.txt`, blocul 6): indicele = `tok · C + col` pe **32 de biți** (`imad`), **extins cu semn** (`prmt
0xbbbb`), × 4, + `emb`. Un simbol bun (< 16 384) ajunge doar în [0x1034bab000, 0x1037bab000). Ambele adrese ale defectului sunt cu
0xeb898000 / 0xce066000 **sub** tabel: se poate doar cu un indice ≥ 2^31, adică un „simbol” ≥ 2 796 202. **Deci la pasul 11, micro-lotul
3, în ferestrele din VRAM era cel puțin o valoare care nu e simbol.** (Alternativa — adresa `tok` din cbuf greșită — rămâne posibilă,
dar cbuf-ul e același la toți pașii; §3 o face puțin probabilă.)

## 3. De ce la pasul 11 (CALCUL pe codul OS + T549b; cauza propusă, PRESUPUS până la PRE-1)

OS-ul pune tranzitul micro-loturilor unul după altul în jumătatea RAM a locului, la `(j + 1) · a_stage`, cu
`a_stage = stage_need.next_multiple_of(4096)` și `stage_need` = tranzitul **primului lot** (`gpu_i14.rs` r. 16751–16753, 19552). Dar
tranzitul unui lot pe bucăți **crește cu numărul de simboluri distincte** (listele `off` / `dst` se urcă la lungimea lor). T549b:

| Ce | CALCUL |
|---|---|
| primul lot dă 20 480 B (MĂSURAT) când are 705…767 simboluri distincte | DA (tabelul pe 1…1536) |
| `a_stage` = 20 480 (deja multiplu de 4096) | **rezervă 0** |
| un micro-lot j = 0…5 cu **≥ 769** distincte: zona pierderilor lui (copia înapoi, scrisă de placă **după** partea lui) trece peste `a_stage` | cu 256 B la 769, până la 6 144 B la 1 536 |
| ce e acolo | **începutul tranzitului micro-lotului j + 1 = primele id-uri ale ferestrelor lui** |
| cel mai mare tranzit al formei (`batch_ram::staging_len_max`) | 26 880 B → pasul sigur 28 672 B (nicio depășire, 1…1536) |

Lanțul pe placă, în ordine: partea lui j → copia pierderilor lui j (pierderi f32 ≈ 7 scrise peste primele 64…1536 id-uri ale lui
j + 1 din RAM) → copiile lotului lui j + 1 (aduc acele valori în VRAM) → `emb_fwd_k` al lui j + 1 citește un f32 ca simbol → indice
uriaș → defect MMU. Se potrivește cu tot ce s-a văzut: **același loc la ambele rânduri** (datele sunt aceleași, deci același lot cu
≥ 769 distincte), **adresa diferă** de la o rulare la alta (biții pierderilor diferă puțin, iar × 3 072 îi împrăștie; primul fir care
cade e oricare), oprirea vine **la al 4-lea micro-lot**, la **prima lansare de calcul** după copiile lui, iar simularea n-o putea prinde
(loturile sintetice au toate același număr de distincte). **Ce nu se știe încă:** dacă micro-lotul 2 al pasului 11 chiar are ≥ 769
distincte (se poate număra pe procesor, fără placă: PRE-1).

**Riscuri pe care le scoate la iveală (CALCUL):** micro-lotul 7 (ultimul, la 0) cu ≥ 961 distincte (CALCUL de mână, aceeași rotunjire) și-ar avea coada listei `rows`
acoperită de tranzitul micro-lotului 0 → `inapoi:simboluri` ar citi rânduri greșite **fără defect** (gradient stricat în tăcere).
Același cod servește și nopții de 16 × 768 (alt `stage_need`, altă rezervă): reparația de mai jos le acoperă pe toate.

## 4. Ce cerem (scris ÎNAINTEA oricărei cifre noi; regula nu se schimbă după cifre)

**A. Verificarea pe procesor (OS, fără placă, nimic trimis):** pe aceeași listă (`5d1531d6…`, același start din pachet), pașii 1–12,
fiecare micro-lot: numărul de simboluri distincte `c`, `staging.len()` și capătul zonei pierderilor față de `a_stage` = 20 480.
- **PRE-1:** primul micro-lot j ∈ 0…5 al cărui capăt al pierderilor trece de 20 480 (adică `c` ≥ 769) e **pasul 11, micro-lotul 2**
  (al 3-lea din 8) — 75 %.
- **PRE-2:** primul lot (pasul 1, lotul planului) are 705…767 distincte — 95 % (urmează din 20 480 MĂSURAT și T549b).
- **PRE-3 (inf.):** la pașii 1–10 niciun micro-lot 0…5 nu trece de 20 480 — 80 % (e PRE-1 privit invers).

**B. Reparația (cod OS, mică; nimic nou pentru placă: aceleași programe, aceleași copii, doar alt loc în RAM):**
`a_stage = nvidia_ga104::batch_ram::staging_len_max(&probe0)?.next_multiple_of(4096)` (28 672 B la forma probei) în locul lui
`stage_need`; aceeași verificare `(acc_n − 1) · a_stage + max ≤ stage_cap`; și, la fiecare pas, refuz („NU A RULAT”) dacă vreun
micro-lot are `staging.len() > a_stage`. Biblioteca: commit-ul acestei sesiuni (doar adăugat).

**C. Proba-24 a patra (centrul, „sigur” × 2, după A și B; aceeași listă `5d1531d6…`):**
- **RP-1:** pasul 11 trece; rularea face **cel puțin 100 de pași** fără `MMU_FAULT_QUEUED` / `RC_TRIGGERED` — 75 %.
- **RP-2:** rândul tranzitului arată 28 672 B între micro-loturi și verificarea pe pas DA la toți pașii — 95 %.
- **RP-3:** pasul pe placă (pașii 3–10) în ±1 % de 236,2 ms (reparația nu atinge placa) — 85 %.
- **RP-4:** `punct.ck` și `punct-proba.ck` neatinse, nimic scris — 95 %.

**Regula:** cauza e **confirmată** doar cu PRE-1 DA și RP-1 DA. PRE-1 DA și RP-1 NU → a doua cauză, după PRE-1 rămâne reparația, iar
oprirea nouă se citește la fel (lansarea, adresa). **PRE-1 NU → ipoteza din §3 cade**: atunci nu reparația, ci o probă care citește —
după oprire, ferestrele micro-lotului oprit citite din VRAM (prima valoare ≥ 16 384, poziția ei) și cbuf-ul QMD-ului oprit (`tok`,
`emb`) față de zona lui de lot.

## 5. Ce rămâne neatins

24 × 768 rămâne la 10 pași până la RP-1; 16 × 768 și linia de 5 ianuarie nu sunt atinse. Codul nou (doar adăugat; interfața publică
neschimbată): `grad_accum::{SharedStepLayout, StepSpot}` (aritmetică: locul unei lansări într-un pas pe zone comune, pentru rândul de
oprire al OS-ului: micro-lotul și numele din profilul micro-lotului 0) și `batch_ram::staging_len_max`. Testele:
`tests/calc_c216_proba24_lansarea.rs` (T549, T549b; CALCUL). Nimic de aici nu a rulat pe placă.

## 6. Precizare la RP-4, scrisă înaintea probei a patra (sesiunea 551, 30 dec 2026 00:10; predarea `e25-revizie-motor` P680 §2)

Scrisă când în hub nu era nicio cifră a probei a patra (`cand-908e`, pregătit de laborator la 29 dec 23:45; niciun raport în `rezultate/`).
RP-1, RP-2, RP-3, PRE-1…PRE-3 și **regula de confirmare (PRE-1 DA și RP-1 DA) rămân neschimbate**; RP-4 nu intră în regulă.

- **R69-1 (revizia motorului) e corect, greșeala e a noastră:** rândul 1 al listei e faza pe bucăți cu `--trecere-proba 300`; la capătul
  fazei scrie punctul fazei în `punct-proba.ck` (OS `e4c4413`, `gpu_i14.rs` r. 22348–22362, `CKPT_513_AT_PHASE_END`; citit și de noi), iar
  rândul 2 îl reia pe simboluri. RP-4 („`punct.ck` și `punct-proba.ck` neatinse”) ar fi ieșit NU tocmai la o probă reușită. Se judecă așa:
  - **RP-4a:** `punct.ck` (117.064), copia `deoparte/`, modelul și pachetul neatinse; nimic altceva scris pe disc decât `punct-proba.ck` — 95 %.
  - **RP-4b (informativ, nu decide):** dacă rândul 1 ajunge la capătul fazei, `punct-proba.ck` e rescris (punctul fazei, apoi pașii rândului 2);
    dacă se oprește înainte, rămâne neatins. Rescrierea e semn bun, nu greșeală.
- **De știut înainte (centrul):** punctul de la pasul 8.000 din `punct-proba.ck` de acum (`b384a116…`, al probei A3) se pierde dacă rândul 1
  ajunge la capătul fazei. Noi nu-l mai folosim (verdictul A3 e dat, 530); dacă îl vrea cineva, copia deoparte e o scriere pe disc → hotărârea centrului.
- **R69-3 închis (CALCUL, T551 în `tests/calc_c216_p680_r69.rs`):** `staging_len_max` primește și planul cu două locuri
  (`with_batch_slots_patches`, `with_batch_slots`), pe ambele locuri, cu același rezultat ca planul cu un loc (26 880 B la 3 × 128 × 4,
  24 straturi); orice lot al formei (1…1.536 distincte, pe fiecare loc) rămâne sub el; 8 micro-loturi = 7 × 28 672 + 26 880 = 227 584 B ≤ 32 MiB.
  Deci apelul din OS (r. 19557, `?`) nu poate opri rândul din cauza planului cu două locuri. Nimic nou în bibliotecă.
- **R69-2 (nopțile de 12 / 16 straturi):** de acord că e probabil neatinse (117.000 de pași fără defect MMU). Proba care închide întrebarea e
  doar pe procesor (partea A pe toată lista nopții) și cere pachetul de date de pe workstation: e a OS-ului și a centrului, după proba a patra,
  doar dacă o cer. Predicția noastră, scrisă acum: **N-1:** niciun micro-lot al nopții de 16 × 768 peste spațiul vechi (70 %).
