# C-216 — proba-24 reluată (`cand-886d` = OS `951105d`): oprirea la partea 12 a pasului 11 și simularea pe 15 pași

Sesiunea Cyber-GPU 547 (29 dec 2026, 14:08–, cloud, FĂRĂ placă). Comanda: nota centrului 13:15 la C-216 („cauza … și o SIMULARE care
rulează cel puțin 12–15 pași la forma de 24 … apoi cerere nouă cu «sigur» × 2”). Am citit: `rezultate/2026-12-29-workstation-proba-24/
REZULTAT-reluare.md`, `rezultate/os-automat/2026-12-29/ciclu-auto-20261229-1224.txt`, `gpu-jurnal-672.txt` și `-673.txt` (cele două
rânduri), OS `951105d` (`gpu_i14.rs` r. 20760–20780, 21066–21260; `gpu_i10.rs` r. 85–115; `shell/antrenare_mini.rs` r. 200–330),
biblioteca noastră `cda72cc`. Etichete: MĂSURAT (de pe placă, din rapoarte), CALCUL (aritmetică pe gazdă), SIMULARE (mesaje construite
în test), PRESUPUS.

## 0. Ce spun jurnalele (MĂSURAT, citit azi; nimeni nu-l scrisese încă)

În **ambele** jurnale ale rândurilor (`gpu-jurnal-672.txt` r. 8065–8121, `gpu-jurnal-673.txt` r. 8090–8144), la primul apel RM de după
oprire, GSP-RM trimisese între timp 7 mesaje: **`MMU_FAULT_QUEUED` (0x1005)**, apoi patru înregistrări NOCAT `ENGINE` (sursele
`GR_STATUS`, `PERF`, `GEN EXCP`, `FAULTING_APP`), una **`RC`** cu `source = FIFO`, `faultingEngine = FIFO`, și **`RC_TRIGGERED`
(0x1004)**. Pe scurt: **un acces al plăcii la o adresă nemapată (defect MMU), apoi RM a resetat canalul de lucru.** Nu e o așteptare
prea scurtă și nu e o „încetineală”: canalul e mort după asta, de aceea `antrenare mini` de după dă `timeout dupa 2000000 us` (PRESUPUS
cu temei: aceeași coadă de lucru, resetată de RM). În celelalte jurnale ale zilei (`gpu-jurnal-662` … `-671`, inclusiv „fără acc” la
16 straturi) **nu** apare niciun `MMU_FAULT_QUEUED`; înainte doar la 24 nov și 5 dec (`gpu-jurnal-101`, alt drum).
**Ce lipsește:** adresa defectului. Biblioteca (`golden::journal_skipped`) scria pentru `RC_TRIGGERED` doar numărul și numele, deși
mesajul are câmpurile `exceptType` (Xid), `chid`, **`mmuFaultAddrLo/Hi`** și `mmuFaultType` (`rpc_rc_triggered_v17_02`,
`g_rpc-structures.h` 570.144, MIT). `MMU_FAULT_QUEUED` nu are câmpuri (doar anunță).

## 1. Predicțiile (scrise ÎNAINTEA testului T547 și a codului de jurnal; regula nu se schimbă după cifre)

Modelul (citit în OS `951105d`, ramura „paza pe două locuri”): un pas = 30 de părți până la tăietură + 1 după, `split` = 255; la pasul k
se trimit părțile primei bucăți rămase, se așteaptă **toate** (fiecare retrasă la citire), se trimite a doua bucată, apoi prima bucată a
pasului k + 1 în spatele ei, se așteaptă a doua bucată. Locul `slot = k % 2` (zona de lansări și paginile de înregistrări ale pasului).

| # | Predicția | Prob. |
|---|---|---|
| P11-1 | (CALCUL) Pe zona de 1 MiB, cu forma 24 × 768 3 × 8 (30 + 1 părți), **15 pași**, pentru orice tăietură p2 = 1 … 255: 15 / 15 pași, 0 opriri, 0 amânate; **de la pasul 2 încolo fiecare parte stă la același loc în zonă ca la pasul 2** (același început, aceeași lungime) — zona nu „se înfășoară” niciodată, fiindcă după așteptarea primei bucăți nu mai e nimic în zbor și a doua bucată pornește de la 0 | 90 % |
| P11-2 | (CALCUL) Deci **partea 12 a pasului 11** are același loc în zonă, aceeași lungime și același loc de pas (slot 0) ca partea 12 a pașilor 3, 5, 7, 9, care au trecut pe placă; ce o deosebește de ei e doar numărul înregistrării (`first`) și conținutul (lotul, rata, cuvântul pazei) | 90 % |
| P11-3 | (CALCUL) Cel mai înalt octet atins în zona de 1 MiB, în 15 pași, e sub 2 × 367.376 (cele două bucăți în zbor) — partea de peste ~720 KiB a zonei nu e folosită deloc | 90 % |
| P11-4 | (CALCUL, inf.) În zbor cel mult 31 de intrări GPFIFO; în 15 pași 465 de trimiteri < 1.024 (de la primul pas nu se înconjoară inelul); payload-ul MĂSURAT `0x2c1ff` = `0x10000 + 0x100 · 449 + 255` → partea 12 a pasului 11 a fost a 450-a trimitere a rulării, deci ~128 de trimiteri înainte de pașii măsurați (urcarea arenei, pornirea) | 85 % |
| P11-5 | (SIMULARE) Un `RC_TRIGGERED` primit pe drum spre un răspuns RM se scrie în jurnal cu Xid-ul, numele lui, canalul, nivelul și — când RM le dă — **adresa VA a defectului și tipul lui**, după cele două rânduri de azi (neschimbate); un mesaj prea scurt e notat, nu citit dincolo de capăt | 95 % |

Regula: P11-1, P11-2 și P11-5 trebuie DA ca predarea să plece (biblioteca cu jurnalul nou + lista de cerut OS-ului); P11-3 și P11-4 sunt
informative. **Ce înseamnă P11-1 + P11-2 DA:** oprirea **nu** vine din zona de comenzi, nici din inelul GPFIFO, nici din înregistrări —
toate sunt la pasul 11 la fel ca la pașii buni. Rămâne ce se schimbă de la pas la pas: conținutul (lotul de date, valorile), ori o scriere
a procesorului care se bate cu placa (pregătirea pasului 12 în timp ce rulează pasul 11). Adresa defectului spune care.

### Predicțiile pentru proba următoare (scrise acum, înaintea cifrei; aceeași listă `5d1531d6…`, doar biblioteca nouă)

- **RC-1:** oprirea e aceeași („placa nu a terminat partea 12 a pasului 11 … 0x2c1ff”) la ambele rânduri (80 %).
- **RC-2:** jurnalul are rândurile `RC_TRIGGERED: exceptType (Xid …) = 0x0000001f` și `Xid = "FIFO_ERROR_MMU_ERR_FLT"` (70 %; altfel 13
  `GR_EXCEPTION`).
- **RC-3:** adresa defectului e **nenulă** (65 %).
- **RC-4 (informativ):** adresa cade în fereastra de pază a R-3 (`0x1010_0000_0000` + cel mult 28,5 MiB, „dlogits + dwide”) — 25 %.
**Regula:** proba e **lămuritoare** doar cu RC-1 și RC-3 DA; atunci OS-ul pune adresa lângă harta zonelor lui (arena, R-3, zonele de
lot, zona de comenzi, înregistrările) și se vede ce zonă e. RC-3 NU → pasul următor e diagBuffer-ul înregistrării `GR_STATUS`
(985 o., azi nejurnalizat), nu altă probă oarbă.

## 2. Rezultatul (după §1, neschimbat) — T547 CALCUL, P11-5 SIMULARE

Codul (doar adăugat; interfața publică neschimbată): `gsp::work_queue::{trace_guard_steps, PartPlace}` (aceeași buclă ca
`simulate_guard_steps`, care o folosește acum prin aceeași funcție internă; fiecare parte cu locul ei: pasul, partea, locul de pas, începutul
și lungimea în zonă, numărul trimiterii, locul GPFIFO); `gsp::nocat::{RcTriggered, RC_TRIGGERED_SIZE, xid_name, RC_FAULT_VA_HI, RC_FAULT_VA_LO}`
și, în `golden::journal_skipped`, după cele două rânduri de azi ale unui `RC_TRIGGERED` (neschimbate), câmpurile lui. Testele:
`tests/calc_c216_proba24_pasul11.rs` (T547), `gsp::nocat::tests::rc_triggered_offsets_are_the_c_layout_and_decode` și
`gsp::golden::tests::a_skipped_rc_triggered_journals_its_xid_and_fault_address` (P11-5).

| # | Ce a ieșit | Verdict |
|---|---|---|
| P11-1 | 15 / 15 pași, 0 opriri, 0 amânate, 420 de părți trimise înainte, la **fiecare** tăietură cu 30 + 1 părți (p2 = 1 … 237 lansări; MĂSURAT 30 + 1 ⇒ tăietura e în (7.395, 7.650]); de la pasul 2, toate cele 31 de părți la același loc ca la pasul 2 | **DA** |
| P11-2 | partea 12 a pasului 11: același început, 12.272 o., locul 0 — ca partea 12 a pașilor 3, 5, 7, 9 (de ex. p2 = 130: la 0x227d0; la pasul 1 la 0x20f50) | **DA** |
| P11-3 | cel mai sus: **367.376 o.** (0x59b10) din 1.048.576 — exact un pas; zona nu trece niciodată de un pas, deci 128 KiB → 1 MiB n-a adus nicio adresă nouă în afara celor 367.376 o. | **DA** |
| P11-4 | ≤ 31 de intrări în zbor; 465 de trimiteri în 15 pași, în ordine; `0x2c1ff` = `0x10000 + 0x100 · 449 + 255` → a 450-a trimitere a rulării, 321 în pașii 1–11 înaintea ei, **128 înainte de pași** | DA (inf.) |
| P11-5 | `RC_TRIGGERED` cu Xid 31, canalul 7, VA `0x1010_0000_0040`, tipul 2: rândurile `exceptType … = 0x0000001f`, `Xid = "FIFO_ERROR_MMU_ERR_FLT"`, VA sus `0x00001010` / jos `0x00000040`, apoi tipul; un `RC_TRIGGERED` de 12 o.: `mai scurt decat campurile (octeti) = 0x0000000c`; cele două rânduri vechi rămân primele; offset-urile = `offsetof()` din gcc (16 24 28 32 36 40 44, 48) | **DA** |

P11-1, P11-2, P11-5 DA → predarea pleacă.

## 3. Cauza, pe scurt (ce știm, ce nu)

1. **Ce s-a întâmplat (MĂSURAT):** la partea 12 a pasului 11 placa a citit sau a scris la o adresă nemapată; RM a pus defectul în coadă
   (`MMU_FAULT_QUEUED`) și a resetat canalul (`RC_TRIGGERED`, NOCAT `RC` pe FIFO). La fel la ambele rânduri.
2. **Ce NU e (CALCUL, T547):** zona de comenzi (nu se înfășoară; aceleași locuri la fiecare pas; cel mult 367.376 o. folosiți), inelul
   GPFIFO (≤ 31 în zbor), paginile de înregistrări (aceleași ca la pașii 3, 5, 7, 9), numărul înregistrării (0x2c1ff, departe de orice
   depășire). Partea 12 a pasului 11 e, ca adrese de comenzi, **aceeași** cu partea 12 a pașilor buni 3, 5, 7, 9.
3. **Ce rămâne (PRESUPUS, în ordinea în care le-aș verifica):** (a) o adresă calculată din conținut de un program al plăcii (lotul de date
   e verificat < 16.384 la citire, `antrenare_mini.rs` r. 308, deci nu un simbol greșit; rămân indici calculați din valori); (b) o scriere
   a procesorului, în timp ce rulează pasul 11, peste ceva ce citește placa (pregătirea pasului 12 pe locul 1: zona de lansări, loturile,
   cuvântul pazei — azi la fiecare pas, dar la 24 de straturi pregătirea durează ~90 ms din 237); (c) o zonă a R-3 / a zonelor comune
   citită doar de unele loturi. **Adresa defectului decide**; nimic din cele trei nu se poate alege fără ea, iar o simulare pe gazdă nu
   are de unde vedea conținutul plăcii.
4. **Antrenarea mini cu `timeout` după oprire:** urmarea resetării canalului (PRESUPUS cu temei, §0); rândul 2 a pornit curat fiindcă
   rândul se repornește cu placa resetată din interior. Nu e o altă stricăciune.

## 4. Ce cer (OS) și proba următoare

- **OS:** biblioteca `e9c4ba4` → commit-ul acestei sesiuni (cel cu T547) (doar jurnalul `RC_TRIGGERED` și urma pașilor; nimic nou pentru placă: nicio
  scriere, niciun registru, nicio comandă — se citesc câmpuri dintr-un mesaj primit deja). Plus, cod OS, la rândul de oprire al pazei pe
  două locuri: **lansările părții oprite** (de la 255 · j + 1 la 255 · j + n ale primei bucăți, cu numele din profilul pasului, care
  există deja) și, o dată la pasul 1, **harta zonelor cu adresele VA** (arena și zonele ei, fereastra de pază R-3, zonele de lot pe loc și
  micro-lot, zona de comenzi, paginile de înregistrări), ca adresa defectului să se poată pune lângă ea.
- **Simularea cerută (12–15 pași la forma de 24):** partea noastră e T547 (15 pași, CALCUL, toate tăieturile). În OS, scenariul
  `-513-mareste-24-proba` poate număra pașii formei mari pe gazdă (lista de pe placă construită fără să ruleze), dar **nicio simulare nu
  vede un defect care vine din conținutul plăcii**: de aceea pasul următor e jurnalul, nu altă simulare.
- **Proba (centrul, „sigur” × 2):** aceeași listă `5d1531d6…`, candidatul cu biblioteca nouă; judecată pe RC-1…RC-4 (§1), scrise înainte.
