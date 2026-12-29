# C-216 — zona de comenzi la 24 × 768 (proba-24, 29 dec 2026): de ce s-a oprit, de ce n-a prins-o simularea, cât trebuie

Sesiunea Cyber-GPU 545 (29 dec 2026, 06:08–, cloud, FĂRĂ placă). Comanda: nota centrului 04:11 la C-216
(„cyber-gpu + cyber-universe: cum încap comenzile unui pas la 24 de straturi cu 8 loturi adunate … cu SIMULARE care prinde
tocmai oprirea asta … de ce?”; „de citit și” cele trei puncte). Am citit: `rezultate/2026-12-29-workstation-proba-24/REZULTAT.md`,
`ciclu-auto-20261229-0313.txt`, `gpu-jurnal-663.txt`, `e25-revizie-motor/PROBA-24-RAPORT.md` + `sim-zona-comenzi/`, OS `62a6ed68`
(`gpu_i14.rs` r. 21040–21300, `gpu_i10.rs` r. 85–100, `gpu_i11.rs` r. 395–420), biblioteca noastră `91fe4a7`.

## 1. Predicțiile (scrise ÎNAINTEA testului T545; regula nu se schimbă după cifre)

Etichete: CALCUL = aritmetica de pe gazdă (aceeași funcție `place` a cercului din `WorkQueue`, nimic trimis la placă);
SIMULARE = `gpu-sim` / un `Mmio` de probă. Nimic de aici nu a rulat pe placă.

Modelul (citit în OS, `gpu_i14.rs` r. 21066–21250, ramura „paza pe două locuri”, cea a nopții): un pas = prima bucată `p1`
(lansările până la `opt_step`, tăiate în părți de `split` = 255 lansări) + a doua bucată `p2`; o parte de n lansări are
`4 · sequence_words_fresh(n) = 32 + 48 n` octeți. Pe pas: (1) se trimit părțile lui `p1` care n-au plecat înainte; (2) se
așteaptă toate (fiecare e retrasă la citirea ei, `gpu_i11.rs` r. 416); (3) se trimite `p2`; (4) cât încape, părțile lui
`p1` ale pasului următor, oprite la primul „nu e loc” (`amânate`); (5) se așteaptă `p2`. Un „nu e loc” la (1) sau (3) oprește rularea.

| # | Predicția | Prob. |
|---|---|---|
| ZC-1 | `StepCut` + `part_bytes` dau la octet rândurile MĂSURATE: 7.633 lansări în 30 + 1 părți = **367.376 o.** (proba-24); 2.577 în 11 + 1 = 124.080 (PF-4); 2.573 în 11 + 1 = 123.888; 1.964 într-o bucată de 8 părți = 94.528 | 95 % |
| ZC-2 | Cercul de 128 KiB cu forma 24 × 768 3 × 8: oprit **la pasul 1, înaintea oricărei trimiteri** (ca pe placă) — fiindcă `need` > zona | 95 % |
| ZC-3 | Cercul de 128 KiB cu forma PF-4 (16 × 768 6 × 4, 2.577 lansări), 200 de pași: 0 opriri, **0 amânate**, toate cele 11 părți `p1` trimise înainte la pașii 2…200 — ca pe placă (PF-4: „0 amanate”) | 85 % |
| ZC-4 | Cercul de **1 MiB** cu 24 × 768 3 × 8, 200 de pași, pentru **orice** tăietură (p2 = 1 … 255 de lansări): 0 opriri, 0 amânate; și cu pași fără „înainte” amestecați (puncte, refaceri) | 85 % |
| ZC-5 | Zona cea mai mică cu care 24 × 768 3 × 8 merge fără amânări = `need` rotunjit la pagină (0x5A000 = 368.640 o.); cu o pagină mai puțin se oprește la pasul 1. Deci pe paza pe două locuri **nu trebuie 2 · need** (rândul OS „cel mult 734.752 … așteaptă locul” e prudent, nu o cerință) | 70 % |
| ZC-6 | În zbor, cel mult 31 de intrări GPFIFO (o bucată `p1` întreagă + nimic altceva) ≪ 1.023 (inelul `work_channel::ENTRIES` = 0x400) | 95 % |
| ZC-7 | `VramWindow` (SIMULARE, `Mmio` de probă): când registrul ferestrei BAR0 (0x1700) se citește 0xffffffff, mutarea ferestrei întoarce `HardwareFault 0xffffffff` **fără nicio scriere** în 0x1700 (azi biblioteca scrie 0xfc013388 = citirea greșită cu baza nouă peste ea — `gpu-jurnal-663.txt` r. 6324) | 90 % |

Regula: ZC-1…ZC-4 și ZC-7 trebuie DA ca predarea să plece; ZC-5 și ZC-6 sunt informative (o NU la ZC-5 schimbă doar ce
mărime propunem, nu predarea).

## 2. Rezultatul T545 (CALCUL) și ZC-7 (SIMULARE), citit după regulă

Codul (doar adăugat, nimic schimbat în interfață): `gsp::work_queue::{StepCut, part_bytes, ZoneRun, simulate_guard_steps}`
(numără pasul cum îl taie OS-ul și îl trece prin **aceeași** funcție `place` a cercului din `WorkQueue`) și, în
`vram_window`, refuzul de a scrie fereastra pe o citire de 0xffffffff (§5.1). Testele: `tests/calc_c216_zona_comenzi.rs`
(T545) și `vram_window::tests::a_window_register_read_as_all_ones_is_not_written` (ZC-7).

| # | Ce a ieșit | Verdict |
|---|---|---|
| ZC-1 | 367.376 (30 + 1 părți), 124.080 (11 + 1), 123.888 (11 + 1), 94.528 (8) — toate la octet cu rapoartele | **DA** |
| ZC-2 | `need` 367.376 > 131.072 → OS-ul refuză la pasul 1; cercul singur ar fi pus 10 părți (122.720 o.) și s-ar fi oprit la a 11-a — pe placă refuzul pe `need` vine întâi, nimic trimis | **DA** |
| ZC-3 | 200 / 200 de pași, **0 amânate**, 2.189 = 199 × 11 părți trimise înainte (pe placă, PF-4: 56.859 înainte, 0 amânate) | **DA** |
| ZC-4 | 1 MiB: 200 / 200 pentru fiecare tăietură p2 = 1…255, cu și fără pași fără „înainte”; în zbor cel mult 367.376 o. și 31 de intrări | **DA** |
| ZC-5 | zona minimă = 0x5A000 (360 KiB) la toate tăieturile, DAR „cu o pagină mai puțin se oprește” e adevărat doar pentru p2 mic (1, 17); la p2 = 130 / 255 cercul merge și cu 0x59000, fiindcă `p1` și `p2` nu stau niciodată deodată în zbor — doar refuzul OS-ului pe `need` îl oprește | **NU** (informativ) |
| ZC-6 | cel mult 31 de intrări GPFIFO din 1.023 | DA (inf.) |
| ZC-7 | `HardwareFault 0xffffffff`, nota în jurnal, o singură scriere în 0x1700 (mutarea bună); valoarea din citirea greșită nu mai e scrisă | **DA** |

ZC-1…ZC-4 și ZC-7 DA → predarea pleacă. ZC-5 NU nu schimbă propunerea: arată doar că rândul OS „cu prima bucată a pasului
următor: cel mult 2 · need (… așteaptă locul)” e mai prudent decât cercul (pe paza pe două locuri, pasul următor se
trimite doar lângă a doua bucată, nu lângă prima) — tot ce trebuie e `need ≤ zona`.

## 3. De ce n-a văzut-o simularea scenariului `--lungi … -513-mareste-24-proba` (123 / 123)

Sigur, citit în OS `62a6ed68`, `gpu_i14.rs` r. 15443–15460: în SIMULARE (`board = false`) pasul #513 se face pe **modelul
mic** (E 128, 2 capete, T 64 / 128) cu `split` = 32 — forma de pe placă (`train::M513`, mărită la 24 × 768, lot 3 × 8)
există doar cu `board = true`. Verificarea `need > l.push.size` (r. 21071–21081) rulează și în SIMULARE, dar pe lista
modelului mic, care are ~750 de lansări și încape lejer (e25-revizie-motor, §5). Lipsa e de formă, nu de cod: nimic din
simulare nu numără lista formei mari. Cum se prinde de acum, fără placă:
- **în bibliotecă (gata, T545):** `StepCut::guard(n, cut, split).fit_line(zona)` dă rândul `INCAPE / NU INCAPE` pentru
  orice număr de lansări, iar `simulate_guard_steps` trece pasul prin cercul adevărat; ambele rulează pe gazdă în milisecunde.
- **în OS (propunere, cod OS):** rândul intră în **poarta formei**, lângă VRAM, socotit din lungimea listei de pe placă
  (`train::M513` mărit, aceeași funcție care face lista) înainte de orice mapare — și în SIMULARE, unde lista mare se poate
  construi pe gazdă fără să ruleze pașii (o face T542 / T544 pentru 12 și 16 straturi). Atunci scenariul de 24 × 768 cu
  128 KiB ar fi spus `NU INCAPE (lipsesc 236.304 octeti)` și s-ar fi oprit în QEMU.

## 4. Cât trebuie (propunerea pentru OS)

- **Zona de comenzi 128 KiB → 1 MiB** (`gpu_i10::PUSH_BYTES = 0x100000`), cum propune și e25-revizie-motor (§4.1). Partea
  noastră, confirmată (CALCUL, T545): 24 × 768 3 × 8 rulează în cerc fără opriri și fără amânări, la orice tăietură; inelul
  GPFIFO al canalului de lucru are **0x400 = 1.024 de intrări** (`rmapi::work_channel::ENTRIES`, ce întreba revizia), în
  zbor cel mult 31; o parte are ~12,3 KB, mult sub plafonul unei intrări (2^21 cuvinte, `push::gpfifo_entry`); umbra
  scrierilor (`WriteShadow::MAX_LEN` = 4 MiB) nu e atinsă de zona de comenzi. 512 KiB ar ajunge (§2, ZC-5: minimul e
  360 KiB); 1 MiB lasă loc până la ~21.800 de lansări pe pas (de ex. 24 × 768 cu 16 micro-loturi ≈ 15.300) și costă 1 MiB de VRAM,
  socotit înaintea porții (marja la 24 × 768: 833 MiB).
- **Nu** ajută „mai puține loturi adunate” la 24 de straturi: 6 × 4 tot ~183 KB (revizia, §3).
- **Nou pentru placă:** nimic (aceleași programe, aceleași comenzi; doar o zonă mai mare, alocată la fel).
- **Predicția pentru proba-24 reluată** (aceeași listă `5d1531d6…`, cu zona de 1 MiB), scrisă acum, înaintea cifrei:
  **ZR-1** rândul „comenzile unui pas … 367376 octeti (7633 lansari: 30 parti pana la taietura + 1 dupa) din zona de
  comenzi de 1024 KiB” și fără oprirea P6-307 (95 %); **ZR-2** pașii pornesc: `pasi rulati` > 0 la ambele rânduri (85 %);
  **ZR-3** rândul „doua locuri”: `0 amanate` (80 %); **ZR-4** rândul de 16 × 768 6 × 4 (dacă e în listă) dă tot 124.080 o.
  (95 %). Trece doar cu ZR-1 și ZR-2 DA. Ce se întâmplă după pasul 1 (memoria procesorului la punct, R60-1) nu e
  judecat aici.

## 5. Cele trei lucruri „de citit” (nota 04:11)

1. **`ks: starea de performanta necitita: eroare hardware 0xffffffff`.** Citit în `gpu-jurnal-663.txt` r. 6324: înaintea
   citirii stării, biblioteca mută fereastra BAR0; registrul ferestrei (0x1700) **s-a citit 0xffffffff**, iar `set_base`
   a construit valoarea nouă peste această citire și **a scris-o** (0xfc013388 = biții 26–31 din citirea greșită + ținta
   VID_MEM + baza nouă), apoi a văzut că fereastra nu s-a mutat și a dat `HardwareFault`. Deci s-a scris o dată în 0x1700
   o valoare cu biți nedefiniți. **Reparat azi (ZC-7, SIMULARE):** o citire de 0xffffffff (sau eroare PRIV) a unui registru
   de control al ferestrei = defect, nimic scris, nota `LOST_READ_NOTE` în jurnal. Rândul din raport rămâne același
   (`eroare hardware 0xffffffff`), dar fără scriere. **De ce** citirea dă 0xffffffff doar după o rulare oprită înaintea
   primului pas (revizia: și la 4 dec, 16 dec, 24 dec): NECUNOSCUT; 100 ms mai târziu placa răspunde normal (0x110c00).
   Nu oprește nimic; de observat la următoarea oprire timpurie dacă apare iar, acum fără scrierea greșită.
2. **Cele 12 scrieri blocate și procesul 9 (−9):** cele 11 de la `i8e-golden` sunt aceleași ca în rapoartele vechi; a 12-a,
   la `i14-simbol`, cade în același pas cu fereastra de la punctul 1 — probabil chiar scrierea 0xfc013388 (PRESUPUS; nu am
   raportul agentului rând cu rând). Cu reparația, ea nu se mai cere. Procesul −9: obișnuit (revizia), nimic de partea plăcii.
3. **Un rând cu 0 pași raportat „TRECE”:** cod OS (raportul). Susținem propunerea reviziei: oprirea P6-307 = `NU A RULAT`,
   iar rândul cu 0 pași din N ceruți = `NU A RULAT`, nu `TRECE`.
