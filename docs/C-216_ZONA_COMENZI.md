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
