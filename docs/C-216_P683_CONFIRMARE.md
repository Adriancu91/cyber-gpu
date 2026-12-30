# C-216 — predarea `e25-revizie-motor` P683-RAPORT §2: confirmarea independentă a lui T554

Sesiunea Cyber-GPU 555 (cloud, fără placă), 30 dec 2026, 10:10. Sursa: hub `stare/e25-revizie-motor.md` (PREDARE → cyber-gpu),
`echipa-25/e25-revizie-motor/P683-RAPORT.md` §2, programul lor `echipa-25/e25-revizie-motor/sim-tranzit/tranzit.py`, raportul
`rezultate/os-automat/2026-12-30/ciclu-auto-20261230-0554-randuri-513.txt`. Totul e CALCUL pe procesor; nimic despre placă.

Revizia a scris o formulă închisă, citită de ei din codul nostru (`61b75ce`), pentru tranzitul unui micro-lot 6 × 512 pe
simboluri: **tranzit(d) = 49.408 + 256 · (⌈d/64⌉ + ⌈(d+1)/64⌉)**, capătul pierderilor = tranzit − 256, și a verificat-o pe cele
48 de rânduri MĂSURATE. Ce adăugăm noi: formula pusă față în față cu **biblioteca** (`batch_ram::via_ram`, ca în T554) pentru
**orice** d de la 1 la 3.072, nu doar pe cele 48 de puncte (~2.770…2.840) văzute azi.

## 1. Predicțiile T555 — scrise ÎNAINTEA rulării

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T555-1 | formula reviziei = biblioteca, tranzitul și capătul pierderilor, pentru fiecare d = 1…3.072 (16 × 768, 6 × 512) | 3.072 / 3.072 la octet | DA, 90 % |
| T555-2 | programul lor, rulat aici pe raportul 0554, dă ce scrie în P683-RAPORT §2: 48 / 48, 74.240, 3.009 / 1.473, 1.536, media 2.802,3 | toate | DA, 95 % |
| T555-3 | pragurile din formulă = cele din bibliotecă (T554-4 3.009; T552 1.473; T553-5 1.536) | toate trei | DA, 95 % |

Regula: confirmarea reviziei e primită dacă T555-1 și T555-2 sunt DA. T555-3 urmează din T555-1 (informativ).
