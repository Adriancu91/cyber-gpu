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

## 2. Rezultatul T555 (CALCUL, 3 / 3 DA) — `crates/nvidia-ga104/tests/calc_c216_p683_formula.rs`

| # | Ieșit | |
|---|---|---|
| T555-1 | formula reviziei = biblioteca pentru toate d = 1…3.072: **3.072 / 3.072 la octet** (tranzitul și capătul pierderilor), nicio diferență | **DA** |
| T555-2 | `tranzit.py` pe raportul 0554: F-1 48 / 48, F-2 74.240 B, F-3 3.009 / 1.473, F-4 1.536, F-5 media 2.802,3 (2.801,3 ± 6,3) — exact ca în P683-RAPORT §2 | **DA** |
| T555-3 | pragurile din bibliotecă: tranzit > 73.728 de la 3.009, > 61.440 de la 1.473; pierderile > 61.440 de la 1.536 | **DA** |

**Confirmarea reviziei (regula: T555-1 și T555-2 DA): primită.** Formula lor, scrisă din citirea codului, e aceeași cu biblioteca
pe tot domeniul formei 6 × 512, nu doar pe cele 48 de puncte măsurate. Nimic nou de făcut în bibliotecă sau în OS; P6-680 rămâne
cum e. Pe bucăți formula nu a fost refăcută de ei (R72-2); acolo rămâne T553 al nostru (1.600 / 1.601, spațiul nou 53.248 B) și
citirea N-3b în primele minute ale nopții de 5 ian. R72-1 (N-1 doar informativ la noapte) — de acord.
