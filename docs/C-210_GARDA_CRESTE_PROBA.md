# C-210 — proba scurtă a urcării pazei (`--garda-creste 250`): predicția și regula, scrise ÎNAINTEA cifrei

Cyber-GPU, sesiunea 522 (26 dec 2026, ~22:20, cloud, fără placă). Temei: nota centrului C-210 din 26 dec 20:52 — „da”-ul lui
Adrian (DECIZII.md, 20:52): urcarea pazei la G = 250 ca opțiune oprită implicit, legată și probată întâi pe placă:
**(i)** fără depășire, la bit cu rândul fără opțiune; **(ii)** din copia punctului 88.000 (`deoparte/`), într-o formă care NU
scrie nimic: trece de 90.290, urcă la 16.384 în ~750 de pași, toate numere. Opțiunea e legată în OS: P6-633 `71eb14a`
[candidat] (`--garda-creste N`, N 100 … 2.000). Biblioteca `cyber-gpu` nu se schimbă (`ScaleGuard::new` primea deja G).

Nimic de aici nu e MĂSURAT pe placă. Ce urmează e predicția; regula nu se schimbă după ce se văd cifrele.

## 1. Rândul propus (o singură listă; ca proba pazei `cand-834i`, plus două cuvinte)
`ceas 30` · `ore-max 1` · `antrenare punct-513` · rândul nopții A2 + `--garda-scara --garda-creste 250 --nefinit-unde` ·
`antrenare punct-513`, pe candidatul lui `71eb14a` (sau un candidat mai nou al OS-ului care îl conține), din copia punctului 88.000.
Aceeași formă cu care s-a făcut proba pazei (un loc de lot, ~338 ms pe pas) → **(i) și (ii) ies din aceeași rulare**: pașii
88.001–90.539 au exact S-urile probei pazei (fără opțiune), deci se compară la bit cu ea; de la 90.540 S diferă (urcarea).
Un rând separat pentru (i) nu e necesar; dacă centrul îl vrea totuși: rândul R8P (6 × 4, 200 de pași, fără depășire) cu
`--garda-scara` față de `--garda-scara --garda-creste 250` → RP-1 aceiași biți (97 %).

## 2. Ce se așteaptă (din biblioteca neschimbată; CALCUL în T530, `crates/nvidia-ga104/tests/calc_c210_garda_creste.rs`)
- Pornirea: `REIAU … dupa pasul 88000`, rândul pazei `S acum 16384, plafon 16384, podea 1024 … (creste la 250)`.
- 90.290: NaN la 16.384 → 8.192 NaN → 4.096 NaN → 2.048 bun (aceleași greutăți ca la `cand-834i` → aceleași încercări).
- S → 4.096 după pasul 90.539, 8.192 după 90.789, 16.384 după 91.039 (cu G = 2.000 era 92.289 / 94.289 / 96.289).
- M (pași sub plafon) = 750 în loc de 6.000.
- La capătul pe care l-a atins `cand-834i` (97.297), dacă nu apare altă depășire: `pasi sariti 3 (la rand acum 0); 6258 pasi buni de la ultima schimbare (creste la 250)`.

## 3. Predicțiile pe placă și regula
| # | Ce | Unde se citește | Predicția |
|---|---|---|---|
| GC-1 (i) | 88.001–90.539 la bit cu proba pazei: `compara_pas_lung` față de `cand-834i` = **25 / 25** rânduri identice (88.100 … 90.500); la 90.290 aceleași 3 încercări (8.192 NaN, 4.096 NaN, 2.048 bun) și același loc (`straturi.1.atentie.in_proj_bias`) | raportul + `compara_pas_lung` | DA, 92 % |
| GC-2 (ii) | rândul pazei de la pornire are `(creste la 250)` și `S acum 16384`; S urcă după **exact 250** pași buni pe fiecare treaptă: 4.096 după 90.539, 8.192 după 90.789, 16.384 după 91.039 (dacă apare altă depășire: tot după exact k · 250 pași buni de la ea); cuvântul 1/(S·n) rescris și citit înapoi la fiecare schimbare, `aceeasi S: DA` | rândurile pazei + rândurile cuvântului | DA, 90 % |
| GC-3 (ii) | toate pierderile și normele numere până la capăt, niciun `Stop`; `puncte de control scrise in aceasta rulare: 0`; sha256 al punctului la început `e01eb2b4…` | raportul | DA, 95 % |
| GC-4 (informativ) | nicio depășire nouă după 90.290 până la capătul listei (unde G = 2.000 stătea sub plafon, 91.040–96.289, acum se merge la 16.384) | rândul pazei de la capăt: `pasi sariti 3` | DA, 80 % |
| GC-5 (informativ) | de la 90.600 rândurile **nu** mai sunt la bit cu `cand-834i` (alt S → altă rotunjire f16 a valorilor mici); pierderea medie pe rândurile 91.000 … 97.000 în ±0,02 de a probei pazei | `compara_pas_lung` + rândurile pe parcurs | DA, 85 % / 70 % |

**Regula:** proba **TRECE doar cu GC-1, GC-2 și GC-3 DA**. GC-4 și GC-5 sunt informative: o depășire nouă nu pică proba (paza e
făcută pentru ea); se notează pasul, S-ul și încercările, iar GC-2 se judecă și pe ea (urcare după exact k · 250).
Un GC-1 NU (alți biți înainte de 90.540) = opțiunea schimbă altceva decât pragul de urcare → nu se folosește la noapte până
la explicație. Un NEDECIS (rând lipsă, `ore-max` taie înaintea lui 91.039) nu e TRECE: GC-2 cere să se vadă toate cele trei urcări,
deci lista trebuie să ajungă cel puțin la pasul 91.040 (~3.040 de pași, ~17 min la 338 ms; `ore-max 1` ajunge la ~98.000).

## 4. Riscurile (ce poate merge prost și ce costă)
- O urcare prea devreme (vârful pasului 90.290 e de 4×–8× peste f16 la 16.384) costă doar încă o refacere (~0,3 s; w / m / v
  neatinse la încercările stricate — dovedit la `cand-834i`). Nu strică greutățile.
- Ce NU spune proba: costul la calitate al pașilor la S mic (nemăsurat); dacă G = 250 aduce mai multe depășiri pe o noapte
  întreagă (doar noaptea o spune; Kronos fixează G în pre-înregistrare, același pe toate brațele).

## 5. Testul T530 (CALCUL, doar funcții pe procesor; predicțiile W5–W8 scrise înainte, în același commit cu acest fișier)
- W5: pe șirul probei (88.001–97.297, depășirea la 90.290) G = 250 și G = 2.000 dau aceleași S pe fiecare pas până la 90.539
  inclusiv, prima deosebire e după 90.539 (4.096 față de 2.048) (99 %).
- W6: fără nicio depășire, G = 250 și G = 2.000 dau același S (16.384) pe fiecare din 30.000 de pași; rândurile diferă doar
  prin `(creste la N)` (99 %).
- W7: la 97.297 cu G = 250: `pasi sariti 3 (la rand acum 0); 6258 pasi buni de la ultima schimbare (creste la 250)` și
  schimbările `[(90539, 4096), (90789, 8192), (91039, 16384)]` (99 %).
- W8: reluarea punctului 88.000 (cheia `scara` 16.384 sau fără chei ale pazei) cu G = 250 e primită: S 16.384, 0 buni,
  0 sărite (99 %).
