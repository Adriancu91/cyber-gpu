# C-216 — regula probei de 200 de pași pe pachetul nou al lui Kronos (candidatul nopții 1, `c00fdea` / `cand-908i`)

Sesiunea Cyber-GPU 559, 30 dec 2026, 22:10– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 30 dec 20:31
(3) („CANDIDATUL NOPȚII 1 devine c00fdea (cand-908i) … Proba lui = proba de 200 de pași pe pachetul nou al lui Kronos, cu
`antrenare verifica-pachet --forma 16x768` primul în listă”) și lista OS-ului
`integrare/cyber-universe/C-216/LISTA-PROBA-200-PACHET-NOU.md` („Cifrele rândului plăcii … și regula de judecată le scrie Cyber-GPU
înainte de probă (ca C7)”).

**Etichete:** MĂSURAT / CALCUL / DEDUS. Regula de la §2 e scrisă **înaintea** oricărei cifre de pe placă pentru această probă (pachetul
nu există încă: Kronos e la S261 → S259 → S260); nu se schimbă după ce se văd cifrele.

## 1. Ce e nou pentru placă

- **Niciun program, niciun registru, nicio comandă nouă.** `git diff b976dc1 c00fdea -- kernel/src/drivers Cargo.toml kernel/Cargo.toml`
  = gol (citit de noi); la fel pentru `08988c7` (`cand-908j`, P6-705). `kernel/src/shell/` se schimbă doar în logica listei, pe procesor
  (P6-703: rândul `verifica-pachet` și oprirea rândurilor care citesc pachetul; P6-701: reluarea; RO71-3: o linie de atenție la
  `antrenare punct-513`). B-007 (`mem/frame.rs`, cadrul 0) era deja în `7cfb89d`.
- **Nou e drumul de pornire al modelului:** rândul plăcii e martorul I16 **fără `--mareste-16`**. Pachetul nou are deja 16 straturi, deci
  OS-ul ia forma din rețetă (P6-605, `forma din reteta pachetului (L2 …)`, poarta „L5”) în loc să mărească 12 → 16 pe procesor. Placa
  primește **aceeași formă** ca la martor (16 × 768, 126.383.616 greutăți), cu alte greutăți de start și altă rată (`--rata-kronos` din
  rețeta nouă). Drumul „formă de 16 din rețetă” nu a rulat niciodată pe placă (în `rezultate/` apare doar L2 cu 12 straturi).
- Testul T559 (CALCUL, §4): forma mărită = forma din rețetă, deci biblioteca dă aceeași poartă (5.985 → 5.253 MiB, total 6.182, marja
  1.035 la 7.474 liberi) și același tranzit (74.240 B → 77.824 B) ca rândurile MĂSURATE ale martorului (ciclul 1744, `7cfb89d`).

**Lista:** `integrare/cyber-universe/C-216/LISTA-PROBA-200-PACHET-NOU.txt` (`40351365cb34c6f54859960a207b668debcf4f9ac6b53d52974a6a20c92e893b`):
`ceas 30` · `ore-max 1` · `antrenare verifica-pachet --forma 16x768` · `antrenare punct-513` · rândul plăcii (I16 fără `--mareste-16`,
200 de pași, loturi sintetice, fără `--punct-513`) · `antrenare punct-513`. Dacă Kronos pune `antrenare copiaza-pachet <nume>` înainte,
suma listei se schimbă; regula de mai jos rămâne aceeași.

**Martorul (MĂSURAT):** proba lui `7cfb89d` (`cand-908g`, ciclul `rezultate/os-automat/2026-12-30/ciclu-auto-20261230-1744.txt`, verdictul 558).

## 2. Regula (scrisă înainte)

**Condiția de pornire PN-P (a OS-ului și a lui Kronos, nu a plăcii):** `antrenare verifica-pachet: /disk/antrenare/pachet: BUN: pachetul
se poate folosi pentru noapte`. Fără `BUN`, rândul plăcii scrie `NU A RULAT: pachetul noptii REFUZAT …; nimic trimis` (P6-703) → proba
e **NEDECISĂ** pentru placă (nu NU): nimic n-a ajuns la placă; se repetă cu pachetul bun.

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| PN-0 | versiunea | rândul `banc antrenare: sistem OS commit …` = `c00fdea…` sau un candidat mai nou cu P6-703 și fără nimic în `kernel/src/drivers` față de `b976dc1` (de ex. `08988c7`) | DA, 95 % |
| PN-1 | forma din rețetă | rândul `forma din reteta pachetului (L2, P6-605): 16 straturi x E 768, 12 capete, context 512`; **niciun** rând `marit (--mareste-16 …)`; modelul `vocabular 16384, … 16 straturi (126383616 greutati), lot 6 x 512` | DA, 90 % |
| PN-2 | poarta | `forma din reteta (L5, P6-605): poarta cu economiile (P6-632): arena model_mare::budget 5985 MiB - R-3 228,0 MiB - R-8 504,0 MiB = 5253 MiB` și `poarta (model_mare::preflight): … = 6182 MiB …, liber MASURAT L MiB … -> INCAPE (marja L − 6.439 MiB)`; la L = 7.474: marja 1.035 | DA, 90 % |
| PN-3 | mersul | 200 / 200 pași, `toate pierderile si normele numere: DA`; niciun `MMU_FAULT_QUEUED` / `RC_TRIGGERED` / „placa nu a terminat”; `spatiul fiecaruia 77824 B … verificarea pe pas: DA`; zona de comenzi `124080 octeti (2577 lansari in 12 parti)`, `200 / 200 pasi`, `0 amanari` | DA, 90 % |
| PN-4 | memoria plăcii | `arena aleasa 5737 MiB (lot 6 x 512) + zona lansarilor 3924 KiB`; `liber dupa arena 1280 MiB` ± 2 MiB | DA, 90 % |
| PN-5 | discul | `antrenare punct-513` la ambele capete: pasul 117.064, aceeași sumă SHA-256 (`20a67755…1c8c`); `punct-proba.ck` neatins (proba nu are `--punct-513`) | DA, 95 % |
| PN-6 | lista | lista se încheie fără `NU A RULAT` / `REFUZAT` și fără căderea vreunui program pornit din listă | DA, 90 % |
| PN-7 (inf.) | pasul și tranzitul | pasul întreg median 348 ± 3,5 ms (aceeași formă, aceleași programe); pașii 1–12: tranzitul **identic la octet** cu ciclul 1744 (loturile sintetice MT19937 0x164 nu depind de pachet), cel mai mare 72.448 B ≤ 73.728 | informativ, 85 % |
| PN-8 (inf.) | sumele și pierderea | sumele RP-1 **diferite** de martor (`b1e75b68…` / `e212f0c1…`): alt start, altă rată (99 %); dacă rândul de pornire spune `pornire de la zero, in 2 % de ln V: DA`, pierderea pasului 1 în ln 16.384 ± 2 % = 9,51…9,90 (80 %) | informativ |

**TRECE** (drumul „16 din rețetă” e bun pe placă, candidatul `c00fdea` bun de noaptea 1 pe pachetul nou) dacă, cu PN-P `BUN`,
**PN-0, PN-1, PN-2, PN-3, PN-4, PN-5, PN-6** sunt DA.

Ce **nu** intră în judecată (scris acum): rândul `DP-1 NEDECIS` (proba DP privește mărirea; fără `--mareste-16` poate lipsi sau rămâne
NEDECIS) și rândul final `NU TRECE (vezi randurile de mai sus)` al rândului plăcii, dacă vine doar din judecata pornirii `--start-pachet`
(`pasul 1 judecat prin pierderea la pornire`) — la martor venea de acolo. Ambele = neutre.

Dacă **PN-2 e NU** (`NU INCAPE` / `LA LIMITA` cu liberul obișnuit) sau **PN-3 e NU** cu PN-1 DA: drumul „16 din rețetă” nu e bun pe placă
deocamdată → noaptea 1 nu pornește pe pachetul nou; rămâne pachetul de 12 cu `--mareste-16` (dovedit, `LISTA-NOPTII.md` §8 din OS), până
lămurim. PN-4 în afara benzii cu restul DA = NEDECIS pe memorie (se explică), nu NU. Pasul (PN-7) nu oprește nimic. Sumele (PN-8) nu au
martor încă: cele ieșite aici devin martorul pachetului nou pentru o repetare.

N-3b (`spatiul fiecaruia 53248 B` pe bucăți) și N-1 / N-1b pe datele reale nu se citesc nici din această probă (fără `--faza-bucati`,
loturi sintetice): rămân pentru primele minute ale nopții 1, acum pe `c00fdea`.

## 3. Ce se schimbă în predările noastre

- Predarea P6-680 (N-1, N-1b, N-3b): neschimbată, se citește în noaptea 1 pe **`c00fdea`** (sau pe candidatul ales de centru), nu pe `7cfb89d`.
- Regula C7 (`7cfb89d`): închisă (TRECE, 558). Pentru placă `c00fdea` = `7cfb89d` (nimic în `drivers/`).

## 4. Testul T559 (CALCUL pe procesor, 3 / 3 DA)

`crates/nvidia-ga104/tests/calc_c216_proba_pachet_nou.rs`:

| # | Ieșit | |
|---|---|---|
| T559-1 | `Arch { layers: 16, ..arch(12) }` == `arch(16)`; 126.383.616 greutăți (= rândul MĂSURAT `98032128 -> 126383616`) | **DA** |
| T559-2 | `model_mare::budget(arch(16), 6, 4, zone comune)`: arena 5.985 MiB; minus R-3 228 și R-8 504 = 5.253; total 6.182 (OS-ul îl tipărește rotunjit în jos); marja 1.035 la 7.474 → `Fits` | **DA** |
| T559-3 | `staging_len_max` = 74.240 B → spațiul 77.824 B | **DA** |

Pe placă: NOT TESTED (proba e chiar cifra; o pornește centrul când pachetul există și stația e liberă).

## 5. Primirea predicției e25-revizie-motor (`PREDICTIE-PN-08988c7.md`, sesiunea 560, 31 dec 2026, 00:20–)

Sesiunea Cyber-GPU 560, în cloud, FĂRĂ placă; **tot înaintea oricărei cifre a probei** (pachetul lui Kronos nu există încă; în `rezultate/`
nu e niciun ciclu cu el). **Regula de la §2 nu se schimbă** (praguri, benzi, ce intră în judecată): aici doar **unde se citește** fiecare
punct pe `08988c7` (`cand-908j`), citit de noi în `kernel/src/drivers/gpu_i14.rs` și `kernel/src/shell/antrenare_mini.rs` din OS (doar citire).

| PN | Rândul din care se citește pe `08988c7` (DEDUS din cod) | Față de e25 |
|---|---|---|
| PN-1 | `forma din reteta pachetului (L2, P6-605): 16 straturi x E 768, 12 capete, context 512 (modelul marit de Kronos in Windows)` — capătul vine din `antrenare_mini.rs` (straturi ≠ 12 și ≠ 20 / 24); regula citește începutul rândului, capătul nu schimbă nimic | = Q-2 |
| PN-2 | `forma din reteta (L5, P6-605): poarta cu economiile (P6-632): …` și `forma din reteta (L5, P6-605): poarta (model_mare::preflight): …` (`gpu_i14.rs`: cuvântul e `marit` doar cu `--mareste-*`; poarta rulează pentru placă cu `--start-pachet` și straturi ≠ 12) | = Q-4 |
| PN-4 | `arena aleasa … MiB (lot 6 x 512) + zona lansarilor … KiB`; `liber dupa arena … MiB` din rândul `rata pe pas (RP-1)` (tipărit fără proba DP; la martor același 1.280 apare și în RP-1, în R-3 și în `p-impaturit`) | = Q-6 |
| PN-5 | `antrenare punct-513` la capete; în plus (e25 Q-5, Q-7, nu intră în judecată): rândul pașilor `(fara --punct-513: niciun punct de control)` | = Q-5, Q-7 |
| PN-8 (inf.) | pierderea pasului 1 din rândul `pierderea pasului 1 … (biti 0x…; referinta probei DP, P6-601)` (tipărit pe un drum lung cu `--start-pachet` fără mărire), nu din `proba DP` — acela lipsește (= Q-3), cum lasă deja §2 („poate lipsi … neutru”) | = Q-3, Q-8 |

**Nicio contrazicere** între Q-1…Q-10 și PN-P…PN-8. Două diferențe de bandă, fără efect asupra judecății: e25 dă pasul în ±1 % (Q-9,
344,5…351,5 ms), noi 348 ± 3,5 ms (PN-7, informativ); e25 nu se pronunță pe sumele RP-1 față de martor decât „diferă” (Q-8 = PN-8).
La refuzul pachetului (Q-1 REFUZ): rândul `NU A RULAT: pachetul noptii REFUZAT …` = PN-P neîndeplinit → proba **NEDECISĂ** (§2), cum spune și e25.
