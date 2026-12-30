# C-216 — regula probei candidatului `7cfb89d` (`cand-908g`) și răspunsul la predarea `e25-revizie-motor` R73-2…4

Sesiunea Cyber-GPU 557, 30 dec 2026, 16:08– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 30 dec 15:28
(„CYBER-UNIVERSE: candidatul de noapte = 7cfb89d; cere proba lui pe placă înainte de noaptea 1 (rândul martor I16, 200 de pași: sumele
b1e75b68... / e212f0c1... neschimbate) … CYBER-GPU: regula pentru proba candidatului”). Plus predarea `e25-revizie-motor` sesiunea 73
(`echipa-25/e25-revizie-motor/P20-SI-7cfb89d.md` §2: R73-2, R73-3, R73-4).

**Etichete:** MĂSURAT / SIMULARE / CALCUL / DEDUS. Regula de la §1 e scrisă **înaintea** oricărei cifre de pe placă pentru `7cfb89d`
(în hub, `rezultate/`, ultima probă e `2026-12-30-workstation-n680`, pe `b976dc1`); nu se schimbă după ce se văd cifrele.

## 1. Regula probei candidatului `7cfb89d` (scrisă înainte)

**Ce e nou pentru placă: nimic.** `7cfb89d` față de `b976dc1` nu atinge `kernel/src/drivers/`, `kernel/src/shell/` și nici biblioteca
(tot `29fecfc`) — citit de `e25-revizie-motor` (R73-1, „sigur”). Singura schimbare care atinge drumul rândului e B-007 (`mem/frame.rs`:
cadrul 0 al memoriei procesorului nu mai e dat nimănui, 4 KiB mai puțin), adică RAM-ul procesorului, nu memoria plăcii. Deci proba e
**o repetare a martorului**: aceleași programe, aceiași biți.

**Lista:** aceeași ca proba P6-680, neschimbată: `integrare/cyber-universe/C-216/LISTA-NOAPTE-P6-680.txt` (308 o.,
`f806fce2900269087fec13e5c64ca6d91747697622daac9cce970c6e9c4dc4b4`) — `ceas 30`, `ore-max 1`, `antrenare punct-513`, rândul martor I16
(16 × 768, 6 × 4, `--mareste-16`, 200 de pași, `--rata-pe-pas`), `antrenare punct-513`. Fără `--punct-513`: nimic scris.

**Martorul (MĂSURAT):** `b976dc1` (`cand-908f`), 30 dec 05:42–05:54 (`rezultate/2026-12-30-workstation-n680/`) și `cand-908d` din 29 dec.

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| C7-0 | versiunea | rândul `banc antrenare: sistem OS commit 7cfb89d…` (proba a rulat pe candidat, nu pe altă versiune de pe stick) | DA, 95 % |
| C7-1 | la bit | `rata pe pas (RP-1): 200 pasi, pierderile si normele SHA-256 b1e75b686157278d; cu greutatile de la capat SHA-256 e212f0c14e9f9797` | DA, 95 % |
| C7-2 | mersul | 200 / 200 pași; niciun `MMU_FAULT_QUEUED` / `RC_TRIGGERED` / „placa nu a terminat”; `spatiul fiecaruia 77824 B … verificarea pe pas: DA`; `0 amanari` în zona de comenzi (124.080 o., 2.577 lansări) | DA, 95 % |
| C7-3 | memoria plăcii | `liber dupa arena 1280 MiB` ± 2 MiB (B-007 e în RAM-ul procesorului, nu pe placă) | DA, 90 % |
| C7-4 | discul | `punct.ck` = pasul 117.064, aceeași sumă SHA-256 (`20a67755…1c8c`) la ambele capete; `punct-proba.ck` (pasul 4.000) neatins | DA, 95 % |
| C7-5 | lista | lista se încheie fără `NU A RULAT` / `REFUZAT` și fără căderea vreunui program pornit din listă | DA, 90 % |
| C7-6 (inf.) | pasul | pasul întreg median 348 ± 3,5 ms (± 1 %; martorii: 347,9 / 348,1) | informativ, 85 % |
| C7-7 (inf.) | tranzitul pe procesor | pașii 1–12: niciun micro-lot peste 73.728 B (loturi sintetice MT19937 0x164; pragul 3.009 distincte, T554-4); distincte între ~2.750 și ~2.860 | informativ, 95 % |

**TRECE** (`7cfb89d` e pentru placă același candidat ca `b976dc1`, bun de noaptea 1) dacă **C7-0, C7-1, C7-2, C7-3, C7-4, C7-5** sunt DA.

Ce **nu** intră în judecată (scris acum, ca să nu fie citit greșit după): rândul final al rândului I16 `NU TRECE (vezi randurile de mai
sus)` și `DP-1 NEDECIS` apar și la martor (`b976dc1`, raportul 0554): vin din regula veche a probei DP (cere rândul (r)) și din judecata
pornirii `--start-pachet` (model deja antrenat), nu din această probă. Aceeași linie la `7cfb89d` = neutru.

Dacă **C7-1 e NU** (altă sumă, cu drumul plăcii neschimbat): candidatul **nu** merge în noaptea 1 până nu se lămurește; noaptea rămâne
pe `b976dc1` (dovedit). La sume nu există toleranță (regula 27 privește pragurile pe pierderi, nu sumele). C7-3 în afara benzii cu restul
DA = NEDECIS pe memorie (se explică), nu NU pe biți. Pasul (C7-6) nu oprește nimic.

N-3b (`spatiul fiecaruia 53248 B` pe bucăți) și N-1 pe datele reale nu se pot citi din această probă (fără `--faza-bucati`, loturi
sintetice): rămân pentru primele minute ale nopții 1, ca la 554.

## 2. Predarea `e25-revizie-motor` R73-2…4 (proba 20 × 768): ce luăm

- **R73-2 — de acord, greșeala noastră.** Lista noastră propusă (`LISTA-PROPUSA-20x768.txt`, `ec554a6c…`) avea `--adunare-fara-acc` la
  mijlocul rândului; OS-ul îl primește **doar ca ultimul cuvânt** → ambele rânduri ar fi fost REFUZATE înainte de primul pas (nimic trimis,
  dar proba pierdută). Lista nouă: `integration/cyber-universe/LISTA-PROPUSA-20x768-v2.txt` = lista reviziei (`29342b8c…76517`), aceleași
  cuvinte, `--adunare-fara-acc` la capăt. Lista veche rămâne în repo și în hub ca istorie, marcată „înlocuită”.
- **R73-3 — de acord** (citit în biblioteca noastră: `model_mare::grow_map`, `Placement::Spread` cere ca numărul de straturi vechi să se
  împartă la cele noi). Regula noastră 556 scria „16 → 20”, dar pachetul de pe disc are **12** straturi (`--mareste-16` = 12 → 16 pe placă).
  Greșeala noastră: n-am verificat de unde pleacă mărirea. Testul T557 de mai jos o arată și verifică cele două căi care merg.
- **R73-4 — de acord** cu cele 5 locuri din OS; e lista reviziei pentru commit-ul `--mareste-20`, nu a noastră de schimbat.

### Predicțiile T557 (CALCUL / SIMULARE pe procesor; scrise înaintea codului; `crates/nvidia-ga104/tests/calc_c216_candidat_mareste20.rs`)

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T557-1 | 12 → 20 „printre” | `grow_map(12, 20, Spread)` = eroarea „marire: printre cere impartire exacta” (R73-3) | DA, 95 % |
| T557-2 | calea (a) 12 → 16 → 20 | ambele măriri „printre” merg; harta finală are cele 12 straturi vechi în ordine și 8 noi, câte **două noi alăturate** după vechile 2, 5, 8, 11 (pozițiile 3–4, 8–9, 13–14, 18–19) | DA, 90 % |
| T557-3 | aceeași funcție, calea (a) | pe un model mic de 12 straturi cu greutăți la întâmplare, ieșirile (logits, oracolul f32 al procesorului) modelului mărit de două ori = ale celui vechi, la bit | DA, 90 % |
| T557-4 | calea (b) `Top` 12 → 20 | merge (8 noi deasupra, copii ale stratului 11) și dă aceleași ieșiri la bit | DA, 90 % |
| T557-5 | forma Kronos | 12 → 16 → 20 × 768: 154.735.104 greutăți (= 126.383.616 + 4 × 7.087.872), forma lui `arch(20)`; m și v (Zeros) zero pe toate cele 8 noi | DA, 95 % |
| T557-6 | candidatul (C7-2) | biblioteca dă tot `staging_len_max` = 74.240 B → spațiul 77.824 B la 16 × 768, 6 × 512 (ce așteaptă C7-2) | DA, 95 % |

Regula: R73-3 confirmat și calea (a) bună pentru probă dacă T557-1, T557-2, T557-3 sunt DA; T557-4…6 informative.
