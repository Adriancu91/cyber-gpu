# C-215 (C), STUDIUL „MAI MARE” — socoteala Cyber-GPU (8 / 24 / 48 GB, lucrurile puse deoparte)

Sesiunea Cyber-GPU 536, 28 dec 2026, 16:09– (ora României), în cloud, **FĂRĂ placă**. Ordinul: C-215 (C) din `COMENZI.md`
(Adrian, 28 dec 15:22). **Doar hârtie:** nimic de aici nu intră în noaptea de 5 ianuarie, nimic nu se leagă în cod, nimic nu
merge pe placă. De pus față în față cu `echipa-25/e25-revizie-motor/MAI-MARE.md` (sesiunea 57, predarea către noi).

**Etichete:** MĂSURAT = cifră din raportul plăcii; CALCUL = socoteală pe gazdă cu biblioteca noastră (sigură pentru codul nostru);
DEDUS = estimare / judecată; NECUNOSCUT.

## 1. Predicțiile (scrise ÎNAINTEA testului T538; regula nu se schimbă după cifre)

Testul T538 (`crates/nvidia-ga104/tests/calc_c215_mai_mare.rs`) socotește poarta **pe drumul pe care îl cheamă OS-ul**
(`model_mare::budget` = arena fără economiile lanțului, apoi minus R-8 + R-3 pe simboluri, ca T536; pe bucăți arena planului pe
bucăți după R-3, ca R45-1), nu după formula rescrisă de revizie. Liberul: 7.474 MiB (MĂSURAT), 23.856 și 48.430 MiB (DEDUS, ca revizia).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| MC-1 | aceleași cifre ca revizia | la toate formele E 768 cu 12 … 24 de straturi și loturile 6 × 4, 3 × 8, 12 × 2, ce ține placa pe fiecare fază diferă de `IESIRE.txt` al reviziei cu cel mult 5 MiB | DA, 90 % |
| MC-2 | Adam pe 16 biți (m, v bf16, parcat) | singur face 20 × 768 la 6 × 4 să încapă pe simboluri pe 8 GB (marja ≥ 0) | DA, 80 % |
| MC-3 | fără `acc` (V5) + Adam pe 16 biți | împreună fac 24 × 768 la 6 × 4 să încapă pe 8 GB | NU, 70 % |
| MC-4 | aceleași două, la 3 × 8 | fac să încapă pe 8 GB și 28 × 768, și 32 × 768 (ambele faze) | DA, 70 % |
| MC-5 | cel mai mare model E 1.024 (16 capete) la 6 × 4 pe 24 GB, fără economii noi | numărul cel mai mare de straturi care încape pe ambele faze e între 42 și 44 | DA, 70 % |

Rezultatul: §3 (scris după rulare).

## 2. Pe scurt (pentru rezumatul lui Adrian, în cuvinte simple)

- **Socoteala reviziei e bună.** Am refăcut-o pe drumul exact pe care îl folosește OS-ul la poartă: la toate cele 12 forme comparate
  diferența e de cel mult 2 MiB (CALCUL). Cifrele reviziei pentru 8 / 24 / 48 GB rămân cele de lucru.
- **Pe placa de azi, cel mai ieftin pas spre „mai mare” e „fără `acc`” (VITEZA nr. 5),** deja scris și predat OS-ului, oprit implicit,
  cu aceleași cifre la bit așteptate: eliberează 4 octeți pe greutate (590 MiB la 20 de straturi). Singur face 20 × 768 cu lotul de azi
  (6 × 4) să încapă la limită (+266 MiB) și 28 × 768 cu lotul 3 × 8 să încapă (+660). CALCUL; nemăsurat pe placă.
- **„Adam pe 16 biți” (parcat) eliberează tot 4 octeți pe greutate,** dar schimbă cifrele antrenării (program nou, „da” separat,
  învățarea NECUNOSCUTĂ). Împreună cu „fără `acc`”: 20 × 768 la 6 × 4 încape larg (+856), 32 × 768 la 3 × 8 încape (+704);
  24 × 768 la 6 × 4 tot nu încape (−287). CALCUL.
- **Pe 24 GB, fără nicio economie nouă, plafonul de memorie e ~43 de straturi la lățimea 1.024 (~560 M greutăți) sau ~67 la 768
  (~490 M); pe 48 GB ~91 × 1.024 (~1,16 miliarde) sau ~48 × 1.536.** Doar memorie (CALCUL): asemenea forme ar face doar câteva zeci
  de mii de pași pe noapte (DEDUS) și ar cere mult mai mult text — partea lui Kronos. Plafonul nu e o recomandare.

## 3. Rezultatul T538 (după rulare; cifrele întregi: ieșirea testului, `cargo test --release -p nvidia-ga104 --test calc_c215_mai_mare -- --nocapture`)

| # | Cifra | Verdict |
|---|---|---|
| MC-1 | cea mai mare diferență față de revizie: **2 MiB** (pe simboluri; poarta OS-ului numără arena fără economiile lanțului și scade R-8 + R-3, revizia le aplică pe plan; pe bucăți la MiB) | **DA** |
| MC-2 | 20 × 768, 6 × 4, Adam pe 16 biți: simboluri **+266**, bucăți +3.439 | **DA** (dar sub 512 = LA LIMITĂ: doar ca probă) |
| MC-3 | 24 × 768, 6 × 4, ambele: simboluri **−287** | **NU** (cum am prezis) |
| MC-4 | 3 × 8, ambele: 28 × 768 **+1.466** / +3.630; 32 × 768 **+704** / +3.155 | **DA** |
| MC-5 | E 1.024 (16 capete), 6 × 4, 24 GB: **43 de straturi** (marja +381 / +8.981; 44 nu mai încape) | **DA** |

Predicțiile: **5 / 5** (MC-3 prezis NU, ieșit NU). Pragurile nu s-au schimbat. Verificare de structură (în `assert`): m și v stau azi
în arenă pe f32 — planul cu starea în RAM e mai ușor cu **exact 8,0 octeți pe greutate** (964 MiB la 16 × 768); de aici cele 4 B / greutate
ale lui „Adam pe 16 biți”. `acc` = 4 B / greutate exact (`Accum::extra_bytes`).

**Pe 8 GB, marjele cu economiile parcate (simboluri / bucăți, MiB peste rezerva 256; CALCUL):**

| Forma, lotul | Azi | Fără `acc` (V5) | Adam pe 16 biți | Ambele |
|---|---|---|---|---|
| 20 × 768, 6 × 4 | −324 / +2.848 | +266 / +3.439 (la limită) | +266 / +3.439 (la limită) | **+856** / +4.029 |
| 24 × 768, 6 × 4 | −1.683 / +2.065 | −985 | −985 | −287 (nu) |
| 24 × 768, 3 × 8 | **+833** / +2.707 | +1.531 | +1.531 | +2.230 |
| 28 × 768, 3 × 8 | −147 / +2.016 | **+660** / +2.823 | +660 | +1.466 |
| 32 × 768, 3 × 8 | −1.126 / +1.326 | −211 | −211 | **+704** / +3.155 |

**Plafoanele (doar memoria, ambele faze, fără economii noi; CALCUL pe liber DEDUS):**

| Placa | Lățimea, lotul | Cele mai multe straturi | Greutăți | Marja simb. / buc. |
|---|---|---|---|---|
| 24 GB | 768, 6 × 4 | 67 | 488 M | +88 / +10.031 |
| 24 GB | 1.024, 6 × 4 | 43 | 559 M | +381 / +8.981 |
| 48 GB | 1.024, 6 × 4 | 91 | 1.164 M | +41 / +17.859 |
| 48 GB | 1.536, 6 × 4 | 48 | 1.386 M | +90 / +14.358 |
| 48 GB | 1.536, 3 × 8 | 60 | 1.726 M | +104 / +8.966 |

## 4. Ce adăugăm la socoteala reviziei (verificat de noi)

1. **Ordinea pe 8 GB, de la cel mai ieftin:** (a) 24 × 768 la 3 × 8 (+833) nu cere nimic nou în bibliotecă afară de lista formelor;
   (b) **V5 „fără `acc`”** e următorul pas, pentru că e deja scris, nu schimbă biții (R-V5a, predicție 85 %) și nu costă timp
   (R-V5c −3…−8 ms, informativ): deschide 20 × 768 la 6 × 4 (la limită) și 28 × 768 la 3 × 8; (c) R-4 (refacerea `act` / LN, socoteala
   reviziei) sau Adam pe 16 biți doar după (b). **M-1 (starea în RAM) nu mai e nevoie la 28 × 768** dacă V5 e legat: 0 ms în loc de
   +38 % (CALCUL memoria, DEDUS timpul).
2. **Lățimea 1.024 cu 16 capete păstrează capul de 64** (1.024 / 16 = 768 / 12): programele atenției rămân la mărimea lor; se schimbă doar
   formele înmulțirilor (K = 1.024, 4.096). Planurile se construiesc (CALCUL, T538), dar lanțul n-a rulat în SIMULARE la această lățime:
   NECUNOSCUT până la o rulare SIMULARE la bit față de calculul de referință (lucrul nostru, după hotărârea lui Kronos + „da”).
3. **Adresele ajung:** fereastra GPU-VA e de 16 TiB, iar memoria fizică pe care o poate adresa tabela de pagini 128 GiB (`mmu.rs`,
   `VA_SIZE`, `PA_LIMIT`, CALCUL din constante) — 24 și 48 GB încap. **NECUNOSCUT:** la plafoanele de pe 48 GB un singur tensor (m, v,
   gradientul) trece de 4 GiB (1,16 miliarde × 4 B); nu am verificat dacă toate programele socotesc adresa pe 64 de biți — de verificat
   în SIMULARE înaintea oricărei forme peste ~1 miliard de greutăți.
4. **Placa nouă cere întâi recunoașterea GA102** (534, `raspuns_C-210_placa_noua.md`): driverul e `nvidia-ga104`; prima probă ar fi doar
   citire. Nimic din tabelele de 24 / 48 GB nu e posibil fără ea.
5. **Biblioteca și OS-ul opresc azi formele mai mari curat** (cum a citit revizia, §7): `model_mare::check_shape` = E 768, 1 … 24 de straturi;
   `MAX_LAYERS_RAM` = 28. Lărgirea e o schimbare prin adăugare (o funcție nouă cu limita nouă), nu prin redenumire — după „da”.

## 5. Lucrurile puse deoparte la Cyber-GPU: de la ce mărime ar aduce câștig

| Lucrul (unde e scris) | De la ce mărime | De ce | Etichetă |
|---|---|---|---|
| **V5 fără `acc`** (`nota-OS_C-210_V5_fara_acc.md`, predat, oprit implicit) | **20 × 768 pe 8 GB** (aici e cheia); pe 24 GB nu e nevoie până la plafon | 4 B / greutate; biți neschimbați | CALCUL memoria; nemăsurat pe placă |
| **Adam pe 16 biți** (parcat) | **20 × 768 pe 8 GB** (împreună cu V5); pe 24 GB doar spre plafon | 4 B / greutate; schimbă cifrele antrenării → program nou, „da”, probă de învățare | CALCUL memoria; NECUNOSCUT învățarea |
| **Lotul 12 × 2** (T516) | doar pe 24 GB | mai puține lanțuri; pe 8 GB nu încape nici la 12 × 768 (−357) | CALCUL memoria |
| **C-180, capul înapoi cu sume f16** (închis: 192 de registre) | **nu aduce mai mult la mărime** | capul (16.384 × E) nu crește cu straturile și crește doar cu E, pe când straturile cresc cu E²: partea lui din pas scade | DEDUS |
| **`-wsf` / `-wsu`** (lansări mai puține la scările q8) și **`--proba-gol-lansari`** (~4,7–5 µs pe lansare) | **nu aduc mai mult la mărime** | lansările cresc cu straturile, dar lucrul pe lansare crește cu E²: costul fix contează mai puțin la E 1.024 | DEDUS |
| **A doua coadă de comenzi** | la orice mărime, doar dacă suprapune trimiterea părților pe faza pe bucăți | acolo frâna e procesorul (~76 %, MĂSURAT la A3), cum spune și revizia | DEDUS |
| **M-1, starea AdamW în RAM** | pe 8 GB doar peste ce deschid V5 + Adam pe 16 biți (nesocotit aici) | +38 % la pas | CALCUL memoria, DEDUS timpul |
| F7, P7, reglorul automat, scrierile pe GA106 | nu legate de mărime | F7 a picat pe stabilitate (LL-3), nu pe lipsă de loc; P7 1–3,5 %; GA106 = laptopul | — |

## 6. Nevăzut și ce n-am făcut

- Nicio cifră nouă nu e MĂSURATĂ. Marjele sub ~300 MiB le spune doar o probă; liberul pe 24 / 48 GB e DEDUS (ECC NECUNOSCUT).
- Pașii pe noapte și ms pe pas: ai reviziei (§3–§4 ale ei), nu i-am refăcut. Cât text trebuie: partea lui Kronos.
- Nimic legat în cod, nimic propus pentru 5 ianuarie, nicio cerere de probă. Testul T538 e doar socoteală pe gazdă.
