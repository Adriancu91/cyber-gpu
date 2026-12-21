# C-205 p. 2 — ce mărime de model Kronos încape pe placă și cât ține pasul (CALCUL, fără placă)

Sesiunea Cyber-GPU 478, 22 dec 2026, ~00:15–01:30 (ora României), în cloud, **FĂRĂ placă**. Comanda: C-205 (Adrian, 21 dec 22:36),
punctul 2: „antrenăm Kronos direct în OS … dacă ajută, creștem parametrii (Kronos propune mărimea, cu nota și timpul estimate)”.
Partea noastră: **ce mărimi încap în cei 8 GB ai plăcii și cât durează un pas**, ca propunerea lui Kronos să nu ceară o mărime care
nu încape. Nota (cât de bun iese modelul) o estimează Kronos, nu noi. Testul cu toate socotelile: **T494**
(`crates/nvidia-ga104/tests/calc_c205_marime.rs`, 7 / 7 PASS). Nimic de aici n-a rulat pe placă.

**Etichete:** MĂSURAT = cifră de pe placă (din hub); CALCUL = funcția noastră `Plan::bytes`, aceeași pe care o folosește OS-ul
(la #513 a dat arena plăcii la < 1 MiB, la lot 6 și la lot 2); DEDUS = cifra plăcii întinsă la altă mărime după ce e făcută fiecare zonă.
Marjele sub ~300 MiB sunt la limita preciziei (±10 %, DEDUS): acolo doar proba spune.

## 1. Pe scurt

- **Cu codul de azi** (forma lui Kronos: lot 6 × adunare 4 = 24 de ferestre de 512, m și v pe placă): **doar mărimea de azi
  (12 straturi, E 768, 98 M) încape** — rămân ~670 MiB peste rezervă (placa a arătat ~650 la 1.4). **16 straturi (126 M) nu
  mai încape**: lipsesc ~1,1 GiB. Nicio altă împărțire a celor 24 de ferestre (3 × 8, 2 × 12, 1 × 24) nu încape la 16 straturi.
- **Ce ar face loc** (fiecare = cod nou, cu „da”, probă separată):
  1. **zonele lanțului folosite pe rând** în loc de 3 copii (varianta a doua din 1.4 §4; cod nou în OS, aceiași biți așteptați):
     16 straturi încape la 6 × 4 cu ~300 MiB (la limită), pasul ~354 ms;
  2. **plus 3 × 8 în loc de 6 × 4** (OS-ul știe azi N = 2 și 4; N = 8 e nou): 20 de straturi (155 M) încape cu ~1,4 GiB, pasul ~501 ms;
     chiar și 24 de straturi (183 M, forma lui #651) cu ~340 MiB (la limită), pasul ~594 ms;
  3. **m și v în RAM** (`adam_ram`, C-157: în cod, niciodată într-o rulare lungă): 16 straturi la 3 × 8 încape cu ~800 MiB, dar
     pasul ~574 ms, fiindcă m și v urcă și coboară la fiecare pas (~165 ms în plus, DEDUS). Mai scump decât varianta 1.
- **Lățimea mai mare (E 1024)** costă mai mult decât straturile în plus pentru același număr de greutăți și înseamnă forme noi pentru
  programele lanțului (de verificat întâi în SIMULARE). **Mai multe straturi la E 768** păstrează toate programele de azi
  (doar mai multe lansări ale acelorași programe): pentru placă, drumul cel mai sigur.

## 2. Tabelul (forma de azi: m și v pe placă, 3 copii ale zonelor lanțului)

Liber înaintea arenei: 7 474 MiB (MĂSURAT); rezerva: 256 MiB (DECIZII 25 nov). Marja = ce rămâne peste rezervă.
Pasul = cel al nopții 7 (273,3 ms, MĂSURAT) întins cu aritmetica unui pas (DEDUS, ±15 %). Simbolurile pe oră: 24 × 512 pe pas.

| Straturi | E | Greutăți | Arena (MiB) | Marja 6 × 4 | Marja 3 × 8 | Pasul 6 × 4 | Simboluri pe oră |
|---|---|---|---|---|---|---|---|
| **12** | **768** | **98,0 M** | **4 689** (MĂSURAT 4 689) | **+671** | +1 450 | **273 ms** (MĂSURAT) | **162 M** |
| 16 | 768 | 126,4 M | 5 985 | −1 091 | −152 | ~354 ms | ~125 M |
| 20 | 768 | 154,7 M | 7 282 | −2 852 | −1 754 | ~434 ms | ~102 M |
| 24 | 768 | 183,1 M | 8 579 | −4 614 | −3 356 | ~514 ms | ~86 M |
| 12 | 1 024 | 168,5 M | 6 699 | −2 047 | −1 072 | ~461 ms | ~96 M |
| 16 | 1 024 | 218,8 M | 8 620 | −4 660 | −3 472 | ~600 ms | ~74 M |

Cu **zonele lanțului pe rând** (fără cele n − 1 copii; cod nou):

| Straturi | E | Marja 6 × 4 | Marja 3 × 8 | Pasul 3 × 8 |
|---|---|---|---|---|
| 12 | 768 | +1 788 | +3 466 | ~315 ms |
| 16 | 768 | **+303** (la limită) | +2 425 | ~408 ms |
| 20 | 768 | −1 182 | **+1 383** | ~501 ms |
| 24 | 768 | −2 667 | **+341** (la limită) | ~594 ms |
| 12 | 1 024 | −653 | +1 504 | ~532 ms |
| 16 | 1 024 | −2 897 | −149 | ~693 ms |

Tabelul întreg (și 2 × 12, 1 × 24, m și v în RAM): `cargo test --release -p nvidia-ga104 --test calc_c205_marime -- --nocapture`.

## 3. Din ce e făcută socoteala

- **Arena** (greutăți, gradient, m, v, activările fiecărui strat, probabilitățile atenției): `Plan::new_tiles3(arch, lot, 512, …).bytes()`.
  Verificată pe două cifre MĂSURATE: 4 689 MiB la lot 6, 2 560 MiB la lot 2 (#513).
- **Zonele de după arenă** (MĂSURATE la #513, T439): copiile int8 ale greutăților (cresc cu greutățile straturilor), copia f16 a
  capului (crește cu E), dY-ul capului (16 MiB pe secvență, nu crește cu straturile), `-wqa`, `-cst`, `-pmax` (cresc cu straturi × E).
- **Adunarea loturilor:** `acc` = 4 B pe greutate (373 MiB la #513, MĂSURAT) + n − 1 copii ale zonelor lanțului (372,5 MiB la lot 6,
  260 MiB la lot 2, MĂSURAT; partea dY-ului capului rămâne, restul crește cu straturi × E — DEDUS). La #513, suma părților dă liberul
  MĂSURAT înaintea copiilor (2 024 MiB) la 1,5 %.
- **Pasul:** partea optimizatorului (7,3 ms la #513, MĂSURAT) crește cu greutățile; restul cu aritmetica pe simbol (6 pe greutate +
  atenția); la alt lot, costul unui lanț după dreapta MĂSURATĂ din T444 (11,2 ms + 9,9 ms pe secvență). m și v în RAM: 2 × 8 B pe greutate
  la 12,2 GB/s (urcarea MĂSURATĂ a greutăților, 21 dec), neacoperite de calcul.

## 4. Ce NU spune

- Nu spune nota: un model mai mare vede **mai puține simboluri în același timp** (16 straturi: ~125 M pe oră față de 162 M), deci
  într-o noapte de 7 h ar învăța din ~23 % mai puțin text. Dacă asta merită, o hotărăște Kronos cu examenul lui, scris dinainte.
- Nu spune nimic despre faza pe bucăți (1.9): arena ei e mai mică (2 493 MiB la lot 6 × 128, MĂSURAT), deci nu ea e limita.
- Nu e o predicție pentru o probă: nicio probă nu e cerută. Dacă Adrian alege o mărime nouă, scriem atunci predicția și regula,
  înaintea primei cifre (ca la 1.4).

## 5. Ce e nou pentru placă

Nimic: niciun program, niciun registru, nicio comandă. Doar socoteli pe gazdă (T494).
