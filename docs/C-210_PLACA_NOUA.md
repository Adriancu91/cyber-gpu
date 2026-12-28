# C-210 — răspuns la întrebarea lui Adrian (28 dec 10:37): ce placă după ~o lună de antrenamente

Sesiunea Cyber-GPU 534 (cloud, fără placă), 28 dec 2026. Doar răspuns scris, nimic schimbat în cod (nota centrului 10:38).
Etichete: **CITIT** = din codul nostru sau din documentele publice deja notate în `docs/PROVENANCE.md`; **CALCUL** = socoteală pe
gazdă; **DEDUS** = judecată, neprobată pe nicio placă. Nimic de aici nu e MĂSURAT: nicio placă GA102 n-a fost atinsă vreodată.

## Pe scurt

**Confirm ce i-a spus centrul, cu o îndreptare și o adăugire.**
- Da: **familia Ampere, cipul GA102** — RTX 3090 / 3090 Ti (24 GB), RTX A5000 (24 GB), RTX A6000 (48 GB) — e drumul cu cea mai
  puțină muncă spre **mai multă memorie**. Pornirea plăcii (FWSEC → GSP → canal) am scris-o după tinygrad, care a fost scris chiar
  pe GA102; registrele vin din antetele NVIDIA `ampere/ga102/`; firmware-ul de pe stick e deja cel din dosarul `nvidia/ga102/gsp/`
  (același pentru GA102 și GA104); programele noastre sunt SM86, iar GA102 e tot SM86. (CITIT)
- Adăugire: **RTX A4000 (16 GB) e chiar cipul nostru, GA104** — e deja în tabelul nostru de plăci (`ids.rs`, `0x24b0`). Munca în
  driver e aproape zero, dar câștigul e doar 8 → 16 GB, iar memoria e mai lentă decât la 3070 Ti (GDDR6 pe 256 de biți). (CITIT)
- Îndreptare: seriile 40 / 50 nu sunt doar „muncă mare” — pentru noi sunt **un driver nou** pe jumătate (vezi §4).

## 1. De la GA104 la GA102: ce se schimbă

| Partea | Ce se schimbă | Mărimea muncii |
|---|---|---|
| Recunoașterea plăcii | tabel nou de plăci GA102 (numerele PCI, de luat din `pci.ids`, ca la GA104), cipul `0x172` în `BOOT_42` (avem deja numele în `boot.rs`), o familie `Ga102` care la început **nu are voie să scrie** — exact ca GA106 de pe laptop azi | mică (CITIT) |
| Firmware-ul | **aceleași 4 fișiere** `nvidia/ga102/gsp/*-570.144.bin` deja pe stick, cu aceleași sume SHA-256; FWSEC se ia din VBIOS-ul fiecărei plăci, cum facem deja | nimic nou (DEDUS din linux-firmware: GA104 folosește fișierele GA102) |
| Registrele | aceleași antete `ga102` pe care le folosim deja (`nvidia-rm570`) | nimic nou (CITIT) |
| Așezarea în memorie (WPR2, heap-ul GSP) | se calculează deja după mărimea memoriei citită de pe placă (`fb_layout.rs`): heap-ul GSP 127 MiB la 8 GB → 129 MiB la 24 GB → 131 MiB la 48 GB | nimic nou în cod; trebuie probat (CALCUL) |
| Numărul de SM-uri | azi multe socoteli presupun **48 de SM-uri** (3070 Ti): grila programelor persistente (G = 768 = 16 × 48), modelul valurilor (`wave_model.rs`), unele limite. GA102 are mai multe: 3090 = 82, 3090 Ti / A6000 = 84, A5000 = 64. Cu mai multe SM-uri bariera rămâne sigură (încap și mai multe blocuri), dar placa ar fi folosită doar pe ~jumătate până citim numărul real (îl primim deja de la GSP, `SHADER_PIPE_SUB_COUNT`) și îl folosim peste tot | medie (CITIT + DEDUS) |
| Programele | aceiași biți SM86; de reglat doar mărimile grilei și ale bucăților (cache L2 6 MB în loc de 4 MB) | mică–medie (DEDUS) |
| Arena și motorul | regula de memorie „sub ~7 GB” devine „sub ~22 GB” (24 GB) sau „sub ~45 GB” (48 GB); planul pe bucăți și poarta R45-1 se recalculează după liberul nou. Partea mare e în motorul OS (model mai mare), nu în driver | driver mică; OS: o spune sesiunea OS |

**Cam câte zile (DEDUS, sesiuni Cyber-GPU, fără motorul OS):** ~2 zile recunoașterea + pornirea în SIMULARE, ~3–4 zile scoaterea
lui „48” din socoteli, ~2 zile reglajul programelor după primele cifre → **cam 1–1,5 săptămâni de sesiuni**, plus probele.

**Probele pe placă (fiecare cu predicția scrisă înainte, ca acum):**
1. Doar citire: PCI, `BOOT_42 = 0x172…`, VBIOS, mărimea memoriei — nicio scriere.
2. Pornirea GSP până la `INIT_DONE` + resetul FLR + paza termică.
3. Canalul + programul de probă + un pas al motorului, la bit cu SIMULAREA.
4. Un antrenament scurt (~1 h) cu arena cea nouă.
5. O noapte întreagă, apoi martorul nou (ms / pas).
→ **~5 probe**, dacă nu apare nimic neașteptat la pornire.

## 2. GDDR6X (3090) față de GDDR6 cu ECC (A5000 / A6000): contează?

- **Pentru driver: aproape deloc.** Memoria o pornește VBIOS-ul plăcii (FWSEC), nu noi. Nu scriem nimic diferit. (DEDUS)
- **Viteza:** 3090 ~936 GB/s, 3090 Ti ~1.008 GB/s, A5000 / A6000 ~768 GB/s (cifrele publice ale fabricantului). Pasul nostru e în
  bună parte legat de memorie, deci 3090 ar fi ceva mai rapidă decât A5000 la aceeași mărime.
- **ECC (corectarea erorilor de memorie):** pe A5000 / A6000 se poate porni sau opri; pornit, ia o parte din memorie și ceva viteză
  (cât anume: NECUNOSCUT, se măsoară). Pentru antrenări de zile e un plus de siguranță. La noi ar cere un lucru nou: să citim și
  să raportăm mesajele GSP despre erori de memorie. Până atunci, o eroare de memorie ar opri rularea ca orice cădere, iar punctele
  de reluare ne acoperă deja.
- **Căldura:** 3090 (cea fără Ti) are jumătate din memorie pe spate și e cunoscută pentru memorie fierbinte; paza noastră citește
  azi temperatura cipului, nu și a memoriei. A5000 / A6000 au ventilator „turbină” care scoate aerul afară — mai bune la căldură și
  la două plăci una lângă alta. (DEDUS)

## 3. Două plăci

- **Driverul:** azi pornește o singură placă (`gpu0`). Pentru două: le găsim pe amândouă, pornim câte un GSP pe fiecare (independent),
  două arene, două paze. Cam **1 săptămână** în plus + probe proprii. (DEDUS)
- **Motorul:** fiecare placă cu copia ei de model, iar după fiecare pas gradienții se adună prin RAM-ul calculatorului (128 GB,
  avem destul). Fără NVLink: registrele lui nu le cunoaștem și nu le atingem. Câștigul: **sub 2×** (schimbul prin RAM costă).
- **Calculatorul:** două 3090 = ~700 W doar plăcile (3090 Ti: ~900 W) → sursă de ~1.200 W, două sloturi PCIe cu loc între ele.
  Sursa și placa de bază ale workstation-ului **nu sunt scrise în `RESURSE.md`** — trebuie verificate de Adrian înainte.
- Sfatul meu: **întâi o singură placă GA102**, probată; a doua doar mai târziu și **exact același model**.

## 4. Ce NU ar trebui cumpărat (pentru driverul nostru)

- **RTX 40xx (Ada, AD10x):** alt cip, alte fișiere firmware, alt set de instrucțiuni (SM89) — programele și asamblorul trebuie
  reverificate. Săptămâni-luni.
- **RTX 50xx (Blackwell):** altă pornire a plăcii și altă gestiune a memoriei — practic un driver nou. Luni.
- **A100 / H100 / plăci de server:** alt cip (GA100 / Hopper, memorie HBM, SM80 / SM90), fără ventilator propriu (cer aer de server).
- **RTX 3080 / 3080 Ti:** tot GA102 (aceeași muncă ca 3090), dar doar 10–12 GB — prea puțin câștig.
- **Plăci de laptop, plăci „mining” fără ieșiri sau foarte folosite** (memoria GDDR6X obosită de căldură), plăci cu două cipuri.
- **AMD / Intel:** alt driver de la zero.

## Ce aștept

Nimic pentru acum. Dacă Adrian alege o placă, sesiunea Cyber-GPU pregătește în SIMULARE (oprit implicit) recunoașterea GA102 și
scoaterea lui „48”, înainte ca placa să ajungă; prima probă pe ea e doar citire.
