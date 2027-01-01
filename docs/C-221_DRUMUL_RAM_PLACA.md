# C-221 (A) și (D) — drumul RAM → placă, pe hârtie, cu cifre măsurate (sesiunea 567, 1 ian 2027)

**De unde vine:** comanda C-221 din hub (Adrian, 1 ian 05:35) și nota centrului de la 05:47 (Adrian: „transfer mai rapid din
RAM în GPU, mai rapid decât permite banda, prin comprimare sau refacerea unor date direct pe placă… ne-ar ajuta la viteză și la
mărime”). Nota cere întâi hârtie, cu cifre măsurate. **Nimic de aici nu rulează pe placă.** Nimic nou pe placă înaintea antrenării
a doua (granița C-221). Socotelile sunt în **T567** (`crates/nvidia-ga104/tests/calc_c221_drumul_ram_placa.rs`, CALCUL pe gazdă).

**Etichete:** MĂSURAT = cifră de pe placă, prin OS (rapoartele nopții 1, citite de revizia motorului în `N1-RAND7-0221.md` și de
noi). DEDUS = socoteală pe cifre măsurate. CALCUL = aritmetică pe forma modelului.

## 1. Ce trece azi prin legătură la un pas 16 × 768 (faza pe simboluri, 6 × 512 × 4)

Legătura (MĂSURAT, sesiunea 207, placa în slotul x16 gen3): **12,4 GB/s spre placă, 13,5 GB/s înapoi**. Gen4 nu există pe Dell 5820,
deci acesta e plafonul stației.

| Ce | Sensul | Octeți pe pas | Timp pe legătură | Eticheta |
|---|---|---|---|---|
| Loturile (4 micro-loturi: simbolurile, țintele, listele) | spre placă | cel mult **307.712 B** (cel mai mare tranzit 74.240 B) | **~0,025 ms** | MĂSURAT (P6-680, T552-4) |
| Pierderile și norma | înapoi | zeci de KB (capătul pierderilor în tranzit) | sub 0,01 ms | DEDUS |
| Comenzile (~2.577 de lansări pe pas) | spre placă | încap în zona de 128 KiB (PF-4: 0 amânate); cu argumentele, sute de KB | sub 0,1 ms pe legătură | DEDUS (nemăsurat pe octet) |
| Greutățile, m, v, gradientul | — | **0** (stau pe placă, `--greutati-o-data`) | 0 | citit în cod |
| Punctul de control (o dată la 4.000 de pași) | înapoi | **1.447 MiB** | **~0,11 s** | MĂSURAT (mărimea); timpul DEDUS |

**Cât din cele 349 ms e așteptare după legătură:** pasul are mediana **349,462 ms**, placa lucrează **347,633 ms**, iar tot ce e
în afara plăcii (verdictul, trimiterea, așteptările) e **1,784 ms = 0,51 %** (MĂSURAT, rândul 7 al nopții 1). Legătura poate lua
cel mult atât. Citirea loturilor de pe disc (4 × 10,95 ms = 43,8 ms, MĂSURAT) se face pe procesor cât placa lucrează: P = 62,6 ms
cu discul, 21,9 ms cu loturi sintetice, iar placa îl acoperă cu o rezervă de cel puțin 152 ms.

**Spus limpede: la forma de azi, câștigul de viteză pe drumul RAM → placă e mic, sub 0,5 % din pas.** Pasul îl hotărăște
calculul plăcii (99,5 %). Orice accelerare a pasului trebuie să vină din calculul de pe placă (F7, R-4 și celelalte din predările
deschise), nu din legătură.

**Unde se pierde totuși timp, în afara pașilor: punctul de control.** 17 puncte pe faza pe simboluri au ținut **989,4 s**,
adică ~58 s fiecare, scoși din ceas (MĂSURAT). Din ele, legătura ia cel mult ~0,11 s (**0,2 %**). Restul e scrierea pe disc, recitirea
și suma: treaba OS-ului, C-221 (B). Cât din timpul de lucru iau punctele: **4,2 %** pe simboluri și **~11 %** pe bucăți (DEDUS: un
punct la 4.000 de pași de 114,7 ms, dacă punctul ține tot ~57 s). Acesta e cel mai mare câștig pe care îl vedem, dar nu ține de
legătură.

## 2. Unde ar conta legătura mult

1. **Starea optimizatorului în RAM (M-1, ca să încapă un model mai mare pe aceeași placă):** m și v pe f32 înseamnă
   8 B × 126,4 M = 1.011 MB sus + 1.011 MB jos la fiecare pas al lui Kronos = **156 ms** fără suprapunere (CALCUL pe banda MĂSURATĂ).
   Pasul pe simboluri ar trece de la 349 la ~506 ms (69 % din viteză). Cu m, v trimise pe 16 biți: 78 ms (82 %); pe 8 biți:
   39 ms (90 %). **Aici comprimarea chiar ajută.**
2. **Punctele citite din VRAM:** ~0,11 s pe legătură din ~58 s. Nu ajută nimic să comprimăm drumul. Ajută ca punctul să fie
   scris mai repede sau mai rar (§3, rândurile 1 și 2).
3. **Un model cu părți în RAM (greutățile):** abia peste ~26 de straturi. La 24 × 768, cu 4 micro-loturi, copiile pe 8 biți ale
   greutăților ar trece de 8 ori pe pas (înainte + înapoi, la fiecare micro-lot): ~1,5 GB, adică ~118 ms (DEDUS). E ultima soluție,
   după M-1.

## 3. Lista pentru C-221 (D), ordonată după câștig / risc (partea Cyber-GPU)

Fiecare idee are predicția ei, scrisă **acum, înainte** de orice cifră. Se probează câte una, ca să știm de la care vine câștigul.
Nimic pe placă înaintea antrenării a doua și nimic fără cerere de probă → ambele revizii → centrul.

| # | Ce | Câștigul (DEDUS) | Riscul / ce cere | Predicția și regula |
|---|---|---|---|---|
| 1 | **Puncte mai rare**: la 8.000 de pași în loc de 4.000 | ~2,1 % din timp pe simboluri, ~5 % pe bucăți | niciun cod; după o cădere se pierd până la 8.000 de pași (~47 min pe simboluri). E alegerea lui Kronos / Adrian | **PR-1:** timpul scos din ceas pe toată faza se înjumătățește (±10 %); pasul, mediana, neschimbat (±0,5 %). |
| 2 | **Punctul prin RAM**: placa îl copiază în RAM (~0,11 s, motorul de copiere, drumul prin RAM există de la os-390), apoi OS-ul îl scrie pe disc în spate, cât antrenarea merge | ~4 % pe simboluri, ~10 % pe bucăți | cod OS (scrierea în spate, două zone în RAM); pe bucăți procesorul are doar 18–27 ms de rezervă, deci scrierea în spate îl poate frâna | **PR-2:** timpul scos din ceas pe punct scade de la ~58 s la **≤ 3 s**. **PR-3:** pe simboluri, pasul (mediana) neschimbat ±1 % în cei ~58 s de după punct. PR-4 (inf.): pe bucăți, pasul crește cu cel mult 5 % în acei ~58 s. TRECE dacă PR-2 și PR-3 sunt DA. |
| 3 | **m, v pe 16 biți, pe placă** (fără RAM): mărime, nu viteză | **482 MiB** liberi la 16 × 768 (~4 B pe greutate) | program nou `opt_step` pe bf16: altă matematică, deci nu mai e „la bit”; e în lista parcată (SG-8). Doar cu comanda lui Adrian | **PB-1:** pierderea după 4.000 de pași pe faza pe simboluri în ±0,5 % față de f32; **PB-2:** `liber dupa arena` +482 ± 4 MiB. Regula completă se scrie la comandă, înaintea codului. |
| 4 | **M-1 cu m, v trimise pe 8 sau 16 biți** (model mai mare decât încape azi) | pasul 90 % / 82 % din viteză, față de 69 % pe f32 | program nou (desface și strânge pe placă), o probă nouă; are rost doar pentru un model care nu încape altfel | **PM-1:** la 16 × 768, pe 16 biți, pasul pe simboluri **420–436 ms**; pe 8 biți **380–397 ms** (fără suprapunere). Regula la comandă. |
| 5 | **Tot textul pe placă, ca simboluri pe 16 biți** | **~0** la forma de azi (discul e deja ascuns sub calculul plăcii) | mănâncă **920 MiB** din cei 1.280 liberi (rămân 360): merge **împotriva mărimii**; program nou care taie loturile pe placă | **PT-1:** pasul, mediana, neschimbat ±1 %; P scade cu ~41 ms. **Nu-l propunem.** Dacă vrem să scăpăm de citirea de pe disc (uzura, procesorul liber pentru bucăți), textul ținut în **RAM** de OS face același lucru fără nimic nou pe placă. |
| 6 | **Doar diferențele față de pasul trecut** | ~0 | greutățile, m și v se schimbă **toate** la fiecare pas: nu rămâne ce să nu trimitem | Nu-l propunem. |
| 7 | **Refacerea pe placă a măștilor și tabelelor** | 0 | azi nu trimitem niciuna: masca atenției (A1) e deja în program, pozițiile stau pe placă | Nimic de făcut. |

**Pe scurt pentru viteză:** azi banda nu ne oprește. Câștigurile mari sunt punctele (rândurile 1 și 2, mai ales pe faza pe bucăți).
**Pe scurt pentru mărime:** rândul 3 (m, v pe 16 biți, pe placă) dă ~0,5 GiB fără să atingă legătura. Rândul 4 e pentru un model
care nu mai încape. Rândul 5 ne ia loc.

## 4. Îndreptare la V80-1 §3 (greșeala noastră, găsită azi)

În V80-1 §3 am socotit bucata 2 (Adam) pe **98.022.912** parametri. Acela e modelul vechi de 12 straturi, cel citit de chat
(`kronos_513_q8_0.kgr`). Forma nopții are **126.383.616** greutăți (T567-1). Pe 126,4 M, Adam mută ~3,54 GB. La 608 GB/s asta
înseamnă cel puțin 5,8 ms, deci 6,2 ms ar fi ~94 % din maximul plăcii, nu 73 %. Explicația „bucata 2 ascunsă sub S” rămâne
DEDUS, dar e mai strânsă. **Regula PW-1…3 nu se schimbă** (e scrisă înainte). Dacă PW-2 iese peste 7,7 ms, atunci Adam nu
ajunge la 94 % și cele ~23 ms vin din altă parte, cum spune deja judecata PW.

## 5. C-221 (A) — ce face Cyber-GPU în Windows

| Ce fac azi în Windows | Cât de des | Ce îmi lipsește în OS (sau pe TUF) | Cât de greu |
|---|---|---|---|
| Nimic din lucrul nostru: sesiunile Cyber-GPU rulează în cloud, iar driverul rulează doar în OS | — | — | — |
| Firmware-ul NVIDIA 570.144 (fișierele GSP) îl ia Adrian din pachetul NVIDIA și îl pune pe stick | o dată, la o versiune nouă | nimic de la noi; OS-ul îl verifică deja prin SHA-256 | mic (o dată) |
| Reperul „Windows” al vitezei (coada nr. 3) | deloc de acum | nimic: C-221 (E) spune că ne comparăm cu noi înșine; reperul rămâne în istoric | — |
| Verificarea legăturii (GPU-Z, „Bus Interface”) | a fost o dată (nov) | nimic: OS-ul scrie `pci.legatura` la fiecare pornire | — |
| Plasa de siguranță când placa se blochează | rar | resetul FLR există în OS (PASS pe placă). Mai trebuie doar ce spune OS-ul la (A): pornirea din nou, fără Windows | mic, la OS |

**Pentru Cyber-GPU, Windows nu mai e necesar.** Rămâne doar descărcarea firmware-ului, care se face o dată și poate fi făcută de
pe orice calculator.

## Surse
- MĂSURAT: `echipa-25/e25-revizie-motor/N1-RAND7-0221.md` §1–§2 (pasul, placa, în afara plăcii, P, discul, punctele);
  `rezultate/2026-12-31-noaptea-1/REZULTAT.md` (1.447 MiB, 50 de puncte, ceasul); `docs/C-210_M1_STAREA_IN_RAM.md` §2 (legătura
  12,4 / 13,5 GB/s, sesiunea 207); `docs/C-216_PROBA24_A_PATRA_VERDICT.md` (T552-4: 307.712 B); `docs/C-216_ZONA_COMENZI.md` (ZC-3).
- Socotelile: T567. Vechi: `docs/C-157_PCIE_LEGATURA.md`, `docs/C-157_P2_LOT_PRIN_RAM.md`, `docs/V80-1_REZERVA_PROCESORULUI.md`.

## Îndreptare (569, 1 ian 2027, după citirea reviziei motorului `C221D-CITIRE.md` §3 și §6)
- **Copia punctului:** cele „~0,11 s” de mai sus sunt plafonul legăturii singure (DEDUS). Rândul măsurat `copia VRAM -> RAM`
  ține **~0,87 s** (852–927 ms, 51 de puncte, MĂSURAT). Concluzia rămâne: ~1,6 % din punct. PR-2 nu se schimbă.
- **PB-1 (rândul 3):** „±0,5 % față de f32” ar fi lăsat să treacă o sămânță din trei a brațului știut ca stricat. Forma nouă, în
  pereche, cu raportul v: `docs/C-221_CITIREA_REVIZIEI.md` §2 (T569). PB-2 nu se schimbă.
