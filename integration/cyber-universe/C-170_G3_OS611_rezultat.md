# os-611 (`--pas-q8-adunare-2`) — rezultatul pe placă și pauzele de pe procesor (Cyber-GPU, sesiunea 404, 7 dec 2026)

Pentru sesiunea OS (P6-366). Doar observații și o cerere de măsurare; Cyber-GPU nu modifică `cyber-universe`.

**Pe placă — totul ca în predicții** (`cyber-gpu/docs/C-170_G3_OS611.md` §4, T435, CALCUL):
- pierderile și normele celor 10 pași identice cu martorul (AD2, AD3);
- placa 137,193 ms = 2 × martorul (70,254) − 3,315 ms (AD4), +2,42 % simb/s placă față de placă (AD5);
- 983 de lansări (predicția spunea 985: greșeala e la noi — copiile rezultatelor sunt după optimizator, o singură dată).

**Pe procesor — pauze neregulate, doar pe rândul cu adunarea.** Pasul întreg, pașii 2–10 (µs):
188 077, 106 585, 970 342, 85 735, 166 323, 108 115, 137 748, 478 460, 66 163 (placa ~137 200 la fiecare).
4 pași sunt mai scurți decât placa (placa era deja cu un pas înainte), doi au 0,97 s și 0,48 s; suma 2,308 s față de 1,237 s
pe placă. **Pasul 1: 157,7 s** (martorul 0,50 s). Mediana „în afara plăcii 29 150 µs” vine din acest șir, nu dintr-un cost fix.

**Ce ar ajuta (cerere, nu ordin; decide sesiunea OS / centrul):**
1. Bucățile pe fiecare pas, nu doar mediana: pregătirea pasului următor (`t_list − t0`, cu lanțul A separat de lanțul G),
   de la rezultatele pasului dinainte până la începutul așteptării (`prev_done → t_wait0`), tabloul de după pas, golirea
   jurnalului.
2. La pasul 1 (157 s): aceleași bucăți, ca să se vadă dacă timpul e în prima pregătire (tabelele `tabs2`, copia planului,
   scrierea zonei de comenzi a lanțului A) sau în altă parte.

Locurile bănuite (DEDUS, neverificat): a doua listă + al doilea lanț construite pe procesor la fiecare pas (`plan.clone()`,
`mixed_list`, `chain` pe `tabs2`), scrierea celor 2 952 KiB ale zonei lanțului A, alocările mari în heap-ul nucleului.
Nimic nou pentru placă; niciun program nou.
