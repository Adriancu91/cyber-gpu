# C-197 — noaptea 13→14 dec: de ce trage placa doar ~106 W (nota centrului 14 dec 04:50)

Scris: 2026-12-14, sesiunea Cyber-GPU 458 (cloud, FĂRĂ placă), **înainte** de citirea raportului nopții (raportul e pe
stick, `/usb/auto/raport-20261213-1838.txt`; în hub la ora scrierii: doar clipele agentului). Cod: `nvidia_ga104::c197_lent`
(`parse_cpu_rows`, `judge`, `slow_onset_step`, `busy_permille`; adăugate), T468 (CALCUL).

## 1. Ce se vede (cifre din hub, doar citite)
Surse: `rezultate/os-automat/2026-12-13/agent-20261213.txt`, `…/2026-12-14/agent-20261214.txt` și istoria lui
`live/os-agent.md` (rândul `mem: … heap U / M KiB` și `puterea medie a placii (mW)`, la ~2 min). Rândul nopții e același ca
în noaptea 12→13 (`test-placa --baza --date-reale --viteza-513 --lot-513 6 --pasi-513 400000 --punct-513 20000`); diferă
doar construcția: `cand-673b` (`0253da9`) față de `os-673` (`13d5de2`).

| Ora (de la pornire) | Puterea | Ceasul nucleului | Temperatura | Heap folosit (MiB) |
|---|---|---|---|---|
| 18:51–19:24 (0,2–0,75 h) | 279–285 W (la plafon, motiv 0x4) | 1905–1935 MHz | 66–67 °C | — |
| 19:45 (1,07 h) | 238 W | 1950 | 62,7 | 523 |
| 20:50 (2,1 h) | 176 W | 1950 | 58,7 | 673 |
| 21:55 (3,2 h) | 159 W | 1965 | 55,5 | 760 |
| 23:01 (4,2 h) | 128 W | 1785 | 53,7 | 834 |
| 01:11 (6,3 h) | 116 W | 1785 | 53 | 1 018 |
| 03:20 (8,4 h) | 107 W | 1785 | 50 | 1 121 |
| 05:30 (10,5 h) | 106 W | 1785 | 51 | 1 205 |

Noaptea 12→13 (`os-673`, același rând): 277–279 W toată noaptea (la 8 h: 278 W, 66 °C, încărcare 100 %).

## 2. Ce face placa: așteaptă procesorul (nu e un mod de putere redus)
- **Nu e mod redus:** P0 toată noaptea, memoria la 9 501 MHz, motivele încetinirii 0x0 (nici căldură 0x20 / 0x40, nici frâna
  0x80; 0x4 = plafonul de putere apare doar cât trăgea ~280 W și dispare când puterea scade). 1 785 MHz e treapta de ceas pe
  care placa o alege singură la sarcină mică, după ce puterea a scăzut (nu înainte).
- **Nu e un pas mai lent pe placă:** puterea scade **lin**, oră de oră, de la ~45 min încolo, iar încărcarea citită scade
  odată cu ea. Un drum mai lent pe placă ar trage tot ~280 W (placa ar lucra continuu, doar mai mult); aici placa stă tot mai
  mult **degeaba** între pași. Socoteala: puterea ≈ P_gol + ocupare × (P_plin − P_gol); cu P_plin ≈ 283 W și ocuparea
  66 ms / pasul întreg, 106 W se potrivește cu un pas de ~0,35–0,45 s și P_gol ≈ 70 W (`busy_permille`).
- **Cine întârzie:** pe 12 dec (rândurile MĂSURATE, T468a) procesorul pregătea pasul următor în ~15 ms cât placa lucra
  ~49 ms; rămâneau ~50 ms de rezervă. Ceva din partea procesorului crește cu numărul de pași; după ~40 000 de pași îi
  mănâncă rezerva, apoi placa începe să aștepte — exact forma curbei (plin ~45 min, apoi scădere lină).

## 3. Unde e rularea (estimare, cu marjă) și când s-ar termina
Heap-ul crește cu ~4,4 KiB pe pas (cele 2 eșantioane ale tabloului pe pas + timpii; potrivit pe noaptea 12→13, unde pasul
era 70,8 ms). Folosit ca numărător de pași (sărituri la dublarea vectorilor, deci ± 15 000):

| Ora | Pași (estimare) | Pași pe oră | Pasul întreg |
|---|---|---|---|
| 19:45 | ~52 000 | ~50 000 (plin) | ~71 ms |
| 21:55 | ~107 000 | ~19 000 | ~190 ms |
| 01:11 | ~166 000 | ~12 600 | ~290 ms |
| 05:30 | **~200 000 (185 000–215 000)** | **~8 700** | **~0,41 s** |

Rămân ~185 000–215 000 de pași. Chiar dacă pasul nu mai crește: ≥ 21 h; cu creșterea de până acum: **~30–45 h**. Noaptea
**nu se termină azi dimineață** și ține placa ocupată (proba 1.4, S189). Punctele de control merg (la fiecare 20 000 de
pași); hotărârea dacă se oprește e a centrului / lui Adrian, nu a mea.

## 4. Regula D1–D3 (scrisă ÎNAINTE de raport; nu se schimbă după cifre)
Din rândurile OS `procesorul in pasul N (us): …; alocatorul a parcurs X noduri` (pașii 1–10, fiecare al 1 000-lea,
ultimul). Timpurii = pașii 11–20 000; târzii = pașii ≥ 100 000; rândurile cu punct de control (≥ 1 s în „rezultatele +
jurnalul + rândul”) se lasă afară; se iau medianele.
- Dacă pasul întreg târziu < 150 % din cel timpuriu: întrebările nu au obiect (`NotApplicable`).
- **D1 — placa așteaptă procesorul:** DA dacă așteptarea părților târzie ≤ max(25 % din cea timpurie, 2 ms) **și**
  pregătirea pasului următor târzie ≥ pregătirea + așteptarea timpurii; NU dacă așteptarea târzie ≥ cea timpurie (placa
  însăși durează mai mult); altfel nedecis.
- **D2 — alocatorul (lista liberă a heap-ului):** DA dacă nodurile parcurse pe pas târziu ≥ 10 × cele timpurii.
- **D3 — creșterea e în „pasul următor pregătit”:** DA dacă acea parte poartă ≥ 70 % din creșterea pasului întreg.
- Informativ: `slow_onset_step` = prima fereastră `pe parcurs` cu media ≥ 110 % din prima.
Dacă raportul final lipsește (noaptea oprită), se judecă pe rândurile `pe parcurs` doar momentul începutului (D1–D3 rămân
nedecise; rândurile pe pas apar doar în raportul de la sfârșit).

**Predicții:** D1 DA (90 %); D3 DA (80 %); D2 DA (60 %); începutul încetinirii între pașii 40 000 și 60 000 (70 %).

## 5. De ce cred că e procesorul, și ce e nou între cele două nopți
Între `13d5de2` și `0253da9` drumul pasului s-a schimbat în OS prin P6-435 c–h, P6-442, P6-444, P6-447 (citit doar, în
repo-ul OS). Ce atinge memoria procesorului pe fiecare pas: P6-444 a scos cele 2 texte mici pe pas (verdictul, acum `Cow`) și
a pus „indiciul eliberării” în heap. Indiciul nu schimbă forma listei libere (doar drumul până la loc); textele scoase însă
schimbă cum se umplu golurile mici. Alocatorul e „primul care încape” pe o listă ordonată după adresă: dacă golurile
mici se strâng în fața listei, fiecare alocare le parcurge pe toate, iar costul crește cu numărul de pași. E ipoteza D2;
cealaltă (D3 fără D2) ar fi altă muncă din pregătire care crește cu pasul (de ex. o citire care pornește de la începutul
unui fișier). Raportul o arată: coloana „alocatorul a parcurs X noduri” pe pașii 1 000, 2 000, … 200 000.

## 6. Ce propun (pentru OS; nimic nou pentru placă)
1. Centrul: raportul întreg în `rezultate/os-automat/2026-12-14/` când se întoarce în Windows (sau când se oprește
   noaptea) → `c197_lent::judge` + verdictul 3.8.
2. OS: în rândul `pe parcurs` (la fiecare punct de control) încă două cifre: nodurile parcurse pe pas (media ferestrei) și
   „pasul următor pregătit” (media). Așa, la noaptea următoare, încetinirea se vede pe telefon din prima oră.
3. OS, dacă D2 iese DA: eșantioanele pe pas (2 × ~2 KiB) într-un vector rezervat de la început pentru toți pașii (o singură
   alocare), nu crescut pe parcurs; sau eșantioanele rezumate pe fereastră, nu ținute toate.
4. **Atenție la 3.8:** heap-ul folosit a crescut ~680 MiB în noapte; regula N2 (scrisă înainte: creștere ≤ 64 MiB între
   primul și ultimul rând `pe parcurs`) va ieși **NU** când vine raportul. Am greșit predicția N2 (75 % DA): eșantioanele pe
   pas sunt ținute toată rularea, nu doar textele scoase de P6-444. Regula rămâne cum e scrisă.
