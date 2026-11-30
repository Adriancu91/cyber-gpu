# C-170 G4 — cererea de viteză: ce face, ce se întâmplă la expirare, de ce pașii nu încetinesc și ce mai e de măsurat

Sesiunea Cyber-GPU 319, 30 nov 2026, ~20:15–21:00 (ora României), în cloud, FĂRĂ placă. Nimic nou nu s-a rulat: cifrele plăcii sunt
MĂSURATE de OS (rapoartele numite lângă fiecare), socotelile sunt CALCUL (T332, `crates/nvidia-ga104/tests/calc_c170_g4_fereastra.rs`),
explicațiile sunt DEDUSE (nu le-am văzut direct pe placă). Ce nu știm scrie NECUNOSCUT.

## 1. Pe scurt (pentru Adrian)

- **Cererea de viteză** îi spune firmware-ului plăcii: „ține placa în treapta de sus (P0) timp de N secunde”. Nu fixează ceasul:
  în P0, placa își alege singură ceasul după cât are de lucru, căldură și putere.
- **La expirare** cererea dispare și placa revine la regula ei obișnuită: **cât lucrează, rămâne în P0; când stă, coboară în P8**
  (treapta de repaus: nucleul 210 MHz, memoria 405 MHz).
- **Antrenarea nu stă niciodată** (între pași 0–119 µs în afara plăcii), deci rămâne în P0 și fără cerere: ~109 ms pe pas în
  fereastră și în afara ei (diferență 0,2–0,6 %).
- **Înmulțirea „de 9 ori mai lentă”** a fost măsurată într-un lanț de probe cu **pauze de 34–108 s** (procesorul verifica rezultatele):
  placa ajunsese în P8 și cele 5 lansări scurte (~66 ms în total) s-au terminat înainte să urce înapoi. Același program, aceiași biți,
  alt ceas.
- **Concluzia:** cererea contează doar pentru **măsurători scurte după pauze**, nu pentru antrenare. Ceasul la antrenare e deja aproape
  de vârf (1 905–1 965 MHz, peste ceasul de boost din fișa NVIDIA, 1 770). **Ținta ×5 nu poate veni din ceas**; vine din programe și rețetă.

## 2. Ce face exact cererea (stările de ceas)

Ce trimitem (codul: `nvidia_ga104::gsp::perf`, forma A, aceeași ca driverul NVIDIA; sursele în `docs/PROVENANCE.md`, C-147 p.4):

| Ce | Valoarea | De unde știm |
|---|---|---|
| comanda | `NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X` (0x20800a9a), prin GSP-RM | `ctrl2080internal.h`, `kern_perf_boost.c` (570.144, MIT) |
| steagurile | 0x52 = „la maxim” + „client de calcul (CUDA)” + „prioritate mare” | `ctrl2080perf.h` |
| durata | 600 s implicit, 1 800 s cu `--viteza-1800` (aprobat 27 nov); niciodată „infinit”; limita NVIDIA 3 600 s | `ctrl2080perf.h`, `BoostPlan` |
| la final | ștergerea (0x10, durata 0) | aceeași formă |

**Ce face** (din antete + măsurat):
- Cere **starea P0** (treapta de performanță cea mai înaltă). Antetul NVIDIA spune singur că „alți factori pot limita starea”
  (căldura, puterea).
- **Nu fixează ceasul nucleului.** MĂSURAT os-536 (în timpul pașilor #513): 10 din 10 citiri au fost P0, dar ceasul nucleului a variat
  **375 … 1 965 MHz** și încărcarea 0 … 100 % — adică în P0 placa coboară ceasul singură în clipele fără lucru și îl urcă la lucru.
- Ce ține cererea, de fapt (DEDUS): **treapta**. Treapta decide plafonul ceasurilor și, mai ales, ceasul memoriei (9 501 MHz în P0,
  405 MHz în P8). Schimbarea de treaptă e lentă (NECUNOSCUT cât; vezi M1), schimbarea ceasului în aceeași treaptă e rapidă.

## 3. Ce se întâmplă la expirare

- Cererea are un ceas al ei la firmware; după N secunde dispare (DEDUS din antet: „durata”; nu cunoaștem mecanismul intern).
- MĂSURAT, două cazuri:
  - **placa stă** → **P8**: os-485, la finalul lanțului (1 611 s, cererea expirase la 714,3 s): nucleul 210 MHz, memoria 405 MHz.
  - **placa lucrează** → **P0**: os-534, pașii #513 la 737–742 s după o cerere de 600 s: P0 în 8 din 10 citiri, nucleul median
    1 905 MHz, încărcarea 100 %. os-536: cererea trimisă din nou după pasul 5 a fost acceptată „fără efect” (placa era deja în P0).
- Cât de repede coboară placa după ce rămâne fără lucru: **câteva secunde sau mai puțin** (DEDUS os-485: `mm_tc@64k` pe dW, la 3 s
  după `mm_tc` care ținuse placa ocupată, a fost deja de 5,7× mai lent). Exact: NECUNOSCUT (M2).

## 4. De ce pașii fac tot ~109 ms, iar înmulțirea a fost de 9× mai lentă

| | Înmulțirea din os-485 | Pașii #513 (os-534 / 535 / 536) |
|---|---|---|
| ce rula înainte | **34–108 s de pauză** (procesorul judeca programul anterior față de model) | alt pas, imediat (0–119 µs în afara plăcii) |
| cât lucru la rând | 5 lansări: ~7 ms în P0, ~66 ms în P8 | 10 pași × ~109 ms = ~1,1 s, fără oprire |
| treapta | P8 (ajunsese acolo în pauză) | P0 (lucrul o ține acolo) |
| timpul | v6@64k pe dX: **13,22 ms** (os-485) față de **1,380 ms** în fereastră (os-490) = **×9,58** | în / în afara ferestrei: 108,83 / 109,45 ms (os-535, 1 006 ‰), 108,85 / 109,10 ms (os-536, 1 002 ‰), înainte / după cererea din nou 108 544 / 108 851 µs (1 003 ‰; raportul OS-ului scrie 1 002, trunchiat) |

**Explicația (DEDUSĂ, potrivită cu toate cifrele):** ×9,58 e cât raportul ceasurilor nucleului P0 / P8 (1 785 / 210 = **×8,5**), puțin
peste el pentru că și memoria era jos (9 501 / 405 = ×23). Cele ~66 ms de lucru nu au ajuns ca firmware-ul să mute placa înapoi în P0.
La antrenare placa nu are niciodată o pauză în care să coboare, deci cererea nu are ce adăuga (sub regula centrului de 1 %:
U1 închis corect, reînnoirea U1 b nu e necesară).

Ce **nu** explică asta (NECUNOSCUT): de ce tabloul a prins P8 în 2 din 10 citiri la os-534 și nucleul la 375 MHz la os-536 în timpul
pașilor — probabil citiri căzute în afara pașilor propriu-ziși (înainte de primul / între părți), dar citirile nu au ora față de pași (M3).

## 5. Ce înseamnă pentru noi

1. **Antrenarea:** cererea nu aduce viteză (MĂSURAT, < 1 %). O păstrăm ca plasă pentru primul pas după o pauză (pornire, salvări,
   verificări); costă un apel RM de ~258 ms, o dată.
2. **Măsurătorile de programe:** un timp e valid doar dacă placa era în P0 când a început. Paza există (OS P6-288 „în fereastră N din M”,
   la noi `BoostPlan::covers_ms`). Când un lanț trebuie să treacă de fereastră, ajunge o **încălzire**: ~0,5 s de lansări ale aceluiași
   program înainte de lansările cronometrate (DEDUS; cât trebuie exact spune M1).
3. **Viteza de croazieră:** ceasul e deja la ~1 905–1 965 MHz (1 076–1 110 ‰ din boost-ul din fișă). Rezerva din ceas e de câteva
   procente cel mult (DEDUS). **Câștigul spre ×5 rămâne în programe** (înmulțirile la 18,5 din ~48 TFLOP/s, 66 % din pas) și în rețetă.
4. **Ce nu am văzut niciodată:** pașii au fost măsurați doar câte ~1 s (10 pași). O oră de antrenare continuă (căldura, plafonul de
   putere, ceasul în minutul 30) nu s-a măsurat încă pe drumul nostru (M4) — tocmai ce cere măsura P a centrului.

## 6. Ce trebuie măsurat (în ordinea utilității; toate sunt doar citiri sau lansări deja folosite, fără registre noi, fără firmware)

| # | Măsurătoarea | Cum (propunere pentru OS / centru; alegerea e a lor) | Predicția (scrisă acum, înainte) |
|---|---|---|---|
| **M4** | **pasul pe durată lungă** | la prima antrenare lungă în OS (≥ 30 min): la fiecare minut ceasul nucleului, memoria, temperatura, puterea, motivele încetinirii (tabloul RUSD există) + timpul median al pașilor din minutul acela | timpul pe pas stabil în ±2 % cât temperatura < 80 °C; nucleul 1 850–1 965 MHz; dacă apare încetinire, motivul va fi căldura, nu cererea (60 %) |
| **M1** | **urcarea din P8** | în afara ferestrei, după 60 s fără lucru: aceeași înmulțire (dX v7@64k) de 30 de ori la rând, timpul fiecărei lansări | primele lansări ×5–×10 mai lente, apoi ca în fereastră; urcarea durează **50–500 ms** de lucru (bandă largă, 50 %) |
| **M2** | **coborârea** | după ultimul pas, tabloul citit la 100 ms timp de 10 s (doar citiri) | P0 → P8 în **0,5–5 s** fără lucru (50 %) |
| **M3** | **citirile tabloului cu ora** | la fiecare citire din timpul pașilor: la ce pas / la ce µs din pas a fost luată | citirile P8 / 375 MHz cad înainte de primul pas sau între părțile rândului, nu în mijlocul unui pas (70 %) |

M4 e singura care contează pentru ținta ×5; M1–M3 sunt ieftine și închid explicația de mai sus. Niciuna nu e o cerere: e propunerea
noastră, la fel ca nota pentru OS (`integration/cyber-universe/C-170_G4_cererea-de-viteza.md`).

## 7. Testul

| Test | Ce verifică | Rezultat |
|---|---|---|
| T332 (`calc_c170_g4_fereastra.rs`) | ×9,58 = același program în două trepte, peste raportul ceasurilor ×8,5 și sub ×10,2; pașii: 1 006 / 1 003 / 1 002 ‰ (< 1 %); os-534 în afara ferestrei cu nucleul peste 1 770 MHz; lucrul dintre pauze 7 / 66 ms față de ~1,1 s la #513 | PASS (CALCUL) |

**Nou pentru placă:** nimic.
