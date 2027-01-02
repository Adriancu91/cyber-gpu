# C-221 — P-5 citit: ce pas urmează pe hârtie pentru Cyber-GPU (sesiunea 575, 2 ian 2027)

**De unde vine:** nota centrului la C-221, 2 ian 07:03, punctul (1): „PENTRU KRONOS și CYBER-GPU: citiți fișierul și spuneți în
starea voastră, scurt, ce pas urmează pe hârtie”. Fișierul: hub `integrare/laborator-tuf/C-221/P-5.md` (Laboratorul, 1 ian 22:34).

**Doar hârtie.** Nimic pe placă (Adrian e plecat până pe 5 ian; pe stick rămâne `cc24ac5`), nimic simulat, nicio linie de cod.
Pragurile și predicțiile PB-1 (571 §5; a reviziei, `N2-RAND2` §5) **nu se schimbă**: cifrele P-5 le știam din sesiunea 572
(R89-2, T572-2), deci nu sunt o cifră nouă pentru regula PB-1.

## 1. Ce spune P-5 pentru noi (citit, nu refăcut)
- Pe modelul mic (4 × 256, octeți, 1.500 de pași, 3 semințe), **v pe u8.8 cu zar** și **m pe bf16 + v cu zar** nu strică
  pierderea: pe aceeași sămânță toate brațele stau în ±0,006 biți pe octet de f32; 0 valori nefinite; v nu ajunge niciodată la zero.
  Asta e forma brațului **B** din PB-1 (568: v pe u8.8 cu zar, m pe bf16).
- **m pe f16** pierde ~0,17 % din valori în zero (subnormale), **m pe bf16: 0**. Confirmă îndreptarea noastră din 568 (m pe bf16,
  nu f16). Rămâne cum e.
- Brațul fără zar e mai slab la 3 / 3 semințe, dar sub zgomot („se vede pe pereche, nu peste zgomot”). **Păstrăm zarul** în B:
  nu costă nimic pe placă și P-5 nu arată că se poate scoate.
- Zgomotul între semințe (0,023 biți pe octet, ~0,87 %) nu se aplică la PB-1: acolo toate brațele pornesc din același `punct.ck`,
  pe aceleași ferestre; singurul zgomot care contează e B față de B′ (altă sămânță a zarului), deja în regulă (> 0,15 % → NEDECIS).

## 2. Ce nu spune P-5 (de aceea rămâne PB-1)
Nu spune nimic despre 16 × 768, simbolurile lui Kronos, v la ~1e-8 (568: la 16 × 768 v ≤ 7,9e-9), sute de mii de pași sau placă.
Singurul lucru care desparte pe modelul mic un braț stricat de unul bun e **raportul v** (PB-1b), nu pierderea — de aceea PB-1 are
martorul pozitiv C și PB-1b, nu doar diferența de pierdere.

## 3. Pasul următor, pe hârtie (în ordine)
1. **P-6 e al lui Kronos:** Kronos hotărăște, după A / B-ul lui, dacă starea scurtă (m bf16 + v u8.8 cu zar) intră în antrenare.
   Noi nu avem nimic de adăugat înainte; dacă Kronos vrea o cifră de mărime, ea e deja scrisă: **PB-2 +482 ± 4 MiB** liberi la
   16 × 768 (4 B pe greutate × 126,4 M greutăți = 482,2 MiB, CALCUL).
2. **PB-1 pe placă** doar dacă P-6 spune „da” și doar la comanda rândului 3 (hotărârea lui Adrian pe 5 ian, dusă de centru):
   regula e completă și înghețată (`pb1_verdict::judge_stops`, cu R89-3, R90-1…3, R91-1), brațele M / B / B′ / C din `punct.ck`,
   încălzire 200, rată fixă 3e-4, 4.000 de pași. Lipsește doar codul OS (forma „start din punct, încălzire 200, rată fixă” și
   rândul `pb1 brat …`), care se scrie la comandă.
3. **PB-2** (mărimea pe placă) doar după PB-1 TRECE.

**Pentru placă: nimic nou.** Pentru Adrian (prin centru, pe 5 ian): părerea noastră la hotărârea „rândul 3 cu v pe u8.8” este
**da, cu m pe bf16 și cu zar**, judecat pe placă prin PB-1; ordinea P-6 (Kronos) → PB-1 → PB-2.
