# C-210, COADA nr. 22 — motorul probei M-1 (punctele 1–3) și M-2 „P comun refăcut”

Sesiunea Cyber-GPU 487, 23 dec 2026, 21:10–… (cloud, **fără placă**). Comanda: nota centrului 18:40 la C-210 (proba M-1 pe
placă, `cand-801j`, 18:35: **NU A RULAT** — „nu am 752 MiB RAM sub 4 GiB pentru stare”). Fișa cercetașului:
`echipa-25/e25-cercetas/fise/M-recalcul-selectiv.md` (hub). Etichete: SIMULARE = `gpu-sim`; CALCUL = socoteală exactă pe
funcțiile pe care le folosește OS-ul; DEDUS = estimare. Nimic de aici n-a rulat pe RTX 3070 Ti.

## 1. Verificarea socotelii cercetașului (CALCUL, înaintea codului)

Arena din `Plan::bytes` (funcția OS-ului), `acc` din `Accum::extra_bytes`, zonele de după arenă ca în `model_mare::budget`
(DEDUS, aceeași formulă ca la C-209). „P comun” = `Plan::new_p_only_tiles3` (un singur P al atenției, refăcut la întoarcere
cu `attn_p_tile`, program existent din 24 nov). Marja = VRAM liber − rezerva 256 MiB − tot.

| Forma | Azi (P pe strat) | Cu P comun | Câștigul arenei | Marja azi (7 474 / 7 372 MiB liberi) | Marja cu P comun |
|---|---|---|---|---|---|
| 12 × 768, 6 × 4 | 5 429 MiB | 4 637 MiB | 792 MiB | +1 788 / +1 686 | +2 580 / +2 478 |
| 16 × 768, 6 × 4 | 6 914 MiB | 5 834 MiB | — | +303 / +201 | +1 383 / +1 281 |
| 24 × 768, 3 × 8 | 6 876 MiB | 6 048 MiB | 828 MiB | +341 / +239 | +1 169 / +1 067 |
| **26 × 768, 3 × 8** (197,3 M) | 7 397 MiB | **6 497 MiB** | 900 MiB | **−180 / −282** | **+720 / +618** |
| 27 × 768, 3 × 8 | 7 657 MiB | 6 721 MiB | 936 MiB | −440 / −542 | +496 / +394 |
| 28 × 768, 3 × 8 | 7 918 MiB | 6 946 MiB | 972 MiB | −701 / −803 | +271 / +169 |

- **Socoteala cercetașului stă în picioare:** +720 MiB la 26 × 768 cu 7 474 MiB liberi (reperul MĂSURAT al nopților) — aceeași
  cifră la MiB. Cu VRAM-ul MĂSURAT la proba din 18:35 (7 372 MiB): **+618 MiB**, tot peste pragul „încape” (512) și peste
  pragul cercetașului (≥ 300 MiB liberi). Fără nimic în RAM.
- Câștigul = (L − 1) × lot × 12 capete × 512² × 4 octeți (P-ul fiecărui strat afară de unul): la lot 3, 37,7 MB pe strat.
- 27 de straturi: „la limită” la noi (sub 512), nu „încape” cum scrie fișa (ea nu are pragul nostru de 512).

## 2. Punctele (1)–(3) ale notei: ce e în biblioteca noastră

1. **Adresele de peste 4 GiB.** Biblioteca nu cere RAM sub 4 GiB: paginile RAM intră în tabelele plăcii prin
   `mmu::encode_pte_sys` (câmpul `ADDRESS_SYS`, biții 53:8; acceptăm până la 2^52), iar motorul de copiere și programele
   lucrează pe adrese virtuale ale plăcii pe 64 de biți. Limita de 4 GiB e în OS (`state_ram_pages`:
   `alloc_contiguous_between(…, 16 MiB, 1 << 32)`). Câți biți de adresă are placa pentru RAM: **NECUNOSCUT** din sursă
   (n-am găsit funcția în modulele NVIDIA citite azi); workstation-ul are 128 GB, deci adrese sub ~2^38. Dovada pe placă:
   prima rulare cu stare peste 4 GiB.
2. **Fiecare formă cu memoria ei:** `BudgetState::ram` dă deja RAM-ul fiecărei forme (V: 4 octeți pe greutate, MV: 8).
   Cererea „cea mai mare dintre toate” e în OS (`state_most`). Partea noastră: o funcție care spune pentru o listă de forme
   ce rulează și ce se sare, fiecare după memoria ei (vezi §4).
3. **„Nu încape” în loc de „argument invalid”:** `check_shape_state` refuză starea pe placă peste 24 de straturi. Partea
   noastră: o poartă care socotește și forma aceasta și spune „NU INCAPE (lipsesc N MiB)” (vezi §4).

## 3. Predicțiile (scrise ÎNAINTEA codului, sesiunea 487)

În SIMULARE (testul T504, modelul mic, pasul lui Kronos: adunarea pe micro-loturi cu zonele comune, pasul mixt):

- **M2-S1:** P comun (`new_p_only_tiles3`) = azi (`new_tiles3`) **la bit** — pierderi, norme, greutăți, `acc`, m, v — la n = 4
  și n = 8, 2 pași. **95 %.** Dacă nu: P-ul refăcut nu e același și M-2 nu se propune.
- **M2-S2:** listele diferă doar prin L − 1 lansări `attn_p_tile` pe micro-lot (P refăcut), nimic altceva. **90 %.**
- **M2-S3:** P comun cu v în RAM (`new_p_only_tiles3_mv_ram` + `RamV`) = azi la bit. **85 %.**
- **M2-S4:** paginile RAM ale stării peste 4 GiB (6 GiB, 64 GiB, 127 GiB) intră în tabelele plăcii cu adresa întreagă (citite
  înapoi de mersul prin tabele al simulatorului). **95 %.**
- **M2-C1 (CALCUL):** poarta nouă dă la 26 × 768, 3 × 8, P comun, starea pe placă, 7 372 MiB liberi: INCAPE, marja +618 MiB
  (±1). **95 %.** Starea pe placă fără P comun la 26: NU INCAPE, lipsesc 282 MiB (±1), fără eroare. **95 %.**

Pentru placă (proba M-2, după legarea în OS; **pragul cercetașului, copiat neschimbat** din fișă):

- **M2-a:** 12 × 768 (6 × 4), P comun față de referință: pierderea după 200 de pași **identică la bit** (altfel greșeală).
  Predicția: DA **85 %** (C-160 P7: „aceiași biți la a doua lansare” nu e dovedit pe placă).
- **M2-b:** viteza ≥ 90 % din referință. Predicția: DA **75 %** (DEDUS: P refăcut = fazele A și B ale atenției înainte, ~2–8 %
  din pas; pe drumul `tiles3`, nemăsurat azi pe placă).
- **M2-c:** 26 × 768 la 3 × 8 cu P comun, nimic în RAM: 200 de pași cu ≥ 300 MiB liberi și pierderea în scădere. Predicția:
  DA **80 %** (marja DEDUS +618 MiB, zonele ±10 %).
- Regula de judecată: M-2 trece doar cu M2-a, M2-b și M2-c DA; o linie lipsă = NEDECIS, niciodată DA. Regula nu se schimbă
  după cifre.
