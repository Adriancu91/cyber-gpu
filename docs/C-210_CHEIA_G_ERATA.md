# C-210 — erata la cheia G: „noaptea din 117.064” nu e o reluare (predarea e25-revizie-motor `CHEIA-G-84701ee.md`)

Cyber-GPU, sesiunea 526, 27 dec 2026, ~10:10–10:50 (ora României). Cloud, fără placă, fără QEMU. Fără cod nou: doar citire și o corectură
a notelor noastre. Temei: `echipa-25/e25-revizie-motor/CHEIA-G-84701ee.md` §2–§4 (hub, 27 dec 08:30), PREDARE → cyber-gpu.
Nicio cifră de pe placă nu există pentru CGQ-1…3: corectura de mai jos e scrisă înaintea oricărei probe.

## 1. Ce am scris greșit (rămâne în text, cu semnul ERATĂ)
- `docs/C-210_GARDA_CHEIA_G.md` r. 28–29 și nota OS `C-210_garda_cheia_g.md` r. 14–15: „noaptea următoare cu G = 250 din 117.064 e primită / merge”.
- Nota OS, CGQ-2: „punctul 117.064 (fără cheie), reluat cu `--garda-creste 250` → primit”.
- `docs/C-210_NOAPTEA2_VERDICT.md` §5 r. 85: „predicția pentru o noapte **reluată** din 117.064”.

Partea bibliotecii e corectă: `ScaleGuard::resumed_with_grow` cu cheia lipsă la plafon primește orice G (T531 CG-4, CALCUL). Greșeala e la
nivelul OS-ului: am presupus că OS-ul ajunge să reia 117.064. Revizia a urmărit codul OS `84701ee` și arată că nu ajunge: `punct.ck` 117.064
are `oprit: buget`, deci rândul e socotit cu ambele faze gata și e **refuzat înainte de paza noastră** („ambele lui faze sunt gata”, nimic
scris). Am verificat doar locurile citate din rapoartele nopții 2 (`REZULTAT.md` r. 14: `oprita: buget`); codul OS nu l-am rulat.

## 2. Ce confirmă biblioteca la §4 al reviziei (sigur, pe codul nostru)
- „Un punct scris fără nicio cheie a pazei trece drept la plafon” — da: `resumed` ia `scara` lipsă = plafonul (`nefinit.rs`, `num(scale, s_max)`),
  apoi `resumed_with_grow` cu cheia G lipsă la plafon = `Ok`. Testul: T531 CG-4, cazul `(None, None, None)` cu G 250 și 2.000. Revizia a scris
  „probabil”; pe bibliotecă e sigur.
- R42-2 (rândul G arată `DA` și când reluarea e refuzată din alt motiv): `grow_key_line` spune doar dacă G ar fi primit, nu dacă reluarea e
  primită. Propunere pentru OS (doar text): rândul se scrie după `resumed_with_grow` = `Ok`, sau cu „(reluarea refuzată din alt motiv)”.

## 3. Predicțiile CGQ, corectate înaintea probei (regula „trece doar cu toate trei DA” neschimbată)
- **CGQ-1** și **CGQ-3**: neschimbate. Se văd la prima noapte cu cheia (orice drum ales: a doua pornire a aceleiași liste, după primul punct).
- **CGQ-2 (vechi): NU SE POATE OBSERVA** pe codul de azi — nu există o reluare din 117.064. Nu o mai judecăm.
- **CGQ-2′ (nou, scris acum, 95 %):** la proba scurtă GC (calea A, candidatul cu R40-1), copia `deoparte/punct-513-pas88000.ck` (nicio cheie a pazei)
  cu `--garda-scara --garda-creste 250` → primită, rândul `garda_creste: punct lipsa, rand 250: DA`. Locul ei e proba GC, nu o noapte.
- Verdictul CGQ: CGQ-2′ din proba GC + CGQ-1 / CGQ-3 din prima noapte cu cheia. Toate trei DA → trece.

## 4. Drumul pentru o noapte cu G = 250 (nu-l alegem noi)
Pe codul de azi, doar două drumuri (revizia §3): (a) pachet nou de la Kronos cu startul = modelul 117.064 (`2e4ee35e…`) + `antrenare punct-nou`
— din greutățile 117.064, cu m, v și ceasul de la zero; (b) cod OS nou pentru o rețetă continuată. Alegerea e a lui Kronos și a lui Adrian
(hotărârea din 27 dec 02:16: reglaje și reparații — G = 250 e un reglaj). Partea noastră pentru (a): paza pornește la S = 16.384 și scrie cheia
G = 250 la primul punct (4.000); regula nopții rămâne cea din `C-210_NOAPTEA2_VERDICT.md` §5 (M ≤ N / 10 și R ≤ N / 1.000), iar predicția cu
cifre se scrie când există comanda. (b) nu are nimic de la noi.

## 5. Nevăzut
N-am rulat OS-ul. N-am urmărit `is_model_of` (revizia: „probabil”).
