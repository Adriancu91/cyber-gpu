# C-210 — cheia G a pazei în punct (predarea e25-revizie-motor `GARDA-CRESTE-71eb14a.md` §4) + ce înseamnă §1 pentru proba GC

Cyber-GPU, sesiunea 523 (27 dec 2026, ~00:20, cloud, fără placă). Temei: „da”-ul lui Adrian din 26 dec 20:52 (G = 250, opțiune
oprită implicit) și predarea `PREDARE → centru (→ cyber-gpu, → cyber-universe)` din `stare/e25-revizie-motor.md` (sesiunea 43, 23:29).
Nimic de aici nu e MĂSURAT pe placă. Predicțiile CG-1…CG-6 sunt scrise ÎNAINTEA testului T531; regula nu se schimbă după.

## 1. Proba scurtă GC: lista din `C-210_GARDA_CRESTE_PROBA.md` §1 NU rulează pe discul de azi (luat de la revizie)
Revizia a urmărit codul OS `71eb14a`: `punct-513/punct.ck` e acum pasul 117.064 („oprita: buget”, `20a67755…`), copia 88.000
stă în `deoparte/` și e doar verificată, niciodată citită ca start → rândul iese la refuzul R10-1 înaintea primului pas, nimic scris.
Am greșit în §1 al notei noastre: am presupus că `punct.ck` e încă 88.000 (cum era la `cand-834i`). **Predicțiile GC-1…GC-5 și regula
rămân neschimbate** (nicio cifră nu s-a văzut); se schimbă doar **de unde pornește** rândul:
- **calea A (o susținem și noi):** un cuvânt nou în OS, doar cu `--nefinit-unde`, care citește punctul din `deoparte/punct-513-pas88000.ck`;
  atunci „sha256 al punctului la început `e01eb2b4…`” din GC-3 e chiar suma copiei citite — rămâne valabil cuvânt cu cuvânt;
- calea B (copierea de mână a lui 88.000 peste 117.064) **nu** o recomandăm: cât stă acolo, un rând de noapte care scrie îl reia și scrie peste;
- semnul pentru centru: dacă primul `antrenare punct-513` din listă arată 117.064, rândul pazei va fi refuzat — nu se pornește.
Codul pentru calea A e al OS-ului (noi nu scriem în `cyber-universe`); biblioteca nu are nimic de adăugat pentru ea.

## 2. Cheia G (§4 al reviziei): ce lipsea
Punctul ține 3 chei ale pazei (`scara`, `garda_buni`, `garda_refaceri`); G nu. `ScaleGuard::resumed` ia G din rândul care reia.
Un punct scris cu G = 250 și reluat de un rând **fără** `--garda-creste` e primit în tăcere cu G = 2.000 → comparația A / B a lui Kronos
s-ar strica fără niciun cuvânt.

## 3. Ce adăugăm (doar adăugat; `meta` și `resumed` rămân la octet; nimic nou pentru placă — totul pe procesor, la punct)
- `META_GROW = "garda_creste"`; `ScaleGuard::meta_with_grow()` → cele 3 chei de azi (aceiași octeți) + `garda_creste` = G.
- `ScaleGuard::resumed_with_grow(base, scale, good, redos, grow)`:
  - cheia există și = G-ul rândului → exact ce dă `resumed` azi;
  - cheia există și ≠ G-ul rândului → **refuzat**, la orice S (și la plafon), înaintea primului pas, cu ambele valori în motiv;
  - cheia lipsește (punctele de azi: 88.000, 117.064) → la plafon: ca `resumed` (orice G: la plafon G n-a intrat încă în nicio
    socoteală; deci noaptea următoare cu G = 250 din 117.064 e primită — **ERATĂ 27 dec: adevărat doar în bibliotecă; în OS nu există o reluare din 117.064, `C-210_CHEIA_G_ERATA.md`**); **sub plafon** cu G-ul rândului ≠ 2.000 → refuzat (nu se știe
    cu ce G a fost scris; până la P6-633 era 2.000), sub plafon cu 2.000 → ca `resumed` azi;
  - cheia nu e număr, e 0 sau nu e în 100 … 2.000 (marginile lui `--garda-creste` din P6-633) → refuzat.
- `grow_key_line(key, g)` → rândul raportului `garda_creste: punct <N|lipsa>, rand <G>: DA|NU`.
Pentru OS: la scriere `meta_with_grow` în locul lui `meta`, la reluare `resumed_with_grow` în locul lui `resumed`; nimic altceva.
Punctele vechi rămân bune; un punct nou (cu 4 chei) citit de un OS vechi: cheia în plus e ignorată (OS citește cheile după nume).

## 4. Predicțiile (CALCUL, T531, `crates/nvidia-ga104/tests/calc_c210_garda_cheia_g.rs`) și regula
| # | Ce | Predicția |
|---|---|---|
| CG-1 | `meta_with_grow` = cele 3 perechi ale lui `meta` la octet + `("garda_creste","250")`; refuzat în mijlocul unei refaceri, ca `meta` | DA, 97 % |
| CG-2 | cheia = G-ul rândului → aceeași pază (struct egal) ca `resumed`, pe 4 stări: plafon / sub plafon, G 250 / 2.000 | DA, 95 % |
| CG-3 | cheia 250, rândul 2.000 (fără `--garda-creste`) → refuzat și la plafon, și sub plafon; invers (2.000 / 250) la fel | DA, 95 % |
| CG-4 | cheia lipsă: 88.000 și 117.064 (la plafon, `garda_buni` mare) primite cu G 250 și cu G 2.000; sub plafon (S 4.096, buni 100) primit cu 2.000, refuzat cu 250 | DA, 92 % |
| CG-5 | cheia `abc`, `0`, `99`, `2001` → refuzate; `100` și `2000` primite (cu rândul la fel) | DA, 95 % |
| CG-6 | dus-întors: șirul probei pazei cu G 250 oprit după 90.600 (S 4.096, sub plafon, 61 buni), punct cu 4 chei, reluat cu G 250 → aceleași S până la 97.297 ca rularea neîntreruptă; reluat cu 2.000 → refuzat | DA, 93 % |

**Regula:** T531 trece doar cu CG-1…CG-6 DA; un NU se notează și se repară înaintea notei OS. Toate sunt CALCUL pe gazdă (funcții
fără model de placă), nu SIMULARE și nu MĂSURAT.
