# C-210 — noaptea a doua (A2 reluată din 88.000, `cand-857a` / OS `bffcfc2`): VERDICTUL față de predicție, vârful și urcarea pazei

Sesiunea 521 (26 dec 2026, 18:10 ora României, cloud, fără placă). Cerută de nota centrului C-210 din 26 dec 17:10
(„Cyber-GPU: verdictul față de predicție; de ce a fost nevoie de 2.048 (cât de departe e vârful) și dacă urcarea în 2.000
de pași pe treaptă poate fi mai scurtă fără risc”).

**Cifrele de pe placă** (MĂSURAT de centru, citite de noi): `rezultate/2026-12-26-workstation-noaptea2/REZULTAT.md` și
raportul pe rânduri `rezultate/os-automat/2026-12-26/ciclu-auto-20261226-1704.txt`. **Predicția** a fost scrisă înainte,
la 16:10 (`predictie_C-210_noaptea2_refaceri.md`, `cyber-gpu` `0f1196f`); regulile ei nu se schimbă aici.
Partea a doua (§3–§4) e CALCUL pe biblioteca noastră (`ScaleGuard`, testul T529) — nimic nou nu a rulat pe placă.

## 1. Verdictul N2-1 … N2-6 (regulile din 16:10, neschimbate)
| # | Predicția (prob.) | Ce a ieșit pe placă | Verdict |
|---|---|---|---|
| N2-1 | 88.001…97.297 identici cu proba pazei (80 %) | `compara_pas_lung.py` martor `ciclu-auto-20261226-0354.txt`, proba `…-1704.txt`, `--de-la 88001 --pana-la 97297`: **92 de rânduri comune (88.100…97.200), 92 identice, 0 diferite → `REZULTAT: IDENTICE`** (la a șasea zecimală, cum scrie OS-ul) | **DA** |
| N2-2 | o singură depășire până la 97.297: la 90.290, 3 refaceri (8.192 NaN, 4.096 NaN, 2.048 bun) (85 %) | rândurile 455–460: 90.290 refăcut la 8.192 (NaN), 4.096 (NaN), 2.048 (bun); pierderea 2,7153902 la toate încercările; nicio altă refacere | **DA** |
| N2-3 | S urcă la 4.096 / 8.192 / 16.384 după 92.289 / 94.289 / 96.289 (85 %) | rândurile 461, 463, 465: exact acești pași | **DA** |
| N2-4 | după 97.297: 0, 1 sau 2 pași cu refacere (cel mai probabil 1) (65 %) | **0** (rândul de la capăt: `pasi sariti 3 (la rand acum 0); 20775 pasi buni`) | **DA** (în bandă; „cel mai probabil 1” n-a ieșit — 0 e capătul de jos) |
| N2-5 | niciun `Stop`, ≤ 10 refaceri, toate numere (90 %) | 3 refaceri, niciun `Stop`; `toate pierderile si normele numere: DA`; oprită **la buget** după 117.064 | **DA** |
| N2-6 | (informativ) depășirile noi tot în straturile 0–1 (60 %) | nu a fost nicio depășire nouă | **NEDECIS** (nimic de judecat) |

**5 DA, 1 NEDECIS, 0 NU.** Totalul refacerilor: 3 (prezis: 3, cel mai probabil 4–6).

Pe lângă (din aceleași rânduri, pentru predările deschise): **R8N-3** (`p-impaturit: DA, rescrise 12/12/12`, niciun
`R-8 REFUZAT`) → acum **DA** pe un rând care a ajuns la capăt (116.292 de liste finale). R8N-1 rămâne NEDECIS (rândul
de noapte n-are pereche fără R-8; arena: −396.361.728 octeți = **−378,0000 MiB**, cât am socotit). R8N-4 (informativ):
pasul nopții 272,5 → 271,95 ms, adică **la fel ca A2 (~273 ms)** — cei +3,3 % din P626b erau ai rândului de probă cu
`--nefinit-unde`, nu ai nopții. FS-3 (biblioteca `cb9f0e6`): **NEDECIS** — `bffcfc2` e legat încă de `b6f38fa`.

## 2. De ce a fost nevoie de 2.048 (cât de departe e vârful)
- Biții sunt identici cu proba pazei până la 97.297 (N2-1), deci pasul 90.290 e **același pas** ca în proba pazei și în
  A2: același vârf, aceeași bandă (T526 V3, CALCUL): pasul pică la S dacă vârf · S > 65.504 (cel mai mare f16).
  A picat la 4.096 → vârful > 65.504 / 4.096 = **15,99**; a trecut la 2.048 → vârful ≤ 65.504 / 2.048 = **31,98**.
  La plafonul 16.384 asta înseamnă **de 4× până la 8× peste ce încape în f16** (3 înjumătățiri). Podeaua 1.024 acoperă
  un vârf până la 63,97, de 2× peste marginea de sus a acestui pas.
- **Cât de rar e (MĂSURAT):** la S = 16.384 nicio depășire în A2 de la pasul 1 la 90.289, niciuna în noaptea 2 după
  96.290 (20.775 de pași buni la plafon). Adică **un singur pas din ~111.000** de pași la plafon a avut un vârf peste 4
  (în unitățile nescalate). Proba (b) (S = 8.192 din 88.001, alte greutăți) n-a avut niciunul în 9.927 de pași.
- **Ce fel de vârf (DEDUS, din proba (a) și din P626b):** în stratul 1, atenția (`straturi.1.atentie.in_proj_bias`,
  capul 10, coloanele q 64 / k 64 / v 1) — forma „dS × intrarea” din atenția înapoi, un singur lot care face o
  distribuție de atenție foarte ascuțită. E un **vârf izolat**, nu o stare care ține: pașii 90.291…96.289 au mers la
  S mai mic fără nicio depășire, iar după revenirea la plafon încă 20.775 de pași.
- Ce **nu** știm: vârful pașilor buni (OS-ul nu-l scrie), deci nici dacă 90.291 ar fi trecut deja la 16.384.

## 3. Se poate urca mai repede? (CALCUL, T529)
- **Cât costă o depășire în regula lui Kronos:** cu creșterea după G pași buni, o depășire care coboară k trepte ține
  S sub plafon **k · G** pași. Aici k = 3: cu G = 2.000 → **M = 6.000** (> N / 10 = 2.906 → noaptea „informativă”).
  Ca o singură depășire de 3 trepte să încapă în M ≤ N / 10 la N = 29.064: **G ≤ 968**.
- **Riscul unei urcări mai scurte e doar de timp, nu de greutăți.** Dacă S urcă prea devreme și vârful e încă acolo,
  paza reface pasul (w, m, v și pasul AdamW neatinse, ~0,25–0,30 s pe refacere; MĂSURAT: 249 / 296 / 303 ms) și coboară
  iar. Pe greutăți nu ajunge nimic stricat. Riscul invers e cel nemăsurat: pașii la S mic (2.048 = de 8× sub plafon)
  pierd în f16 valorile mici ale gradientului — **cu cât stă mai puțin acolo, cu atât mai bine**.
- **Câte refaceri în plus ar aduce o urcare scurtă (DEDUS din rata de mai sus):** ~1 vârf peste 4 la ~111.000 de pași;
  pragurile intermediare (peste 8 la 4.096, peste 16 la 8.192) sunt și mai rare. Pe 3 · G pași de urcare, șansa unei
  depășiri în plus e cel mult ~3G / 111.000: **~0,7 % la G = 250**, ~1,4 % la 500. Și atunci costul e 1 refacere.
- **Cel mai rău caz** (vârful ar rămâne mare zeci de mii de pași): cu G mic paza ar reface cam un pas la fiecare G
  (R ≈ N / G); dar atunci și M ≈ N, deci noaptea ar pica regula lui Kronos oricum, și cu G = 2.000. Paza nu se strică:
  contorul „la rând” se golește la fiecare pas bun, deci un `Stop` cere tot 5 pași răi la rând.
- **Propunerea (hotărăsc Kronos / Adrian):** **G = 250** (M = 750 pe o depășire de 3 trepte; încap ~3 astfel de
  evenimente pe o noapte de 29.000 de pași în M ≤ N / 10, și 29 în R ≤ N / 1.000). Varianta prudentă: G = 500
  (M = 1.500; un eveniment încape, două nu). Plafonul 16.384, podeaua 1.024 și `Stop` după 4 la rând rămân.
- **Biblioteca nu se schimbă:** `ScaleGuard::new(s_max, s_min, grow_after, max_skips)` primește deja G. Schimbarea e în
  OS (azi `ScaleGuard::proposed`, adică `GROW_AFTER` = 2.000): un G ales pe rândul nopții, oprit implicit (fără el, 2.000).
- **Atenție la reluare (GR-3, CALCUL în T529):** `ScaleGuard::resumed` refuză un punct scris **sub plafon** cu
  `garda_buni ≥ G`. Un punct scris cu G = 2.000 în timpul urcării (ex. pasul 92.000: scara 2.048, `garda_buni` 1.711)
  e **refuzat** la reluare cu G = 250 — corect (altfel S ar fi trebuit să fi crescut deja). Punctul de azi, 117.064, e
  **la plafon** (16.384 / 20.775 / 3) → se reia fără refuz cu orice G. Deci G se schimbă doar la o reluare dintr-un punct
  aflat la plafon (sau la o rulare nouă).

## 4. Predicțiile pentru T529 (scrise ÎNAINTE de rularea testului)
| # | Ce verifică (CALCUL, doar procesorul) | Predicția |
|---|---|---|
| W1 | paza din bibliotecă, G = 2.000, pe șirul nopții (88.001…117.064, NaN doar la 90.290 de 3 ori) | schimbările lui S la 92.289 / 94.289 / 96.289; cheile la punctele 92.000 = (2048, 1711, 3), 96.000 = (8192, 1711, 3), 100.000 = (16384, 3711, 3), 117.064 = (16384, 20775, 3); M = 6.000; rândul de capăt `pasi sariti 3 (la rand acum 0); 20775 pasi buni` |
| W2 | M = k · G pentru o depășire de 3 trepte, pe G ∈ {2.000, 1.000, 500, 250, 100} | 6.000 / 3.000 / 1.500 / 750 / 300; M ≤ ⌊29.064 / 10⌋ = 2.906 doar pentru G ≤ 968 (500, 250, 100 DA; 1.000, 2.000 NU) |
| W3 | același șir cu G = 250 | S la 4.096 / 8.192 / 16.384 după 90.539 / 90.789 / 91.039; M = 750; capătul `pasi sariti 3`, 26.025 pași buni |
| W4 | reluarea cu G = 250 | punctul 92.000 (2048, 1711, 3) → refuzat; punctul 117.064 (16384, 20775, 3) → primit, S = 16.384 |

**Rezultatul T529 (4/4 PASS, CALCUL):** W1 DA, W2 DA, W3 DA, W4 DA — toate cifrele exact cele prezise. (Prima rulare a
picat la W3 doar pe textul căutat în rând — scrisesem greșit „20775 pasi buni (creste…”, fără „de la ultima schimbare”;
cifrele 26.025 / 250 erau cele prezise; am corectat textul căutat, nu cifrele.) fmt, clippy `-D warnings` pe `nvidia-ga104`.

## 5. Ce urmează
- Pentru OS (notă: `integration/cyber-universe/C-210_garda_urcarea.md`; copia în hub `integrare/cyber-gpu/C-210/nota-OS_C-210_garda_urcarea.md`): G ales pe rândul nopții, oprit implicit.
- Pentru Kronos (S248 / regula lui): M = k · G; cu G = 250 o depășire ca aceasta costă 750 de pași sub plafon, nu 6.000.
- Predicția pentru o noapte reluată din 117.064 cu G = 250 se scrie când există comanda; regula: M ≤ N / 10 și R ≤ N / 1.000.
  **ERATĂ 27 dec:** nu e o reluare (117.064 e oprit la buget); e o noapte nouă din greutățile 117.064 (pachet nou + `punct-nou`) — `C-210_CHEIA_G_ERATA.md` §4. Regula rămâne.
