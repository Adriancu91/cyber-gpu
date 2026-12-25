# C-210, nota centrului 22:39 (2) — R-3, partea sigură: `dlogits` și `dwide` scoase din arenă

Sesiunea 503 (24 dec 2026, cloud, fără placă). Ordinul: `COMENZI.md` C-210, nota 22:39 punctul (2) — „PREDARE pentru R-3, întâi partea
sigură (dlogits 192 + dwide 36 MiB), cu proba și predicția; partea «probabil» (162 MiB) separat”. Sursele: bugetul nostru
(`docs/C-210_ECONOMIA_MOTORULUI.md` §5, T515) și confruntarea reviziei de motor (`echipa-25/e25-revizie-motor/gata/economie-motor/BUGET-FATA-IN-FATA.md`
§1–§2, Z-1 / Z-2), din hub.

**Etichete:** CALCUL = socoteală pe gazdă; SIMULARE = modelul `gpu-sim`; MĂSURAT = doar de pe placă. Nimic de aici nu a rulat pe RTX 3070 Ti.

## 1. Ce se schimbă (în cuvinte)

- `Plan::with_dead_zones_out(guard)` (oprită implicit, doar adăugată): același plan, fără locul lui `dlogits` (192 MiB la lot 6) și al lui
  `dwide` (36 MiB) în arenă. Zonele de după ele se mută mai jos cu exact cât s-a scos înaintea lor (aceeași ordine, aceleași goluri): o mutare
  pură de adrese. `dlogits` și `dwide` arată acum într-o **fereastră de pază** `[guard, guard + 228 MiB)` pe care OS-ul o lasă **fără pagini**.
- De ce nu „adresa 0”: revizia a arătat (Z-1) că rescrierile capului recunosc eroarea după adresa lui `dlogits`, iar `xent` refuză 0. Adresa
  rămâne un argument al erorii; doar că nu mai are memorie în spate.
- De ce fereastra fără pagini (Z-2): dacă un rând de listă ar rula eroarea veche (`xent`, fără `--pas-q8-cap`) sau drumul GELU nelipit, ar scrie
  192 / 36 MiB. Fără pagini, scrierea dă o eroare a plăcii (canal oprit), nu o suprascriere în tăcere a unei zone vii.
- `dead_zones::check` (Z-2 punctul 3): pe lista **finală** (după toate rescrierile și cu tabelele `-wq`, `-wqa`, `-cst`, `-pmax`), nicio
  constantă și niciun octet de tabel nu numește fereastra, afară de câmpul `dlogits` (cbuf + 0x38) al unei lansări „tăcute”: `xent_o16`,
  `xent_r`, `xent_r3`, `xent_ko16`. Listările NAK ale acestora nu citesc niciodată `c[0x0][0x38]` / `c[0x0][0x3c]`; `xent` le citește
  (r. 248–249 din `tools/nak/out/xent.sm86.txt`). Altfel: lista se refuză, cu QMD-ul, locul și cuvântul.
- Condiția din plan: `with_fused_gelu` (altfel refuz). Condiția din listă (capul pe f16): o verifică `check`, nu planul — așa nu se pot despărți.
- `resident()` păstrează scoaterea (cu aceeași pază). Nicio comandă nouă, niciun program nou, niciun registru; doar adrese.

## 2. Predicțiile T517 (scrise ÎNAINTEA testelor; regula nu se schimbă după cifre)

| # | Ce | Regula | Predicția |
|---|---|---|---|
| R3-1 | arena nopții (12 × 768, lot 6 × 512, lanțul T515) | `bytes()` scade cu exact `dlogits` + `dwide` cu golurile lor: 201 326 848 + 37 748 992 = 239 075 840 octeți (228,0005 MiB) | DA, 95 % |
| R3-2 | lista finală a nopții, azi față de R-3 (zonele de după arenă puse la aceeași adresă la amândouă) | aceleași 487 QMD-uri, aceleași programe în aceeași ordine; fiecare cuvânt de 64 de biți (aliniat la 8) care diferă, în zonă și în tabele, e o adresă din arenă mutată de `mv`; singurul cuvânt care ajunge în fereastră e cbuf + 0x38 al erorii | DA, 85 % (risc: câmpuri lo / hi separate sau nealiniate la 8) |
| R3-3 | `check` pe lista R-3 cu `quiet = [xent_o16]` | trece; `quiet` = 1; 487 QMD-uri | DA, 90 % |
| R3-4 | refuzurile | fără `with_fused_gelu`; paza 0 / nealiniată; fereastra peste arenă; de două ori; `check` cu `quiet = []` → `Qmd` la eroare, cbuf + 0x38; un cuvânt de tabel în `dwide` → `Table` | toate DA, 95 % |
| R3-5 | listările NAK | `xent_o16`, `xent_r`, `xent_r3`, `xent_ko16`: zero `c[0x0][0x38]` / `c[0x0][0x3c]`; `xent`: cel puțin unul | DA, 95 % |
| R3-6 | `resident()` înainte și după | aceeași pază, aceeași economie, aceleași adrese în ambele ordini | DA, 85 % |
| R3-7 | SIMULARE, pasul mixt cu adunare (harnașamentul T504, MINI 3 × 64, lot 2 × 32, `with_fused_gelu`), n = 4, 2 pași; starea pe placă și v în RAM | R-3 = fără R-3 la bit: pierderi, norme, greutăți, `acc`, m, v; arena mai mică cu `dlogits` + `dwide` | DA, 90 % |
| R3-8 | SIMULARE, aceeași rulare | lista acestui harnașament are eroarea veche `xent` (scrie `dlogits`): `check` cu `quiet = []` o refuză — exact cazul Z-2 pe care paza îl prinde | DA, 90 % |

## 3. Proba pe placă propusă (pentru sesiunea OS și centru; nimic pornit de noi)

Rândul: rândul **Z / O cu rată fixă** al centrului (ordinea 22:39, punctul 1: dovada la bit pe 200 de pași, 6 × 4) + cuvântul OS propus
`--fara-zone-moarte` (numele îl alege OS-ul), față de același rând fără el. OS-ul: `with_dead_zones_out(guard)` după `with_fused_gelu`, fereastra
`dead_zones().window()` rezervată în spațiul de adrese și **nemapată**, `dead_zones::check` pe lista finală înaintea pasului 1 (refuz = rândul
nu pornește, nimic trimis). Nou pentru placă: nimic (aceleași programe, aceleași comenzi; o adresă nemapată într-un câmp necitit).

**Predicția (scrisă acum, înaintea oricărei cifre):** 6 × 4, 200 de pași, față de rândul fără cuvânt:
- R3a-1: pierderile și normele la bit (95 %);
- R3a-2: liberul plăcii MĂSURAT +228 ± 4 MiB (85 %; OS-ul rotunjește zonele la MiB);
- R3a-3: pasul ±1 % (90 %, informativ).
**Trece doar cu R3a-1 și R3a-2 DA.** Dacă `check` refuză lista OS-ului: nu e o abatere a probei, ci paza care lucrează — rândul refuzului în raport.

## 4. Ce rămâne „probabil” (separat, nefăcut azi)

Ciornele drumului înapoi (162 MiB) în locul lui `logits` (mort după comanda 115, ele încep la 117): cere ca OS-ul să nu citească `logits` la
antrenare (revizia: `git grep` nu găsește, o singură căutare) și Z-3 (micro-lotul următor rescrie `logits` după ce ciornele s-au terminat).
`hf` (9 MiB): probabil. Le propunem după verdictul R3a.

## 5. Rezultatul T517

Rulat în sesiunea 503 (`tests/calc_c210_r3_zone_moarte.rs` T517a/b, CALCUL; `tests/sim_c210_m2_p_comun.rs` T517c, SIMULARE). **7 DA, 1 NU la literă.**

| # | Rezultat | Verdict |
|---|---|---|
| R3-1 | arena 4 689,9500 → 4 461,9495 MiB: −239 075 840 octeți = 228,0005 MiB (`dlogits` 201 326 848 + `dwide` 37 748 992) | **DA** |
| R3-2 | 487 QMD-uri, aceleași programe; cuvinte mutate: 378 în zonă, 72 în tabele, toate după mutare. În fereastră: **2 cuvinte**, nu 1 — cbuf + 0x38 al erorii (QMD 115) și `src`-ul copiei f16 pe care `v10_xent16` a scos-o din listă (cbuf-ul ei rămas în zonă la 0x85200, QMD-ul ei la 0x85300, netrimis) | **NU la literă** (regula spunea „singurul”); fondul (mutare pură, aceleași programe) DA. Octeții rămași nu sunt trimiși plăcii: nicio lansare a listei finale nu-i numește |
| R3-3 | `check`: 487 QMD-uri, 807 424 octeți de constante, 15 424 de tabel, 1 lansare tăcută | **DA** |
| R3-4 | toate cele 9 refuzuri (fără GELU lipit, paza 0 / nealiniată, peste arenă, sub arenă, de două ori, eroarea netăcută la 0x38 → `Qmd`, tabel cu `dwide` → `Table`, QMD în afara zonei → `Outside`) | **DA** |
| R3-5 | `xent_o16`, `xent_r`, `xent_r3`, `xent_ko16`: 0 citiri `c[0x0][0x38]` / `c[0x0][0x3c]`; `xent`: 2 | **DA** |
| R3-6 | `resident()` înainte = după (aceleași adrese, aceeași pază), economia 228,0005 MiB | **DA** |
| R3-7 | MINI: arena −4 260 352 octeți (= `dlogits` 4 194 560 + `dwide` 65 792); n = 4, 2 pași: la bit (pierderi 9,6758 / 9,714764, norme, greutăți, `acc`, m, v), starea pe placă și v în RAM | **DA** (SIMULARE) |
| R3-8 | lista harnașamentului (eroarea veche `xent`): `check` refuză QMD 33, cbuf + 0x38 = paza | **DA** |

Ce învățăm din R3-2: `check` se uită doar la constantele lansărilor trimise (corect: restul zonei nu se execută); o scanare a zonei întregi ar
fi refuzat lista nopții din pricina copiei scoase. Nimic de schimbat în cod; la proba pe placă contează R3a-1…R3a-3.

## 6. Sesiunea 505 (25 dec 2026): PREDAREA e25-revizie-motor `R3-LEGAT-OS.md`

Citită la `d52979c` (Cyber-GPU) și la OS `017a301b` (P6-613), doar citire în OS.
- **Observația „mică” (§2, sigur) — îndreptată la noi.** `with_dead_zones_out` muta adresele presupunând `dlogits` sub `dwide`, fără să verifice.
  Acum cere și `loss_rows <= dtmp` (deci toată zona `dlogits` sub `dwide`); altfel refuz „arena nu are asezarea asteptata”, nimic mutat.
  `build_cap` le pune deja așa: pe drumul bun nimic schimbat (T517 R3-1…R3-6 aceleași cifre, 228,0005 MiB). Caz nou în T517b: „dwide sub dlogits” → refuz
  (DA; fără îndreptare testul pică — verificat). PROCESOR.
- **§3 (suma deplasărilor f32 pe noapte):** se potrivește cu verdictul nostru (`docs/C-210_NAN_VERDICT_A.md`, sesiunea 504): suma e plasa, nu pricina.
  Nimic de schimbat.
- **L-1 / L-2 (verificarea la o rulare reluată, a doua verificare după pasul 1):** sunt în codul OS-ului (`gpu_i14.rs`), nu la noi. Biblioteca dă
  `dead_zones::check` pe orice listă primită; când și de câte ori se cheamă hotărăște OS-ul. Observația noastră pentru OS:
  `integration/cyber-universe/C-210_R3_zone_moarte.md` §„Sesiunea 505”.
- **L-3 (R-3 refuzat în faza pe bucăți):** adevărat — `with_dead_zones_out` e scris și probat doar pe planul nopții întreg, nu pe planurile de bucăți.
  R-3 pe bucăți ar fi o sarcină nouă a noastră; **n-o începem fără nota centrului** (coada primește doar ce vine dintr-o comandă sau un verdict).
