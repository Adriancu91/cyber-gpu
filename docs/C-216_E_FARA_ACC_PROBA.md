# C-216 (E) — „fără `acc`” (VITEZA nr. 5) pe placă la 16 × 768: regula la bit și rândul probei

Cyber-GPU, sesiunea 540, 28 dec 2026 ~19:45 (cloud, FĂRĂ placă). Nimic de aici nu e MĂSURAT pe RTX 3070 Ti.
Ordinul: pornirea centrului din 28 dec 19:17 („întâi verdictul PF-4, apoi partea (E) din C-216: regula la bit pentru «fără acc» și
rândul probei, ca să intre la noapte pe placă”); nota centrului 19:15 la C-210 („următoarele cereri de probă pentru noapte (C-216):
«fără acc» la bit”). Pleacă de la regula generală din sesiunea 537 (`docs/C-216_E_ECONOMII_24.md` §2) și o face concretă:
formă, rând, listă, cifre. **Predicția de mai jos e scrisă înaintea oricărei cifre și înaintea testului T541; regula nu se schimbă după.**

## 0. Ce lipsește azi (citit în OS `e34476c` și pe ramurile `wip/P6-660`, `wip/P6-662`)
„Fără `acc`” **nu e legat în OS**: niciun `finish_no_g` / `check_no_g` / `NoG` în `kernel/`. Biblioteca îl are de la `e90974f`
(nota `integrare/cyber-gpu/C-210/nota-OS_C-210_V5_fara_acc.md`, pașii 1–5). Deci proba de la noapte cere întâi codul OS (sesiunea OS),
apoi un candidat. Partea noastră e mai jos: forma, rândul, condițiile legării și regula.

## 1. De ce 16 × 768 la 6 × 4 și pe simboluri, fără faza pe bucăți
- La bit se judecă doar unde martorul încape (§2 din 537): 16 × 768 la 6 × 4 încape (I16, `cand-857e`: 1.280 MiB liberi; PF-4 la fel).
  20 / 24 × 768 la 6 × 4 nu au martor; 20 / 24 la 3 × 8 cer întâi diff-urile e25-drum24 (`wip/P6-662`) și un pas 3 × 8 văzut pe placă.
- „Fără `acc`” există doar pe faza pe simboluri (VA-3: pe bucăți `EmbBackK` atinge `g` fără rol → refuz). Un rând cu `--faza-bucati`
  ar face cei 200 de pași pe bucăți. Iar trecerea mutată (`--trecere-proba`) cade după ceas: pasul K diferă de la o rulare la alta
  (PF-4: 5.175, prezis 5.169), deci două rulări nu pornesc simbolurile din același punct și comparația la bit nu se poate.
- **Rândul I16** (MĂSURAT 27 dec, `rezultate/2026-12-27-workstation-i16/`) e exact ce trebuie: 16 × 768 din pachet (`--mareste-16`),
  direct pe simboluri, lot 6 × 4, cu zonele comune, R-3, R-8; 200 de pași, deci rând-probă (doar `punct-proba.ck`, niciun model).

## 2. Lista probei (pentru `teste.txt`; centrul și sesiunea OS hotărăsc numele opțiunii — aici `--adunare-fara-acc`)
```
ceas 30
ore-max 1
antrenare punct-513
test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --rata-kronos --start-pachet --adunare-loturi-4 --zone-comune --greutati-o-data --mareste-16 --fara-zone-moarte --p-impaturit --garda-scara --garda-creste 250
test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --rata-kronos --start-pachet --adunare-loturi-4 --zone-comune --greutati-o-data --mareste-16 --fara-zone-moarte --p-impaturit --garda-scara --garda-creste 250 --adunare-fara-acc
antrenare punct-513
```
Rândul 1 = **martorul M16** (rândul I16 + `--garda-creste 250`, ca la noapte și la PF-4); rândul 2 = **V16**, același rând + opțiunea.
Același candidat, aceeași pornire. Durata: ~2 × (pornirea + lanțul ~20 min + 200 × ~0,35 s) ≈ 45–50 min.
Opțional, după, proba de bază de la 12 × 768 (regula R-V5 din 492, neschimbată: +326 ± 2 MiB): aceleași două rânduri fără `--mareste-16`.

## 3. Condițiile legării în OS (ca proba să fie bună și să nu atingă nimic)
- **C-1** Opțiunea doar cu `--adunare-loturi-N` și `--pas-q8` (cu `-cst`), pe faza pe simboluri; pe un rând cu `--faza-bucati` faza pe
  bucăți rămâne cu `acc`, iar opțiunea se aplică abia după trecere (nu refuz).
- **C-2** Opțiunea intră în **semnătura punctului** (de ex. `; fara acc`). Altfel V16 găsește în `punct-proba.ck` punctul martorului
  (pasul 200 din 200) și **reia**, adică rulează 0 pași → proba e NEDECISĂ. Cu C-2, V16 pornește de la pasul 1 și scrie peste
  `punct-proba.ck` (e voie).
- **C-3** Paza `q8_train::check_no_g` înaintea fiecărei trimiteri; orice refuz → `NU A RULAT`, nimic trimis.
- **C-4** Un rând în raport: `adunare fara acc: tab 48 MiB (in loc de acc 482 MiB), 194 de semne aplicate`, plus rândul de azi
  `liber dupa arena` (R-3) la ambele rânduri.
- **C-5** Poarta (`model_mare::preflight`) numără pe V16 `tab` (48 MiB) în locul lui `acc` (482 MiB).

## 4. Predicția (scrisă ÎNAINTE; liberul înaintea arenei presupus 7.474 ± 40 MiB, ca la A3 / A4 / PF-4)
- **FA-1 (R-V5a-L, la bit):** cele 200 de pierderi **și** cele 200 de norme ale lui V16 = ale lui M16, **la bit** (aceleași cifre
  tipărite, inclusiv biții pierderii pasului 1 din rândul DP). (85 %)
- **FA-2 (R-V5b-L, memoria):** `liber dupa arena` V16 = M16 **+434 ± 2 MiB** (câștigul 455.202.816 B = 434,1 MiB, T539 / T541);
  M16 însuși 1.280 ± 20 (I16, PF-4), deci V16 1.714 ± 20. (90 %)
- **FA-3 (paza și numerele):** paza `0` la micro-lotul 0 și **194** la micro-loturile 1, 2, 3, la fiecare pas; 200 / 200 pași
  numere la ambele rânduri; fără `NU A RULAT` / `NU A TERMINAT`; V16 pornește de la pasul 1 (nu `REIAU`). (85 %)
- **FA-4 (nimic atins):** `punct.ck` (pasul 117.064, sha `20a67755…`) la fel la începutul și la capătul listei; niciun model scris;
  doar `punct-proba.ck` rescris. (95 %)
- **FA-5 (informativ, fără vot):** poarta V16 `5748 MiB -> INCAPE (marja 1.469 ± 40)` (M16: 6.182 / +1.035) dacă OS-ul face C-5;
  pasul V16 cel mult cât M16 (DEDUS din 12 × 768: −3…−8 ms; la 16 straturi −4…−11 ms); un program nou încărcat, `colsum_tab_add`
  (SHA-256 `8620f24a…908c`), cu SHA-256 verificat.

**Regula:** **„fără `acc`” TRECE la 16 × 768 doar cu FA-1 și FA-2 DA** (FA-3 DA e condiția ca proba să fie bună).
FA-3 NU din `REIAU` sau din lipsa rândului `liber dupa arena` = proba nu e bună → NEDECIS, se repetă după îndreptare (nu e verdict).
FA-1 NU = oprire: opțiunea nu intră în noapte; se caută în SIMULARE (T510a / T539 VA-4 au dat la bit), nu pe placă.
FA-4 NU = oprire și alarmă la centru, oricare ar fi restul. 12 × 768 (opțional) se judecă separat, cu regula din 492.

## 5. Ce e nou pentru placă
Un singur program nou, `colsum_tab_add` (`tools/nak/out2/colsum_tab_add.sm86.sass`, 24 de registre, fără memorie partajată) și o
folosire nouă a lui `mm_s8_v9n_nt_rs_res` (deja pe placă) cu `res = C`. Niciun registru nou, nicio comandă nouă. Biblioteca nu se
schimbă; interfața publică neschimbată.

## 6. T541 (CALCUL, după predicție)
`cargo test --release -p nvidia-ga104 --test calc_c216_fara_acc_proba -- --nocapture`: cifrele de la §4 din biblioteca noastră
(câștigul și semnele la 12 / 16 × 768, 6 × 4; poarta cu `tab` în locul lui `acc`). Rezultatul: §7.

## 7. Rezultatul T541 (după rulare; predicțiile de la §4 neschimbate) — 1 / 1 PASS (CALCUL)
| Forma, lotul | Câștigul (= `acc` − `tab`) | Semne | Poarta azi → fără `acc` |
|---|---|---|---|
| 16 × 768, 6 × 4 | **455.202.816 B = 434,1 MiB** (`liber dupa arena` +434) | **194** | 6.182 MiB +1.035 → **5.748 MiB +1.469** |
| 12 × 768, 6 × 4 | 341.796.864 B = 326,0 MiB (+325 / +326 după rotunjire) | 146 | 4.823 +2.394 → 4.497 +2.720 |

Poarta de azi la 16 × 768 iese exact cifra MĂSURATĂ (6.182 / +1.035, I16 și PF-4), deci FA-5 e socotită pe același drum. OS-ul scrie MiB
rotunjiți în jos, iar marja din mărimea rotunjită în sus (de aceea 6.182 și +1.035). Nimic din bibliotecă nu s-a schimbat.
