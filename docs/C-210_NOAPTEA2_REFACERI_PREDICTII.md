# C-210 — noaptea a doua (A2 reluată din 88.000, `cand-857a` / `bffcfc2`): câte refaceri ale pazei și la ce pași — PREDICȚIA

Sesiunea 520 (26 dec 2026, ~16:10 ora României, cloud, fără placă). Cerută de nota centrului C-210 din 26 dec 14:36
(„Cyber-GPU: predicția pentru noapte (câte refaceri, la ce pași) scrisă acum, înaintea raportului”).
**Scrisă înainte de raportul nopții** (la 16:07 în hub nu există niciun rezultat al nopții 2). Regulile de mai jos nu se schimbă după cifre.

Totul aici e DEDUS din probe deja citite; nimic nou nu a rulat. Nou pentru placă: nimic.

## 1. Pe ce se sprijină
- **Proba pazei** (`cand-834i`, 26 dec 02:53–03:55, `verdict_C-210_garda_G1G4.md`): din 88.000, la S = 16.384, cu `--garda-scara`
  (plafon 16.384, podea 1.024, creștere după 2.000 de pași buni): o singură depășire în 88.001…97.297, la **90.290**, cu **3 refaceri**
  (8.192 NaN, 4.096 NaN, 2.048 bun); apoi S urcă înapoi: 4.096 după 92.289, 8.192 după 94.289, 16.384 după 96.289; la capăt
  `pasi sariti 3 (la rand acum 0); 1008 pasi buni`. T526 V1 a refăcut exact acest șir din bibliotecă.
- **Economiile nu schimbă biții:** R8P-1 DA (`--p-impaturit`, aceeași RP-1), P624-1 DA (paza pe două locuri, aceeași RP-1, fără NaN),
  P626b (economiile, fără pază): 89.000 → 2,5463 / 0,4638 și NaN la același pas 90.290 pe aceeași greutate — la fel ca proba pazei
  (89.000: 2,5463). Deci rândul nopții vede, cel puțin până la 97.297, **aceleași** greutăți ca proba pazei.
- **După 97.297 nu avem nicio cifră:** acolo e teren nou. Singura rată măsurată: 1 depășire la S = 16.384 în 9.297 de pași (88.001–97.297);
  în A2 (S fix 16.384) niciuna de la 88.000 până la 90.290. Vârful de la 90.290 a fost de 4×–8× peste plafonul f16.

## 2. Predicțiile și regulile (scrise ÎNAINTE)
| # | Predicția | Regula după care se judecă | Prob. |
|---|---|---|---|
| N2-1 | 88.001 … 97.297 identici cu proba pazei | `compara_pas_lung.py` cu martorul `rezultate/os-automat/2026-12-26/ciclu-auto-20261226-0354.txt` pe rândurile comune → `REZULTAT: IDENTICE` | 80 % |
| N2-2 | Prima depășire: la **90.290**, **3 refaceri** (8.192 NaN, 4.096 NaN, 2.048 bun); **nicio altă refacere** în 88.001 … 97.297 | rândurile pazei din raport (pasul, S-ul încercat, NaN / bun) | 85 % |
| N2-3 | S urcă înapoi ca la probă: 4.096 după 92.289, 8.192 după 94.289, 16.384 după 96.289 | rândurile de schimbare a lui S, dacă OS-ul le scrie; altfel NEDECIS (nu se judecă din rândul de la capăt) | 85 % |
| N2-4 | După 97.297 până la capăt: **0, 1 sau 2** pași cu refacere (cel mai probabil **1**, cu 1–3 refaceri); pasul lor nu-l pot spune | numărul de pași distincți cu cel puțin o refacere, după 97.297 | 65 % |
| N2-5 | Niciun `Stop` (nicio a cincea refacere la rând); **cel mult 10 refaceri** în toată noaptea; la capăt pierderile și normele toate numere | rândul de la capăt al pazei (`pasi sariti N`) + `toate pierderile si normele numere: DA`; oprirea doar de `ore-max` / ceas, nu de NaN | 90 % |
| N2-6 | (informativ) Orice depășire nouă e tot în straturile 0–1, atenția (`in_proj_bias`) | rândul `nefinit` / primul strat, dacă e scris; altfel NEDECIS | 60 % |

Totalul așteptat al refacerilor în noapte (pentru citire, nu regulă nouă): **3** (dacă N2-4 iese 0), cel mai probabil **4–6**.

## 3. De ce așa (pe scurt)
- N2-1…3: aceleași greutăți + aceeași pază (în bibliotecă, verificată de T526 pe șirul de pe placă) → același șir. Riscul (cele 15–20 %):
  pe rândul nopții pasul următor se pregătește după verdictul celui dinainte; dacă OS-ul ar trimite totuși ceva din pasul 90.291 înaintea
  verdictului pe 90.290, s-ar vedea aici (N2-1 NU după 90.290).
- N2-4: cu rata măsurată (~1 depășire la ~9.300 de pași) și ~11.000–13.000 de pași după 97.297 (capătul ~108–110 mii, după centru),
  media e ~1,2 → 0…2 ar ieși ~88 % dacă depășirile ar fi întâmplătoare. Le dau doar 65 %, pentru că vârful crește odată cu antrenarea
  (la 90.290 deja de 4×–8× peste plafon) și depășirile pot veni grămadă.
- N2-5: podeaua 1.024 acoperă un vârf de ~64 (de 2× mai mare decât cel de la 90.290); un `Stop` ar cere un vârf încă o dată mai mare.

## 4. Ce urmează după raport
Dacă paza lucrează des (N2-4 NU, în sus): reparația țintită **B** (`verdict_C-210_P624_noaptea2.md` §4), doar la cerere. Dacă N2-1 NU:
caut unde se despart rândurile (primul rând de 100 de pași diferit) înainte de orice altceva.
