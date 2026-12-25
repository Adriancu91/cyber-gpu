# C-210, predarea reviziei de motor `GARDA-GR-CITIRE.md` — GG-1…GG-5 (+ RP-7) pentru legarea `--garda-scara`

Sesiunea Cyber-GPU 509, 25 dec 2026, 16:12– (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă), SIMULARE (`gpu-sim`), PROCESOR (test pe gazdă, fără modelul plăcii), CITIT (cod citit), CALCUL.
Ce am citit: hub `echipa-25/e25-revizie-motor/gata/economie-motor/GARDA-GR-CITIRE.md` (sesiunea 30 a reviziei, §3 GG-1…GG-5) și
`PROBA-MZO-R3.md` §4 RP-7; biblioteca noastră `nefinit.rs` @ `58ec899`. Rândurile OS sunt cele citate de revizie (OS `738dd068`); nu scriu în OS.
Predicțiile de la §3 sunt scrise **înaintea** codului și a testului T521; regulile nu se schimbă după cifre.

## 1. Ce e al nostru
| # | Ce spune revizia | Al cui | Ce fac aici |
|---|---|---|---|
| GG-1 | S intră în OS și în liste (`step_mixed_*accum(…, scale, …)`) și în `check_clip(&ml, scale)`; cu paza, dacă doar cuvântul urmează S, pasul „refăcut” are gradientul de 2× prea mare, iar `confirm` / `require` trec | bibliotecă (verificarea) + OS (legarea) | `ScaleGuard::require_step_scales(&word, s_liste, s_clip)`: refuz dacă S-ul listelor, al tăierii sau al cuvântului confirmat nu e `guard.s` |
| GG-2 | la o schimbare a lui S se rescrie doar cuvântul lui `plan0`; adresa citirii înapoi nu e legată de plan | bibliotecă + nota OS | `InvScaleWord::confirm_at(&acc, &plan0, adresa, octeții, s)`: refuză o adresă care nu e `plan0.res + 16` (cuvântul unei zone de micro-lot) |
| GG-3 | „citește 4 octeți” nu spune prin ce: fereastra procesorului arată doar că octeții au ajuns în fereastră | OS | doar în nota OS: citirea înapoi prin copia plăcii (ca `locate`) |
| GG-4 | un punct scris cu paza la S = 8 192 e primit fără mesaj de o rulare **fără** `--garda-scara`, care merge la 16 384 | bibliotecă + OS | `scale_key_without_guard(cheia, s_rulare)`: cheia `scara` diferită de S-ul rulării (sau nu număr) → refuz cu mesaj |
| GG-5 | `--scara-513 8192 --garda-scara` în același rând: paza de la 16 384, listele de la 8 192 | bibliotecă + OS | aleg **a doua** variantă a reviziei: `guard_start(scara_513)` = paza cu plafonul = S-ul lui `--scara-513` (16 384 fără opțiune); un S nevalid refuzat ca `probe_scale`. Motiv: listele, cuvântul și paza pornesc de la același S, iar GG-1 rămâne adevărat de la primul pas |
| RP-7 | pe loturile sintetice cu `--start-pachet`, `start_513_ok` dă „NU TRECE” fals (11,437 > ln V × 1,02) | cod OS | doar în nota OS; la citirea rapoartelor noastre verdictul #513 se ia din RP-1, `200 / 200 … DA` și NaN (cum face deja revizia) |

Totul e **doar adăugat**, oprit implicit (nimic nu se folosește fără `--garda-scara`); interfața veche neatinsă.

## 2. Bucățile noi (în cuvinte)
- **`ScaleGuard::require_step_scales(&self, word, list_s, clip_s)`** — înaintea trimiterii unui pas: `list_s == guard.s`, `clip_s == guard.s`
  și `word.require(guard.s)`. Fiecare nepotrivire are mesajul ei (listele / tăierea / cuvântul).
- **`InvScaleWord::confirm_at(acc, plan, at, read_back, s)`** — `at` trebuie să fie `plan.res + RES_INV_SCALE`; altfel refuz și cuvântul rămâne
  neconfirmat; apoi `confirm`.
- **`scale_key_without_guard(key, run_s)`** — fără pază: cheie lipsă → bine (punctele vechi); cheie = S-ul rulării → bine; altfel refuz.
- **`guard_start(scale_513)`** — `None` → `ScaleGuard::proposed(LOSS_SCALE_513)`; `Some(s)` → `probe_scale(s)?`, apoi `proposed(s)`.

## 3. Predicțiile T521 (PROCESOR, scrise înainte)
Fiecare rând trece doar dacă se vede exact ce scrie.
| # | Ce | Predicția | Încredere |
|---|---|---|---|
| GG1-a | paza la 16 384, cuvânt confirmat la 16 384, listele și tăierea la 16 384 | `Ok` | 99 % |
| GG1-b | după un `Redo` la 8 192, cuvântul rescris și confirmat la 8 192, listele încă la 16 384 | refuz „listele”; cu tăierea la 16 384 și listele la 8 192 → refuz „tăierea”; toate la 8 192 → `Ok` | 97 % |
| GG1-c | după `Redo` la 8 192, listele și tăierea la 8 192, cuvântul confirmat încă la 16 384 | refuz (cuvântul) | 99 % |
| GG2-a | `confirm_at` la `plan.res + 16` cu biții 1/(S·n) | `Ok`, `confirmed = Some(S)` | 95 % |
| GG2-b | `confirm_at` la adresa `res + 16` a altui plan (alt `res`), cu aceiași biți buni | refuz, `confirmed = None` | 95 % |
| GG4 | fără pază, rularea la 16 384: cheia lipsă, „16384” → `Ok`; „8192”, „abc” → refuz | ca scris | 99 % |
| GG5 | `guard_start(None)` = `proposed(16384)`; `guard_start(Some(8192))`: S = plafon = 8 192, podea 1 024; `Some(3000.0)` și `Some(32768.0)` refuzate; `resumed(guard_start(Some(8192)), None, None, None)` → S = 8 192 | ca scris | 95 % |

## 4. Rezultatele T521 (PROCESOR, `calc_c210_garda_gg.rs`, 4 / 4 PASS)
| # | A ieșit | Verdict |
|---|---|---|
| GG1-a | `Ok` la 16 384 | **DA** |
| GG1-b | după refacerea la 8 192: listele vechi → refuz „listele”, tăierea veche → refuz „taierii”, toate la 8 192 → `Ok` | **DA** |
| GG1-c | cuvântul confirmat încă la 16 384 → refuz | **DA** |
| GG2-a | la `plan.res + 16`: `0x37800000` = 1/(16 384 · 4), confirmat | **DA** |
| GG2-b | la `res + 16` al altui plan (alt `res`): refuz, `confirmed = None` | **DA** |
| GG4 | lipsă `Ok`, „16384” `Ok`, „8192” refuz, „abc” refuz | **DA** |
| GG5 | `None` = `proposed(16384)`; `Some(8192)`: S 8 192, plafon 8 192, podea 1 024; 3 000 și 32 768 refuzate; reluat fără chei: S 8 192 | **DA** |

Ce **nu** dovedește T521: că OS-ul cheamă funcțiile la locul bun (asta e legarea, de probat în QEMU: T-G3 / T-G4 din nota OS) și nimic pe placă.
Partea „gradientul de 2× prea mare” a lui GG-1 rămâne socoteala reviziei (CALCUL), nu o rulare a noastră. Verificat și: T519 G4–G6 3 / 3, `--lib nefinit` 5 / 5,
fmt, clippy `-D warnings` pe tot spațiul de lucru, no_std `x86_64-unknown-none`. NOT TESTED pe placă (nimic nou pentru placă).

Nota OS: `integration/cyber-universe/C-210_nota1005/GG.md`.
