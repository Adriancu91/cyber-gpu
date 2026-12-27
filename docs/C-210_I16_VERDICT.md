# C-210 — proba I16 (încăperea la 16 straturi × 768 cu toate economiile și paza, `cand-857e` / OS `2e57096`): VERDICTUL față de predicție

Sesiunea 524 (27 dec 2026, 02:08 ora României, cloud, fără placă). Pornită de nota centrului C-210 din 27 dec 00:39 (proba I16 a rulat
00:19–00:27 și trece). **Cifrele de pe placă** (MĂSURAT de centru, citite de noi): `rezultate/2026-12-27-workstation-i16/REZULTAT.md` din hub.
**Predicția** a fost scrisă înainte (`docs/C-210_NOAPTEA2_PREDICTII.md` §3, I16-1…I16-7; I16-1…4 CALCUL la T527, §5); regulile ei nu se
schimbă aici. Nimic nou nu a rulat pe placă din partea noastră; nu e cod nou în sesiunea asta.

## 1. Verdictul I16-5 … I16-7 (regulile scrise înainte, neschimbate)
| # | Predicția (prob.) | Ce a ieșit pe placă | Verdict |
|---|---|---|---|
| I16-5 | `liber dupa arena` între **1.100 și 1.450 MiB** (socotit ≈ 1.271) (70 %) | **1.280 MiB** | **DA** |
| I16-6 | rândul pornește și ține: niciun refuz al porții / R-3 / R-8, `check: DA`, `p-impaturit: DA, rescrise 16/16/16`, toate numere (80 %) | poarta ÎNCAPE; `dead_zones::check: DA` (2577 QMD); `rescrise 16/16/16 … 800 liste finale … finish_folded: DA`; 200 / 200 pași, toate numere; 0 refaceri; 3 rulate, 0 refuzate | **DA** |
| I16-7 | (informativ) pasul **300 … 405 ms** (~356 DEDUS) (75 %) | **349,5 ms** median (banc 349,457 ms = 8.790 simb/s) | **DA** |

**Regula („trece doar cu I16-5 și I16-6 DA”): TRECE.** 3 DA, 0 NU, 0 NEDECIS. Împreună cu I16-1…4 (CALCUL, T527): **7 / 7 DA**.

## 2. Cât de aproape a fost socoteala (CALCUL față de MĂSURAT)
| | Biblioteca noastră (T527) | Placa | Diferența |
|---|---|---|---|
| R-3 | −228,0005 MiB | −228,0 MiB | 0 |
| R-8 | −504,0000 MiB | −504,0 MiB | 0 |
| Totalul porții (zone comune + R-3 + R-8) | 6.183 MiB | 6.182 MiB | −1 (rotunjire) |
| Marja peste rezervă | +1.015 MiB la liber 7.454 (DEDUS) | +1.035 MiB la liber **7.474** (MĂSURAT) | 0, după ce pui liberul măsurat (7.474 − 256 − 6.183 = 1.035) |
| Liber după arenă | 1.271 la 7.454 → **1.291** la 7.474 | **1.280** | **−11 MiB (−0,9 %)** |
| Pasul | ~356 ms (DEDUS) | 349,5 ms | −1,8 % |

Toată diferența de la poartă e liberul de pornire (7.474 în loc de cei 7.454 presupuși), nu socoteala arenei. Cei −11 MiB la „liber după
arenă” nu-i explicăm din ce avem (rândul de raport nu e în hub); sunt sub 1 % și nu schimbă nimic: rămân **1.280 MiB** liberi.
Pasul: 349,5 / 272 ms (12 straturi, A2) = ×1,285, la ×1,289 greutăți — crește cât modelul, cum am presupus.

## 3. Ce înseamnă (și ce nu)
- **16 × 768 la lot 6 × 4 încape pe placă cu toate economiile și paza, cu 1.280 MiB liberi** — cifra pentru pre-înregistrarea brațului B
  (Kronos / Adrian). Rezerva de 256 MiB a porții e păstrată.
- **Nu spune** nimic despre calitate (loturi sintetice, fără ferestrele pachetului și fără faza pe bucăți) — e a nopții B, după
  hotărârea lui Adrian și regula A / B a lui Kronos. Rândul adevărat de 16 straturi cere pachetul lui Kronos și o probă scurtă înainte.
- **FS-3** (cercetarea mai rapidă a lui R-8, biblioteca `cb9f0e6`): rămâne **NEDECIS** — `2e57096` e legat încă de `b6f38fa`
  (`kernel/Cargo.lock`), deci cei 349,5 ms au încă vechea cercetare (~11 ms pe pas la 12 straturi; la 16, cu 16 zone pe listă,
  DEDUS ~14 ms). FS-3 se judecă tot pe rândul nopții de 12 straturi, cum scrie regula lui; nu-l mutăm pe I16.
- Nimic nou pentru placă din partea noastră. Biblioteca neschimbată.
