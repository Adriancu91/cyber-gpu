# C-210 — nota centrului 24 dec 12:57: rândurile de listă și ceasul pentru reluarea M-1, M-2, V4

Sesiunea Cyber-GPU 497 (cloud, fără placă), 24 dec 2026 ~13:05–13:40. Nimic nou pentru placă: doar citirea notei centrului,
a raportului revizie-motor (`echipa-25/e25-revizie-motor/M1-BLOCAT.md`) și a codului OS de pe `main` (`4022d32`, același drum ca `1017dd3`).
Etichete: MĂSURAT (de pe placă), CITIT (din cod), CALCUL (aritmetică pe cifre măsurate). Răspunsul anterior: `docs/C-210_M1_CEAS.md` (neschimbat).

## Ce adaugă revizia față de răspunsul nostru de la 12:55
- Aceeași concluzie (lungă, nu înțepenită; niciun rând `pe parcurs`; ceasul nu e împins de probă). B-2 e nou pentru noi și **contează**:
  ceasul listei rămâne plafonul, deci `ceas` trebuie să acopere toată proba (CITIT `auto.rs`: `ceas N`, 1–120 min, `MAX_MINUTES` = 120).
- **M-2 are aceeași lipsă** (CITIT, `kernel/src/drivers/gpu_i14.rs`, `p_only_probe` r. 4401–4670): niciun `auto::progress`, rândurile la sfârșit.
  Deci M-2 pe `cand-801n` riscă același raport gol dacă trece de ceas.
- **Rândul împărțit în două (P2) nu există azi** (CITIT, gramatica `test-placa` din `ciclu.rs`: `--stare-ram` nu are nicio alegere de formă).
  Se poate doar după o schimbare OS (punctul 3 din propunerea noastră).
- Propunerea noastră (`integration/cyber-universe/C-210_M1_progres_si_rutina.md`) primește un adaos: în rândul de la 25 de pași, **timpul
  de perete al pasului lângă timpul cât procesorul a așteptat placa** (P1 din revizie). Predicțiile R-C1 / R-C2 rămân cum au fost scrise.

## Durata M-2 pe `cand-801n` (CALCUL, cu tabelul din `C-210_M1_CEAS.md`, aceleași 16,7 ms pe rând MĂSURAT os-386)
| Bucata | Pași × forme | Cu rândurile „acum” |
|---|---|---|
| modelul mic, starea pe placă | 50 × 1 | ~1 min |
| 12 × 768 la 6 × 4: referința + P comun | 200 × 2 | ~10–19 min |
| 26 × 768 la 3 × 8, P comun | 200 × 1 | ~9–18 min |
| urcarea arenelor + SHA-256 | 3–4 arene | ~2–3 min |
| **Toată proba** | | **~22–41 min** (×1,5 incertitudine: ≤ ~62 min) |

## Rândurile propuse (pentru `placa/coada-os.md`; numerele Q le dă centrul)
**Drumul A — acum, pe versiunile de azi, fără nicio schimbare OS** (după A2, fără Telecomandă legată, fiecare probă în lista ei):
```
- Q-… · cand-801n · lista
  ceas 120
  test-placa --ram-vram --stare-ram

- Q-… · cand-801n · lista        (doar dacă M-1 de mai sus a scris „verdictul M-1 (placa)”)
  ceas 120
  test-placa --ram-vram --p-comun

- Q-… · cand-801n · lista        (V4 / zonele comune, neschimbat față de fostul Q-25: drumul #513 are `pe parcurs` și împinge ceasul)
  ceas 30
  test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --rata-kronos --start-pachet --adunare-loturi-4 --ferestre-pachet
  test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --rata-kronos --start-pachet --adunare-loturi-4 --ferestre-pachet --zone-comune
  test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --rata-kronos --start-pachet --adunare-loturi-4 --ferestre-pachet --zone-comune --greutati-o-data
```
**Regula de oprire:** dacă M-1 iese iar `INTRERUPT` la 120 min, **nu** se pune M-2 pe `cand-801n` (ar ieși la fel); M-1 și M-2 așteaptă
candidatul OS cu propunerea noastră (drumul B). V4 nu depinde de M-1 (alt drum, #513) și poate merge oricum.

**Drumul B — după ce OS-ul pune `pe parcurs` + rutina (propunerea, punctele 1–2):** pe candidatul acela, aceleași două rânduri cu
`ceas 45` (M-1, R-C2) și `ceas 45` (M-2); dacă OS-ul face și punctul 3, rândurile împărțite le scrie sesiunea OS în CEREREA DE PROBĂ.

**Ce recomand:** drumul B dacă OS-ul îl are gata înainte de fereastra de diseară (dă cifrele chiar dacă proba e tăiată); altfel drumul A.

## Predicția nouă (scrisă înaintea cifrei; regula nu se schimbă)
- **R-C3** (M-2 pe `cand-801n`, drumul A, `ceas 120`): proba scrie rândul de verdict M-2 în ≤ 65 min de la `in lucru (inceput)` (70 %).
  Judecata: ora rândului de verdict minus ora de început, din raport; INTRERUPT sau > 65 min = NU.
