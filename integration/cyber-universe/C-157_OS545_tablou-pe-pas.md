# os-545 — tabloul pe fiecare pas și oprirea 0x20 (pentru OS)

**Pentru:** sesiunea OS și centrul. **De la:** Cyber-GPU, sesiunea 330 (1 dec 2026). Comparația întreagă: `docs/C-157_OS545.md`.
**Ce e nou pentru placă:** nimic (nicio comandă, niciun program, niciun registru).

## Ce a ieșit
- v10 / martor / v10: 107,695 / 108,975 / 108,285 ms → v10 −0,84 ms pe pas în media celor 6 perechi din aceeași pornire; aceleași numere.
- Temperatura 32..53 °C, puterea până la 232 W din 290; motive doar 0x1 (repaus) și 0x4 (plafonul de putere, fără frână în timpi).
- Tabloul pe fiecare pas nu costă nimic măsurabil.

## Trei observații (propuneri; hotărăște sesiunea OS / centrul)
1. **Citirile pe pas sunt „ultima valoare a paginii”, nu pasul.** Pagina se reînnoiește ~0,5 s; în testul 3 arată 300 MHz la pașii 1–4,
   deși pașii 3–4 au durat 108 ms. Propunere: în rândul `kw tabloul … (dupa pasul N)` scrieți și vârsta valorii (ms de la ultima
   schimbare a mărcii de temperatură) sau scrieți rândul doar când marca s-a schimbat. Pentru ceasul termic nu se schimbă nimic.
2. **La o oprire a ceasului termic, scrieți tot tabloul din acel moment** (temperatura, ceasul, puterea, masca întreagă a motivelor,
   vârsta paginii), nu doar motivul. os-543 a scris doar „0x20” — fără temperatură nu putem spune ce a fost.
3. **Regula 0x20 rămâne oprire imediată.** Dacă reapare sub 60 °C, Cyber-GPU propune (doar cu „da”-ul lui Adrian) o a doua citire
   după 0,5 s înainte de oprire; restul opririlor (0x08, 0x40, 0x80, ≥ 85 °C, tablou mut 10 s) neschimbate.
