# C-168 v10 F4f — cross-entropia (`eroarea`) citește fiecare rând de logit-uri O SINGURĂ DATĂ (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 338 (2 dec 2026).
Planul, predicțiile R1–R6 (scrise înainte de cod, `1b14bc1`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §30–§31.
Nimic de aici n-a rulat pe placă. **Fără grabă:** întâi Release-ul cu `-cap` / `-x16` / `-o16` implicite (nota `C-157_OS553_cap-f16.md`);
F4f are sens doar **peste** `-o16`.

## Ce e
`xent_o16` (azi 1,25 ms pe pas la lot 6) citește fiecare rând de 16 384 de logit-uri de **trei** ori (maximul, suma, scrierea);
cifrele os-553 arată că e limitat de memorie (~550 GB/s cu 3 citiri, T350). `xent_r` = același program cu rândul ținut în registre
(64 de valori pe fir × 256 de fire): **o citire** în loc de trei, aceeași aritmetică în aceeași ordine → **aceiași biți** ca `xent_o16`.
- programul: `nvidia_ga104::xent_r::XENT_R` (SHA-256 `24365753…0e366b39c5`, **199 de registre**: încape un singur bloc pe SM;
  fără memorie locală), din aceeași unealtă NAK 25.0.7 (`xent`, `xent_h16`, `xent_o16` recompilate = aceleași sume).
- constantele sunt cele ale lui `xent_o16` → în zonă se schimbă doar programul și numărul de registre din QMD-ul lui `eroarea`
  (CALCUL: **2 octeți** la lot 2 și 6); lista, lansările (425; cu F3d 412) și cbuf-urile rămân aceleași.
- limita: rânduri de cel mult 16 384 de valori (vocabularul #513 = exact 16 384); peste → refuz, nimic scris.

## Cum se leagă (după `v10_xent_o16::finish`; înainte de `v10_opt::finish`, dacă e legat; pe aceeași zonă)
```rust
use nvidia_ga104::v10_xent_r as vr;
// qx = lista întoarsă de vx::finish (aceeași după vo16::finish), h = planul capului, first = ca la vh::finish
let kr = vr::finish(&mut zona, zona_va, &list, &qx, first, &h, xent_o16_va, xent_r_va)?;
let profil = /* ... */ .with_v10_xent_o16(&ko)?.with_v10_xent_r(&kr)?;
```
- refuză (zona neatinsă): program 0 / nealiniat / același cu `xent_o16`, `eroarea` care nu e pe `xent_o16` (altă adresă de
  program, alte registre, alt cbuf), alt index, QMD în afara zonei, rând mai lung de 16 384.

## Rândul propus (`--pas-v10-cap-r`, peste `-cap -x16 -o16`, doar cu fereastra centrului)
Lot 6, datele reale, în aceeași pornire: martorul (`-o16`, implicit după Release), apoi `… --pas-v10-cap-r`, apoi martorul din nou.
Pierderile și normele (pașii 1–10) **aceleași** ca martorul (R6, 90 %). Timpul (R5, DEDUS, 40 %): `eroarea` 0,50–0,80 ms (azi
1,25), **−0,45…−0,75 ms pe pas**. Dacă pasul scade cu mai puțin de 0,25 ms, `xent_r` rămâne doar opțiune (risc știut: 199 de registre
= un bloc pe SM, citirea și calculul nu se mai suprapun între blocuri; vezi §31).

**Ce e nou pentru placă:** un program încă nerulat pe placă (`xent_r`). Fără registre ale plăcii, fără firmware, fără memorie nouă.
Interfața publică doar crește (`xent_r`, `v10_xent_r`, `StepProfile::with_v10_xent_r`; modelul `gpu_sim::cmdproc::xent_r_on_cpu`).
