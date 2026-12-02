# C-168 v10 F4e — cross-entropia (`eroarea`) scrie DOAR copia f16 a lui dY; dY f32 nu mai e scris (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 334 (2 dec 2026).
Planul, predicțiile E1–E7 (scrise înainte de cod, `0f28805`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §26–§27.
Nimic de aici n-a rulat pe placă. **Nu are întâietate**: `--pas-q8` (os-551) vine întâi; F4e are sens doar **peste** F4d
(`--pas-v10-cap-x16`, nota `C-168_V10_F4d_xent-h16.md`), deci după ce capul F4c și F4d au rulat pe placă.

## Ce e
Inventarul pasului #513 (CALCUL, T347, lot 2 și lot 6, 412 lansări): dY f32 (gradientul pierderii, lot 6: 192 MiB) e numit doar de
3 lansări — `eroarea` (o scrie), `inapoi:cap-dW` și `inapoi:cap-dX` (o citesc). Cu capul F4c **cu `dx`**, amândouă citesc copia f16,
deci dY f32 se scrie la fiecare pas (lot 6: 201 MB) **pentru nimeni**. Cu F4e:
- `eroarea` rulează **`xent_o16`** = `xent_h16` fără scrierea f32 (aceeași unealtă NAK 25.0.7; listarea are exact aceleași 42
  de operații în virgulă mobilă în aceeași ordine, lipsesc doar 3 instrucțiuni: adresa și scrierea de 32 de biți; 19 registre).
- constantele sunt **cele ale lui `xent_h16`** (câmpul dY la 0x38 rămâne, nefolosit) → în zonă se schimbă doar programul din QMD-ul
  lui `eroarea` (CALCUL: **1 octet** la lot 2 și 6); lista, numărul de lansări (425; cu F3d 412) și cbuf-urile rămân aceleași.
- dY f32 (64 / 192 MiB la lot 2 / 6) rămâne alocat dar nescris și necitit: OS-ul îl poate elibera **mai târziu** (nu acum; adresele
  planului nu se schimbă).
Aceiași biți ca F4d (SIMULARE, T347: modelul mic, 5 pași, și sub F3d; dY f32 umplut cu NaN înainte de pasul 1 rămâne NaN peste tot
după 5 pași, iar pierderile sunt aceleași bit cu bit → nimeni nu-l citește).

## Cum se leagă (după `v10_xent16::finish`; înainte de `v10_opt::finish`, dacă e legat; pe aceeași zonă)
```rust
use nvidia_ga104::v10_xent_o16 as vo16;
// h = planul capului (vh::plan(.., dx = true)), qx / kx = ce a întors vx::finish, first = ca la vh::finish
let ko = vo16::finish(&mut zona, zona_va, &list, &qx, first, &h, xent_o16_va)?;
// lista pasului rămâne qx (se dă mai departe lui vo::finish ca `sent`, dacă F3d e legat)
let profil = StepProfile::from_mixed(&list, &picks)?
    .with_v10(&kinds_v10)?.with_v10_head(&kh)?.with_v10_xent16(&kx)?.with_v10_xent_o16(&ko)?/* .with_v10_opt(&r.kinds)? */;
```
- programul: `nvidia_ga104::xent_o16::XENT_O16` (SHA-256 `200457e0…6d314c84b4`, 19 registre), la o adresă aliniată la 256.
- refuză (zona neatinsă): capul fără `dx` (cap-dX citește încă dY f32), o altă lansare a listei care numește o adresă din dY f32,
  `eroarea` care nu e pe `xent_h16` (cbuf fără copia planului, alte registre), program 0 / nealiniat, alt index, QMD în afara zonei.
- **doar pe pasul P3p + v10 + capul F4c cu `dx` + F4d**; pe pasul pe 8 biți nu încă.

## Rândul propus (`--pas-v10-cap-o16`, doar cu fereastra centrului, după `--pas-v10-cap-x16`)
Lot 6, datele reale, în aceeași pornire: martorul `--pas-v10-cap-x16`, apoi `--pas-v10-cap-o16` (alternat, ca la os-545). Pierderile
și normele (pașii 1–10) **aceleași** ca martorul (E7, 90 %). Timpul (E6, DEDUS, 35 %): **−0,3…−0,5 ms pe pas** față de martor
(201 MB scriși mai puțin). Rândul `kt` din profil: `eroarea` (acum `xent_o16`) față de `eroarea` (`xent_h16`) a martorului. Dacă
`eroarea` scade cu mai puțin de 0,15 ms, scrierea era deja ascunsă → F4e rămâne doar ca economie de memorie.

**Ce e nou pentru placă:** un program încă nerulat pe placă (`xent_o16`). Fără registre ale plăcii, fără firmware, fără memorie nouă
(se poate elibera memorie mai târziu). Interfața publică doar crește (`xent_o16`, `v10_xent_o16` noi,
`StepProfile::with_v10_xent_o16`; modelul `gpu_sim::cmdproc::xent_o16_on_cpu`).
