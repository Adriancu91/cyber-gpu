# C-168 v10 F4h — `xent_r3`: eroarea fără măști pe element, 79 de registre (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 347 (3 dec 2026).
Planul, predicțiile H1–H6 (scrise înainte de cod, `a7dab5f`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §36–§39.
Nimic de aici n-a rulat pe placă. **Fără grabă:** după ce `--pas-v10` aduce implicit `-r -opt2` (nota `C-157_OS561_opt2.md`) și după
rândul `--pas-q8-rcm`.

## De ce
În os-557 `xent_r` (eroarea, rândul de logit-uri citit o dată) a luat 887 µs în loc de ~540: cu 199 de registre încape un singur bloc
pe SM. În listare am găsit cauza: fiecare fir păstra 64 de indici și 64 de măști „k < v” între cele trei treceri. `xent_r3` alege o dată,
pe lungimea rândului: la exact 16 384 (vocabularul #513) calea din registre **fără nicio condiție pe element** (79 de registre, 3 blocuri
pe SM); la rânduri mai scurte bucla lui `xent_o16`. Aceeași aritmetică, aceeași ordine → aceiași biți ca `xent_r`.

## Ce e
- programul **`xent_r3`** (`nvidia_ga104::xent_r3::XENT_R3`, SHA-256 `ae0cc0db150b05c2…9d76`, 27 040 B, **79 de registre**, 36 B de
  memorie comună — aceeași treaptă de 256 B ca `xent`, o barieră), aceleași constante ca `xent_o16`.
- **legarea = cea din F4f, cu `v10_xent_r3` în loc de `v10_xent_r`** (aceleași argumente; NU amândouă — după `v10_xent_r::finish`
  legarea refuză):
```rust
use nvidia_ga104::v10_xent_r3 as vr3;
vo16::finish(&mut zona, zona_va, &list, &q, first, &h, xent_o16_va)?;            // ca azi
let k3 = vr3::finish(&mut zona, zona_va, &list, &q, first, &h, xent_o16_va, xent_r3_va)?; // în locul lui vr::finish
let profil = /* ... ca azi ... */ .with_v10_xent_o16(&ko)?.with_v10_xent_r3(&k3)?;  // numele în profil: xent_r3
```
- în zonă se schimbă **2 octeți** față de `-r` (adresa programului și registrele în QMD-ul `eroarea`); aceleași liste și lansări.

## Rândul propus (`--pas-v10-cap-r3`, în locul lui `-r`, niciodată împreună)
Lot 6, datele reale, în aceeași pornire, alternat: martorul `--pas-v10` (cu `-r`), același cu `-r3` în locul lui `-r`, din nou martorul.
Prezis (DEDUS, încredere 40 %): `xent_r3` **0,54–0,70 ms** în profil (azi `xent_r` 0,887), pasul **−0,19…−0,35 ms** față de martor.
Pierderile și normele (10 pași) **aceleași** (90 %). Peste 0,25 ms câștig → implicit în locul lui `-r`; 0,1–0,25 → opțiune; sub 0,1 →
renunțat.

**Ce e nou pentru placă:** un program nerulat (`xent_r3`); instrucțiunile lui sunt cele din `xent_r` (citiri, `exp2`, voturi, bariera),
doar fără măști. Fără registre ale plăcii, fără firmware, fără memorie nouă. Interfața publică doar crește (`xent_r3`, `v10_xent_r3`,
`StepProfile::with_v10_xent_r3`, `gpu_sim::cmdproc::{xent_r3_on_cpu, XENT_R3_NEEDS}`).
