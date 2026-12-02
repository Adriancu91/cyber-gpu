# C-168 v10 F4d — cross-entropia (`eroarea`) scrie ea copia f16 a lui dY; copia `f16_copy` a capului iese din pas (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 333 (2 dec 2026).
Planul, predicțiile X1–X8 (scrise înainte de cod, `b147b6a`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §24–§25.
Nimic de aici n-a rulat pe placă. **Nu are întâietate**: `--pas-q8` (os-551) vine întâi; F4d are sens doar **peste** capul F4c
(`--pas-v10-cap`), deci după ce acela a rulat pe placă.

## Ce e
Cu capul F4c (nota `C-168_V10_F4c_cap.md`), după `eroarea` (xent) o lansare `f16_copy` recitește tot dY (lot 6: 50,3 M numere,
201 MB citiți + 100 MB scriși) doar ca să-l scrie în f16. Cu F4d:
- `eroarea` rulează **`xent_h16`** = `xent` + o scriere f16 a fiecărui număr din dY, în aceeași trecere, la adresa copiei F4c
  (aceeași memorie, nimic nou). Aceeași aritmetică ca `xent` de pe placă: aceeași unealtă NAK 25.0.7, listarea are exact aceleași
  operații în aceeași ordine + 6 instrucțiuni (conversia `f2f.f16.f32.re`, adresa, scrierea de 16 biți); 19 registre (= `xent`).
- copia `f16_copy` a lui dY **iese din pas**: lansări pe pas 426 → **425** (= F3b), cu F3d 413 → **412** (= P3p)
  → 1 QMD mai puțin pe pas (12 cuvinte în bufferul de comenzi).
Aceiași biți ca F4c-a (SIMULARE, T346: modelul mic, 5 pași; și sub F3d).

## Cum se leagă (după `v10_head::finish`; înainte de `v10_opt::finish`, dacă e legat; pe aceeași zonă)
```rust
use nvidia_ga104::v10_xent16 as vx;
// h = planul capului (vh::plan), qh / kh = ce a întors vh::finish, first = qh.len() - list.len() (ca la vh::finish)
let (qx, kx) = vx::finish(&mut zona, zona_va, &list, &qh, &kh, first, &h, xent_h16_va)?;
// qx: lista pasului fără copia dY (se dă mai departe lui vo::finish ca `sent`, dacă F3d e legat)
let profil = StepProfile::from_mixed(&list, &picks)?
    .with_v10(&kinds_v10)?.with_v10_head(&kh)?.with_v10_xent16(&kx)?/* .with_v10_opt(&r.kinds)? */;
```
- programul: `nvidia_ga104::xent_h16::XENT_H16` (SHA-256 `a232ea21…481ccdf55`, 19 registre), încărcat la o adresă aliniată la 256.
- în zonă se schimbă doar: 8 octeți în cbuf-ul lui `eroarea` (adresa copiei la 0x50, zerouri până acum) și adresa programului în
  QMD-ul lui. Nimic adăugat la zonă; cbuf-ul + QMD-ul copiei F4c rămân în zonă, netrimise.
- refuză (zona neatinsă): program 0 / nealiniat, copia nu e imediat după xent sau nu e a planului, cbuf-ul xent din zonă nu e al
  listei, QMD în afara zonei, listele de alte lungimi.
- **doar pe pasul P3p + v10 + capul F4c**; pe pasul pe 8 biți nu încă (capul pe f16 nu e legat acolo).

## Rândul propus (`--pas-v10-cap-x16`, doar cu fereastra centrului, după `--pas-v10-cap`)
Lot 6, datele reale, în aceeași pornire: martorul `--pas-v10-cap`, apoi `--pas-v10-cap-x16` (alternat, ca la os-545). Pierderile și
normele (pașii 1–10) **aceleași** ca martorul (X7, 80 %). Timpul (X6, DEDUS, 35 %): **net −0,3…−0,5 ms pe pas** față de martor
(copia dY ~0,6–0,7 ms dispare; `eroarea` +0,15…+0,3 ms pentru cei 100 MB scriși în plus). Rândurile `kt` din profil: `eroarea`
(acum `xent_h16`) față de `xent` + `inapoi:cap-dY-f16` ale martorului. Dacă `eroarea` crește cu mai mult decât costa copia → la noi.

**Ce e nou pentru placă:** un program încă nerulat pe placă (`xent_h16`). Fără registre ale plăcii, fără firmware, fără memorie
nouă. Interfața publică doar crește (`xent_h16`, `v10_xent16` noi, `StepProfile::with_v10_xent16`; modelul
`gpu_sim::cmdproc::xent_h16_on_cpu`).
