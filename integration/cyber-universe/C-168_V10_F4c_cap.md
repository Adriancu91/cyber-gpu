# C-168 v10 F4c-a — capul legat înapoi pe f16 (`cap-dW` / `cap-dX`), gata de legat (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 331 (1 dec 2026).
Planul, predicțiile N1–N7 (scrise înainte de cod, `a7b9cc0`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §20–§21.
Nimic de aici n-a rulat pe placă. **Nu are întâietate**: comparațiile `--pas-q8` (os-547) și `--pas-q8-v10` vin întâi.

## Ce e
În pasul P3p + v10 (`--pas-v10`, martorul de azi), cele două produse înapoi ale capului legat citesc operanzii ca f16:
- `inapoi:cap-dW` (`_tn`, 16 384 × 768 × n): `mm_tc_v9_tn` → **`mm_tc_v10_tn`** (A = copia f16 a lui `dlogits`, B = `yh` al lui
  `ln-final`, pe care `ln_fwd_h16` îl scrie deja în F3b);
- `inapoi:cap-dX` (`_nn`, n × 768 × 16 384): `mm_tc_v7` → **`mm_tc_v10n_nn_t2`** (A = copia `dlogits`, B = copia f16 a tabelului
  simbolurilor, pe care `f16_copy` o face deja la începutul pasului). Opțional (`dx = false` îl lasă pe v7).
- **o lansare nouă:** `f16_copy` pe `dlogits` (n · 16 384 numere), pusă imediat după `eroarea` (xent), înainte de `cap-dW` (+12 cuvinte în bufferul de comenzi pe pas: 426 QMD prin RAM = 433 → 5 204 cuvinte).
Aceiași biți ca pasul F3b (SIMULARE, T343). Programele: cele două din F4a (`C-168_V10_F4a_dxdw.md`, SHA-256 în `mm_tc_v10.rs`).

## Cum se leagă (după `v10_step::finish`, pe aceeași zonă)
```rust
use nvidia_ga104::v10_head as vh;
// v = planul v10 (vs::plan), qv = lista QMD întoarsă de vs::finish; lansarea i a listei e qv[first + i]
let first = qv.len() - list.len();                       // = numărul copiilor de la început (+ copiile lotului prin RAM)
let h = vh::plan(&list, &v, baza_dy, true)?;             // baza_dy: aliniată la 256, după copiile v10 (h.f16_bytes)
let (q, kinds) = vh::finish(&mut zona, zona_va, &list, &qv, first, &picks, &h,
    vh::HeadPrograms { v10_tn, v10n_nn, f16_copy })?;    // f16_copy = același program ca în V10Programs
let profil = StepProfile::from_mixed(&list, &picks)?.with_v10(&kinds_v10)?.with_v10_head(&kinds)?;
```
- memorie nouă: copia `dlogits` — **32 MiB la lot 2, 96 MiB la lot 6**; zona de control + 2 304 B; lansări pe pas +1 (425 → 426).
- refuză (zona neatinsă): `cap-dW` nu pe `mm_tc_v9_tn`, `cap-dX` nu pe `mm_tc_v7` / `mm_tc_v9*_nn`, xent lipsă sau mutat, `hf` /
  tabelul fără copie în planul v10, program lipsă / nealiniat, QMD în afara zonei.
- **doar pe pasul P3p + v10**; pe pasul pe 8 biți (`--pas-q8-v10`) nu încă — inserția după xent mută indicii lui `q8_train::finish`.

## Rândul propus (`--pas-v10-cap`, doar cu fereastra centrului, după `--pas-q8`)
1. Întâi setul mic bit cu bit F4b (din `C-168_V10_F4a_dxdw.md`, pasul 1) pe `mm_tc_v10_tn` și `mm_tc_v10n_nn_t2`: instrucțiunile
   `ldsm.trans` / `movm.trans` / `prmt` n-au rulat pe placă. Dacă pică → rândul se oprește.
2. Lot 6, datele reale, în aceeași pornire: martorul `--pas-v10`, apoi `--pas-v10-cap` (dW + dX), apoi `--pas-v10-cap` cu `dx = false`;
   pierderile și normele (pașii 1–10) **aceleași** ca martorul; rândurile `kt` din profil: `inapoi:cap-dW`, `inapoi:cap-dX`,
   `inapoi:cap-dY-f16`.
3. Ce așteptăm (DEDUS, scris înainte): copia dY ~0,6–0,8 ms; cap-dW 780–950 ‰ din 3 118 µs; cap-dX necunoscut (v7 → v10n);
   **net −1,5…+0,5 ms pe pas** (încredere 25 %). Dacă net > −0,3 ms: copia e prea scumpă → următorul la noi e xent care scrie și f16.

**Ce e nou pentru placă:** două programe încă nerulate pe placă (`mm_tc_v10_tn`, `mm_tc_v10n_nn_t2`) și o lansare `f16_copy` (program
deja rulat în os-538) pe un buffer nou de 32 / 96 MiB. Fără registre ale plăcii, fără firmware. Interfața publică doar crește
(`v10_head` nou, `StepProfile::with_v10_head`, `train_profile::HEAD_COPY_TAG`).
