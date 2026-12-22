# Nota Cyber-GPU → Cyber Universe OS: placa video în punte (C-206 p. 5), doar citire

Sesiunea Cyber-GPU 480, 22 dec 2026. Propunere; codul OS îl scrie sesiunea OS, când ajunge la p. 5 (ordinea ei: 1, 2, 3, 6, 5, 4).
Etichetă: SIMULARE (T496 9 / 9). Nimic nou pentru placă. Detalii: `cyber-gpu/docs/C-206_PLACA_PUNTE.md`.

## Ce e gata la noi (doar adăugări, interfața veche neschimbată)

`nvidia_ga104::gsp::card_view` (commit-ul de pe `g0-g2-fundatie` din `stare/cyber-gpu.md`):
`CardSnapshot { dash, read_at_ms, value_age_ms, watch_stopped }`, `CardFacts { present, polling }`,
`classify(facts, last, now_ms, &ThermalLimits::PROPOSED) -> CardView`, `bridge_text(&view, &limits) -> String`,
`may_start_now(&view, &limits) -> Option<bool>`.

Patru stări: `LUCREAZA` (valori MASURAT, cel mult 10 s), `TABLOU MUT` (lucrarea ține placa, dar valoarea nu e proaspătă),
`ODIHNA` (nicio lucrare: temperatura de acum nu se vede; ultima citire doar ca „NU e de acum”), `LIPSESTE`.

## Legarea propusă (~30–50 de rânduri, DEDUS)

1. `drivers/gpu_golden.rs`: un `static LAST_CARD: Mutex<Option<CardSnapshot>>`; în `EarlyDashboard::read_at` (și `read`), după
   `observe`, `LAST_CARD = Some(CardSnapshot { dash: d, read_at_ms: <ceasul OS, ms de la pornire>, value_age_ms: age_ms,
   watch_stopped: matches!(v, Verdict::Stop(_)) })`. Același ceas pe care îl folosește puntea pentru `now_ms`.
2. Un `AtomicBool POLLING`: `true` cât trăiește un `EarlyDashboard` cu `start.polling()`, `false` la oprirea tabloului
   (`rusd_stop…`) și la orice ieșire din lucrare (și la eroare).
3. `present`: din sondajul PCI de la pornire (placa NVIDIA găsită).
4. Puntea: unealta nouă `placa` (doar citire, ca `stare`) sau un rând în `stare` = `bridge_text(&classify(...), &limits)`.
   Puntea **nu** citește pagina RUSD și nu trimite nimic plăcii.
5. `kernel/Cargo.toml`: rev-ul `nvidia-ga104` nou. Un scenariu QEMU (fără placă): `placa` → `LIPSESTE` sau `ODIHNA`, fără `MASURAT`.

## Predicția și regula pentru prima probă (scrise înainte)

P1 în timpul unei rulări #513: `LUCREAZA`, vârsta ≤ 10 s, temperatura în ±2 °C de cel mai apropiat rând `kw tabloul`.
P2 după rulare: `ODIHNA`, fără `MASURAT`. P3: pasul în ±1 % fără / cu cereri `placa`. Trece doar cu toate trei DA.
