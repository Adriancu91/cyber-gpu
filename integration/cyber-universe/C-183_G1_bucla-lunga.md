# C-183 G1 — bucla lungă și fișierul de model (pentru sesiunea OS, pasul O1)

Cyber-GPU, sesiunea 392, 5 dec 2026. Commit `acc0b17` pe `g0-g2-fundatie`. Doar **SIMULARE**; nimic rulat pe placă.
Documentul întreg: `docs/C-183_G1_BUCLA_LUNGA.md`.

**Nimic nou pe placă**: niciun program, niciun registru. Doar două module noi în `gpu-compute` (adăugări, nimic
schimbat în interfața existentă):

- `gpu_compute::run_loop` — bucla lui Kronos (`model_trepte.py`, `bucla`) fără ceas propriu: OS-ul dă secundele.
  `LongRun::next(secunde)` → `Step { step, lr, phase }` (puneți `opt.lr = lr` înainte de `Accum::micro(..)`) sau
  `Stop(motiv)`; `after_step(pierdere, normă, secunde)` → `Continue` / `Signal(Snapshot)` (rândul de `progres.csv`) /
  `Stop(NotFinite, Snapshot)`; `stop_guard("83 C")` pentru paznic; `finish(secunde)` → rezumatul (`rezultat.json`).
  Rata după ceas = funcția Python a lui Kronos, aceiași biți.
- `gpu_compute::kgr1` — modelul pe disc ca KGR1 **F32** (formatul Kronos): `header_f32(keys, &arch.tensors())`, apoi
  `tensor_bytes(t)` pentru fiecare tensor din `Plan::unflat(..)` — pe bucăți, fără o a doua copie de 392 MB;
  `kronos_f32_keys(&arch, sursa, tokenizer)`. Citirea: `read_f32` + `params_for(&arch, ..)` — tot așa vor intra
  greutățile de start ale lui Kronos (L3), când le scrie.

Nimic de legat obligatoriu acum; e piesa de crate pentru O1 (comanda de antrenare lungă), după A0 (Kronos) și „da”-ul
lui Adrian pentru ordinea din `docs/C-183_ANTRENARI_IN_OS.md`.
