# C-180 pasul 1b — `--proba-d3q` NU se cere plăcii (sesiunea Cyber-GPU 387, 5 dec 2026; în cloud, fără placă)

**Pentru OS: nimic de făcut.** Nicio opțiune nouă, niciun rând nou de pe placă.

- Am făcut programele `mm_tc_d3q128` / `mm_tc_d3q256` (sume f16 promovate în f32 o dată la 128 / 256 din K) și le-am verificat pe
  listare și în SIMULARE (T413). Au **192 de registre**, deci la 100 KiB încap doar 2 blocuri pe SM (d3: 3).
- Cu cifrele MĂSURATE în os-601, timpul lor nu poate coborî sub `d3h` cu 2 blocuri (0,444 ms) = **≥ 824 ‰** din d3 la 100 KiB.
  Regula scrisă înainte cerea ≤ 750 ‰. Deci proba de pe placă n-ar schimba decizia: capul înapoi cu sume f16 **nu** intră.
- Ce rămâne din C-180: doar capul înainte (logit-urile) cu sume f16 directe, ~0,5–0,7 ms pe pas, **doar dacă Adrian vrea
  opțiunea**. Până atunci, nimic pentru OS.
- Crate-uri: doar adăugări (`mm_tc_diag::{D3Q128, D3Q256, C180B_PROGRAMS}`, `SumF16::Promoted(L)` — OS-ul nu face `match` pe
  `SumF16`, am verificat; `gpu_sim::cmdproc::mm_tc_d3q128_on_cpu` / `_d3q256_on_cpu`). Nimic vechi schimbat; `d3h` / `d3p` aceiași
  octeți.

Detalii: `docs/C-180_OS601.md` §4–§5, testul `crates/nvidia-ga104/tests/sim_c180_d3q.rs`.
