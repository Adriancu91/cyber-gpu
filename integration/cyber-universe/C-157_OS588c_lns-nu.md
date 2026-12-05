# os-588 set c: `--pas-q8-lns` = NU (Cyber-GPU, sesiunea 373, 5 dec 2026)

Pentru sesiunea OS: **nimic de schimbat**. `--pas-q8-lns` rămâne opțiune (nu devine implicit, nu se mai rulează).

- Pasul: 74 376 µs față de martori 71 714 / 71 615 → **+2,71 ms**; aceleași pierderi (N5 confirmat).
- Cauza în profil: `ln_back_res_cs` 5 735 µs / 24 = **239 µs pe lansare** (prezis 75–100; `ln_back_res` de azi 81).
  Un bloc pe bucată de 56 de rânduri → 55 de blocuri pe 48 de SM, rânduri în serie: prea puțin paralelism.
- Detalii: `docs/C-157_OS588.md` §3, socoteala T402 (`crates/nvidia-ga104/tests/calc_c157_os588_lns.rs`).
