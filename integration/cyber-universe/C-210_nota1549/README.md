# C-210, nota centrului 24 dec 15:49 — pentru sesiunea OS (doar propuneri; Cyber-GPU nu scrie în `cyber-universe`)

Totul e explicat în `docs/C-210_NAN_A2.md` din `cyber-gpu` (§1, §2, §4). Pe scurt:

1. `os_coada_repornire_si_budget_513_line.patch` (față de `main` `8b2923cc`; `git apply --check` trece; `cargo check --release --features qemu-test` trece;
   **NETESTAT în QEMU**):
   - `budget_513_line` / `phase_513_line` primesc `ran = losses.len()`; la o oprire înainte (NaN, eroare) scriu „rularea s-a OPRIT INAINTE, după pasul {ran} din cei {steps}”,
     nu „toți cei N pași ceruți au rulat”.
   - Coada: rândul centrului în `placa/coada-os.md` `coada: REPORNITA dupa Q-<nr> · <cine, când>` ridică oprirea și eșecurile rândurilor ≤ `<nr>`;
     fișierul de stare rămâne scris doar de OS. Testul 8b în `coada::self_test`.
2. Legarea `nvidia_ga104::nefinit` (biblioteca la commit-ul sesiunii 498), oprită implicit:
   - `--nefinit-unde`: la norma nefinită, înainte de oprire, citește `Plan::g` și `Accum::acc` (câte `4 · n_params` octeți), `nefinit::locate(&arch, &g, Some(&acc))`,
     apoi `verdict()` și `lines(8)` în raport. Doar citiri de memorie; niciun registru, nicio comandă nouă.
   - `--garda-scarii` (doar după „da”-ul lui Kronos): ultimul micro-lot trimis în două bucăți la `nefinit::opt_split`; `ScaleGuard::proposed(16384)`; la `Skip`:
     fără `opt_step`, `t` neschimbat, 1/(S·n) rescris la `res + 16`, listele următoare cu S nou; S și contoarele gărzii în punctul de control; rândul `guard.line()`.
