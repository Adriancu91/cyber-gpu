# Nota pentru OS · C-210 A3 / P-A: poarta pe faza pe bucăți judecă fiecare fază cu planul ei

Cyber-GPU, sesiunea 530, 27 dec 2026 (cloud, fără placă). Întrebarea centrului (19:25, C-210): un rând care NU e probă pornește la LA LIMITA?
Întregul (verdictul A3, codul de azi, socoteala): `cyber-gpu/docs/C-210_A3_VERDICT.md`. Biblioteca: `model_mare::worst_fit` (commitul din stare).

## Ce face codul azi (citit în `kernel/src/drivers/gpu_i14.rs` ~16297–16331, `b0a0915`)
- `probe_run = long && steps_ask <= TRAIN_513_PROBE_MAX` (26.000 pe placă) — după pași, nu după `ore-max`.
- `!mm::may_start(fit, probe_run)` → `NU A RULAT: poarta spune LA LIMITA si randul nu e o proba`; nimic mapat. **Noaptea de 170.000 de pași e refuzată.**
- `fit` = `preflight(budget(16, 6, 4, comune) − saved_r3(probe0) − saved_r8(probe0))`; pe faza pe bucăți `probe0` e planul de bucăți (R-3 57, R-8 0),
  iar `budget` e arena pe simboluri → +360 LA LIMITA. Pe simboluri cu planul lor: +1.035 INCAPE.

## Ce propunem (doar pe rularea fazei pe bucăți, `patch_k > 0`, cu `grow_on || recipe_shape`)
1. Construiește pe gazdă (nimic mapat) planul de simboluri al rulării de după trecere, cu aceleași opțiuni (`--fara-zone-moarte`, `--p-impaturit`)
   ca rularea `after_k > 0`; `fit_tok = preflight(budget − saved_r3(tok) − saved_r8(tok), free_mib)`.
2. `fit_patch = preflight` pe ce se mapează acum: `arena_bytes` (planul de bucăți, cu `acc`) + `budget.zones`, față de `free_mib`.
3. `fit = mm::worst_fit(fit_tok, fit_patch)`; apoi `may_start(fit, probe_run)` **neschimbat** (LA LIMITA tot doar ca probă).
4. Rândul porții scrie ambele: `faza pe simboluri … -> INCAPE (marja …)`, `faza pe bucati … -> INCAPE (marja …)`, `cea mai rea: …`.
Rularea pe simboluri (după trecere) rămâne cum e. QEMU: rândul `-513-bucati-mareste` cu `proba513-sim 0` (rândul nu mai e probă) trebuie să
treacă de poartă în SIMULARE doar cu raportarea (poarta pe placă nu lucrează în SIMULARE).

## Predicția și regula (scrise înainte; T535 CALCUL a dat PF-C1…PF-C3 DA)
PF-1: primul rând pe bucăți care nu e probă → simboluri INCAPE +1.035 ± 40 MiB, bucăți INCAPE, pornește (90 %).
PF-2: liber după arenă pe bucăți 4.020 ± 10 MiB (nimic mapat nu se schimbă) (90 %). PF-3 (inf.): un rând-probă spune INCAPE, restul ca A3 (95 %).
**Trece doar cu PF-1 și PF-2 DA.** Nou pentru placă: nimic (aceleași programe, aceeași arenă; doar cifra porții).
