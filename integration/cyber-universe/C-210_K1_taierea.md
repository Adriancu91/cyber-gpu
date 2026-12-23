# Pentru OS: K1 — tăierea normei la adunarea pe 4 micro-loturi (revizia e25-revizie-motor), și K4

**De la:** Cyber-GPU, sesiunea 484 (23 dec 2026), cloud, fără placă. **SIMULARE** (T501 4/4). Commit-ul: vezi `stare/cyber-gpu.md`.
Detaliile și cifrele: `docs/C-210_K1_TAIEREA_LA_ADUNARE.md` (repo-ul Cyber-GPU).

## Ce e greșit (confirmat în SIMULARE)
`gpu_i14.rs:17854` și `17856`: `step_mixed_accum(…, step, scale, 2)` cu `--adunare-loturi-4` → pragul în listă `S·2`, norma e a sumei
`S·4·‖media‖` → **tăierea pornește la ‖media‖ = 0,5** (la 3 × 8: 0,25). Kronos taie la 1,0. T501: la ‖media‖ = 0,999 lista noastră dă
coeficientul 1,000, lista ca în OS 0,500.

## Ce propun (~6–10 rânduri OS)
1. `acc_n` în loc de `2` pe ambele rânduri (lista cu `n` = numărul real de micro-loturi; `Accum::micro_mixed` o face deja singură).
2. Înaintea trimiterii, pe lista ultimului micro-lot: `acc.check_clip(&list, scale)?` (din `nvidia_ga104::grad_accum`) → la eroare „NU A RULAT”.
3. În antet / raport: `grad_accum::clip_threshold(&list, scale, acc_n)` (azi scrie fix „tăiere 1,0”).
4. K4, la legarea zonelor comune (drumul de mărire, M-1 cu `micro_mixed_shared`): `acc.micro_mixed_shared_all(…)` dă listele celor n
   micro-loturi **cu copia `acc = g` lipită de micro-lotul 0**; rulate în ordine, copia nu se poate uita. Fără copie, pierderea pasului 1
   iese identică la bit (DP-1 n-ar vedea), doar norma diferă.

## Ce e nou pentru placă
Nimic: aceleași programe, aceleași comenzi; se schimbă doar un număr din argumentele `gnorm` (pragul). **Dar schimbă drumul implicit al
antrenării** → un singur lucru nou pe Release (REGULI §6). Propun: după probele M-1 / DP de acum (toate brațele au aceeași listă, deci
rămân comparabile), înaintea antrenării mărite (S222). Ordinea o hotărăște centrul.

## Predicția și regula (pentru prima rulare cu reparația, scrise înainte)
- R-K1a: rândul de antet arată `tăiere 1,0` din `clip_threshold`, iar `check_clip` trece — DA dacă ambele (95 %).
- R-K1b: la 200 de pași 12 × 768 6 × 4 față de aceeași rulare fără reparație: pierderile pașilor 1–N identice la bit până la primul pas cu
  ‖media‖ > 0,5 (pasul 1 e mereu identic: tăierea vine după pierdere). DA dacă pasul 1 e identic la bit (95 %).
