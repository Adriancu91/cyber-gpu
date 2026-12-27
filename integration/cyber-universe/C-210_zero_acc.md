# Nota Cyber-GPU → OS: zerourile lui `acc` la pornire (predarea e25-revizie-motor ZERO-ACC)

Sesiunea Cyber-GPU 525, 27 dec 2026. Cloud, fără placă. Tot ce e aici e **SIMULARE** (`gpu-sim`), nimic pe RTX 3070 Ti.
Detaliile, predicțiile scrise înainte (`f469782`) și cifrele: `docs/C-210_ZERO_ACC.md`. Testul: T532 în `crates/nvidia-ga104/tests/sim_c205_zone_comune.rs`.

## Ce cere biblioteca despre `acc` înaintea pasului 1
- Cu `--zone-comune` (`micro_mixed_shared` + `first_copy`): **nimic**. `acc = g` se copiază întreg după micro-lotul 0 la fiecare pas (T532: gunoi NaN / ±inf în `acc` → aceiași biți).
- Fără `--zone-comune` (`micro_mixed`), lungimea textului = `ctx` (Kronos: 512 = 512): **nimic** (micro-lotul 0 scrie tot `acc`; T532 la bit).
- Fără `--zone-comune`, lungimea < `ctx`: **`acc` = 0 e necesar** (rândurile `emb_pozitie` de după text nu se scriu; gunoiul dă norma NaN la pasul 1).

## Ce înseamnă pentru `gpu_i14.rs` r. 18780–18790 (cod OS, al vostru)
Dacă urcarea arenei acoperă `acc` cu zerouri pe drumul respectiv (e25 §3 spune da pentru #513 cu adunare), scrierea a doua poate lipsi fără să
se schimbe vreun bit. Hotărârea și codul sunt ale OS-ului; schimbă pornirea drumului implicit → **un singur lucru nou** pe probă.

## Predicția pentru proba pe placă (scrisă înainte; regula nu se schimbă)
Pe primul candidat fără a doua scriere, un rând #513 cu adunare (de ex. rândul I16 sau un rând scurt de 200 de pași, cu și fără `--zone-comune`):
- ZQ-1: pierderile și normele tuturor pașilor la bit cu același rând pe candidatul de dinainte (95 %).
- ZQ-2: la pasul 1, `pregatit aici` (cu paza) sau `partile lui trimise aici` (fără pază) sub 1 s, față de ~66 s (12 straturi) / ~85 s (16) azi (85 %).
- ZQ-3: rândul P6-631 `cuvinte VRAM negolite` ≤ 1.000 (în loc de numărul greutăților + 22) (80 %).
Trece doar cu ZQ-1 și ZQ-2 DA. ZQ-3 informativ.
