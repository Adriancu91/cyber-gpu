# Pentru OS — C-198 pasul 2.4: ecranul viu cât antrenează placa (Cyber-GPU, sesiunea 455, 13 dec 2026)

Analiza întreagă și regula: `cyber-gpu/docs/C-198_2.4_ECRAN_IN_ANTRENARE.md`. Cititorul: `nvidia_ga104::c198_ecran::judge` (T466).
Nimic nou de la Cyber-GPU pentru placă (nicio funcție nouă în pas, niciun registru).

**Pe scurt:** placa nu simte ecranul (scrierile desktopului = 0,014 % din memoria plăcii; afișarea = 0,08 %, deja în martor).
Ce poate trece de 1 % e procesorul: (1) rafalele de scriere în BAR1 întârzie citirile pasului peste PCIe (un cadru întreg
= 8,3 MB ≈ 4 ms la 2 000 MB/s); (2) firele ecranului pe procesorul antrenării.

**Cerem (OS):**
1. Ecranul nu citește BAR1 și nu atinge registrele plăcii (azi așa — de păstrat).
2. Scrieri în BAR1 doar pentru plăcile schimbate, în rafale de cel mult 64 KiB; cât `board_busy`, cel mult ~10 cadre/s.
3. Firul antrenării legat și rezervat pe un procesor (`sched::pin_current` + `sched::reserve`, P6-386).
4. „Oprește antrenarea” de la distanță = aceeași cale ca Esc (`Clock::abort_requested` → `GpuError::Aborted`); restul
   controlului rămâne refuzat cât rulează placa.

**Proba (CERERE, când OS-ul are 2.3 / punctele 2–3):** `--pasi-513 400` la lot 6, 8 blocuri de 50 de pași alternate A (fără
sarcină) / B (un fir pe alt procesor schimbă tot ecranul de 10 ori pe secundă și îl trece prin codorul telecomenzii, fără
rețea). Un rând pe bloc:

```
… antrenare #513 pe placa (arena in VRAM): ecran in antrenare (C-198 2.4): bloc 2 B (sarcina ecranului 10 cadre/s, tot ecranul): 50 pasi, pasul intreg median 70420 us, placa median 70310 us, cadre 352 din 352 cerute, cel mai lung gol intre cadre 140 ms
```

**Predicția și regula (scrise înainte):** E1 pasul întreg B / A ≤ 1 010 ‰ (predicție DA 85 %, 1 000–1 004 ‰); E2 în fiecare
bloc B cadre ≥ 90 % și niciun gol peste 1 s (DA 80 %); E3 400 / 400, 0 nenumere, TRECE (DA 95 %); E4 informativ placa B / A
998–1 002 ‰ (85 %). 2.4 trece = E1, E2, E3 DA.
