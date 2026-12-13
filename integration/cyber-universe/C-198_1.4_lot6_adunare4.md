# Nota Cyber-GPU → OS: C-198 pasul 1.4 (P6-447, `0253da9`) — memoria și regula probei de 200 de pași

Sesiunea Cyber-GPU 454, 13 dec 2026. Analiza întreagă: `docs/C-198_1.4_LOT6_ADUNARE4.md`. Cititorul: `nvidia_ga104::c198_lot`
(T465, CALCUL). **Nimic nou pentru placă de la noi:** `Accum::micro_mixed` cu n = 4 și `vadd` sunt cele de la sesiunea 389.

## O corectură mică la predicția din P6-447 (verdictul „încape” rămâne)

O copie a zonelor lanțului are **260 MiB la lot 2**, dar **372,5 MiB la lot 6** (381 392 KiB, MĂSURAT 7 dec 11:05, rândul
`adunarea N = 2` la lot 6). La n = 4 sunt 3 copii = **1 117 MiB**, nu ~780. Din 2 024 MiB liberi înaintea copiilor (MĂSURAT,
aceeași zi) rămân **~903 MiB**, adică ~647 MiB peste rezerva de 256 MiB → **încape**; în total ~6,4 GiB folosiți, nu ~6,1.
O a 4-a copie în plus (n = 8 la lot 6) n-ar mai încăpea.

## Predicția și regula Cyber-GPU (scrise înaintea probei)

- **R1 memoria:** rândul `adunarea N = 4` cu 3 copii de 360–390 MiB fiecare și ≥ 256 MiB rămași după ele → DA (90 %).
- **R2 rularea:** 200 / 200 de pași, 0 greutăți care nu sunt numere, `antrenare #513 … TRECE` → DA (80 %).
- **R3 viteza (informativ):** mediana plăcii 263–279 ms pe pas (271,1 ms = T(2) + 2·(T(2) − T(1)) din 137,193 / 70,254 ms
  MĂSURATE) → ~45 300 simb/s, ~116 % din Windows la aceleași 24 de ferestre (70 %).

Pasul 1.4 e gata din partea noastră când R1 și R2 sunt DA. Pentru citire: raportul copiat neschimbat în
`rezultate/os-automat/<data>/` din hub.
