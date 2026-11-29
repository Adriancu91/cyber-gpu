# C-168 p.3 — pasul P3k pe placă (tot pasul la 100 KiB, cu v9) comparat cu estimarea (sesiunea 302, 29 nov 2026)

Sursa: `Cyber-hub/rezultate/os-automat/2026-11-29/ciclu-auto-20261129-1004.txt` (lot 2) și `…-1009.txt` (lot 6), rândul
`--pas-v9 --pas-100k` peste P5e (`--pas-coada-pf --pas-rezidual-inainte-lipit`). Martorul la 64 KiB fără v9: `2026-11-28/ciclu-auto-
20261128-2314.txt` (lot 2) și `…-2325.txt` (lot 6, os-516). Cifrele sunt MĂSURATE (mediana pe 10 pași, profilul pe programe al OS-ului);
diferențele sunt CALCUL; explicațiile DEDUS.

## 1. Ce a dat placa
- **Lot 2:** 48 079 → **47 683 µs** (−0,40 ms, 21 475 simb/s); oracolul pasului mixt **ACELEAȘI NUMERE** (pașii 1–6) → TRECE.
- **Lot 6:** 115 895 → **114 940 µs** (−0,96 ms, **26 726 simb/s**, cel mai rapid pas măsurat); pierderile și normele **identice
  cifră cu cifră** cu pasul la 64 KiB (9,8716 … 9,9388) — v9 dă biții lui `mm_tc`, ca v8n. „NU TRECE” e cel cunoscut (date sintetice,
  lr 1e-3, pierderea crește; la fel la os-514 / 515 / 516).
- OS-ul a încărcat doar `v9n_nn` și `v9n_nt` (nu `v9n_tn`: dW nemăsurat în fereastră) → la lot 6 **49** de lansări v9 (36 + 13),
  cele 37 de dW au rămas pe `mm_tc_v8n` (acum la 100 KiB).

## 2. Unde s-a dus timpul (lot 6, profilul pe programe, 64 KiB → 100 KiB)

| Programe | 64 KiB (os-516) | 100 KiB (P3k) | Δ |
|---|---|---|---|
| `mm_tc_v8n` (86) → `v8n` 37 + `v9n_nn` 36 + `v9n_nt` 13 | 52 195 | 28 246 + 12 546 + 8 207 = 48 999 | **−3 196** |
| `mm_tc_v8n_res` (24, `TB`) | 9 176 | 9 735 | +559 (+6,1 %) |
| `mm_tc_v8n_geluf` (12, `TB`) | 8 739 | 9 511 | +772 (+8,8 %) |
| `mm_tc_v8n_gelu` (12) | 8 618 | 8 858 | +240 (+2,8 %) |
| `attn_back_tile0_tc_v4` (12) | 6 389 | 6 665 | +276 (+4,3 %) |
| `ln_fwd` (25) | 1 421 | 1 526 | +105 (+7,4 %) |
| `ln_back_res`, `attn_fwd_tc`, `attn_back_tile_tc16_v4`, `v7`, restul | | | +~60 |
| **Pasul** | 115 895 | 114 940 | **−955** |

## 3. Verdictul
| # | Prezis | Ieșit | Verdict |
|---|---|---|---|
| lot 2 = oracolul | aceleași numere | aceleași numere | **CONFIRMAT** (placa) |
| Z7 (revizuit în sesiunea 301) | lot 6 −2…−8 ms (35 %) | −0,96 ms | **RATAT** (câștig mai mic) |
| Z6 | programele fără memorie comună ±3 % | `ln_fwd` +7 %, restul ±3 % | **RATAT parțial** |

De ce mai mic (DEDUS): (1) v9 a câștigat ~3,2 ms, cât estimam; (2) dar **~2,0 ms s-au pierdut pe programele care nu sunt v9** la
100 KiB: cozile `TB` (`_res` +6 %, `geluf` +9 % — exact ce arătase os-521 pentru v8n pe `TB`), `gelu` +3 %, atenția 0 +4 %,
`ln_fwd` +7 %. (3) dW nu a trecut pe v9 (`v9n_tn` neîncărcat).

## 4. Ce urmează (exact ce adresează P3m)
Pierderea de ~2,0 ms e pe lansările **care nu sunt v9** → treapta pe lansare (nota `integration/cyber-universe/C-168_P3m_treapta-pe-lansare.md`,
sesiunea 302) le ține la 64 KiB. Estimarea W7 rămâne −0,5…−2 ms față de P3k; după cifrele de aici (DEDUS): până la **~−2 ms** dacă
schimbările de treaptă sunt ieftine (cu setul OS-ului, nn + nt: 49 de lansări la 26; schimbările de treaptă se numără la împachetare).
