# C-210 M-1 pe placă — verdictul (nota centrului 24 dec 20:53)

Sesiunea Cyber-GPU 500, 24 dec 2026 21:07– (ora României), în cloud, **FĂRĂ placă**. Sursa cifrelor: `rezultate/2026-12-24-workstation-m1/REZULTAT.md`
din hub (`cand-834a` = OS `fa2e17d`, lista `ceas 120`, 18:44–20:44, tăiată de ceas la ultima formă). Etichete: **MĂSURAT** (de pe placă, din
raport), **CITIT** (din codul OS / al nostru), **CALCUL** (aritmetică pe cifre măsurate). Regulile sunt cele scrise ÎNAINTE: pragurile centrului
(`studiu/2026-12-23_programul-x10/PROBE-1.md`) și toleranța noastră + predicțiile (`docs/C-210_M1_STAREA_IN_RAM.md` §4–§5, 23 dec; R-C2 în
`docs/C-210_M1_CEAS.md`). Nicio regulă nu s-a schimbat după cifre. Citirea mecanică: `model_mare::judge_state_ram_probe` + `speed_ratio_on`
(doar adăugări), **T514 3/3 PASS** (`crates/nvidia-ga104/tests/c210_m1_verdict.rs`).

## 1. Verdictele pe reguli

| Regula | Ce spune raportul (MĂSURAT) | Verdict | Predicția noastră |
|---|---|---|---|
| **M-1a** (toleranța noastră \|Δ\| ≤ 1e-5, mai strictă decât 0,002) | 12 × 768, 200 de pași: 4,639295 la placă, V și MV | **DA** (V și MV) — rândul „IDENTICE bit cu bit” și SHA-256 de la capăt n-au mai rulat | DA 90 % — împlinită |
| **M-1b** pe pasul probei | 7.173,5 / 7.235,0 / 7.297,5 ms → 99,1 % (V), 98,3 % (MV) | DA literal, **dar nu e pasul rapid** (§2) — nu-l folosim ca dovadă | — |
| **M-1b** pe pasul rapid (CALCUL, §3) | +61,5 / +124,0 ms adăugate la 273,3 ms (martorul 6 × 4, os-630) | **V 81,6 % → DA; MV 68,8 % → NU** (CALCUL, nemăsurat pe pasul rapid) | „MV pică, V trece” 75 % — împlinită în CALCUL |
| **M-1c** (26 × 768, ≥ 196 M, V) | 175 din 200 de pași, pierderea 9,861 → 1,7765, nimic nefinit; rândul „liber” al formei lipsește | **NEDECIS** (tăiat de ceas; pe o rulare tăiată nu dăm DA). Liberul DEDUS de poartă: 7.372 − 6.695 = 677 MiB ≥ 300 | „cu V trece probabil” 60 % — nedecisă |
| **R4** memoria (CALCUL-ul nostru, 23 dec) | +324 / +649 MiB la 12 × 768; porțile 26 × 768: −282 / +421 / +1.124 | **DA** — la MiB (la 7.372 liberi: −179 − 102, +523 − 102, +1.226 − 102) | DA 80 % — împlinită |
| **R5** prețul pe pas (benzile scrise înainte) | V +61,5 ms (banda +58…+64), MV +124,0 (banda +115…+127) | **DA** (ambele în bandă) | DA 85 % — împlinită |
| **R-C2** (cu `pe parcurs` + rutina) | primul `pe parcurs` după 62 s; proba ~2 h 20 min; pierderile la fel | **NU** (≤ 10 s: NU; ≤ 30 min: NU; biții: DA cât s-a văzut) | 95 % / 70 % / 95 % — ratată la timp |

**Verdictul M-1 după regula centrului:** încă **nu** „încape ×2”: M-1a trece, M-1c e nedecis (25 de pași lipsă și rândul de memorie), iar
M-1b pe pasul rapid e doar CALCUL. Ce se vede: forma **V** e cea care ar da „încape ×2” (81,6 % ≥ 75 %); forma **MV** ar da „încape, dar scump”.

## 2. De ce pasul probei ține 7,2 s (CITIT + CALCUL)

Proba nu folosește lanțul rapid. `state_ram_run_steps` (OS `fa2e17d`, `kernel/src/drivers/gpu_i14.rs`) împachetează listele cu
`train_step::pack_mixed`, care pune **toate înmulțirile pe primul program cu nuclee tensoriale, `mm_tc`** (`mm_tc::MM_TC`, `f60cd944…`),
MĂSURAT pe qkv-513 la **21,15 ms = 1,03 TFLOP/s**. Pasul rapid (#513, `--pas-q8` cu `-wq`, A1, `-wqa`, `-cst`, `-pmax`) folosește programele
noi (`mm_tc_v10*`, q8) prin `pack_mixed_fast*`, la ~26 TFLOP/s efectiv.

CALCUL (T514c): un pas = 6 × greutățile din înmulțiri × simboluri; 24 de ferestre × 513 = 12.312 simboluri pe pas în ambele forme.
- 12 × 768: **7,20 TFLOP** → la 1,03 TFLOP/s **~6.994 ms**; MĂSURAT **7.173,5** (în 3 %; restul = atenția, LN, pierderea, optimizatorul).
- 26 × 768: **14,52 TFLOP** → **~14.101 ms**; MĂSURAT **~14.558** (în 3 %).
- Același lucru, pasul rapid: 273,3 ms → **×26** mai repede.

Deci: **nu e o greșeală a stării în RAM** și nici a plăcii; e alegerea programelor în probă (proba e corectă la biți, dar lentă). Același
lucru explică de ce ceasul de perete ≈ timpul plăcii (7.254 față de 7.177 ms): placa lucrează aproape tot timpul, procesorul doar așteaptă.
**Greșeala noastră:** în `docs/C-210_M1_CEAS.md` am socotit timpul plăcii cu pasul de 273 ms („inclus în ambele coloane”) — de aici
„≤ 30 min” (R-C2) în loc de ~2 h. Primul `pe parcurs` după 62 s: rândurile probei încep abia după proba RAM ↔ VRAM din același rând
(`--ram-vram`): CITIT, `ram_vram_probe` rulează înaintea `state_ram_probe` (`gpu_i14.rs` r. 3526 / 3550); durata ei nu e separată în raport.

## 3. Ce înseamnă cele 61,5 ms pentru pasul rapid (CALCUL)

- **Timpul e al legăturii, nu al probei:** v (373 MiB) urcat la 11.780 MB/s și coborât la 13.529 MB/s (MĂSURAT, proba RAM ↔ VRAM)
  = **62,1 ms**; în pas s-au măsurat **61,5 ms**. MV = de două ori (124,0). Nu depinde de cât de repede e restul pasului.
- **Copiile nu se suprapun azi cu calculul** (CITIT: ultimul micro-lot, bucățile optimizatorului și copiile pleacă într-o singură trimitere,
  pe același canal, una după alta). Deci pe pasul rapid se adună la fel: **V 273,3 → ~334,8 ms (81,6 %), MV → ~397,3 ms (68,8 %)**.
  Aceeași socoteală ca a centrului (+22 % / +44 %).
- **Unde contează de fapt:** la 12 × 768 starea încape pe placă (+1.686 MiB) — acolo RAM-ul nu aduce nimic. La **26 × 768** (unde starea pe placă
  NU încape) prețul e de două ori mai mare în ms (752 MiB pe drum), dar pasul e și el mai lung: pasul DEDUS cu V ~766 ms la 3 × 8
  (`docs/C-210_M1_STAREA_IN_RAM.md` §6), din care ~123 ms legătura → ~84 % din „același pas fără legătură” (DEDUS, nemăsurat).
- **Ce ar ascunde prețul (doar idee, nimic scris):** suprapunerea copiilor cu drumul înapoi al ultimului micro-lot, strat cu strat (v-ul stratului L
  urcă în timp ce se calculează stratul L − 1; 2 locuri mici pe placă). Cere un al doilea canal sau semafoare între motorul de copiere și calcul —
  **comenzi noi pentru placă**, deci o probă nouă, doar cu „da”. Mecanismul (2) din PROBE-1 (starea pe 8 / 16 biți) rămâne parcat (SG-8).

## 4. Ce propun (pentru OS și centru; nu schimbă nicio regulă)

1. **M-1c întreg:** rândul cu doar 26 × 768 (V), 200 de pași: ~14,6 s × 200 ≈ **49 min** + pornirea → `ceas 75`. Rândul trebuie să scrie și
   liberul formei (lipsea din raport). MV la 26 × 768 doar dacă V iese sub 300 MiB (regula din §7 a notei din 23 dec).
2. **M-1b pe pasul rapid (pasul care decide):** starea în RAM legată în drumul #513 (`pack_mixed_fast*`), sub o opțiune oprită implicit;
   proba = martorul 6 × 4 + V, 200 de pași. Predicția (scrisă acum, înaintea cifrei): **pasul V − martor = +59…+65 ms (85 %); raportul
   0,80…0,83 (80 %); pierderile la bit (90 %)**. Regula: M-1b DA dacă raportul ≥ 0,75. Rândul îl scrie sesiunea OS.
3. **M-2 pe aceeași probă lentă:** 12 × 768 × 2 forme × 200 × ~7,2 s ≈ 48 min + 26 × 768 P comun 200 × ~14,5 s ≈ 48 min → **~1 h 40 min**:
   nu încape sigur în `ceas 120` cu pornirile; în două liste (12 × 768; apoi 26 × 768) sau, mai bine, pe drumul rapid ca la (2).

## 5. Proba DP (de la 17:59): NU A RULAT — de știut

`rezultate/2026-12-24-workstation-dp/REZULTAT.md`: toate cele 4 rânduri refuzate corect de OS (pachetul A2 de pe disc are faza pe bucăți, K = 4;
rândurile n-aveau `--faza-bucati`), nimic trimis, punctul 88.000 neatins (același sha256). DP-1…DP-4 **NEMĂSURATE**; predicțiile și regula
din `docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md` rămân neschimbate până la rândurile noi ale OS-ului.
