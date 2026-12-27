# C-210 — proba scurtă GC (`--garda-creste 250`, `cand-857g`): VERDICTUL față de predicție (+ CGQ-2′)

Sesiunea 528 (27 dec 2026, ~14:10 ora României, cloud, fără placă). Cerută de nota centrului C-210 din 27 dec 12:55
(„Cyber-GPU: verdictul vostru pe predicție”) și de pasul A1 din `centru/PLAN-5-IANUARIE.md`.

**Cifrele de pe placă** (MĂSURAT de centru, 27 dec 11:44–12:44, `cand-857g` = OS `a9819f2`, biblioteca `367721c`):
`rezultate/2026-12-27-workstation-gc/REZULTAT.md` și raportul pe rânduri `rezultate/os-automat/2026-12-27/ciclu-auto-20261227-1244.txt`
(citit de noi rând cu rând). **Predicția și regula** au fost scrise înainte, la 26 dec ~22:20 (`C-210_GARDA_CRESTE_PROBA.md`,
`cyber-gpu` `1178405`; în hub `integrare/cyber-gpu/C-210/predictie_C-210_garda_creste_proba.md`); CGQ-2′ în `C-210_CHEIA_G_ERATA.md`
(`5d25032`). Nimic din ele nu se schimbă aici.

## 1. Verdictul GC-1 … GC-5 (regula: TRECE doar cu GC-1, GC-2, GC-3 DA)
| # | Predicția (prob.) | Ce a ieșit pe placă (rândul din raport) | Verdict |
|---|---|---|---|
| GC-1 | 88.001–90.539 la bit cu `cand-834i`: 25 / 25 rânduri; la 90.290 aceleași 3 încercări și același loc `straturi.1.atentie.in_proj_bias` (92 %) | `compara_pas_lung.py` rulat **și de noi** (martor `ciclu-auto-20261226-0354.txt`, `--de-la 88001 --pana-la 90539`): **25 comune (88.100…90.500), 25 identice → IDENTICE**. R. 330 / 337 / 339: 16.384 NaN → 8.192 NaN → 4.096 NaN → 2.048 bun, pierderea 2,7153902 la toate. R. 331: primul nefinit `straturi.1.atentie.in_proj_bias` (128 NaN, 1 −inf) | **DA** |
| GC-2 | rândul de pornire cu `(creste la 250)` și `S acum 16384`; S urcă după exact 250 pași buni: 4.096 după 90.539, 8.192 după 90.789, 16.384 după 91.039; cuvântul rescris și citit înapoi, `aceeasi S: DA` (90 %) | r. 295: `S acum 16384 … (creste la 250)`; r. 341 / 343 / 345: exact acești pași; scrierile 1…7 ale cuvântului (r. 329–346), toate `aceeasi S: DA` și `CITIT INAPOI`; biții cuvântului 0x37800000 / 0x38000000 / 0x38800000 / 0x39000000 = 1/(S·n) pentru S = 16.384 / 8.192 / 4.096 / 2.048 | **DA** |
| GC-3 | toate numere, niciun `Stop`, `puncte de control scrise in aceasta rulare: 0`, sha256 la pornire `e01eb2b4…` (95 %) | r. 1495: `97119 / 97119 pasi … toate pierderile si normele numere: DA`; r. 455: `puncte de control scrise in aceasta rulare: 0`; r. 291: `e01eb2b4f55cdf0f…de9a` | **DA** |
| GC-4 (inf.) | nicio depășire nouă după 90.290 (80 %) | r. 347 (capătul, 97.119): `pasi sariti 3 (la rand acum 0); 6080 pasi buni` — pe 91.040–96.289, unde G = 2.000 stătea sub plafon, s-a mers la 16.384 fără refacere | **DA** |
| GC-5 (inf.) | de la 90.600 rândurile nu mai sunt la bit (85 %); pierderea medie 91.000…97.000 în ±0,02 de `cand-834i` (70 %) | `compara_pas_lung` 90.540–97.119: **66 / 66 diferite**, cea mai mare abatere pe un rând 0,01254 (deci orice medie e în ±0,0126); pe rândurile mari 91.000, 92.000 … 97.000 (7): media 2,35694 → 2,35819 (**+0,0012**) | **DA / DA** |

**TRECE: GC-1, GC-2, GC-3 DA**; GC-4 și GC-5 DA. **5 / 5 DA, 0 NU, 0 NEDECIS.** Proba a ajuns la 97.119 (peste pragul 91.040 cerut de GC-2).

**CGQ-2′** (scris înaintea probei, 95 %): copia 88.000 (fără chei ale pazei) cu `--garda-scara --garda-creste 250` → primită, rândul
`garda_creste: punct lipsa, rand 250: DA` → r. 293–294: `REIAU … dupa pasul 88000` și exact acest rând → **DA**. Rămân CGQ-1 și CGQ-3
pentru prima noapte cu cheia (cheia G scrisă la primul punct și citită la a doua pornire); verdictul CGQ întreg abia atunci.

## 2. Biblioteca dă exact rândurile plăcii (T533, CALCUL)
`crates/nvidia-ga104/tests/calc_c210_gc_verdict.rs`: `ScaleGuard` neschimbat (G = 250), pașii 88.001–97.119 cu depășirea la 90.290 →
cele 3 rânduri după refaceri, cele 3 după urcări și rândul de la capăt sunt **la caracter** cele de pe placă (copiate din raport);
cuvântul scris de 7 ori (1 la pornire + 3 refaceri + 3 urcări = r. 347 „de 7 ori”); pași sub plafon: 90.290…91.039 = **750**. 1 / 1 trece.
Pe lângă T530 W7 (scris înainte, până la 97.297 → 6.258 buni): 97.119 − 91.039 = 6.080, cât a scris placa.

## 3. Ce mai e de citit din aceeași rulare (informativ, nu schimbă verdictul)
- **Viteza:** 340,933 ms pe pas întreg, placa 271,316 ms (un loc de lot, forma probei; proba pazei ~338). Cele 3 refaceri: 978 ms în total.
- **Discul:** primul `antrenare punct-513`: `punct.ck` = 117.064, sha256 `20a67755…1c8c` (neschimbat după noaptea 2). Al doilea nu a rulat
  (R40-3, `ore-max 1`) → suma de după probă se citește la lista următoare (centrul o pune prima). Dacă iese alta decât `20a67755…`, e o
  problemă a OS-ului (rularea cu `--nefinit-unde` nu trebuie să scrie nimic), nu a pazei.
- **Reper pentru ZQ-3 (ZERO-ACC), scris acum, înaintea probei ZERO-ACC:** pe `cand-857g` (fără schimbarea OS) r. 1446:
  `cuvinte VRAM negolite: 98032138 la inceputul pasilor, 0 la pornirea ceasului`. ZQ-3 (≤ 1.000 după schimbare) se judecă față de acest
  rând; regula ZQ-1…3 din `C-210_ZERO_ACC.md` rămâne neschimbată.

## 4. Ce înseamnă (și ce nu)
- La regula lui Kronos (S248: M ≤ N / 10), o depășire ca la 90.290 ține acum S sub plafon **750** de pași, nu 6.000. G = 250 poate intra în
  pre-înregistrarea liniei noi, același pe toate brațele — **hotărârea e a lui Kronos / Adrian**, nu a noastră.
- **Nu spune:** costul la calitate al pașilor la S mic (nemăsurat; aici 750 de pași, pierderea la +0,0012 în medie); dacă G = 250 aduce mai
  multe depășiri pe o noapte întreagă (aici: niciuna în 6.080 de pași la plafon); paza în primii pași ai unei linii pornite de la zero (L-3,
  rămâne pentru A6).
- Biblioteca neschimbată. Nimic nou pentru placă.

## 5. Următorul pas Cyber-GPU (ordinea din `C-210_PLAN_5_IANUARIE.md`)
A1 închis aici → **L-1** (V-ul tokenizerului de la Kronos; azi V = 16.384 / ctx 512) → **A2** (ZQ-1…3 la proba ZERO-ACC, cu reperul de mai sus)
→ **A3** (predicția rândului nopții la 16 × 768 cu `--garda-creste 250`, scrisă înaintea probei, pe rândul din cererea OS) → A4 / A6.
