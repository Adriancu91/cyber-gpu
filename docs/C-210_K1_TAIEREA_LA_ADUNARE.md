# Predarea e25-revizie-motor: K1 (tăierea normei la adunare) și K4 (copia `acc = g`)

**Sesiunea Cyber-GPU 484, 23 dec 2026, cloud, FĂRĂ placă.** Totul de aici e **SIMULARE** (modelul `gpu-sim`) sau citire de cod.
Sursa: `PREDARE → cyber-gpu` din `stare/e25-revizie-motor.md` (hub), constatările în `echipa-25/e25-revizie-motor/CORECTITUDINE.md`.
Nota centrului (SARCINA.md, 18:05): „K1 a mers la Cyber-GPU, la sesiunea OS și la Kronos”.

## 1. Ce spune revizia

- **K1:** OS-ul (`gpu_i14.rs:17856`, și 17854 la F7) cere lista pasului cu `step_mixed_accum(…, step, scale, 2)` — un 2 scris de mână —
  deși adună **4** micro-loturi (`--adunare-loturi-4`) și scrie la `res + 16` valoarea 1/(S·4). Pragul normei în listă e atunci
  `MAX_NORM · S · 2`, iar norma calculată e a sumei, `S · 4 · ‖media‖` → tăierea pornește la **‖media‖ = 0,5**, nu la 1,0 ca la
  Kronos (`clip_grad_norm_(…, 1.0)`). La 3 × 8 cu același 2: pragul 0,25.
- **K4:** la zonele comune (C-205), lista micro-lotului 0 (`micro_mixed_shared`) vine **fără** copia `acc = g`; copia e separată
  (`first_copy`). Dacă legarea o uită, adunarea se strică fără eroare.

## 2. Predicțiile (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma: `antrenare mini` a OS-ului (ca T415: vocabular 16 384, context 32, E 64, 4 capete, 2 straturi, lot 2 × 32, S = 1024), n = 4.
„Coeficientul adevărat” = coeficientul citit la `res + 20` × S · 4 (cel pe care îl vede AdamW pe media gradienților).
‖media‖ = norma citită la `res[0]` / (S · 4).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| K1-1 | Lista noastră (`Accum::micro_mixed`, n = 4) taie la 1,0 | coeficientul adevărat = min(1; 1 / (‖media‖ + ε')) cu abatere relativă ≤ 1e-5, la fiecare din 3 pași | DA, 95 % |
| K1-2 | Lista ca în OS (`step_mixed_accum(…, 2)` cu adunarea și 1/(S·4) de la n = 4) taie la 0,5 | coeficientul adevărat = min(1; 0,5 / ‖media‖) cu abatere ≤ 1e-5 | DA, 95 % (adică defectul există, cum spune revizia) |
| K1-3 | Defectul se vede pe greutăți | după 3 pași, lista ca în OS e mai departe de oracolul PyTorch decât lista noastră (doar dacă măcar un pas are ‖media‖ > 0,5) | DA, 70 % (AdamW e aproape orb la un factor constant; se vede doar dacă tăierea diferă între pași) |
| K1-4 | Paza `Accum::check_clip` | primește toate listele noastre (n = 1, 2, 4, 8; `micro_mixed`, `micro_mixed_shared`, `step_mixed_accum_until_opt`) și refuză lista cu 2 la n = 4 și la n = 8 | DA, 95 % |
| K4-1 | `Accum::micro_mixed_shared_all` (listele celor n micro-loturi, copia lipită de micro-lotul 0) | la bit cu T495 (lanțul de azi cu `first_copy` trimis separat): pierderi, norme, greutăți după 3 pași | DA, 95 % |
| K4-2 | Copia uitată se vede | fără copie, pierderea pasului 1 e **aceeași la bit** (nu prinde nimic), dar norma pasului 1 diferă de cea cu copie | DA, 90 % |

Ce e nou pentru placă: **nimic** — paza citește doar argumentele listei pe procesor (la 0x4c în argumentele `opt:norma-*`); nu
există program nou, registru nou sau comandă nouă. Reparația propriu-zisă (rândul 17856 din OS) e a sesiunii OS.

## 3. Rezultatul (T501 4/4 PASS, SIMULARE, `tests/sim_e25_k1_taierea.rs`)

| # | Cifrele (SIMULARE) | Verdict |
|---|---|---|
| K1-1 | lista noastră, (‖media‖, coeficientul): pas 1 (1,522; 0,657), pas 2 (1,090; 0,917), pas 3 (0,999; **1,000**) = min(1; 1/‖media‖) | **DA** |
| K1-2 | lista ca în OS: pas 1 (1,522; 0,328), pas 2 (1,090; 0,459), pas 3 (0,999; **0,500**) = min(1; 0,5/‖media‖) | **DA — defectul K1 e real** |
| K1-3 | abaterea greutăților de oracolul PyTorch după 3 pași: noi 4,47e-4, ca în OS 6,35e-4 | **DA** |
| K1-4 | `check_clip` primește toate listele noastre (n = 1, 2, 4, 8; trei construcții, simplu și cu lipiri) și refuză lista cu 2 la n = 4 (prag 0,5) și n = 8 (prag 0,25); refuză și un S greșit | **DA** |
| K4-1 | `micro_mixed_shared_all` în ordine = `micro_mixed`, la bit (pierderi, norme, greutăți; simplu și cu lipiri) | **DA** |
| K4-2 | fără copie: pierderea pasului 1 identică la bit (9,674925), norma pasului 1 6 234,5 → 5 786,0 | **DA — și regula DP-1 (doar pierderea pasului 1) n-ar vedea uitarea** |

Pasul 3 (‖media‖ = 0,999) e exact cazul din revizie: Kronos nu taie (coeficient 1), lista OS-ului de azi taie la jumătate.

## 4. Ce înseamnă pentru antrenările de azi (CALCUL, nu măsurat)

- AdamW e aproape orb la un factor constant: când **toți** pașii sunt tăiați (începutul) sau **niciunul** (norme sub 0,5: 0,35–0,44
  la pașii 78 000–117 000 din 23 dec, după revizie), diferența e foarte mică. Strică doar pașii cu ‖media‖ între 0,5 și 1,0 (și vârfurile).
- La 3 × 8 (probele M-1 și DP) cu același 2: pragul 0,25 — mai des tăiat decât la 6 × 4. **Probele M-1 / DP rămân valabile ca măsurători**
  (toate brațele au aceeași listă; DP-1 și M-1a compară la pasul 1 sau între forme cu aceeași regulă), dar nu sunt rețeta lui Kronos.
- Reparația e în OS: `acc_n` în loc de `2` la `gpu_i14.rs:17854` și `17856`, plus `Accum::check_clip` înaintea trimiterii (altfel
  „NU A RULAT”) și pragul în raport din `clip_threshold` (în loc de „tăiere 1,0” scris fix). Schimbă drumul implicit al antrenării →
  „un singur lucru nou pe Release” (REGULI §6): propun să intre **înaintea** antrenării mărite (S222), nu peste probele de acum.

## 5. Celelalte constatări ale reviziei (unde sunt și ce fac)

- **K2, K5, K6, K8**: în OS (`gpu_i14.rs`) — ale sesiunii OS; nu le ating. **K3** (`tools/nak/q8_div.glsl`, NaN prin `clamp`): programul
  e al nostru, dar o schimbare = alt program pe placă (alt SHA-256) → nu fără probă; propunerea „contor de nefinite” rămâne pentru o comandă.
- **K7** (`LOSS_SCALE_513 = 16384` la 3 072 de simboluri pe micro-lot): constanta e a noastră; schimbarea ar schimba biții de azi → rămâne
  neschimbată; de încercat doar cu proba de 200 de pași a M-1a ca pază, la o comandă.
