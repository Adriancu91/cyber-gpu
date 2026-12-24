# C-210, nota centrului 24 dec 07:44 — 16 × 768 la 6 × 4: încape? (CALCUL, fără placă)

Sesiunea Cyber-GPU 495, 24 dec 2026 (cloud, fără placă). Întrebarea (a) a centrului: **16 × 768 la 6 × 4 micro-loturi încape în placă
pe `cand-801m` fără starea în RAM?**, cu cifra de MiB liberi. Răspunsul e o socoteală a bibliotecii (`model_mare::gate`), nu o măsurătoare:
nimic de aici nu a rulat pe RTX 3070 Ti. Testul: T511 (`crates/nvidia-ga104/tests/calc_c210_b16_6x4.rs`).

## 1. Ce are fiecare candidat (citit din `cyber-universe` și `laborator-tuf/teste-os.md`)
| Candidat | OS | Ce are pentru drumul nopții | Proba M-1 (`--stare-ram`) | Proba M-2 (`--p-comun`) |
|---|---|---|---|---|
| `cand-801m` | `748dc1e` (P6-596) | bucla nopții doar pe forma #513 (12 straturi, L2), fără zone comune | da (reluată) | **nu** (P6-597 e după) |
| `cand-801n` | `1017dd3` (P6-600) | + `--zone-comune`, `--greutati-o-data` (oprite implicit, doar 2 / 4 micro-loturi); tot doar 12 straturi (L2) | da | da |
„P comun” și „fără `acc`” (VITEZA nr. 5) există doar în bibliotecă și în probe, **nu în bucla nopții** din OS.

## 2. Predicțiile (scrise ÎNAINTEA testului; regula nu se schimbă după cifre)
Liberul: 7 372 MiB (MĂSURAT, proba din 23 dec 18:35) și 7 474 MiB (MĂSURAT, mai vechi). Rezerva 256 MiB; „încape” = cel puțin 512 MiB
peste rezervă, „la limită” = 0 … 512 (pragurile `model_mare`, neschimbate). Starea AdamW pe placă la toate.
| # | Forma (16 × 768, lot 6 × 4) | Regula (DA dacă) | Predicția |
|---|---|---|---|
| B16-1 | ca azi (n − 1 copii ale zonelor) | NU ÎNCAPE la ambele, lipsesc 1 000 … 1 300 MiB la 7 372 | DA, 90 % |
| B16-2 | zonele comune (`--zone-comune`, `cand-801n`) | LA LIMITĂ la ambele, marja 150 … 350 MiB la 7 372 | DA, 85 % |
| B16-3 | zonele comune + P comun | ÎNCAPE la 7 372, marja 1 000 … 1 500 MiB | DA, 75 % |
| B16-4 | zonele comune + fără `acc` (câștigul = `acc` − tabelul de 48 MiB) | ÎNCAPE la 7 372, marja 550 … 750 MiB | DA, 80 % |
| B16-5 | P comun fără zonele comune | NU ÎNCAPE la 7 372 (lipsesc 0 … 400 MiB) | DA, 55 % |
| B16-6 | 3 × 8 cu zonele comune (pentru comparație) | ÎNCAPE la 7 372 | DA, 90 % |
| B16-7 | pasul (DEDUS, `step_us`) la 6 × 4 cu zonele comune | 330 … 380 ms | DA, 85 % |

## 3. Rezultatul (T511 1/1 PASS, CALCUL; `crates/nvidia-ga104/tests/calc_c210_b16_6x4.rs`)
16 × 768 = 126 383 616 greutăți; `acc` 483 MiB; „fără `acc`” câștigă 434 MiB. Marja = peste rezerva de 256 MiB.
| Forma (16 × 768) | Pe placă | Marja la 7 372 | Marja la 7 474 | Cuvântul porții |
|---|---|---|---|---|
| 6 × 4, ca azi (n − 1 copii ale zonelor) | 8 309 MiB | −1 193 | −1 091 | NU ÎNCAPE |
| 6 × 4, zonele comune | 6 915 MiB | +201 | +303 | LA LIMITĂ (doar probă scurtă) |
| 6 × 4, zonele comune + P comun | 5 835 MiB | +1 281 | +1 383 | ÎNCAPE |
| 6 × 4, zonele comune + fără `acc` | 6 481 MiB | +635 | +737 | ÎNCAPE |
| 6 × 4, zonele comune + P comun + fără `acc` | 5 401 MiB | +1 715 | +1 817 | ÎNCAPE |
| 6 × 4, P comun fără zonele comune | 7 229 MiB | −113 | −11 | NU ÎNCAPE |
| 3 × 8, zonele comune | 4 794 MiB | +2 322 | +2 424 | ÎNCAPE |
Pasul la 6 × 4 cu zonele comune: ~356 ms (DEDUS, ±15 %). **Predicțiile B16-1 … B16-7: toate DA.**
Regula pentru cifra de pe placă: 16 × 768 la 6 × 4 cu zonele comune ține **6 915 MiB**; e LA LIMITĂ dacă liberul MĂSURAT înaintea arenei e între
7 171 și 7 683 MiB și ÎNCAPE peste 7 683 MiB. Liberul îl scrie proba M-1 (`--stare-ram`) în raport — acolo se pune cifra, nu aici.

## 4. Răspunsurile Cyber-GPU la nota 07:44
**(a) Pe `cand-801m`: NU.** (1) Bucla nopții primește doar forma #513 de 12 straturi (L2 din `echipa-25/e25-revizie-motor/DRUMUL-B.md`): un pachet
de 16 straturi e refuzat cu mesaj înainte de pasul 1, nu strică nimic. (2) Chiar cu forma din rețetă, `cand-801m` n-are zonele comune în bucla
nopții: la 6 × 4 lipsesc ~1 193 MiB. Pe `cand-801n` cu `--zone-comune`: **LA LIMITĂ, +201 MiB** (CALCUL) — după poarta noastră doar probă scurtă,
nu noapte. O noapte de 16 × 768 fără starea în RAM cere una din: 3 × 8 cu zonele comune (+2 322 MiB; OS-ul are azi doar 2 / 4 micro-loturi, L3),
sau 6 × 4 cu zonele comune **și** P comun (+1 281) sau fără `acc` (+635) — ambele doar în bibliotecă, nelegate în bucla nopții.
**Rândul de coadă din pachet (`--start-pachet`): azi niciunul.** Când OS-ul are L2 (forma din rețetă), rândul e cel al brațului A + ` --zone-comune`
(6 × 4); hotărârea și codul sunt ale sesiunii OS. La noaptea 24 → 25: a doua noapte a brațului A, cum a scris centrul.
**(b)** Notarea rulează pe procesor; placa video nu intră. Susținem varianta Echipei 25 fără cod nou: notarea în două rânduri de coadă
(~53 + ~78 min, CALCUL), sau notele doar în Windows. Hotărârea e a sesiunii OS.
**(c) Probele scurte, în ordine (fereastra 14:00 – 17:00):**
1. **M-1 reluat** — `test-placa --ram-vram --stare-ram` (OS `748dc1e`; ~20–25 min, DEDUS de OS). Merge pe `cand-801m` și pe `cand-801n`.
   Dă și liberul înaintea arenei → cifra de la §3.
2. **M-2 „P comun”** — `test-placa --ram-vram --p-comun` (OS `9cd2e26`; ~25–30 min, DEDUS). **Nu e în `cand-801m`** (P6-597 e după); e în `cand-801n`.
3. **VITEZA nr. 4 + zonele comune** — cele 3 rânduri M / Z / O din cererea OS `1017dd3` (`cand-801n`; ~3 × 2 min de pași + pornirile,
   ~15 min). Contează pentru 16 × 768: R-V4a (pierderile la bit cu `--zone-comune`) e dovada că zonele comune sunt sigure în noapte.
4. **K3 — azi nu:** nu are încă rând în OS (cererea `fd15b3d` e doar a noastră); îl lăsăm pentru altă fereastră.
Propunerea: stick-ul pe **`cand-801n`** (are M-1 reluat, M-2, zonele comune, K2 / K5; opțiunile noi oprite implicit), ~65–70 min pentru 1–3.
Dacă rămâne `cand-801m`: doar M-1.
