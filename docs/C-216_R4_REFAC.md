# C-216 (E) b — R-4 „refac în loc să țin”, pasul (1): `act` din `u`

Sesiunea Cyber-GPU 538, 28 dec 2026, 18:25– (ora României), în cloud, **FĂRĂ placă**. Ordinul: C-216 (E) b din `COMENZI.md` (Adrian, 28 dec 17:45 /
17:46; pornirea centrului ~18:05). R-4 = economia din `docs/C-210_ECONOMIA_MOTORULUI.md` §6: în loc să ținem `act` = GELU(`u`) al fiecărui strat de la
drumul înainte până la `inapoi:proj-dW`, îl refacem din `u` chiar înainte de folosire, într-un singur loc comun. Ca la VITEZA nr. 5, în pași; fiecare
oprit implicit. **Nimic de aici n-a rulat pe placă și nimic nu e pentru 5 ianuarie.**

**Etichete:** MĂSURAT / SIMULARE / CALCUL / DEDUS / NECUNOSCUT, ca în restul documentelor.

## 0. Ce am găsit citind codul (înaintea predicțiilor)

1. **Cine atinge `act` pe lista nopții:** îl scrie `inainte:fc+gelu` (programul lipit `geluf`: C = `u`, apoi `act` = GELU(`u`) în coadă); îl citesc
   `inainte:proj+rez` (drumul înainte, imediat după) și `inapoi:proj-dW` (B-ul produsului dW = dYᵀ · `act`; pe 8 biți, lanțul face întâi copia int8
   a lui B din `act` f32, în zona de lucru comună, `q8_train` §„scratch”). `inapoi:proj-dX+gelu` citește `u`, nu `act`.
2. **Refacerea are deja un program al plăcii:** `gelu_tr` mod 0 (`tools/nak/out/gelu_tr.sm86.*`, Mesa 25.0.7), cel care rula separat înainte de lipirea
   P5c (sesiunea 293) — program cunoscut pe placă, nu program nou. Lista lui `Plan` îl emite azi doar în modul „recalcul” (tot stratul).
3. **Întrebarea biților:** drumul înainte face GELU în coada lui `mm_s8_v9n_nt_rs_geluf_pm` (lanțul nopții, cu `-pmax`; Mesa 26.3.1), refacerea l-ar face
   cu `gelu_tr`. Pentru `mm_tc_v*_geluf` (P5c) comparația „arbore cu arbore” a fost făcută (`tools/nak/compara_gelu_fwd.py`, L3, CONFIRMAT); pentru
   **programele pe 8 biți** (`mm_s8_v9n_nt_rs_geluf`, `_geluf_pm`, S3b) s-a verificat doar modelul din `gpu-sim`, nu listarea (S3b L5 = SIMULARE).
   Unealta cere `act` la 0x730; la programele pe 8 biți `act` e la 0x740 (C tot la 0x710) — se adaugă o opțiune, fără să schimbe drumul vechi.
   Dacă listarea dă aceleași operații pe aceeași valoare, refacerea cu `gelu_tr` dă **aceiași biți** și pe placă (aceleași instrucțiuni, aceleași
   intrări; `MUFU` e aproximativ, dar determinist pe aceeași intrare).
4. **Corectură la C-216 (E) c (sesiunea 537):** R-4 cere un loc comun pentru `act` (și unul pentru `h1` / `h2`), deci economia e (L − 1) straturi, nu L:
   la lot 6, −36 MiB (`act`) și −18 MiB (LN) față de tabelul de atunci. 20 × 768 la 6 × 4: +1.298 → **+1.244** (tot INCAPE); 24 × 768 la 6 × 4:
   +263 → **+209** (tot LA LIMITĂ). Verdictele PG-4 / PG-5 nu se schimbă; cifra se verifică mai jos (R4-3).

## 1. Predicțiile pasului (1) (scrise ÎNAINTEA testului T540 și a rulării uneltei; regula nu se schimbă după cifre)

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R4-1 | Listarea NAK a lui `mm_s8_v9n_nt_rs_geluf_pm` față de `gelu_tr` mod 0 (CALCUL, `compara_gelu_fwd.py --act 0x740`) | fiecare coadă GELU (64) = arborele lui `gelu_tr` mod 0 pe registrul scris în C (0x710), scrisă la `act` (0x740); nicio altă diferență de operație, constantă sau ordine | DA, 70 % |
| R4-1b | La fel pentru `mm_s8_v9n_nt_rs_geluf` (fără `_pm`) | aceeași regulă | DA, 75 % |
| R4-2 | Harta lui `act` pe lista nopții (CALCUL, #513 lot 6 și 24 × 768 lot 3, după cele trei rescrieri ale atenției) | pe fiecare strat zona `act` e numită de exact 3 lansări, în ordine: `inainte:fc+gelu` (scrie), `inainte:proj+rez`, `inapoi:proj-dW`; nimic altceva; zonele celor L straturi nu se suprapun | DA, 80 % |
| R4-3 | Memoria (CALCUL) | locul comun = o zonă `act`; câștigul = (L − 1) · rânduri · 3.072 · 4 B: **#513 lot 6: 415.236.096 B (396 MiB)**; 20 × 768 lot 6: **717.225.984 B (684)**; 24 × 768 lot 6: **868.220.928 B (828)**; 24 × 768 lot 3: **434.110.464 B (414)**; cu LN (`h1`, `h2`, același fel): 20 × 768 la 6 × 4 marja **+1.244 ± 10**, 24 × 768 la 6 × 4 **+209 ± 10** | DA, 90 % |

Pasul (2) (sesiunea următoare): `Plan::with_act_recompute()` — `act` al tuturor straturilor în locul comun, `refacere:gelu` (`gelu_tr` mod 0, `u` → loc comun)
înaintea fiecărui `inapoi:proj-dX+gelu`, arena mutată în jos; apoi pasul întreg în SIMULARE, la bit, cu predicția scrisă atunci.

## 2. Rezultatul pasului (1)

(după rulare)
