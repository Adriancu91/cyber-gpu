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

## 2. Rezultatul pasului (1) (după rulare; predicțiile de la §1 neschimbate)

Unealta nouă `tools/nak/compara_gelu_q8.py` (citește fluxul de date al întregii listări, scrierile de câte 4 valori și locul lor după `ldc c[0x0][+S]`;
aceleași reguli exacte ca `compara_gelu_fwd.py`, din care ia `reference_tree` — funcție adăugată, unealta veche dă tot „64 / 64, IDENTIC” pe
`mm_tc_v8n_geluf`). Testul T540: `cargo test --release -p nvidia-ga104 --test calc_c216_economii_24 t540 -- --nocapture` (CALCUL, PASS).

| # | Cifra | Verdict |
|---|---|---|
| R4-1 | `mm_s8_v9n_nt_rs_geluf_pm` (`002f6d06…`, al nopții): **16 scrieri `act`, 64 / 64 de valori = `gelu_tr` mod 0** (`52dd5f9a…`, 58 de operații) pe `u`-ul scris în C la același loc; 0 diferite | **DA** |
| R4-1b | `mm_s8_v9n_nt_rs_geluf`: 16 scrieri, 64 / 64, 0 diferite | **DA** |
| R4-2 | #513 lot 6 (412 lansări) și 24 × 768 lot 3 (808): fiecare din cele 12 / 24 de zone `act` (36 / 18 MiB) e numită exact de `inainte:fc+gelu`, `inainte:proj+rez`, `inapoi:proj-dW`, în ordine; zonele disjuncte | **DA** |
| R4-3 | câștigul `act` cu un loc comun: **415.236.096 / 717.225.984 / 868.220.928 / 434.110.464 B**; la 6 × 4 cu „fără `acc`” + R-4 (`act` + LN, loc comun): **20 × 768 +1.244 INCAPE, 24 × 768 +209 LA LIMITĂ** | **DA** |

Predicțiile: **4 / 4.** Pragurile nu s-au schimbat. Martorii uneltei: o constantă plantată (`0x3e827906` → `…07`) e prinsă (63 / 64, exit 1); cu locurile
C / `act` inversate, 0 / 64 (exit 1); pe un program fără GELU (`mm_s8_v9n_nt_rs_res`), 0 scrieri `act` (exit 1).

**Ce înseamnă (în cuvinte simple):** GELU-ul făcut separat de programul vechi `gelu_tr` face exact aceleași operații, în aceeași ordine, pe același număr ca
GELU-ul lipit în coada produsului „fc” al nopții. Deci `act` refăcut din `u` iese **la bit** același — și pe placă, nu doar în simulare (aceleași
instrucțiuni pe aceeași intrare; CALCUL pe listări, nemăsurat). Iar `act` e citit doar de cele două lansări așteptate, deci un loc comun ajunge.

**Pasul (2), următorul:** `Plan::with_act_recompute()` (oprit implicit): `act` al tuturor straturilor în locul comun, `refacere:gelu` = `gelu_tr` mod 0
(`u` → loc comun) chiar înaintea fiecărui `inapoi:proj-dX+gelu` (perechea dX / dW rămâne lipită), arena mutată în jos ca la R-3; apoi pasul întreg cu
lanțul nopții în SIMULARE, la bit, cu predicția scrisă atunci. Pe placă nou ar fi doar folosirea din nou a lui `gelu_tr` (program cunoscut). NOT TESTED pe placă.

## 3. Pasul (2): `Plan::with_act_recompute()` — predicțiile (scrise ÎNAINTEA codului și a testelor T542; regula nu se schimbă după cifre)

Sesiunea Cyber-GPU 541, 28 dec 2026, 20:10– (ora României), în cloud, **FĂRĂ placă**. Ce se face (oprit implicit, nimic nu se schimbă în drumul de azi):
`act` al tuturor straturilor într-un **loc comun** (zona stratului 0); zonele `act` ale straturilor 1 … L − 1 ies din arenă, iar tot ce stă după ele
coboară cu octeții scoși sub el (mutare curată, ordinea și golurile păstrate, ca la R-3 / R-8). La drumul înapoi, pentru fiecare strat l < L − 1,
o lansare nouă `refacere:gelu` (`gelu_tr` mod 0, `u`ₗ → locul comun) chiar înaintea lui `inapoi:proj-dX+gelu` (perechea dX / dW rămâne lipită).
Ultimul strat nu cere refacere: locul comun ține încă `act`-ul lui (nimic altceva nu-l scrie, R4-2). Refuzat: deja aplicat, planul cu recalculare
(are deja un `act` comun), planul pe bucăți (pasul următor), un singur strat (nimic de câștigat). Se compune cu R-3 și R-8; `resident()` îl reface.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R4-4 | Arena și lista (CALCUL, planul nopții #513 lot 6 al lui T517, pasul 1) | arena mai mică cu **exact 11 × 37.748.992 = 415.238.912 B** (zona `act` = 37.748.736 B rotunjiți la 256 + golul de 256; R4-3 număra fără gol); cele 12 `act` au aceeași adresă; lista = cea de azi + **11** lansări `refacere:gelu` (`gelu_tr`, mod 0, `u`ₗ → locul comun), fiecare imediat înaintea `inapoi:proj-dX+gelu` a straturilor 10 … 0; restul lansărilor: aceleași programe, etichete și argumente, cu adresele mutate | DA, 85 % |
| R4-5 | Lanțul nopții pe planul R-4 (CALCUL, împachetarea lui T517: `attn14`, v10, capul f16, `-wq -wqa -cst -pmax`) | lanțul primește lista fără refuz; QMD-uri = cele de azi + 11, iar cele 11 noi poartă programul `gelu_tr`; cu R-3 după R-4 zona de pază e aceeași (228 MiB scoși ca azi) | DA, 70 % |
| R4-6 | Pasul întreg (SIMULARE, modelul mic al lui T311 cu **3 straturi**, planul P5c + P5d, 5 pași, `attn13`, ratele os-500) | R-4 = azi **la bit**: pierderile tuturor pașilor, gradientul pasului 1, greutățile; arena mini mai mică cu 2 × (2 · 64 · 512 · 4 + 256) = **524.800 B**; lansări = azi + 2 | DA, 85 % |
| R4-7 | Martorul (SIMULARE): planul R-4 cu lansările `refacere:gelu` scoase din listă | gradientul pasului 1 diferă de azi (pierderea pasului 1 e aceeași: drumul înainte nu e atins) — arată că refacerea e cea care face biții | DA, 95 % |
| R4-8 | Refuzurile (CALCUL) | refuzate: a doua aplicare, planul `with_recompute`, planul pe bucăți, 1 strat; `with_recompute` / `with_flash` după R-4 refuzate (ar pierde locul comun); `resident()` păstrează R-4 (aceeași arenă ca R-4 pe planul rezident) | DA, 90 % |

Pe placă, dacă trece: nou ar fi doar folosirea din nou a lui `gelu_tr` (program cunoscut, `52dd5f9a…`), de L − 1 ori pe pas; nicio comandă, niciun registru nou.
