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

## 4. Rezultatul pasului (2) (după rulare; predicțiile de la §3 neschimbate)

Codul: `Plan::with_act_recompute()`, `act_shared()`, `act_recomputed(l)`, `act_recompute_launches()`, eticheta `TAG_ACT_RECOMPUTE` = `refacere:gelu`
(`crates/nvidia-ga104/src/train_step.rs`, doar adăugat; oprit implicit — niciun plan de azi nu-l cere). Testele T542:
`cargo test --release -p nvidia-ga104 --test calc_c216_r4_act_comun -- --nocapture` (CALCUL, a–c) și
`cargo test --release -p nvidia-ga104 --test sim_c216_r4_act_refacut -- --nocapture` (SIMULARE, d–e, ~2 min).

| # | Cifra | Verdict |
|---|---|---|
| R4-4 | arena #513 lot 6: 4.689,95 → 4.293,95 MiB, **−415.238.912 B** exact; cele 12 `act` la aceeași adresă; lista 412 → **423** (11 `refacere:gelu`, straturile 10 … 0, fiecare: `gelu_tr`, `u`ₗ → locul comun, n = 9.437.184, mod 0, urmată de `inapoi:proj-dX+gelu`); celelalte 412: **0 diferite** după harta mutării (fără hartă ar diferi 399 — harta e cea care le face la fel) | **DA** |
| R4-5 | lanțul nopții (T517) primește lista: **487 → 498 QMD-uri**, `gelu_tr` 0 → 11; R-3 peste R-4: aceeași fereastră de pază (239.075.840 B), arena −654.314.752 B, R-3 / R-4 în ambele ordini = **același plan** | **DA** |
| R4-6 | SIMULARE, 3 straturi, 5 pași: pierderile tuturor pașilor, gradientul pasului 1 (0 / 2.700.416 diferite), greutățile (0 / 2.700.416) **la bit**; lansări 115 → 117; arena mini −524.800 B | **DA** |
| R4-7 | fără refacere: pierderea pasului 1 aceeași, gradientul pasului 1 diferit în **131.072** valori (= exact W-ul lui `proj` al celor 2 straturi refăcute: 2 × 512 × 128) | **DA** |
| R4-8 | refuzate: a doua aplicare, planul cu recalculare, recalcularea și FlashAttention după R-4, un strat, planul pe bucăți; `resident()` după R-4 = R-4 după `resident()`; cu două locuri de lot păstrează câștigul | **DA** |

Predicțiile: **5 / 5.** Pragurile nu s-au schimbat.

**Găsit în plus (T542c, verificare peste regula scrisă):** pe lanțul pe 8 biți, drumul înapoi **nu** citește `act` din constantele lansărilor, ci prin
tabele: rândul 0 al tabelului `pmax` (ultimul strat, înaintea oricărei refaceri) și rândurile 1 … 11 ale tabelului `dyx` (câte 3 QMD-uri pe rând). Pe lista
împachetată fiecare rând `dyx` cu `act` e citit **după** refacerea stratului lui și înaintea refacerii următoare — ordinea e bună (DA). Cine leagă R-4 în
OS trebuie să știe asta: „cine citește `act`” se vede doar împreună cu tabelele, nu doar din QMD-uri.

**Ce înseamnă (în cuvinte simple):** în loc să păstrăm rezultatul GELU al fiecărui strat (36 MiB pe strat la lot 6), păstrăm unul singur și îl refacem pe
loc la întoarcere, cu un program pe care placa îl știe deja. Pe calculatorul care imită placa iese exact același antrenament, bit cu bit; fără refacere
nu iese. Câștigul: 396 MiB la #513 lot 6. Pe placă nu a rulat nimic (NOT TESTED); nou pe placă ar fi doar 11 lansări în plus ale lui `gelu_tr` pe pas.

**Următorul:** `h1` / `h2` (LN refăcut din `x`, cu μ și 1/σ păstrate), același fel: predicția întâi; apoi R-4 pe planul pe bucăți.

## 5. Pentru OS și pentru placă (predarea; predicția scrisă ÎNAINTEA oricărei cifre de pe placă)

**Legarea (propusă, oprită implicit; numele opțiunii îl alege OS-ul, propus `--act-comun`):** `.with_act_recompute()` pe planul pe simboluri, după
`with_fused_res_fwd` (înainte sau după R-3 / R-8: același plan, T542a); doar pe faza pe simboluri (planul pe bucăți e refuzat azi). Condiții:
**A-1** opțiunea intră în semnătura punctului (altfel un punct scris fără ea se reia cu ea fără să se vadă); **A-2** nu se cere cu recalcularea
sau cu FlashAttention (refuzate de bibliotecă, mesajul se dă mai departe); **A-3** rândul din raport: `act comun: DA, -<octeți> MiB, refaceri <L−1>`;
**A-4** poarta numără arena planului R-4 (`plan.bytes()` o dă deja). Pe 8 biți `act` e citit înapoi prin tabelele `dyx` / `pmax`, nu din constante:
cine verifică „cine citește `act`” se uită și în tabele (T542c).

**Proba (rândul: centrul, după legare):** martorul = rândul I16 (16 × 768, simboluri, 200 de pași, doar `punct-proba.ck`, `--garda-creste 250`),
V-R4 = același + opțiunea. Regula:
| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| R4P-1 | cele 200 de pierderi și norme | la bit cu martorul | DA, 85 % |
| R4P-2 | `liber dupa arena` | martor + **540 ± 2 MiB** (15 zone × 37.748.992 B = 566.234.880 B) | DA, 85 % |
| R4P-3 | 200 / 200 pași numere, paza fără refaceri noi, `punct.ck` neatins | DA | DA, 90 % |
| R4P-4 | pasul (informativ) | ≤ +2 % față de martor (15 lansări `gelu_tr` în plus) | DA, 60 % |

**Trece doar cu R4P-1 și R4P-2 DA;** R4P-3 NU = alarmă. Nou pe placă: doar lansările `gelu_tr` (program cunoscut, `52dd5f9a…`); nicio comandă, niciun registru.

## 6. Pasul (3): `Plan::with_ln_recompute()` — `h1` / `h2` refăcute din LN; predicțiile (scrise ÎNAINTEA codului și a testelor T543; regula nu se schimbă după cifre)

Sesiunea Cyber-GPU 542, 28 dec 2026, 22:10– (ora României), în cloud, **FĂRĂ placă**. Ce se face (oprit implicit, nimic nu se schimbă în drumul de azi):
`h1` al tuturor straturilor într-un **loc comun** (zona `h1` a stratului 0) și `h2` al tuturor într-un alt loc comun (zona `h2` a stratului 0); zonele
`h1` / `h2` ale straturilor 1 … L − 1 ies din arenă, restul coboară (mutare curată, ca la pasul 2). La drumul înapoi, pentru fiecare strat l < L − 1,
**două lansări noi** chiar la începutul stratului (înaintea lui `refacere:gelu` dacă e și pasul 2, altfel înaintea lui `inapoi:proj-dX+gelu`):
`refacere:ln2` și `refacere:ln1` = programul `ln_fwd` (cunoscut pe placă), cu **aceleași argumente** ca LN-ul de pe drumul înainte al stratului
(`x` = `x_mid` / `x_in`, păstrate; γ, β; μ și 1/σ la locul lor), doar `y` = locul comun. Ultimul strat nu cere refacere. LN-ul refăcut rescrie și μ, 1/σ
— cu aceiași biți (același program, aceeași intrare).

**De ce ies aceiași biți și pe placă (CALCUL pe listări, deja făcut, nu nou):** pe lanțul nopții LN-ul de pe drumul înainte e `ln_fwd_q8` / `ln_fwd_q8_w`.
Partea LayerNorm a lui `ln_fwd_q8` = `ln_fwd` operație cu operație (`docs/C-169_PAS_8BITI_PLAN.md` §16 M2, testul `t328d`), iar `ln_fwd_q8_w` = `ln_fwd_q8`
bit cu bit pe y, μ, 1/σ (§76 V1 pe listare, V2 în SIMULARE). Deci `ln_fwd` pe aceeași intrare dă același `y`. Nu e un program nou și nici o listare nouă.

**Cine citește `h1` / `h2` (din cod):** `h1` îl scrie `inainte:ln1` și îl citesc `inainte:qkv` și `inapoi:qkv-dW` (B-ul lui dW); `h2` îl scrie `inainte:ln2`
și îl citesc `inainte:fc(+gelu)` și `inapoi:fc-dW`. Spatele LN-ului (`ln_back(_res)`) citește `x`, μ, 1/σ, nu `y`. Pe 8 biți, B-ul lui dW se face din `y`-ul
f32 (C-169 §17), deci `y`-ul f32 trebuie refăcut, nu doar copia int8.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R4-9 | Harta lui `h1` / `h2` pe lista nopții de azi (CALCUL, #513 lot 6, după cele trei rescrieri ale atenției) | pe fiecare strat zona `h1` e numită de exact 3 lansări, în ordine: `inainte:ln1`, `inainte:qkv`, `inapoi:qkv-dW`; zona `h2` de exact 3: `inainte:ln2`, `inainte:fc+gelu`, `inapoi:fc-dW`; nimic altceva; zonele disjuncte | DA, 75 % |
| R4-10 | Arena și lista (CALCUL, planul nopții #513 lot 6 al lui T517) | arena mai mică cu **exact 2 × 11 × 9.437.440 = 207.623.680 B** (198,0 MiB); cele 12 `h1` la aceeași adresă, cele 12 `h2` la alta; lista 412 → **434**: 22 de lansări `refacere:ln2` + `refacere:ln1` (`ln_fwd`, argumentele LN-ului înainte al stratului, `y` = locul comun), straturile 10 … 0, perechea chiar înaintea primei lansări înapoi a stratului; restul: 0 diferite după harta mutării. Cu pasul 2 (act) peste: arena **−622.862.592 B**, lista **445**, iar cele două ordini dau **același plan** | DA, 85 % |
| R4-11 | Lanțul nopții pe planul cu LN refăcut (CALCUL, împachetarea lui T517) | lanțul primește lista fără refuz; QMD-uri = azi + 22 (cu pasul 2: + 33), cele 22 noi poartă programul `ln_fwd`; LN-urile de pe drumul înainte rămân pe programele de azi; pe lista amestecată, fiecare lansare înapoi a stratului l care numește un loc comun `h` vine după refacerea stratului l | DA, 70 % |
| R4-12 | Pasul întreg (SIMULARE, modelul mic al lui T542, **3 straturi**, 5 pași) — doar LN, și LN + act | ambele = azi **la bit**: pierderile tuturor pașilor, gradientul pasului 1, greutățile; arena mini −2 × 2 × 65.792 = **263.168 B** (doar LN) și **787.968 B** (LN + act); lansări 115 → **119** / **121** | DA, 85 % |
| R4-13 | Martorul (SIMULARE): planul cu LN refăcut fără lansările `refacere:ln*` | pierderea pasului 1 aceeași; gradientul pasului 1 diferă, **doar** în W-ul lui `qkv` și al lui `fc` ale straturilor 0 și 1 (cel mult 2 × (49.152 + 65.536) = 229.376 de valori) | DA, 90 % |
| R4-14 | Refuzurile (CALCUL) | refuzate: a doua aplicare, planul cu recalculare, planul pe bucăți, 1 strat; recalcularea / FlashAttention după; `resident()` păstrează (= LN refăcut pe planul rezident); două locuri de lot păstrează câștigul | DA, 90 % |

Mai mare (CALCUL, din aceeași formulă): 24 × 768 lot 3: −217.067.008 B (207 MiB); la lot 6: 20 × 768 −342 MiB, 24 × 768 −414 MiB — adică cele 18 MiB pe strat
puse deja în R4-3 (marjele +1.244 / +209 la 6 × 4 nu se schimbă). Pe placă, dacă trece: nou ar fi doar 2 × (L − 1) lansări `ln_fwd` pe pas; nicio comandă, niciun registru.

## 7. Rezultatul pasului (3) (după rulare; predicțiile de la §6 neschimbate)

Codul: `Plan::with_ln_recompute()`, `ln_shared()`, `ln_recomputed(l)`, `ln_recompute_launches()`, etichetele `TAG_LN2_RECOMPUTE` = `refacere:ln2` și
`TAG_LN1_RECOMPUTE` = `refacere:ln1` (`crates/nvidia-ga104/src/train_step.rs`, doar adăugat; oprit implicit — niciun plan de azi nu-l cere; recalcularea și
FlashAttention refuză un plan cu `h` comun, `resident()` îl reface). Testele T543:
`cargo test --release -p nvidia-ga104 --test calc_c216_r4_ln_comun -- --nocapture` (CALCUL, a–d) și
`cargo test --release -p nvidia-ga104 --test sim_c216_r4_ln_refacut -- --nocapture` (SIMULARE, e–f, ~2,5 min).

| # | Cifra | Verdict |
|---|---|---|
| R4-9 | #513 lot 6 (412 lansări): fiecare din cele 24 de zone `h` (9 MiB) e numită exact de `inainte:ln1`, `inainte:qkv`, `inapoi:qkv-dW` (`h1`) / `inainte:ln2`, `inainte:fc+gelu`, `inapoi:fc-dW` (`h2`); disjuncte | **DA** |
| R4-10 | arena 4.689,95 → 4.491,94 MiB, **−207.623.680 B** exact; `h1` / `h2` comune pe toate cele 12 straturi; lista 412 → **434** (22 refaceri, straturile 10 … 0, `ln2` apoi `ln1`, fiecare cu cbuf-ul și grila LN-ului înainte al stratului, urmate de `inapoi:proj-dX+gelu`); celelalte 412: **0 diferite** după harta mutării (fără hartă: 404); cu pasul 2 peste: **−622.862.592 B**, lista **445**, ordinea `ln2` / `ln1` / `gelu`, iar cele două ordini dau **același plan** | **DA** |
| R4-11 | lanțul nopții: **487 → 509 QMD-uri** (cu pasul 2: **520**), `ln_fwd` 0 → 22, `ln_fwd_q8` de pe drumul înainte 24 / 24; pe lista amestecată cele 24 de lansări înapoi care numesc un `h` comun vin fiecare după refacerea stratului lor (ale ultimului strat, înaintea oricărei refaceri) | **DA** |
| R4-12 | SIMULARE, 3 straturi, 5 pași: **doar LN** și **LN + act** = azi la bit (pierderile tuturor pașilor, gradientul pasului 1 0 / 2.700.416, greutățile 0 / 2.700.416); lansări 115 → **119** / **121**; arena mini **−263.168 / −787.968 B** | **DA** |
| R4-13 | fără refaceri: pierderea pasului 1 aceeași; gradientul pasului 1 diferit în **229.376** de valori, toate în W-ul lui `qkv` (2 × 49.152) și al lui `fc` (2 × 65.536) ale straturilor 0 și 1, 0 în afara lor | **DA** |
| R4-14 | refuzate: a doua aplicare, planul cu recalculare, recalcularea și FlashAttention după, un strat, planul pe bucăți; `resident()` după = înainte; două locuri de lot păstrează câștigul; cu R-3 în ambele ordini același plan | **DA** |

Predicțiile: **6 / 6.** Pragurile nu s-au schimbat.

**Găsit în plus (T543d, verificare peste regula scrisă, ca T542c):** pe lista împachetată a nopții, `h`-ul comun e citit înapoi **doar prin tabele**: 24 de
cuvinte în tabelul `dyx` și 12 în `pmax` (0 în `wq`, `cst`); pe drumul înainte îl numesc direct doar cele 24 `ln_fwd_q8`. Ordinea: ultimul strat (12 citiri prin
tabele) înaintea oricărei refaceri, apoi 11 grupuri „2 refaceri + 12 citiri prin tabele”, la fel fiecare. Cine leagă în OS: „cine citește `h`” se vede, ca la
`act`, doar împreună cu tabelele.

**Ce înseamnă (în cuvinte simple):** în loc să păstrăm ieșirea celor două LayerNorm-uri ale fiecărui strat (2 × 9 MiB pe strat la lot 6), păstrăm câte una și
le refacem la întoarcere, cu programul `ln_fwd` pe care placa îl știe, din intrările care se păstrau oricum. Pe calculatorul care imită placa iese exact același
antrenament, bit cu bit, și singur, și împreună cu pasul 2 (`act`); fără refacere nu iese, iar diferența cade exact unde trebuie. Câștigul: 198 MiB la #513
lot 6; cu pasul 2: **594 MiB**. Pe placă nu a rulat nimic (NOT TESTED); nou pe placă ar fi doar 22 de lansări în plus ale lui `ln_fwd` pe pas.

**Pentru OS (propus, oprit implicit; numele îl alege OS-ul, propus `--ln-comun`):** `.with_ln_recompute()` pe planul pe simboluri, cu aceleași condiții
ca la §5 (A-1 opțiunea în semnătura punctului; A-2 nu cu recalcularea / FlashAttention; A-3 rândul din raport `ln comun: DA, -<octeți> MiB, refaceri <2(L−1)>`;
A-4 poarta pe arena planului). **Regula probei (scrisă acum, înaintea oricărei cifre):** martorul I16, V-LN = același + opțiunea; **LP-1** cele 200 de
pierderi și norme la bit (85 %); **LP-2** `liber dupa arena` = martor + **270 ± 2 MiB** (15 × 2 × 9.437.440 B = 283.123.200 B; 85 %); LP-3 200 / 200
numere, paza fără refaceri noi, `punct.ck` neatins (90 %); LP-4 pasul ≤ +2 % (informativ, 60 %). **Trece doar cu LP-1 și LP-2 DA;** LP-3 NU = alarmă.
Împreună cu R4P (§5), într-un singur rând: liber +810 ± 3 MiB, aceeași regulă la bit.

**Următorul:** R-4 pe planul pe bucăți (azi refuzat), doar dacă îl cere o comandă; altfel pasul (3) e ultimul al lui R-4.

## 8. Pasul (3b): biții LN-ului refăcut pe lanțul nopții — predicțiile (sesiunea 543, 29 dec 2026 00:30; scrise ÎNAINTEA uneltei; regula nu se schimbă după cifre)

**De ce:** revizia motorului (`e25-revizie-motor`, sesiunea 61, `P662-76e9279.md` §4) a observat că proba SIMULARE R4-12 e pe lista amestecată, unde LN-ul
înainte e chiar `ln_fwd`; pe lanțul de 8 biți al nopții LN-ul înainte e `ln_fwd_q8` (`048d65d5…`, NAK 26.3.1, `FMA_EXACT=1`), iar refacerea e `ln_fwd`
(`895fc798…`, NAK 25.0.7). Două compilatoare diferite: biții sunt la fel doar dacă cele două listări fac aceleași operații, pe aceleași valori, în aceeași
ordine. Revizia a citit listările o dată („probabil”); propunerea ei: o comparație mecanică, ca la `gelu` (R4-1), înaintea probei LP.

**Unealta (nouă, `tools/nak/compara_ln_fwd.py`):** rulează ambele listări NAK (IR-ul de după `calc_instr_deps`) pe un bloc întreg de fire, cu numerele
întregi calculate exact (adrese, bucle, ramificări) și cu fiecare operație în virgulă mobilă păstrată ca **arbore** (`fadd` / `fmul` / `ffma` / `mufu.rsq`,
frunzele = valorile citite din `x`, `γ`, `β` la indicele lor și constantele). Interschimbările între fire (`shfl.bfly`, memoria comună, `bar.sync`) se fac
ca pe placă. Identitățile folosite sunt doar exacte: comutativitatea lui `fadd` / `fmul` și a produsului din `ffma`, semnul scos din înmulțire,
−(−x) = x, (−0) + X = X doar când X e deja rezultatul unei operații `.ftz`. Orice altă diferență (operație, constantă, ordine a adunărilor, rotunjire)
rămâne diferență. Se cere ca fiecare cuvânt scris în `y`, `mean`, `rstd` să aibă **același arbore** în ambele programe. Unealta verifică și că
„Encoded shader” din listare are SHA-256-ul binarului din bibliotecă (listarea e a programului care rulează).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| LN-1 | `ln_fwd_q8` față de `ln_fwd`, c = 768 (Kronos), rândurile 0 și 5, 256 de fire | toate cele 768 de cuvinte `y` + `mean` + `rstd` ale fiecărui rând = același arbore; 0 diferite; SHA-256 din listări = `LN_FWD_SHA256` / `LN_FWD_Q8_SHA256` | DA, 80 % |
| LN-2 | Același lucru la c = 1.024, 512 și 100 (alte forme; `ln_fwd_q8` ia c ≤ 1.024) | aceeași regulă, pe fiecare c | DA, 75 % |
| LN-3 | Martorii uneltei (trebuie să pice): (a) în listarea `ln_fwd_q8` două adunări ale sumelor de warp inversate ca ordine; (b) ε citit din locul lui 1/c; (c) `ffma` din `y` desfăcut în `fmul` + `fadd` | (a) toate `mean` / `rstd` / `y` diferite; (b) `rstd` și `y` diferite, `mean` la fel; (c) doar `y` diferit; ieșire 1 la fiecare | DA, 90 % |
| LN-4 | (informativ, nu intră în verdict) `ln_fwd_q8_w` (opțiune, nu pe lanțul nopții) față de `ln_fwd`, c = 768 | același arbore (antetul lui spune „aceiași biți”) | DA, 55 % |

**Ce înseamnă un DA la LN-1 / LN-2:** pe placă, `h1` / `h2` refăcute cu `ln_fwd` și μ / 1/σ rescrise de refacere sunt **la bit** cele scrise de `ln_fwd_q8`
la drumul înainte (aceleași instrucțiuni pe aceleași intrări; `MUFU.RSQ` e aproximativ, dar determinist) — CALCUL pe listări, nu MĂSURAT. Proba LP-1 rămâne
judecătorul pe placă. Un NU: refacerea LN nu se leagă pe lanțul nopții până nu se face un `ln_fwd` cu aceiași biți (notat la predare).

## 9. Rezultatul pasului (3b) (după rulare; predicțiile de la §8 neschimbate)

Unealta: `tools/nak/compara_ln_fwd.py` (CALCUL pe listări, nimic nu rulează pe placă și nimic în `gpu-sim`). Comanda:
`python3 tools/nak/compara_ln_fwd.py tools/nak/out/ln_fwd.sm86.txt tools/nak/out2/ln_fwd_q8.sm86.txt --sass-a tools/nak/out/ln_fwd.sm86.sass --sass-b tools/nak/out2/ln_fwd_q8.sm86.sass [--c N]`.

| # | Cifra | Verdict |
|---|---|---|
| LN-1 | c = 768, rândurile 0 și 5, 256 de fire: **`y` 1.536 / 1.536, `mean` 2 / 2, `rstd` 2 / 2 același arbore, 0 diferite**; 0 scrieri în afara rândurilor, 0 rescrieri; SHA-256 din listări = `895fc798…` (`LN_FWD_SHA256`) și `048d65d5…` (`LN_FWD_Q8_SHA256`) | **DA** |
| LN-2 | c = 1.024: `y` 2.048 / 2.048; c = 512: 1.024 / 1.024; c = 100: 200 / 200; `mean` / `rstd` 2 / 2 la fiecare; 0 diferite | **DA** |
| LN-3 | martorii: (a) adunările sumelor de warp inversate → `y` 0 / 1.536, `mean` 0 / 2, `rstd` 0 / 2 (ieșire 1); (b) ε din locul lui 1/c → `mean` 2 / 2 la fel, `rstd` 0 / 2, `y` 0 / 1.536 (ieșire 1); (c) `ffma` desfăcut → doar `y` 512 diferite (copia j = 0 a celor două rânduri), `mean` / `rstd` la fel (ieșire 1) | **DA** |
| LN-4 (inf.) | `ln_fwd_q8_w` (32 de fire, `bc81e27d…`): `y` 1.536 / 1.536, `mean` / `rstd` 2 / 2, 0 diferite (scrie de două ori aceleași 256 de cuvinte pe rând, cu aceeași valoare: indicele e prins în rând, `imnmx`, cum spune antetul) | DA |

Predicțiile: **3 / 3 în verdict + LN-4 informativ DA.** Pragurile nu s-au schimbat.

**Ce s-a comparat, pe scurt (CALCUL):** în ambele programe, pentru fiecare rând: suma pe fir pe pas 256 în ordine de la 0, fluturele pe warp 16 … 1, sumele
celor 8 warp-uri în ordine, μ = sumă · 1/c (o singură rotunjire), (x − μ)² adunat cu `ffma` în aceeași ordine, același fluture și aceeași sumă a warp-urilor,
`rsq(ffma(var, 1/c, ε))`, apoi `y = ffma((x − μ) · rstd, γ, β)`. NAK 25.0.7 scrie −μ ca `fadd −0, −μ` și apoi `x + (−μ)`; NAK 26.3.1 scrie direct `x − μ`:
aceeași operație (identitate exactă). Firele lui `ln_fwd_q8` se opresc abia în coada pe 8 biți (ramificarea pe `max|y|`), după ce `y`, `mean`, `rstd` sunt scrise.

**Limita:** unealta citește IR-ul NAK de după `calc_instr_deps`, nu decodează biții instrucțiunilor; legătura listare ↔ binar e SHA-256-ul cuvintelor „Encoded
shader” (egal cu fișierul `.sass` din bibliotecă). `MUFU.RSQ` e aproximativ pe placă, dar aceeași instrucțiune pe aceeași intrare dă același rezultat.

**Ce înseamnă (în cuvinte simple):** LayerNorm-ul pe care îl face refacerea (`ln_fwd`) și cel al drumului înainte din lanțul nopții (`ln_fwd_q8`) fac exact
aceleași socoteli, pe aceleași numere, în aceeași ordine. Deci `h1` / `h2` refăcute și μ / 1/σ rescrise sunt **la bit** cele de la drumul înainte și pe placă,
nu doar în simulare (CALCUL, nemăsurat). Precizarea „probabil” a reviziei (`P662-76e9279.md` §4) devine „sigur pe listări”. Proba LP-1 (200 de pierderi la
bit) rămâne judecătorul pe placă; regula LP-1…LP-4 (§7) nu se schimbă.
