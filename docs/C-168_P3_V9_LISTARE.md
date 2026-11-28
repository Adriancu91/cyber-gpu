# C-168 p.3 — `mm_tc_v9`: sursa, listarea NAK și SIMULAREA (sesiunea 296, 28 nov 2026)

Pasul 1 (și 2, partea fără placă) din `docs/C-168_P3_V9_PROPUNERE.md` §5. Predicțiile X1–X6 au fost scrise **înainte** de cod (commit
`8216512`). În cloud, fără placă: tot ce e aici e **CALCUL** (numărat pe listările Mesa NAK 26.3.1) sau **SIMULARE** (modelul pe
procesor). Nimic nu a rulat pe RTX 3070 Ti.

## 1. Ce s-a scris
- Sursa `tools/nak/mm_tc_v9.comp` → **șase programe** (`sh tools/nak/build2.sh mm_tc_v9_nn` …; unealta reconstruită azi în cloud a dat
  pentru `mm_tc_v8r` exact suma veche `6e28d531…`, deci listările de azi sunt comparabile cu cele vechi; fiecare v9 compilat de două ori,
  aceeași sumă):

  | Program | Formă (ca `mm_tc`) | Bloc C / fire | SHA-256 | Registre | Memorie comună |
  |---|---|---|---|---|---|
  | `mm_tc_v9_nn` | fără TA/TB (dX) | 128×128 / 256 | `d495cb3c1b5fe1f1437118a3c6a016ce42af6ed66b814c6274e250916c9b92c4` | 136 | 40 960 B |
  | `mm_tc_v9_nt` | TB (înainte, qkv) | 128×128 / 256 | `148df34daa4ef678e0115a605db104e9cc2235e4bc164ebdf90f861b46e81ce8` | 128 | 40 960 B |
  | `mm_tc_v9_tn` | TA (dW) | 128×128 / 256 | `17c55b37a1bae218918f0dfd234c9e795de6c4589f74fc34940c782bb4fb665d` | 128 | 40 960 B |
  | `mm_tc_v9n_nn` | fără TA/TB | 128×64 / 128 | `1580e6d01c39194466bfecb43c4a4a5f6119852c9d5a2a1f65551098a5d725ef` | 168 | 30 720 B |
  | `mm_tc_v9n_nt` | TB | 128×64 / 128 | `a301ef695ce49b4598630acfb27d1feaed853698ffc6f342ba484fa68fec39b3` | 160 | 30 720 B |
  | `mm_tc_v9n_tn` | TA | 128×64 / 128 | `47d1626d2c502d54cca5d027a3bc74ff974be4dfd59471f734cec8bb197be2e9` | 160 | 30 720 B |

- Cele patru schimbări din propunere, toate făcute: transpunerile fixate la compilare; fără verificări de margini (doar produse
  aliniate: m % 128, n % lățimea blocului, k % 32 + regula `mm_tc_v4`); felii de 32 (două `hmma` pe K pe barieră); adresele globale
  mutate cu un pas fix. Plus trei lucruri găsite **pe listare** (nu erau în propunere):
  1. **Ultima felie fără ramificație:** cu `if (mai e o felie)` în jurul citirilor, NAK copia toate valorile citite la ieșirea din `if`
     (120 de `mov` pe felie). Acum pasul devine 0 la ultima felie: citirile recitesc felia curentă (adrese bune) și ce scriu în cealaltă
     treaptă nu mai citește nimeni.
  2. **Operandul transpus scris pe 4 rânduri odată** (o „unitate” = 4 vec4 = rândurile p…p+3, nu 2): cu 2 rânduri, NAK muta fiecare
     acumulator în r0–r3 și înapoi în jurul fiecărei `hmma` (330 de `mov` pe felie la `_tn`); cu 4: 10.
  3. **Ordinea citirilor din memoria comună aleasă pe listare:** v9n = ordinea lui v8r (cele 8 bucăți B, apoi câte un rând A);
     v9 = câte un rând A cu bucățile B recitite (de 4 ori mai multe `ldsm` pe B, dar **128 de registre** la `_nt` / `_tn` → 2 blocuri
     pe SM după registre; cu bucățile B ținute: 144–152).
  Încercările (patru ordini × trei feluri de a scrie operandul transpus, pe toate formele) sunt doar în listările de lucru, nepăstrate;
  cifrele hotărâtoare sunt în §2.
- Rust (doar adăugări): `nvidia_ga104::mm_tc_v9::{MM_TC_V9_*, Program, PROGRAMS, V9_NN … V9N_TN, BLOCK, BLOCK_N, BLOCK_M, BLOCK_K,
  SHARED, SHARED_N, CBUF_BYTES, fits, pick}`; simulare: `gpu_sim::cmdproc::{mm_tc_v9_{nn,nt,tn}_on_cpu, mm_tc_v9n_{nn,nt,tn}_on_cpu,
  MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS}`. Testul T313: `crates/nvidia-ga104/tests/sim_c168_mm_tc_v9.rs`.
- **Atenție, schimbare de fel (nu de interfață):** programele v9 **nu citesc** biții TA / TB din `flags` (doar BIAS). Lansat cu alți
  biți, un program v9 ar calcula alt produs — de aceea `fits(p, args)` cere biții programului, iar simulatorul refuză altfel.

## 2. Listarea: X1 și X2 (CALCUL)

Numărat în bucla K (corpul buclei, de la blocul cu primul `ldsm` până la saltul înapoi, plus antetul de 3 rânduri), pe felie de 32:

| Program | `hmma` | Întregi + `mov` | **pe `hmma`** | `ldsm` x4 / x2 | `ld.global` 128 biți | Bariere |
|---|---|---|---|---|---|---|
| v9_nn | 32 | 188 | **5,9** | 8 / 32 | 8 | 1 |
| v9_nt | 32 | 66 | **2,1** | 8 / 32 | 8 | 1 |
| v9_tn | 32 | 66 | **2,1** | 8 / 32 | 8 | 1 |
| v9n_nn | 32 | 206 | **6,4** | 8 / 8 | 12 | 1 |
| v9n_nt | 32 | 92 | **2,9** | 8 / 8 | 12 | 1 |
| v9n_tn | 32 | 84 | **2,6** | 8 / 8 | 12 | 1 |
| *v8r (azi, felie de 16)* | 16 | *309* | *19,3* | | | |
| *v8n (azi, felie de 16)* | 16 | *271* | *16,9* | | | |

(Rândurile v8r / v8n numărate cu aceeași regulă pe toată bucla, cu ambele ramuri; propunerea dădea 14,4 / 14,9 doar pe drumul aliniat.)

- **X1 (≤ 8 instrucțiuni întregi + copii pe `hmma`; 0 `sel` pe transpuneri în buclă): CONFIRMAT** pe toate șase (2,1–6,4). În buclă
  rămân 1–2 `sel` uniforme (pasul felei următoare = 0 la ultima felie), niciunul pe transpuneri. Formele `_nn` (dX) rămân cele mai
  scumpe: ~130 de copii ale acumulatorilor, din alocarea registrelor a NAK (nu am găsit o ordine care le scoate; 4 ordini încercate).
- **X2 (registre ≤ 168 la v9n / ≤ 128 la v9; 0 „spills”): PARȚIAL.** v9n: 160–168 ✓ (3 blocuri după registre); v9 `_nt` / `_tn`: 128 ✓;
  v9 `_nn`: **136 ✗** (1 bloc pe SM după registre). 0 „spills”, 0 memorie locală la toate șase.
- **Risc (b) din propunere, adevărat:** la treapta de **64 KiB** de azi, memoria comună dă **1 bloc pe SM la v9 și 2 la v9n**
  (v8n are 3). Adică 8 grupuri de 32 pe SM la ambele (v8n: 12). Treapta de 100 KiB a lui SM 8.6 ar da 2 / 3, dar `qmd::encode_with_sm_config`
  știe doar 8/16/32/64 KiB — ar fi **nou pentru placă** (alt câmp MAX/MIN/TARGET), nefăcut azi.

## 3. SIMULAREA: X3
- **X3 (aceiași biți ca `mm_tc` pe seturile aliniate NN / NT / TN): CONFIRMAT în SIMULARE** — T313b: 36 de seturi (6 programe ×
  3 mărimi × cu/fără BIAS), prin pushbufferul și QMD-ul nostru, fiecare cu registrele lui; **aceiași biți ca `mm_tc`** pe toate.
  Refuzate (nimic scris pe jumătate): A nealiniat, bloc greșit, grila cu un bloc mai mică, ceilalți biți TA / TB, k % 32 ≠ 0,
  n % lățime ≠ 0. Modelul pe procesor e cel al lui `mm_tc` (ipoteza potrivită pe placă pentru `mm_tc` și v8 / v8r, os-500 / os-505),
  **nu** o dovadă pentru v9: X4 se vede doar pe placă.
- X3 „în pasul #513”: nefăcut azi (v9 nu e încă legat în pas; pasul 3 din propunere).

## 4. Ce spune modelul din propunere §2 pe listările noi (DEDUS, nu predicție nouă)
Modelul „timp = tensorial + întregi, nesuprapuse” (32 de cicluri pe `hmma`, 2 pe instrucțiune întreagă) dă randamentul
`1024 / (1024 + 2 × întregi)` pe felie: v9_nt / v9_tn ~89 %, v9n_nt / v9n_tn ~85–86 %, v9_nn ~73 %, v9n_nn ~71 % → **31–39 TFLOP/s
ca plafon** (vârful socotit 43,5). Modelul **nu** vede așteptările (ldsm → hmma, citirile globale), care contează mai mult acum, cu
8 grupuri pe SM în loc de 12. **X5 rămâne cum a fost scris (27–31 TFLOP/s, 40 %)**; sub 25 = modelul din §2 e greșit, iar următorul
candidat devine ocuparea (treapta de 100 KiB) sau așteptarea citirilor.

## 5. Proba pentru OS (X4, X5) și ce urmează
- Nota de predare: `integration/cyber-universe/C-168_P3h_mm-tc-v9.md` (proba `--mm-tc-v9` lângă `mm_tc` / v8n / v8r, pe qkv-513
  (TB → `_nt`), qkv-513-dx (fără biți → `_nn`), qkv-513-dw (TA → `_tn`), @64k).
- Pasul 3 (după X4 pe placă): v9 legat în pas (alegerea pe formă, doar adăugări) → X6. Separat, de hotărât: treapta de 100 KiB în QMD
  (nou pentru placă) dacă X5 iese sub așteptări.

| # | Verdict azi |
|---|---|
| X1 | **CONFIRMAT** (CALCUL): 2,1–6,4 instrucțiuni întregi + copii pe `hmma` (azi 17–19) |
| X2 | **PARȚIAL** (CALCUL): v9n ✓, v9 `_nt`/`_tn` ✓, v9 `_nn` 136 ✗; 0 spills; la 64 KiB memoria comună dă 1 / 2 blocuri pe SM |
| X3 | **CONFIRMAT în SIMULARE** pe seturi; în pas: NOT TESTED |
| X4–X6 | NOT TESTED (cer placa) |
