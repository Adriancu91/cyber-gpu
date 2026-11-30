# C-169 piciorul I — „8 biți în pas”: rotunjirea operanzilor, aranjarea pentru dW, predicțiile (scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 312, 30 nov 2026 (~05:15, ora României), în cloud, **fără placă**. Cererea: nota centrului din 30 nov 03:45
(„Cyber-GPU — planul «8 biți în pas» (rotunjirea operanzilor, aranjarea pentru dW, predicții)”) și `COMENZI.md` C-169 punctele 3–4.
Cifrele de plecare: I3 pe placă (os-531, `docs/C-169_OS531_I3.md`): `mm_s8_v9n_nt` @100k qkv 0,320 / dX 0,242 / dW 0,268 ms, bit cu bit;
profilul pasului (os-526, `docs/C-168_V10_F16_PROPUNERE.md` §1): înmulțirile ≈ 79,7 ms din 109,9 (v9: 46,3; cu cozi lipite: 33,4).
Regula de folosire: **pe placă, în pas, doar după P-II** (S144 B la Kronos). Până atunci tot ce e aici e SIMULARE, CALCUL sau DEDUS.

Etichete: **MĂSURAT** (placa noastră), **DEDUS** (socoteală), **SIMULARE** (model pe procesor), **CALCUL** (numărat în cod / listare).

## 1. Ce trebuie să facă pasul pe 8 biți (specificația = Kronos A, `cyberspace/module/model_q8.py`)

Doar cele 4 înmulțiri Linear din fiecare strat (qkv, proiecția atenției, MLP sus = fc, MLP jos = out). Atenția (QK, AV), capul legat,
normele, încorporările, deplasările și AdamW rămân ca azi. Pentru o înmulțire `C = A · B` (A [M, K], B [K, N], se adună pe K):

1. **rotunjirea**, pe dimensiunea care NU se adună: `s = max|rând| / 127` (împărțire f32), `q = round_half_even(x / s)` (împărțire f32,
   apoi rotunjire la întreg, la egalitate la par), tăiat la [−127, 127]; rândul numai cu zero → `s = 1`, `q = 0`;
2. **produsul întreg** exact (int8 × int8 → int32) — asta face deja `mm_s8_v9n_nt` (I3, bit cu bit pe placă);
3. **scara la loc:** `y = (f32(p) · s_A) · s_B` (în ordinea asta, două înmulțiri f32 rotunjite), apoi `+ deplasarea` (f32).

Cele trei înmulțiri ale unui Linear (`y = x·Wᵀ + b`, x [T, K], W [N, K], dY [T, N]):

| Treaptă | Produs | Scara lui A | Scara lui B | Kronos (Q) |
|---|---|---|---|---|
| înainte | Y = X · Wᵀ | X pe rând (pe simbol) | W pe rând (pe ieșire) | Q1 |
| dX | dX = dY · W | dY pe rând (pe simbol) | W pe **coloană** (pe intrare) | Q2 |
| dW | dW = dYᵀ · X | dY pe **coloană** (peste simboluri) | X pe **coloană** | Q3 |

## 2. Aranjarea: un singur tipar, ambii operanzi cu K pe rând (`TB`)

`mm_s8_v9n_nt` citește op(A) ca [M, K] și op(B) ca [N, K] — **K pe rând la amândoi** (la int8 `ldmatrix` nu transpune, I3 §2.6).
Deci cine rotunjește scrie copia int8 **direct în așezarea cerută**:

| Produs | op(A) [M, K] scris ca | op(B) [N, K] scris ca | Cine rotunjește |
|---|---|---|---|
| înainte | Xq [T, K] (ca X) | Wq↔ [N, K] (ca W) | `q8_rows` (rând → rând) pe X și pe W |
| dX | dYq [T, N] (ca dY) | **Wq↕ᵀ [K, N]** (W transpus) | `q8_rows` pe dY; **`q8_cols_t`** pe W |
| dW | **dYq↕ᵀ [N, T]** (dY transpus) | **Xq↕ᵀ [K, T]** (X transpus) | **`q8_cols_t`** pe dY și pe X |

(↔ = scara pe rând, ↕ = scara pe coloană.) La dW dimensiunea adunată e T (simbolurile lotului): ambele copii au T pe rând, adică
**transpuse** față de cum le scrie pasul. Transpunerea se face o singură dată, în programul care rotunjește (citește o placă 64×64 f32,
o întoarce în memoria comună, scrie int8) — nu în înmulțire.

Greutățile se rotunjesc o dată pe pas (după AdamW nu se mai folosesc în pasul acela): două copii (↔ pentru înainte, ↕ᵀ pentru dX).
Activările X se rotunjesc de două ori (↔ la înainte, ↕ᵀ la dW, din același X f32 — Kronos păstrează X nerotunjit pentru dW);
gradienții dY la fel (↔ la dX, ↕ᵀ la dW).

## 3. Programele noi (patru, toate simple, legate de memorie)

| Program | Ce face | Octeți pe număr |
|---|---|---|
| `q8_rows` | un grup de lucru pe rând: max\|x\| (reducere în grup), `s`, `q`, scrie int8 + `s` | citește 4, scrie 1 |
| `q8_colmax` | plăci de 64 de rânduri: max\|x\| pe coloană → maxime parțiale [T/64, C] (fără atomice; maximul nu depinde de ordine, deci biții sunt aceiași oricum s-ar împărți) | citește 4 |
| `q8_cols_t` | maximul final pe coloană din parțiale, `s`; placa 64×64 f32 → memoria comună → int8 transpus [C, T] | citește 4, scrie 1 |
| `q8_rescale` | `y = (f32(p) · s_A[r]) · s_B[c]` (+ deplasare), pe loc (int32 → f32 la aceeași adresă) | citește 4, scrie 4 |

**Împărțirea f32 pe placă.** Specificația cere `x / s` rotunjit corect (IEEE). În GLSL `/` nu e garantat exact, iar NAK îl face cu
`MUFU.RCP` (aproximativ). O dublă rotunjire (x/s → f32 → întreg) poate schimba `q` lângă jumătăți (…,5). Drumul ales: **împărțirea
corect rotunjită scrisă de noi** din `rcp` + 3 `fma` (Markstein, idee publică): `r = rcp(b)`; `r = fma(fma(−b, r, 1), r, r)`;
`q0 = a·r`; `e = fma(−b, q0, a)`; `q = fma(e, r, q0)`, cu `precise` ca NAK să nu reordoneze. Domeniul nostru e îngust și sigur: `b = s > 0`,
`|a| ≤ 127·s`, câtul în [−127, 127]. Excepția cunoscută: **placa aruncă subnormalele (FTZ)**; un rând al cărui maxim e sub ~1,5e-36
poate da alt `q` decât procesorul. Modelul procesorului pentru placă (`*_gpu_order`) face același FTZ, ca verdictul să rămână bit cu bit.
Același lucru la `q8_rescale`: `precise`, ca `(p·s_A)·s_B + b` să nu devină un `FFMA` (altă rotunjire).

## 4. Ce rămâne neschimbat (și de ce contează)

- **Tipul de azi.** Kronos rotunjește operanzii aduși întâi în bf16 (autocast pe Windows, S144 B). Pasul nostru ține operanzii în **f32**
  și rotunjește direct din f32 = Kronos A **în modul F32** (pe procesor). Diferă puțin (bf16 schimbă `q` lângă jumătăți). Deci: P-II
  pe Windows judecă rețeta „8 biți din bf16”; pasul nostru pe placă se judecă bit cu bit față de **oracolul nostru** (= Kronos A F32),
  iar „învață la fel” se moștenește din P-II doar ca DEDUS. Scris acum, ca să nu fie descoperit târziu.
- **Cozile lipite** (`v8n_res` = bias + rezidual, `v8n_geluf` = GELU înainte, `v8n_gelu` = GELU' înapoi): la 8 biți întâi scara,
  apoi coada. Faza S1 le face în `q8_rescale` + programele de azi (separat); lipirea lor în capătul lui `mm_s8` e faza S3.
- Interfața publică: doar adăugări (modul nou `gpu_compute::q8_step`, programe noi). Nimic redenumit.

## 5. Fazele

| Faza | Ce | Unde | Nou pentru placă |
|---|---|---|---|
| **S0** | inventarul exact din cod: care din cele ~99 de lansări de înmulțire sunt cele 4 Linear × 12 straturi × 3 (înainte / dX / dW), formele, cozile | CALCUL | nimic |
| **S1a** (azi) | oracolul `gpu_compute::q8_step`: rotunjirea ↔ / ↕ᵀ exact ca Kronos A (F32), scara la loc, cele 3 produse prin așezarea `TB` + `mm_s8_wrap`; modelul plăcii (`rcp` aproximativ + corecția + FTZ); testele | SIMULARE | nimic |
| **S1b** | cele 4 programe GLSL, listarea NAK (Mesa 26.3.1), SHA-256, modulul `nvidia_ga104::q8_step`, `gpu-sim` | CALCUL + SIMULARE | nimic încă |
| **S2** | rândul scurt pe placă (prin Release-ul OS, când dă centrul fereastra): qkv / dX / dW #513 întregi pe 8 biți = rotunjire + `mm_s8_v9n_nt` + scara, bit cu bit față de oracol + timpul fiecărei bucăți | placa | 4 programe |
| **S3** | lipiri: rotunjirea ↔ în producători (LayerNorm are rândul întreg în grup), scara + coada în capătul lui `mm_s8` | SIMULARE, apoi placa | programe cu capăt nou |
| **S4** | pasul întreg pe 8 biți (Q3), lot 2 față de oracolul Q3, lot 6 timpul | placa | — |

**S4 doar după P-II (S144 B trecută la Kronos).** S2 nu atinge pasul (rând de probă), dar tot îl pornește doar centrul.

## 6. Socoteala (DEDUS; T = 3 072 de simboluri pe lot 6; pe strat Σ intrări = 768·3 + 3 072 = 5 376, Σ ieșiri = 2 304 + 768 + 3 072 + 768 = 6 912)

**Câștigul brut pe înmulțiri.** Cele 4 Linear × 3 produse ≈ 87 % din operațiile înmulțirilor pasului (capul legat restul; CALCUL pe forme);
dacă timpul urmează operațiile, ~60–70 ms din cele ~79,7 ms (DEDUS, S0 dă cifra exactă). La ×2–3,5 (I3: ×2,6 / ×3,4 / ×5,1 pe formele mari;
formele din pas sunt mai mici, deci mai puțin) → **−30…−50 ms**.

**Costul trecerilor separate (S1, fără lipiri)**, la 450–560 GB/s (MĂSURAT la copieri mari, os-526):

| Ce | Octeți pe număr | Numere pe pas | Trafic |
|---|---|---|---|
| X: ↔ (5) + ↕ᵀ (4 + 4 + 1) | 14 | 12 × 3 072 × 5 376 = 198 M | 2,8 GB |
| dY: ↔ + ↕ᵀ | 14 | 12 × 3 072 × 6 912 = 255 M | 3,6 GB |
| W: ↔ + ↕ᵀ (o dată pe pas) | 14 | 12 × 7,08 M = 85 M | 1,2 GB |
| scara la loc (citește int32, scrie f32) | 8 | 12 × 44,8 M = 538 M | 4,3 GB |
| **total** | | | **~11,9 GB → +21…+27 ms**, plus ~340 lansări (+1,3–1,6 ms) |

Deci S1 singur câștigă puțin: **net −2…−27 ms** (bandă largă; mijlocul ~−12). Lipirile din S3 taie scara la loc (−4,3 GB) și rotunjirea ↔ a
lui X în LayerNorm (−~0,9 GB) → costul scade la ~6–7 GB (+11…+15 ms) → **net −15…−39 ms** (109 → ~70–94 ms). Ținta cinstită din C-169
(×1,2–1,4 = 78–91 ms) e în banda asta.

**Memoria plăcii în plus** (CALCUL): copiile greutăților 2 × 85 M B = 170 MB; copiile activărilor sunt de scurtă durată (cel mai mare
operand: 3 072 × 3 072 × 1 B ≈ 9,4 MB × 2 + scările); rezultatul int32 se scrie în locul rezultatului f32 de azi (scara se face pe loc).
**< 250 MB.**

## 7. Predicțiile (scrise înainte de cod; procentele = cât de sigur sunt)

| # | Ce | Unde | Prezis | Sigur |
|---|---|---|---|---|
| H1 | `q8_step::quantize_rows` / `quantize_cols_t` = formula Kronos A (F32) scrisă direct, bit cu bit (inclusiv rând zero, ±127 tăiat, jumătăți exacte) | SIMULARE | da | 95 % |
| H2 | împărțirea plăcii (`rcp` greșit cu până la ±2 ulp + corecția + FTZ) = împărțirea IEEE pe tot domeniul nostru (cât în [−127, 127], `s` normal); `q` identic | SIMULARE | da | 80 % |
| H3 | înainte / dX / dW prin așezarea `TB` + `mm_s8_wrap` + scara = Kronos A F32 scris direct, bit cu bit, pe forme mici și pe felii din formele #513 | SIMULARE | da | 90 % |
| H4 | dW cu operanzii neîntorși (A [T, N] luat ca [M, K]) dă **alt** rezultat (proba că aranjarea contează, nu e o trecere goală) | SIMULARE | da | 99 % |
| H5 | S0: toate produsele celor 4 Linear au M, N multiplu de 64 și K multiplu de 64, K ≤ 3 072 (fără depășire int32: 3 072 · 127² < 2³¹) | CALCUL | da | 85 % |
| H6 | S1b listare: fără `ldl`/`stl`; împărțirea = 1 `MUFU.RCP` + ≤ 4 `FFMA` + 1 `FMUL`; scara la loc fără `FFMA` (doar `FMUL`, `FMUL`, `FADD`) | CALCUL | da | 60 % |
| H7 | S2 placa: rotunjire + `mm_s8_v9n_nt` + scara = oracolul, bit cu bit, pe qkv / dX / dW #513 | placa | da | 80 % |
| H8 | S2 placa: `q8_rows` pe X 3 072 × 768 în 25–45 µs; `q8_colmax` + `q8_cols_t` pe dY 3 072 × 2 304 în 0,12–0,20 ms; `q8_rescale` pe 3 072 × 2 304 în 0,10–0,15 ms | placa | în bandă | 35 % |
| H9 | pasul, lot 6, S1 (fără lipiri), Q3: **net −2…−27 ms** | placa (S4) | în bandă | 30 % |
| H10 | pasul, lot 6, cu lipirile S3: **net −15…−39 ms** | placa (S4) | în bandă | 25 % |
| H11 | memoria plăcii în plus < 250 MB | CALCUL | da | 80 % |

**Regula de oprire (scrisă acum):** dacă după S2 costul măsurat al rotunjirilor + scării, adunat pe pas (DEDUS din cifrele S2), mănâncă
mai mult de 80 % din câștigul brut al înmulțirilor → S4 nu pornește fără lipirile S3; dacă nici cu S3 (socoteala pe cifrele S2) netul nu
trece de **−3 %** din pas (~3,3 ms) → pista „8 biți în pas” se oprește și scriu de ce. Dacă H2 pică (împărțirea plăcii nu poate fi făcută
exactă), verdictul S2 trece de la „bit cu bit” la „aceleași `q` cu excepțiile numărate” — **numai** cu decizie scrisă înainte de placă.

## 8. Surse
Kronos A (`cyberspace/module/model_q8.py`, citit, nimic copiat: e Python, noi scriem Rust / GLSL); I3 (`docs/C-169_I3_MM_S8_V9.md`,
`docs/C-169_OS531_I3.md`); v10 (`docs/C-168_V10_F16_PROPUNERE.md` §4: aceeași lucrare la producători). Împărțirea corect rotunjită prin
reciproc + corecție cu FMA: P. Markstein, „Computation of elementary functions on the IBM RISC System/6000 processor” (1990) — idee
publică, scrisă de noi. PTX ISA (public): `rcp.approx.f32` (eroare maximă publicată 1 ulp). Niciun cod străin.
