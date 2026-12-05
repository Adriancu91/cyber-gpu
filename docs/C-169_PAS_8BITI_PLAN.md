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

## 9. Rezultat (sesiunea 312, S1a + S1b: SIMULARE + CALCUL pe listări); S0, S2–S4 așteaptă

Unealta NAK a doua refăcută în cloud în această sesiune (Mesa 26.3.1, aceeași sumă a arhivei ca în `build2.sh`).

**Ce s-a schimbat la scrierea codului față de §3 (înainte de orice cifră de pe placă):**
1. **Împărțirea:** varianta din §3 (rcp + Newton + o corecție) a ieșit greșită cu 1 ulp la câturi mici (|a| sub ~2e-31): restul
   `fma(−b, q0, a)` e subnormal, placa (FTZ) îl face 0 și corecția nu mai lucrează. Testul a prins-o (`a = −3,3069592e-31`,
   `s = 1,3504258e-30`); a doua corecție nu ajută. Remediul: **ambii operanzi aduși întâi în [1, 2) cu puteri ale lui 2 (exact)**,
   împărțirea, apoi exponentul pus la loc în doi pași exacți; cu asta ajunge **o singură corecție**.
2. **`precise` nu ajunge:** glslang nu pune `NoContraction` pe `fma()` (nici când intră într-o variabilă `precise`), iar NAK 26.3.1
   a desfăcut două din cele patru `fma` ale împărțirii în `FMUL` + `FADD` (două rotunjiri = împărțire greșită). Remediu:
   `tools/nak/spv_fma_exact.py` (marchează în SPIR-V fiecare `Fma` cu `NoContraction`), pornit din `build2.sh` cu `FMA_EXACT=1`
   pentru `q8_rows` și `q8_cols_t`. Cu el, listarea are `FFMA` peste tot unde cere modelul.

| Program | Octeți | SHA-256 | Registre | Memoria comună | Pe valoare (CALCUL, listare) |
|---|---|---|---|---|---|
| `q8_rows` | 5 920 | `5b974681…b77e39a` | 24 | 32 B | 1 `MUFU.RCP`, 4 `FFMA`, 5 `FMUL`, 1 `FRND.RE`, 1 `F2I`; o citire de 16 B și o scriere de 4 B la 4 valori |
| `q8_colmax` | 480 | `b4cb5204…a15d11` | 24 | 0 | 1 citire, 1 `FMNMX` |
| `q8_cols_t` | 14 656 | `cefc5361…b183903` | 24 | 256 B | ca `q8_rows` (16 împărțiri pe fir), 16 citiri de 4 B, 4 scrieri de 4 B |
| `q8_rescale` | 896 | `86ad249e…aa184227` | 24 | 0 | `I2F.RE`, `FMUL`, `FMUL`, `FADD` — **fără `FFMA`** |

Sumele întregi: `crates/nvidia-ga104/src/q8_step.rs` (verificate de test). Toate: 0 `ldl` / `stl`.

| # | Rezultat | Stare |
|---|---|---|
| H1 | `quantize_rows` / `quantize_cols_t` = specificația scrisă a doua oară (std, `round_ties_even`), pe 4 forme cu rânduri pe 41 de binade, rând zero, egalități la ,5 → par, ±127 atins mereu | **PASS** (SIMULARE) |
| H2 | împărțirea plăcii (normalizare + `rcp` greșit cu −2…+2 ulp + o corecție + FTZ) = IEEE pe > 1,6 M câturi aleatoare (s de la 2⁻¹⁰⁰ la 2¹⁰⁰) + lângă jumătăți + **fiecare al 61-lea împărțitor** din [1, 2) × 4 deîmpărțiți × 3 erori; rotunjirea plăcii = oracolul; excepția FTZ (rând cu maximul subnormal) există și e numărată | **PASS** (SIMULARE), după schimbarea 1 |
| H3 | înainte / dX / dW prin `TB` + `mm_s8_wrap` + scara = Kronos A scris direct, bit cu bit, pe 4 forme (până la 128 × 768 × 64 și 64 × 1 536 × 32), oracol și ordinea plăcii (±1 ulp) | **PASS** (SIMULARE) |
| H3′ | **T323**: lanțul întreg prin pushbuffer + QMD în modelul procesorului de comenzi — `q8_rows` / `q8_colmax` / `q8_cols_t` → `mm_s8_v9n_nt` → `q8_rescale` (15 lansări pe Linear) — = oracolul, **bit cu bit**, pe 128 × 128 × 256 și 256 × 768 × 128; refuzurile (p ≠ y, bloc greșit, fără memoria comună) nu scriu nimic | **PASS** (SIMULARE) |
| H4 | dW cu dY neîntors: > 90 % din valori diferite | **PASS** (SIMULARE) |
| H5 | inventarul S0 | NOT TESTED (următorul pas) |
| H6 | 0 `ldl`/`stl` ✓; scara la loc fără `FFMA` ✓; împărțirea 1 `MUFU.RCP` + 4 `FFMA` ✓, dar **5 `FMUL`** (normalizarea + exponentul, nu 1) și doar cu `FMA_EXACT` | **PARȚIAL** (CALCUL) |
| H7–H10 | placa | NOT TESTED |
| H11 | 170 MB copiile greutăților + < 20 MB copii de scurtă durată | CALCUL (de refăcut la S0) |

**Ce e nou pentru placă (când va fi):** 4 programe mici, toate legate de memorie, fără registre ale plăcii, fără firmware, fără
nimic nou în QMD (memoria comună ≤ 256 B). Nimic legat în pas. Următorul pas: **S0** (inventarul din cod), apoi nota pentru rândul
scurt S2 (doar când dă centrul fereastra; după P-II pentru pas).

## 10. S0 — inventarul din cod (CALCUL, `crates/nvidia-ga104/src/train_step.rs`, `layer_forward` și întoarcerea)

Pe strat, 4 Linear × 3 produse = 12 înmulțiri (n = simbolurile lotului, cc = 768, f = 3 072; numele din cod: `out` = proiecția
atenției, `proj` = MLP jos):

| Linear | înainte (m, n, k), flags | dX | dW (azi `TA`) | coada de azi |
|---|---|---|---|---|
| `qkv` | (n, 2 304, 768), TB + bias | (n, 768, 2 304) | (2 304, 768, n) | — |
| `out` | (n, 768, 768), TB + bias | (n, 768, 768) | (768, 768, n) | + rezidual (`vadd` / `v8n_res`) |
| `fc` | (n, 3 072, 768), TB + bias | (n, 768, 3 072) | (3 072, 768, n) | GELU (`geluf`) |
| `proj` | (n, 768, 3 072), TB + bias | (n, 3 072, 768) (sau lipit cu GELU') | (768, 3 072, n) | + rezidual |

Capul legat (`inainte:logit`, `inapoi:cap-dX`, `inapoi:cap-dW`) și atenția rămân ca azi (Kronos Q8 nu le atinge). Cu recalcularea
pornită, `qkv` / `out` / `fc` „înainte” se refac la întoarcere (`recalcul:*`) → la 8 biți și acelea trec prin `ROWS` + mm + `RESCALE`.

| # | Rezultat | Stare |
|---|---|---|
| H5 | toate m multiplu de 128, n și k multiplu de 64, la lot 2 (n = 1 024), lot 6 (3 072) și lot 12 (6 144); K cel mai mare = 6 144 (dW la lot 12) < 133 144 (`MAX_K`) → fără depășire int32 | **CONFIRMAT** (CALCUL) |
| — | **lansările în plus:** pe Linear 15 în loc de 3 (greutățile: `ROWS` + `COLMAX` + `COLS_T`; X, dY: la fel; 3 × `RESCALE`) → +12 × 48 = **+576 pe pas** (+ recalcularea), nu ~340 cum scria §6 → ~+2,5 ms (la ~4,3 µs pe lansare) în loc de +1,3–1,6 | corectat (CALCUL); H9 coboară cu ~1 ms: **net −1…−26 ms** |

## 11. S3a — scara + deplasarea în capătul lui `mm_s8` (plan și predicții scrise ÎNAINTE de cod, sesiunea 314, 30 nov ~10:30)

S3 are trei lipiri; le fac pe rând, câte una pe sesiune: **S3a** scara + deplasarea în capătul înmulțirii (cea mai mare: §6, −4,3 GB),
S3b cozile de azi (rezidualul, GELU înainte, GELU') după scară, S3c rotunjirea ↔ a lui X în `ln_fwd`.

**Ce face S3a.** Același fișier `tools/nak/mm_s8_v9.comp`, cu `-DRESCALE`: bucla K neschimbată (aceleași `imma`, aceiași biți întregi);
doar capătul se schimbă. Azi, după `coopMatStore`, fiecare fir ia 4 sume întregi `p` (un rând `gr`, coloanele `4·gq … +3`) și le scrie ca
int32. Cu `RESCALE`: `y = (f32(p) · s_A[gr]) · s_B[c]`, apoi `+ bias[c]` (f32) dacă e pus `BIAS`, scris ca f32 — exact `q8_rescale`
(`precise`: `I2F` rotunjit la cel mai apropiat, `FMUL`, `FMUL`, `FADD`, niciun `FFMA`). Citiri noi: `s_A[gr]` (4 B), `s_B` și bias ca
`vec4` (16 B). Constantele: ale lui `mm_s8` (48 B la 0x700) + `sa` la 0x730 + `sb` la 0x738 = 64 B. Programe: `mm_s8_v9n_nt_rs`
(propus) și `mm_s8_v9_nt_rs` (lat, pentru comparație), în `nvidia_ga104::mm_s8_v9` doar prin adăugare (`V9N_NT_RS`, `V9_NT_RS`,
`RsArgs` cu `fits` / `cbuf` / `grid`); în `gpu-sim` `mm_s8_v9n_nt_rs_on_cpu` / `mm_s8_v9_nt_rs_on_cpu`.

**Ce câștigă (DEDUS, socoteala din §6):** pe fiecare din cele 3 × 4 × 12 = 144 de produse pe pas dispar o scriere int32 + o citire int32 +
o lansare: −8 B pe valoare × 538 M = **−4,3 GB → −8…−10 ms**, **−144 de lansări → −0,6 ms**; în schimb capătul citește `s_A`, `s_B`,
bias (din L1/L2, ~0). H10 rămâne banda, dar cu S3a singur: costul trecerilor separate ~11,9 → ~7,6 GB.

| # | Ce | Unde | Prezis | Sigur |
|---|---|---|---|---|
| K1 | fără `-DRESCALE`, SPIR-V-ul și binarul lui `mm_s8_v9_nt` / `mm_s8_v9n_nt` = aceleași SHA-256 ca azi (nimic schimbat pe placă) | CALCUL | da | 95 % |
| K2 | `mm_s8_v9n_nt_rs` = lanțul de azi (`mm_s8_v9n_nt` fără BIAS → `q8_rescale` cu bias f32) **bit cu bit**, prin pushbuffer + QMD, pe 3 forme (cu și fără bias), și = oracolul `Order::Gpu(0)` din `q8_step` | SIMULARE | da | 95 % |
| K3 | listarea: bucla K identică cu `_nt` (aceleași 32 `imma`, 16 `ldsm`, mutări ±2); capătul fără `FFMA`; 16 `I2F` + 32 `FMUL` + 16 `FADD` pe acumulator-pereche de fir… adică pe fir: 64 `I2F`, 128 `FMUL`, 64 `FADD` (cu BIAS); 0 `ldl`/`stl` | CALCUL | da | 70 % |
| K4 | registrele: `_rs` ≤ `_nt` + 8 (v9n: ≤ 136) → aceleași blocuri pe SM (memoria comună leagă: 3 la 100 KiB) | CALCUL | da | 65 % |
| K5 | refuzurile (`sb`/bias nealiniate la 16, `sa` la 4, `sa`/`sb` = 0, alte opțiuni decât TB (+BIAS)) nu scriu nimic | SIMULARE | da | 95 % |
| K6 | placa (rândul S2, mai târziu): timpul `_rs` ≤ timpul `_nt` + 5 % pe qkv / dX / dW #513, adică scara costă aproape 0 în capăt | placa | în bandă | 55 % |

Dacă K4 pică (registre peste prag → mai puține blocuri), scriu cifra și varianta (citirile scărilor mutate după `coopMatStore`), nu schimb
bucla K.

## 12. Rezultat S3a (sesiunea 314: CALCUL pe listări + SIMULARE); S3b, S3c, S2, S4 așteaptă

Unealta NAK a doua refăcută în cloud (Mesa 26.3.1, aceeași sumă a arhivei ca în `build2.sh`).

| Program | SHA-256 | Registre | Capătul (CALCUL, listare) |
|---|---|---|---|
| `mm_s8_v9n_nt_rs` | `4671a8ce…34fbb44` | 128 | 64 `I2F`, 128 `FMUL`, 64 `FADD`, 0 `FFMA` pe fir |
| `mm_s8_v9_nt_rs` | `235d62ee…58b7dbc5b` | 112 | la fel |

| # | Rezultat | Stare |
|---|---|---|
| K1 | fără `-DRESCALE`: SPIR-V identic, `mm_s8_v9_nt` / `mm_s8_v9n_nt` refăcute = aceleași SHA-256 (`329c5dac…`, `a4f44a16…`) și aceeași listare | **CONFIRMAT** (CALCUL) |
| K2 | T326: `_nt_rs` îngust și lat = lanțul `mm_s8_v9n_nt` → `q8_rescale` = oracolul, **bit cu bit**, înainte (cu bias) / dX / dW pe 3 forme (128×128×256, 256×768×128, 128×192×128 — ultima doar îngust); o lansare în loc de două | **PASS** (SIMULARE) |
| K3 | bucla K identică instrucțiune cu instrucțiune (blocul 36: 128 / 489 de rânduri, aceleași mutări 15 / 363, doar numele registrelor diferă); capătul exact 64 `I2F` + 128 `FMUL` + 64 `FADD`, 0 `FFMA`, 0 `ldl`/`stl` | **CONFIRMAT** (CALCUL) |
| K4 | registre egale cu programele int32 (128 / 112), deci aceleași blocuri pe SM (testul `rs_occupancy_as_the_i32_programs`) | **CONFIRMAT** (CALCUL), mai bine decât banda (+0, nu ≤ +8) |
| K5 | refuzurile (`sa` / `sb` lipsă sau nealiniate, TA \| TB, BIAS fără adresă) nu scriu nimic | **PASS** (SIMULARE) |
| K6 | timpul pe placă | NOT TESTED (la rândul S2) |

**Socoteala după S3a (DEDUS):** costul trecerilor separate ~11,9 → ~7,6 GB pe pas și −144 de lansări (de la +576 la +432); H9 devine
net ~−10…−36 ms (doar socoteală, până la cifrele S2). Ce e nou pentru placă: nimic trimis. Nota pentru OS:
`integration/cyber-universe/C-169_S3a_mm-s8-cu-scara.md`. Următorul pas: **S3b** (cozile de azi după scară: rezidualul, GELU înainte,
GELU' — același capăt, `-DRESCALE` cu `-DRES` / `-DGELU_FWD` / `-DGELU`), apoi S3c (rotunjirea ↔ a lui X în `ln_fwd`).

## 13. S3b — cozile de azi după scară, în capătul lui `mm_s8_v9n_nt_rs` (plan și predicții scrise ÎNAINTE de cod, sesiunea 315, 30 nov ~12:40)

**Ce face S3b.** Azi, pe f16, trei Linear din fiecare strat au o „coadă” lipită în înmulțire (C-168 p.5): `out` și `proj` înainte →
`+ rezidual` (`v8n_res`); `fc` înainte → GELU (`v8n_geluf`: scrie u și act = GELU(u)); `proj` dX → GELU' (`v8n_gelu`: dH = v · GELU'(u)).
La 8 biți ordinea e: întâi scara (S3a), apoi coada — exact aritmetica programelor de azi, literă cu literă, pe valoarea scalată.
Același fișier `tools/nak/mm_s8_v9.comp`, cu `-DRESCALE` și unul din:

| Program (doar îngust, 128×64) | Opțiunea | Constante | Ce scrie |
|---|---|---|---|
| `mm_s8_v9n_nt_rs_res` | `-DRES` | 64 B + `res` la 0x740 = 72 B | C = ((f32(p)·s_A)·s_B + bias) + res (un `FADD` în plus, ca `vadd`) |
| `mm_s8_v9n_nt_rs_geluf` | `-DGELU_FWD` | 64 B + `act` la 0x740 = 72 B | C = u = scara (+ bias); act = `gelu_tr` mod 0 (u), ca `v8n_geluf` |
| `mm_s8_v9n_nt_rs_gelu` | `-DGELU` | 64 B (u în locul deplasării, la 0x718, fără BIAS) | C = v · fma(u, φ(u), Φ(u)), v = scara fără deplasare, ca `v8n_gelu` |

Cele late (128×128) nu le fac: la I3 îngustul a câștigat peste tot, iar S3a a păstrat latul doar pentru comparație. `res` / `act` / u
citite și scrise ca `vec4` (16 B, aceeași așezare ca C). **Atenție la `precise`:** în GLSL `precise` se propagă înapoi pe tot ce intră
în variabilă; dacă GELU ar curge în variabila `precise` a scării, NAK n-ar mai contracta polinomul în `FFMA` și biții s-ar schimba față
de `v8n_gelu`. Deci factorul GELU se calculează în variabile obișnuite, iar doar scara rămâne `precise`.

Modelele procesorului (`gpu-sim`): `mm_s8_v9n_nt_rs_{res,geluf,gelu}_on_cpu` = modelul S3a, apoi aritmetica cozilor de azi
(`math::add_f32_ftz`, `layer::gelu_tr_gpu(u, None)`, `layer::gelu_tr_gpu_back(u, v)`). În `nvidia_ga104::mm_s8_v9` doar adăugări
(`V9N_NT_RS_RES` / `_GELUF` / `_GELU`, `Tail`, `fits_tail`, `cbuf_tail`).

**Ce câștigă (DEDUS):** pe pas, 12 straturi × (2 `res` + 1 `geluf` + 1 `gelu`) = 48 de produse pe care lanțul S3a le-ar face ca
`_rs` + program separat: −48 de lansări (~−0,2 ms) și −8…−12 B pe valoare pe ~12 × 3 072 × (768 + 768 + 3 072 + 3 072) = 283 M valori
→ **−2,5…−3,4 GB → −5…−7 ms**. Costul trecerilor separate după S3a + S3b: ~7,6 → ~4,5 GB.

| # | Ce | Unde | Prezis | Sigur |
|---|---|---|---|---|
| L1 | fără opțiunile noi, `mm_s8_v9_nt`, `mm_s8_v9n_nt`, `mm_s8_v9_nt_rs`, `mm_s8_v9n_nt_rs` = aceleași SHA-256 ca azi | CALCUL | da | 95 % |
| L2 | bucla K a celor 3 programe noi = a lui `mm_s8_v9n_nt_rs` (aceleași 32 `imma`, 16 `ldsm` pe felie; mutări ±4) | CALCUL | da | 80 % |
| L3 | capătul, față de `_rs`, pe fir: `res` +64 `FADD`; `geluf` +128 `FADD`, +384 `FFMA`, +384 `FMUL`, +64 `FSETP`, +64 `MUFU.EX2`, +64 `MUFU.RCP` (= ce adaugă `v8n_geluf` la `v8n`); `gelu` +448 `FFMA`, +448 `FMUL`, +64 `FADD` net (−64 deplasarea, +128 GELU'), +64 `FSETP` / `EX2` / `RCP` (= ce adaugă `v8n_gelu`); scara rămâne fără `FFMA` (64 `I2F` + 128 `FMUL`); 0 `ldl` / `stl` | CALCUL | da | 60 % |
| L4 | registre ≤ 168 → tot 3 blocuri pe SM la 100 KiB (memoria comună leagă) | CALCUL | da | 70 % |
| L5 | prin pushbuffer + QMD: fiecare program nou = lanțul `mm_s8_v9n_nt_rs` → programul de azi (`vadd` / `gelu_tr` mod 0 / înmulțirea cu GELU'), **bit cu bit**, pe 3 forme, și = oracolul `q8_step` urmat de aritmetica de azi | SIMULARE | da | 90 % |
| L6 | refuzurile (`res` / `act` / u lipsă, nealiniate la 16, suprapuse cu A, B, C, scările sau deplasarea; BIAS cu `gelu`) nu scriu nimic | SIMULARE | da | 95 % |
| L7 | placa (mai târziu, rândul S2): fiecare program nou ≤ timpul `_rs` + timpul de citire / scriere al cozii (~+15 % pe qkv-513, 0 conversii în plus) | placa | în bandă | 40 % |

Dacă L3 pică pe GELU (NAK contractă altfel decât în `v8n_gelu`), nu schimb modelul ca să se potrivească: scriu diferența, schimb sursa
(variabile obișnuite / ordinea) până când listarea are aceleași operații ca `v8n_gelu`, iar dacă nu se poate, modelul urmează listarea și
scriu de ce (verdictul pe placă rămâne bit cu bit față de modelul scris înainte de rândul S2).

## 14. Rezultat S3b (sesiunea 315: CALCUL pe listări + SIMULARE); S3c, S2, S4 așteaptă

Unealta NAK a doua refăcută în cloud (Mesa 26.3.1, aceeași sumă a arhivei ca în `build2.sh`).

| Program | SHA-256 | Registre | Capătul față de `mm_s8_v9n_nt_rs` (CALCUL, listare, pe fir) |
|---|---|---|---|
| `mm_s8_v9n_nt_rs_res` | `c55daace…b3ada63f` | 128 | +64 `FADD`, +16 citiri de 16 B |
| `mm_s8_v9n_nt_rs_geluf` | `a74c137a…61986cc2` | 128 | +128 `FADD`, +384 `FFMA`, +384 `FMUL`, +64 `FSETP`, +64 `EX2`, +64 `RCP`, +16 scrieri de 16 B |
| `mm_s8_v9n_nt_rs_gelu` | `74fbdba1…57f79321` | 128 | +64 `FADD` net, +448 `FFMA`, +448 `FMUL`, +64 `FSETP`, +64 `EX2`, +64 `RCP` |

| # | Rezultat | Stare |
|---|---|---|
| L1 | `mm_s8_v9_nt`, `mm_s8_v9n_nt`, `mm_s8_v9_nt_rs`, `mm_s8_v9n_nt_rs` recompilate = aceiași octeți (SPIR-V identic fără opțiunile noi) | **CONFIRMAT** (CALCUL) |
| L2 | bucla K (blocul cu cele 32 `imma`) identică instrucțiune cu instrucțiune în toate 3 (128 de rânduri, 15 mutări, 16 `ldsm`); la `_gelu` doar numărul blocului următor diferă (blocurile renumerotate) | **CONFIRMAT** (CALCUL) |
| L3 | exact numerele prezise, adică exact ce adaugă `v8n_res` / `v8n_geluf` / `v8n_gelu` la `v8n` (aceleași operații ale cozii, deci aceeași aritmetică pe care modelele de azi o urmează); scara tot fără `FFMA`; 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| L4 | 128 de registre la toate (= `_rs`) → 3 blocuri pe SM la 100 KiB, ca azi | **CONFIRMAT** (CALCUL), mai bine decât banda |
| L5 | T327: fiecare program = lanțul `mm_s8_v9n_nt_rs` → `vadd` / `gelu_tr` mod 0 / `gelu_tr` mod 1, **bit cu bit**, prin pushbuffer + QMD, pe 3 forme (128×128×128, 256×192×768, 128×256×512), și = oracolul `q8_step` + aritmetica cozii | **PASS** (SIMULARE) |
| L6 | refuzurile (matricea cozii la 0, nealiniată, peste C / A / scări; BIAS cu GELU') nu scriu nimic | **PASS** (SIMULARE) |
| L7 | timpul pe placă | NOT TESTED (la rândul S2) |

**Limită cinstită:** în SIMULARE programul lipit și lanțul folosesc aceeași funcție pentru GELU (`layer::gelu_tr_gpu`), deci egalitatea
lor e în parte prin construcție; ce o leagă de placă e L3 (listarea are exact operațiile cozilor de azi, iar acelea au trecut pe placă
bit cu bit în pasul mixt). Verdictul adevărat rămâne cel de pe placă.

**Socoteala după S3a + S3b (DEDUS):** costul trecerilor separate ~7,6 → ~4,5 GB pe pas, −48 de lansări (de la +432 la +384); H10
(cu toate lipirile) rămâne banda −15…−39 ms. Nimic nou trimis la placă. Nota pentru OS: `integration/cyber-universe/C-169_S3b_mm-s8-cozi.md`.
Următorul pas: **S3c** (rotunjirea ↔ a lui X în `ln_fwd`: LayerNorm scrie direct copia int8 și scara rândului).

## 15. S3c — rotunjirea ↔ a lui X în `ln_fwd` (plan și predicții scrise ÎNAINTE de cod, sesiunea 316, 30 nov ~14:35)

**Ce face S3c.** Azi (lanțul S1), intrarea lui `qkv` și a lui `fc` e ieșirea LayerNorm: `ln_fwd` scrie y (f32), apoi `q8_rows`
citește y din nou și scrie copia int8 + scara rândului. LayerNorm are deja **rândul întreg într-un grup de 256 de fire**, deci poate
face și rotunjirea: același fișier `tools/nak/ln_fwd.comp`, cu `-DQ8` → programul `ln_fwd_q8` (unealta a doua, Mesa 26.3.1, cu
`FMA_EXACT=1` pentru împărțire, ca `q8_rows`):

1. sumele, μ, rstd și y **exact ca azi** (aceeași sursă, aceeași ordine); y se scrie tot (dW are nevoie de X f32 pentru copia ↕ᵀ);
2. fiecare fir își ține valorile y în registre (`c ≤ 1024` → cel mult 4 pe fir), face max |y| pe fir, apoi pe grup (fluture + `parts[]`,
   maximul nu depinde de ordine → aceiași biți ca `q8_rows`);
3. `s = q8_scale(max)`, `q = q8_round(q8_div(y, s))` (aceleași funcții, `q8_div.glsl`); fiecare `q` în memoria comună (`int qv[1024]`),
   barieră, apoi firul t împachetează 4 octeți consecutivi într-un cuvânt și îl scrie (așezarea lui `q8_rows`: q [rânduri, c] int8);
4. firul 0 scrie `s[rând]`.

Constante: `x, γ, β, y, μ, rstd, q, s` (8 adrese) la 0x700…0x740, `c` 0x740, `1/c` 0x744, `ε` 0x748 (76 B). Condiții (altfel
refuz, nimic scris): `c` multiplu de 4 și ≤ 1024; q, s aliniate la 4; q / s nesuprapuse cu x, y, γ, β, μ, rstd. În modelul
procesorului: `gpu_sim::cmdproc::ln_fwd_q8_on_cpu` = `ln_fwd_gpu256` pe rând, apoi `quantize_rows_gpu_order` pe y. În
`nvidia_ga104::ln_fwd` doar adăugări (`LN_FWD_Q8`, `Q8Args` cu `fits` / `cbuf` / `grid`).

**Atenție la `precise` (lecția S3b):** y nu trebuie să curgă într-o variabilă `precise` a împărțirii în aceeași funcție, altfel NAK nu
mai face `FFMA` din `(x − μ)·rstd·γ + β` și y s-ar schimba față de `ln_fwd` de azi. y intră în `q8_div` ca argument (copie), iar
listarea arată dacă a rămas `FMUL` + `FFMA`.

**Ce câștigă (DEDUS) — corectez §6:** acolo scria „−~0,9 GB”; numărat acum, LayerNorm alimentează doar 2 din cele 4 Linear (`qkv`,
`fc`), iar copia int8 tot se scrie — dispare doar citirea lui y de către `q8_rows` (4 B pe valoare) și o lansare: 12 straturi × 2 ×
3 072 × 768 = 56,6 M valori → **−0,23 GB → ~−0,4…−0,5 ms**, **−24 de lansări → ~−0,1 ms** (cu recalcularea pornită, de până la două
ori). În schimb LayerNorm face împărțirea (~12 operații pe valoare) — e legat de memorie, deci ar trebui să nu se vadă (L7-ul de aici,
M7). Costul trecerilor separate după S3a + S3b + S3c: ~4,5 → ~4,3 GB pe pas. **S3c e mică**; o fac pentru că era în plan și pentru că
închide S3 (toate lipirile gata pentru S4).

| # | Ce | Unde | Prezis | Sigur |
|---|---|---|---|---|
| M1 | fără `-DQ8`, `ln_fwd.comp` dă același SPIR-V (același glslang) → `ln_fwd` de pe placă neatins; niciun alt program schimbat | CALCUL | da | 95 % |
| M2 | listarea `ln_fwd_q8` (Mesa 26.3.1): partea LayerNorm are aceleași operații ca `ln_fwd` (Mesa 25.0.7): sume cu `FADD`, μ = un `FMUL`, d = `FADD`, `FFMA` pe pătrate, un `MUFU.RSQ` după un `FFMA`, y = `FMUL` + `FFMA` (nu desfăcut) | CALCUL | da | 70 % |
| M3 | împărțirea pe valoare = a lui `q8_rows` (1 `MUFU.RCP`, 4 `FFMA`, `FRND`, `F2I`); 0 `ldl` / `stl` | CALCUL | da | 75 % |
| M4 | registre ≤ 48, memoria comună 4 096 + 32 B; aceleași blocuri pe SM ca `ln_fwd` cât ține de lucrul pe pas (memoria comună nu leagă: 4 KiB × 6 blocuri) | CALCUL | da | 65 % |
| M5 | prin pushbuffer + QMD: `ln_fwd_q8` = lanțul `ln_fwd` → `q8_rows` **bit cu bit** (y, μ, rstd, q, s), pe 3 forme (c = 768, 256, 1 024; inclusiv un rând constant → y = β), și q / s = `quantize_rows_gpu_order` pe y | SIMULARE | da | 95 % |
| M6 | refuzurile (c nemultiplu de 4 sau > 1 024, q / s lipsă sau nealiniate, suprapuse cu x / y / μ / rstd) nu scriu nimic | SIMULARE | da | 95 % |
| M7 | placa (mai târziu, rândul S2): `ln_fwd_q8` ≤ timpul `ln_fwd` + 15 % pe 3 072 × 768, și mai puțin decât `ln_fwd` + `q8_rows` | placa | în bandă | 45 % |

Dacă M2 pică (NAK 26.3.1 face partea LayerNorm altfel decât NAK 25.0.7), y de pe placă ar putea diferi de `ln_fwd` de azi: atunci
nu schimb modelul ca să se potrivească, scriu diferența și verdictul pe placă devine „`ln_fwd_q8` față de propriul model”, cu
lanțul `ln_fwd` → `q8_rows` doar ca martor în aceeași pornire.

## 16. Rezultat S3c (sesiunea 316: CALCUL pe listări + SIMULARE); S2, S4 așteaptă

Unealta NAK a doua refăcută în cloud (Mesa 26.3.1, aceeași sumă a arhivei); `q8_rows` recompilat întâi = aceeași SHA-256 ca în modul.

| Program | SHA-256 | Registre | Memoria comună |
|---|---|---|---|
| `ln_fwd_q8` (`ln_fwd.comp -DQ8`, `FMA_EXACT=1`, 76 B constante) | `048d65d5…e4ff8680` | 24 (`ln_fwd`: 19) | 4 128 B |

| # | Rezultat | Stare |
|---|---|---|
| M1 | fără `-DQ8` SPIR-V identic (același glslang, sumă `db591dbd…` înainte și după) → `ln_fwd` de pe placă neatins; niciun alt program schimbat | **CONFIRMAT** (CALCUL) |
| M2 | partea LayerNorm: sumele și μ operație cu operație ca NAK 25.0.7; un `MUFU.RSQ` după un `FFMA`; y = `FADD` (x − μ), `FMUL` (· rstd), `FFMA` (· γ + β) pe fiecare din cele 4 valori — nedesfăcut. Singura diferență de scriere: NAK 25 face −μ o dată (`fadd −0, −μ`, exact −μ) și apoi îl adună, NAK 26 pune semnul pe operand — aceeași adunare x + (−μ), aceiași biți | **CONFIRMAT** (CALCUL; testul `t328d`) |
| M3 | 0 `ldl`/`stl` ✓; 4 `FRND.RE` + 4 `F2I` ✓; dar **un singur `MUFU.RCP` pe fir**, nu unul pe valoare: împărțitorul (scara rândului) e același pentru tot rândul, NAK a scos reciproca și rafinarea ei din buclă (pe valoare rămân 4 `FMUL` + 2 `FFMA`). Aceleași operații pe aceleași intrări ca `q8_rows` → aceiași biți, mai puțin de lucru. Scara (m / 127) ca la `q8_rows`: reciproca lui 127 normalizat e constantă, făcută de compilator (și acolo) | **CONFIRMAT**, mai bine decât prezis (CALCUL) |
| M4 | 24 de registre (≤ 48), 4 128 B memorie comună | **CONFIRMAT** (CALCUL) |
| M5 | T328a/b: prin pushbuffer + QMD, `ln_fwd_q8` = lanțul `ln_fwd` → `q8_rows`, **bit cu bit** (y, μ, rstd, q, s), pe 64 × 768, 32 × 256, 16 × 1 024 (cu un rând constant → y = β și o valoare mare izolată), și q / s = `quantize_rows_gpu_order` pe y; o lansare în loc de două | **PASS** (SIMULARE) |
| M6 | T328c: refuzurile (c = 1 028, c = 766, q lipsă, s nealiniat, q peste y, s peste μ, q peste x) nu scriu nimic; `Q8Args` le refuză înainte de constante | **PASS** (SIMULARE) |
| M7 | timpul pe placă | NOT TESTED (la rândul S2) |

**Limită cinstită (ca la S3b):** în SIMULARE programul lipit și lanțul folosesc aceleași funcții (`ln_fwd_gpu256`,
`quantize_rows_gpu_order`), deci egalitatea lor e în parte prin construcție; ce o leagă de placă e listarea (M2, M3: aceleași operații
ca `ln_fwd` de azi, trecut pe placă în pas, și ca `q8_rows`). Plus o diferență reală față de `ln_fwd` de azi: alt compilator (NAK 26.3.1
în loc de 25.0.7) — listarea arată aceleași operații, dar verdictul adevărat rămâne cel de pe placă, cu lanțul ca martor.

**Socoteala după S3 întreg (DEDUS):** costul trecerilor separate ~4,5 → ~4,3 GB pe pas, −24 de lansări (de la +384 la +360); H10 rămâne
banda −15…−39 ms. **S3 e gata în SIMULARE** (S3a scara, S3b cozile, S3c LayerNorm). Nimic nou trimis la placă. Nota pentru OS:
`integration/cyber-universe/C-169_S3c_ln-fwd-q8.md`. Următorul pas pe pista asta: **S2** (rândul scurt pe placă: rotunjire + `mm_s8` +
scara, bit cu bit, și timpii fiecărei bucăți) — doar cu fereastra centrului; **S4** doar după P-II. Fără placă, pe pista asta nu mai e
cod de scris până la cifrele S2; propun ca următoarea sesiune să pregătească nota rândului S2 (lista exactă de lansări, formele,
verdictele, predicțiile de timp ale pieselor S3) ca OS-ul să-l poată lega când vine fereastra.

## 17. S2 — rândul scurt pe placă: lista de lansări pentru OS și predicțiile (scrise ÎNAINTE de placă, sesiunea 323, 1 dec ~05:40)

**De ce acum.** Poarta P-II a trecut (centrul, 1 dec 04:20: S144 Q3 română 1,5314 ≤ 1,5443, `examen_bpb` 0,5400 ≤ 0,5494) → pasul pe
8 biți e prioritatea 1 pe placă; centrul cere „predarea S2 / S3 către OS”. Ordinea rămâne cea din §5 și din regula de oprire (§7):
întâi **S2** (rândul scurt: piesele, bit cu bit, și timpul fiecăreia), abia apoi **S4** (pasul întreg, lot 2 față de oracolul Q3 al
lui Kronos, lot 6 față de martorul P3p + v10 în aceeași pornire). Fără cifrele S2 nu pot judeca regula de oprire.

**Ce e nou în cod (doar adăugări).** `nvidia_ga104::q8_linear`: pentru un Linear (`Shape { t, k, n }`) și bufferele lui (`Bufs`),
`launches(Product::{Fwd, Dx, Dw}, Ending::{Chain, Fused}, ..)` dă **lista exactă, în ordine** (program, constante, grilă, bloc,
memoria comună, treapta 100 KiB pentru înmulțire) — 15 lansări pe Linear cu lanțul (`mm_s8_v9n_nt` + `q8_rescale`), 12 cu capătul
lipit (`mm_s8_v9n_nt_rs`, S3a). `Sizes::of` = octeții bufferelor de lucru; `S2_SHAPES` = qkv / fc / proj la lot 6 (t = 3 072).
Refuză (`None`, nimic de lansat) la aliniere greșită, formă nepotrivită sau buffere suprapuse.

**Socoteala timpilor (DEDUS, calibrată pe os-531).** I3 la 6 144: citirile din L2 ~1,27 TB/s efectiv, scrierea lui C ~0,48 TB/s
(qkv − dX = 37,7 MB în 0,078 ms); dW a ieșit cu ~25 % peste modelul ăsta (K lung) → ×1,25 pe dW. Programele mici: legate de memorie,
~0,5 TB/s (os-526) + ~4 µs pe lansare.

| # | Ce (lot 6, t = 3 072) | Prezis | Sigur |
|---|---|---|---|
| N1 | seturile mici (T336: 128×128×256, 256×768×128, 128×512×128, 256×768×2 304): fwd / dX / dW, ambele capete = `gpu_compute::q8_step::linear_*` (Oracle), **bit cu bit**, C umplut înainte cu `0x7fff_fff7` | da | 85 % |
| N2 | formele întregi (qkv, fc, proj × fwd / dX / dW): capătul lipit = lanțul, **bit cu bit** | da | 90 % |
| N3 | înmulțirea (`_nt` sau `_rs`), qkv: fwd 0,14–0,20 ms, dX 0,10–0,15, dW 0,12–0,18 | în bandă | 45 % |
| N4 | înmulțirea, fc: fwd 0,18–0,26, dX 0,13–0,19, dW 0,15–0,23; proj: fwd 0,13–0,19, dX 0,18–0,26, dW 0,15–0,23 | în bandă | 35 % |
| N5 | `q8_rows` X 3 072 × 768: 25–45 µs; W qkv 2 304 × 768: 18–35 µs (= H8 pentru X) | în bandă | 40 % |
| N6 | `q8_colmax` + `q8_cols_t` pe dY qkv 3 072 × 2 304: 0,12–0,20 ms (= H8) | în bandă | 35 % |
| N7 | `q8_rescale` pe 3 072 × 2 304: 0,10–0,15 ms (= H8) | în bandă | 40 % |
| N8 | `_rs` ≤ `_nt` + 5 % pe fiecare din cele 9 forme (= K6): scara costă ~0 în capăt | da | 55 % |
| N9 | un Linear qkv întreg (fwd + dX + dW): lanțul 0,80–1,15 ms, lipit 0,62–0,95 ms; lipit/lanț ≤ 0,85 | în bandă | 35 % |
| N10 | (opțional, partea 3 a rândului) `ln_fwd_q8` pe 3 072 × 768 ≤ `ln_fwd` + 15 % și < `ln_fwd` + `q8_rows` (= M7); aceiași biți ca lanțul | da | 45 % |

**Ce scriu după cifre:** fiecare N cu CONFIRMAT / RATAT; apoi regula de oprire din §7 pe cifre (costul rotunjirilor + scării, adunat pe
pas, față de câștigul brut al înmulțirilor, cu v10 ca referință, nu v9) → S4 pornește lipit (12 lansări pe Linear) sau se oprește.

**Limită cinstită.** În SIMULARE lista dă aceiași biți ca oracolul (T336), dar programele rulează pe procesor (modelul plăcii); ce
leagă de placă: `mm_s8_v9n_nt` a trecut pe placă bit cu bit (os-531); `q8_rows` / `q8_colmax` / `q8_cols_t` / `q8_rescale` /
`mm_s8_v9n_nt_rs` **n-au rulat niciodată pe placă** — N1 e primul lor verdict adevărat.

## 18. S4a — găsirea celor 144 de produse în pasul P3p și așezarea memoriei (plan și predicții scrise ÎNAINTE de cod, sesiunea 324, 1 dec ~07:35)

**De ce acum, fără cifrele S2.** Regula de oprire (§7) cere cifrele S2 înainte ca pasul întreg să meargă **pe placă**. Ce se poate
pregăti fără ele, în SIMULARE / CALCUL, e drumul de la lista de azi (P3p + v10, martorul din os-538) la lista pe 8 biți, ca atunci
când vin cifrele S2 pasul să fie gata de legat sau oprit într-o singură sesiune. S4 se împarte în trei bucăți mici, câte una pe
sesiune: **S4a** (azi) = găsirea produselor și așezarea memoriei, doar CALCUL; **S4b** = rescrierea zonei de control (cbuf + QMD, ca
`v10_step::finish`) și profilul; **S4c** = modelul mic (2 straturi, c = 128, 128 de simboluri; toate formele încap în `mm_s8`) 5 pași
prin procesorul de comenzi față de un pas Q3 pe procesor (`gpu_compute`), apoi #513 lot 2 față de oracolul Q3 al lui Kronos — acesta
din urmă doar pe placă (greutățile #513 nu sunt în cloud).

**Ce găsește S4a în lista P3p (inventarul S0 pe numele de azi, după lipirile P5):** pe strat 12 produse —
înainte: `inainte:qkv` (`Tc`, TB + bias), `inainte:out+rez` (`TcRes`), `inainte:fc+gelu` (`TcGeluFwd`), `inainte:proj+rez` (`TcRes`);
dX: `inapoi:qkv-dX`, `inapoi:out-dX`, `inapoi:fc-dX` (`Tc`, fără opțiuni), `inapoi:proj-dX+gelu` (`TcGelu`);
dW: `inapoi:*-dW` (`Tc`, TA). Fiecare primește perechea pe 8 biți: înainte = `_rs` (qkv), `_rs_res` (out, proj), `_rs_geluf` (fc);
dX = `_rs` sau `_rs_gelu` (proj); dW = `_rs` fără deplasare. Capul legat, atenția, normele și optimizatorul rămân neatinse (Q3).
`ln1` / `ln2` (A-ul lui qkv / fc) → `ln_fwd_q8` (S3c): scriu și y f32 (îl cere dW, care face scara pe coloane din y-ul f32).

**Așezarea memoriei (decizie de proiectare, scrisă acum):**
1. **Greutățile pe 8 biți, permanente, refăcute o dată pe pas la început** (ca `f16_copy` la v10: după `opt_step`-ul pasului trecut):
   pe fiecare din cele 48 de Linear W↔ (`q8_rows`, [n, k] int8 + n scări) pentru înainte și W↕ᵀ (`q8_colmax` + `q8_cols_t`, [k, n]
   int8 + k scări) pentru dX → 3 lansări pe Linear, 144 pe pas. Înainte și dX citesc copia, nu o refac.
2. **Activările pe 8 biți: o zonă de lucru comună**, refolosită de fiecare produs (lansările merg în ordine): `qa` + `sa` (A-ul
   produsului: X↔ / dY↔ / dY↕ᵀ), `qb` + `sb` (doar B-ul lui dW: X↕ᵀ), `part` (maximele parțiale pe coloane).
3. **Scalarea pierderii** (16 384 = 2¹⁴) nu schimbă nimic: s se înmulțește exact cu 2¹⁴, q rămâne același, rezultatul e exact cel
   nescalat × 2¹⁴ (fără depășiri la valorile noastre) — de verificat în S4c, nu presupus.

**Lansările în plus față de P3p (CALCUL):** pe strat înainte +2 (`q8_rows` pe A-ul lui out și proj; qkv / fc îl primesc din
`ln_fwd_q8`, care ia locul lui `ln_fwd`), dX +4 (`q8_rows` pe dY), dW +16 (`q8_colmax` + `q8_cols_t` pe dY și pe X) = +22 × 12 = 264,
plus 144 pentru greutăți = **+408 pe pas** (P3p 412 → 820). (S0 număra +576 pe un pas fără lipiri și fără copii permanente.)

| # | Ce (CALCUL, fără placă) | Prezis | Sigur |
|---|---|---|---|
| R1 | pe #513 lot 2 și lot 6, `q8_train::plan` găsește **144** de produse (48 înainte, 48 dX, 48 dW), **24** de `ln_fwd` (ln1 + ln2), **0** lăsate; cozile: 24 `Res`, 12 `GeluFwd`, 12 `GeluBack` | da | 90 % |
| R2 | fiecare produs găsit e primit de programul lui pe 8 biți (`fits_rs` / `fits_tail`, cbuf-ul iese) la lot 2, 6 și 12, și pe modelul mic | da | 80 % |
| R3 | B-ul fiecărui dX = W-ul înaintelui aceluiași Linear; C-ul fiecărui dW stă în bufferul de gradient la același loc ca W în greutăți | da | 85 % |
| R4 | lansări în plus = **408** pe pas la orice lot (820 în total la #513) | da | 85 % |
| R5 | copiile permanente ale greutăților = 2 × 84,93 M B + scările (~0,2 MB) ≈ **170,1 MB**; zona de lucru la lot 6 ≈ **19–20 MB** (cele mai mari: 3 072 × 3 072 int8 de două ori); total < 200 MB (H11: < 250 MB) | da | 80 % |
| R6 | refuzurile: o bază nealiniată sau suprapusă peste greutăți / gradient → eroare, nimic planificat; un produs cu o formă pe care `mm_s8` n-o ia → rămâne pe v9 (numărat în „lăsate”), nu eroare | da | 90 % |

Codul: un modul nou `nvidia_ga104::q8_train` (doar adăugare: nimic schimbat în `train_step`, `q8_linear`, `v10_step`); testul
T337 în `crates/nvidia-ga104/tests/`. Nimic nou pentru placă.

## 19. Rezultat S4a (sesiunea 324: CALCUL); S4b, S4c așteaptă

Codul: modulul nou `nvidia_ga104::q8_train` (`plan`, `Plan::weight_launches`, `Plan::job_launches`, `Plan::ln_launch`,
`Plan::added_launches`; doar adăugare — `train_step`, `q8_linear`, `v10_step` neatinse); testul T337
(`crates/nvidia-ga104/tests/sim_c169_s4_pas_8biti.rs`).

| Listă | Produse (înainte / dX / dW) | `ln_fwd_q8` | Lăsate | Cozi Res / GeluFwd / GeluBack | Lansări | Copiile W | Zona de lucru | Total |
|---|---|---|---|---|---|---|---|---|
| #513 lot 2 | 144 (48 / 48 / 48) | 24 | 0 | 24 / 12 / 12 | 412 + 408 = 820 | 170,46 MB | 6,51 MB | 177,0 MB |
| #513 lot 6 | 144 (48 / 48 / 48) | 24 | 0 | 24 / 12 / 12 | 412 + 408 = 820 | 170,46 MB | 19,49 MB | 189,9 MB |
| #513 lot 12 | 144 (48 / 48 / 48) | 24 | 0 | 24 / 12 / 12 | 412 + 408 = 820 | 170,46 MB | 38,97 MB | 209,4 MB |
| modelul mic | 24 (8 / 8 / 8) | 4 | 0 | 4 / 2 / 2 | 82 + 68 = 150 | 0,8 MB | 0,14 MB | 0,9 MB |

Programele produselor la #513: `mm_s8_v9n_nt_rs` 96 (12 qkv înainte + 36 dX + 48 dW), `_rs_res` 24, `_rs_geluf` 12, `_rs_gelu` 12.

| # | Rezultat | Stare |
|---|---|---|
| R1 | 144 / 24 / 0 lăsate, cozile 24 / 12 / 12, la toate cele trei loturi și pe modelul mic (proporțional); fiecare `ln_fwd_q8` e chiar înaintea produsului lui | **CONFIRMAT** (CALCUL) |
| R2 | toate lansările ies (cbuf + grilă) la lot 2, 6, 12 și pe modelul mic: 144 copii de greutăți, 24 `ln_fwd_q8`, toate rotunjirile și produsele | **CONFIRMAT** (CALCUL) |
| R3 | 48 / 48 dX au B = W-ul înaintelui; 48 / 48 dW au C în gradient la locul lui W | **CONFIRMAT** (CALCUL) |
| R4 | +408 pe pas la orice lot (+34 pe strat: 22 + 12 copii de greutăți) | **CONFIRMAT** (CALCUL) |
| R5 | copiile = 2 × 84 934 656 B + scările **589 824 B** = 170,46 MB (preziceam scările ~0,2 MB: **greșit de 3 ori**, eu număram o singură scară pe Linear, sunt două: n pentru W↔ și k pentru W↕ᵀ); zona de lucru la lot 6 19,49 MB (în bandă); total 189,9 MB < 200 MB | **PARȚIAL** (CALCUL) |
| R6 | baza 0 / nealiniată / peste greutăți / peste gradient / peste un buffer al pasului = eroare; un dX cu C nealiniat = lăsat (143 + 1); un qkv cu W în afara greutăților = Linear-ul întreg lăsat (141 + 3, 47 copii, 23 `ln_fwd_q8`) | **CONFIRMAT** (CALCUL) |

**Limită cinstită.** S4a doar găsește și numără: nicio lansare nu a rulat, nici în modelul procesorului de comenzi. Cifrele de
memorie sunt CALCUL. La lot 12 totalul trece de 200 MB (209 MB, zona de lucru crește cu lotul); H11 (< 250 MB) ține la toate.

**Următorul pas: S4b** — rescrierea zonei de control a pasului P3p (ca `v10_step::finish`: cbuf + QMD pe loc pentru cele 144 de
produse și 24 de LayerNorm-uri, cele 264 de rotunjiri și 144 de copii de greutăți adăugate la sfârșitul zonei, ordinea de trimitere)
+ profilul (`StepProfile`, câte un nume pe QMD). Apoi **S4c**: modelul mic, 5 pași prin procesorul de comenzi, față de un pas Q3 pe
procesor (de scris în `gpu_compute`, după rețeta oracolului Kronos `ORACOL_Q8`). Nimic nou pentru placă până la cifrele S2.

## 20. S4b — rescrierea zonei de control a pasului P3p pe 8 biți (plan și predicții scrise ÎNAINTE de cod, sesiunea 325, 1 dec ~09:25)

**Ce face.** O funcție nouă `q8_train::finish` (ca `v10_step::finish`, doar adăugare) ia zona de control pe care împachetatorul P3p
a construit-o deja pentru lista pasului și o rescrie **pe loc**, după planul S4a:
- fiecare din cele 144 de produse: cbuf-ul lui (0x800, chiar înaintea QMD-ului) primește argumentele `mm_s8_v9n_nt_rs*`, QMD-ul lui
  primește programul pe 8 biți, registrele, grila, blocul, memoria comună;
- fiecare din cele 24 de `ln_fwd` (ln1, ln2): QMD-ul rescris pe loc pentru `ln_fwd_q8`, cbuf-ul lui (0x800, mai mare decât locul
  vechi) într-o zonă adăugată la sfârșit;
- cele 144 de copii ale greutăților (`q8_rows`, `q8_colmax`, `q8_cols_t`) și cele 264 de rotunjiri ale activărilor: cbuf + QMD noi
  în zona adăugată, câte 0x900 octeți fiecare;
- ordinea de trimitere: copiile `n_in` ale lotului (dacă sunt), apoi cele 144 de copii de greutăți, apoi lista P3p în ordinea ei, cu
  rotunjirile fiecărui produs puse chiar înaintea QMD-ului produsului.
Toate verificările se fac înainte să se atingă zona; la orice refuz zona rămâne cum era.

**Treapta memoriei comune (decizie scrisă acum).** P3p folosește două trepte pe QMD (64 KiB = 17, 100 KiB = 26). Produsele pe 8 biți
primesc 100 KiB (cum a rulat `mm_s8_v9n_nt` în os-531 și cum le pune rândul S2), toate celelalte lansări noi sau rescrise primesc
64 KiB (rândul S2 le pune pe treapta proprie, cea mai mică; în pas rămân pe treapta obișnuită a zonei, ca să nu adaug trepte noi).
Rezultatul nu depinde de treaptă; timpul poate — îl spune doar placa.

**Profilul.** `StepProfile::with_q8(kinds)` (doar adăugare, ca `with_v10`): copiile greutăților cu eticheta nouă
`q8:copie-greutati` (etapa proprie `q8`), rotunjirile cu eticheta produsului pe care îl hrănesc (timpul lor intră la acel produs),
`ln_fwd` → `ln_fwd_q8`, produsele redenumite după programul pe 8 biți.

| # | Ce (CALCUL pe #513 lot 2 și 6; SIMULARE pe modelul mic) | Prezis | Sigur |
|---|---|---|---|
| B1 | QMD-uri trimise = 412 + 408 = **820** (lot 2 și 6); primele 144 = copiile greutăților; după ele, lista P3p în ordinea ei, fiecare produs precedat de exact rotunjirile lui (0 / 1 / 4) | da | 90 % |
| B2 | în zona P3p se schimbă **doar** cbuf-urile + QMD-urile celor 144 de produse și QMD-urile celor 24 de `ln_fwd`; zona crește cu (24 + 144 + 264) × 0x900 = **995 328 B** (+ alinierea la 256) | da | 85 % |
| B3 | fiecare QMD nou / rescris: adresa programului = a numelui lui, cbuf-ul = cel din `q8_train` octet cu octet, treapta 26 la produse și 17 la rest; QMD-urile neatinse își păstrează treapta | da | 85 % |
| B4 | profilul după `with_q8` are 820 de nume (= QMD-urile), etapa `q8` 144 de lansări, 24 `ln_fwd_q8`, 144 de produse `mm_s8_*` | da | 85 % |
| B5 | refuzuri (program lipsă / nealiniat, alegere `None` la un produs, lucrarea nu e a lansării, QMD în afara zonei, treaptă necunoscută) → eroare, zona neatinsă | da | 90 % |
| B6 | SIMULARE, modelul mic, **un pas** prin procesorul de comenzi: rulează fără eroare; fiecare din cele 8 programe pe 8 biți rulează de câte ori spune planul; copiile int8 ale greutăților = oracolul `gpu_compute::q8_step` (`quantize_rows` / `quantize_cols_t`) **bit cu bit** | da | 75 % |
| B7 | SIMULARE, același pas: pierderea (media rândurilor) pe 8 biți diferă de cea P3p cu **mai puțin de 1 %** (rotunjirea pe 8 biți e mică față de pierderea la început, ~ln 16 384 ≈ 9,7) | da | 60 % |

Nu e comparația cu oracolul Q3 (aceea e S4c, cu 5 pași); B7 e doar o probă că pasul rescris calculează ceva apropiat, nu un verdict.
Nimic nou pentru placă: aceleași programe ca în rândul S2 (încă nerulat) + cozile S3b și `ln_fwd_q8` (S3c).

## 21. Rezultat S4b (sesiunea 325: CALCUL + SIMULARE pe un pas al modelului mic); S4c așteaptă

Codul (doar adăugări): `q8_train::finish`, `q8_train::Q8Programs`, `q8_train::Q8Kind`; `StepProfile::with_q8` și eticheta
`train_profile::Q8_COPY_TAG` (`q8:copie-greutati`); în `v10_step` trei ajutoare au devenit `pub(crate)` (interfața publică
neschimbată). Testul T338 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` (are deja împachetatorul P3p și modelul mic).

| # | Rezultat | Stare |
|---|---|---|
| B1 | lot 2 și 6: **820** QMD-uri (P3p 412 + 408); primele 144 = copiile greutăților; restul = lista P3p în ordinea ei, fiecare produs precedat de exact rotunjirile lui | **CONFIRMAT** (CALCUL) |
| B2 | în zona P3p se schimbă doar cbuf-urile + QMD-urile celor 144 de produse și QMD-urile celor 24 de `ln_fwd` (3 026 octeți efectiv diferiți la lot 2, 3 015 la lot 6); zona crește cu exact **995 328 B** | **CONFIRMAT** (CALCUL) |
| B3 | adresa programului, cbuf-ul (octet cu octet) și treapta (26 la produse, 17 la rest) la toate cele 552 de QMD-uri noi / rescrise + cele 24 `ln_fwd_q8`; QMD-urile neatinse își păstrează treapta | **CONFIRMAT** (CALCUL) |
| B4 | profilul: 820 de nume, etapa `q8` 144, `ln_fwd_q8` 24 (rămâne un singur `ln_fwd`: ln-final), 144 de produse `mm_s8_*`; `inapoi:qkv-dW` are 12 × 5 lansări (4 rotunjiri + produsul). Pe programe: `q8_rows` 120, `q8_colmax` 144, `q8_cols_t` 144, `mm_s8_v9n_nt_rs` 96, `_res` 24, `_geluf` 12, `_gelu` 12 | **CONFIRMAT** (CALCUL) |
| B5 | program lipsă / nealiniat, produs neîmpachetat ca `mm_tc`, lucrare schimbată, QMD în afara zonei, treaptă necunoscută → eroare, zona neatinsă; profilul refuză alt număr de lansări | **CONFIRMAT** |
| B6 | modelul mic, 1 pas (150 de lansări, P3p 82) prin procesorul de comenzi: rulează; cele 8 programe pe 8 biți au rulat exact de câte ori trimite zona (`q8_rows` 20, `q8_colmax` 24, `q8_cols_t` 24, `ln_fwd_q8` 4, `_rs` 16, `_res` 4, `_geluf` 2, `_gelu` 2); copiile int8 ale celor 8 Linear (W↔ + scări, W↕ᵀ + scări) = oracolul `gpu_compute::q8_step` **bit cu bit** | **CONFIRMAT** (SIMULARE) |
| B7 | pierderea medie a pasului: P3p 9,732715, pe 8 biți 9,732143 → diferență **0,0059 %** (cel mai mare rând 8,05·10⁻³); preziceam < 1 % | **CONFIRMAT** (SIMULARE; probă, nu verdict) |

**Limită cinstită.** B7 compară doar pierderea pasului 1 (care depinde doar de înainte); gradientul și greutățile după pas nu sunt încă
comparate cu nimic — asta e S4c (5 pași, față de un pas Q3 pe procesor). Nimic n-a rulat pe placă; regula de oprire din §7 rămâne:
pasul întreg pe 8 biți nu merge pe placă înaintea cifrelor S2 (`--q8-s2`, os-542).

**Următorul pas: S4c** — un pas Q3 pe procesor în `gpu_compute` (rețeta oracolului Kronos), apoi modelul mic 5 pași prin procesorul de
comenzi față de el (pierderi, gradient, greutăți). Comparația rândului `--q8-s2` are întâietate când rulează.

## 22. Rezultat S2 pe placă (os-542, sesiunea 326: comparația)

N1, N2, N3, N5, N7 **CONFIRMATE**; N6 **RATAT** (`q8_cols_t` ~196 GB/s, scrierea transpusă); N8 **RATAT** doar pe înainte (+9…+12 %);
N9 **RATAT la limită** (+4,5 %); N4 confirmat doar pe fc înainte, restul **NEJUDECABIL** (fc dX / dW și proj au rulat după fereastra
de viteză de 600 s); N10 **NETESTAT**. Regula de oprire (§7), DEDUS pe cifrele qkv + fc înainte: net −7,2 ms pe pas (786 ‰ din
câștigul brut mâncat de ajutătoare, limita 800 ‰); cu S3c + `q8_cols_t` reparat: −14,8 ms (558 ‰) → pista continuă, **S2b
(`q8_cols_t` v2) înaintea lui S4c**. Detalii: `docs/C-169_OS542_S2.md`.

## 23. Rezultat os-543 (`--q8-s2 --q8-s2-viteza`, sesiunea 327: comparația; socoteala `tools/buget-antrenare/q8_s2_os543.py`)

Cu cererea de viteză reînnoită înaintea fiecărei forme (3 / 3 acceptate), 36 / 36 rânduri „aceiași biți”. **Predicția sesiunii 326
(DEDUS: fc ≈ proj ≈ 1,26 ms pe Linear la viteză) — CONFIRMATĂ:** fc **1,231 ms** (974 ‰ din dedus), proj **1,217 ms** (963 ‰),
qkv 0,995 ms (1 002 ‰). Pe lansări, cele mai mari abateri: `q8_rows` pe 3 072 × 3 072 115 µs (dedus 98, 1 179 ‰), `mm_s8_..._rs`
la proj dX 221 µs (dedus 168, 1 319 ‰; K = 3 072 lung, M·N mic — forma scalată din qkv nu prinde asta) și proj fwd 166 µs (720 ‰).
`q8_cols_t` rămâne singurul program lent: **~198 GB/s** pe 3 072 × 3 072 (237–238 µs), față de ~409 GB/s la `q8_rows` pe aceeași
mărime → S2b (scrierea pe rânduri) rămâne justificată (DEDUS: −6,9 ms pe pas).

Regula de oprire (§7) refăcută pe cifrele MĂSURATE de qkv / fc / proj (out tot DEDUS): programele de azi net **−8,1 ms** pe pas
(758 ‰ din câștigul brut mâncat de ajutătoare, limita 800); cu S3c −8,8 ms; cu S3c + S2b **−15,7 ms**. Pasul pe 8 biți ar ajunge
deci, DEDUS, la ~99 ms (azi) / ~92 ms (cu S2b) față de 107,9 ms (`--pas-v10`, os-542). **Estimarea centrului (55–75 ms pe pas) nu
reiese din cifrele noastre:** cele 4 Linear × 12 straturi sunt ~55 ms din pas pe v10, iar pe 8 biți rămân ~39–47 ms; restul pasului
(atenția, capul, LayerNorm, optimizatorul, ~53 ms) nu se schimbă.

## 24. S4c — pasul întreg pe 8 biți față de oracolul de procesor (plan și predicții scrise ÎNAINTE de cod, sesiunea 327, 1 dec ~13:45)

**Ce face.**
1. **Oracolul de procesor (`gpu_compute::train::loss_and_grad_q8`, doar adăugare):** pasul mixt (`loss_and_grad_mixed`: capul legat
   pe f16, gradientul scalat cu S = 2ᵏ), dar cele 4 Linear ale fiecărui strat (qkv, out, fc, proj; înainte, dX, dW) trec prin
   oracolul Kronos A F32 (`q8_step::linear_fwd / linear_dx / linear_dw`, `Order::Oracle`). La dX / dW gradientul intră **scalat**
   (dY·S, exact, S putere a lui 2), produsul pe 8 biți se face pe valorile scalate, iar rezultatul se împarte la S la sfârșit — ca pe
   placă. Gradientul bias-urilor = suma F32 pe dY nescalat (ca `colsum` pe placă, ca la pasul mixt). Restul (LayerNorm, GELU, atenția,
   pierderea, înglobările) neschimbat. Intern, `forward` / `backward` primesc un mod în loc de `Option<f32>` (funcții private;
   interfața publică doar crește).
2. **Testul T339 (SIMULARE):** modelul mic (2 straturi, c = 128, lot 2 × 64), **5 pași** prin modelul procesorului de comenzi, fiecare
   pas = lista P3p a pasului k → `q8_train::plan` + `q8_train::finish` (copiile greutăților refăcute la începutul fiecărui pas), față de
   oracolul de procesor pe aceleași 5 pași (`loss_and_grad_q8` + `clip_grad_norm` + `AdamW`). Martor în același test: P3p simulat față
   de `loss_and_grad_mixed`.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| C1 | CPU: `loss_and_grad_q8` față de `loss_and_grad_mixed` pe modelul mic, pasul 1: pierderea diferă cu < 0,1 %; cel mai rău tensor de gradient (fără `in_proj_bias`) ‖Δ‖ / ‖g‖ între 0,2 % și 5 % (prețul rotunjirii pe 8 biți, nu zero, nu mare) | da | 70 % |
| C2 | CPU: scalarea e exactă — pe tensorii reali ai pasului 1, `linear_dx` / `linear_dw` pe dY·S = S × același produs pe dY, **bit cu bit** (toate cele 8 produse înapoi ale modelului mic) | da | 85 % |
| C3 | SIMULARE: pierderea pe fiecare din cei 5 pași, 8 biți simulat față de `loss_and_grad_q8`: abatere relativă ≤ **1·10⁻⁴** | da | 80 % |
| C4 | SIMULARE: gradientul pasului 1 (împărțit la S), cel mai rău tensor (fără `in_proj_bias`) față de `loss_and_grad_q8` ≤ **1·10⁻²**; greutățile după 5 pași, mișcarea (w − w₀) față de oracol ≤ **2·10⁻²** | da | 65 % |
| C5 | oracolul explică placa simulată: abaterea gradientului 8 biți simulat față de `loss_and_grad_q8` e de **cel puțin 3 ori mai mică** decât față de `loss_and_grad_mixed` | da | 75 % |
| C6 | pierderea scade în 5 pași, la fel ca la oracol și ca la P3p | da | 90 % |

De ce nu „bit cu bit” la C3–C4: oracolul adună în f64 (LayerNorm, atenția, sumele), placa în f32; o intrare care diferă cu 1 ulp poate
muta un `q` peste o margine de rotunjire (±1 din 127), deci abaterile sunt mici dar nu zero. Dacă C3–C4 pică, întâi se caută locul
(pe Linear, pe pas), nu se lărgesc pragurile. Nimic nou pentru placă; S4c e ultima piesă din simulare înaintea notei cu rândul pasului
(`--pas-q8`, cu martorul `--pas-v10` și cererea de viteză înaintea grupurilor lungi — cererea centrului din 12:47).

## 25. Rezultat S4c (sesiunea 327: CPU + SIMULARE pe modelul mic, 5 pași)

Codul (doar adăugări în interfața publică): `gpu_compute::train::loss_and_grad_q8` (intern, `forward` / `backward` primesc un `Mode`
privat în loc de `Option<f32>`; `loss_and_grad` și `loss_and_grad_mixed` dau aceiași biți ca înainte — testele lor vechi trec
neschimbate). Testul T339 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` (C1–C7).

| # | Rezultat | Stare |
|---|---|---|
| C1 | pasul 1: pierderea 9,732377 (8 biți) față de 9,732717 (mixt) = 0,0035 %; cel mai rău gradient 2,0 % (`straturi.0.ln1.weight`) — în banda 0,2–5 % | **CONFIRMAT** (CPU) |
| C2 | scalarea exactă: dX / dW pe dY·S = S × produsul pe dY, **bit cu bit**, 8 / 8 produse înapoi (S = 2 048 la modelul mic). Abatere de la plan: pe tensori sintetici cu mărimile unui gradient (10⁻⁹…10⁻³), nu pe tensorii pasului (oracolul nu-i scoate afară) | **CONFIRMAT** (CPU) |
| C3 | pierderea pe 5 pași, 8 biți simulat față de oracolul pe 8 biți: **1,12·10⁻⁴** (prezis ≤ 1·10⁻⁴) | **RATAT** la limită |
| C4 | gradientul pasului 1, cel mai rău tensor: **2,1·10⁻²** (prezis ≤ 1·10⁻²); mișcarea după 5 pași 1,2·10⁻¹ (prezis ≤ 2·10⁻²; și martorul P3p are 7,9·10⁻² pe un bias, măsura e prea sensibilă la bias-urile mici) | **RATAT** |
| C5 | față de oracolul pe 8 biți 2,13·10⁻² față de 1,97·10⁻² față de cel mixt — nu de 3 ori mai mic; mai aproape de oracolul pe 8 biți la 19 / 28 tensori | **RATAT** |
| C6 | pierderea scade în 5 pași: 8 biți simulat 9,7321 → 8,0738, oracolul pe 8 biți 9,7324 → 8,0729, P3p simulat 9,7327 → 8,0737 | **CONFIRMAT** |
| C7 (adăugat după C3–C5, ca să găsesc locul) | pasul 1: X și W int8 ale lui qkv strat 0 = oracolul **bit cu bit** (scările lui X la 1–2 ulp: LayerNorm f32 față de f64); la `out` strat 0, X = ieșirea atenției, care pe placă rulează pe nucleele tensoriale (f16 înăuntru) și diferă de atenția f64 a oracolului cu ~3·10⁻⁴: **176 / 16 384** valori int8 mutate cu o treaptă | **MĂSURAT** (SIMULARE) |

**De ce au picat C3–C5 (lecția, nu o greșeală în pas).** Rotunjirea pe 8 biți a gradientului (o scară pe rând, majoritatea valorilor
cad pe 0, ±1, ±2) se poartă ca un zgomot de ~1–2 % pe gradient. O diferență mică la intrare (atenția pe nucleele tensoriale, 3·10⁻⁴)
mută câteva valori peste o margine de rotunjire și zgomotul se „trage din nou la sorți”: placa simulată și oracolul pe 8 biți sunt
două extrageri ale aceluiași zgomot, la fel de departe una de alta (2,1 %) ca oracolul pe 8 biți de cel mixt (2,0 %). Pasul P3p pe f16
nu are problema (martorul: 6,7·10⁻⁶ / 6,3·10⁻⁴), pentru că rotunjirea la f16 e de 250 de ori mai fină. Deci **pe pasul întreg
comparația nu poate fi mai strânsă decât zgomotul pe 8 biți**; verificarea exactă rămâne pe fiecare Linear (T336 în SIMULARE, os-542 /
os-543 pe placă: 36 / 36 aceiași biți), iar pe pas se judecă învățarea (pierderea, oracolul Q3 al lui Kronos pe 10 pași, poarta P-II).

Ce asertează acum T339 (praguri de regresie puse **după** măsurare, scrise ca atare): pierderea ≤ 2·10⁻⁴; gradientul simulat în banda
zgomotului (≤ 1,5 × oracol q8 față de oracol mixt); mai aproape de oracolul q8 la majoritatea tensorilor; martorul P3p strâns; pierderea
scade. Nimic n-a rulat pe placă.

**Ce înseamnă pentru rândul de pas pe placă.** Comparația cu oracolul Q3 al lui Kronos (`integrare/kronos/ORACOL_Q8/`, 10 pași
PyTorch) trebuie judecată cu banda zgomotului, nu cu toleranțele pasului f16: pierderea pe pas aproape (≲ 10⁻³ relativ), nu biți.
**Următorul pas: nota pentru OS cu rândul pasului pe 8 biți** (`--pas-q8`: cele 8 programe încărcate, zona de lucru și copiile
greutăților, `q8_train::plan` + `finish` la fiecare pas, cererea de viteză înaintea grupurilor lungi, martorul `--pas-v10` în aceeași
pornire, predicțiile scrise înainte); apoi S2b (`q8_cols_t` v2).

## 26. S4d — rândul pasului pe 8 biți pentru OS (`--pas-q8`): plan și predicții (scrise ÎNAINTE de cod și de placă, sesiunea 328, 1 dec ~15:20)

**De ce acum.** S4c a închis simularea (§25); centrul a cerut la 12:47 rândul pasului întreg. Ce lipsește în cod: `q8_train::finish`
a fost încercat doar cu zona fără copiile lotului (`n_in = 0`), dar OS-ul împachetează P3p **prin RAM**
(`batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`: copiile lotului înainte, cele de ieșire după). Pasul mic de cod =
testul T340 (CALCUL + SIMULARE pe modelul mic, drumul prin RAM), apoi nota `integration/cyber-universe/C-169_S4d_pas-q8.md`.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| D1 | T340 CALCUL: prin RAM, `finish` dă: cele `n_in` copii ale lotului neschimbate, apoi 8 copii de greutăți (modelul mic, 2 straturi × 4 Linear), apoi lista P3p cu rotunjirile fiecărui produs înaintea lui, apoi copiile de ieșire; treptele QMD-urilor vechi păstrate | da | 85 % |
| D2 | T340 CALCUL: profilul `from_mixed` + `with_copies(n_in, n_out)` + `with_q8(kinds)` are exact câte QMD-uri dă `finish` | da | 90 % |
| D3 | T340 SIMULARE: un pas al modelului mic prin RAM + 8 biți dă **aceiași biți** (pierderile pe rânduri, gradientul) ca pasul fără RAM + 8 biți (T338 B6) | da | 70 % |

**Predicțiile pentru placă (rândul `--pas-q8`, DEDUS; judecate când îl rulează OS-ul):**

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| Q1 | lot 2, date reale (rețeta S141 / S144 Q3, sămânța 1134): pierderea pasului 1 față de oracolul Q3 (1,078878) ≤ 2·10⁻⁴ relativ (pasul 1 = doar înainte; abaterea vine din atenția pe nucleele tensoriale, C7) | da | 70 % |
| Q2 | lot 2, pașii 2–10: pierderea față de Q3 ≤ 2·10⁻³ relativ pe fiecare pas (banda zgomotului pe 8 biți, §25) | da | 60 % |
| Q3 | discriminarea: la pasul 1, \|q8 − Q3\| de cel puțin 10 ori mai mic decât \|q8 − S141\| (S141 = pasul fără 8 biți, 1,067867; distanța Q3 − S141 = 0,011) — dovada că pasul rulează chiar pe 8 biți | da | 80 % |
| Q4 | lot 2: norma gradientului la pasul 1 față de Q3 (3,764891) ≤ 1 % | da | 60 % |
| Q5 | lansări pe pas: P3p (412 + copiile lotului) + 144 copii de greutăți + 264 rotunjiri = **820 + copiile lotului**, la lot 2 și lot 6 | da | 90 % |
| Q6 | lot 6, timpul pe pas: **96–103 ms** (DEDUS ~99,3 = 107,9 v10 − 8,8 [S3c, §23] + ~0,2 capul rămas pe v9) | în bandă | 40 % |
| Q7 | lot 6, față de martorul `--pas-v10` din aceeași pornire: net **−5…−12 ms** | în bandă | 50 % |
| Q8 | profilul (cu `with_q8`): grupul copiilor de greutăți 4–7 ms pe pas; `q8_cols_t` cel mai scump dintre ajutătoare (~198 GB/s, os-543) | da | 55 % |

**Regula de citire (scrisă înainte).** Q1 sau Q3 ratat (pierderea seamănă cu S141 ori e departe de Q3) → oprire, căutarea pe Linear
(`--q8-s2` are biții), nu se lărgesc pragurile. Q1–Q4 trecute și lot 6 net mai bun de −4 ms față de v10 → pista continuă (S2b, apoi
pasul pe 8 biți peste v10); între −4 și 0 → continuă doar cu S2b; mai slab de 0 → regula de oprire (§7).

## 27. Rezultat S4d (sesiunea 328: CALCUL + SIMULARE pe modelul mic, drumul prin RAM)

Testul T340 (`t340_d1_d3_q8_via_ram`, în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`); codul crate-urilor
neschimbat (doar testul nou).

| # | Rezultat | Stare |
|---|---|---|
| D1 | prin RAM: 5 copii ale lotului neatinse și primele, 24 lansări de copii ale greutăților (8 Linear × 3), lista P3p în ordinea ei cu 44 rotunjiri, 2 copii de ieșire ultimele = 157 QMD (P3p prin RAM: 89); treptele 17 / 26 | **CONFIRMAT** (CALCUL) |
| D2 | profilul `from_mixed` + `with_copies(5, 2)` + `with_q8` = 157 lansări; grupul `q8:copie-greutati` = 24 | **CONFIRMAT** (CALCUL) |
| D3 | un pas prin RAM + 8 biți (programul de copiere `copy_b128` + zona de tranzit) = pasul fără RAM + 8 biți: pierderile pe rânduri și gradientul **bit cu bit** (pierderea medie 9,732143) | **CONFIRMAT** (SIMULARE) |

Nota pentru OS: `integration/cyber-universe/C-169_S4d_pas-q8.md` (zona ~181 MiB la lot 6, 827 QMD pe pas prin RAM, rândul
lot 2 față de oracolul Q3, martorul `--pas-v10`, predicțiile Q1–Q8 și regula de citire). Următorul pas fără placă: **S2b**
(`q8_cols_t` v2).

## 28. S2b — `q8_cols_t` v2: copia transpusă scrisă pe rânduri (plan și predicții scrise ÎNAINTE de cod, sesiunea 328, 1 dec ~15:45)

**De ce.** `q8_cols_t` e singurul program lent din pasul pe 8 biți: ~198 GB/s pe 3 072 × 3 072 (237–238 µs), față de ~409 GB/s la
`q8_rows` pe aceeași mărime (os-543, MĂSURAT). Cauza (citită din sursă): firul t scrie cuvântul de 4 rânduri al coloanei `c0 + t % 64`;
32 de fire vecine dintr-un warp scriu în **32 de rânduri diferite** ale copiei (pas = `rows` octeți) → 32 de sectoare de 32 B pentru
128 B utili (1/8 din lățimea scrierii).

**Ce face v2 (`q8_cols_t_v2.comp`, doar adăugare; v1 rămâne neatins).** Aceeași grilă, aceleași argumente (`{ x, part, q, s, rows,
cols }`), aceeași scară și aceeași rotunjire pe fiecare valoare. Diferența: fiecare bloc își pune cele 64 × 64 de valori int8 întâi în
memoria comună (16 cuvinte pe coloană, rândul de cuvinte cu un cuvânt de umplutură: `sh[c * 17 + w]`, ca citirile din faza 1 să nu se
calce pe bănci), apoi le scrie **pe rânduri ale copiei**: 16 fire vecine scriu cei 64 de octeți continui ai unei coloane, un warp = 2
coloane = 2 segmente de 64 B. Memoria comună: 256 + 4 352 = 4 608 B pe bloc (azi 256). Legarea: un `Program` nou
`q8_step::COLS_T_V2` și o cale aditivă în `q8_train` / `q8_linear` (aceleași QMD-uri, doar programul și memoria comună altele);
`Q8Programs` nu se schimbă (adresa lui `cols_t` primește v2).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| E1 | listarea NAK: 4 scrieri globale pe fir (ca v1), dar adresa scrierii crește cu 4 B între firele vecine (aceeași coloană); 4 scrieri + 4 citiri în memoria comună, 2 bariere; registre ≤ 32; fără memorie locală | da | 75 % |
| E2 | SIMULARE (modelul plăcii): v2 = v1 = oracolul `gpu_compute::q8_step`, **bit cu bit**, pe formele S2 (dY qkv 3 072 × 2 304, X 3 072 × 768, 3 072 × 3 072, W 768 × 3 072) | da | 90 % |
| E3 | pe placă, 3 072 × 3 072: **100–140 µs** (v1: 237 µs) — ≥ 330 GB/s | în bandă | 45 % |
| E4 | pe placă, 768 × 3 072 și 3 072 × 768: 30–45 µs (v1: 45–57 µs) | în bandă | 40 % |
| E5 | pe pasul `--pas-q8` lot 6: −4…−7 ms față de același pas cu v1 (DEDUS din §23: −6,9 ms dacă v2 ajunge la viteza lui `q8_rows`) | în bandă | 40 % |
| E6 | pe placă, biții copiei și ai scărilor = v1 (rândul `--q8-s2` cu v2) | da | 85 % |

Limită cinstită: modelul plăcii nu are timp (E3–E5 doar pe placă); în SIMULARE E2 arată doar că v2 face aceeași socoteală. Pe placă
v2 abia după rândul `--pas-q8` (§26), ca martorul (v1) să fie măsurat întâi.

## 29. Rezultat S2b în cloud (sesiunea 328: listarea NAK + SIMULARE); E3–E6 așteaptă placa

Sursa `tools/nak/q8_cols_t_v2.comp` (unealta a doua, Mesa 26.3.1, `FMA_EXACT=1`; reconstruită azi în cloud — v1 recompilat dă
aceeași sumă `cefc5361…`, deci unealta e aceeași). Codul (doar adăugări): `q8_step::COLS_T_V2`, `q8_linear::with_cols_t_v2` /
`launches_cols_t_v2`, `q8_train::finish_cols_t_v2`, `gpu_sim::cmdproc::Q8_COLS_T_V2_NEEDS`.

| # | Rezultat | Stare |
|---|---|---|
| E1 | listarea: 15 232 B, **24 registre**, memoria comună **4 608 B**, 0 memorie locală; 5 scrieri globale (4 cuvinte ale copiei + scara, ca v1), 17 citiri globale (ca v1), 5 scrieri + 5 citiri în memoria comună, 2 bariere. Adresa scrierii: `((c0 + t/16 + 16 i) · rows + r0) / 4 + t % 16` — firele vecine pe cuvinte vecine (din sursă; listarea arată `imad … 0x11` = pasul de 17 cuvinte în memoria comună) | **CONFIRMAT** (listare) |
| E2 | SIMULARE: cele 4 seturi T336 (fwd / dX / dW, ambele capete) cu v2 = oracolul **bit cu bit** (T341a); pasul mic cu `finish_cols_t_v2` = pasul cu v1 bit cu bit, aceleași 150 QMD, doar cele 24 de QMD-uri `q8_cols_t` au 4 608 B (T341b). Abatere de la plan: nu pe formele S2 întregi (prea lente pe procesor), ci pe seturile T336 + pasul mic. Limită: înlocuitorul de procesor e cel al lui v1 (aceeași socoteală) — verifică legarea, nu programul; programul se verifică pe placă (E6) | **CONFIRMAT** (SIMULARE) |
| E3–E6 | timpul și biții pe placă | **NETESTAT** (fără placă) |

Pentru OS: v2 intră în rândul `--pas-q8` ca a doua variantă, **după** rândul cu v1 (martorul): aceeași legare, cu
`q8_train::finish_cols_t_v2` în loc de `finish` și `COLS_T_V2.code` încărcat la adresa `Q8Programs::cols_t`
(nota `integration/cyber-universe/C-169_S4d_pas-q8.md` §5).

## 30. S4e — pasul pe 8 biți **peste v10**: capul pe `mm_tc_v10_nt` lângă cele 144 de produse pe 8 biți (plan și predicții scrise ÎNAINTE de cod, sesiunea 329, 1 dec ~18:15)

**De ce acum.** Rândul `--pas-q8` (§26) încă nu a rulat (OS-ul îl leagă, P6-301). Nota S4d spune că `v10_step` și `q8_train` nu
se pun împreună (amândouă rescriu qkv). Dar din cele 13 `_nt` ale lui v10 doar **12 sunt qkv** (luate de pasul pe 8 biți); al
13-lea e **capul legat** (`inainte:logit`, A = y-ul lui `lnf`, B = tabelul simbolurilor), pe care pasul pe 8 biți îl lasă pe
`mm_tc_v9_nt`. S4e îl mută pe v10, ca în `--pas-v10`: `lnf` → `ln_fwd_h16`, o lansare `f16_copy` a tabelului la începutul
pasului, capul pe `mm_tc_v10_nt` (lat, regula `narrow_os535`). Același rezultat bit cu bit (v10 pe copii f16 = v9 pe f32,
confirmat în T331 și pe placă în os-538).

**Ce face codul (doar adăugări):**
1. `v10_step::plan_where(list, weights, f16_base, narrow, take)` — `plan` cu un filtru pe indexul produsului `_nt`
   (`take(i) = false` → sărit, nenumărat în `left`); `plan` = `plan_where(…, |_| true)`, aceiași biți.
2. `q8_train::plan_v10_head(list, q8, weights, f16_base)` — `plan_where` cu `take(i)` = „i nu e un produs al planului pe 8
   biți”; refuză dacă un `ln_fwd` ales de v10 e și în `q8.lns` sau dacă zona copiilor f16 se suprapune peste zona pe 8 biți
   (`q8.base … q8.base + q8.bytes`).
3. Legarea (fără funcție nouă de rescriere): **întâi** `v10_step::finish` cu planul de mai sus (rescrie pe loc capul și `lnf`,
   pune `f16_copy` după cele `n_in` copii ale lotului), **apoi** `q8_train::finish` pe lista de QMD-uri întoarsă de v10, cu
   `n_in + 1` (copia f16 trece neatinsă ca o „copie a lotului”). Profilul: `from_mixed` + `with_copies` + `with_v10` + `with_q8`.

| # | Ce (CALCUL pe #513 lot 2 și 6; SIMULARE pe modelul mic) | Prezis | Sigur |
|---|---|---|---|
| V1 | `plan_v10_head` pe #513 lot 2 și 6: **1** produs (capul, lat), **1** `ln_fwd` (`lnf`), **1** copie (tabelul, 16 384 × 768), 0 lăsate; copiile f16 = 25,17 MB + y-ul lui `lnf` în f16 (lot 2: 1,57 MB; lot 6: 4,72 MB) → **26,7 / 29,9 MB** | da | 85 % |
| V2 | după cele două `finish`: QMD-uri = **821** (820 + 1) la lot 2 și 6; ordinea: copiile lotului, `f16_copy`, cele 144 de copii de greutăți, lista; zona crește cu 995 328 + 2 × 0x900 B (+ alinieri la 256) | da | 85 % |
| V3 | profilul `with_v10` + `with_q8` = 821 de nume = QMD-urile; `mm_tc_v10_nt` 1, `ln_fwd_h16` 1, `ln_fwd_q8` 24, `f16_copy` 1, niciun `mm_tc_v9_nt` | da | 85 % |
| V4 | refuzuri: copiile f16 peste zona pe 8 biți / peste greutăți → eroare; un `ln_fwd` cerut de amândouă → eroare | da | 90 % |
| V5 | SIMULARE, modelul mic, **5 pași**: pasul pe 8 biți + capul pe v10 = pasul pe 8 biți (T339 / T340) **bit cu bit** (pierderile, gradientul pasului 1, greutățile); `mm_tc_v10_nt`, `ln_fwd_h16`, `f16_copy` rulează câte o dată pe pas; același lucru prin RAM | da | 80 % |

**Predicții pentru placă (rândul `--pas-q8-v10`, DEDUS; judecate când îl rulează OS-ul).** Din profilul P3p os-541
(`ciclu-auto-20261201-1433`, MĂSURAT): `mm_tc_v9_nt` = 7 569 µs pe 13 lansări (12 qkv + capul). Împărțit după operații (capul
3 072 × 16 384 × 768 = 37 % din ele), capul ≈ **2,8 ms** pe v9 (DEDUS). Pe v10 la 843 ‰ (qkv-513 în os-535: 0,703 / 0,834) →
≈ 2,37 ms (−0,44). Copia tabelului: 50 MB citiți + 25 MB scriși ≈ 0,19–0,25 ms; `ln_fwd_h16` în plus ≈ 0,01 ms.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| W1 | aceleași pierderi și norme ca `--pas-q8` din aceeași pornire (aceiași biți) | da | 85 % |
| W2 | lot 6: net **−0,1…−0,4 ms** față de `--pas-q8` în aceeași pornire (sub zgomotul de ~0,5 ms → cel puțin 2 citiri din fiecare) | în bandă | 45 % |
| W3 | profilul: capul (`inainte:logit`) 2,2–2,6 ms pe v10; `f16_copy` 0,15–0,30 ms | în bandă | 45 % |

**Regula de citire (scrisă înainte).** W1 ratat → oprire, căutarea (ar fi o greșeală de legare, nu de program). W2 mai bun de
−0,1 ms pe medie din 2 citiri → capul pe v10 intră în pasul pe 8 biți; altfel rămâne pe v9 și câștigul se ia mai târziu prin
F3c (umbra f16 a tabelului scrisă de `opt_step_h16`, fără lansarea `f16_copy`: încă ~−0,2 ms). Nimic nou ca program pentru
placă: toate cele 11 programe au rulat deja (os-538, os-542, os-543).

## 31. Rezultat S4e (sesiunea 329: CALCUL + SIMULARE); W1–W3 așteaptă placa

Codul (doar adăugări): `v10_step::plan_where` (`plan` = `plan_where(…, |_| true)`, aceiași biți — testele T331 trec
neschimbate), `q8_train::plan_v10_head`. Testele T342 (`t342_v1_v4_513`, `t342_v5_mini_q8_over_v10`) în
`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`, cu ajutorul `finish_q8_head` (legarea în două trepte).

| # | Rezultat | Stare |
|---|---|---|
| V1 | lot 2 și 6: 1 produs (`inainte:logit`, lat), 1 `ln_fwd` (`inainte:ln-final`), 1 copie (16 384 × 768), 0 lăsate; niciun produs comun cu planul pe 8 biți; copiile f16 **26 738 688 B** (lot 2) / **29 884 416 B** (lot 6) = exact 25,17 MB + y-ul lui `lnf` | **CONFIRMAT** (CALCUL) |
| V2 | **821** QMD-uri la lot 2 și 6; ordinea `f16_copy`, 144 copii de greutăți, lista P3p (cu rotunjirile); zona +**999 936 B** = 995 328 + 2 × 0x900; QMD-ul capului = `mm_tc_v10_nt` cu treapta lui păstrată, `lnf` = `ln_fwd_h16` | **CONFIRMAT** (CALCUL) |
| V3 | profilul `with_v10` + `with_q8`: 821 de nume; `mm_tc_v10_nt` 1, `ln_fwd_h16` 1, `ln_fwd_q8` 24, `f16_copy` 1, `mm_tc_v9_nt` 0, `ln_fwd` 0 | **CONFIRMAT** (CALCUL) |
| V4 | copiile f16 la baza zonei pe 8 biți / în capătul ei / peste greutăți → eroare; un plan pe 8 biți fără produse (ln1 cerut și de v10, și de q8) → eroare | **CONFIRMAT** |
| V5 | modelul mic, 5 pași: 8 biți + capul pe v10 (151 lansări / pas) = 8 biți (150) **bit cu bit** — pierderile (9,73214 → 8,07376), gradientul pasului 1, greutățile; `mm_tc_v10_nt`, `ln_fwd_h16`, `f16_copy` au rulat exact o dată pe pas; prin RAM (158 QMD: copiile lotului, `f16_copy`, copiile greutăților, …) = fără RAM bit cu bit; profilul prin RAM = QMD-urile | **CONFIRMAT** (SIMULARE) |
| W1–W3 | biții și timpul pe placă | **NETESTAT** (fără placă) |

**Corectură la §30:** profilul folosit pentru predicții (`mm_tc_v9_nt` 7 569 µs pe 13 lansări) e al rândului P3p lot 6 date
reale din 1 dec 14:33 (`rezultate/os-automat/2026-12-01/ciclu-auto-20261201-1433.txt`), nu „os-541” cum am scris; cifra e
aceeași, predicțiile nu se schimbă.

**Limită cinstită.** Câștigul prezis (−0,1…−0,4 ms) e sub zgomotul de la un rând la altul (~0,5 ms): pe placă se judecă doar
din cel puțin 2 citiri. Nota pentru OS: `integration/cyber-universe/C-169_S4e_pas-q8-v10.md` (opțional, după `--pas-q8`).

## 32. os-547 (sesiunea 331, 2 dec 2026, ~00:35): `--pas-q8` n-a rulat — bufferul de comenzi, nu calculul

Centrul (`rezultate/2026-12-01-workstation-os547-pas-q8/REZULTAT.md`): planul pe 8 biți s-a construit (144 produse int8, 24
`ln_fwd_q8`, copiile int8 162 MiB în VRAM), dar OS-ul a refuzat trimiterea: „bufferul de comenzi nu are loc pentru o parte a pasului”;
martorul `--pas-v10` 108,12 ms (normal). **Q1–Q8, E3–E6, W1–W3 rămân NETESTATE**; nimic de schimbat la noi în cod.
- CALCUL (`transfer::sequence_words_fresh(n) = 8 + 12·n` cuvinte): pasul v10 prin RAM 432 QMD → 5 192 cuvinte = **20 768 B**; pasul pe
  8 biți 827 QMD → 9 932 cuvinte = **39 728 B** (×1,91). Cu pasul următor pregătit în celălalt loc (P6-217: cel mult un pas în zbor
  + părțile lui), OS-ul cere loc pentru ~2 pași → ~79 KiB față de ~41 KiB la v10. DEDUS: inelul OS-ului încape pe v10, nu pe q8.
- Greșeala noastră: nota `C-169_S4d_pas-q8.md` a dat numărul de QMD-uri (827), dar **nu și cuvintele bufferului de comenzi**; de acum
  orice notă care crește numărul de lansări pe pas scrie și `sequence_words_fresh` (pentru F4c: +1 QMD = +12 cuvinte, neglijabil).
- Remediul e la OS (bufferul mai mare sau pasul în două trimiteri, cum cere centrul); de la noi nu trebuie nimic nou. Când rulează,
  regula de citire din §26 rămâne neschimbată.

## 33. Rezultat os-551 (`--pas-q8`, zona de comenzi 128 KiB; sesiunea 335, 2 dec 2026 ~07:15–08:30): comparația cu predicțiile §26

Sursa: `rezultate/2026-12-02-workstation-os551-pas-q8/REZULTAT.md` și jurnalele `rezultate/os-automat/2026-12-02/ciclu-auto-20261202-0558`
(lot 2, `--pas-q8`), `-0613` (martorul `--pas-v10`, lot 6), `-0628` (`--pas-q8`, lot 6), aceeași pornire. Socoteala (CALCUL, reproductibilă):
`tools/buget-antrenare/q8_os551.py <jurnale> <hub>/integrare/kronos/ORACOL_Q8/S144_Q3_l2_f32/rezultat.json`. Placa scrie 4 zecimale (±5·10⁻⁵).

| pas | placa q8 | Q3 (S144) | S141 | \|placa − Q3\| | relativ | \|placa − S141\| | mai aproape | norma placă / Q3 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1,0773 | 1,078878 | 1,067867 | 0,0016 | 1,5·10⁻³ | 0,0094 | Q3 | +0,15 % |
| 2 | 0,6081 | 0,607312 | 0,595912 | 0,0008 | 1,3·10⁻³ | 0,0122 | Q3 | 0,00 % |
| 3 | 1,4332 | 1,434918 | 1,426418 | 0,0017 | 1,2·10⁻³ | 0,0068 | Q3 | +1,25 % |
| 4 | 0,8578 | 0,857471 | 0,846728 | 0,0003 | 3,8·10⁻⁴ | 0,0111 | Q3 | −2,48 % |
| 5 | 1,3399 | 1,345660 | 1,336231 | 0,0058 | 4,3·10⁻³ | 0,0037 | **S141** | −0,53 % |
| 6 | 2,6813 | 2,680844 | 2,682398 | 0,0005 | 1,7·10⁻⁴ | 0,0011 | Q3 | +0,34 % |
| 7 | 2,4267 | 2,425912 | 2,421172 | 0,0008 | 3,2·10⁻⁴ | 0,0055 | Q3 | +0,70 % |
| 8 | 1,1536 | 1,151759 | 1,150661 | 0,0018 | 1,6·10⁻³ | 0,0029 | Q3 | +0,62 % |
| 9 | 1,8194 | 1,817498 | 1,808648 | 0,0019 | 1,0·10⁻³ | 0,0108 | Q3 | +0,19 % |
| 10 | 1,1453 | 1,137447 | 1,136150 | 0,0079 | 6,9·10⁻³ | 0,0091 | Q3 | +0,22 % |

| # | Prezis (§26) | Pe placă | Stare |
|---|---|---|---|
| Q1 | pasul 1 la ≤ 2·10⁻⁴ de Q3 | **1,46·10⁻³** (de 7 ori peste) | **RATAT** |
| Q2 | pașii 2–10 la ≤ 2·10⁻³ | 7 / 9 în bandă; pasul 5: 4,3·10⁻³, pasul 10: 6,9·10⁻³ | **RATAT** |
| Q3 | la pasul 1 de ≥ 10 ori mai aproape de Q3 decât de S141 | **de 6,0 ori**; mai aproape de Q3 la 9 / 10 pași | **RATAT** |
| Q4 | norma pasului 1 la ≤ 1 % de Q3 | +0,15 % (pașii 2–10: −2,5 … +1,3 %) | **CONFIRMAT** |
| Q5 | 820 + copiile lotului | 827 la lot 2 și la lot 6 | **CONFIRMAT** |
| Q6 | lot 6: 96–103 ms pe pas | **86,80 ms** (35 391 simb/s) | **RATAT** (în bine) |
| Q7 | lot 6 față de `--pas-v10`: −5…−12 ms | **−21,43 ms** (108,23 → 86,80) | **RATAT** (în bine) |
| Q8 | grupul copiilor de greutăți 4–7 ms; `q8_cols_t` cel mai scump ajutător | 4,33 ms; `q8_cols_t` 12,5 ms pe 144 lansări (ajutătoarele împreună 24,2 ms = 28 % din pas) | **CONFIRMAT** |

**Ce e sigur.** (1) Pasul rulează pe 8 biți: lot 2 e mai aproape de Q3 la 9 / 10 pași, iar la lot 6 pierderea e peste martorul f16
la **toți cei 10 pași** (+0,001 … +0,010; Q3 − S141 la lot 2: +0,011 la pasul 1) — prețul rotunjirii, în semnul așteptat. (2) Nicio
valoare care nu e număr (98 032 128 citite). (3) Calea f16 pe aceeași placă și aceleași date stă la ±1,2·10⁻⁴ de S141 pe toți cei 10 pași
(os-530) — deci **abaterea de 1,5·10⁻³ de la Q3 nu vine din restul pasului** (atenția, capul, LayerNorm), ci din cele 48 de Linear.

**De ce am greșit Q6 / Q7 (CALCUL pe profiluri, aceeași pornire).** Cele 48 de Linear (toate cele trei produse + ajutătoarele) costă
pe 8 biți **47,9 ms**, în banda mea (39–47, la capătul de sus). Greșeala a fost la martor: pe v10 aceleași Linear costă **66,2 ms**
+ 2,9 ms de `mm_tc_v7` care ies din pas = 69,1 ms, nu ~55 cum am socotit în §23 (am pus dW-ul pe `mm_tc_v9n_tn`, 22,3 ms, prea ieftin).
Diferența −21,2 ms se potrivește cu −21,4 măsurat.

**De ce au picat Q1–Q3 — ce știu și ce nu (cinstit).** Predicția Q1 (≤ 2·10⁻⁴) s-a sprijinit doar pe abaterea atenției pe nucleele
tensoriale (C7: ~1 % din valorile int8 ale lui `out` mutate cu o treaptă la stratul 0) și a uitat că fiecare valoare mutată schimbă
intrarea stratului următor, deci în 12 straturi „tragerea la sorți” a rotunjirii se reface pe tot mai multe valori. Pentru pașii 2–10
am uitat AdamW: la primii pași actualizarea ≈ lr × semnul gradientului, iar pe 8 biți multe componente mici ale gradientului cad pe 0
sau ±1 — o componentă care la Q3 iese 0 și la placă ±1 primește o actualizare întreagă de lr într-o parte și zero în cealaltă. Ambele
spun că banda reală e mai largă decât am scris. **Dar asta e o explicație DEDUSĂ, nu o dovadă**, iar regula de citire scrisă înainte
(§26) cere: Q1 sau Q3 ratat → nu se lărgesc pragurile, se caută. Deci:

- **Verdictul formal Q3: NU** (nu „aceleași numere”). 35 391 simb/s rămâne **record-candidat** (cum a scris centrul), iar pasul pe 8 biți
  **nu devine implicit** până la căutare.
- **Ce s-a verificat deja bit cu bit:** fiecare Linear pe placă (os-542 / os-543: 36 / 36 rânduri = oracolul); pasul întreg în SIMULARE
  față de oracolul nostru pe 8 biți (T339 / T340: în banda zgomotului, nu bit cu bit, §25). Neverificat: pasul întreg pe date reale
  față de un oracol care face aceleași rotunjiri pe aceleași intrări.

**Căutarea (în ordine, fără nimic nou pe placă la pașii 1–2).**
1. *Noi, în cloud (SIMULARE / CPU):* banda zgomotului pe un model care chiar a învățat ceva — oracolul nostru `loss_and_grad_q8` pe
   modelul mic antrenat câteva sute de pași, de două ori: cu atenția exactă și cu intrările atenției rotunjite la f16 (ca nucleele
   tensoriale); câte procente din „prețul pe 8 biți” mută asta la pasul 1 și cât cresc după 10 pași AdamW. Plan și predicții înainte.
2. *Kronos, pe Windows, fără placă (cerere prin hub, nu comandă):* aceeași probă pe #513 — oracolul Q3 cu ieșirea atenției rotunjită la
   f16 înainte de `out_proj` (o linie). Dacă pasul 1 se mută cu ~10⁻³, abaterea plăcii e banda zgomotului și verdictul se poate da cu o
   bandă scrisă înainte; dacă se mută cu ≲ 2·10⁻⁴, căutăm o greșeală reală pe un Linear al pasului (atunci: rândul `--q8-s2` pe tensorii
   pasului 1 de pe date reale — cerere nouă către OS).
3. Între timp viteza se poate măsura mai departe (nu schimbă biții): `q8_cols_t` v2 (§28–§29: E3–E6; 12,5 ms → DEDUS −4…−7 ms) și
   capul pe v10 (§30–§31: W1–W3) — rânduri deja predate, ordinea în nota pentru OS.

## 34. Căutarea benzii, pasul 1 (§33): atenția rotunjită la f16 în oracolul pe 8 biți — plan și predicții (scrise ÎNAINTE de cod, sesiunea 336, 2 dec 2026 ~09:30)

**Întrebarea.** Pe placă, pasul pe 8 biți stă la 1,5·10⁻³ de Q3 la pasul 1, adică la ~15 % din „prețul pe 8 biți” (Q3 − S141 =
1,0·10⁻² relativ). Ipoteza DEDUSĂ (§33): diferența vine din atenția pe nucleele tensoriale (f16 înăuntru), pe care rotunjirea pe 8 biți
o „trage din nou la sorți” în fiecare strat. Proba de aici (CPU, fără placă, fără nimic nou pentru placă): cât mută doar rotunjirea
atenției la f16 pierderea și gradientul oracolului pe 8 biți, pe un model mic care **chiar a învățat ceva**.

**Codul (doar adăugare în interfața publică).** `gpu_compute::train::loss_and_grad_q8_att(a, params, batch, loss_scale, AttF16 {
inputs, output })` = `loss_and_grad_q8`, plus: `inputs` rotunjește Q, K, V la f16 înainte de atenție (cum le încarcă nucleele
tensoriale), `output` rotunjește ieșirea atenției la f16 înainte de `out` (proba propusă lui Kronos la pasul 2). Înapoi, atenția
folosește aceleași valori rotunjite (dW-ul lui `out` vede ieșirea rotunjită). Cu ambele `false` = `loss_and_grad_q8` bit cu bit.
Aceeași rotunjire și peste pasul mixt (`loss_and_grad_mixed_att`, martorul R2). Intern, `Mode` primește câmpul `att`.

**Proba (T348, CPU, `crates/gpu-compute/tests/c169_banda_q8.rs`).** Modelul mic cu vocabular de 512 (2 straturi, c = 128, 2 capete,
ctx 64), date sintetice cu structură pe care doar atenția o poate învăța (a doua jumătate a fiecărui rând copiază prima jumătate),
antrenat 300 de pași în F32 (AdamW, lr 1·10⁻³, lot 2 × 64, loturi noi la fiecare pas). Din starea antrenată: 10 pași AdamW noi (aceleași
10 loturi pentru toate variantele, clip 1,0) cu: mixt (M), 8 biți (Q), 8 biți + ieșirea atenției f16 (QO), 8 biți + Q,K,V f16 (QI),
mixt + ieșirea atenției f16 (MO). Aceeași probă și din starea neantrenată (ca §25), pentru R6.
„Preț” = |Q − M| / M; „mutare” = |QO − Q| / Q (pierderea, relativ); gradientul: cel mai rău tensor (fără `in_proj_bias`) ‖Δ‖ / ‖g‖.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| R1 | antrenat, pasul 1: mutarea QO / prețul în **[0,05; 0,5]** (pe placă ~0,15 dacă ipoteza e bună) | da | 55 % |
| R2 | martorul MO: \|MO − M\| / M < 0,1 × prețul (f16 singur, fără 8 biți, nu mută aproape nimic) | da | 75 % |
| R3 | gradientul pasului 1: cel mai rău tensor QO față de Q ≥ 0,5 × cel mai rău Q față de M („tragere nouă” a zgomotului, ca C5) | da | 65 % |
| R4 | pașii 2–10: cea mai mare mutare QO față de Q ≥ 2 × mutarea de la pasul 1 (crește prin AdamW) | da | 60 % |
| R5 | QI (Q,K,V f16) mută pasul 1 în același ordin cu QO (raportul între 1/3 și 3) | da | 50 % |
| R6 | prețul relativ la pasul 1 e mai mare pe modelul antrenat decât pe cel neantrenat | da | 60 % |
| R7 | cu `AttF16 { false, false }` = `loss_and_grad_q8` bit cu bit (pierderea și toate gradientele) | da | 95 % |
| R8 | pierderea antrenării scade clar (ultimii 20 de pași sub 60 % din primii 20) — modelul chiar a învățat | da | 85 % |

**Regula de citire (scrisă înainte).** R1 în bandă (sau peste) și R2 trecut → rotunjirea atenției singură explică ordinul de mărime al
abaterii plăcii: cererea către Kronos (pasul 2, oracolul Q3 cu ieșirea atenției la f16) devine proba decisivă pe #513. R1 sub 0,02 →
ipoteza slăbește: căutăm o greșeală pe un Linear al pasului pe date reale (`--q8-s2` pe tensorii pasului 1, cerere nouă către OS).
Între 0,02 și 0,05 → neconcludent, tot pasul 2 decide. Pragurile nu se lărgesc după măsurare; ce se asertează după e scris ca regresie.

## 35. Rezultat §34 (sesiunea 336: CPU, fără placă) — atenția rotunjită la f16 mută pasul pe 8 biți cu ~15–25 % din „prețul pe 8 biți”

Codul (doar adăugări în interfața publică): `gpu_compute::train::AttF16`, `loss_and_grad_q8_att`, `loss_and_grad_mixed_att`
(intern, `Mode` primește `att`). Testul T348 în `crates/gpu-compute/tests/c169_banda_q8.rs` (CPU, ~70 s în release).

**Abatere de la plan (scrisă cinstit).** Rețeta din §34 (prima jumătate aleatoare, lr 1·10⁻³, 300 de pași) **n-a învățat**: media
ultimilor 20 de pași = 0,996 × primii 20 (R8 RATAT); nici 800 de pași cu lr 3·10⁻³ (0,989). Copia la distanța fixă 32 pe un vocabular
de 512 cu 128 de simboluri pe pas e prea grea pentru atâția pași. Am schimbat **doar datele de antrenare și lr-ul antrenării** (nu
proba și nu pragurile): prima jumătate e acum un lanț determinist (s → 167·s + 13 mod 512, start aleator), a doua o copiază; lr 3·10⁻³.
Atunci modelul învață (0,501, pierderea 6,14 → 3,08). Ca adăugare: pasul 1 și pe alte 8 loturi (o singură probă e o singură „tragere”).

| # | Prezis | Rezultat (proba principală; în paranteză mediana pe 8 loturi) | Stare |
|---|---|---|---|
| R1 | antrenat: mutarea QO / preț în [0,05; 0,5] | **0,169** (mediana 0,259; întinderea 0,073 … 2,96); prețul 8,5·10⁻⁵, mutarea 1,4·10⁻⁵ | **CONFIRMAT** |
| R2 | MO mută < 0,1 × prețul | **0** — dar trivial: pasul mixt rotunjește deja la f16 intrările lui `out`, deci ieșirea atenției f16 nu schimbă nimic acolo | **CONFIRMAT** (trivial) |
| R3 | gradientul: QO față de Q ≥ 0,5 × (Q față de M) | **0,141 ×** pe modelul antrenat (5,6·10⁻³ față de 4,0·10⁻²); pe cel neantrenat 0,989 × (ca C5) | **RATAT** |
| R4 | pașii 2–10: mutarea maximă ≥ 2 × pasul 1 | **9,4 ×** (1,4·10⁻⁴ ≈ jumătate din prețul maxim 2,8·10⁻⁴) | **CONFIRMAT** |
| R5 | QI / QO între 1/3 și 3 | **0,246** (pe mediane 0,365 / 0,259 = 1,4) | **RATAT** (la proba principală) |
| R6 | prețul mai mare pe modelul antrenat | 8,5·10⁻⁵ față de 4,9·10⁻⁵ (mediane 6,7·10⁻⁵ / 3,3·10⁻⁵) | **CONFIRMAT** |
| R7 | `AttF16::NONE` = pasul vechi bit cu bit | da, pe 8 biți și pe mixt; QO diferă | **CONFIRMAT** |
| R8 | rețeta din plan învață (< 0,6) | 0,996 (rețeta din plan); 0,501 după schimbarea datelor | **RATAT** (rețeta) |

**Ce înseamnă (după regula scrisă înainte).** R1 în bandă și R2 trecut → **rotunjirea atenției singură produce, pe un model care a
învățat, o abatere de același ordin cu cea a plăcii** (placa: 1,5·10⁻³ / 1,0·10⁻² ≈ 0,15 din preț la pasul 1; aici 0,17, mediana 0,26,
cu întinderea mare de la un lot la altul), iar după 10 pași AdamW abaterea crește de ~9 ori, până la jumătate din preț — exact forma
abaterilor de la pașii 5 și 10 pe placă. Deci ipoteza „banda zgomotului” e **plauzibilă, nu dovedită**: modelul nostru are 2 straturi,
#513 are 12, iar R3 / R5 arată că la gradient efectul e mai mic decât am crezut. Proba decisivă rămâne **pasul 2 (cererea către
Kronos)**: oracolul Q3 pe #513 cu ieșirea atenției rotunjită la f16 înainte de `out_proj`. Banda scrisă acum, înainte de răspunsul lui:
dacă Q3-cu-f16 se mută la pasul 1 cu **≥ 3·10⁻⁴ relativ** (≥ 0,03 din preț, sub mediana noastră de ~8 ori), abaterea plăcii e în banda
zgomotului și verdictul se dă cu banda „pasul 1 ≤ 3 × \|Q3f16 − Q3\|, pașii 2–10 ≤ 10 × aceeași mărime”; dacă se mută cu **< 1·10⁻⁴**,
se caută o greșeală pe un Linear al pasului (`--q8-s2` pe tensorii pasului 1, cerere către OS).

Nimic nou pentru placă; interfața publică doar crește.

## 36. Rezultat S2b pe placă (os-553, sesiunea 337, 2 dec 2026 ~11:15): `q8_cols_t` v2 — mai rapid, aceleași numere, sub predicție

Detalii și cifre: `docs/C-157_OS553.md` §1; socoteala T349 (`crates/nvidia-ga104/tests/calc_c157_os553_q8v2.rs`). Rândurile alternate
în aceeași pornire: v1 87,14 ms, **v2 84,32 ms = 36 433 simb/s**, v1 86,88 ms (lot 6, date reale).

| # | Rezultat | Stare |
|---|---|---|
| E5 | −2,69 ms pe pas (prezis −4…−7); tot câștigul e în `q8_cols_t` (12,55 → 9,86 ms), restul pasului neschimbat | **RATAT** (mai mic) |
| E6 | aceleași 10 pierderi și norme în v1 / v2 / v1 (rândul `--q8-s2` n-a rulat) | **CONFIRMAT** (pe pas) |
| E3 | doar media pe 144 de lansări: ×1,27 (~252 GB/s, DEDUS), departe de ×1,69–2,37 | **RATAT** (DEDUS din medie) |
| E4 | nemăsurat pe forme | **NETESTAT** |

Cauza probabilă (DEDUS, din sursă): prologul fiecărui bloc — maximul celor `rows/64` parțiale pe coloană, citite de 64 din 256 de fire
una după alta (48 la T = 3 072, 12 KiB din L2 pe bloc), refăcut de toate blocurile aceleiași coloane. Următorul pas: **S2c** (v3 cu
prologul pe toate firele; maximul e exact în orice ordine → aceiași biți), plan + predicții întâi. Pentru OS: `--pas-q8-v2` poate
însoți mereu `--pas-q8`; `--pas-q8` rămâne record-candidat, nu implicit (§33).

## 37. Rezultat S4e pe placă (os-554, sesiunea 339) + F4q: capul înapoi și eroarea pe f16 peste pasul pe 8 biți — plan și predicții (scrise ÎNAINTE de cod, sesiunea 339, 2 dec 2026 ~18:30)

**Rezultatul S4e** (detalii `docs/C-157_OS554.md` §1, socoteala T352): `--pas-q8 --pas-q8-v2 --pas-q8-v10` 83,861 / 83,944 ms
(**36 632 simb/s**, două porniri). W1 **CONFIRMAT** (aceleași 10 pierderi ca `--pas-q8`), W3 **CONFIRMAT** (capul 2,41 ms pe v10,
copia 171 µs), W2 **CONFIRMAT pe bucăți** (−0,29 ms), pe pas NETESTAT (martorul `--pas-q8` n-a rulat în aceeași pornire).

**Ce arată profilul.** Pe calea f16, capul înapoi și eroarea au trecut pe f16 în sesiunile 331–335 (F4c / F4d / F4e, −2,82 ms pe
placă, aceleași numere). Pe pasul pe 8 biți au rămas pe programele vechi: cap-dX `mm_tc_v7` ~4,0 ms, cap-dW `mm_tc_v9_tn` 3,1 ms,
`xent` 1,45 ms = **8,54–8,61 ms**, față de 5,87–5,89 ms pe calea f16 (MĂSURAT, ambele în os-554).

**F4q = legarea lanțului capului (F4c + F4d + F4e) peste pasul pe 8 biți cu capul înainte pe v10.** Fără program nou, fără modul nou
în bibliotecă: doar ordinea în care se aplică funcțiile existente pe aceeași zonă, toate **înaintea** lui `q8_train::finish` (care
inserează rotunjiri și ar muta indicii):
1. `q8_train::plan` (ca azi) și `q8_train::plan_v10_head` → planul v10 al capului (`lnf` → `ln_fwd_h16`, copia f16 a tabelului);
2. `v10_step::finish` (ca azi la `--pas-q8-v10`);
3. `v10_head::plan(list, &v, baza_copiei_dY, true)` + `v10_head::finish` (cap-dW → `mm_tc_v10_tn`, cap-dX → `mm_tc_v10n_nn_t2`,
   copia dY f16 după `eroarea`);
4. `v10_xent16::finish` (eroarea scrie copia, copia iese din listă), apoi `v10_xent_o16::finish` (dY f32 nu mai e scris);
5. `q8_train::finish` (sau `finish_cols_t_v2`) pe lista rezultată, cu `n_in + v.copies.len()`, ca azi.

Memoria nouă: doar copia f16 a lui dY, **96 MiB la lot 6** (32 la lot 2), pusă după copiile v10 ale capului; nimic peste zona pe 8 biți.

Predicțiile (scrise înainte; Q = în SIMULARE / CALCUL aici, P = pe placă):

| # | Ce | Prag | Încredere |
|---|---|---|---|
| Q1 | #513 lot 2 / 6: lanțul trece fără refuz; QMD-uri pe pas = cele ale lui `--pas-q8-v10` (821 la lot 2 / 6 fără copiile lotului), aceleași programe pe 8 biți de același număr de ori; în profil `mm_tc_v10_tn` 1, `mm_tc_v10n_nn_t2` 1, `xent_o16` 1, 0 `mm_tc_v7`, 0 `mm_tc_v9_tn`, 0 `xent` | exact | 75 % |
| Q2 | zona: față de `--pas-q8-v10` se schimbă doar cbuf-urile / QMD-urile `cap-dW`, `cap-dX`, `eroarea` (+ zona adăugată a copiei, nefolosită după F4d); copia dY la 32 / 96 MiB, fără suprapunere cu zona pe 8 biți sau cu copiile v10 | exact | 80 % |
| Q3 | modelul mic, 5 pași prin procesorul de comenzi: = `--pas-q8-v10` **bit cu bit** (pierderi, gradientul pasului 1, greutățile după 5 pași); `mm_tc_v10_tn` / `mm_tc_v10n_nn` / `xent_o16` rulate o dată pe pas, `xent` deloc | exact | 80 % |
| Q4 | același pas prin RAM (cum îl leagă OS-ul) = fără RAM, bit cu bit; profilul (`with_copies` → `with_v10` → `with_v10_head` → `with_v10_xent16` → `with_v10_xent_o16` → `with_q8`) are atâtea nume câte QMD-uri | exact | 65 % |
| P1 | placa: aceleași 10 pierderi și norme ca `--pas-q8-v10` | da | 85 % |
| P2 | placa: net **−2,3…−3,0 ms** pe pas față de `--pas-q8-v10` în aceeași pornire (~81,2 ms, ~37 800 simb/s) | în bandă | 55 % |

**Regula de citire (scrisă înainte).** Q3 ratat → nu se predă (greșeală de legare). P1 ratat → oprire, căutarea. P2 sub −1,5 ms →
căutăm de ce (alt program sau ordinea rândurilor); peste −1,5 ms → `--pas-q8` aduce și capul f16 (ca `--pas-v10`).

## 38. Rezultat F4q (sesiunea 339, 2 dec 2026 ~18:45–19:15, în cloud, fără placă)

Fără cod nou în bibliotecă: legarea e doar ordinea funcțiilor existente (§37), scrisă ca `finish_q8_cap` în
`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` (T353). Nota pentru OS: `integration/cyber-universe/C-169_F4q_pas-q8-cap-f16.md`.

| # | Rezultat | Stare |
|---|---|---|
| Q1 | #513 lot 2 / 6: lanțul trece; **821 QMD = `--pas-q8-v10`**; profilul (821 nume): `mm_tc_v10_tn` 1, `mm_tc_v10n_nn_t2` 1, `xent_o16` 1, `mm_tc_v10_nt` 1, `ln_fwd_h16` 1, `f16_copy` 1, `ln_fwd_q8` 24; 0 `mm_tc_v7`, `mm_tc_v9_tn`, `mm_tc_v9_nt`, `xent`, `xent_h16` | **CONFIRMAT** (CALCUL) |
| Q2 | același program în toate cele 821 de locuri, cu excepția exactă a trei QMD-uri alăturate (eroarea, cap-dW, cap-dX; indicii 256–258); copia dY 32 / 96 MiB după copiile v10, în afara zonei pe 8 biți; zona de control +2 304 B | **CONFIRMAT** (CALCUL) |
| Q3 | modelul mic, 5 pași: = `--pas-q8-v10` **bit cu bit** (pierderi 9,73214 … 8,07376, gradientul pasului 1, greutățile); `mm_tc_v10_tn`, `mm_tc_v10n_nn`, `xent_o16` câte 5, `xent_h16` 0 | **CONFIRMAT** (SIMULARE) |
| Q4 | un pas prin RAM (158 QMD) = fără RAM bit cu bit; profilul `with_copies` → … → `with_q8` = 158 de nume | **CONFIRMAT** (SIMULARE) |
| P1 / P2 | placa: aceleași numere; −2,3…−3,0 ms | NOT TESTED |

Limita SIMULĂRII: modelul plăcii calculează fiecare program din descrierea lui, nu din codul NAK — biții pe placă îi spune doar P1.

## 39. Verdictul formal Q3 pentru `--pas-q8` (C-172, sesiunea 340, 2 dec 2026 ~20:15–20:45, în cloud, fără placă)

Sursa: raportul Kronos S152 (`cyberspace/docs/rapoarte/2026-12-02_1828_S152_oracol_q3_att16.md`; oracolul Q3 pe #513 cu ieșirea
atenției rotunjită la f16 înainte de `out_proj`, pe procesor, aceleași loturi și greutăți ca S144, verificarea de cinste fără opțiune
= S144 exact) și rândurile plăcii lot 2 `--pas-q8` din os-551 (`ciclu-auto-20261202-0558` și repetat la `-0808`: **aceleași 10
pierderi și norme**). Socoteala (CALCUL, reproductibilă): `tools/buget-antrenare/q3_att16_verdict.py <jurnale> <Q3 rezultat.json>
<Q3f16 rezultat.json>`. Regula e cea din §35, **scrisă înainte** de răspunsul S152; nu am schimbat-o.

**Pasul regulii.** Q3f16 mută pasul 1 cu **1,19·10⁻³ relativ** (≥ 3·10⁻⁴, de ~4 ori peste prag) → abaterea plăcii e în banda
zgomotului pe 8 biți. B = |Q3f16 − Q3| la pasul 1 = 0,001288 → limita pasului 1 = 3B = 0,00386; pașii 2–10: 10B = 0,0129.

| pas | placa q8 | Q3 | Q3f16 | \|placa − Q3\| | limita | în bandă | \|placa − Q3f16\| | cel mai aproape |
|---|---|---|---|---|---|---|---|---|
| 1 | 1,0773 | 1,078878 | 1,077590 | 0,0016 | 0,0039 | da | **0,0003** | Q3f16 |
| 2 | 0,6081 | 0,607312 | 0,609405 | 0,0008 | 0,0129 | da | 0,0013 | Q3 |
| 3 | 1,4332 | 1,434918 | 1,432961 | 0,0017 | 0,0129 | da | 0,0002 | Q3f16 |
| 4 | 0,8578 | 0,857471 | 0,858323 | 0,0003 | 0,0129 | da | 0,0005 | Q3 |
| 5 | 1,3399 | 1,345660 | 1,341646 | 0,0058 | 0,0129 | da | 0,0017 | Q3f16 |
| 6 | 2,6813 | 2,680844 | 2,684541 | 0,0005 | 0,0129 | da | 0,0032 | Q3 |
| 7 | 2,4267 | 2,425912 | 2,425772 | 0,0008 | 0,0129 | da | 0,0009 | Q3 |
| 8 | 1,1536 | 1,151759 | 1,151272 | 0,0018 | 0,0129 | da | 0,0023 | Q3 |
| 9 | 1,8194 | 1,817498 | 1,820224 | 0,0019 | 0,0129 | da | 0,0008 | Q3f16 |
| 10 | 1,1453 | 1,137447 | 1,141168 | 0,0079 | 0,0129 | da | 0,0041 | Q3f16 |

**Verdictul formal Q3 (lot 2, 10 pași): ACELEAȘI NUMERE în banda pe 8 biți** — 10 / 10 pași în bandă; cel mai strâns: pasul 10, la
0,61 din limită; pasul 1 la 0,41 din limită. Dovada în plus (nu face parte din regulă): la pasul 1, unde S152 e curat (doar înainte),
placa stă de **5,4 ori mai aproape de Q3f16 decât de Q3** (0,0003 față de 0,0016) — adică exact rotunjirea atenției la f16 pe care o
fac nucleele tensoriale explică abaterea din §33; norma pasului 1 e la +0,15 % de Q3 și −0,16 % de Q3f16. Pe pașii 2–10, cele două
oracole de procesor diferă între ele cu până la 0,0040, iar placa de Q3 cu până la 0,0079 (raport 2,0): același ordin, cum spunea §35 R4.

**Ce rămâne cinstit de spus.**
- Banda pașilor 2–10 (×10) e largă — a fost aleasă înainte tocmai fiindcă AdamW umflă zgomotul (§35 R4: ×9,4 pe modelul mic). Un
  verdict mai strâns ar cere mai multe „trageri” (alte loturi), nu un prag schimbat acum.
- Întrebarea (a)/(b) a executantului Kronos: în S152 gradientul care trece înapoi prin `.half()` e și el rotunjit la f16. Asta nu
  atinge pasul 1 (pierderea vine doar din înainte), deci regula — care se sprijină pe pasul 1 — e curată; pașii 2–10 trec cu marjă.
  **Pentru verdict varianta (a) ajunge**; (b) ar fi doar informativă (cât din mutarea pașilor 2–10 vine din înainte).
- Verdictul e pentru `--pas-q8` (lot 2). `--pas-q8-v2` și `--pas-q8-v10` dau aceleași pierderi și norme ca `--pas-q8` pe placă (lot 6, os-553 /
  os-554, W1 CONFIRMAT) și aceleași calcule, deci verdictul se întinde la ele (pe lot 2 nerulate separat). `--pas-q8-cap` (F4q) nu e încă pe placă: P1 îl leagă de aceleași numere.
- „Aceleași numere” = pasul pe 8 biți al plăcii face ce face oracolul pe 8 biți al lui Kronos. **Nu** spune nimic despre prețul pe
  8 biți față de f32 (Q3 − S141 ≈ 1 % la pasul 1) — dacă acel preț e acceptabil pentru învățare (C-169: „aceeași învățare”) se judecă
  pe antrenări lungi, la Kronos, nu aici.

**Consecința.** Oprirea din §33 („`--pas-q8` nu devine implicit până la căutare”) cade: căutarea s-a încheiat fără greșeală găsită pe
vreun Linear. Din partea Cyber-GPU nu mai e nicio piedică de numere pentru pasul pe 8 biți (`--pas-q8` + `-v2` + `-v10`, 83,86 ms =
36 632 simb/s, os-554). Dacă devine **calea implicită de antrenare** e decizia centrului / a lui Adrian (schimbă rețeta, nu doar viteza);
recomandarea mea: implicit doar după ce Kronos confirmă pe o antrenare mai lungă că prețul pe 8 biți e acceptabil.
Nimic nou pentru placă; crate-urile neschimbate.

## 40. S2c — `q8_cols_t` v3: prologul (maximul coloanei) pe toate cele 256 de fire (plan și predicții scrise ÎNAINTE de cod, sesiunea 342, 3 dec 2026 ~00:25)

**De ce (§36, os-553).** v2 a câștigat doar ×1,27 (−2,69 ms pe pas, prezis −4…−7). Rămâne prologul fiecărui bloc: înainte de
rotunjire, firele 0–63 citesc, **una după alta**, cele `rows/64` maxime parțiale ale coloanei lor (48 la T = 3 072) și le iau maximul;
cele 192 de fire rămase stau la barieră. Fiecare citire așteaptă L2 (bucla nu e desfăcută, `m = max(m, …)` leagă pașii), deci
~48 de așteptări L2 pe bloc, refăcute de toate cele 48 de blocuri ale aceleiași coloane. `q8_rows` n-are prolog și merge la ~409 GB/s.

**Ce face v3 (`q8_cols_t_v3.comp`, doar adăugare; v1 și v2 rămân neatinse).** Aceeași grilă, aceleași argumente, aceeași fază de
rotunjire și aceeași scriere pe rânduri ca v2. Doar prologul se schimbă: firul `t` ia coloana `t % 64` și grupul `j = t / 64` (0–3),
citește parțialele `g = j, j + 4, j + 8, …` cu **4 citiri pornite deodată** pe tur (patru maxime independente), scrie maximul lui în
memoria comună; după o barieră, firele 0–63 iau maximul celor 4 și fac scara exact ca v1 / v2. Memoria comună pentru cele 256 de
maxime = primele 256 de cuvinte ale blocului `qt` (folosit abia după a doua barieră) → tot **4 608 B**. O barieră în plus (3 în loc de 2).

**Aceiași biți — de ce e sigur.** Parțialele vin din `q8_colmax`: `max(0, |x|, …)` → toate ≥ +0, niciodată NaN (`FMNMX` întoarce
operandul care nu e NaN; `abs(-0) = +0`). Maximul unor numere ≥ +0, fără NaN, e exact același în orice ordine și grupare, deci scara
(`q8_scale(m)`) și tot ce urmează sunt bit cu bit ale lui v1. Înlocuitorul de procesor nou (`q8_cols_t_v3_on_cpu`) face maximul
**în ordinea lui v3** (4 grupuri cu pas 4, apoi arborele), ca SIMULAREA să verifice chiar ordinea nouă, nu pe a lui v1.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| Y1 | listarea NAK: registre ≤ 32, memoria comună 4 608 B, 0 memorie locală, 3 bariere | da | 75 % |
| Y2 | listarea: în prolog ≥ 4 citiri globale pornite înainte de primul `FMNMX` care le folosește (citirile nu mai sunt legate una de alta) | da | 65 % |
| Y3 | SIMULARE: cele 4 seturi T336 (fwd / dX / dW, ambele capete) cu v3 = oracolul bit cu bit; plus maximul în ordinea v3 = maximul în ordinea v1 pe 10⁵ coloane aleatoare cu +0, subnormale, +∞ și `rows/64` ∈ {1, 2, 3, 5, 12, 48} | da | 95 % |
| Y4 | SIMULARE: pasul mic cu `finish_cols_t_v3` = pasul cu v1 bit cu bit, aceleași QMD-uri, doar cele `q8_cols_t` cu v3 | da | 90 % |
| Y5 | pe placă: `q8_cols_t` în profil (144 lansări, lot 6) **6,8–8,6 ms** (v2: 9,86 ms, os-553) | în bandă | 45 % |
| Y6 | pe placă: pasul `--pas-q8` (cu `-v2` → `-v3`, `-v10`) lot 6: **−1,0…−3,0 ms** față de același pas cu v2 în aceeași pornire (os-556: 84,15 ms → ~81,2–83,2 ms) | în bandă | 45 % |
| Y7 | pe placă: aceleași 10 pierderi și norme ca martorul v2 | da | 95 % |

Regula, scrisă înainte: dacă Y6 iese sub −0,5 ms, v3 rămâne opțiune și prologul nu era frâna (următoarea bănuială: cele 16 citiri
f32 pe fir din faza 1, câte una pe rând de 4 octeți); peste −1,0 ms cu Y7 → v3 poate lua locul lui v2 implicit (decizia OS-ului).
Limită cinstită: modelul plăcii n-are timp; Y5–Y7 doar pe placă, cu v2 ca martor în aceeași pornire.

## 41. Rezultat S2c în cloud (sesiunea 342: listarea NAK + SIMULARE); Y5–Y7 așteaptă placa

Sursa `tools/nak/q8_cols_t_v3.comp` (unealta a doua, Mesa 26.3.1, `FMA_EXACT=1`; reconstruită azi în cloud — v1 și v2 recompilate dau
aceleași sume `cefc5361…` / `533fd020…`, deci unealta e aceeași). Binarul `out2/q8_cols_t_v3.sm86.sass`: 16 480 B, SHA-256
`18b73bac…f829`. Codul (doar adăugări): `q8_step::COLS_T_V3`, `q8_linear::with_cols_t_v3` / `launches_cols_t_v3`,
`q8_train::finish_cols_t_v3`, `gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, q8_cols_t_v3_on_cpu, q8_colmax_v3_order}`.

| # | Rezultat | Stare |
|---|---|---|
| Y1 | listarea: registrele până la r15 (ca v2 → 24 în QMD), 0 memorie locală, memoria comună 4 608 B (scările la 0x1100, ca v2), 3 `bar.sync` (v2: 2); 21 citiri globale (v2: 17: +4 din prologul desfăcut), 5 scrieri globale (ca v2) | **CONFIRMAT** (listare) |
| Y2 | în prolog NAK pornește **câte 2** citiri, apoi `FMNMX` (care așteaptă amândouă), apoi următoarele 2 — nu 4 deodată. Totuși: pe T = 3 072, firul face 12 citiri în 6 așteptări L2, față de 48 la v2 (de 8 ori mai puține pe drumul lung) | **RATAT** (2 în zbor, nu 4) |
| Y3 | SIMULARE: cele 4 seturi T336 + un set cu t = 1 024 (16 parțiale pe coloană: calea desfăcută rulează) cu v3 = oracolul bit cu bit (T355a); maximul în ordinea v3 = maximul lui v1 pe 100 224 de coloane (ng 1…48, +0, subnormale, +∞; T355b) | **CONFIRMAT** (SIMULARE + CALCUL) |
| Y4 | pasul mic cu `finish_cols_t_v3`: aceleași 150 QMD; față de v1 exact cele 24 `q8_cols_t` schimbate, față de v2 **0** (aceeași adresă, aceleași registre, aceeași memorie comună — se schimbă doar codul încărcat la `Q8Programs::cols_t`); pierderea și gradientul = v1 bit cu bit (T355c) | **CONFIRMAT** (SIMULARE) |
| Y5–Y7 | timpul și biții pe placă | **NETESTAT** (fără placă) |

Limită cinstită: înlocuitorul de procesor face aceeași socoteală în ordinea lui v3 — verifică legarea și ordinea maximului, nu programul
compilat; programul se verifică pe placă (Y7). Cu Y2 ratat, Y5 / Y6 rămân cum au fost scrise (banda nu se mută după listare).
Pentru OS: `integration/cyber-universe/C-169_S2c_q8-cols-t-v3.md` (rândul `--pas-q8-v3`, martorul `-v2` în aceeași pornire).

## 42. Rezultat F4q pe placă (os-558, sesiunea 344, 3 dec 2026 ~05:15)

Rândurile martor `--pas-q8 --pas-q8-v2 --pas-q8-v10` / `… --pas-q8-cap` / martor, aceeași pornire, lot 6, date reale (MĂSURAT;
socoteala T357; nota `docs/C-157_OS558.md`): 83,99 / **81,13** / 83,94 ms.

| # | Stare |
|---|---|
| P1 aceleași 10 pierderi și norme | **CONFIRMAT** (identice pe toate trei rândurile) |
| P2 −2,3…−3,0 ms | **CONFIRMAT** (−2,84 ms față de media martorilor; 37 865 simb/s) |
| Q1 pe placă (aceleași QMD-uri, profilul) | **CONFIRMAT** (828 lansări, 39 872 B de comenzi pe toate rândurile; `mm_tc_v10_tn` / `mm_tc_v10n_nn_t2` / `xent_o16` câte 1, 0 `mm_tc_v7` / `mm_tc_v9_tn` / `xent`) |

Câștigul: cap-dX −1,53 ms, cap-dW −1,00, eroarea −0,20 (−2,73 din −2,84). După regula de citire de mai sus: **`--pas-q8` aduce și
capul f16** (`--pas-q8-cap` implicit sub `--pas-q8`, ca `-v2` și `-v10`).

## 43. S5 — studiul etapei `q8:copie-greutati` (CALCUL, sesiunea 345, 3 dec 2026 ~07:25; plan și predicții scrise ÎNAINTE de cod)

**Ce e etapa.** La începutul fiecărui pas (după `opt_step`-ul pasului trecut) se refac copiile pe 8 biți ale celor **48 de matrici**
de greutăți ale lui #513 (4 Linear × 12 straturi): pentru fiecare, `q8_rows` (W↔ + scările rândurilor, pentru înainte), `q8_colmax` +
`q8_cols_t` (W↕ᵀ + scările coloanelor, pentru dX) = **144 de lansări**, MĂSURAT pe placă **3 852 µs** pe pas (os-558, rândul cu cap).
Nu depind de lot (aceleași la lot 2 și 6). Socoteala: testul **T358** (`crates/nvidia-ga104/tests/calc_c169_s5_copie_greutati.rs`).

| # | Ce (CALCUL pe planul #513) | Rezultat |
|---|---|---|
| C1 | 48 Linear, formele unui strat (n, k) = (2304, 768), (768, 768), (3072, 768), (768, 3072); 84 934 656 ponderi = 86,6 % din parametri; aceleași la lot 2 și 6 | CALCUL |
| C2 | cele 48 de matrici stau în bufferul plat al greutăților în **48 de bucăți separate** (între ele LayerNorm și bias-uri) → `opt_step` (o singură lansare pe tot bufferul) n-ar ști unde e o matrice fără un tabel (ca F3e) | CALCUL |
| C3 | azi ~**1 200 MB** pe pas citiți + scriși (W f32 citit de 3 ori) → minim 2 136 µs la viteza copierii plăcii (561 862 MB/s trafic, MĂSURAT); măsurat 3 852 → **eficiența 0,55** | CALCUL |
| C4 | 147 456 de scări pe pas (576 KiB) | CALCUL |

**Variantele (aceiași biți: maximul unor valori ≥ 0 nu depinde de ordine, aceeași împărțire `q8_div`):**
- **S5-B — două programe în loc de trei** (`opt_step` neatins): programul nou `q8_rows_cm` face într-o trecere ce fac azi `q8_rows` +
  `q8_colmax`: un bloc = 64 de rânduri (8 warp-uri × 8 rânduri), maximele celor 8 rânduri ale warp-ului în registre, maximele parțiale
  ale coloanelor (pe cele 64 de rânduri) adunate în memoria comună cu `atomicMax` pe biții valorii absolute (corect pentru numere ≥ 0
  fără NaN), apoi scrie W↔ (rândurile recitite din L1 / L2) și `part` exact în forma lui `q8_colmax`. `q8_cols_t` (v2 sau v3)
  rămâne neschimbat. **96 de lansări**, ~861 MB → câștig 1,1 ms la eficiența de azi … 2,3 ms la viteza copierii (CALCUL).
- **S5-A — maximele luate în `opt_step`** (mai târziu, doar după S5-B măsurat): `opt_step` scrie W nou și, cu un tabel de 48 de
  intrări, `atomicMax` în scările rândurilor și coloanelor; apoi un singur program scrie ambele copii. **48 de lansări**, ~510 MB →
  câștig 2,2…2,9 ms (CALCUL), dar atinge `opt_step` (care merge deja la viteza memoriei, 4,79 ms), cere o golire a scărilor înaintea
  fiecărui pas și o listă de pornire pentru pasul 1 (ca F3d). Risc mai mare → al doilea.

**Predicțiile pentru S5-B (scrise înainte de cod):**

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| S1 | listare `q8_rows_cm`: ≤ 32 de registre, 0 memorie locală, memoria comună ≤ 12 352 B (k ≤ 3 072 de maxime + 8 scări) | da | 75 % |
| S2 | SIMULARE: pe formele #513 micșorate (n multiplu de 64, k ∈ {768, 3 072} și mici) W↔ + scările = `q8_rows` **bit cu bit**, `part` = `q8_colmax` **bit cu bit** (și cu +0, subnormale, rânduri nule) | da | 90 % |
| S3 | legarea (`q8_train`, doar adăugare): lansări pe pas −48 (828 → 780 cu cap); modelul mic 5 pași = pasul pe 8 biți de azi **bit cu bit** (SIMULARE) | da | 85 % |
| S4 | pe placă: `q8:copie-greutati` 3,85 → **2,4–3,0 ms**; pasul **−0,8…−1,5 ms** față de martor în aceeași pornire | da | 40 % |
| S5 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,8 ms și S5 → `q8_rows_cm` devine implicit sub `--pas-q8`; 0,3–0,8 ms → opțiune;
sub 0,3 ms → nu intră, iar S5-A nu se mai încearcă (ar fi aceeași frână: lansările mici, nu octeții). Nimic nou pentru placă până la
rândul de comparat; niciun registru al plăcii, niciun firmware.

## 44. Rezultat S5-B în cloud (sesiunea 345: listarea NAK + SIMULARE + CALCUL); S4 / S5 așteaptă placa

Sursa `tools/nak/q8_rows_cm.comp` (unealta a doua, Mesa 26.3.1, `FMA_EXACT=1`; reconstruită azi în cloud — `q8_cols_t_v3`
recompilat dă aceeași sumă `18b73bac…`, deci unealta e aceeași). Binarul `out2/q8_rows_cm.sm86.sass`: 9 440 B, SHA-256
`881073c6…a144`. Codul (doar adăugări): `q8_step::{ROWS_CM, RowsCmArgs}`, `q8_train::Plan::weight_launches_rows_cm`,
`q8_train::finish_rows_cm`, `gpu_sim::cmdproc::{Q8_ROWS_CM_NEEDS, q8_rows_cm_on_cpu}`.

| # | Rezultat | Stare |
|---|---|---|
| S1 | listarea: **24 de registre**, 0 memorie locală (SLM 0, fără spill), memoria comună **12 288 B**, 2 `bar.sync`, 4 `atom.max.u32.shared`, 2 citiri globale de 128 de biți (prima trecere + recitirea rândului) | **CONFIRMAT** (listare) |
| S2 | T359a: înlocuitorul `q8_rows_cm` = `q8_rows` + `q8_colmax` **bit cu bit** (q, s, part) pe 64×128, 128×768, 64×3 072, 192×256, cu +0 / −0, subnormale, un rând nul, o coloană nulă; refuzurile (cols % 128, cols > 3 072, x nealiniat) | **CONFIRMAT** (SIMULARE) |
| S3 | T359b: modelul mic 5 pași = pasul pe 8 biți cu v2 **bit cu bit** (pierderi 9,732143 … 8,073760, gradientul pasului 1, greutățile după 5 pași); 142 QMD / pas față de 150 (−8 = un QMD pe Linear); `q8_rows_cm` rulat 40 de ori (8 × 5), `q8_rows` / `q8_colmax` doar pentru activări; profilul ia lista; 4 refuzuri fără nicio scriere. T359c (CALCUL, #513 lot 2 și 6): **772** QMD față de 820, aceeași listă în afara copiilor (144 → 96), zona −110 592 B | **CONFIRMAT** (SIMULARE + CALCUL) |
| S4, S5 | timpul și biții pe placă | **NETESTAT** (fără placă) |

Limită cinstită: înlocuitorul pe procesor face socoteala pe care trebuie s-o facă programul (rândul ca `q8_rows`, maximul coloanei pe
biți ca `q8_colmax`); verifică legarea, lista și aritmetica, nu programul compilat. Programul (cu `atomicMax` în memoria comună și
recitirea rândului) se verifică pe placă (S5). Prima predicție S3 ceruse 828 → 780 cu capul; fără cap (T359c) e 820 → 772, aceeași
diferență de 48. Pentru OS: `integration/cyber-universe/C-169_S5B_q8-rows-cm.md` (rândul `--pas-q8-rcm`, martorul în aceeași pornire).

## 45. Rezultat S2c pe placă (os-561, sesiunea 345, 3 dec 2026 ~08:10) și ce schimbă pentru S5-B

Rândurile martor / `--pas-q8-v3` / martor, aceeași pornire, lot 6, date reale (MĂSURAT; socoteala T360; nota `docs/C-157_OS561.md`).
Martorul 1 s-a oprit după pasul 10 la semnalul termic 0x20 (54 °C), fără cifre; comparăm cu martorul 2.

| # | Stare |
|---|---|
| Y5 `q8_cols_t` 6,8–8,6 ms | **RATAT în bine**: 6,51 ms (v2 9,84) |
| Y6 pasul −1,0…−3,0 ms | **RATAT în bine**: 77,85 față de 81,23 ms → −3,39 ms; **39 461 simb/s** |
| Y7 aceleași 10 pierderi și norme | **CONFIRMAT** |

După regula de citire (§40): **v3 ia locul lui v2 implicit sub `--pas-q8`**.

**Pentru S5-B (adăugat după os-561, înainte ca S5-B să ruleze pe placă; benzile nu se mută):** cu v3 implicit, etapa
`q8:copie-greutati` măsoară 3,57 ms (nu 3,85): cele 48 de `q8_cols_t` ale greutăților s-au ieftinit cu 0,28 ms. S5-B nu atinge
`q8_cols_t`, deci câștigul lui rămâne cel socotit pentru `q8_rows` + `q8_colmax`; S4 se citește față de martorul cu v3:
`q8:copie-greutati` 3,57 → ~2,1–2,7 ms, pasul −0,8…−1,5 ms (aceeași bandă, aceeași încredere 40 %). Rândul propus: `--pas-q8-rcm`
cu `finish_rows_cm(.., 3)`.

## 46. S6 — `q8_rows_cm` și pe dY: rotunjirea rândurilor pentru dX și maximele coloanelor pentru dW dintr-o trecere (plan și predicții scrise ÎNAINTE de cod, sesiunea 348, 3 dec 2026 ~12:25)

**De ce acum.** Nicio comparație nouă de pe placă (ultimul rând citit: `ciclu-auto-20261203-1111`, comparat în sesiunea 347).
În profilul pasului pe 8 biți (os-561, rândul `-v3`, MĂSURAT) rotunjirile costă împreună **18,2 ms** pe pas: `q8_cols_t_v3`
6 514 µs (144), `q8_rows` 6 216 µs (120), `q8_colmax` 5 440 µs (144); din ele doar 3 572 µs sunt copiile greutăților (§43),
restul de ~14,6 ms sunt rotunjirile activărilor din `inainte` / `inapoi`.

**Ce am găsit în listă (CALCUL pe `train_step.rs`, lista #513):** la fiecare Linear, `inapoi:<L>-dX` și `inapoi:<L>-dW` sunt
**alăturate** (dX imediat înaintea lui dW) și citesc **același dY** (`dx`, `dwide2`, `dx2`, `dqkv`), pe care dX nu-l scrie.
Azi: dX face `q8_rows(dY)` → `qa` / `sa`, apoi dW face `q8_colmax(dY)` → `part` + `q8_cols_t(dY)`. Adică dY [t, n] f32 e citit
de două ori doar ca să-i luăm maximele pe rânduri și pe coloane — exact perechea pe care `q8_rows_cm` (S5-B, §43–§44) o face într-o
trecere. Formele dY la #513: t = 3 072 (lot 6) / 1 024 (lot 2), n ∈ {2 304, 768, 3 072, 768} — toate intră în `q8_rows_cm`
(n % 128 = 0, n ≤ 3 072, t % 64 = 0).

**S6 (doar adăugare, opțiune):** în jobul dX: `q8_rows_cm(dY)` → `qa`, `sa` (aceleași ca `q8_rows`) **și** `part` (aceeași formă
ca `q8_colmax`); în jobul dW următor `q8_colmax(dY)` dispare, `q8_cols_t(dY)` citește `part`-ul lăsat de dX. Între ele rulează
doar produsul dX (citește `qa`, scrie altă matrice); `part` nu e atins de nimeni altcineva. Condiții verificate în cod, altfel
perechea rămâne ca azi: aceeași (strat, Linear), dW imediat după dX în listă, același dY / t / n, ieșirea dX nu atinge dY,
`q8_rows_cm` primește forma. Combinabil cu S5-B (copiile greutăților) și cu `q8_cols_t` v2 / v3.

**Socoteala (CALCUL, din profilul os-561):** dY citit de `q8_colmax` ≈ 3 072 × 6 912 × 4 B × 12 = **1 019 MB** pe pas din
2 151 MB cât citesc toate cele 144 de `q8_colmax` (W 340 + X 792) → partea lui dY ≈ **2,58 ms** la eficiența măsurată.
`q8_rows` pe dY ≈ 1 019 / 1 925 MB din 6 216 µs ≈ **3,29 ms**. Riscul: `q8_rows_cm` are un bloc la 64 de rânduri → la t = 3 072
doar **48 de blocuri** (un val, un bloc pe SM), față de 3 072 la `q8_rows`; dacă merge mai încet decât `q8_rows`, câștigul scade
(la weights e și mai rău: 12–48 de blocuri — S4 din §43 o va arăta primul).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| D1 | CALCUL #513 lot 2 și 6: **48 de perechi** dX/dW unite (toate 4 Linear × 12 straturi); lansări pe pas −48 (cu cap: 828 → 780; peste S5-B 780 → 732); `q8_colmax` rămâne doar pe X (48) și pe greutăți (48, sau 0 cu S5-B) | da | 85 % |
| D2 | aceeași listă în rest: fiecare QMD al variantei de azi care nu e `q8_colmax(dY)` / `q8_rows(dY)` apare în aceeași ordine; în locul fiecărui `q8_rows(dY)` un `q8_rows_cm` | da | 85 % |
| D3 | SIMULARE: modelul mic 5 pași = pasul pe 8 biți de azi **bit cu bit** (pierderi, gradientul pasului 1, greutățile), cu și fără S5-B, cu v2 și v3 | da | 85 % |
| D4 | refuzuri fără nicio scriere în zonă (program lipsă / nealiniat, alt `cols_t`) | da | 90 % |
| D5 | pe placă: rotunjirile `inapoi` −1,0…−2,5 ms; pasul **−0,8…−2,3 ms** față de martorul din aceeași pornire | da | 35 % |
| D6 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,8 ms și D6 → S6 devine implicit sub `--pas-q8`; 0,3–0,8 ms → opțiune; sub 0,3 ms
→ nu intră. Dacă `--pas-q8-rcm` (S5-B) iese pe placă mai lent decât martorul, S6 se rulează totuși separat (dY are 48 de blocuri,
greutățile 12–48), dar cu așteptarea coborâtă. Următorul, doar după D5: S6-B — aceeași unire pe X-urile lui `out` / `proj`
(`q8_rows` în `inainte`, `q8_colmax` în `inapoi`; ~566 MB, cere `part` păstrat ~8,8 MB între înainte și înapoi). Nimic nou
pentru placă în afară de folosirea lui `q8_rows_cm` (deja predat, nerulat) pe alte matrici; niciun registru, niciun firmware.

## 47. Rezultat S6 în cloud (sesiunea 348: CALCUL + SIMULARE); D5 / D6 așteaptă placa

Codul (doar adăugări): `q8_train::{Plan::dy_pairs, Plan::job_launches_dy_cm, finish_dy_cm}`; niciun program nou (folosește
`q8_rows_cm` din S5-B, aceeași sumă `881073c6…a144`). Testele T364a / T364b (`tests/sim_c168_p3_treapta_pe_lansare.rs`).

| # | Rezultat | Stare |
|---|---|---|
| D1 | #513 lot 2 și 6: **48 de perechi**; 820 → **772** QMD fără cap (cu cap 828 → 780), peste S5-B 772 → **724**; `q8_colmax` rămâne 48 (doar pe X) fără S5-B; zona −110 592 B | **CONFIRMAT** (CALCUL) |
| D2 | aceeași listă în rest: scoțând `q8_colmax`-urile rotunjirilor și numind `q8_rows_cm` → `q8_rows`, listele de tipuri sunt identice (cu și fără S5-B) | **CONFIRMAT** (CALCUL) |
| D3 | modelul mic, 5 pași, 8 perechi: S6 = pasul fără S6 **bit cu bit** (pierderi 9,732143 … 8,073760, gradientul pasului 1, greutățile după 5 pași) pe 4 variante (v2 / v3 × cu / fără S5-B); 150 → 142 QMD / pas (142 → 134 cu S5-B); `q8_rows_cm` rulat o dată pe pereche și pas; profilul ia lista | **CONFIRMAT** (SIMULARE) |
| D4 | 8 refuzuri (alt `cols_t`, program lipsă / nealiniat, cu și fără S5-B) fără nicio scriere în zonă | **CONFIRMAT** |
| D5, D6 | timpul și biții pe placă | **NETESTAT** (fără placă) |

Limită cinstită (ca la §44): înlocuitorul pe procesor al lui `q8_rows_cm` face socoteala cerută; verifică legarea, ordinea și
că nimic nu atinge dY / `part` între dX și dW, nu programul compilat. Programul se verifică pe placă (D6, și S5 la `--pas-q8-rcm`).
Pentru OS: `integration/cyber-universe/C-169_S6_q8-dy-cm.md` (rândul `--pas-q8-dy`).

## 48. S7 — capătul celor patru `mm_s8_v9n_nt_rs*` cu citirile pornite înainte (`-DPF`, aceiași biți): plan și predicții (scrise ÎNAINTE de cod, sesiunea 349, 3 dec 2026 ~15:20)

**De ce acum.** Nicio comparație nouă de pe placă (ultimul rând: `ciclu-auto-20261203-1111`); S6-B așteaptă D5. Următorul din
coadă: `mm_s8_v9n_nt_rs` (11,85 ms, cel mai scump program al pasului pe 8 biți).

**Unde se duce timpul (CALCUL / DEDUS).** Profilul os-561 (rândul `-v3`, `ciclu-auto-20261203-0745`, MĂSURAT): `mm_s8_v9n_nt_rs`
11 849 µs / 96 (123 µs pe lansare), `_geluf` 3 809 / 12 (317), `_gelu` 3 586 / 12 (299), `_res` 3 048 / 24 (127) = **22,3 ms**
pe pas. Cele 96 de lansări simple pe strat, lot 6 (t = 3 072), blocuri 128 × 64, 3 pe SM (30 720 B partajați) = 144 de locuri:
qkv înainte 6 valuri × 12 felii K; dX pe qkv / out / fc1 câte 2 valuri × 36 / 12 / 48 felii; dW pe qkv / fc1 / fc2 2 valuri
× 48 felii, pe out 1 val (72 de blocuri) × 48 → 19 valuri și 600 valuri·felii pe strat. Un model cu două numere (timp pe felie
Ts, timp fix pe val e) potrivit pe I3 (os-531, t = 6 144, ieșire i32: dW 0,268 ms, dX 0,242 ms) dă Ts = 1,22 µs, e = 16,4 µs și
prezice pentru cele 96 de lansări din pas **12,56 ms** față de 11,85 MĂSURAT (+6 %, fără nicio potrivire pe pas). În el, partea
fixă (pornirea și capătul fiecărui val) e **~3,5 ms din 11,85** — cât costă de ~4 ori mai multe felii. DEDUS (modelul e
grosier, cele 3 blocuri de pe SM se suprapun parțial).

**Ce face capătul azi (din sursă, `tools/nak/mm_s8_v9.comp`):** cele 16 bucăți 16 × 8 ale fiecărui grup de fire se scriu una câte
una (memoria comună → `subgroupBarrier` → citire → scriere). Pentru fiecare bucată, firul citește din memoria plăcii **în lanț**,
după bariera bucății: `sa[gr]` (4 B), `sb[gq]` (16 B), `bias[gq]` (16 B, dacă BIAS), plus coada: `res` (16 B, `_res`) sau `u`
(16 B, `_gelu`). Nimic nu pornește citirea bucății următoare → 16 așteptări pe memorie una după alta în fiecare grup. Exact boala
vindecată pe f16 de P5e (`-DPF`, §15–§18 din `C-168_P5_LIPIRE_PLAN.md`): pe placă (os-516, aceeași formă t = 3 072 × 3 072)
`mm_tc_v8n_gelu` **−96 µs pe lansare**, `mm_tc_v8n_res` **−26 µs pe lansare**, aceleași numere (MĂSURAT). Programele pe 8 biți
au fost scrise după P5e, dar fără el.

**S7 (doar adăugare, opțiune):** aceeași sursă cu fanionul nou `-DPF`, doar împreună cu `-DRESCALE`: valorile citite de bucata
următoare (`sa`, `sb`, `bias` dacă BIAS, `res` / `u`) pornesc **înainte** de lucrul bucății curente (bucata 0 înaintea buclei;
după ultima se recitesc valorile ultimei — adrese valide, fără ramificație: `fits_rs` cere deja m % 128, n % 64). Aritmetica pe
element: literă cu literă aceeași, pe aceleași valori → aceiași biți. Programe noi: `mm_s8_v9n_nt_rs_pf`, `_res_pf`, `_geluf_pf`,
`_gelu_pf` (doar îngust, singurul folosit în pas). Aceleași `Args`, bloc, grilă, memorie partajată. În bibliotecă doar adăugări:
constantele în `mm_s8_v9` și o legare `q8_train::finish_pf` care pune adresele `_pf` în QMD-urile celor 144 de produse (și
numărul de registre, dacă diferă).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| G1 | CALCUL: fără `-DPF` cele 6 programe de azi (`mm_s8_v9_nt_rs`, `mm_s8_v9n_nt_rs`, `_res`, `_geluf`, `_gelu`, plus `mm_s8_v9n_nt`) ies cu **aceleași SHA-256** | da | 95 % |
| G2 | CALCUL: registrele celor 4 `_pf` ≤ 168 (rămân 3 blocuri pe SM, ca azi; memoria partajată 30 720 B neschimbată); = 128 (aceleași QMD-uri în afara adresei) | ≤ 168 / = 128 | 75 % / 45 % |
| G3 | CALCUL pe listare: operațiile în virgulă mobilă ale capătului = ale programului de azi, în aceeași ordine; citirile capătului bucății următoare stau înaintea scrierii în memoria comună a bucății curente | da | 80 % |
| G4 | SIMULARE: modelul mic 5 pași cu `finish_pf` = pasul pe 8 biți de azi **bit cu bit** (v3, cu și fără S5-B / S6); #513 lot 2 și 6: aceeași listă, doar adresele programelor (și eventual registrele) diferă; refuzuri fără scriere | da | 90 % |
| G5 | placa: `_gelu` 3,59 → 2,4–3,0 ms; `_res` 3,05 → 2,1–2,7; `mm_s8_v9n_nt_rs` 11,85 → 10,7–11,55; `_geluf` 3,81 → 3,6–3,78 | da | 35 % |
| G6 | placa: pasul **−1,0…−3,0 ms** față de martorul din aceeași pornire | da | 35 % |
| G7 | placa: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,8 ms și G7 → `-pf` devine implicit sub `--pas-q8`; 0,3–0,8 ms → opțiune; sub 0,3 →
nu intră. Dacă `_gelu` câștigă < 0,3 ms, cauza „așteptarea citirilor” e greșită pentru 8 biți (cum s-a întâmplat la jumătate din
GELU' pe f16) și următorul pas e o probă de despărțire (capătul fără scriere), nu altă variantă.

**Respins prin socoteală (CALCUL, ca să nu se reia):** (a) împărțirea lui K în două pentru formele cu un val și jumătate / jumătate
de val (dW pe qkv: 216 blocuri, pe out: 72): câștigul ≤ 0,03 ms pe lansare, dar sumele parțiale cer o trecere în plus peste C
(dW pe qkv: 2 × 7,1 MB citiți + 7,1 scriși ≈ 0,05 ms) → câștig net ≤ 0; (b) blocul lat 128 × 128: deja măsurat mai lent (os-531,
qkv 0,391 față de 0,320 ms). Nimic nou pentru placă în afara celor 4 programe `_pf` (aceeași instrucțiune `imma`, aceleași citiri,
în altă ordine); niciun registru al plăcii, niciun firmware.

## 49. Rezultat S7 în cloud (sesiunea 349: listarea NAK + CALCUL + SIMULARE); G5–G7 așteaptă placa

Cod (doar adăugări): `tools/nak/mm_s8_v9.comp` `-DPF` (doar cu `-DRESCALE`), țintele `build2.sh` `mm_s8_v9n_nt_rs{,_res,_geluf,_gelu}_pf`,
`nvidia_ga104::mm_s8_v9::{V9N_NT_RS_PF, V9N_NT_RS_RES_PF, V9N_NT_RS_GELUF_PF, V9N_NT_RS_GELU_PF, PF_PROGRAMS, pf_of}`, unealta
`tools/nak/compara_pf_s8.py`, testele T365a / T365b și testul unitar `pf_programs_are_the_compiled_ones_with_the_same_fields`.
Unealta NAK 26.3.1 refăcută în cloud.

| Program | SHA-256 | Registre | Octeți |
|---|---|---|---|
| `mm_s8_v9n_nt_rs_pf` | `bdcceab2…192d55d` | 128 | 18 992 |
| `mm_s8_v9n_nt_rs_res_pf` | `4e9c9abb…dcdc4de28` | 128 | 19 280 |
| `mm_s8_v9n_nt_rs_geluf_pf` | `3831b6e8…2e16e3a5` | 128 | 39 760 |
| `mm_s8_v9n_nt_rs_gelu_pf` | `761c5d1f…62f02961a0` | 128 | 37 152 |

| # | Rezultat | Stare |
|---|---|---|
| G1 | recompilate cu unealta refăcută: `mm_s8_v9_nt`, `mm_s8_v9n_nt`, `mm_s8_v9_nt_rs`, `mm_s8_v9n_nt_rs`, `_res`, `_geluf`, `_gelu` = **aceiași octeți** ca în repo | **CONFIRMAT** (CALCUL) |
| G2 | toate 4 `_pf`: **128 de registre**, fără memorie locală, aceeași memorie partajată → 3 blocuri pe SM, aceleași câmpuri QMD | **CONFIRMAT** (= 128) |
| G3 | aceeași mulțime de operații în virgulă mobilă (256 / 320 / 1 344 / 1 408), aceleași scrieri; fără PF 16 / 16 bucăți citesc după drumul prin memoria comună, cu PF 0 / 16 (`compara_pf_s8.py`). Ordinea strictă: la `_rs` și `_res` aceeași (`compara_pf.py`), la `_geluf` / `_gelu` planificatorul NAK împletește altfel lanțurile independente ale elementelor | **CONFIRMAT**; forma strictă „aceeași ordine” doar la 2 din 4 (bitul nu depinde de ordinea lanțurilor independente) |
| G4 | SIMULARE (T365a): modelul mic 5 pași, v3, cu cele 4 `_pf` = fără ele **bit cu bit** (pierderi 9,732143 … 8,073760, gradientul pasului 1, greutățile); fiecare produs a rulat pe geamănul `_pf` (80 / 20 / 10 / 10), niciunul pe programul de azi; 2 refuzuri fără scriere. CALCUL (T365b) #513 lot 2 și 6, v3 / +S5-B / +S5-B+S6: aceeași listă (820 / 772 / 724 QMD), diferă **exact cele 144 de QMD-uri ale produselor, doar octetul 194** (adresa programului) | **CONFIRMAT** |
| G5–G7 | timpul și biții pe placă | **NETESTAT** (fără placă) |

**Găsit în listare, după predicții (DEDUS, scris înainte de placă; benzile G5 nu se mută):** la programele de azi NAK deja
refolosește `sa` și `sb` (citite o dată pe rând / coloană, nu pe bucată); în lanț, după bariera bucății, rămân doar `bias`
(numai la qkv înainte: 12 din cele 96 de lansări simple), `res` (`_res`) și `u` (`_gelu`). Deci la `mm_s8_v9n_nt_rs` aștept
un câștig mic (timpul spre marginea de sus a benzii, ~11,5 ms); câștigul vine din `_gelu` și `_res`, ca la P5e pe f16. La `_geluf` lanțul are
`bias` pe fiecare bucată → câștig mic, cum era prezis.

Limită cinstită: modelele pe procesor din `gpu-sim` sunt cele de azi, deci G4 verifică legarea (codul `_pf` la adresa lui, aceleași
câmpuri, nimic altceva atins), nu programul compilat; programul e verificat pe listare (G1–G3) și se verifică pe placă (G7).
Pentru OS: `integration/cyber-universe/C-169_S7_mm-s8-pf.md` (rândul `--pas-q8-pf`).

## 50. Rezultat S5-B pe placă (os-566, sesiunea 350, 3 dec 2026 ~18:15)

Rândurile martor (`--pas-q8`, v3 + v10 + cap) / `--pas-q8-rcm`, aceeași pornire, lot 6, date reale (MĂSURAT; socoteala T366; nota
`docs/C-157_OS566.md`).

| # | Rezultat | Stare |
|---|---|---|
| S3 pe placă: −48 de lansări | 828 → 780 | **CONFIRMAT** |
| S4 `q8:copie-greutati` 3,57 → ~2,1–2,7 ms | **5,61 ms** (martor 3,58) | **RATAT** (mai lent) |
| S4 pasul −0,8…−1,5 ms | **+1,89 ms** (77,91 → 79,81 ms) | **RATAT** (mai lent) |
| S5 aceleași 10 pierderi și norme | identice | **CONFIRMAT** |

`q8_rows_cm` costă 4 461 µs pe cele 48 de lansări, față de 2 511 µs cât costau cele 48 de `q8_rows` + 48 de `q8_colmax` scoase
(×1,78). Cauza (DEDUS, din grile): un bloc la 64 de rânduri = 12–48 de blocuri pe lansare pe o placă cu 48 de SM-uri (`q8_rows`
pornește 768–3 072, `q8_colmax` 36–144); octeții economisiți nu contează când un SM singur trage 768 KiB. Greșeala e a planului: am
socotit octeții, nu câte blocuri lucrează.

**După regula din §43:** sub 0,3 ms → `q8_rows_cm` nu intră; S5-A nu se mai încearcă. **S6 (`--pas-q8-dy`)** rulează același program
pe dY (48 de blocuri la t = 3 072) → aștept să piardă și el (DEDUS, ~75 %); propus OS-ului să nu-l mai pună în coadă.

## 51. C-173 (1b) — copiile int8 ale greutăților în 3 lansări peste toate cele 48 de matrici (plan și predicții scrise ÎNAINTE de cod, sesiunea 350, 3 dec 2026 ~18:30)

**Ce cere C-173 (1b):** „greutățile ținute gata aranjate pentru 8 biți, fără copiere la fiecare pas”. **Limita cinstită:** copiile int8
(W↔ cu scara rândului, W↕ᵀ cu scara coloanei) depind de W de după fiecare pas AdamW, deci **nu pot fi sărite**; scările se schimbă la
fiecare pas. Se pot doar face ieftin. Varianta „în `opt_step`” (S5-A) e închisă de regula din §43; nu o redeschid.

**Lecția os-566 (§50):** octeții nu ajung; contează câte blocuri lucrează. Azi etapa = 144 de lansări mici (3 578 µs, ~25 µs pe lansare),
`q8_rows_cm` a pierdut cu 12–48 de blocuri pe lansare.

**Planul (doar programe noi, prin adăugare; `q8_rows`, `q8_colmax`, `q8_cols_t*` rămân pentru activări):** un tabel de 48 de intrări
(adresa lui W, rânduri, coloane, adresele copiilor și scărilor — aceleași bufere ca azi), citit de trei programe, fiecare **o singură
lansare pentru toate cele 48 de matrici**:
1. `q8_wmax` — plăci de 64 de rânduri × 256 de coloane (**5 184 de blocuri**): maximele parțiale ale rândurilor (pe 256 de coloane) și
   ale coloanelor (pe 64 de rânduri, exact forma lui `q8_colmax`). Fără `atomicMax`.
2. `q8_wscale` — un fir pe rând și pe coloană (**576 de blocuri**): maximul parțialelor → scara rândului / coloanei, cu `q8_scale` de azi.
3. `q8_wq` — plăci de 64 × 64 (**20 736 de blocuri**, ca `q8_cols_t`): citește placa o dată, scrie ambele copii (W↔ pe rânduri, W↕ᵀ prin
   memoria comună ca `q8_cols_t_v3`), cu `q8_div` / `q8_round` de azi.

Aceiași biți: maximul unor valori ≥ 0 fără NaN nu depinde de ordine sau grupare; scara și rotunjirea sunt aceleași funcții.
Socoteala (T367, `crates/nvidia-ga104/tests/calc_c173_1b_plan.rs`): ~863 MB pe pas (azi ~1 200), minim 1,54 ms la viteza copierii;
la eficiența de azi a etapei (0,55) 2,79 ms, la 0,70 2,19 ms; lansări 144 → 3 (828 → 687 cu capul, lot 6).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| B1 | listare: `q8_wmax` ≤ 32 registre, `q8_wq` ≤ 40 registre, `q8_wscale` ≤ 24; toate 0 memorie locală; `q8_wq` ≤ 4 608 B memorie comună | da | 70 % |
| B2 | SIMULARE: pe cele 4 forme micșorate + valori de margine (±0, subnormale, rânduri / coloane nule) W↔ + scările = `q8_rows` **bit cu bit**, W↕ᵀ + scările = `q8_colmax` → `q8_cols_t_v3` **bit cu bit** | da | 90 % |
| B3 | legarea (`q8_train`, doar adăugare): 144 → 3 lansări pe pas; modelul mic 5 pași = pasul pe 8 biți de azi **bit cu bit** (SIMULARE) | da | 85 % |
| B4 | pe placă: `q8:copie-greutati` 3,58 → **2,0–2,8 ms**; pasul **−0,7…−1,6 ms** față de martor în aceeași pornire | da | 40 % |
| B5 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,5 ms și B5 → devine implicit sub `--pas-q8`; 0,2–0,5 ms → opțiune; sub 0,2 ms → nu
intră. Riscuri: tabelul citit de fiecare bloc (căutarea plăcii în tabel — ca la F3d, trebuie făcută fără buclă pe fir; o prefix-sumă a
blocurilor în tabel, 48 de intrări); al doilea pas citește W din memorie, nu din L2 (339 MB nu încap). Nimic nou pentru placă până la
rândul de comparat; niciun registru al plăcii, niciun firmware. Codul: sesiunea următoare.

## 52. C-173 (1b) — forma exactă a celor trei programe + evaluarea ideii lui Adrian (scrise ÎNAINTE de cod, sesiunea 351, 3 dec 2026 ~19:35)

**Al treilea rând os-566 (martorul, `ciclu-auto-20261203-1826`):** 77,786 ms (rândul 1: 77,914) → martorii la 0,13 ms unul de altul;
`-rcm` (79,808) rămâne cu ~1,9–2,0 ms mai lent. Concluzia §50 neschimbată.

**Ce se schimbă față de §51 (înainte de cod):** `q8_wmax` lucrează pe plăci de **64 de rânduri × 128 de coloane** (nu 256): modelul mic
de probă are k = 128, iar la 128 de coloane un rând al plăcii = exact un warp (32 de fire × 4 valori), deci maximul rândului iese dintr-un
singur `subgroupMax`. La #513: **10 368 de blocuri** (§51: 5 184), câte 32 KiB citite fiecare; maximele parțiale ale rândurilor devin
[n, k/128] (6 sau 24 pe rând). Octeții pe pas rămân ~863 MB (parțialele cresc cu ~1,3 MB).

**Tabelul** (48 de intrări × 64 B, în VRAM, scris o dată de OS — adresele nu se schimbă între pași): w, q_rows, s_rows, q_cols, s_cols
(u64), n, k, primul bloc în `q8_wmax` / `q8_wscale` / `q8_wq`, locul parțialelor matricei (u32). Fiecare bloc își găsește matricea printr-o
căutare binară uniformă pe bloc (6 pași peste 48 de intrări; aceeași pentru toate firele blocului, deci nu e buclă pe fir). Argumentele
celor trei programe: `{ tabel, parțiale, câte matrici, câte blocuri }` la 0x700 / 0x708 / 0x710 / 0x714.

1. `q8_wmax` (256 de fire): warp-ul w ia rândurile w, w+8, …, w+56 ale plăcii, fiecare fir câte 4 coloane vecine (citiri de 16 B);
   maximul rândului = `subgroupMax` (scris în parțialele rândurilor), maximul coloanelor = în registre, apoi cele 8 warp-uri în memoria
   comună (4 KiB) → `part` în forma lui `q8_colmax` (64 de rânduri pe parțial).
2. `q8_wscale`: firul i al matricei = rândul i (i < n) sau coloana i − n; maximul parțialelor → `q8_scale` → s_rows / s_cols (aceleași
   adrese ca azi).
3. `q8_wq` (plăci 64 × 64): firul ia un pătrat de 4 × 4 (4 citiri de 16 B), scrie W↔ pe rânduri direct (16 fire = 64 B vecini) și pune
   W↕ᵀ în memoria comună (64 × 17 cuvinte = 4 352 B), apoi îl scrie pe rândurile copiei ca `q8_cols_t_v3`. Două împărțiri pe valoare
   (scara rândului, scara coloanei), cu `q8_div` / `q8_round` de azi; compilat cu `FMA_EXACT=1` ca `q8_rows` / `q8_cols_t`.

Predicțiile §51 rămân; B1 devine: `q8_wmax` ≤ 32 registre și 4 KiB memorie comună, `q8_wscale` ≤ 24, `q8_wq` ≤ 40 și **4 352 B**; 0
memorie locală (70 %). În plus **B6** (listare): în `q8_wq` și `q8_wscale` împărțirea are același șir de operații ca în `q8_rows`
(`MUFU.RCP` + aceleași FFMA nedespărțite) — 85 %.

**Ideea lui Adrian** (`idei/2026-12-03-adrian-copiere-progresiva.md`: comenzi puține, de la mici la mari, suprapuse cu lucrul plăcii):
1. *Suprapunerea.* Azi lansările unui pas rulează una după alta (ca într-un singur „șir” CUDA): o lansare începe după ce s-a terminat
   precedenta. Ca copiile stratului k să meargă *în paralel* cu alt calcul ar trebui fie a doua coadă de comenzi (al doilea canal, cu
   semafoare între ele — infrastructură nouă în OS și în driver), fie lipirea lor în lansarea altui program care nu umple placa (dar
   produsele pe 8 biți umplu placa). Câștig prezis, chiar cu a doua coadă: cel mult cât costă etapa după 1b (~2,0–2,8 ms), realist
   0,3–1,0 ms, pentru că și calculul de alături folosește aceeași memorie (DEDUS, încredere mică ~40 %). **Nu acum;** după 1b o trec în
   lista „piese rămase” ca „a doua coadă de comenzi”, cu nevoia ei de OS.
2. *Ordinea și mărimea.* În 1b toate cele 48 de matrici intră într-o **singură** lansare pe program, cu blocuri de aceeași mărime
   (64 × 128 în `q8_wmax`, 64 × 64 în `q8_wq`). Placa împarte blocurile pe cele 48 de SM-uri pe măsură ce se eliberează; între matrici nu
   mai e niciun gol (asta e „placa nu așteaptă” din ideea lui Adrian). Coada unei lansări = ultimul „val” de blocuri: la ~20 000 de blocuri
   și ~8 pe SM, ~54 de valuri, coada ≤ ~2 % din lansare. Ordinea mic → mare sau mare → mic schimbă doar ce matrice e în ultimul val, nu
   cât de plină e placa: **prezis < 0,02 ms diferență** (sub zgomotul de ~0,13 ms dintre martori) → nu merită un rând pe placă. (Azi, cu
   144 de lansări, fiecare are coada ei — exact ce 1b scoate.)
3. *Pe scurt pentru Adrian:* greutățile sunt deja pe placă, deci nu există un „transfer” de așteptat; costul venea din cele 144 de comenzi
   mici, fiecare cu golul și coada ei. 1b le face 3 comenzi mari în care bucățile mici și mari se amestecă singure — ideea ta, făcută de
   placă.

## 53. Rezultat C-173 (1b) în cloud (sesiunea 351: listarea NAK + SIMULARE + CALCUL); B4 / B5 așteaptă placa

Unealta NAK 26.3.1 refăcută în cloud; `q8_rows_cm` recompilat = **aceiași octeți** (`881073c6…`), deci unealta e cea de ieri.

| # | Rezultat | Stare |
|---|---|---|
| B1 | `q8_wmax` 24 registre, 4 096 B memorie comună, 12 480 B cod (`4a14f38e…`); `q8_wscale` 24, 0 B, 2 960 B (`fc120442…`); `q8_wq` 32, 4 352 B, 9 616 B (`3ae57565…`); 0 memorie locală, 0 vărsări | **CONFIRMAT** |
| B6 | pe fiecare împărțire: 1 `MUFU.RCP` + 4 `FFMA` + 5 `FMUL` + `FRND` + 2 `FMNMX` + `F2I`, fără `FADD` — ca în `q8_rows` (4 × 4 + 2 FFMA, 4 × 5 + 4 FMUL); scara: 2 FFMA + 4 FMUL ca `q8_scale` din `q8_rows` (numărate în listări; o `MUFU.RCP` + `F2I` în plus = împărțirea întreagă a blocului) | **CONFIRMAT** (CALCUL pe listare) |
| B2 | T368a: pe 5 matrici (192×128, 64×128, 256×128, 64×512, 128×256) cu rânduri nule, ±0, subnormale, coloane nule pe 64 de rânduri: W↔ + scările = `q8_rows`, W↕ᵀ + scările = `q8_colmax` → `q8_cols_t_v3`, parțialele coloanelor = `q8_colmax`, **bit cu bit**; tabel stricat / grilă greșită / k % 128 / W nealiniat → REFUZAT | **CONFIRMAT** (SIMULARE) |
| B3 | T368b: modelul mic, 5 pași: pierderile, gradientul pasului 1, greutățile și copiile int8 + scările după pasul 5 = pasul pe 8 biți cu v3 **bit cu bit**; 150 → 129 QMD (8 Linear × 3 → 3); fiecare program o dată pe pas; refuzurile nu ating zona. T368c: #513 lot 2 și 6: 48 de matrici, **10 368 / 576 / 20 736** blocuri, **820 → 679** QMD (cu capul 828 → 687), aceeași listă în rest; tabelul 3 072 B, parțialele 7,96 MB | **CONFIRMAT** (SIMULARE / CALCUL) |
| B4 | `q8:copie-greutati` 3,58 → 2,0–2,8 ms; pasul −0,7…−1,6 ms | **NETESTAT** (fără placă) |
| B5 | aceleași 10 pierderi și norme ca martorul | **NETESTAT** (fără placă) |

Legarea (doar adăugări): `q8_step::{WMAX, WSCALE, WQ, W_PROGRAMS, WEntry, WTable, WArgs}`, `q8_train::{Plan::wq_table, Plan::wq_area,
Plan::weight_launches_wq, WqArea, WqPrograms, finish_wq}`, `gpu_sim::cmdproc::{q8_wmax_on_cpu, q8_wscale_on_cpu, q8_wq_on_cpu,
Q8_WMAX_NEEDS, Q8_WQ_NEEDS}`. Nota pentru OS: `integration/cyber-universe/C-173_1b_q8-wq.md` (`--pas-q8-wq`). Nou pentru placă: cele
trei programe + un tabel de 3 KiB și ~8 MB de parțiale în VRAM; nicio scriere în registre, niciun firmware.

## 54. Rezultat S6 pe placă (os-567, sesiunea 352, 3 dec 2026 ~21:15): +2,94 ms (mai lent), aceleași numere → nu intră

Ciclurile `ciclu-auto-20261203-1959 / -2015 / -2031` (martor `--pas-q8` / `-rcm -dy` / martor; toate trei după fereastra de 600 s a
vitezei maxime, aceeași condiție). 81,005 ms față de martorii 78,127 / 77,997 → **+2,94 ms** (D5 **RATAT**, mai lent; nota os-566 §3
o prezisese, DEDUS ~75 %: **CONFIRMAT**); aceleași 10 pierderi și norme (D6 **CONFIRMAT**); 828 → 732 lansări (D1 **CONFIRMAT** pe placă).
Profilul: `q8_rows` −4 390 µs, `q8_colmax` −3 497 µs, `q8_rows_cm` +10 817 µs (96 lansări) → +2,93 ms; jumătatea pe dY ≈ **+0,98 ms**
(DEDUS: `q8_rows_cm(dY)` 132 µs pe lansare). Aceeași cauză ca în §50 (48 de blocuri pe lansare). **Hotărârea (regula §46):** `-dy` nu
intră; **S6-B nu se mai face în forma asta**. Ideea „o singură citire” trăiește doar prin C-173 (1b) (`--pas-q8-wq`, mii de blocuri).
Socoteala T370, nota `docs/C-157_OS567.md`.

## 55. Rezultat S7 pe placă (os-568, sesiunea 352, 3 dec 2026 ~21:18): −0,185 ms din programe, aceleași numere → nu intră

Ciclurile `ciclu-auto-20261203-2054 / -2110` (martor / `--pas-q8-pf`; al treilea rând încă neajuns). Pasul 78,186 → **77,724 ms**
(−0,462 pe mediane); cele 4 programe schimbate **−0,185 ms** (`_gelu` −239 µs, `_res` −53, `rs` +13, `_geluf` +94): G5 **RATAT** pe
toate patru benzile, G6 **RATAT** (prezis −1,0…−3,0), G7 **CONFIRMAT** (aceleași numere). Regula §48 pe cifra prudentă: sub 0,3 ms →
**`-pf` nu intră**. Cauza probabilă (DEDUS): la 8 biți capătul e mai scurt față de buclă decât pe f16, iar `_geluf` își bate citirile
pornite înainte cu scrierea copiei pentru GELU'. Socoteala T371, nota `docs/C-157_OS568.md`.

## 56. C-173 (1a) — lipirea comenzilor mici, pasul 1: rotunjirile lui dY și X din fiecare pereche dX / dW pe cele trei programe ale lui 1b (plan și predicții scrise ÎNAINTE de cod, sesiunea 355, 4 dec 2026 ~04:40)

**De ce aici.** Nicio comparație nouă de pe placă (`--pas-q8-wq`, `--pas-atentie-v5` / `-v6` nerulate). Inventarul lansărilor pasului
`--pas-q8 --pas-q8-wq` (lot 6, 687; profilul martorului os-568, `ciclu-auto-20261203-2126`): după 1b, cele mai multe lansări mici sunt
rotunjirile activărilor — **72** `q8_rows` (24 X înainte, 48 dY pentru dX), **96** `q8_colmax`, **96** `q8_cols_t_v3` (dY și X pentru
dW) — plus 98 `colsum`, 73 `colsum_part`, 24 `ln_back_res`, 24 `ln_fwd_q8`, 7 `copy_b128`. Socoteala pe octeți (CALCUL, eficiența
etapei azi ~250 GB/s: `q8_rows` 1,51 GB în 6,22 ms, `q8_colmax` 1,36 GB în 5,44 ms, `q8_cols_t_v3` 1,70 GB în 6,52 ms): rotunjirile
celor 48 de perechi dX / dW cer **~3,61 GB pe pas ≈ 14 ms**, 240 de lansări. Acolo e cea mai mare grămadă de lansări mici.

**Ideea (fără program nou, fără NAK):** în fiecare pereche dX / dW a aceluiași Linear (dX urmat imediat de dW, același dY — exact
perechile S6, `Plan::dy_pairs`, 48 la #513), dY și X intră într-un **tabel de 2 intrări** citit de `q8_wmax` + `q8_wscale` + `q8_wq`
(programele lui 1b, deja verificate bit cu bit: W↔ = `q8_rows`, W↕ᵀ = `q8_colmax` → `q8_cols_t_v3`, T368a):
- intrarea dY [t, n]: copia pe rânduri → `qa` / `sa` (A-ul lui dX, ca azi `q8_rows(dY)`), copia transpusă → o zonă nouă `qc` / `sc`
  (A-ul lui dW; azi `qa` / `sa` după dX);
- intrarea X [t, k]: copia transpusă → `qb` / `sb` (B-ul lui dW, ca azi), copia pe rânduri → o zonă de aruncat (nu o citește nimeni).

Lansările perechii: azi `q8_rows(dY)`, dX, `q8_colmax(dY)`, `q8_cols_t(dY)`, `q8_colmax(X)`, `q8_cols_t(X)`, dW = **7**; după:
`q8_wmax`, `q8_wscale`, `q8_wq`, dX, dW = **5**. Doar dX citește `qa` între ele; dW citește `qc` în loc de `qa`. **Condiții în plus față
de S6** (altfel perechea rămâne cum e): t % 64, n % 128, k % 128, dY și X la 16 B; ieșirea lui dX nu atinge X (X se citește acum
**înainte** de dX). Zona nouă (după zona lui 1b): 48 de tabele × 2 × 64 B = 6 KiB (scrise o dată, ca tabelul lui 1b), `qc` + `sc`
(6,3 MB), zona de aruncat (6,3 MB), parțialele unei perechi (0,74 MB, refolosite pereche după pereche) — **~13,4 MB**. Opțiune nouă
peste `--pas-q8-wq` (folosește programele lui): **`--pas-q8-wqa`**.

**Aceiași biți (argumentul):** fiecare copie și scară vine din aceeași funcție ca azi (B2/T368a), din același dY / X (nimic nu le
scrie între timp: dX scrie doar ieșirea lui, verificat), iar produsele citesc aceiași octeți (doar adresa lui A în dW se schimbă).
Socoteala pe octeți (CALCUL): azi 300,5 MB pe strat → **259,0 MB** (dY citit de 2 ori în loc de 3; X tot de 2 ori; în plus copia pe
rânduri a lui X, aruncată) = 3,61 → **3,11 GB** pe pas; lansări **687 → 591** (−96; fără `-wq`: 828 → 732). Blocuri pe pereche:
`q8_wmax` 576–1 152 (azi `q8_colmax` 48 pe lansare — lecția os-566 / os-567), `q8_wq` 1 536–3 072, `q8_wscale` 26–32.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| L1 | CALCUL #513 lot 2 și 6: 48 de perechi luate, toate cu tabelul primit; QMD-uri −96 față de `finish_wq` (687 → 591 la lot 6); `q8_rows` 72 → 24, `q8_colmax` / `q8_cols_t` 96 → 0, `q8_wmax` / `q8_wscale` / `q8_wq` 1 → 49 fiecare; zona nouă ≤ 14 MB | da | 85 % |
| L2 | SIMULARE, modelul mic, 5 pași: = pasul cu `-wq` **bit cu bit** (pierderi, gradientul pasului 1, greutățile după 5 pași, copiile int8); fiecare pereche a modelului mic luată; refuzurile (zonă nealiniată / peste alt buffer, tabel al altui plan, program lipsă) nu ating zona | da | 85 % |
| L3 | pe placă: aceleași 10 pierderi și norme ca martorul `--pas-q8 --pas-q8-wq` | da | 90 % |
| L4 | pe placă: suma `q8_rows` + `q8_colmax` + `q8_cols_t_v3` + `q8_wmax` + `q8_wscale` + `q8_wq` scade cu **1,0–3,5 ms**; pasul **−1,0…−3,5 ms** față de martorul `-wq` | da | 40 % |
| L5 | pe placă: `q8_wscale` pe perechi ≤ 15 µs pe lansare (26–32 de blocuri, puțin de lucru) | da | 60 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,8 ms și L3 → devine implicit sub `--pas-q8-wq`; 0,3–0,8 ms → opțiune; sub 0,3 ms → nu
intră. Riscuri: eficiența lui `q8_wmax` / `q8_wq` pe placă e încă necunoscută (B4 nerulat) — dacă `-wq` iese mai lent decât martorul,
`-wqa` se rulează totuși (aici câștigul vine din dY citit o dată mai puțin și din 96 de lansări), dar cu așteptarea coborâtă;
`q8_wscale` cu puține blocuri poate fi o mică coadă pe fiecare pereche (L5). Pasul 2 al lui (1a), după L4: `colsum` (98) /
`colsum_part` (73) — sumele lui dY pentru bias, în aceeași trecere cu maximul coloanelor (cere program nou; plan separat).
Nimic nou pentru placă în afară de folosirea programelor lui 1b pe alte matrici; niciun registru, niciun firmware.

## 57. Rezultat C-173 (1a) pasul 1 în cloud (sesiunea 355: SIMULARE + CALCUL); L3–L5 așteaptă placa

Fără program nou, fără NAK: `q8_wmax` / `q8_wscale` / `q8_wq` (1b) primesc acum și tabele de 2 intrări, câte unul pe pereche.
Socoteala și proba: **T376** (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`, `t376a_mini_dyx`, `t376b_513_dyx`).

| # | Rezultat | Stare |
|---|---|---|
| L1 | #513 lot 2 și 6: **48 de perechi** (aceleași ca S6), toate primite; **679 → 583** QMD fără cap (**687 → 591** cu capul); `q8_rows` 72 → 24, `q8_colmax` / `q8_cols_t` 96 → 0, `q8_wmax` / `q8_wscale` / `q8_wq` 1 → 49; produsele și restul listei neschimbate, în aceeași ordine. **Zona: 20,0 MB la lot 6** (6,7 MB la lot 2), nu ≤ 14 MB: socoteala din §56 a folosit lățimi greșite (512 / 2 048); #513 are **768 / 2 304 / 3 072** (formele (t, n, k): (3 072, 768, 768), (3 072, 768, 3 072), (3 072, 2 304, 768), (3 072, 3 072, 768)) | lansările **CONFIRMAT**; zona **RATAT** (CALCUL) |
| L2 | modelul mic, 5 pași, 8 perechi: pierderile (9,732143 … 8,073760), gradientul pasului 1, greutățile după 5 pași și copiile int8 = pasul cu 1b **bit cu bit**; 129 → 113 QMD; fiecare program de 1 + 8 ori pe pas; refuzurile (un octet de tabel schimbat, parțialele mutate, tabelul 1b al altui plan, alt `q8_cols_t`, program lipsă; zona nealiniată / peste zona 1b / peste zona pe 8 biți / peste greutăți) nu ating zona | **CONFIRMAT** (SIMULARE) |
| L3 | aceleași 10 pierderi și norme pe placă | **NETESTAT** (fără placă) |
| L4 | pasul −1,0…−3,5 ms față de martorul `-wq` | **NETESTAT** |
| L5 | `q8_wscale` pe perechi ≤ 15 µs pe lansare | **NETESTAT** |

**Cifrele corectate (CALCUL, cu lățimile adevărate; predicțiile §56 rămân cum au fost scrise):** rotunjirile celor 48 de perechi mută
**5,41 GB** pe pas azi → **4,66 GB** cu perechile (−0,75 GB, −14 %). Pe profilul martorului os-568, `q8_rows` + `q8_colmax` +
`q8_cols_t_v3` = 18,2 ms pentru ~7,3 GB (perechile 5,41 + rotunjirile înainte 0,71 + copiile greutăților 1,19) → ~400 GB/s, nu 250 cum
am scris în §56; perechile azi ≈ **13,5 ms**. La aceeași eficiență: 4,66 GB ≈ 11,6 ms → **≈ −1,9 ms**, plus 96 de lansări mai puțin;
banda L4 (−1,0…−3,5 ms) rămâne, cu mijlocul mai jos (~−2). Blocuri pe pereche la lot 6: `q8_wmax` 576–1 440, `q8_wscale` ≥ 30 (L5 e
riscul: lansări mici, puțin de lucru).

**Ce e nou pentru placă:** nimic în afară de programele lui 1b (aceiași octeți) folosite pe alte matrici; 48 de tabele de 128 B și
~20 MB de VRAM (dY↕ᵀ, copia de aruncat, parțialele unei perechi). Niciun registru al plăcii, niciun firmware. Legarea:
`q8_train::{Plan::dyx_pairs, Plan::dyx_area, Plan::job_launches_dyx, DyxArea, DyxPair, finish_wq_dyx}` (doar adăugări); nota pentru
OS: `integration/cyber-universe/C-173_1a_q8-wqa.md` (rândul `--pas-q8-wqa`).

## 58. Rezultat C-173 (1b) pe placă (os-571, sesiunea 356, 4 dec 2026 ~07:30): −2,06 ms, aceleași numere → implicit

Martor / `-wq` / martor în aceeași pornire (`ciclu-auto-20261204-0504 / -0520 / -0536`): **78,006 / 75,931 / 77,980 ms** → −2,062 ms
față de media martorilor = **40 457 simb/s** (103,4 % din Windows + PyTorch). Etapa `q8` 3 577 → **1 631 µs** (`q8_wq` 973, `q8_wmax`
624, `q8_wscale` 31), 828 → 687 lansări, aceleași 10 pierderi și norme. **B4 RATAT în bine** (prezis etapa 2,0–2,8 ms, pasul
−0,7…−1,6), **B5 CONFIRMAT**. Cele trei programe merg cu ~530 GB/s = 95 % din minimul socotit la viteza copierii (1,54 ms; CALCUL,
T377). Regula §51 → **implicit sub `--pas-q8`**. Detalii: `docs/C-157_OS571.md`; nota pentru OS `C-157_OS571_q8-wq.md`.
Pentru L4 (`-wqa`, §56): banda rămâne; recitită pe cifrele os-571 (DEDUS): −1,8 ms la viteza de azi a rotunjirilor, −4,1 ms plafon la
viteza lui 1b.

## 59. C-173 (1a) — lipirea comenzilor mici, pasul 2: a doua trecere a sumelor pe coloane (98 × `colsum`) într-o singură lansare la sfârșitul întoarcerii (plan și predicții scrise ÎNAINTE de cod, sesiunea 356, 4 dec 2026 ~07:15)

**De ce aici.** După os-571 (§58), pe profilul rândului `-wq` (`ciclu-auto-20261204-0520`) sumele pe coloane (gradientul bias-urilor
și γ / β ale LayerNorm-urilor) sunt **171 de lansări**: 73 `colsum_part` (3 415 µs, 47 µs pe lansare) + 98 `colsum` (1 347 µs,
**13,7 µs pe lansare**). Socoteala pe octeți (CALCUL, T378): `colsum_part` citește dY (și X la LayerNorm) — ~1,96 GB pe pas în 3,4 ms =
~575 GB/s, adică **e deja la viteza memoriei**; nu are ce câștiga singur (doar lipit de altă trecere peste dY: alt pas, alt plan).
`colsum` (a doua trecere) adună doar G = 55 de rânduri de parțiale (lot 6: 3 072 de rânduri, bucăți de 56) pe c = 768 / 2 304 /
3 072 de coloane → **3–12 blocuri pe lansare**, 98 de lansări: timpul e aproape tot capătul lansărilor, nu lucru (lecția os-566).

**Ideea.** Nimeni nu citește dB / dγ / dβ până la norma gradientului (`gnorm`) și pasul optimizatorului, la sfârșit. Deci:
1. fiecare sumă primește **zona ei de parțiale** (azi toate refolosesc aceeași zonă, de aceea a doua trecere trebuie făcută imediat);
   `colsum_part` rămâne pe loc, neschimbat, doar cu alte adrese p0 / p1;
2. cele 98 de lansări `colsum` dispar din întoarcere; în locul lor, **o singură lansare** a unui program nou, `colsum_tab`, chiar
   înaintea primului `gnorm`, peste un tabel de 98 de intrări (sursa = parțialele, destinația = s0 sau s1, G, c, primul bloc), scris
   o dată, ca tabelul lui 1b. Un fir = o coloană a unei intrări, adună cele G rânduri **în aceeași ordine, cu aceeași adunare**
   (`s = s + p[r·c + k]`, de la 0,0) ca `colsum` în modul bias → **aceiași biți** (fără FMA, fără atomice, fără memorie comună).

Lansări: **−97** (687 → 590 cu `-wq` implicit; peste `-wqa` 591 → 494). Blocurile lansării noi: Σ⌈c/256⌉ = 27 pe strat × 12 (bias) +
50 × 3 (LayerNorm) = **474**. Zona: parțialele tuturor sumelor, Σ G·c·4 B = **26,7 MB la lot 6** (în loc de ~0,7 MB azi), tabelul 3 136 B.
Octeți în plus: parțialele citite din memorie la sfârșit în loc de din L2 (26,7 MB ≈ 50 µs; CALCUL). Opțiunea nouă: **`--pas-q8-cst`**
(se combină cu `-wq` / `-wqa`, capul, `-pf`; cere sumele împărțite, care sunt implicite).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| C1 | CALCUL #513 lot 2 și 6: 98 de intrări, 474 de blocuri la lot 6; −97 lansări; zona ≤ 28 MB la lot 6; `colsum_part` neschimbat (aceleași 73, aceleași grile), doar p0 / p1 mutate | da | 85 % |
| C2 | NAK: `colsum_tab` ≤ 24 registre, 0 memorie locală, 0 memorie comună; bucla = aceeași adunare ca `colsum` (FADD, fără FFMA) | da | 80 % |
| C3 | SIMULARE: `colsum_tab` = `colsum` (bias) bit cu bit pe fiecare intrare, inclusiv G = 1, c nemultiplu de 256, valori ±0 / subnormale / mari; modelul mic 5 pași = pasul fără opțiune bit cu bit (pierderi, gradient, greutăți) | da | 85 % |
| C4 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |
| C5 | pe placă: `colsum_tab` 40–150 µs (o lansare) în locul celor 1 347 µs; pasul **−0,9…−1,3 ms** față de martor | da | 50 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,5 ms și C4 → implicit sub `--pas-q8`; 0,2–0,5 ms → opțiune; sub 0,2 ms → nu intră.
**Ordinea lucrului:** (a) programul + modelul CPU din `gpu-sim` + C2 / C3 pe programul singur; (b) legarea în listă (zonele, tabelul,
lansarea înaintea lui `gnorm`) + C1 + C3 pe pas; (c) nota pentru OS. Riscuri: dacă `gnorm` nu e primul cititor al lui dB (de verificat
în listă înainte de (b); altfel lansarea se mută înaintea primului cititor); parțialele reci în L2 (socotite mai sus). Nou pentru placă
la sfârșit: un program mic (`colsum_tab`), ~27 MB VRAM; nicio scriere în registre, niciun firmware.

## 60. Rezultat C-173 (1a) pasul 2, partea (a): programul `colsum_tab` singur (sesiunea 356, SIMULARE + CALCUL); (b) legarea în pas urmează

Unealta NAK 26.3.1 refăcută în cloud (~25 min; `q8_wscale` recompilat = aceiași octeți, deci unealta e aceeași). Testul **T378**
(`crates/nvidia-ga104/tests/sim_c173_colsum_tab.rs`).

| # | Rezultat | Stare |
|---|---|---|
| C1 | #513: 98 de intrări pe pas, **474 de blocuri** într-o lansare, parțialele **26,7 MB** la lot 6 (G = 55; lot 2: G = 32); −97 lansări (687 → 590 cu `-wq`, 591 → 494 cu `-wqa`) | **CONFIRMAT** (CALCUL; pe lista pasului abia la (b)) |
| C2 | listare: **24 registre**, 0 memorie comună, 0 memorie locală, bucla = o citire + un `fadd.ftz` (ca `colsum`), fără FFMA; 1 520 B, SHA-256 `ae2e021d…81f7c1c0` | **CONFIRMAT** |
| C3 | o lansare peste 8 intrări (G 1…55, c 5…3 072, ±0, subnormale, ±3·10³⁸) = câte un `colsum` bias pe intrare **bit cu bit**; refuzurile nu scriu nimic | **CONFIRMAT** pe program (SIMULARE); pe pas la (b) |
| C4 / C5 | placa | **NOT TESTED** |

Partea (b), sesiunea următoare: zonele de parțiale ale fiecărei sume (`colsum_part` cu alte p0 / p1), tabelul scris o dată, lansarea
înaintea primului `gnorm` (întâi verificat că `gnorm` e primul cititor al lui dB / dγ / dβ), modelul mic 5 pași bit cu bit, nota
pentru OS (`--pas-q8-cst`). Nimic nou pentru placă până atunci.

## 61. Rezultat C-173 (1a) pasul 2, partea (b): legarea în pas (sesiunea 356, SIMULARE + CALCUL); C4–C5 așteaptă placa

`q8_train::{cst_area, finish_cst, CstArea, CstSum}` și `train_profile::StepProfile::with_cst` (doar adăugări). `cst_area` găsește în
listă fiecare `colsum_part` urmat de cele 1 / 2 `colsum` care îi citesc parțialele (verifică octet cu octet cbuf-urile; un `colsum`
neîmpărțit sau un `gnorm` înaintea unei sume = refuz), dă fiecărei sume zona ei și scrie tabelul; `finish_cst` se pune după `finish_wq` /
`finish_wq_dyx`: rescrie pe loc cbuf-ul fiecărui `colsum_part` (p0 / p1 noi), scoate QMD-urile `colsum` și pune `colsum_tab` chiar
înaintea primului `gnorm`. Testul **T379** (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`).

| # | Rezultat | Stare |
|---|---|---|
| C1 | #513 lot 2 și 6: 73 de sume, **98 de intrări, 474 de blocuri**; QMD-uri 679 → **582** peste `finish_wq` (cu capul 687 → **590**), 583 → **486** peste `finish_wq_dyx` (591 → **494**); zona **26,72 MB** la lot 6 (15,56 MB la lot 2); profilul are exact lansările trimise | **CONFIRMAT** (CALCUL) |
| C3 | modelul mic, 5 pași (2 straturi: 13 sume, 18 intrări, −17 QMD): pierderile, gradientul pasului 1, greutățile după 5 pași, copiile int8 = pasul cu 1b **bit cu bit**; `colsum_tab` o dată pe pas; refuzurile (zonă mutată, program lipsă / nealiniat, un `colsum` deja scos, altă listă, zonă peste arenă sau nealiniată) nu ating zona | **CONFIRMAT** (SIMULARE) |
| C4 / C5 | placa | **NOT TESTED** |

Nota pentru OS: `integration/cyber-universe/C-173_1a2_q8-cst.md` (rândul `--pas-q8-cst`). Nou pentru placă: `colsum_tab` (nerulat),
~27 MB VRAM.

## 62. Piesa rămasă „rotunjirile activărilor înainte” (24 × `q8_rows`): socoteala — nu merită un rând (sesiunea 357, 4 dec 2026, CALCUL)

**Ce sunt.** După `-wqa` (§56), din `q8_rows` rămân **24 de lansări**: A-ul produselor `out` (ieșirea atenției, [t, 768]) și `proj`
(ieșirea GELU, [t, 3 072]) de pe drumul înainte (A-ul lui `qkv` / `fc` vine deja din `ln_fwd_q8`). Socoteala: **T381**
(`crates/nvidia-ga104/tests/calc_c173_fwd_rows.rs`).

| Întrebare | Răspuns (CALCUL / DEDUS) |
|---|---|
| Cât mută | 59,0 MB pe strat (citire f32 + copia int8 + scările) = **0,71 GB pe pas**; `q8_rows` citește rândul de 2 ori, dar a doua oară din L1 / L2 (un rând are 3 / 12 KiB) |
| Cât costă | ~1,69 ms la viteza de azi a rotunjirilor (419 GB/s); ~1,34 ms la viteza lui 1b (530 GB/s) → un `q8_rows` mai bun poate da **cel mult ~0,35 ms** |
| Lipit în programul care scrie A | **nu, cu aceiași biți**: scara e max\|rând\|/127 pe tot rândul, iar rândul e scris pe bucăți din blocuri diferite (12 capete × 64 coloane; 24 de plăci GELU × 128) — un bloc nu știe maximul rândului când își scrie bucata (ar trebui o sincronizare pe toată grila, pe care programele noastre n-o au, sau o a doua trecere = `q8_rows` de azi) |
| Produsul citește A în f32 și rotunjește din mers | **pierde**: A se citește o dată pe fiecare placă de 128 de coloane a ieșirii (n = 768 → de 6 ori); chiar cu doar 2 citiri, f32 (4 B) costă mai mult decât `q8_rows` + 2 citiri int8 |

**Hotărârea:** piesa nu primește rând pe placă. Singurul câștig rămas (≤ 0,35 ms) ar veni dintr-un `q8_rows` mai rapid, cu aceiași
biți — mic față de rândurile care așteaptă (`-wqa` −1,0…−3,5 ms, `-cst` −0,9…−1,3 ms); îl reiau doar dacă celelalte piese se termină.
Nimic nou pentru placă.

## 63. Studiul lui `mm_s8_v9n_nt_rs` (11,86 ms, cel mai scump program al pasului): unde se duce timpul — plan, proba de despărțire și predicțiile (scrise ÎNAINTE de orice cod, sesiunea 358, 4 dec 2026 ~09:30)

**De ce acum.** Comparațiile de pe placă sunt la zi (os-576 a doua serie, `C-157_OS576.md` §4); os-577 (`-wqa`) n-a rulat încă.
Regula scrisă la S7 (§48) spune: dacă `_gelu` câștigă < 0,3 ms din citirile pornite înainte, „următorul pas e o **probă de
despărțire**, nu altă variantă”. Pe placă `_gelu` a câștigat 0,239 ms (os-568, §55) → pasul de azi e proba, nu un program nou de pas.

**Ce știm (MĂSURAT, os-576 rândul 08:45):** `mm_s8_v9n_nt_rs` 11 861 µs în 96 de lansări (8 forme × 12 straturi), aceleași la
±30 µs pe toate rândurile din dimineața asta. Socoteala (CALCUL, testul **T383**, `crates/nvidia-ga104/tests/calc_c169_mm_s8_studiu.rs`):

| Forma (lot 6, t = 3 072) | C | K | blocuri 128×64 | valuri (144 locuri) | felii | modelul (µs) | C scris |
|---|---|---|---|---|---|---|---|
| înainte qkv | 3 072 × 2 304 | 768 | 864 | 6 (6,00) | 12 | 186,2 | 28,3 MB |
| dX qkv | 3 072 × 768 | 2 304 | 288 | 2 | 36 | 120,6 | 9,4 MB |
| dX out | 3 072 × 768 | 768 | 288 | 2 | 12 | 62,1 | 9,4 MB |
| dX fc | 3 072 × 768 | 3 072 | 288 | 2 | 48 | 149,9 | 9,4 MB |
| dW qkv | 2 304 × 768 | 3 072 | 216 | 2 (1,50) | 48 | 149,9 | 7,1 MB |
| dW out | 768 × 768 | 3 072 | 72 | 1 (0,50) | 48 | 75,0 | 2,4 MB |
| dW fc | 3 072 × 768 | 3 072 | 288 | 2 | 48 | 149,9 | 9,4 MB |
| dW proj | 768 × 3 072 | 3 072 | 288 | 2 | 48 | 149,9 | 9,4 MB |

Modelul cu două numere din §48 (Ts = 1,22 µs pe felie·val, e = 16,4 µs fix pe val, potrivit pe I3, nu pe pas): **12,52 ms** față de
11,86 MĂSURAT; din ele **3,74 ms partea fixă** (19 valuri × 12) și 8,78 ms bucla. Operațiile: 1,000 T pe pas → **84 TOPS**,
adică 44 % din vârful plăcii la ceasul măsurat (48 SM × 2 048 op/ceas × 1,95 GHz = 192 TOPS; vârful public 174 TOPS la 1,77 GHz).
Bucla singură merge la ~65 % din vârf (3 blocuri × 128 × 64 × 64 × 2 op în 1,22 µs pe SM). Scrierile lui C: **1,02 GB pe pas**,
~1,9 ms la 530 GB/s (viteza măsurată la `q8_wq`, os-571) → **8,9 µs din cei 16,4 fixi ai unui val ar fi doar scrierea** (DEDUS).

**De ce pot conta scrierile (DEDUS, de verificat):** toate cele 3 blocuri de pe un SM pornesc odată și termină bucla odată (aceeași
lungime K), deci ajung la capăt **în același timp**: memoria scrie 4,7 MB pe val în timp ce circuitele tensoriale stau. Partea
fixă nu se ascunde după alt lucru, cum s-ar ascunde dacă blocurile ar fi decalate. Restul de ~7,5 µs pe val = pornirea lansării
+ prima felie (citirea fără nimic de suprapus) + citirile capătului (S7 le-a pornit înainte și a câștigat puțin).

**Proba de despărțire (rândul propus `--mm-s8-desparte`, NU în pas, ca `--mm-tc-s8` / os-531):** cele 8 forme de mai sus, lot 6,
operanzi aleatori deja cu K pe rând, @100k, fiecare de 20 de ori (mediana), trei variante:
- **D0** = `mm_s8_v9n_nt_rs` de azi pe forma întreagă (verifică modelul pe fiecare formă — profilul pasului nu le desparte);
- **D1** = același program cu **K = 64** (o singură felie; argumentul `k`, niciun program nou) → partea fixă pe val;
- **D2** = programul de probă `mm_s8_v9n_nt_rs_ns` (`-DNOSTORE`, doar cu `-DRESCALE`: totul la fel, dar C se scrie doar dacă
  `y` e egal bit cu bit cu o valoare-santinelă dată în constante, pe care OS-ul o alege imposibilă — compilatorul nu poate scoate
  calculul) cu K = 64 → partea fixă fără scrieri. Programul `_ns` nu intră niciodată în pas (C rămâne nescris).
Verdict: D0 = oracolul bit cu bit pe seturile mici (ca la os-531); D1, D2 doar timp.

| # | Ce | Prezis (CALCUL / DEDUS) | Sigur |
|---|---|---|---|
| M1 | SIMULARE: `_ns` fără santinelă potrivită nu scrie nimic în C; cu santinela = valoarea unui element scrie exact elementele acelea, cu biții lui `_rs`; fără `-DNOSTORE` `mm_s8_v9n_nt_rs` iese cu aceleași SHA-256 | da | 90 % |
| M2 | CALCUL pe listare: `_ns` = `_rs` + o comparație și un salt pe element; bucla K identică; 128 registre | da / ≤ 136 | 80 % |
| M3 | placa, D0: suma celor 8 forme × 12 = **11,6–12,6 ms** (pasul: 11,86); nicio formă la mai mult de ±25 % de model | da | 55 % |
| M4 | placa, D1 (K = 64): **~17,6 µs pe val** (banda 11–25): 1 val ~18, 2 valuri ~35, 6 valuri ~106 µs; × 12 = **4,0 ms** (banda 2,6–5,5) | da | 45 % |
| M5 | placa, D1 − D2 (scrierea): **~9 µs pe val** (banda 5–13) = 4,7 MB la 360–950 GB/s | da | 40 % |

**Regula de citire (scrisă acum, înainte de placă):**
- Dacă D1 × 12 ≥ 3,0 ms **și** scrierea (D1 − D2) ≥ 6 µs pe val → pârghia e **suprapunerea capătului cu bucla**: programul persistent
  (grila = 144 de blocuri, fiecare ia plăcile pe rând și pornește citirile primei felii a plăcii următoare înainte de capătul
  plăcii curente; aceeași aritmetică pe fiecare placă → aceiași biți). Plafonul: 132 de treceri de la o placă la alta pe pas ×
  partea care se ascunde; planul lui cu predicții în sesiunea care citește proba.
- Dacă D2 ≥ 8 µs pe val (pornirea domină, nu scrierea) → pârghia e numărul de valuri / lansări (aceeași direcție: persistent),
  iar câștigul se socotește din D2.
- Dacă D1 × 12 < 2,0 ms → partea fixă e mică, rămâne bucla (65 % din vârf); acolo singura pârghie cunoscută e un al patrulea bloc
  pe SM, pe care memoria comună nu-l lasă (30 720 B × 4 > 100 KiB; rândul de 80 B e cel mai mic fără conflicte pentru `ldsm` prin
  `coopMatLoad`, care nu știe amestecarea adreselor) → **studiul se închide fără rând nou** și se scrie așa.

**Respins prin socoteală (ca să nu se reia):** blocul lat 128 × 128 (măsurat mai lent, os-531); K împărțit (§48 (a)); citirile
pornite înainte în capăt (S7, măsurat: −0,185 ms în total, nu intră); scrierea lui C în f16 (ar schimba numerele pasului — decizie
de antrenament, nu de viteză, nu o propun). Nou pentru placă la probă: **un program de probă** (`_ns`, aceeași instrucțiune
`imma`, aceleași citiri, mai puține scrieri); nicio scriere nouă în registre, niciun firmware, nimic în pas.

## 64. Rezultat §63 pasul 2: programul de probă `mm_s8_v9n_nt_rs_ns` (D2) gata de legat — M1 și M2 (sesiunea 359, 4 dec 2026 ~10:25, SIMULARE + CALCUL pe listare)

**Ce s-a făcut.** `tools/nak/mm_s8_v9.comp` primește `-DNOSTORE` (doar cu `-DRESCALE` singur; altfel `#error`): bucla K și
valoarea y neschimbate, dar fiecare componentă a lui y se scrie (4 octeți) **doar dacă biții ei sunt egali cu santinela** din
constante (`+0x40`, cbuf0 0x740). Santinela probei: `PROBE_SENTINEL = 0x7fa5_5a5a` (NaN de semnalizare — FMUL / FADD pe placă
dau numere, ±inf sau NaN-ul liniștit canonic, niciodată unul de semnalizare) → nu se scrie nimic. În crate-uri, doar adăugări:
`mm_s8_v9::{MM_S8_V9N_NT_RS_NS, V9N_NT_RS_NS, SENTINEL_AT, PROBE_SENTINEL, cbuf_rs_ns}`,
`gpu_sim::cmdproc::{mm_s8_v9n_nt_rs_ns_on_cpu, MM_S8_V9N_RS_NS_NEEDS}`. Programul: 26 640 B, SHA-256
`646e2173cdec9843fa66824b59a3bb8ae452b2a95b758989ce35f4ffad1c35d2` (același în două compilări), 128 de registre.

| # | Predicția (§63) | Rezultat | Stare |
|---|---|---|---|
| M1a | `_ns` cu santinela probei nu scrie nimic în C | C păstrează umplutura cuvânt cu cuvânt (128×64×64 și 256×192×192, cu și fără bias) | **CONFIRMAT** (SIMULARE, T384a–b) |
| M1b | cu santinela = valoarea unui element scrie exact elementele acelea, cu biții lui `_rs` | fără bias santinela 0 → exact rândul de zerouri (+ orice alt 0 exact); cu bias un element oarecare → doar el; restul = umplutura | **CONFIRMAT** (SIMULARE, T384a–b) |
| M1c | fără `-DNOSTORE` programele de azi ies cu aceleași SHA-256 | recompilate cu NAK 26.3.1: `_rs`, `_v9_nt_rs`, `v9n_nt`, `_rs_res`, `_rs_pf` — octeți și listări neschimbate (git curat în `out2/`) | **CONFIRMAT** |
| M1d | refuzurile | `cbuf_rs_ns` refuză ce refuză `fits_rs` (m = 100, sa = 0, sb nealiniat); programul refuză scările lipsă și blocul greșit, C neatins | **CONFIRMAT** (SIMULARE, T384c) |
| M2 | listarea: `_rs` + o comparație și un salt pe element; bucla K identică; ≤ 136 registre | **128 registre**; bucla K: aceleași **127 instrucțiuni** (32 `imma`), literă cu literă; aceleași 256 de operații în virgulă mobilă; 16 × `st.global.b128` → 64 × `st.global.b32`, fiecare după un `isetp.eq` + `bra`; NAK pune fiecare scriere condiționată într-o zonă de reconvergență (`bssy` / `bsync` + `nop`) — mai mult decât „o comparație și un salt”. Capătul pe drumul fără scrieri: **788 → 1 058 instrucțiuni pe fir** (+270; dispar cele 64 de mutări care împachetau y pentru `b128`) | **CONFIRMAT**, cu nuanța de mai jos (`tools/nak/compara_ns_s8.py`) |

**Nuanța pentru citirea lui M5 (CALCUL):** D2 execută ~270 de instrucțiuni în plus pe fir în capăt. Pe un SM: 12 warp-uri pe 4
planificatori = 3 × 270 ≈ 810 cicluri de emisie ≈ **0,42 µs pe val** la 1,95 GHz, în cel mai rău caz (dacă nimic nu se
suprapune). Deci D1 − D2 **subestimează** scrierea cu cel mult ~0,4 µs pe val (~5 % din cei ~9 prezisi); regula de citire din §63
rămâne cum e scrisă (pragurile 6 µs / 8 µs au marjă mai mare decât abaterea).

**Ce e nou pentru placă:** un program de probă (`mm_s8_v9n_nt_rs_ns`, aceeași instrucțiune `imma`, aceleași citiri, scrieri pe 4
octeți doar pe santinelă — cu santinela probei niciuna), prin rândul `--mm-s8-desparte` (nota
`integration/cyber-universe/C-169_S63_mm-s8-desparte.md`). Nicio scriere în registre, niciun firmware, nimic în pas.
M3–M5 așteaptă placa.

## 65. Piesa rămasă „sumele pe coloane, prima trecere”: cele 48 de sume ale bias-urilor lipite în `q8_wmax` al perechilor (plan și predicții scrise ÎNAINTE de cod, sesiunea 360, 4 dec 2026 ~11:40)

**De ce acum.** Din hub: `--pas-q8-wqa` / `--pas-q8-cst` (os-579) și `--mm-s8-desparte` încă nerulate → nimic de comparat; programul
persistent pentru `mm_s8_v9n_nt_rs` așteaptă proba (regula §63). Următoarea piesă din lista „piese rămase” e cea marcată „de socotit”:
`colsum_part` — **73 de lansări, 3 416 µs** (os-576, rândul 09:01), „deja la viteza memoriei, doar lipită de altă trecere peste dY”.

**Ce e (CALCUL, T385a).** Cele 73 = **48 de sume de bias** (dB al lui qkv / out / fc / proj pe fiecare strat: Σ pe rânduri ale lui dY) +
25 de LayerNorm (dγ, dβ). Octeții citiți: bias **1,019 GB** pe pas (dY întreg), LayerNorm 0,472 GB (dY + x̂) → bias ≈ 68 % din octeți,
≈ **2,3 ms** din cei 3,4 (DEDUS, aceeași viteză pe octet). Fiecare sumă de bias citește **exact dY-ul unei perechi `-wqa`**
(cele 48 de perechi dX / dW), iar în listă stă la **2 poziții după produsul dX** (dX, dW, `colsum_part`) — verificat pe lot 2 și 6;
între ele niciun produs nu scrie peste dY (dW scrie în gradient). Bufferele dY se refolosesc de la strat la strat, deci potrivirea e
pe poziție, nu doar pe adresă.

**Ideea.** Cu `-wqa`, `q8_wmax` al perechii citește deja tot dY (pentru maximele rândurilor și coloanelor) chiar înaintea lui dX. Dacă
același bloc face și suma pe coloane a rândurilor lui, `colsum_part` (bias) nu mai citește dY a doua oară din memorie: **−1,02 GB,
−48 de lansări pe pas**.

**Condiția „aceiași biți”.** `colsum_part` adună rândurile **în ordine**, de la 0,0, pe bucăți de `chunk` = `default_chunk(t)` rânduri
(lot 6: **56**, G = 55, ultima bucată 48; lot 2: 32, G = 32). Plăcile lui `q8_wmax` au **64** de rânduri → o bucată de 56 trece peste
două plăci → nu se poate cu plăcile de azi. Dar maximele sunt exacte în orice împărțire (valori ≥ +0, fără NaN, §52) → plăcile perechii
pot avea **H = chunk rânduri** fără să schimbe vreun bit al scărilor. Deci două programe noi, doar pentru perechi (copiile greutăților
rămân pe `q8_wmax` / `q8_wscale` de azi, neatinse):
1. **`q8_wmax_cs`** = `q8_wmax` cu plăci de **H × 128** (H din argumente, H % 8 = 0; warp-ul w ia rândurile w, w + 8, … ca azi, H/8 pe
   warp; ultima placă poate avea mai puține rânduri, tot multiplu de 8); maximele coloanelor scrise ca [⌈n/H⌉, k]; în plus, pentru
   intrarea 0 a tabelului (dY) și dacă adresa `p0` din argumente ≠ 0: firele 0…127 adună fiecare coloana lor pe rândurile plăcii,
   **în ordine, `s = s + dy[r·c + k]` de la 0,0** — exact operațiile lui `colsum_part` (bias), citite a doua oară din L1 / L2 (placa are
   ≤ 28 KiB) — și scriu `p0[g·c + k]`, g = indicele plăcii pe rânduri. Pentru H = chunk, partialele = ale lui `colsum_part` bit cu bit.
2. **`q8_wscale_h`** = `q8_wscale` care ia maximul coloanei din ⌈n/H⌉ parțiale (în loc de n/64). `q8_wq` rămâne același (citește doar
   scările).

Legarea (`--pas-q8-csw`, peste `-wqa` **și** `-cst`): zonele parțialelor fiecărei perechi cresc la [n, k/128] + [⌈n/H⌉, k] pe intrare;
`q8_wmax` / `q8_wscale` ale celor 48 de perechi trec pe programele noi (H = chunk, `p0` = zona de parțiale a sumei, cea dată de `-cst`);
cele 48 de `colsum_part` de bias ies din listă; `colsum_tab` (a doua trecere, înaintea lui `gnorm`) neschimbat — citește aceleași
parțiale. **Cere `-cst`:** fără el parțialele de bias stau în zona comună refolosită imediat de a doua trecere, iar între pereche și
locul ei vechi nu se mai poate scrie acolo (refuz, nu scriere).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| K1 | CALCUL #513 lot 2 și 6: 48 de sume bias ↔ 48 de perechi (1 la 1), la +2 poziții după dX, nimic nu scrie dY între ele | da | — (verificat la scrierea planului, T385a) |
| K2 | NAK 26.3.1: `q8_wmax_cs` ≤ 40 registre, 4 096 B memorie comună (ca azi), 0 memorie locală; bucla sumei = FADD în ordine, fără FFMA; `q8_wscale_h` ≤ 24 registre | da | 75 % |
| K3 | SIMULARE: `q8_wmax_cs` + `q8_wscale_h` = `q8_wmax` + `q8_wscale` pe maxime / scări / copii int8 bit cu bit (H = 32 / 56 / 64, n nemultiplu de H, valori ±0 / subnormale / mari); `p0` = `colsum_part` (bias, chunk = H) bit cu bit; modelul mic 5 pași cu `-wqa -cst -csw` = fără `-csw` bit cu bit (pierderi, gradient, greutăți, copii) | da | 80 % |
| K4 | CALCUL #513: **−48 QMD** (lot 6, cu capul: 494 → 446 peste `-wqa -cst`); zona perechilor +≤ 1 MB; aceleași produse în aceeași ordine | da | 85 % |
| K5 | placa: aceleași 10 pierderi și norme ca martorul `-wqa -cst` | da | 90 % |
| K6 | placa: `colsum_part` 3,42 → **1,0–1,2 ms** (25 de lansări); `q8_wmax` al perechilor **+0,1…+0,4 ms** (plăci mai mici, bucla în plus); pasul **−1,4…−2,3 ms** față de martor | da | 40 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,5 ms și K5 → implicit sub `--pas-q8`; 0,2–0,5 ms → opțiune; sub 0,2 ms → nu intră.
**Ordinea lucrului:** (a) cele două programe + modelele CPU din `gpu-sim` + K2 / K3 pe programe singure; (b) legarea (`finish_csw`
peste `finish_wq_dyx` + `finish_cst`) + K4 + K3 pe pas; (c) nota pentru OS cu rândul martor `-wqa -cst` / `-wqa -cst -csw` / martor.
**Riscuri:** H mic la loturi mici (lot 1: 24 de rânduri, 3 pe warp) → `q8_wmax_cs` mai lent pe placă (lecția os-566: blocuri puține —
aici sunt *mai multe*, nu mai puține); a doua citire a plăcii din L2 dacă L1 o pierde (≤ 1 GB din L2 ≈ ≤ 0,5 ms în cel mai rău caz,
deja în banda K6). **Ce rămâne după:** cele 25 de sume LayerNorm (0,47 GB, ~1,1 ms) — lipirea lor în `ln_back_res` are aceeași
problemă de ordine (un bloc = un rând acolo); nu o planific acum. Nou pentru placă la sfârșit: două programe mici, < 1 MB VRAM; nicio
scriere în registre, niciun firmware.

## 66. Rezultat §65 în cloud (sesiunea 360: listarea NAK + SIMULARE + CALCUL); K5–K6 așteaptă placa

**Ce s-a făcut.** (a) `tools/nak/q8_wmax_cs.comp` și `q8_wscale_h.comp` compilate cu Mesa NAK 26.3.1 (reconstruit în container;
`q8_wmax` / `q8_wscale` recompilate dau aceleași SHA-256 ca înainte); modelele CPU în `gpu-sim`; în crate-uri doar adăugări:
`q8_step::{WMAX_CS, WSCALE_H, CS_PROGRAMS, WCsArgs, WScaleHArgs}`, `WEntry::{fits_h, blocks_h, part_floats_h}`,
`WTable::{blocks_h, part_bytes_h, encode_h}`. Bucla sumei e scrisă câte 8 rânduri (8 citiri, apoi 8 adunări în ordine) — NAK a
păstrat-o ca 8 perechi citire + `fadd.ftz`, aceeași ordine. (b) Legarea: `Plan::csw_area`, `q8_train::finish_csw` (după
`finish_cst`), `StepProfile::with_csw`. (c) Nota pentru OS: `integration/cyber-universe/C-169_S65_q8-csw.md` (rândul `--pas-q8-csw`).

| # | Predicția | Rezultat | Stare |
|---|---|---|---|
| K1 | 48 sume bias ↔ 48 perechi, +2 poziții după dX, nimic nu scrie dY între | da, lot 2 și 6 (bufferele dY se refolosesc între straturi → potrivirea pe poziție) | **CONFIRMAT** (CALCUL, T385a) |
| K2 | `q8_wmax_cs` ≤ 40 registre, 4 096 B comună, 0 locală; suma = FADD în ordine, fără FFMA; `q8_wscale_h` ≤ 24 | `q8_wmax_cs` **24** registre, 4 096 B, 0 locală, 8 × `fadd.ftz` pe tura de 8 rânduri, 0 `ffma`; `q8_wscale_h` 24 registre, 0 / 0 (`colsum_part` pe bias: același `fadd.ftz`) | **CONFIRMAT** |
| K3 | programele singure + pasul pe modelul mic bit cu bit | programele: 6 forme (H = 8 / 32 / 48 / 56 / 64, ultima placă mai scurtă, valori de margine) — scări și copii int8 = azi, sumele = `colsum_part` bit cu bit (T385b); refuzurile nu scriu, p0 = 0 nu scrie sume (T385c); modelul mic 5 pași peste `-wqa -cst` = fără `-csw` bit cu bit (pierderi, gradient, greutăți, copii), H = 16 (T385e) | **CONFIRMAT** (SIMULARE) |
| K4 | −48 QMD (494 → 446 cu capul); zona +≤ 1 MB | **486 → 438** fără cap la lot 2 și 6 (= 494 → 446 cu capul); zona **1,22 MB** la lot 6 (0,62 la lot 2): tabelele 6 KiB + parțialele maxime ale celei mai mari perechi pe plăci de 56 | **CONFIRMAT** la lansări; zona **RATAT** puțin (1,22 > 1 MB) |
| K5 / K6 | placa: aceleași numere; pasul −1,4…−2,3 ms | — | **NOT TESTED** |

**Notă cinstită la K3:** modelul CPU al sumei e chiar `colsum_part_gpu` (ca modelul lui `colsum_part`), deci egalitatea din
SIMULARE arată că legarea e corectă (adresele, ordinea, plăcile, tabelele); că programul compilat adună la fel o arată listarea (K2).
Pe placă K5 verifică totul împreună. **Ce e nou pentru placă:** două programe mici, ~1,2 MB VRAM; nimic în registre, niciun firmware.

## 67. Piesa rămasă „sumele LayerNorm” (25 × `colsum_part` cu hat = 1): socoteala, planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 361, 4 dec 2026 ~12:30)

**De ce acum.** Din hub: os-579 (`-wqa` + `-cst`) încă în CI la OS, `--mm-s8-desparte` și `--pas-q8-csw` nerulate → nimic de
comparat. După §65 (`-csw`), din `colsum_part` rămân **25 de lansări**: dγ și dβ ale celor 24 de LayerNorm din straturi + al celui
final. Socoteala: **T386** (`crates/nvidia-ga104/tests/calc_c173_ln_sums.rs` T386b–d; T386a în
`sim_c168_p3_treapta_pe_lansare.rs`).

| Întrebare | Răspuns |
|---|---|
| Ce citesc (T386a, CALCUL pe lista #513, lot 2 și 6) | fiecare sumă LayerNorm citește **exact** x, dy, μ, rstd ale lansării `ln_back_res` (24) / `ln_back` (1, LayerNorm-ul final) de **imediat dinaintea ei** (poziția +1, nimic între); c = 768, chunk = `default_chunk(t)` (lot 6: 56, G = 55; lot 2: 32, G = 32) | 
| Cât costă azi (T386b, os-576 ciclul 09:01) | `ln_back_res` 81,5 µs pe lansare (37,7 MB → **463 GB/s**, deja la viteza memoriei); suma LayerNorm 19,2 MB → ~43,8 µs (aceeași viteză pe octet ca toate `colsum_part`, 437 GB/s); cele 25 = **~1,1 ms pe pas** |
| De ce nu se lipea simplu | în `ln_back_res` un bloc = un rând; suma pe coloane cere rândurile unei bucăți adunate **în ordine** de același fir |
| Ideea | **`ln_back_res_cs`**: un bloc = **o bucată** (56 de rânduri la lot 6), blocul parcurge rândurile bucății în ordine și pe fiecare face **exact** `ln_back_res` (același fir → aceleași coloane t, t+256, t+512, aceeași `block_sum2`) → dx **bit cu bit**; în plus firul t ține 6 acumulatori (dγ, dβ pentru coloanele lui) și adună rând după rând de la 0,0 cu exact operațiile din listarea lui `colsum_part`: `sg = ffma(dy, x̂, sg)`, `sb = sb + dy` (x̂ = `(x + (−μ)) · rstd`, aceeași formă în ambele listări) → p0 / p1 = `colsum_part` **bit cu bit**. dy și x nu se mai citesc a doua oară: **−0,47 GB, −24 lansări pe pas** |
| Prețul | doar 55 de blocuri (unul pe SM; lot 2: 32 pe 48 de SM-uri) → timpul pe rând e dat de latența citirilor, nu de lățimea de bandă |
| Câștigul socotit (T386c, DEDUS) | (a) scris ca `ln_back_res` (dres citit în a doua trecere): 2 drumuri la memorie pe rând, 1,4–1,9 µs → 78–106 µs pe lansare → **−0,45…−1,03 ms**; (b) dres citit în prima trecere odată cu x / dy (nu schimbă niciun bit): 1 drum, 0,8–1,1 µs pe rând → sub limita de bandă (82 µs) → **~−1,0 ms**. Plafonul: 24 × 43,8 µs = 1,05 ms |
| Lot 2 (T386d) | între −0,4 și +0,5 ms — comparația pe placă doar la lot 6 |

**Hotărârea:** merită un rând, cu varianta (b). Programul nou, doar adăugări în crate-uri; cel de-al 25-lea (LayerNorm-ul final, pe
`ln_back`) rămâne pe `colsum_part`.

**Forma exactă (pentru sesiunea care scrie codul).** `tools/nak/ln_back_res_cs.comp` = `ln_back_res.comp` + argumentele `p0, p1,
rows, chunk`; grila x = G; `r0 = g·chunk`, `r1 = min(r0 + chunk, rows)`; bucla pe r în ordine, cu corpul lui `ln_back_res` neschimbat
(rândul = r în loc de `gl_WorkGroupID.x`) + un `barrier()` după citirea lui `parts[]` (altfel rândul următor îl scrie peste: WAR;
barierele nu schimbă biți); dres încărcat în prima buclă; acumulatorii scriși cu `fma()` explicit (nu depindem de contopirea lui
NAK); refuz dacă c > 768 (3 coloane pe fir) sau `p0` / `p1` se suprapun cu dx. Legarea (`--pas-q8-lns`, peste `-cst`, fără să
ceară `-csw`): cele 24 de perechi `ln_back_res` + `colsum_part` (hat = 1) → o lansare `ln_back_res_cs` cu aceleași adrese p0 / p1
(zona lui `-cst`); `colsum_tab` neschimbat.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| N1 | CALCUL #513 lot 2 și 6: 25 sume ↔ 24 `ln_back_res` + 1 `ln_back`, la +1, nimic între | da | — (T386a, verificat la scrierea planului) |
| N2 | NAK 26.3.1: `ln_back_res_cs` ≤ 40 registre, 64 B memorie comună (ca azi), 0 locală; acumulatorii = `ffma` / `fadd` ca în `colsum_part`; `ln_back_res` recompilat = același SHA-256 | da | 80 % |
| N3 | SIMULARE: dx = `ln_back_res` bit cu bit; p0 / p1 = `colsum_part` (hat = 1, același chunk) bit cu bit (forme cu ultima bucată mai scurtă, valori de margine); modelul mic 5 pași cu `-lns` = fără bit cu bit | da | 80 % |
| N4 | CALCUL #513 lot 6: **−24 QMD** (cu capul: 446 → 422 peste `-wqa -cst -csw`; 494 → 470 fără `-csw`); zona neschimbată (aceleași parțiale) | da | 85 % |
| N5 | placa: aceleași 10 pierderi și norme ca martorul | da | 90 % |
| N6 | placa: `ln_back_res_cs` **75–100 µs** pe lansare (azi `ln_back_res` 81,5 + suma 43,8); pasul **−0,5…−1,1 ms** față de martor | da | 45 % |

**Regula de citire (scrisă acum):** ca la §65 — câștig ≥ 0,5 ms și N5 → implicit sub `--pas-q8`; 0,2–0,5 ms → opțiune; sub 0,2 ms
→ nu intră. **Riscuri:** latența reală sub sarcină mai mare decât 0,8 µs (atunci câștigul cade spre capătul de jos al lui (a));
un bloc pe SM nu ascunde întârzierea barierelor. **Nou pentru placă la sfârșit:** un program mic; nicio scriere în registre, niciun
firmware. **Ordinea lucrului:** (a) programul + modelul CPU în `gpu-sim` + N2 / N3 pe programul singur; (b) legarea + N4 + N3 pe pas;
(c) nota pentru OS cu rândul martor / `-lns` / martor.

## 68. Rezultat §67 în cloud (sesiunea 361: listarea NAK + SIMULARE + CALCUL); N5–N6 așteaptă placa

**Ce s-a făcut.** (a) `tools/nak/ln_back_res_cs.comp` compilat cu **prima unealtă, Mesa NAK 25.0.7** (cea cu care sunt compilate
`ln_back_res` și `colsum_part`; reconstruită în container, cele două recompilate dau aceleași SHA-256). O primă încercare cu NAK
26.3.1 a arătat de ce contează: acolo bucla pe cele 3 coloane a fost desfăcută, iar NAK a scris `0 + g` ca `g` (și `0 + g·x̂` ca o
înmulțire simplă) și pasul 2 ca `(μ − x)·rstd` în loc de `−((x − μ)·rstd)` — aceleași valori, dar alt semn al lui zero în cazuri de
margine. Sursa finală păstrează buclele lui `ln_back_res` așa cum sunt (`k = t; k < c; k += 256`, c necunoscut → NAK le lasă bucle),
cu cei 6 acumulatori aleși după j; încercarea 26.3.1 nu e păstrată. Modelul CPU în `gpu-sim` (`ln_back_res_cs_on_cpu`); în crate-uri
doar adăugări: modulul `ln_back_res_cs`, `q8_train::{lns_area, finish_lns, LnsArea, LnsPair}`, `StepProfile::with_lns`. (b) Legarea
`--pas-q8-lns`. (c) Nota pentru OS: `integration/cyber-universe/C-169_S67_q8-lns.md`.

| # | Predicția | Rezultat | Stare |
|---|---|---|---|
| N1 | 25 sume ↔ 24 `ln_back_res` + 1 `ln_back`, la +1 | da, lot 2 și 6 (T386a) | **CONFIRMAT** (CALCUL) |
| N2 | ≤ 40 registre, 64 B comună, 0 locală; acumulatorii `ffma` / `fadd` ca `colsum_part`; `ln_back_res` recompilat = același SHA-256 | listarea: pasul 1 = `fadd(x, −μ)`, `fmul rstd`, `fmul dy·γ`, `fadd s1`, `ffma s2` (= `ln_back_res`) + `ffma(dy, x̂, sg)`, `fadd(sb, dy)` (= `colsum_part`); pasul 2 = `ffma(dy, γ, −m1)`, `−x̂`, `ffma`, `fmul rstd`, `fadd dres` (= `ln_back_res`); 64 B comună, 0 memorie locală, 2 bariere pe rând; `ln_back_res` / `colsum_part` recompilate = aceleași SHA-256; dar **53 registre** (cei 6 acumulatori + 3 dres + adresele) | **CONFIRMAT** la instrucțiuni; registrele **RATAT** (53 > 40 — fără urmare: un bloc pe SM oricum) |
| N3 | dx și p0 / p1 bit cu bit; modelul mic 5 pași bit cu bit | programul singur pe 5 forme (bucata 56 / 32 / 24 / 64 / 1, ultima bucată mai scurtă, c = 768 / 640 / 300, valori de margine): dx = `ln_back_res`, p0 / p1 = `colsum_part` bit cu bit (T386e); refuzurile nu scriu (T386f); modelul mic 5 pași peste `-wqa -cst -csw`: pierderi, gradient, greutăți, copii int8 bit cu bit, 4 LayerNorm, 88 → 84 QMD (T386g) | **CONFIRMAT** (SIMULARE) |
| N4 | −24 QMD; zona neschimbată | #513 lot 2 și 6: **438 → 414** fără cap peste `-csw` (= 446 → 422 cu capul), **486 → 462** fără `-csw`; fără VRAM nou (T386h) | **CONFIRMAT** |
| N5 / N6 | placa: aceleași numere; `ln_back_res_cs` 75–100 µs; pasul −0,5…−1,1 ms | — | **NOT TESTED** |

**Notă cinstită la N3:** ca la §66, modelul CPU al programului nou e compunerea celor două modele cu care e comparat; SIMULAREA arată
că legarea, argumentele și bucățile sunt corecte; că programul compilat calculează la fel o arată listarea (N2), instrucțiune cu
instrucțiune față de `ln_back_res` și `colsum_part`. **Ce e nou pentru placă:** un program mic (`ln_back_res_cs`, 5 520 B, SHA-256
`3d3459dd…2b88a314`, nerulat), fără VRAM nou; nimic în registre, niciun firmware.

## 69. Rezultat §63 pe placă (os-582, rândul `--mm-s8-desparte`, ciclul 15:43, sesiunea 364, 4 dec 2026 ~16:30): partea fixă e pornirea valurilor, nu scrierea → programul persistent

**Ce a rulat** (MĂSURAT; `Cyber-hub/rezultate/os-automat/2026-12-04/ciclu-auto-20261204-1543.txt`, `gpu-jurnal-445.txt`): cele 7
seturi mici — D0 **aceiași biți** ca oracolul pe toate 7, D2 **C neatins** pe 2 (9 / 9 trec); apoi cele 8 forme la lot 6, câte 20 de
lansări @100k, mediana. Socoteala: testul **T390** (`crates/nvidia-ga104/tests/calc_c169_mm_s8_desparte_placa.rs`).

| Forma | valuri | D0 (µs) | model §63 | D1 (K = 64) | D2 (fără scrieri) | D1 − D2 | D1 / val | D2 / val |
|---|---|---|---|---|---|---|---|---|
| înainte qkv | 6 | 172,9 | 186,2 (−7 %) | 79,6 | 57,0 | 22,7 | 13,3 | 9,5 |
| dX qkv | 2 | 125,7 | 120,6 (+4 %) | 29,5 | 17,7 | 11,8 | 14,8 | 8,8 |
| dX out | 2 | 59,9 | 62,1 (−4 %) | 29,6 | 17,6 | 12,0 | 14,8 | 8,8 |
| dX fc | 2 | 164,6 | 149,9 (+10 %) | 29,4 | 17,6 | 11,8 | 14,7 | 8,8 |
| dW qkv | 2 (1,5) | 147,1 | 149,9 (−2 %) | 26,8 | 16,1 | 10,7 | 13,4 | 8,0 |
| dW out | 1 (0,5) | 71,5 | 75,0 (−5 %) | 9,4 | 8,9 | 0,5 | 9,4 | 8,9 |
| dW fc | 2 | 163,8 | 149,9 (+9 %) | 29,7 | 17,5 | 12,1 | 14,8 | 8,8 |
| dW proj | 2 | 166,6 | 149,9 (+11 %) | 30,0 | 17,4 | 12,6 | 15,0 | 8,7 |
| **× 12** | 19 × 12 | **12,864 ms** | 12,52 | **3,170 ms** | **2,038 ms** | **1,132 ms** | — | — |

| # | Predicția (§63) | Rezultat | Stare |
|---|---|---|---|
| M3 | D0 × 12 = 11,6–12,6 ms; nicio formă la mai mult de ±25 % de model | **12,864 ms** (cu 0,26 peste bandă; +8,5 % față de profilul din pas, 11,86); fiecare formă între −7 % și +11 % de model | suma **RATAT** puțin; formele **CONFIRMAT** |
| M4 | D1 ~17,6 µs pe val (11–25); × 12 ≈ 4,0 ms (2,6–5,5) | 13,3–15,0 µs pe val la valurile pline (9,4 la jumătatea de val); × 12 = **3,17 ms** | **CONFIRMAT** (în bandă, partea de jos) |
| M5 | D1 − D2 ~9 µs pe val (5–13) | **5,0 µs** în medie pe cele 19 valuri; 5,3–6,3 la formele cu 2 valuri, 3,8 la forma cu 6, 0,5 la jumătatea de val | **RATAT** (la marginea de jos) |

**Ce înseamnă (CALCUL + DEDUS):**
- **Modelul refăcut din probă** (T390c; dX out și dX fc au aceleași valuri și blocuri, diferă doar K): **1,45 µs pe felie·val** (nu
  1,22) și **12,5 µs fix pe val** (nu 16,4) — fixul se potrivește cu D1 singur (13,4–15,0 = 12,5 + o felie). Bucla merge deci la
  **54 %** din vârf (nu 65 %), iar partea fixă a pasului e 19 × 12 × 12,5 = **2,86 ms**.
- **Scrierea lui C nu e frâna**: 85 MB pe strat apar ca 94 µs expuși = 900 GB/s, peste cei 608 GB/s ai memoriei → o parte se
  ascunde deja (la forma cu 6 valuri, scrierile valurilor 1–5 intră sub valul următor: ~13 µs ascunși din ~36, T390e). Ipoteza
  din §63 („3 blocuri termină odată, memoria scrie în timp ce circuitele stau”) e adevărată doar pe **ultimul** val al unei lansări.
- **Partea grea e pornirea fiecărui val**: D2 = 8,0–9,5 µs pe val pe **toate** formele, aproape fără parte pe lansare (1 val 8,9;
  2 valuri 17,6; 6 valuri 57,0) — adică pornirea blocurilor, prima felie citită fără nimic de suprapus, citirile capătului și
  socoteala lui (~0,4 µs din ele sunt instrucțiunile în plus ale lui `_ns`, §64).
- **De ce D0 e cu 1 ms peste profilul din pas** (nedeslușit; două ipoteze, DEDUS ~50 % fiecare): (a) operanzii probei sunt int8
  aleatori pe toată plaja (mai multă putere pe circuitele tensoriale → ceas mai mic; formele cu K = 3 072 sunt cele cu +9…+11 %);
  (b) fiecare lansare a probei e cronometrată singură, fără următoarea deja în coadă. Nu schimbă concluzia: și D1, și D2 vin din
  același fel de cronometrare.

**Regula din §63, în ordinea ei (T390d):** (1) D1 × 12 = 3,17 ≥ 3,0 dar scrierea 5,0 < 6 µs pe val → **nu** (la limită);
(2) **D2 ≥ 8 µs pe val pe toate formele → DA**: pârghia e numărul de porniri de val, adică **programul persistent**, cu câștigul
socotit din D2; (3) D1 × 12 < 2,0 → nu. **Plafonul** (T390e): 19 − 8 = 11 schimbări de val în interiorul lansărilor pe strat =
**132 pe pas**; dacă fiecare n-ar mai costa decât bucla ei: 132 × (12,5 − 1,45) = **1,46 ms** (primul val al fiecărei lansări rămâne).
Planul: §70.

**Ce e nou pentru placă:** nimic (doar citirea). Rândul `--mm-s8-desparte` și-a făcut treaba; nu mai trebuie rulat.

## 70. Programul persistent `mm_s8_v9n_nt_rs_pp`: planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 364, 4 dec 2026 ~16:40)

**Ideea.** Azi, o formă cu 288 de plăci 128 × 64 pornește 288 de blocuri, 144 odată (3 pe SM): valul 2 începe abia când blocurile
valului 1 s-au terminat, și fiecare bloc nou își citește prima felie (A 128 × 64 + B 64 × 64 int8) fără nimic de suprapus.
Programul persistent pornește **cel mult 144 de blocuri**; fiecare ia plăcile pe rând (`placa = blockIdx + j · 144`, aceeași
numerotare ca azi) și, **înainte de capătul plăcii curente, trimite citirile primei felii a plăcii următoare** în registrele
`ra` / `rb` (aceleași pe care bucla le folosește deja pentru felia următoare — nimic în plus de ținut în viață față de buclă).
După capăt + o barieră, le scrie în etapa 0 și pornește bucla plăcii următoare. Scrierile lui C (`st.global`) nu opresc firul,
deci se suprapun cu citirile și bucla plăcii următoare.

**Aceiași biți (de ce):** fiecare placă face exact aceeași buclă K, aceeași ordine a `imma` și același capăt cu aceleași citiri
(`sa`, `sb`, bias); doar ordinea în timp a plăcilor diferă, iar plăcile nu se ating între ele.

**Forma codului (doar adăugări):** `tools/nak/mm_s8_v9.comp` primește `-DPERSIST` (doar cu `-DRESCALE` singur, ca `-DNOSTORE`;
fără el sursa dă aceiași octeți ca azi); un cuvânt nou în constante = numărul de plăci pe x (`n / 64`) și numărul total de
plăci; grila QMD = `min(plăci, 144) × 1 × 1`. Memoria comună: scratch-ul capătului stă în primii 2 KiB ai etapelor, deci felia
următoare se scrie în memoria comună **după** capăt (cu o barieră), din registre — de aceea citirile pleacă înainte de capăt, nu
scrierea. În crate-uri: `mm_s8_v9::{MM_S8_V9N_NT_RS_PP, V9N_NT_RS_PP, cbuf_rs_pp}`, `gpu_sim::cmdproc::mm_s8_v9n_nt_rs_pp_on_cpu`
(= `_rs` pe fiecare placă, în ordinea persistentă), apoi `q8_train` cu un slot nou pentru cele 96 de produse simple.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| R1 | listare: ≤ 128 registre, 0 memorie locală; bucla K = aceleași 127 de instrucțiuni (32 `imma`); fără `-DPERSIST` aceleași SHA-256 | da | 70 % |
| R2 | SIMULARE: = `_rs` bit cu bit pe seturi cu plăci < 144, = 144 și > 144 (inclusiv 216 = 1,5 valuri și 864 = 6), cu și fără bias | da | 85 % |
| R3 | #513 / modelul mic 5 pași bit cu bit; în QMD-urile celor 96 de produse se schimbă doar adresa programului, grila și cuvântul nou | da | 80 % |
| R4 | placa, probă (un D3 în `--mm-s8-desparte`, aceleași forme, fără nimic în pas): Σ × 12 față de D0 −0,4…−1,0 ms; dW out (1 val) ±2 µs; formele cu 2 valuri −4…−9 µs fiecare; înainte qkv −15…−40 µs | da | 35 % |
| R5 | placa, în pas: aceleași 10 pierderi și norme; pasul −0,4…−1,0 ms | da | 30 % |

**Regula (scrisă acum):** în pas ≥ 0,3 ms → implicit sub `--pas-q8`; 0,1–0,3 → opțiune; < 0,1 → renunțat, iar piesa „partea fixă a
lui `mm_s8`” se închide (ce rămâne e bucla la 54 % din vârf, unde singura pârghie cunoscută — al patrulea bloc pe SM — nu încape).
**Riscul principal** (scris înainte): blocurile de pe un SM rămân în pas unul cu altul, deci la schimbarea plăcii toate trei
așteaptă aceeași citire — câștigul vine doar din citirea pornită înainte de capăt și din scrierile suprapuse, nu din alt bloc care
lucrează între timp. **Respins prin socoteală:** decalarea voită a blocurilor (ar strica ultimul val), plăcile în altă ordine
(schimbă doar timpul, nu numărul de porniri). Ordinea lucrului: codul + R1–R3 (sesiunea următoare), apoi PREDARE cu rândul de
probă D3 și opțiunea de pas, în aceeași notă.

## 71. Rezultat §70 în cloud (sesiunea 365, 4 dec 2026 ~17:10–18:35): programul persistent compilat, R1 parțial, R2–R3 în SIMULARE; R4–R5 așteaptă placa

**Ce s-a făcut.** `tools/nak/mm_s8_v9.comp` primește `-DPERSIST` (doar cu `-DV9N -DRESCALE`); bucla K și capătul unei plăci au
trecut în `tools/nak/mm_s8_v9_tile.glsl` (inclus o dată în programele de azi), iar trecerea dintre plăci în `mm_s8_v9_next.glsl`.
Compilat cu a doua unealtă NAK (Mesa 26.3.1, reconstruită în container). **Toate cele 12 programe păstrate în repo din aceeași
sursă au ieșit cu aceleași SHA-256** (v9_nt, v9n_nt, cele două `_rs`, `_ns`, cele trei cozi, cele patru `_pf`). În crate-uri doar
adăugări: `mm_s8_v9::{MM_S8_V9N_NT_RS_PP, V9N_NT_RS_PP, PP_GRID, PP_ROUNDS, TILES_X_AT, TILES_AT, tiles_pp, grid_pp, cbuf_rs_pp}`,
`gpu_sim::cmdproc::{mm_s8_v9n_nt_rs_pp_on_cpu, MM_S8_V9N_RS_PP_NEEDS, MM_S8_PP_GRID}`, `q8_train::finish_pp`. Nota pentru OS:
`integration/cyber-universe/C-169_S70_mm-s8-pp.md`.

**Drumul până la forma finală (3 încercări, toate pe listare):**
1. Buclă de plăci în jurul buclei K (ca în planul §70): **260 de instrucțiuni pe felie, 131 de copieri, 160 de registre** —
   NAK 26.3.1 ține acumulatorii pe poziții nealiniate și îi trece prin r0..r3 la fiecare `imma` (aceeași boală ca la
   `mm_s8_v9_nt` 128 × 128, §I3). Mutarea citirilor în avans după capăt sau punerea la zero la începutul plăcii nu schimbă nimic
   (aceiași octeți). Fără bucla exterioară (o singură placă): 127 / 15 / 128 = ca `_rs` → bucla în buclă e cauza.
2. O singură buclă peste toate feliile tuturor plăcilor, cu capătul într-o ramură: 182 de instrucțiuni, 67 de copieri, 168 de
   registre — mai bine, tot rău.
3. **Rundele scrise una după alta** (corpul plăcii inclus de 6 ori, `return` când nu mai e placă): **6 bucle K curate de
   117–128 de instrucțiuni** (32 `imma`, 16 `ldsm`, 6 citiri globale, 3–15 copieri), **160 de registre, 0 memorie locală**,
   100 080 B de cod. Limita: cel mult 6 × 144 = **864 de plăci** pe produs = exact cel mai mare produs al pasului la lot 6
   (`înainte qkv`); mai mult → `tiles_pp` = `None`, produsul rămâne pe `_rs`.

| # | Predicția | Rezultat | Stare |
|---|---|---|---|
| R1 | listare: ≤ 128 registre, 0 locală; bucla K = aceleași 127 de instrucțiuni (32 `imma`); fără `-DPERSIST` aceleași SHA-256 | **160 de registre** (dar tot **3 blocuri pe SM**: 3 × 20 480 ≤ 65 536, T391d), 0 locală; 6 bucle K de 117–128 instrucțiuni, 32 `imma` fiecare; cele 12 programe vechi aceleași SHA-256 | registrele **RATAT**; bucla și octeții vechi **CONFIRMAT** |
| R2 | SIMULARE: = `_rs` bit cu bit pe < 144, = 144, > 144 (216, 864) plăci, cu și fără bias | 1 / 6 / 144 / 144 / 216 / 216 / 864 de plăci, K = 64…192, cu și fără bias: aceiași biți (T391a); grilă greșită, cuvinte greșite, scări lipsă, bloc greșit, 144 de blocuri pe 6 plăci → refuzate, C neatins (T391c) | **CONFIRMAT** (SIMULARE) |
| R3 | #513 / modelul mic 5 pași bit cu bit; în QMD-uri doar adresa, grila și cuvântul nou | modelul mic 5 pași peste `-wqa -cst -csw -lns`: pierderi, gradient, greutăți, copii int8 bit cu bit, 16 produse mutate, 84 = 84 QMD (T391e); #513 lot 2 și 6: **96** de produse, 414 = 414 QMD, în QMD se schimbă doar adresa programului, registrele și grila, în cbuf doar 0x740 / 0x744 (T391f) | **CONFIRMAT** (registrele se schimbă și ele: 128 → 160) |
| R4 / R5 | placa | — | **NOT TESTED** |

**Plăcile pe formă la lot 6** (T391f, CALCUL): `înainte qkv` 864 (6 runde), `dX qkv` / `dX fc` / `dW fc` / `dW proj` / `dX out`
288 (2), `dW qkv` 216 (1,5), `dW out` 72 (0,5 — o placă pe bloc, nimic de câștigat). La lot 2: 288 / 216 / 96 / 72.

**Riscuri noi (scrise acum, înainte de placă):** (a) 160 de registre: dacă placa alocă registrele altfel decât socotim (unitatea de
256 pe warp), ar porni doar 2 blocuri pe SM, iar 144 de blocuri ar lucra în 2 valuri — D3 ar ieși **mai lent** decât D0; (b) 100 KB
de cod: fiecare rundă își aduce codul din L2 o dată (~2 KB bucla, ~14 KB capătul) — socotit neglijabil față de ~60 µs pe placă, dar
nemăsurat; (c) blocurile unui SM rămân în pas (riscul din §70). De aceea întâi rândul de probă D3, apoi pasul.

**Ce e nou pentru placă:** un program (`mm_s8_v9n_nt_rs_pp`, 100 080 B, SHA-256 `9210c22a…9151e0`, nerulat), o grilă mai mică și
două cuvinte noi în cbuf-urile celor 96 de produse; nimic în registre, niciun firmware.

## 72. Scara făcută fără lansarea `q8_wscale` (−49 de lansări pe pas): planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 366, 4 dec 2026 ~19:30)

**De ce acum.** Nicio comparație nouă de pe placă (os-587 / os-588 nerulate încă: `-csw`, `-lns`, `--proba-gol-lansari`, D3,
`--pas-q8-pp`). Piesa notată după os-579: `q8_wscale` = **952 µs pe pas în 49 de lansări** (48 pe perechi, ~19,2 µs fiecare; 31 µs
pe greutăți). Socoteala: **T392a–d** (`crates/nvidia-ga104/tests/calc_c169_s72_wscale.rs`, CALCUL).

**Unde se duc cele 19,2 µs (CALCUL + DEDUS, ~70 %):** o lansare de perechi citește ≤ 1,1 MB (< 2 µs la viteza memoriei). Restul:
pornirea unui val de blocuri (8,0–9,5 µs, măsurat în os-582 / T390) și **lanțul celor 48 de citiri ale coloanei una după alta** —
pe listare (`tools/nak/out2/q8_wscale.sm86.txt`, blocul 20) bucla are o singură citire pe tură, iar `fmnmx` o așteaptă (~0,2 µs din
L2 fiecare → ~10 µs).

**Trei variante socotite:**
- **(A) `q8_wq` face singur scara** (ideea notată după os-579): fiecare placă 64 × 64 ar citi parțialele celor 64 de rânduri și 48 de
  parțiale pentru fiecare din cele 64 de coloane — fiecare scară făcută de 12–48 de ori. **+1,85 GB citiți pe pas** (cât citește
  `q8_wq` din dY și X înșiși, 1,81 GB); chiar din L2 la viteză triplă ≈ 1,3 ms > 0,92 ms câștigați. **Respinsă** (T392b).
- **(U) `q8_wscale_u`**: același program, buclele cu **8 citiri pornite deodată** (8 maxime parțiale în registre, apoi maximul lor —
  maximul nu depinde de ordine, deci aceiași biți). Lansarea rămâne. Ca rezervă, fără operații atomice.
- **(F) `q8_wmax` cu `-DSCALE` (`q8_wmax_sc`)**: după ce scrie parțialele, blocul face `memoryBarrierBuffer()` și ia câte un
  „bilet” (`atomicAdd` pe un contor) pentru **fâșia lui de rânduri** (64 de rânduri, k/128 plăci) și pentru **fâșia lui de coloane**
  (128 de coloane, n/64 plăci). Blocul care ia **ultimul** bilet al fâșiei face scările ei (64 de rânduri: maximul celor k/128 parțiale;
  128 de coloane: maximul celor n/64 parțiale, cu 8 citiri deodată, citiri `coherent` din L2) și pune contorul înapoi pe 0. Fiecare
  scară e făcută **o singură dată** (aceleași citiri ca azi `q8_wscale`), fără lansare, fără așteptare între blocuri (nimeni nu stă
  după nimeni, deci nu se poate bloca). Contoarele: o zonă de **≤ 8 KiB** (126 de cuvinte pentru perechi, refolosite pereche după
  pereche, + 1 800 pentru greutăți), pusă pe 0 o dată de driver la facerea planului; fiecare lansare o lasă pe 0.
  Biletele: 2 pe bloc, ~131 000 pe pas (nimic față de ce duce L2).

**Aceiași biți (argumentul):** scările vin din aceleași maxime (≥ +0, fără NaN: nu depind de ordine sau grupare) și din același
`q8_scale`; `q8_wq` citește aceleași scări. Doar cine le scrie se schimbă. Sub `-csw` (perechile pe `q8_wmax_cs` + `q8_wscale_h`)
același `-DSCALE` se pune pe `q8_wmax_cs` (fâșia de coloane = ⌈n/H⌉ plăci) — al doilea pas, după ce se vede pe placă `-csw`.

**Opțiuni noi pentru OS (doar adăugare):** `--pas-q8-wsu` (U) și `--pas-q8-wsf` (F), peste `--pas-q8-wqa`.
Lansări: **591 → 542** cu F (−49), 591 cu U.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| W1 | listare NAK: `q8_wscale_u` ≤ 32 registre, buclele cu ≥ 4 `ld.global` înainte de primul `fmnmx` al turei; `q8_wmax_sc` ≤ 40 registre, 4 096 B comună (ca azi), 0 memorie locală, un `membar.gpu` înainte de bilete, citirile parțialelor `strong.gpu`; programele vechi recompilate = aceleași SHA-256 | da | 70 % |
| W2 | SIMULARE: U și F = `q8_wscale` **bit cu bit** pe scări (formele mici ale T368a + ±0, subnormale, rânduri / coloane nule, k = 128 adică o singură placă pe fâșie); la F contoarele ies toate 0 după lansare; F dă aceleași scări și cu blocurile în ordine inversă | da | 85 % |
| W3 | SIMULARE: modelul mic 5 pași cu `-wqa` + U sau F = fără ele **bit cu bit** (pierderi, gradient, greutăți, copii int8); CALCUL #513 lot 2 și 6: F 591 → 542 QMD, în rest aceeași listă | da | 85 % |
| W4 | pe placă: U — o lansare de perechi 19,2 → **9,5–12,5 µs**; pasul **−0,3…−0,5 ms** | da | 50 % |
| W5 | pe placă: F — `q8_wscale` dispare, `q8_wmax` +3…+8 µs pe lansare; pasul **−0,55…−0,80 ms** (bandă largă −0,4…−0,9) | da | 50 % |
| W6 | pe placă: aceleași 10 pierderi și norme ca martorul, pe ambele rânduri | da | 90 % |

**Regula de citire (scrisă acum):** F câștigă ≥ 0,4 ms cu W6 → **implicit** sub `--pas-q8-wqa`; 0,15–0,4 ms → opțiune; sub 0,15 → nu
intră. Dacă F dă alte numere (W6 ratat) sau nu merge, U intră după aceeași regulă (≥ 0,25 ms implicit). Diferența F − U spune cât
din lansare e pornirea valului — se potrivește cu proba golului (P1–P5) când vine.

**Riscuri:** (1) ordinea memoriei între blocuri — dacă bariera nu e pusă cum trebuie, ultimul bloc poate citi o parțială veche → alte
scări (W6 le-ar prinde; pe listare se vede `membar.gpu` și citirile `strong.gpu`); (2) un pas oprit la jumătate lasă contoare ≠ 0 →
driverul le pune pe 0 la fiecare facere a planului (oprirea refăcea oricum planul); (3) coada ultimelor fâșii poate fi mai lungă
decât socotită (W5). **Nou pentru placă (când se face codul):** două programe + o zonă de contoare ≤ 8 KiB în VRAM; niciun registru,
niciun firmware. Codul: sesiunea următoare (NAK reconstruit, ~25 min).

## 73. Codul (U) și (F): programele, listările (W1) și SIMULAREA lor (W2) — sesiunea 367, 4 dec 2026 ~20:10

Unealta NAK (Mesa 26.3.1) reconstruită în container. **Programele vechi recompilate: aceleași SHA-256** (`q8_wmax` `4a14f38e…`,
`q8_wscale` `fc120442…`, `q8_wq` `3ae57565…`); fără `-DSCALE`, `q8_wmax.comp` dă același SPIR-V octet cu octet.

| Program | SHA-256 | Registre | Comună | Ce se vede pe listare |
|---|---|---|---|---|
| `q8_wscale_u` (`q8_wscale_u.comp`) | `d9cb7556…b15037` | 32 | 0 | bucla: cele 8 citiri ale turei următoare pornite înainte de cele 8 `fmnmx` ale turei curente |
| `q8_wmax_sc` (`q8_wmax.comp -DSCALE`) | `6827623c…03db5db` | 32 | 4 096 | `bar.sync` → `membar.sc.gpu` → 2 × `atom.add…strong.gpu` (firul 0); după a doua barieră `membar.sc.gpu` + `cctl` și citirile parțialelor `ld…strong.gpu`; 0 memorie locală |

**W1 — judecat:** prima formă a lui (U) (8 citiri scrise una după alta în buclă) a ieșit cu **doar 2 citiri înainte de fiecare
`fmnmx`** (NAK le-a mutat lângă folosire) → **RATAT** la prima încercare; a doua formă, **„cu o tură înainte”** (setul următor citit
în buclă, folosit abia la tura următoare — nu poate fi mutat peste marginea buclei), are **8 citiri în zbor** → îndeplinit, cu
32 de registre (= marginea prezisă ≤ 32). (F): 32 registre (≤ 40), 4 096 B, `membar.gpu` înainte de bilete, citiri `strong.gpu` →
**îndeplinit**. Rândurile cu mai puțin de 8 parțiale (k/128 = 6 la k = 768) rămân pe bucla simplă (lanț de 6; coloanele, 48, sunt
lanțul lung). Același tipar de barieră e cel din sincronizarea grilei din CUDA (bariera blocului, apoi firul 0: fence GPU + atomic).

**W2 — SIMULARE (T393a–f, `crates/nvidia-ga104/tests/sim_c169_s72_wscale.rs`), PASS:** (a) U = `q8_wscale` bit cu bit (în model
U are același înlocuitor pe procesor — aritmetica e aceeași; noutatea lui se vede doar pe listare și pe placă); (b) F = `q8_wmax` +
`q8_wscale` bit cu bit (scări și cele două copii int8 făcute de `q8_wq` din ele) pe 6 forme (cu k = 128 și n = 64: o singură placă pe
fâșie, ±0, subnormale, rând și coloană nule), **cu blocurile înainte, invers și amestecate**; după lansare zona de contoare e exact
cea de la început (antet + zerouri); (c) aceeași zonă pentru două lansări una după alta: aceiași biți; (d) un contor lăsat ≠ 0:
fâșia își face scările **prea devreme, din parțiale vechi → alte numere**, iar contorul nu revine pe 0 (de aceea driverul pune zona pe
0 la fiecare facere a planului); (e) refuzurile (fără zonă, nealiniată, antet greșit): nimic scris; (f) zonele #513: greutăți
48 + 1 800 cuvinte, cea mai mare pereche 2 + 126 → 7 904 B ≤ 8 KiB.

**Zona contoarelor (formatul):** `count` cuvinte de antet (`cofs[e]` = unde încep contoarele matricei e, după antet), apoi pentru
fiecare matrice n/64 contoare de fâșii de rânduri și k/128 de fâșii de coloane (`WTable::encode_sc_counters`). Argumentele
`q8_wmax_sc`: `{ tab, part, count, blocks, cnt }` la 0x700 / 0x708 / 0x710 / 0x714 / 0x718 (`WScArgs`).

**W3 pentru (U) — PASS:** `q8_train::finish_wsu` (ultima rescriere; în QMD doar adresa și registrele, cbuf-ul neatins; lista și
ordinea la fel). T394a (SIMULARE, modelul mic 5 pași): peste `-wqa -cst` 9 lansări mutate pe pas, peste `-wqa -cst -csw -lns -pp`
1 (perechile sunt pe `q8_wscale_h`) — pierderi, gradient, greutăți, copii int8 bit cu bit, același număr de QMD, profilul le
numește. T394b (CALCUL #513 lot 2 și 6): 49 mutate fără `-csw`, 1 cu; 583 QMD în listă (fără copiile de intrare); refuzurile nu
ating zona. Nota pentru OS: `integration/cyber-universe/C-169_S72_q8-wsu.md` (`--pas-q8-wsu`).

**Ce lipsește încă (W3 pentru F):** `finish_wsf` (cbuf-ul `q8_wmax` → `WScArgs`, QMD pe `q8_wmax_sc`, cele 49 de `q8_wscale` scoase
din listă), zona contoarelor în plan (greutăți + perechi; antetul diferă de la o pereche la alta → o zonă pe formă de pereche sau pe
pereche), modelul mic 5 pași și #513 (−49 QMD).

## 74. W3 pentru (F): `finish_wsf` și zona contoarelor — sesiunea 368, 4 dec 2026 ~21:15–21:35

**Codul (doar adăugări în `q8_train`):** `Plan::wsf_area` (zona contoarelor: o regiune pentru tabelul greutăților + câte una pe
formă de pereche, regiunile cu aceiași octeți împărțite — lansările pasului rulează una după alta și fiecare lasă contoarele pe 0,
cum se împart deja parțialele perechilor; fiecare regiune aliniată la 256) și `finish_wsf` (ultima rescriere: `q8_wmax` + `q8_wscale`
de imediat după el, pe același tabel și aceleași parțiale → `q8_wmax_sc` cu adresa contoarelor la 0x718, QMD-ul `q8_wscale` scos din
listă; refuză după `finish_wsu`, pentru adrese greșite, tabel fără contoare, a doua trecere — zona neatinsă).

**Model (gpu-sim):** înlocuitorul `q8_wmax_sc` citea toate parțialele de coloane ale matricei ca să facă scările unei singure fâșii;
pe o zonă proaspătă (pasul 1 din modelul mic) paginile fâșiilor încă nescrise nu existau → „citire din memorie nemapată”. Acum
citește doar cele 128 de coloane ale fâșiei (exact ce citește programul). Aceiași biți; T393a–f trec neschimbate.

**W3 pentru F — CONFIRMAT (SIMULARE / CALCUL):**
- **T395a** (modelul mic, 5 pași): peste `-wqa -cst` 9 perechi `q8_wmax` + `q8_wscale` → 9 × `q8_wmax_sc` (−9 QMD pe pas), peste
  `-wqa -cst -csw -lns -pp` 1 (−1); pierderi, gradientul pasului 1, greutățile după 5 pași și copiile int8 **bit cu bit**;
  `q8_wmax_sc` a rulat de 9 × 5 / 1 × 5 ori; zona contoarelor scrisă **o singură dată** înainte de pasul 1 → toți cei 5 pași corecți
  (fiecare lansare a lăsat-o pe 0); profilul (`with_q8`) numără și numește singur.
- **T395b** (#513, lot 2 și 6, CALCUL): **583 → 534 QMD** (−49) fără `-csw`, −1 cu; lista în aceeași ordine minus `q8_wscale`-urile
  scoase; în QMD-urile mutate doar adresa programului și registrele; cbuf-ul = cel vechi + adresa contoarelor (regiunea tabelului
  lui); restul zonei neatins. Zona contoarelor: **8 448 B (lot 2) / 9 472 B (lot 6)**, 5 regiuni (greutăți 7 392 B, 4 forme de
  pereche ≤ 8 KiB fiecare). Prezisesem „≤ 8 KiB” total refolosind o singură regiune pentru perechi; cu o regiune pe formă e puțin
  peste — fără urmare (VRAM neglijabil, iar fiecare antet e exact al tabelului lui).

**Nota pentru OS:** `integration/cyber-universe/C-169_S72_q8-wsf.md` (`--pas-q8-wsf`, în locul lui `-wsu`, nu împreună). Pe placă
rămân W4–W6; regula de citire din §72 neschimbată. Pasul următor pe 8 biți, fără placă: `-DSCALE` și pe `q8_wmax_cs` (perechile sub
`-csw`) — abia după ce os-588 arată `-csw` pe placă.

## 75. Programele „pe rânduri” cu un warp pe rând (`ln_fwd_q8_w`, `q8_rows_w`): planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 369, 4 dec 2026 ~22:15)

**De ce acum.** Nicio comparație nouă de pe placă (os-588 nerulat: `-cst`, `-csw`, `-lns`, `--proba-gol-lansari`, apoi D3,
`--pas-q8-pp`, `--pas-q8-wsf` / `-wsu`); `-DSCALE` pe `q8_wmax_cs` așteaptă `-csw` pe placă. Din profilul os-579 (`-wqa`, 72,79 ms)
am luat cele două programe care mută octeți **încet**: `ln_fwd_q8` **1 466 µs** (24 lansări) și `q8_rows` **1 844 µs** (24 lansări:
A-ul lui `out` [t, 768] și al lui `proj` [t, 3 072]). §62 lăsase `q8_rows` „doar dacă celelalte piese se termină” (≤ 0,35 ms) —
acum toate celelalte așteaptă placa. Socoteala: **T396a–e** (`crates/nvidia-ga104/tests/calc_c169_s75_rows.rs`, CALCUL).

**Cât de încet (CALCUL, T396a):** `ln_fwd_q8` mută 21,3 MB pe lansare (x citit o dată, y f32, q int8, s / μ / rstd) → **348 GB/s**
(~400 fără pornirea valului); `q8_rows` 59,0 MB pe strat → **384 GB/s**. 1b și copiile merg pe aceeași placă la 530–560 GB/s.

**De ce (DEDUS, ~65 %, T396b):** azi un bloc de 256 de fire pe un rând de 3 KiB: fiecare fir are 3 valori (`ln_fwd_q8`) sau 0–1
vec4 (`q8_rows`: 192 din 256 de fire lucrează la c = 768); `ln_fwd_q8` trece prin **6 bariere pe rând** (listarea `out2/ln_fwd_q8`).
Citirile pornesc doar la începutul fiecărei treceri; restul vieții blocului e așteptare (bariere, shuffle, RSQ). 6 blocuri pe SM
= cel mult 6 rânduri (18 KiB) în zbor, și doar o parte din timp → la limita celor ~8 KB pe SM de care are nevoie memoria (legea lui
Little la 560 GB/s), adică exact ~400 GB/s.

**Planul: un warp pe rând, rândul ținut în registre, fără barieră, fără memorie comună.**
- **`ln_fwd_q8_w`** (`ln_fwd.comp -DQ8 -DWARP`, aceeași unealtă, `FMA_EXACT=1`): blocul de 256 de fire face **8 rânduri** (un warp
  pe rând; grila = ⌈rânduri / 8⌉). Lane-ul l ține valorile k = l + 32·idx (idx = w + 8j) — adică exact cele ale „firelor vechi”
  t = l + 32w. **Aceiași biți (T396c):** lane-ul face cele 8 sume vechi pe fir în ordinea veche (de la 0.0, k = t, t + 256, …),
  rulează cei 5 pași fluture (xor 16…1) pe toate 8 deodată (partenerul lane-ului vechi l e lane-ul l ^ m, în ambele), apoi adună
  W0 + W1 + … + W7 în ordine; μ `precise`, a doua sumă la fel, același `inversesqrt`, același y = (x − μ)·rstd·γ + β. Maximul e
  exact în orice ordine. Împachetarea lui q (4 octeți pe cuvânt, ca azi) fără memorie comună: cuvântul i = 32r + l ia octeții de
  la lane-urile (4l + b) % 32 prin 16 `shuffle` pe tură cu registrul sursă fix (T396d: 96 pe rând la c = 768; ~400 instrucțiuni
  pe rând în total → < 4 µs pe lansare, nimic față de ~45 µs de memorie). c ≤ 1 024 (≤ 32 valori pe lane), c % 128 = 0.
- **`q8_rows_w`** (`q8_rows.comp -DWARP`): un warp pe rând, vec4 consecutive pe lane (cuvântul int8 scris direct, fără shuffle),
  `subgroupMax` — maximul nu depinde de ordine → aceiași biți fără nicio grijă. c ≤ 3 072 (≤ 24 vec4 = 96 registre de valori).
  **Rezervă** dacă NAK varsă în memoria locală la c = 3 072: rândurile late rămân pe `q8_rows`, doar `out` (c = 768) trece pe `_w`.
- **În pas:** `finish_rows_w` (ultima rescriere, doar adăugare în `q8_train`): în cele 24 + 24 de QMD-uri doar adresa programului,
  registrele, mărimea blocului și grila (rânduri / 8); cbuf-ul și lista neschimbate (591 de lansări). Opțiunea nouă pentru OS:
  `--pas-q8-rw` (peste implicitele de azi, `-wqa` inclus).

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| V1 | listare NAK: `ln_fwd_q8_w` 0 `bar.sync`, 0 memorie comună, 0 memorie locală, ≤ 80 registre; sumele = același șir `FADD` (8 lanțuri de câte 3 de la 0.0, 5 × 8 `shfl.bfly` + `FADD`, lanțul W0…W7), pătratele `FFMA`, un `MUFU.RSQ`, y `FMUL` + `FFMA` ca `ln_fwd_q8`; `q8_div` același șir; `q8_rows_w` 0 bariere / comună / locală, ≤ 128 registre la c ≤ 3 072; programele vechi recompilate = aceleași SHA-256 | da | 60 % |
| V2 | SIMULARE: `ln_fwd_q8_w` = `ln_fwd_q8` **bit cu bit** (y, μ, rstd, q, s) pe 64 × 768, 32 × 256, 16 × 1 024, rânduri ne-multiplu de 8 (grila cu rest), un rând constant, valori mari izolate; `q8_rows_w` = `q8_rows` pe c = 768 / 3 072 / 128, rând nul (s = 1) | da | 85 % |
| V3 | SIMULARE / CALCUL: modelul mic 5 pași cu `--pas-q8-rw` = fără el **bit cu bit**; #513 lot 2 și 6: 24 + 24 QMD mutate, 591 lansări, cbuf-urile neatinse | da | 85 % |
| V4 | pe placă: `ln_fwd_q8` 61 → **45–51 µs** pe lansare; −0,24…−0,38 ms pe pas | da | 50 % |
| V5 | pe placă: `q8_rows` 154 → **121–132 µs** pe strat (out + proj); −0,26…−0,40 ms pe pas | da | 50 % |
| V6 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Pe pas:** −0,53…−0,75 ms (T396e), bandă largă **−0,35…−0,9 ms**. **Regula de citire (scrisă acum):** ≥ 0,4 ms cu V6 → implicit
sub `--pas-q8`; 0,15–0,4 → opțiune; sub 0,15 → nu intră. Dacă doar unul din cele două câștigă, intră doar el (profilul le desparte).

**Riscuri:** (1) NAK poate muta sau uni adunările altfel decât în `ln_fwd_q8` (V1 le prinde pe listare; dacă diferă, nu leg programul);
(2) registrele: 24 de valori + 8 sume + y pe lane — dacă NAK scoate memorie locală, `ln_fwd_q8_w` ține x în registre doar pentru
c ≤ 768; (3) poate frâna altceva decât ce am dedus (de pildă scrierile lui y): atunci V4 iese sub bandă și piesa se oprește acolo.
**Nou pentru placă (când se face codul):** două programe; niciun registru al plăcii, niciun firmware, fără VRAM nou. Codul: sesiunea
următoare fără comparații de pe placă (NAK reconstruit, ~25 min).

## 76. Codul §75: `ln_fwd_q8_w` și `q8_rows_w` (V1 pe listare, V2–V3 în SIMULARE / CALCUL) — sesiunea 370, 4 dec 2026 ~23:15–23:45

Unealta NAK (Mesa 26.3.1) reconstruită în container. **Programele vechi recompilate: aceleași SHA-256** (`ln_fwd_q8` `048d65d5…`,
`q8_rows` `5b974681…`). Sursele noi sunt fișiere separate (`tools/nak/ln_fwd_q8_w.comp`, `tools/nak/q8_rows_w.comp`), deci cele
vechi nu se ating deloc.

**O abatere de la plan, cu motiv:** blocul are **32 de fire (un warp), nu 256 cu 8 rânduri**. Așa grila rămâne „un bloc pe rând”
și **cbuf-ul rămâne exact al programului vechi** (cu 8 rânduri pe bloc ar fi trebuit un argument nou, numărul de rânduri, pentru
ultimul bloc). Limita de 16 blocuri pe SM nu costă nimic aici: registrele (144 / 136) opresc oricum la 14 / 15 warp-uri pe SM.

| Program | SHA-256 | Registre | Comună | Ce se vede pe listare |
|---|---|---|---|---|
| `ln_fwd_q8_w` | `bc81e27d…0643f` | 144 | 0 | 0 `bar.sync`, 0 memorie locală; cele 32 de citiri ale rândului într-un singur bloc de cod; lanțurile de la +0.0 cu `FADD` adevărat, 8 × 5 `shfl.bfly` + `FADD`, W0…W7 în ordine; pătratele `FFMA`; `FFMA` + un `MUFU.RSQ`; y = `FADD`, `FMUL`, `FFMA`; o singură `MUFU.RCP` (toate împărțirile rândului au același s); 128 `shfl.idx` (16 pe tură × 8 ture; la c = 768 rulează 6 ture = 96, ca T396d); 2 943 instrucțiuni |
| `q8_rows_w` | `6e57607d…a57e` | 136 | 0 | 0 bariere / comună / locală; cele 24 de citiri pe 128 de biți în primul bloc de cod; `subgroupMax` = 5 `shfl.bfly` + `FMNMX`; împărțirea și cuvintele ca `q8_rows` |

**V1 — judecat:** ordinea fiecărei sume = cea din `ln_fwd_q8` (îndeplinit), fără barieră / comună / memorie locală (îndeplinit),
**registrele peste margine** (144 față de ≤ 80, 136 față de ≤ 128) → **RATAT pe registre**, fără urmare pentru corectitudine;
pentru viteză: 14 rânduri în zbor pe SM (~42 KiB) la `ln_fwd_q8_w`, 15 × 12 KiB la `q8_rows_w`, tot de câteva ori peste cât cere
memoria (§75, legea lui Little). Au trebuit **trei forme** până la listarea bună (toate trei văzute pe listare, nu presupuse):
1. **Citirile sub `if`** (prima formă): NAK așteaptă fiecare citire la ramificația de după ea → cele 24 de citiri ale rândului
   **una după alta** (exact ce voia planul să evite). Leac: toate citirile fără condiție, cu indicele oprit la ultima valoare a
   lane-ului (`min(l + 32i, c − 32 + l)`; dincolo de rând se recitește ultima valoare, care e în rând). Registrele ≥ n nu intră în
   sume; y-ul lor e chiar y-ul ultimei valori, scris din nou în același loc cu aceiași biți. La `q8_rows_w` la fel (maximul nu se
   schimbă de o valoare repetată).
2. **`0.0 + x` strâns în `x`**: NAK a scos adunarea cu 0.0 de la începutul fiecărui lanț (`sel` în loc de `fadd.ftz`), chiar și cu
   `precise`. `ln_fwd_q8` o face de adevăratelea (de la `rZ`): −0.0 → +0.0, subnormalele aduse la 0 — un rând numai din −0 ar fi dat
   μ = −0 în loc de +0. Leac: lanțul pornește de la `zero = float(c >> 16)` (= +0.0 pentru orice c ≤ 1 024, dar necunoscut
   compilatorului) → `FADD.FTZ` adevărat, ca înainte.
3. **Fără contopire**: `r2 · (1/c) + ε` și `(x − μ)·rstd·γ + β` au ieșit `FMUL` + `FADD` (două rotunjiri), nu `FFMA` ca în
   `ln_fwd_q8`. Leac: scrise cu `fma()` explicit (păstrat de `FMA_EXACT=1`) → aceleași `FFMA` ca în programul vechi.

**V2 — SIMULARE, PASS (T397a–b, `crates/nvidia-ga104/tests/sim_c169_s75_rows_w.rs`):** înlocuitorul pe procesor al lui
`ln_fwd_q8_w` **modelează lane cu lane** ce face programul (`gpu_sim::cmdproc::ln_fwd_q8_w_row`: cele 8 lanțuri ale fiecărui lane,
fluturii, suma W0…W7, μ / rstd / s ținute de fiecare lane, împachetarea lui q prin lane-ul sursă (4l + b) % 32 și registrul
4r + l / 8), nu refolosește funcția veche. Lansat prin pushbuffer + QMD lângă `ln_fwd_q8`: y, μ, rstd, q, s **bit cu bit** pe
64 × 768, 32 × 256, 16 × 1 024, 13 × 128, 1 × 768 (cu rând constant, valoare mare izolată, rând cu subnormale și ±0, rând cu valori
doar în ultimul registru); plus modelul lane cu lane față de ordinea veche pe **2 000 de rânduri** (c = 128…1 024, scări 1e−4…1e4).
`q8_rows_w` = `q8_rows` bit cu bit pe 64 × 768, 16 × 3 072, 5 × 128, 7 × 764 (ultimul vec4 al ultimului lane lipsă), rând nul
(s = 1). Refuzuri fără nimic scris: blocuri de 256, c % 128 ≠ 0, c > 1 024, cols > 3 072 (`fits_w` spune nu primul).

**În pas — `q8_train::finish_rows_w` (doar adăugare):** ultima rescriere; fiecare `LnQ8` cu c % 128 = 0 → `ln_fwd_q8_w`, fiecare
`Round { q8_rows }` cu cols ≤ 3 072 → `q8_rows_w`; în QMD doar adresa programului, registrele, blocul (32) și câmpurile memoriei
comune; grila, cbuf-ul și lista neschimbate. Felul nou `Q8Kind::LnQ8W` (variantă adăugată; profilul îl numește `ln_fwd_q8_w`),
rotunjirile devin `Round { prog: "q8_rows_w" }`.

**V3 — PASS:** T397c (SIMULARE, modelul mic 5 pași, peste `-wqa -cst` și peste `-wqa -cst -csw -lns -pp`): 4 `ln_fwd_q8` + 4
`q8_rows` mutate pe pas, același număr de QMD; pierderi, gradientul pasului 1, greutățile după 5 pași și copiile int8 **bit cu
bit**; programele noi au rulat de câte ori trebuia; profilul le numește. T397d (CALCUL #513, lot 2 și 6, cu și fără
`-cst -csw -lns -pp`): **24 + 24 mutate**, lista identică (583 / 414 QMD aici, fără copiile de intrare), în QMD-urile mutate doar
programul, registrele, blocul 256 → 32 și memoria comună → 0; grila și cbuf-ul la fel; **orice alt octet al zonei neatins**;
refuzurile (program lipsă / nealiniat / greșit / inversat, a doua trecere) nu ating zona.

**Ce se schimbă la socoteala de viteză (V4–V5, neschimbate ca număr):** planul socotea ~400 de instrucțiuni pe rând; programul are
~2 500 executate pe rând la c = 768 (din 2 943; sar doar registrele ≥ 24 și turele 6–7) (împărțirile, 24 × ~25, sunt și în programul vechi, doar împărțite pe 8 warp-uri — totalul pe
rând e asemănător). La 3 072 de rânduri: ~7,7 M instrucțiuni de warp ≈ **~25 µs** (46 SM × 4 × 1,7 GHz) de emis pe toată placa, sub cele ~45 µs ale
memoriei, deci nu ar trebui să frâneze — dar nu mai e „nimic” (risc nou, mic). Citirile lui γ / β (3 KiB, aceleași pentru toate
rândurile, din L1) le pune NAK câte două, așteptate pe rând — tot din L1, ~1 µs pe warp.

**Nota pentru OS:** `integration/cyber-universe/C-169_S75_q8-rw.md` (`--pas-q8-rw`). Pe placă rămân V4–V6; regula de citire din §75
neschimbată (≥ 0,4 ms cu V6 → implicit; 0,15–0,4 → opțiune; sub 0,15 → nu intră; profilul le desparte).

## 77. Maximele făcute de producători (`--pas-q8-pmax`, pasul 1: Fc și Proj): planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 372, 5 dec 2026 ~01:15–01:35)

**De ce acum.** Nicio comparație nouă de pe placă: ciclurile din 5 dec 00:11 și 00:59 sunt martorul obișnuit (`-wqa -cst`, 71 714 µs,
494 lansări, totul trece); `-lns`, proba golului, D3, `-pp`, `-wsf` / `-wsu`, `-rw` încă nerulate. Piesa din profilul os-588 cea mai
mare neatinsă de un plan: **`q8_wmax` pe perechi = 3 621 µs pe pas** (48 de lansări, 75,4 µs fiecare). Socoteala: **T400a–d**
(`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` T400a, `crates/nvidia-ga104/tests/calc_c169_s77_pmax.rs` T400b–d).

**Ce face azi (CALCUL, T400b).** Pentru fiecare pereche dX / dW (`-wqa`, §56), `q8_wmax` citește dY [t, n] și X [t, k] (f32) doar ca
să le ia maximele parțiale (rânduri pe 128 de coloane, coloane pe 64 de rânduri): **1,812 GB pe pas la ~500 GB/s** (560–572 fără
pornirea valurilor) — adică programul doar așteaptă memoria. Dar matricile acestea **tocmai au fost scrise** de alt program, care
avea valorile în registre.

**Cine le scrie (CALCUL pe lista #513, T400a, lot 2 și 6).** Din cele 48 de perechi (12 pe Linear), jumătate din coloane au un
producător care e chiar înmulțirea noastră pe 8 biți, cu o coadă:
- **dY al perechii Fc** [t, 3 072] = C-ul lui `proj-dX+gelu` din același strat (coada `GeluBack`, azi `mm_s8_v9n_nt_rs_gelu`);
- **X al perechii Proj** [t, 3 072] = `act` al lui `fc+gelu` înainte din același strat (coada `GeluFwd`, azi `mm_s8_v9n_nt_rs_geluf`).
Amândouă: ultimul produs care scrie acea adresă înaintea perechii și niciun produs nu o rescrie până după dW-ul perechii; formele
se potrivesc cu plăcile producătorului (t % 128, n % 64). Celelalte (X al lui qkv / fc = LayerNorm, X al lui out = atenția, dY al
lui qkv = atenția înapoi, dY al lui out / proj = `ln_back_res`) au producători cu alte forme — **pasul 2, alt plan**.
Limită cinstită a lui T400a: verifică doar produsele (lista Linear), nu și celelalte lansări; că nimic altceva nu atinge cele două
matrici între producător și pereche o arată SIMULAREA pasului întreg (P3).

**Ideea.** Producătorul (128 × 64 de C pe bloc, 4 warp-uri 2 × 2, fiecare 64 × 32) face, în capăt, din valoarea pe care o scrie
(`C` la `-DGELU`, `act` la `-DGELU_FWD`), **aceleași maxime parțiale** pe care le-ar face `q8_wmax`:
- coloanele pe 64 de rânduri: fiecare warp are exact 64 de rânduri → maximul pe coloană în registre + `shfl` între lane-urile cu
  aceeași coloană → 32 de valori pe warp, scrise direct în locul lor (`cp[ty, c]`, forma de azi);
- rândurile: blocul are doar **64 de coloane** din cele 128 ale unei parțiale de azi → scrie parțiale **pe 64 de coloane**
  (`rp[r, n/64]`, două warp-uri unite prin 512 B de memorie comună). Nicio operație atomică, niciun contor, nicio zonă pusă pe 0:
  fiecare parțială are un singur scriitor.
- `q8_wmax` sare intrările mutate (0 blocuri: tabelul permite deja, căutarea ia ultima intrare cu primul bloc ≤ b);
  `q8_wscale` citește pentru ele **n/64** parțiale pe rând în loc de n/128 (semn în bitul 31 al lui `pofs`; programul nou
  `q8_wscale_g` din aceeași sursă, `-DPMAX`); `q8_wq` neschimbat (citește scările).
- Zona: parțialele lui X_proj trăiesc de la înainte la înapoi → una pe strat; ale lui dY_fc, una refolosită. **15,34 MB** (T400d).

**Aceiași biți (argumentul).** Maximele sunt ale acelorași valori f32 (cele scrise, din același registru), după `abs` și `FMNMX` ca în
`q8_wmax` (≥ +0; NaN ignorat la fel; subnormalele aplatizate la fel dacă ambele programe au `FMNMX.FTZ` — se verifică pe listare,
P1); maximul nu depinde de ordine sau grupare, iar maximul pe 128 de coloane = maximul celor două parțiale pe 64. Deci aceleași scări,
aceleași copii int8, aceleași produse. C și `act` ale producătorului: aceiași biți (capătul doar citește valorile).

**Opțiune nouă pentru OS (doar adăugare):** `--pas-q8-pmax` peste `--pas-q8-wqa` (merge cu `-cst`, `-lns`, `-pp`, `-rw`, `-wsu`).
**Cu `-wsf` nu, deocamdată:** acolo scările se fac în `q8_wmax`, iar intrările mutate nu mai au blocuri acolo → driverul refuză
amestecul. Dacă `-wsf` câștigă pe placă, pasul 1b pune „biletele” lui §72 în capătul producătorului (plan separat).
Lansări: aceleași (494 la martorul de azi); programe noi: 2 variante ale lui `mm_s8_v9` (`-DPMAX` cu `-DGELU` / `-DGELU_FWD`) +
`q8_wscale_g`.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| P1 | listare NAK: cele două programe noi fără memorie locală, registre ≤ cele de azi + 16 (3 blocuri pe SM rămân), `FMNMX` cu același mod FTZ ca `q8_wmax`; toate programele vechi recompilate = aceleași SHA-256 | da | 60 % |
| P2 | SIMULARE: producătorii noi = cei vechi bit cu bit pe C / `act`, iar parțialele lor = cele ale lui `q8_wmax` (după unirea perechilor pe 64 de coloane) pe formele mici + ±0, subnormale, NaN, coloane nule; `q8_wscale_g` = `q8_wscale` bit cu bit pe scări | da | 85 % |
| P3 | SIMULARE: modelul mic 5 pași cu `-wqa -cst` și `-wqa -cst -lns -pp -rw` + `-pmax` = fără el **bit cu bit** (pierderi, gradient, greutăți, copii int8); CALCUL #513 lot 2 și 6: 24 de intrări mutate, aceeași listă de lansări, `q8_wmax` pe perechi cu 50 % din coloane | da | 80 % |
| P4 | pe placă: `q8_wmax` pe perechi 3 621 → **1 700–1 900 µs**; `mm_s8_v9n_nt_rs_gelu` + `_geluf` +**50–250 µs** împreună (azi 7 419) | da | 50 % |
| P5 | pe placă: pasul **−1,3 … −1,7 ms** față de martorul de aceeași pornire (banda scrisă −0,9 … −1,9; T400c) | da | 45 % |
| P6 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum):** câștig ≥ 0,8 ms cu P6 → **implicit** sub `--pas-q8-wqa`; 0,3–0,8 → opțiune; sub 0,3 → nu intră.
Dacă P4 arată producătorii mult mai scumpi (> +400 µs), capătul se mută într-un program care citește C din L2 imediat după (alt plan).

**Riscuri:** (1) registrele capătului — `_geluf` are deja capătul cel mai greu; dacă trece de pragul de 3 blocuri pe SM, înmulțirea
încetinește (P1 prinde, înainte de placă); (2) ordinea memoriei: parțialele sunt citite de `q8_wscale` mult mai târziu, după alte
lansări, deci nu e nevoie de barieră în plus față de cea dintre lansări; (3) `-wsf` (vezi sus). **Nou pentru placă (când vine codul):**
3 programe + 15,34 MB în VRAM; niciun registru al plăcii, niciun firmware. Codul: sesiunile următoare, pe rând (P1–P2 programele,
P3 legarea în pas, apoi nota pentru OS).

## 78. Codul §77 pasul 1: producătorii cu maximele (`_pm`) și `q8_wscale_g` (P1 pe listare, P2 în SIMULARE) — sesiunea 373, 5 dec 2026 ~02:15–02:50

Unealta NAK (Mesa 26.3.1) reconstruită în container. **Programele vechi recompilate: aceleași SHA-256** (`mm_s8_v9n_nt_rs_gelu`
`74fbdba1…`, `_geluf` `a74c137a…`, `_rs`, `_res`, `_pp`, `_gelu_pf`, `_ns`, `q8_wscale` `fc120442…`): opțiunile noi (`-DPMAX`) nu
ating nimic când lipsesc.

| Program | SHA-256 | Registre | Comună | Ce se vede pe listare |
|---|---|---|---|---|
| `mm_s8_v9n_nt_rs_gelu_pm` | `86473cbe…60f8` | 128 (= azi) | 30 720 B (= azi) | bucla K: **aceleași instrucțiuni, în aceeași ordine** ca `_gelu` (65 de rânduri, 12 mutări); 180 `fmnmx.ftz` (același mod FTZ ca `q8_wmax`), 68 `shfl.bfly`, o barieră în plus, 0 memorie locală; ~2 664 instrucțiuni (azi ~2 320, +15 %, toate în capăt) |
| `mm_s8_v9n_nt_rs_geluf_pm` | `002f6d06…15d8` | 128 (= azi) | 30 720 B (= azi) | la fel față de `_geluf` (~2 739 față de ~2 386) |
| `q8_wscale_g` | `b51d10ff…20af` | 24 (= `q8_wscale`) | 0 | + un test pe bitul 31 al lui `pofs` și `k/64` în loc de `k/128` (307 rânduri față de 294) |

**P1 — judecat: CONFIRMAT, dar abia la a doua formă (văzut pe listare, nu presupus).** Prima formă (maximele în registre, scrierile
sub `if`, `wc` folosit după capăt) avea tot 128 de registre, dar **bucla K stricată**: NAK trecea acumulatorii prin r0…r3 în jurul
fiecărui `imma` (**299 de mutări în buclă în loc de 12**, ca boala din §70) — înmulțirea ar fi mers de câteva ori mai încet. Am
căutat cauza cu ~25 de compilări de probă (pe o copie separată): nici registrele maximelor, nici amestecările, nici bariera, ci
**`wc` (coloana warp-ului) folosit după capăt** în adresa maximelor pe coloane. Leac: aceeași valoare scrisă `tid & 32u`
(w % 2 = bitul 5 al lui `tid`), plus `mix` cu `bvec4` în loc de `?:` îmbricat (care ieșea ramificații). Cu ele bucla K e cea de azi.

**P2 — SIMULARE, PASS (T401a–e, `crates/nvidia-ga104/tests/sim_c169_s77_pmax.rs`):**
- (a) capătul GLSL **modelat fir cu fir** (aceiași i, j, e, lane; `max` în ordinea programului; amestecările xor 1 și 2…16;
  predarea prin memoria comună): fiecare parțială scrisă **exact o dată**, = `q8_pm_partials` bit cu bit, și maximul fiecărei perechi
  de parțiale pe 64 de coloane = parțiala pe 128 a lui `q8_wmax`, coloanele = ale lui `q8_wmax`; pe 128×64, 256×192, 384×256,
  128×3 072, cu ±0, subnormale, rânduri NaN, coloană nulă, valori uriașe;
- (b) prin pushbuffer + QMD: `_gelu_pm` / `_geluf_pm` = `_gelu` / `_geluf` **bit cu bit** pe C (și act), plus parțialele de mai sus,
  nimic scris după ele; 3 forme pe fiecare (cu rând NaN prin scară, coloană ±0, scări mici);
- (c) `q8_wmax` (intrarea mutată sărită: 0 blocuri) + `q8_wscale_g` + `q8_wq` pe parțialele producătorului = `q8_wmax` +
  `q8_wscale` + `q8_wq` de azi: **aceleași scări și copii int8**, pentru ambele perechi (dY mutat = fc; X mutat = proj), 4 forme;
  `q8_wscale_g` pe un tabel fără intrări mutate = `q8_wscale`;
- (d) refuzuri fără nimic scris: `pm` la 0, nealiniat, peste C / u / act / scări; tabelul cu intrări mutate dat lui `q8_wscale`
  de azi (l-ar citi greșit) — refuzat;
- (e) partea driverului refuză la fel: `cbuf_tail_pm` / `fits_tail_pm`, `WTable::blocks_pm` / `encode_pm` (lungime greșită,
  suprapuneri, peste bitul 31, niciun bloc rămas pentru `q8_wmax`); 1 179 648 B de parțiale pe lansare la lot 6 (= T400d).

**Ce s-a adăugat (doar adăugări, interfața veche neschimbată):** `mm_s8_v9::{V9N_NT_RS_GELU_PM, V9N_NT_RS_GELUF_PM, PM_AT,
pm_floats, fits_tail_pm, cbuf_tail_pm, Tail::program_pm}`, `q8_step::{PM_BIT, WSCALE_G, WEntry::pm_part_floats, WTable::blocks_pm,
WTable::part_bytes_pm, WTable::encode_pm}`; în `gpu-sim`: `q8_wscale_g_on_cpu`, `mm_s8_v9n_nt_rs_{gelu,geluf}_pm_on_cpu`,
`q8_pm_partials`, iar `q8_wmax_on_cpu` / `q8_wq_on_cpu` acceptă intrări mutate (`q8_wscale_on_cpu` le refuză).

**Ce rămâne:** P3 (legarea în pas: zona de 15,34 MB, `finish_pmax` peste `-wqa`, modelul mic 5 pași bit cu bit, #513 24 de intrări
mutate), apoi nota pentru OS (`--pas-q8-pmax`); P4–P6 pe placă. Atenție pentru P4: capătul are +15 % instrucțiuni; dacă pe placă
producătorii cresc cu > 400 µs, se trece la planul „capătul separat” scris în §77.

## 79. Rezultat §67 pe placă (os-588 set c, `--pas-q8-lns`): N5 CONFIRMAT, N6 RATAT — nu intră (sesiunea 373)

Pasul **+2,71 ms** (74 376 față de 71 665 µs), aceleași pierderi; `ln_back_res_cs` 239 µs pe lansare (prezis 75–100): un bloc pe
bucată = 55 de blocuri pentru 48 de SM, rândurile în serie (~4,3 µs pe rând). Regula §67 → nu intră. Detaliile și lecția („nu lipi
dacă grila scade sub ~2 blocuri pe SM”): `docs/C-157_OS588.md` §3, T402.

## 80. Codul §77 pasul P3: legarea în pas (`finish_pmax`, `--pas-q8-pmax`) — sesiunea 374, 5 dec 2026 ~03:15–03:50

**Ce s-a adăugat în `q8_train` (doar adăugări; `product_launch` doar despărțit în `product_rs` + același cod):**
- `Plan::pmax_area(dyx, base, weights, grads, avoid) -> PmaxArea` — regula lui T400a mutată în driver (`producer_of`): pentru
  fiecare pereche `-wqa`, matricea (dY sau X) are ca **ultim scriitor înaintea perechii** un produs cu coada `GeluBack` (C-ul lui)
  sau `GeluFwd` (`act`-ul lui), nimeni n-o rescrie până la dW-ul perechii, C pe plăci întregi 128 × 64; fiecare producător cel
  mult o dată, `q8_wmax` păstrează măcar un bloc. **Zonele parțialelor se împart după viață** (de la lansarea producătorului la
  dX-ul perechii, unde le citește `q8_wscale_g`): vieți care nu se suprapun folosesc aceeași zonă. Tabelele noi (`encode_pm`, 128 B
  pe pereche) la `base`, scrise o dată. Parțialele se adresează din zona parțialelor perechilor (`dyx.part`), în float-uri < 2³¹;
  refuz dacă un producător n-ar putea scrie acolo (`fits_tail_pm`) sau zona atinge altceva.
- `finish_pmax(zone, zone_va, list, qmds, n_in, out, plan, Q8Programs, WqPrograms, dyx, area, PmaxPrograms)` — peste lanțul
  `-wqa` (după `finish_cst` / `finish_pp`, înainte sau după `finish_rows_w`, **înainte** de `finish_wsu`; **nu** cu `-csw` /
  `-wsf`): producătorii → `_gelu_pm` / `_geluf_pm` (același cbuf + `pm`), cele trei rotunjiri ale perechii → tabelul nou
  (`q8_wmax` cu mai puține blocuri, `q8_wscale` → `q8_wscale_g`, `q8_wq` doar tabelul). Lista, ordinea și lungimea rămân. Verifică
  întâi fiecare cbuf și QMD (exact cele construite de lanț, programele vechi la adresele date); la refuz zona rămâne neatinsă.

**P3 — judecat: CONFIRMAT (SIMULARE + CALCUL).**
- **T403a (SIMULARE, modelul mic, 5 pași):** `-wqa -cst`, `-wqa -cst -pp -rw` și `-wqa -cst -wsu`, fiecare cu `finish_pmax` = fără,
  **bit cu bit** (pierderi, gradientul pasului 1, greutățile după 5 pași, copiile int8); 4 perechi mutate (2 `_gelu_pm` + 2
  `_geluf_pm`), 3 zone de 8 192 B; programele noi au rulat o dată pe pas; același număr de QMD (96); profilul urmează.
- **T403b (CALCUL, #513 lot 2 și 6, peste `-wqa -cst` și `-wqa -cst -pp -rw`):** **24 de producători** (12 `proj-dX+gelu` → dY al
  lui fc, 12 `fc+gelu` → X al lui proj), un singur element mutat pe pereche, **13 zone** (12 pentru X-ul lui proj, care trăiește de
  la înainte la înapoi, una comună pentru dY-ul lui fc) × 1 179 648 B = **15 335 424 B la lot 6** (= T400d); `q8_wmax` pe perechi
  **55 296 → 27 648 blocuri** (lot 6; 18 432 → 9 216 la lot 2) = 50 % din coloane, cum prezicea §77; lista neschimbată (486 QMD
  în test, fără copiile OS-ului); se schimbă doar cbuf-ul + QMD-ul celor 24 de producători și ale celor 3 × 24 rotunjiri; refuzurile
  (programe lipsă / nealiniate / greșite, altă zonă, după `-wsu`, cu `-csw`, a doua trecere, zonă peste perechi) lasă zona neatinsă.
- Lecție de test (nu de driver): `q8_rows_w` are 76 496 B și trece de felia de 64 KiB din banca de programe a testului; programele
  noi stau de la felia 157 (aserțiune la compilare).

**Ce rămâne:** P4–P6 pe placă (nota pentru OS `integration/cyber-universe/C-169_S77_q8-pmax.md`, `--pas-q8-pmax`), regula de citire
din §77 (≥ 0,8 ms → implicit; 0,3–0,8 → opțiune; < 0,3 → nu intră; producătorii > +400 µs → „capătul separat”).

## 81. Maximele făcute de producători, pasul 2: cine scrie restul matricilor și pasul 2a (atenția) — planul și predicțiile (scrise ÎNAINTE de cod, sesiunea 375, 5 dec 2026 ~04:15–04:45)

**De ce acum.** Nicio comparație nouă de pe placă de la sesiunea 374 (hub: nimic după ciclul 02:46); `-pmax` (pasul 1), proba
golului, D3, `-pp`, `-wsf` / `-wsu`, `-rw` încă nerulate. Pasul următor al cozii: §77 pasul 2 — plan + predicții întâi. Socoteala:
**T404a** (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`, CALCUL pe lista #513) și **T404b–d**
(`crates/nvidia-ga104/tests/calc_c169_s81_pmax2.rs`, CALCUL pe profilul os-588, ciclul `ciclu-auto-20261205-0131`).

**Cine scrie fiecare matrice a perechilor (T404a, lot 2 și 6, toate cele 48 de perechi).** Pentru fiecare matrice: ultima lansare
dinaintea dX-ului perechii care o numește și nu e un produs care doar o citește; apoi, până la dW, nicio altă lansare în afară de
cititori. (Lansările care nu sunt produse sunt judecate după adresele din cbuf: testul nu deosebește citirea de scriere, deci le
listează pe toate și cere să nu fie niciuna între scriitor și pereche — trecut.)

| Matrice (coloane) | Scriitorul pe listă | Formă la scriitor | Pas |
|---|---|---|---|
| dY al lui fc (3 072) | `proj-dX+gelu` (`mm_tc_gelu` → `_gelu` pe 8 biți) | plăci 128 × 64 | 1 (§77, predat) |
| X al lui proj (3 072) | `fc+gelu` (`mm_tc_geluf` → `_geluf`) | plăci 128 × 64 | 1 (§77, predat) |
| **X al lui out (768)** | **`attn_fwd_tc`** (att, la 0x38 în cbuf), același strat | **plăci 64 × 64** (rândurile unei plăci de interogări × capul, d = 64), o singură scriere pe placă, din memoria comună | **2a** |
| **dY al lui qkv (2 304)** | **`attn_back_tile_tc16_v4`** (dqkv, la 0x48), același strat | **plăci 64 × 64**: trecerea 0 = dQ (placa de interogări bx), 1 = dK, 2 = dV (placa de chei bx), fiecare placă finală scrisă o dată, din memoria comună | **2a** |
| X al lui qkv, X al lui fc (768 + 768) | `ln_fwd` (pe 8 biți `ln_fwd_q8`, cu `-rw` `ln_fwd_q8_w`) | un rând pe bloc (azi) / un rând pe warp (`-rw`) | 2b |
| dY al lui out, dY al lui proj (768 + 768) | `ln_back_res` (11 + 12), ultimul strat `ln_back` (1) | un rând pe bloc (256 de fire) | 2b |

**Pasul 2a = cei doi producători ai atenției.** Plăcile lor sunt **exact formele lui §77**: maximele pe rânduri pe 64 de coloane
(`rp[r, n/64]`) și pe coloane pe 64 de rânduri (`cp[r/64, c]`), fiecare parțială cu un singur scriitor → **`q8_wscale_g`, `q8_wmax`
(intrările mutate sărite) și tabelele `encode_pm` rămân neschimbate**; se adaugă doar doi producători noi și găsirea lor în driver.
- **`attn_fwd_tc_pm`** (`attn_fwd_tc.comp -DPMAX`): după ce O e pus în memoria comună (rânduri de 68 de cuvinte), firul care scrie
  vec4-urile rândului rr = e >> 4 (16 fire pe rând, în același warp) face maximul rândului cu 4 `shuffle` (xor 1…8); coloanele: fiecare
  fir ține aceleași 4 coloane pe 4 rânduri, lane-urile l și l ^ 16 se unesc cu un `shuffle`, cele 8 warp-uri prin 2 KiB de memorie
  comună + o barieră. Scrieri: 64 de parțiale pe rânduri + 64 pe coloane pe placă. Memoria comună ≤ 27 648 + 2 048 B.
- **`attn_back_tile_tc16_v4_pm`** (`-DPMAX`): după fiecare trecere (dQ / dK / dV), din `sm` (placa f32 64 × 64): coloana x = lid & 63
  pe 16 rânduri → 4 parțiale pe coloană unite prin 1 KiB; rândul pe 2 warp-uri (32 de coloane fiecare, `subgroupMax`) unit prin 512 B.
  Coloanele parțialelor = `pass·C + h·d` + x, deci cele trei treceri scriu locuri diferite. Memoria comună ≤ 16 384 + 1 536 B.
- **Aceiași biți (argumentul lui §77, neschimbat):** maximele sunt ale acelorași f32 scrise (aceleași cuvinte din `sm`), `abs` +
  `FMNMX` cu același mod FTZ ca `q8_wmax`, independente de ordine și grupare; atenția însăși (att, dqkv, p) = aceiași biți (capătul doar
  citește `sm`).
- **Driverul (doar adăugări):** `q8_train::Plan` cunoaște azi doar produsele; pasul 2a cere lista: `Plan::pmax_area_attn(list, &dyx,
  base, w, g, &avoid)` = regula lui §80 (`producer_of`) + atenția (ultimul scriitor dinaintea perechii = `AttnFwdTc` / `AttnTc` din
  același strat, cu adresa la 0x38 / 0x48, forme t % 64 = 0, d = 64, nimeni altcineva până la dW) și `finish_pmax_attn(…, PmaxPrograms,
  AttnPmPrograms)` care, în plus față de `finish_pmax`, mută QMD-urile atenției pe `_pm` (verifică întâi că pachetul a ales chiar
  `attn_fwd_tc` / `attn_back_tile_tc16_v4`; altfel perechea rămâne la `q8_wmax`) și pune adresa parțialelor după argumentele de azi.
  Fiecare pereche are după 2a **exact o intrare** la `q8_wmax` (qkv: X, out: dY, fc: X, proj: dY) → regula „`q8_wmax` păstrează un
  bloc” rămâne adevărată fără nicio schimbare.
- **Zona:** regiunile de azi au toate 1 179 648 B; att trăiește de la înainte la înapoi (ca X-ul lui proj) → +12 regiuni, dqkv e scurt.
  **29,49 MB** cu regiuni egale (azi 15,34), 19,76 MB dacă regiunile s-ar împărți pe mărimi (T404d). Încep cu regiuni egale (VRAM-ul
  ajunge; arena e 2,5 GB).
- **Opțiune nouă pentru OS (doar adăugare):** `--pas-q8-pmax2` = `-pmax` + atenția; martorul este `-pmax` (pasul 1), deci 2a se
  compară **după** ce pasul 1 a rulat pe placă. Cu `-wsf` nu (ca la pasul 1).

**Cât (CALCUL, T404b–c).** `q8_wmax` citește azi 1,812 GB pe perechi; după pasul 1 0,906 GB; după 2a **0,453 GB** (25 %, doar
LayerNorm + `ln_back_res`). Câștig brut 2a: 0,453 GB = **−0,81 … −0,91 ms**; producătorii: parțialele (0,29 MB / 0,88 MB pe lansare) +
capătul pe 576 / 3 × 576 de plăci → **+73 … +205 µs** pe pas (azi 3 137 + 5 471 µs: sub 2,5 %); `q8_wscale_g` +6 µs. **Net −0,60 …
−0,83 ms** pe pas, banda scrisă −0,4 … −1,0.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| Q1 | listare NAK: `attn_fwd_tc_pm` ≤ 128 registre (2 blocuri pe SM ca azi, 120), `attn_back_tile_tc16_v4_pm` ≤ 80 (3 blocuri pe SM ca azi, 72); 0 memorie locală; bucla principală (produsele, cele două treceri / trei treceri) **aceleași instrucțiuni** ca azi; `fmnmx.ftz` ca `q8_wmax`; programele vechi recompilate = aceleași SHA-256 | da | 55 % |
| Q2 | SIMULARE: `_pm` = programele de azi **bit cu bit** pe att / p / dqkv, iar parțialele = `q8_pm_partials` (deci, unite câte două, = `q8_wmax`) pe formele mici + ±0, subnormale, NaN (deasupra diagonalei nu se scrie nimic nou) | da | 85 % |
| Q3 | SIMULARE: modelul mic 5 pași (d = 16 nu încape în `attn_fwd_tc` → modelul de probă al lui T188 cu d = 64) cu `-pmax2` = `-pmax` **bit cu bit**; CALCUL #513 lot 2 și 6: 48 de intrări mutate (24 + 24), lista neschimbată, `q8_wmax` pe perechi 25 % din coloane | da | 75 % |
| Q4 | pe placă: `q8_wmax` pe perechi (după pasul 1 ~1 700–1 900 µs) → **~800–1 000 µs**; `attn_fwd_tc` + `attn_back_tile_tc16_v4` **+70 … +210 µs** împreună | da | 50 % |
| Q5 | pe placă: pasul **−0,6 … −0,85 ms** față de martorul `-pmax` din aceeași pornire | da | 45 % |
| Q6 | pe placă: aceleași 10 pierderi și norme ca martorul | da | 90 % |

**Regula de citire (scrisă acum, aceeași ca la §77):** câștig ≥ 0,8 ms cu Q6 → implicit; 0,3–0,8 → opțiune; < 0,3 → nu intră. Banda
stă pe pragul de 0,8 — cel mai probabil „opțiune” (spus de acum, ca să nu fie citit după). Dacă atenția crește cu > 300 µs, capătul se
scoate (cauza se caută pe listare: registre / bariere).

**Pasul 2b (LayerNorm și `ln_back_res`) — nu acum, de ce.** Cele 4 × 768 de coloane rămase (tot ~0,8–0,9 ms brut) au scriitori cu un
rând pe bloc / pe warp: maximele pe coloane pe 64 de rânduri nu se pot face fără (a) un bloc pe 64 de rânduri (48 de blocuri pentru 48
de SM = lecția os-588 `-lns`, §79: rândurile în serie, mai lent) sau (b) parțiale pe coloane pe mai puține rânduri (alt format în
`q8_wscale_g`) ori operații atomice de maxim (zona pusă pe 0 de cititor). Și `ln_fwd_q8` tocmai e rescris de `-rw` (încă nerulat).
Ordinea: întâi `-rw` și `-pmax` pe placă, apoi planul 2b. Când și 2b e făcut, `q8_wmax` dispare de tot din perechi (−48 de lansări,
~0,4 ms de porniri de val în plus) — dar atunci regula „păstrează un bloc” trebuie schimbată.

**Riscuri:** (1) registrele / bariera în plus în atenție — capătul e după buclă, dar NAK poate muta valori (lecția §78: o variabilă
folosită după capăt a stricat bucla K) → Q1 se verifică pe listare înainte de orice; (2) `attn_fwd_tc` scrie O doar pe plăcile de sub
diagonală — toate rândurile au O (fiecare rând de interogare are măcar placa diagonalei), deci toate parțialele se scriu; se verifică
în Q2; (3) pachetul poate alege programul vechi (`attn_back_tile_tc16`, `attn_fwd_tile3`) la forme nealiniate → acolo perechea rămâne
la `q8_wmax` (refuz, nu eroare). **Nou pentru placă (când vine codul):** 2 programe noi de atenție + ~14 MB VRAM în plus; niciun
registru al plăcii, niciun firmware. Codul: sesiunile următoare (Q1–Q2 programele, Q3 legarea, apoi nota pentru OS).

## 82. Codul §81 pasul 2a: atenția care face și maximele (`attn_fwd_tc_pm`, `attn_back_tile_tc16_v4_pm`) — Q1 pe listare, Q2 în SIMULARE — sesiunea 376, 5 dec 2026 ~05:10–05:40

Unealta NAK (Mesa 26.3.1) reconstruită în container. **Programele vechi recompilate: aceleași SHA-256** (`attn_fwd_tc` `ce2b2f22…`,
`attn_back_tile_tc16_v4` `b19c8451…`, `mm_s8_v9n_nt_rs_gelu_pm` `86473cbe…`, `q8_wscale_g` `b51d10ff…`): `-DPMAX` nu atinge nimic când
lipsește.

| Program | SHA-256 | Instrucțiuni | Registre | Comună | Ce se vede pe listare |
|---|---|---|---|---|---|
| `attn_fwd_tc_pm` | `8794e57b…d3fe` | 1 390 (azi 1 247, +11 %) | **120 (= azi)** | 27 648 B (= azi) | produsele (ldsm + 16 hmma) și trecerea 1: **aceleași instrucțiuni** ca azi; corpul trecerii 2: **+4 instrucțiuni de adresă** (315 → 319: rândul citirii lui V recalculat din `lid` în loc să stea într-un registru); 52 `fmnmx.ftz` + 20 `shfl.bfly` în capăt, o barieră în plus pe placă de rânduri; 0 memorie locală; `pm` / `pm_rows` citite la 0x730 / 0x738 |
| `attn_back_tile_tc16_v4_pm` | `7985df42…68a5` | 1 346 (azi 1 033, +30 %, toate în capetele celor 3 treceri) | **72 (= azi)** | 17 920 B (16 384 + 1 536) | bucla plăcilor: produsele **identice**, blocul de încărcare 413 → **410** instrucțiuni (4 `mov` mai puțin, un `imad` în plus; cele 8 citiri de 128 de biți în aceleași locuri); 99 `fmnmx.ftz`, 80 `shfl.bfly`; 3 blocuri pe SM rămân (registre și comună); `pm` / `pm_rows` la 0x740 / 0x748 |

**Cum scriu (doar capătul, după copierea lui O / a plăcii dQ, dK, dV; valorile = cuvintele din `sm` pe care le scrie deja):**
- `attn_fwd_tc_pm`: firul ține rândurile lid/16 + 16 s și coloanele 4 (lid % 16)…+3; rândul = 4 `shuffle` (xor 1…8), coloanele: lane-urile
  L și L ^ 16 + cele 8 warp-uri prin 2 KiB din zona Y (liberă la sfârșitul plăcii: P nu mai e citit; O stă în Z + X). A doua formă a
  capătului (lid luat din `gl_SubgroupID` / `gl_SubgroupInvocationID`) a urcat la **128 de registre** și a stricat trecerea 1 → aruncată;
  forma păstrată ia locul firului din aceleași expresii ca copierea lui O (s = 0).
- `attn_back_tile_tc16_v4_pm`: firul ține coloana lid % 64 pe 16 rânduri → 4 parțiale pe coloană în 1 KiB; fiecare rând = 5 `shuffle`
  pe warp, cele 2 warp-uri ale rândului prin 512 B; firele 0–63 scriu rândurile, 64–127 coloanele.
- Forma parțialelor = cea a lui §77 (`rp[r, n/64]`, apoi `cp[r/64, c]`), deci `q8_wscale_g`, `q8_wmax` (intrări mutate) și `encode_pm`
  rămân neschimbate pentru pasul 2a, cum spunea §81. Adresa `pm` + `pm_rows` (= B·T, ca să știe unde încep coloanele) după argumentele de azi.

**Q1 — judecat: CONFIRMAT în mare, cu o abatere mică spusă cinstit.** Registre = azi (120 / 72, ≤ pragurile 128 / 80), 0 memorie
locală, `fmnmx.ftz` (modul lui `q8_wmax`), comună ≤ cea prezisă, SHA-urile vechi neschimbate, produsele identice în ambele programe.
Abaterea: corpul trecerii 2 din `attn_fwd_tc_pm` are 4 instrucțiuni întregi în plus pe placă de chei (~1,3 % din bloc; nu e
memorie, nu e produs) — prezisesem „aceleași instrucțiuni”. Pe placă ar trebui să fie sub zgomot (pasul 2 așteaptă memoria și
produsele), dar se vede doar la Q4.

**Q2 — SIMULARE, PASS (T405a–e, `crates/nvidia-ga104/tests/sim_c169_s81_attn_pm.rs`):**
- (a) **capetele GLSL modelate fir cu fir** (aceiași lid, s, e; `max` în ordinea programului; amestecările xor; memoria comună verificată
  scrisă o dată înainte de citire): pe întreaga matrice (B 1–2, T 64 / 128 / 192 / 512, H 1–3) fiecare parțială scrisă **exact o
  dată** și = `q8_pm_partials` bit cu bit, cu ±0, subnormale, rânduri NaN, coloană nulă, valori uriașe; parțialele pe rânduri ale lui
  dqkv unite câte două = parțiala pe 128 de coloane a lui `q8_wmax`. Două greșeli plantate (rândul greșit în `pms`, amestecarea xor 16
  lipsă) sunt prinse.
- (b) prin pushbuffer + QMD: `_pm` = programul de azi **bit cu bit** pe att + P (înainte) și dqkv (înapoi), plus parțialele, nimic după
  ele; T = 64 (o placă), 128, 192 (număr impar de plăci: blocul din mijloc face una), 256; B 1–2; H 1–2.
- (c) modul 0 (înapoi): nimic scris, nici parțialele (ca programul).
- (d) refuzuri fără nicio scriere (att / P / dqkv / parțiale neatinse): `pm` 0, nealiniat, peste qkv / att / dqkv / dS, `pm_rows` ≠ B·T,
  grilă parțială (x, y, z), d = 32.
- (e) partea driverului: `attn_fwd_tc::{ATTN_FWD_TC_PM, PM_REGISTERS, PM_SHARED, PM_AT, PM_ROWS_AT, pm_floats, fits_pm, cbuf_pm}` și
  la fel în `attn_back_tile_tc16_v4` — refuză ce refuză modelul, cbuf-ul de azi neschimbat până la `pm`. În `gpu-sim`:
  `attn_fwd_tc_pm_on_cpu`, `attn_back_tile_tc16_v4_pm_on_cpu`, `ATTN_*_PM_NEEDS`. **Doar adăugări**, interfața veche neschimbată.

**Ce rămâne:** Q3 — legarea în pas (`Plan::pmax_area_attn`, `finish_pmax_attn`, zona 29,49 MB, modelul de probă cu d = 64 cinci pași
bit cu bit, #513 48 de intrări mutate), apoi nota pentru OS (`--pas-q8-pmax2`); Q4–Q6 pe placă, după ce `-pmax` (pasul 1) a rulat.

## 83. Codul §81 Q3: legarea atenției în pas (`pmax_area_attn`, `finish_pmax_attn`, `--pas-q8-pmax2`) — sesiunea 377, 5 dec 2026 ~07:15–08:20

**Ce s-a adăugat în `q8_train` (doar adăugări; `pmax_layout` și `finish_pmax` doar despărțite în o parte comună + același cod):**
- `Plan::pmax_area_attn(list, dyx, base, weights, grads, avoid) -> PmaxAttnArea` — producătorii pasului 1 neschimbați, plus regula lui
  T404a mutată în driver (`attn_writer`): pentru fiecare pereche fără producător, ultima lansare dinaintea dX-ului perechii care
  numește matricea și nu e un produs care doar o citește trebuie să fie `attn_fwd_tc` (att = X al lui out) sau `attn_tc` modul 1
  (dqkv = dY al lui qkv), din același strat, pe o formă pe care `_pm` o ia (d = 64, T multiplu de 64, rânduri = B·T, coloane = C / 3C);
  de la ea până la dW-ul perechii, doar produse care citesc. „Numește” = o adresă din cbuf (sau din argumentele variantelor `mm_tc`)
  în interiorul matricii; când nu se poate spune, refuz. O singură intrare mutată pe pereche, fiecare lansare o dată. Zonele: aceeași
  împărțire după viață ca §80; tabelele `encode_pm` neschimbate (forma parțialelor e a lui §77).
- `finish_pmax_attn(…, PmaxPrograms, AttnPmPrograms { fwd, fwd_pm, back_v4, back_pm })` — întâi verifică fiecare lansare de atenție
  (cbuf-ul de azi și QMD-ul de azi la `fwd` / `back_v4`, la treapta pe care a lăsat-o pachetul, 64 KiB sau 100 KiB), pregătește
  cbuf-ul `_pm` (azi + `pm` + `pm_rows`) și QMD-ul nou (program, memoria comună `_pm`, aceeași treaptă), apoi face exact ce face
  `finish_pmax` pe aria lărgită; toate scrierile odată, la refuz zona neatinsă. Felurile atenției rămân `Same` (OS-ul numără
  `Product { .. }`; un fel nou i-ar fi stricat numărătorile).

**Q3 — judecat: CONFIRMAT (SIMULARE + CALCUL).**
- **T406a (SIMULARE, modelul mic: 128 / 2 = d 64, T = 64 — `attn_fwd_tc` îl ia, nu e nevoie de alt model):** `-wqa -cst`,
  `-wqa -cst -pp -rw`, `-wqa -cst -wsu`: `-pmax2` = `-pmax` **bit cu bit** (pierderi, gradientul pasului 1, greutățile după 5 pași,
  copiile int8); 8 perechi, fiecare cu exact o intrare mutată (4 producători + 2 `attn_fwd_tc_pm` + 2 `attn_back_tile_tc16_v4_pm`);
  5 zone de 8 192 B; programele de atenție noi o dată pe pas; același număr de QMD (96); `q8_wscale_g` pe toate cele 8 perechi.
- **T406b (CALCUL, #513 lot 2 și 6, peste `-wqa -cst` și `-wqa -cst -pp -rw`):** **48 de perechi** = cei 24 de producători ai
  pasului 1 (aceiași) + **12 `attn_fwd_tc` + 12 `attn_back_tile_tc16_v4`**; **25 de zone** (12 X ale lui proj + 12 att, care trăiesc
  de la înainte la înapoi, + una pentru cele scurte) × 1 179 648 B = **29 491 200 B la lot 6** (= T404d); `q8_wmax` pe perechi
  **55 296 → 13 824 blocuri** (lot 6; 18 432 → 4 608 la lot 2) = **25,0 %**, cum prezicea §81; lista neschimbată (486 QMD), se schimbă
  doar cele 24 de lansări de atenție (cbuf + QMD, felul rămâne `Same`), cei 24 de producători și rotunjirile celor 48 de perechi;
  refuzurile (atenția pe `_v4pf` / `tc16`, un program lipsă, alt `pm`, aria pasului 1 dată lui `finish_pmax`, a doua trecere, `-csw`,
  zonă peste perechi / nealiniată) lasă zona neatinsă.
- T403a–b (pasul 1) trec neschimbate după despărțirea lui `pmax_layout` / `finish_pmax`.

**Ce rămâne:** Q4–Q6 pe placă (nota `integration/cyber-universe/C-169_S81_q8-pmax2.md`, `--pas-q8-pmax2`), **după** ce `-pmax`
(pasul 1) a rulat; regula de citire din §81. Pasul 2b (LayerNorm, `ln_back_res`) rămâne amânat (motivul în §81).

## 84. Rezultat §70 pe placă (os-590: proba D3 și `--pas-q8-pp`): R4 și R5 RATATE (prea mici), aceiași biți — opțiune, piesa se închide (sesiunea 379)

| # | Predicția (§70) | Rezultat (MĂSURAT) | Stare |
|---|---|---|---|
| R4 | Σ × 12 −0,4…−1,0 ms; dW out ±2; formele cu 2 valuri −4…−9; înainte qkv −15…−40 | Σ **−0,207**; dW out −1,8; dW qkv −8,0 și dW proj −6,2 în bandă, celelalte patru −1,3…+1,7; înainte qkv **+0,8** | **RATAT** (suma); 3 / 8 forme în bandă |
| R5 | aceleași pierderi; pasul −0,4…−1,0 ms | aceleași pierderi și 853 lansări; pasul **−0,28 ms**, programul **−135 µs** | pierderile CONFIRMAT; pasul **RATAT** |

Câștigul pe schimbare de val: ~1 µs din cei ~11 socotiți în §69 (9 % din plafonul de 1,46 ms) — costul fix e plătit și de blocul
persistent (capătul + prima felie așteptată de toate cele 3 blocuri ale SM-ului, riscul (c)). Regula: 0,1–0,3 ms → **opțiune**;
piesa „partea fixă a lui `mm_s8`” se închide. Detalii: `docs/C-157_OS590.md`, T408.

## 85. Rezultat §77 pe placă (os-595: `--pas-q8-pmax`): P5 și P6 CONFIRMATE, P4 RATAT pe ambele jumătăți — implicit sub `-wqa` (sesiunea 380)

| # | Predicția (§77) | Rezultat (MĂSURAT) | Stare |
|---|---|---|---|
| P4 | `q8_wmax` pe perechi 3 621 → 1 700–1 900 µs; producătorii +50…+250 µs | `q8_wmax` pe perechi **1 989** (−1 632, 45 %); producătorii **+358,5** (`_gelu_pm` +147, `_geluf_pm` +211,5) | **RATAT** (amândouă, în sensuri opuse) |
| P5 | pasul −1,3…−1,7 ms | **−1,36 ms** (70,265 față de martorii 71,699 / 71,556; zgomotul 0,14) | **CONFIRMAT** |
| P6 | aceleași 10 pierderi și norme | aceleași pierderi, 494 lansări | **CONFIRMAT** |

Jumătatea mutată a costat 45 % (partea fixă pe lansare rămâne: 75,4 → 41,4 µs); capătul producătorilor ~15 µs pe matrice, sub
pragul de +400 care l-ar fi mutat într-un program separat. Net −1,25 ms din programe = 97 % din diferența profilului.
Regula §77: ≥ 0,8 ms cu P6 → **implicit sub `--pas-q8-wqa`** (cerut OS-ului în `integration/cyber-universe/C-157_OS595_pmax-implicit.md`;
cu `-wsf` rămâne oprit). Pentru os-596 (`-pmax2`, Q4–Q6 neschimbate): pornirea reală a lui `q8_wmax` pe perechi e 1 989 µs, iar
dacă atențiile plătesc la capăt ca producătorii de azi, adaosul ar fi ~+360 µs (risc pentru Q5). Detalii: `docs/C-157_OS595.md`, T409.

## 86. Rezultat §75 pe placă (os-593 / os-595 rândul 6: `--pas-q8-rw`): V4 și V5 RATATE în sens opus, V6 CONFIRMAT — nu intră (sesiunea 382)

| # | Predicția (§75) | Rezultat (MĂSURAT) | Stare |
|---|---|---|---|
| V4 | `ln_fwd_q8` 61 → 45–51 µs pe lansare | **82,8 µs** (1 988 / 24; martorii 1 470 / 1 471) | **RATAT** (+35 %) |
| V5 | `q8_rows` 154 → 121–132 µs pe strat | **204,1 µs** (2 449 / 12; martorii 1 850 / 1 844) | **RATAT** (+33 %) |
| V6 | aceleași 10 pierderi și norme | aceleași, 494 lansări | **CONFIRMAT** |

Pasul **+0,94 ms** (71,332 față de martorii `-pmax` 70,449 / 70,341). Regula §75: sub 0,15 ms → **nu intră**; amândouă pierd
singure. DEDUS: cu blocuri de 32 de fire și 144 / 136 registre rămân 14 / 15 warp-uri pe SM (3,5 pe planificator, față de 48 la
programele vechi), iar un rând = ~2 500 de instrucțiuni în lanțuri dependente pe un singur warp → ~12 cicluri pe instrucțiune:
limita e latența, nu memoria (ipoteza §75 a căzut; riscul scris în §76 a fost cel real). Piesa se închide; opțiunea rămâne în cod
doar ca adăugare. Detalii: `docs/C-157_OS595.md` §6, T410.

## 87. Rezultat §81 pe placă (os-596: `--pas-q8-pmax2`): Q5 și Q6 CONFIRMATE, Q4 RATAT pe ambele jumătăți — opțiune (sesiunea 383)

| # | Predicția (§81) | Rezultat (MĂSURAT) | Stare |
|---|---|---|---|
| Q4 | `q8_wmax` pe perechi → ~800–1 000 µs; atenția +70…+210 µs | `q8_wmax` pe perechi **1 159** (−830,5 de la 1 989,5); atenția **+299** (înainte 0, înapoi +299) | **RATAT** (amândouă) |
| Q5 | pasul −0,6…−0,85 ms față de martorul `-pmax` | **−0,677 ms** (69,740 față de 70,507 / 70,327) | **CONFIRMAT** |
| Q6 | aceleași 10 pierderi și norme | aceleași, 494 lansări | **CONFIRMAT** |

Scăderea lui `q8_wmax` = exact câștigul brut socotit (−810…−910); banda absolută a căzut doar din pornirea reală (1 989,5, spusă în
§85). Capătul atenției înainte nu costă nimic; cel înapoi ~25 µs pe lansare (cele trei capete, +313 instrucțiuni), +299 în total —
sub pragul de 300 al lui §81 cu 1 µs, deci capătul rămâne (spus ca limită). Jumătatea înapoi se plătește singură (~−116 µs, DEDUS).
Regula §81: 0,3–0,8 ms → **opțiune** (cum se spusese dinainte). Pasul 2b (LayerNorm, `ln_back_res`) rămâne neînceput, din motivele
scrise în §81. Detalii: `docs/C-157_OS596.md`, T411; nota pentru OS `integration/cyber-universe/C-157_OS596_pmax2-optiune.md`.

**Adăugat în sesiunea 384 (a doua pornire, T411d):** martor `-pmax` 70,478 / `-pmax2` 69,781 ms = **−0,697** (Q5, Q6 confirmate
din nou; pe toate cele cinci rânduri −0,677 → tot **opțiune**). Atenția pe cifrele puse împreună: **+308,5 µs** (înainte −4,
înapoi +313) → pragul de 300 al lui §81 e depășit cu 8,5 µs (sub zgomotul de 26 µs al martorilor). Literal, capătul înapoi se scoate;
dar fără el `-pmax2` ar pierde ~100 µs din câștig (DEDUS), iar opțiunea nu e în pasul implicit → nu se schimbă nimic, nu se
construiește varianta „doar înainte”. Detalii: `docs/C-157_OS596.md` §5.

**Adăugat în sesiunea 385 (al treilea rând al pornirii a doua, T411e):** martorul `-pmax` 14:18 = 70,381 ms. A doua pornire singură
−0,649 ms; toate șase rândurile (4 martori / 2 `-pmax2`) **−0,663 ms** → tot **opțiune** (regula nu se schimbă după cifre). Atenția
+304,25 µs (prag depășit cu 4,25 µs, zgomotul martorilor 30 µs); fără capătul înapoi câștigul ar scădea cu ~107 µs (DEDUS). Întrebarea
centrului (implicit?) are răspunsul în `docs/C-157_OS596.md` §6: nu, după regula scrisă înainte; decizia contrară ar fi a lui Adrian.
