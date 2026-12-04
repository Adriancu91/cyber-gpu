# C-169 §63 — proba de despărțire `--mm-s8-desparte`: unde se duce timpul în `mm_s8_v9n_nt_rs` (gata de legat, SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 359 (4 dec 2026).
Planul, predicțiile și regula de citire (scrise înainte de cod): `docs/C-169_PAS_8BITI_PLAN.md` §63; rezultatul în SIMULARE §64.

## De ce
`mm_s8_v9n_nt_rs` e cel mai scump program al pasului pe 8 biți: **11,86 ms** din ~75,4 (os-576, 96 de lansări). Modelul spune
că ~3,7 ms sunt „partea fixă” a fiecărui val de blocuri (pornire + prima felie + capătul care scrie C). Proba spune cât din ea e
pornire și cât e scriere — de asta depinde dacă merită programul „persistent” (următorul pas mare) sau studiul se închide.
**Nu intră în pas.** E un rând separat, ca `--mm-tc-s8` (os-531).

## Ce e nou în crate-uri (doar adăugări)
- `nvidia_ga104::mm_s8_v9::V9N_NT_RS_NS` — programul de probă: 26 640 B, SHA-256
  `646e2173cdec9843fa66824b59a3bb8ae452b2a95b758989ce35f4ffad1c35d2`, **128 de registre**, același bloc (128 de fire), aceeași
  grilă și aceeași memorie comună ca `V9N_NT_RS` (`.block()`, `.grid()`, `.shared()`), treapta 100 KiB.
- `mm_s8_v9::cbuf_rs_ns(&RsArgs, sentinel)` = `cbuf_rs(&V9N_NT_RS, ..)` + santinela (u32) la 0x740. Folosiți
  **`mm_s8_v9::PROBE_SENTINEL`** (`0x7fa5_5a5a`): niciun element nu o poate lua → programul **nu scrie nimic în C**.
- Model pentru teste: `gpu_sim::cmdproc::{mm_s8_v9n_nt_rs_ns_on_cpu, MM_S8_V9N_RS_NS_NEEDS}`.

## Rândul propus `--mm-s8-desparte`
Cele 8 forme ale pasului (lot 6, t = 3 072), operanzi int8 aleatori deja cu K pe rând, scările pozitive, bias f32 unde scrie
(`mm_s8_v9::fits_rs` trebuie să treacă pe toate):

| forma | m × n × k |
|---|---|
| înainte qkv | 3 072 × 2 304 × 768 |
| dX qkv | 3 072 × 768 × 2 304 |
| dX out | 3 072 × 768 × 768 |
| dX fc | 3 072 × 768 × 3 072 |
| dW qkv | 2 304 × 768 × 3 072 |
| dW out | 768 × 768 × 3 072 |
| dW fc | 3 072 × 768 × 3 072 |
| dW proj | 768 × 3 072 × 3 072 |

Pe fiecare formă, @100k, fiecare lansare de 20 de ori (mediana), trei variante:
- **D0** = `V9N_NT_RS` pe forma întreagă (cu `cbuf_rs`);
- **D1** = `V9N_NT_RS` cu **k = 64** (același program, doar argumentul k; aceleași m, n);
- **D2** = `V9N_NT_RS_NS` cu **k = 64** și `PROBE_SENTINEL`.

Verdict: întâi seturile mici bit cu bit pentru D0 (ca la os-531: `mm_s8_v9n_nt_rs` față de oracolul de pe procesor); pentru D2,
pe un set mic: **C umplut înainte rămâne neatins** (orice cuvânt schimbat = FAIL). D1 și D2 pe forme mari: doar timp.
Rândurile: `kt mm_s8_desparte <forma> d0|d1|d2: <median ns>` + la sfârșit suma D0 × 12, D1 × 12, D2 × 12 (în ms).

## Ce aștept (predicțiile din §63; procente = cât de sigur)
- M3: suma D0 × 12 = **11,6–12,6 ms**; nicio formă la mai mult de ±25 % de model (55 %).
- M4: D1 ~17,6 µs pe val (1 val ~18, 2 valuri ~35, 6 valuri ~106 µs); × 12 = **~4,0 ms** (banda 2,6–5,5) (45 %).
- M5: D1 − D2 ≈ **9 µs pe val** (banda 5–13) = scrierea lui C (40 %). D2 are ~270 de instrucțiuni în plus pe fir în capăt
  (comparațiile), deci D1 − D2 poate subestima scrierea cu cel mult ~0,4 µs pe val (CALCUL, §64).

## Ce e nou pentru placă
**Un program de probă** (aceeași instrucțiune `imma` ca programul din pas, aceleași citiri, scrieri pe 4 octeți doar pe
santinelă — cu santinela probei niciuna). Nicio scriere nouă în registre, niciun firmware, nimic nou în QMD, **nimic în pas**.
Nimic din acestea n-a rulat pe placă.

Teste: T384 (`crates/nvidia-ga104/tests/sim_c169_mm_s8_desparte.rs`, 5/5, SIMULARE); listarea:
`python3 tools/nak/compara_ns_s8.py tools/nak/out2/mm_s8_v9n_nt_rs.sm86.txt tools/nak/out2/mm_s8_v9n_nt_rs_ns.sm86.txt`.
