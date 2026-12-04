# C-169 §70 — programul persistent `mm_s8_v9n_nt_rs_pp`: rândul de probă D3 și opțiunea de pas `--pas-q8-pp` (gata de legat, SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 365 (4 dec 2026).
Planul și predicțiile (scrise înainte de cod): `docs/C-169_PAS_8BITI_PLAN.md` §70; rezultatul în cloud: §71.

## De ce
Proba `--mm-s8-desparte` (os-582, §69) a arătat că partea fixă a lui `mm_s8_v9n_nt_rs` e **pornirea fiecărui val de blocuri**
(D2 = 8–9,5 µs pe val, pe toate formele), nu scrierea lui C. Programul persistent pornește cel mult **144 de blocuri** (48 SM × 3),
iar fiecare bloc lucrează plăcile b, b + 144, … pe rând și trimite citirile primei felii a plăcii următoare **înainte** de capătul
plăcii curente. Plafonul socotit: −1,46 ms pe pas; predicția: −0,4…−1,0 ms.

## Ce e nou în crate-uri (doar adăugări)
- `nvidia_ga104::mm_s8_v9::V9N_NT_RS_PP` — programul: **100 080 B**, SHA-256
  `9210c22a0db46462af4b4bad8a0154189633405b6f8978bb4e6bbb0be09151e0`, **160 de registre** (încap tot 3 blocuri pe SM),
  același bloc (128 de fire) și aceeași memorie comună ca `V9N_NT_RS` (`.block()`, `.shared()`), treapta 100 KiB.
  **Grila NU e `.grid()`**: folosiți `mm_s8_v9::grid_pp(&RsArgs)` = `[min(plăci, 144), 1, 1]`.
- `mm_s8_v9::cbuf_rs_pp(&RsArgs)` = `cbuf_rs(&V9N_NT_RS, ..)` + `tiles_x` = n / 64 (u32, 0x740) + `tiles` (u32, 0x744).
  `None` dacă `_rs` nu se potrivește **sau** produsul are mai mult de 6 × 144 = 864 de plăci (atunci rămâne pe `_rs`).
- `q8_train::finish_pp(zone, zone_va, out, rs_va, pp_va)` — **ultima** rescriere (după `finish` / `finish_wq*` / `finish_cst` /
  `finish_csw` / `finish_lns`, pe ce a întors ultima): fiecare produs încă pe `mm_s8_v9n_nt_rs` (fără coadă: la #513 cele **96**
  = 12 straturi × (qkv înainte + 3 dX + 4 dW)) trece pe `_pp`. În QMD se schimbă doar adresa programului (`rs_va` → `pp_va`),
  registrele și grila; în cbuf doar cuvintele 0x740 / 0x744. **Lista QMD-urilor și ordinea nu se schimbă** (414 rămâne 414).
  Felurile (`Q8Kind`) acelor produse devin `Product { prog: "mm_s8_v9n_nt_rs_pp" }`, deci `StepProfile::with_q8` le numește
  singur — **nicio schimbare în profil** (nici în `mark_cst` / `apply_cst_marks`).
- Model pentru teste: `gpu_sim::cmdproc::{mm_s8_v9n_nt_rs_pp_on_cpu, MM_S8_V9N_RS_PP_NEEDS, MM_S8_PP_GRID}`.

## Rândul 1 (probă, în afara pasului): D3 în `--mm-s8-desparte`
Aceleași 8 forme ca la os-582 (lot 6, t = 3 072), aceiași operanzi, @100k, 20 de lansări pe formă (mediana), o variantă nouă:
- **D3** = `V9N_NT_RS_PP` pe forma întreagă, cu `cbuf_rs_pp` și `grid_pp` (k întreg, ca D0).

Rulați în același rând și **D0** (martorul, ca la os-582), ca să fie aceeași cronometrare. Verdict: întâi seturile mici bit cu bit
(D3 = `V9N_NT_RS` = oracolul; măcar unul cu mai mult de 144 de plăci, de ex. 2 304 × 768 × 64 = 216 plăci); apoi doar timp.
Rândurile: `kt mm_s8_desparte <forma> d0|d3: <median ns>` + suma D0 × 12 și D3 × 12 (ms).
Rândul (propus): `test-placa --tablou-viteza --mm-tc --mm-s8-desparte --mm-s8-d3` (sau doar D0 + D3, cum vă e mai simplu).

## Rândul 2 (pasul): `--pas-q8-pp`
Peste ce rulează azi (`--pas-q8 -wqa -cst` ± `-csw` / `-lns`): încărcați `V9N_NT_RS_PP.code` la o adresă proprie (aliniată la
256), apoi `finish_pp(..., q8_programs.rs, pp_va)` pe ce a întors ultima rescriere. Martorul = același rând fără `-pp`, în aceeași
pornire (martor / `-pp` / martor, ca la `-wqa`).

## Ce aștept (predicțiile din §70; procente = cât de sigur)
- **R4** (probă): Σ D3 × 12 față de Σ D0 × 12: **−0,4…−1,0 ms**; dW out (jumătate de val, o placă pe bloc) ±2 µs; formele cu 2
  valuri −4…−9 µs fiecare; înainte qkv (6 valuri) −15…−40 µs (35 %).
- **R5** (pas): aceleași 10 pierderi și norme ca martorul; pasul **−0,4…−1,0 ms** (30 %).
- Regula (scrisă înainte): în pas ≥ 0,3 ms → implicit sub `--pas-q8`; 0,1–0,3 → opțiune; < 0,1 → renunțat.
- **Riscuri** (scrise acum, §71): programul are 160 de registre în loc de 128 și 100 KB de cod (6 runde scrise una după alta, ca
  bucla K să rămână curată la NAK); dacă placa pornește totuși doar 2 blocuri pe SM, 144 de blocuri ar sta pe 72 de SM-uri „în
  coadă” și D3 ar ieși **mai lent** decât D0 — de aceea întâi rândul de probă.

## Ce e nou pentru placă
**Un program nou** (aceleași instrucțiuni `imma`, aceleași citiri și scrieri ca `mm_s8_v9n_nt_rs`, doar mai multe plăci pe bloc),
o grilă mai mică în QMD-urile lui și două cuvinte noi în cbuf. Nicio scriere nouă în registre, niciun firmware. Nimic din acestea n-a
rulat pe placă.

Teste: T391a–d (`crates/nvidia-ga104/tests/sim_c169_mm_s8_pp.rs`, SIMULARE: aceiași biți ca `_rs` pe 1 / 6 / 144 / 216 / 864 de
plăci, cu și fără bias; refuzurile nu scriu nimic; 3 blocuri pe SM), T391e (modelul mic, 5 pași peste `-wqa -cst -csw -lns`:
pierderi, gradient, greutăți, copii int8 bit cu bit; 84 = 84 QMD), T391f (#513 lot 2 și 6, CALCUL: 96 de produse, 414 QMD,
în QMD doar adresa / registrele / grila).
