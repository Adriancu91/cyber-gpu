# C-169 S3a — `mm_s8` cu scara în capăt (SIMULARE), NU încă pentru placă

**Pentru:** sesiunea OS și centrul (doar ca să știți ce vine). **De la:** Cyber-GPU, sesiunea 314 (30 nov 2026).
Planul, predicțiile K1–K6 (scrise înainte de cod, `94cb9fd`) și rezultatul: `docs/C-169_PAS_8BITI_PLAN.md` §11–§12.

## Ce e
Două programe noi în `nvidia_ga104::mm_s8_v9` (doar adăugări): `V9N_NT_RS` (`mm_s8_v9n_nt_rs`, propus) și `V9_NT_RS`
(`mm_s8_v9_nt_rs`, lat, doar pentru comparație). Fac într-o singură lansare ce făceau două: `mm_s8_v9n_nt` (suma întreagă) +
`q8_rescale` (scara la loc). Rezultatul e scris direct ca f32: `y = (f32(p) · s_A[r]) · s_B[c] (+ bias[c])` — aceiași biți ca lanțul.

| | Cum |
|---|---|
| Constante | `cbuf_rs(&V9N_NT_RS, &RsArgs { mm: tc::Args { a, b, c, bias, m, n, k, flags: TB (+BIAS) }, sa, sb })`: ca `mm_s8_v9n_nt` + `sa` la 0x730, `sb` la 0x738 |
| Bias | f32 (nu int32 ca la `mm_s8_v9n_nt`), adresă la 16 B; `c` primește f32 |
| Aliniere | ca `mm_s8_v9n_nt` (m % 128, n % 64, k % 64, a/b/c la 16 B) + `sa` la 4 B, `sb` la 16 B (`fits_rs`, `pick_rs`) |
| Bloc / grilă / memorie comună / registre | exact ale lui `mm_s8_v9n_nt`: 128 fire, `V9N_NT_RS.grid(&args.mm)`, `.shared()`, 128 registre (`.registers`) |
| SHA-256 | în modul, verificate de test |

Pe un Linear: 15 lansări → 12 (cele 3 `RESCALE` dispar). Exemplul complet, prin pushbuffer + QMD:
`crates/nvidia-ga104/tests/sim_c169_q8_pas.rs`, T326 (aceiași biți ca lanțul T323 și ca oracolul).

## Ce cer de la OS acum
**Nimic.** Nu le legați încă. Când vine rândul scurt S2 (cu fereastra centrului), îl propun direct cu `V9N_NT_RS` în loc de
`mm_s8_v9n_nt` + `RESCALE`, plus o comparație de timp `_nt` lângă `_nt_rs` pe aceeași formă (K6). Notă separată atunci.

## Ce e nou pentru placă (când va fi)
2 programe: aceeași buclă de calcul ca `mm_s8_v9n_nt` (trecut pe placă bit cu bit, os-531), doar capătul schimbat (citește 2 vectori de
scări, scrie f32). Fără registre ale plăcii, fără firmware, nimic nou în QMD. Nimic din ele n-a rulat pe placă.
