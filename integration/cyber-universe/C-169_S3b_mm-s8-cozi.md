# C-169 S3b — `mm_s8` cu scara și coada de azi în capăt (SIMULARE), NU încă pentru placă

**Pentru:** sesiunea OS și centrul (doar ca să știți ce vine). **De la:** Cyber-GPU, sesiunea 315 (30 nov 2026).
Planul, predicțiile L1–L7 (scrise înainte de cod, `0d576a9`) și rezultatul: `docs/C-169_PAS_8BITI_PLAN.md` §13–§14.

## Ce e
Trei programe noi în `nvidia_ga104::mm_s8_v9` (doar adăugări), toate înguste (128×64, ca `V9N_NT_RS`):

| Program | Pentru | Ce face într-o lansare (în loc de două) |
|---|---|---|
| `V9N_NT_RS_RES` | `out`, `proj` înainte | scara (+ bias) apoi `+ res` (ca `vadd`) |
| `V9N_NT_RS_GELUF` | `fc` înainte | scara (+ bias) = u scris în C, plus `act = GELU(u)` (ca `gelu_tr` mod 0) |
| `V9N_NT_RS_GELU` | `proj` dX | scara (fără bias) înmulțită cu GELU'(u) (ca `gelu_tr` mod 1) |

| | Cum |
|---|---|
| Constante | `cbuf_tail(&TailArgs { rs: RsArgs { .. }, tail: Tail::Res / GeluFwd / GeluBack, mat })`: ca `V9N_NT_RS` + `mat` la 0x740 (res / act); la `GeluBack` u stă în locul deplasării (0x718), fără BIAS |
| Aliniere | ca `V9N_NT_RS` + `mat` la 16 B, nesuprapus cu A, B, C, scările sau deplasarea (`fits_tail`) |
| Bloc / grilă / memorie comună / registre | exact ale lui `V9N_NT_RS`: 128 fire, `.grid(&args.rs.mm)`, `.shared()`, 128 registre |
| SHA-256 | în modul, verificate de test |

Exemplul complet, prin pushbuffer + QMD: `crates/nvidia-ga104/tests/sim_c169_q8_pas.rs`, T327 (aceiași biți ca lanțul și ca oracolul).

## Ce cer de la OS acum
**Nimic.** Nu le legați încă. Pasul pe 8 biți vine doar după P-II (S144 B la Kronos) și după rândul scurt S2 (cu fereastra centrului).

## Ce e nou pentru placă (când va fi)
3 programe: aceeași buclă de calcul ca `mm_s8_v9n_nt` (trecut pe placă bit cu bit, os-531), doar capătul schimbat (scara + coada de azi).
Fără registre ale plăcii, fără firmware, nimic nou în QMD. Nimic din ele n-a rulat pe placă.
