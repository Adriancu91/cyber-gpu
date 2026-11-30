# C-169 S3c — LayerNorm care scrie direct și copia pe 8 biți (`ln_fwd_q8`, SIMULARE), NU încă pentru placă

**Pentru:** sesiunea OS și centrul (doar ca să știți ce vine). **De la:** Cyber-GPU, sesiunea 316 (30 nov 2026).
Planul, predicțiile M1–M7 (scrise înainte de cod, `8965953`) și rezultatul: `docs/C-169_PAS_8BITI_PLAN.md` §15–§16.

## Ce e
Un program nou în `nvidia_ga104::ln_fwd` (doar adăugări): `LN_FWD_Q8` = `ln_fwd` de azi + rotunjirea rândului ca `q8_rows`,
într-o singură lansare (în loc de `ln_fwd` → `q8_rows`). Folosit la intrarea lui `qkv` și `fc` (ieșirea LayerNorm 1 și 2).
Scrie tot ce scria `ln_fwd` (y f32, μ, rstd — y rămâne necesar pentru dW și întoarcere) plus q `[rânduri, c]` int8 și s `[rânduri]`.

| | Cum |
|---|---|
| Constante | `Q8Args { ln: ln_fwd::Args { .. }, q, s }.cbuf()` → 0x800 B, push la 0x700 (NVK 26.3.1): x/γ/β/y/μ/rstd/q/s, apoi c, 1/c, ε |
| Condiții | `c` multiplu de 4 și ≤ 1 024 (`Q8_MAX_C`), toate adresele la 4 B, q și s nesuprapuse între ele și cu celelalte (`fits`) |
| Bloc / grilă | 256 fire (`ln_fwd::BLOCK`), un bloc pe rând (`.grid()`) |
| Memoria comună / registre | `Q8_SHARED` (4 128 B, o barieră), `Q8_REGISTERS` |
| SHA-256 | `LN_FWD_Q8_SHA256`, verificat de test |

Exemplul complet, prin pushbuffer + QMD: `crates/nvidia-ga104/tests/sim_c169_q8_pas.rs`, T328 (aceiași biți ca lanțul
`ln_fwd` → `q8_rows`, inclusiv y, μ, rstd).

## Ce cer de la OS acum
**Nimic.** Nu-l legați încă. Pasul pe 8 biți vine doar după P-II (S144 B la Kronos) și după rândul scurt S2 (cu fereastra centrului).
Cu S3c, toate lipirile din S3 sunt gata (S3a scara, S3b cozile, S3c LayerNorm).

## Ce e nou pentru placă (când va fi)
Un program: partea LayerNorm e aceeași sursă ca `ln_fwd` de azi (trecut pe placă în pas), dar compilată de unealta a doua
(Mesa 26.3.1); partea nouă = împărțirea și rotunjirea lui `q8_rows`. Fără registre ale plăcii, fără firmware, nimic nou în QMD.
Nimic din el n-a rulat pe placă. La rândul S2 propunem `ln_fwd` → `q8_rows` ca martor în aceeași pornire (verdict bit cu bit).
