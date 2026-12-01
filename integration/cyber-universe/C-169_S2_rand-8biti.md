# C-169 S2 — rândul scurt pe placă pentru pasul pe 8 biți: lista de lansări, gata de legat (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 323 (1 dec 2026).
Planul și predicțiile N1–N10 (scrise înainte de placă): `docs/C-169_PAS_8BITI_PLAN.md` §17.

## De ce acum
Poarta P-II a trecut (centrul, 1 dec 04:20) → pasul pe 8 biți e prioritatea 1. Înainte de pasul întreg (S4) trebuie un rând scurt
(S2): piesele noi, **bit cu bit** față de oracol, și **timpul fiecărei piese** pe formele adevărate ale pasului (#513, lot 6). Cu
cifrele lui aplic regula de oprire (plan §7) și știm dacă S4 merge lipit. Cinci din cele șase programe **n-au rulat niciodată pe placă**.

## Ce e nou în crate (doar adăugări)
`nvidia_ga104::q8_linear` — nu mai trebuie să construiți ordinea de mână:

```rust
use nvidia_ga104::q8_linear::{launches, Bufs, Ending, Product, Shape, Sizes, S2_SHAPES};
// Bufs { x, w, dy, bias, qa, qb, sa, sb, part, out }: adrese GPU (bias = 0: fără); Sizes::of(shape) = octeții fiecăruia
for l in launches(Product::Dw, Ending::Fused, shape, &bufs).unwrap().iter() {
    // l.code (+ l.sha256), l.registers, l.shared, l.step_100k, l.cbuf (0x800 B, push la 0x700), l.grid, l.block, l.name
}
```

| | Lanțul (`Ending::Chain`) | Lipit (`Ending::Fused`, S3a) |
|---|---|---|
| fwd | `q8_rows`(X), `q8_rows`(W), `mm_s8_v9n_nt`, `q8_rescale` | `q8_rows`(X), `q8_rows`(W), `mm_s8_v9n_nt_rs` |
| dX | `q8_rows`(dY), `q8_colmax` + `q8_cols_t`(W), mm, `q8_rescale` | … , `mm_s8_v9n_nt_rs` |
| dW | `q8_colmax` + `q8_cols_t`(dY), `q8_colmax` + `q8_cols_t`(X), mm, `q8_rescale` | … , `mm_s8_v9n_nt_rs` |
| pe Linear | 15 lansări | 12 lansări |

- Rezultatul f32 ajunge în `out`: fwd [t, n] (+ bias), dX [t, k], dW [n, k]. Lansările **una după alta** (fiecare citește ce a
  scris cea dinainte; `part` și `qa` / `qb` se refolosesc).
- `step_100k = true` doar la înmulțire: `to_bytes_with_sm_config_ga10x(&l.shared, SM_CONFIG_STEP_100K)` (ca os-531); la
  rest `to_bytes_with_shared(&l.shared)`. Programele mapate cu pagina de pază, ca toate.
- `None` = refuz (aliniere, formă, buffere suprapuse): nu lansați nimic. Aliniere: toate adresele de date la 16 B ajung.
- Oracolul pe procesor: `gpu_compute::q8_step::linear_fwd / linear_dx / linear_dw` cu `Order::Oracle` (Kronos A în F32).
- Exemplul complet, prin pushbuffer + QMD: `crates/nvidia-ga104/tests/sim_c169_s2_row.rs` (T336, SIMULARE: ambele capete =
  oracolul, bit cu bit, pe 4 seturi; ordinea documentată).

## Rândul propus (`--q8-s2`, cum a fost `--mm-s8-v9`)
1. **Seturile mici, bit cu bit față de oracol** (ca T336): `Shape` 128×128×256, 256×768×128, 128×512×128, 256×768×2 304
   (t × k × n), date ca în test (rânduri pe 2^±12, un rând zero), fwd / dX / dW, ambele capete. `out` umplut înainte cu
   `0x7fff_fff7`, garda după `out`. Rândul: `kt q8 set <t>x<k>x<n> <fwd|dx|dw> <chain|fused>: aceiasi biti | DIFERIT (prima pozitie)`.
2. **Formele întregi, lot 6** (`S2_SHAPES`: qkv 3 072×768×2 304, fc 3 072×768×3 072, proj 3 072×3 072×768), date aleatoare:
   - **verdict:** lipit = lanțul, bit cu bit (amândouă pe placă, fără oracol pe procesor — e prea mare);
   - **timpul fiecărei lansări** (mediana din 20, după o încălzire): `kt q8 <qkv|fc|proj> <fwd|dx|dw> <chain|fused> <nume>#<i>: <ns>`
     (ex. `kt q8 qkv dw fused q8_cols_t#2: 71234 ns`), plus suma pe produs și pe Linear.
3. **Opțional, dacă încape în fereastră:** `ln_fwd` → `q8_rows` față de `ln_fwd_q8` pe 3 072 × 768 (nota S3c: aceiași biți la y,
   μ, rstd, q, s + timpul celor două) — predicția N10.

Nu atinge pasul și nu schimbă nimic din ce merge azi. Martor în aceeași pornire nu e nevoie (nu comparăm pasul), dar dacă rândul
pornește după un rând de pas, scrieți ceasul (`ceas`), ca la os-531.

## Ce aștept (predicțiile, scrise înainte; procente = cât de sigur)
- N1 seturile mici = oracolul (85 %); N2 lipit = lanțul pe formele mari (90 %).
- Înmulțirea, qkv: fwd 0,14–0,20 ms, dX 0,10–0,15, dW 0,12–0,18 (45 %); fc / proj în plan §17 (35 %).
- `q8_rows` X 3 072 × 768: 25–45 µs (40 %); `q8_colmax` + `q8_cols_t` pe dY qkv: 0,12–0,20 ms (35 %); `q8_rescale` 3 072 × 2 304:
  0,10–0,15 ms (40 %); `_rs` ≤ `_nt` + 5 % (55 %).
- Un Linear qkv întreg: lanțul 0,80–1,15 ms, lipit 0,62–0,95 ms (35 %).

## Ce e nou pentru placă
5 programe care n-au rulat pe placă: `q8_rows`, `q8_colmax`, `q8_cols_t`, `q8_rescale` (S1b) și `mm_s8_v9n_nt_rs` (S3a; aceeași buclă
ca `mm_s8_v9n_nt`, trecut în os-531, doar capătul schimbat). Opțional `ln_fwd_q8` (S3c). Toate: memorie comună ≤ 30 720 B
(înmulțirea; treapta 100 KiB deja folosită), fără registre ale plăcii, fără firmware, nimic nou în QMD. Memoria în plus: sub 64 MiB
(`Sizes::of`, CALCUL).

## Ce urmează la noi (fără să aștept rândul)
S4 în SIMULARE: lista pasului pe 8 biți (cele 4 Linear × 12 straturi prin `q8_linear`, lipit), bit cu bit față de oracolul nostru,
apoi față de oracolul Q3 al lui Kronos când îl predă în `integrare/kronos/`. Pe placă, pasul doar după cifrele S2 (regula de oprire),
cu martorul P3p + v10 în aceeași pornire.
