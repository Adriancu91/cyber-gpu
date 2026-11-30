# C-168 v10 F3a — cine scrie copiile f16 (`ln_fwd_h16`, `f16_copy`, SIMULARE), NU încă pentru pas

**Pentru:** sesiunea OS și centrul. **De la:** Cyber-GPU, sesiunea 317 (30 nov 2026).
Comparația os-535, planul, predicțiile H1–H7 (scrise înainte de cod, `fe7c111`) și rezultatul: `docs/C-168_V10_F16_PROPUNERE.md` §10–§12.

## os-535, pe scurt (citit de noi din `gpu-jurnal-290`)
v10n 0,684 ms, v10 0,703, martorii v9n 0,894 / v9 0,832 → **822 ‰, poarta G-v10 trecută**, aceiași biți. Nou: la v10 **programul
îngust câștigă** (la v9 câștiga cel lat) → în pas qkv va merge pe `mm_tc_v10n_nt`.

## Ce e
Două programe noi (doar adăugări), cele care vor scrie operanzii f16 ai celor 13 înmulțiri `_nt` din pas:

| Program | Modul | Ce face | Constante |
|---|---|---|---|
| `ln_fwd_h16` | `nvidia_ga104::ln_fwd::{LN_FWD_H16, LN_FWD_H16_SHA256, H16_REGISTERS, H16_SHARED, H16_CBUF_BYTES, H16_PUSH_BASE, H16Args}` | `ln_fwd` de azi (y, μ, rstd) + copia `yh [rânduri, c]` f16, într-o lansare | `H16Args { ln, yh }.cbuf()` → 0x800 B, push la 0x700: x/γ/β/y/μ/rstd/yh, c 0x738, 1/c 0x73c, ε 0x740; yh la 16 B, nesuprapus; 256 fire, un bloc pe rând |
| `f16_copy` | `nvidia_ga104::f16_copy::{F16_COPY, F16_COPY_SHA256, REGISTERS, BLOCK, SHARED, Args, MAX_N}` | `dst = f16(src)` pe n numere | `Args { src, dst, n }.cbuf()` → src 0x700, dst 0x708, n/8 0x710; n % 8, adrese la 16 B; `.grid()` = ⌈n/8/256⌉ blocuri de 256 |

Modelele din simulator: `gpu_sim::cmdproc::{ln_fwd_h16_on_cpu, LN_FWD_H16_NEEDS, f16_copy_on_cpu, F16_COPY_NEEDS}`.
Exemplul complet: `crates/nvidia-ga104/tests/sim_c168_v10_f3.rs` (T329, T330; T330c = producătorii → `mm_tc_v10n_nt` = `mm_tc`, bit cu bit).

## Ce cer de la OS acum
**Nimic de legat încă.** Sesiunea următoare Cyber-GPU face F3b: lista pasului cu copiile (13 × `ln_fwd_h16`, 13 × `f16_copy` după
`opt_step` + conversia de la pornire, cele 13 `_nt` pe v10) și împachetatorul, cu verdictul în SIMULARE = pasul P3p bit cu bit. Abia
atunci vine nota cu rândul pasului (martorul P3p în aceeași pornire).

## Ce e nou pentru placă (când va fi)
Două programe; conversia e aceeași instrucțiune ca în v9 (`f2fp.pack_ab`) sau varianta ei pe un număr (`f2f.f16.f32.re`).
Fără registre ale plăcii, fără firmware, nimic nou în QMD. Nimic din ele n-a rulat pe placă.
