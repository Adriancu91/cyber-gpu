# C-168 p.3 v10 F4a — dX / dW cu operanzii citiți ca f16 (4 programe), gata pentru rândul scurt (SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 320 (30 nov 2026).
Planul, predicțiile (scrise înainte de cod) și rezultatele: `docs/C-168_V10_F16_PROPUNERE.md` §15–§16. Nimic de aici n-a rulat pe placă.
**Nu e nimic de legat în pas încă**: doar un rând scurt propus, cu poarta G-v10b. Comparațiile `--pas-v10` (F3b) au întâietate.

## Ce e
- **dX** = `_nn`: `C[m,n] = A[m,k] · B[k,n]` (flags `0`), A = dY, B = W (stocat k × n). **dW** = `_tn`: `C[m,n] = A[k,m]ᵀ · B[k,n]`
  (flags `TA`), A = dY, B = X. Exact produsele lui `mm_tc_v9{,n}_nn` / `_tn`, dar **A și B stau ca f16** (2 octeți pe număr, în
  aceeași așezare ca f32-ul de azi: elementul (rând, coloană) al matricei stocate la octetul `2·(rând·lățime + coloană)`).
- **Aceiași biți ca `mm_tc` / v9** pe operanzii f32 din care s-au făcut copiile cu `nvidia_ga104::mm_tc_v10::to_f16` (sau
  `f16_copy` pe placă). T333b: bit cu bit în SIMULARE, 24 de seturi, la 64 și la 100 KiB.
- Alegerea: `mm_tc_v10::pick_layout(&args, îngust)` (toate cele 6 programe v10; `pick` de la F1 rămâne doar `_nt`). Aliniere:
  m % 128, n % 64 / 128, k % 32, adresele copiilor multiplu de 16, C multiplu de 4.

## Cele patru programe
| | `V10_NN` | `V10N_NN` | `V10_TN` | `V10N_TN` |
|---|---|---|---|---|
| fișier | `mm_tc_v10_nn` | `mm_tc_v10n_nn_t2` | `mm_tc_v10_tn` | `mm_tc_v10n_tn_t2` |
| bloc | 128×128, 256 fire | 128×64, 128 fire | 128×128, 256 fire | 128×64, 128 fire |
| registre (QMD) | 120 (v9: 136) | 144 (v9n: 168) | 112 (v9: 128) | 136 (v9n: 160) |
| memoria comună | 40 960 B | 30 720 B | 40 960 B | 30 720 B |
| blocuri / SM @64k / @100k | 1 / **2** (v9: 1 / 1) | = v9n | = v9 | = v9n |
| SHA-256 (început…sfârșit) | `ddf24862…ab21f394` | `f02fe140…a765986c3` | `73e5d194…7ee7ac56` | `e98b9957…930e507` |

Sumele întregi sunt în `crates/nvidia-ga104/src/mm_tc_v10.rs` (verificate de test). Lansarea: ca la F1 (`prog.block()`,
`prog.grid(&args)`, `prog.shared()` cu `SM_CONFIG_STEP_100K`, cbuf-ul `mm_tc::Args{…}.cbuf()` la 0x700). Modelele pentru teste:
`gpu_sim::cmdproc::{mm_tc_v10_nn_on_cpu, mm_tc_v10n_nn_on_cpu, mm_tc_v10_tn_on_cpu, mm_tc_v10n_tn_on_cpu,
MM_TC_V10_DXDW_NEEDS, MM_TC_V10N_DXDW_NEEDS}`.

## Rândul scurt propus (F4b, `--mm-tc-f16-dxdw`; doar cu fereastra centrului)
1. Seturile mici (ca T333b): 128×32×(64/128), 256×64×(128/256), 128×160×(192/384), cu și fără BIAS, pe toate patru; copiile
   cu `to_f16` pe procesor; C cu santinelă; verdict **bit cu bit față de `mm_tc` pe f32** (și față de v9 pe aceeași formă).
2. Formele Linear-ului qkv (aceeași familie ca proba F2), în VRAM, @100k, în aceeași pornire și în ordinea martor → v10:
   - dX `_nn` 6 144 × 768 × 2 304: `mm_tc_v9n_nn`, `mm_tc_v10n_nn_t2`, `mm_tc_v9_nn`, `mm_tc_v10_nn`;
   - dW `_tn` 2 304 × 768 × 6 144: `mm_tc_v9_tn`, `mm_tc_v10_tn`, `mm_tc_v9n_tn`, `mm_tc_v10n_tn_t2`;
   copiile f16 urcate o dată, **în afara cronometrului**. Rândurile: `kt mm_tc_v10* dx|dw: … median ns, TFLOP/s` + `aceiasi biti`.
3. Ce așteptăm (DEDUS, scris înainte, încredere 40 %): cel mai bun v10 / cel mai bun v9 pe aceeași formă **780–900 ‰** pe dX,
   **780–950 ‰** pe dW (dW are mai multe instrucțiuni decât v9 pe listare; câștigul vine doar din octeți). **Poarta G-v10b:**
   ≤ 950 ‰; dacă trece doar una, doar aceea merge mai departe.

**Ce e nou pentru placă:** 4 programe cu instrucțiuni pe care programele noastre de antrenare nu le-au folosit pe placă:
`ldsm.16.m8n8.trans` (v10_nn, v10_tn), `movm.16.m8n8.trans` + citiri comune de 32 de biți (v10_tn), perechi `prmt` scrise cu 32 de
biți (cele înguste). De aceea setul mic bit cu bit e pasul 1. Nicio scriere în registre, niciun firmware, nimic schimbat în pas.
