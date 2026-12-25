#!/usr/bin/env sh
# SECOND host NAK tool (C-147 point 5: tensor cores, preparation only).
# Same idea as build.sh (NVK + NAK + nouveau drm-shim, no GPU), but from a
# current Mesa that has VK_KHR_cooperative_matrix in NVK. It lives in its own
# directory ($NAK2_HOME) and writes to tools/nak/out2/, so the first tool
# (Mesa 25.0.7, build.sh, tools/nak/out/) and the checksums of the programs on
# the board today are never touched.
#
#   sh tools/nak/build2.sh mesa         # once: download + build Mesa 26.3.1 into $NAK2_HOME (~20 min, 2 cores)
#   sh tools/nak/build2.sh mma16_f16    # 16x16x16 f16 -> f32 coopMatMulAdd -> tools/nak/out2/mma16_f16.sm86.{sass,txt}
#   sh tools/nak/build2.sh mma16_s8     # 16x16x32 s8 -> s32 (IMMA probe; compiled, not modelled)
#   sh tools/nak/build2.sh mm_tc        # C-160 point 7: training matmul on the tensor cores, f32 in/out, f16 products (session 157)
#   sh tools/nak/build2.sh mm_tc_gelu   # C-157 p.2: mm_tc with gelu_tr mode 1 in the store, mixed step (session 199)
#   sh tools/nak/build2.sh mm_tc128     # C-165 after os-416: mm_tc on 128x128 tiles, 256 threads, same bits (session 220)
#   sh tools/nak/build2.sh mm_tc_pf     # C-157 p.2 after os-423: mm_tc with the global loads issued ahead, same bits (session 229)
#   sh tools/nak/build2.sh mm_tc_v4     # C-157 p.2: mm_tc_pf with 128-bit loads, aligned products only, same bits (session 230)
#   sh tools/nak/build2.sh mm_tc_v5     # C-157 p.2: mm_tc_v4 with a 12 KiB block (per-warp output staging) -> 4 blocks per SM at 64 KiB, same bits (session 258)
#   sh tools/nak/build2.sh mm_tc_v6     # C-157 p.2: mm_tc_v5 with 64-bit f16 slice stores, transposed operands column-major, same bits (session 263)
#   sh tools/nak/build2.sh mm_tc_v7     # C-157 p.2: mm_tc_v6 with 16 bytes of padding per shared row (conflict-free reads), same bits (session 266)
#   sh tools/nak/build2.sh mm_tc_v8     # C-168 p.3: 128x128 blocks, 2 shared stages, A by rows / B by columns (all ldsm), same bits (session 279)
#   sh tools/nak/build2.sh mm_tc_v8n    # C-168 p.3: the same source with -DV8N: 128x64 blocks, 128 threads (session 279)
#   sh tools/nak/build2.sh mm_tc_v8_gelu  # C-168 p.5 P5b: mm_tc_v8.comp with -DGELU: mm_tc_gelu's store (GELU' with u at the bias slot) (session 291)
#   sh tools/nak/build2.sh mm_tc_v8n_gelu # C-168 p.5 P5b: mm_tc_v8.comp with -DV8N -DGELU (session 291)
#   sh tools/nak/build2.sh mm_tc_v7_gelu  # C-168 p.5 P5b: mm_tc_v7.comp with -DGELU (session 291)
#   sh tools/nak/build2.sh mm_tc_v8_geluf  # C-168 p.5 P5c: mm_tc_v8.comp with -DGELU_FWD: C = u (+bias) and act = GELU(u) at 0x730 (session 293)
#   sh tools/nak/build2.sh mm_tc_v8n_geluf # C-168 p.5 P5c: mm_tc_v8.comp with -DV8N -DGELU_FWD (session 293)
#   sh tools/nak/build2.sh mm_tc_v7_geluf  # C-168 p.5 P5c: mm_tc_v7.comp with -DGELU_FWD (session 293)
#   sh tools/nak/build2.sh mm_tc_v8_res   # C-168 p.5 P5d: mm_tc_v8.comp with -DRES: C = (v + bias) + res, res at 0x730 (session 294)
#   sh tools/nak/build2.sh mm_tc_v8n_res  # C-168 p.5 P5d: mm_tc_v8.comp with -DV8N -DRES (session 294)
#   sh tools/nak/build2.sh mm_tc_v7_res   # C-168 p.5 P5d: mm_tc_v7.comp with -DRES (session 294)
#   sh tools/nak/build2.sh mm_tc_v8r_res  # C-168 p.5 P5d: mm_tc_v8r.comp with -DRES (session 294)
#   sh tools/nak/build2.sh mm_tc_v8_gelu_pf # C-168 p.5 P5e: mm_tc_v8.comp with -DGELU -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v8n_gelu_pf # C-168 p.5 P5e: mm_tc_v8.comp with -DV8N -DGELU -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v7_gelu_pf # C-168 p.5 P5e: mm_tc_v7.comp with -DGELU -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v8_res_pf # C-168 p.5 P5e: mm_tc_v8.comp with -DRES -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v8n_res_pf # C-168 p.5 P5e: mm_tc_v8.comp with -DV8N -DRES -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v7_res_pf # C-168 p.5 P5e: mm_tc_v7.comp with -DRES -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v8r_res_pf # C-168 p.5 P5e: mm_tc_v8r.comp with -DRES -DPF: the tail reads issued one fragment ahead, same bits (session 295)
#   sh tools/nak/build2.sh mm_tc_v8r    # C-168 p.3 follow-up: mm_tc_v8 with B fragments first, A one at a time (fewer register copies), same bits (session 286)
#   sh tools/nak/build2.sh mm_tc_v9_{nn,nt,tn} / mm_tc_v9n_{nn,nt,tn} # C-168 p.3: transposes fixed, K slices of 32, no bound checks, same bits (session 296)
#   sh tools/nak/build2.sh mm_tc_v10_nt / mm_tc_v10n_nt # C-168 p.3 v10 F1: v9 _nt with -DOPF16 (A, B read as f16, 8 halves per 128-bit load), same bits (session 313)
#   sh tools/nak/build2.sh mm_tc_v10{,n}_{nn,tn}[_t2|_t2a] # C-168 p.3 v10 F4a: dX / dW with the transposed operands on f16 (T1 default, _t2 = T2, _t2a = T2 on A) (session 320)
#   sh tools/nak/build2.sh mm_tc_v10_tn_add # C-210 VITEZA nr. 5 p. 3: mm_tc_v10_tn with -DADD, C = C + v in the ending (session 490)
#   sh tools/nak/build2.sh mm_tc_d1_l1 / mm_tc_d2_nosts / mm_tc_d3_noldg # C-168 p.3 diagnostic: v9n_nt with loads from L1 only / no stores / no loads, TIME ONLY (session 301)
#   sh tools/nak/build2.sh mm_tc_d3h / mm_tc_d3p # C-180 step 1: d3 with f16 sums for the whole K / per K slice of 32 promoted to f32, TIME ONLY (session 378)
#   sh tools/nak/build2.sh mm_tc_d3q128 / mm_tc_d3q256 # C-180 step 1b: d3 with f16 sums promoted into f32 once every 128 / 256 of K, TIME ONLY (session 387)
#   sh tools/nak/build2.sh mm_tc128_v4  # C-157 p.2: mm_tc128 with mm_tc_v4's cure (loads ahead, 128 bits), same bits (session 231)
#   sh tools/nak/build2.sh mm_s8        # B1 step 3: int8 matmul on the tensor cores, 128x128 tiles, i32 out (session 225)
#   sh tools/nak/build2.sh mm_s8_v9_nt / mm_s8_v9n_nt  # C-169 I3: mm_s8 on the v9 skeleton, both operands K-major, K slices of 64 (session 309)
#   sh tools/nak/build2.sh mm_s8_v9_nt_rs / mm_s8_v9n_nt_rs  # C-169 S3a: -DRESCALE, the scale back (+ f32 bias) in the ending, f32 out (session 314)
#   sh tools/nak/build2.sh mm_s8_v9n_nt_rs_{res,geluf,gelu}  # C-169 S3b: -DRESCALE + today's tails (residual / GELU forward / GELU') after the scale (session 315)
#   sh tools/nak/build2.sh mm_s8_v9n_nt_rs_ns  # C-169 §63 D2: -DRESCALE -DNOSTORE, stores only on the sentinel's bits, a MEASURING program (session 359)
#   sh tools/nak/build2.sh mm_s8_v9n_nt_rs_pp  # C-169 §70: -DRESCALE -DPERSIST, at most 144 persistent blocks, the next tile's first slice read ahead, same bits (session 365)
#   sh tools/nak/build2.sh mm_s8_v9n_nt_rs{,_res,_geluf,_gelu}_pf  # C-169 S7: -DPF, the ending's reads of the next piece issued ahead, same bits (session 349)
#   sh tools/nak/build2.sh ln_fwd_h16  # C-168 v10 F3a: ln_fwd.comp with -DH16, y also written as an f16 copy (RN, as v9) (session 317)
#   sh tools/nak/build2.sh f16_copy    # C-168 v10 F3a: dst = f16(src), 8 per thread, 128-bit loads / store (session 317)
#   sh tools/nak/build2.sh ln_fwd_q8   # C-169 S3c: ln_fwd.comp with -DQ8, the LayerNorm row also rounded to 8 bits as q8_rows (session 316)
#   sh tools/nak/build2.sh q8_rows / q8_colmax / q8_cols_t / q8_rescale # C-169 leg I, "8 bits in the step": rounding per row / per column (transposed), scale back (session 312)
#   sh tools/nak/build2.sh q8_cols_t_v2  # C-169 S2b: q8_cols_t with the copy staged in shared memory and written along its rows, same bits (session 328)
#   sh tools/nak/build2.sh q8_rows_cm    # C-169 S5-B: q8_rows + q8_colmax of a weight matrix in one pass (64 rows per block), same bits (session 345)
#   sh tools/nak/build2.sh q8_wmax / q8_wscale / q8_wq  # C-173 (1b): the int8 copies of all the weight matrices in 3 launches (table of 48 entries), same bits (session 351)
#   sh tools/nak/build2.sh q8_wmax_cs / q8_wscale_h  # C-169 §65: the pairs' q8_wmax on H-row tiles + the bias column sums folded in, and its q8_wscale (session 360)
#   sh tools/nak/build2.sh mm_s8_v9n_nt_rs_{gelu,geluf}_pm / q8_wscale_g  # C-169 §77: the producers also write q8_wmax's partial maxima (64-column row partials), and the q8_wscale that reads them, same bits (session 373)
#   sh tools/nak/build2.sh ln_fwd_q8_w / q8_rows_w # C-169 §75: ln_fwd_q8 / q8_rows with one warp per row (32-thread blocks, row in registers, no barrier), same bits (session 370)
#   sh tools/nak/build2.sh q8_wscale_u  # C-169 §72 (U): q8_wscale with 8 loads issued at once, same bits (session 367)
#   sh tools/nak/build2.sh q8_wmax_sc   # C-169 §72 (F): q8_wmax.comp with -DSCALE: the scales made by the last block of each strip (tickets), no q8_wscale launch (session 367)
#   sh tools/nak/build2.sh colsum_tab   # C-173 (1a) step 2: the second pass of all the step's split column sums in one launch (table), same bits as colsum (session 356)
#   sh tools/nak/build2.sh colsum_tab_add # C-210 VITEZA nr. 5 step (1): colsum_tab.comp with -DADD: word 7 of an entry = 0 write / 1 add to dst (session 488)
#   sh tools/nak/build2.sh q8_cols_t_v3  # C-169 S2c: q8_cols_t_v2 with the column-maximum prologue on all 256 threads, same bits (session 342)
#   sh tools/nak/build2.sh mm_s8_v9r_nt / mm_s8_v9h_nt / mm_s8_v9hn_nt # C-169 I3 listing comparison only: -DREREADB (v9's wide order) / -DHOLDB (8 B fragments held), wide / narrow (session 309)
#   sh tools/nak/build2.sh attn_back_tile_tc # C-157: attn_back_tile_3's dQ / dK / dV on the tensor cores, f16 inputs (session 243)
#   sh tools/nak/build2.sh attn_back_tile_tc16 # C-157: attn_back_tile_tc in 16 KiB of shared memory, same arithmetic (session 244)
#   sh tools/nak/build2.sh attn_back_tile_tc16_v4 # C-157: attn_back_tile_tc16 with 128-bit loads, same bits (session 248)
#   sh tools/nak/build2.sh attn_back_tile_tc16_v4pf # C-157: attn_back_tile_tc16_v4 + the next tile read ahead, same bits (session 248)
#   sh tools/nak/build2.sh attn_back_tile0_tc # C-157: attn_back_tile0_3's dP = dO*V^T on the tensor cores, dot / dS F32 (session 245)
#   sh tools/nak/build2.sh attn_back_tile0_tc_v4 # C-157: attn_back_tile0_tc with 128-bit loads and stores, same bits (session 251)
#   sh tools/nak/build2.sh attn_back_tile0_tc_v5 # C-173 (2) A1: attn_back_tile0_tc_v4.comp with -DV5, no zeros right of the diagonal tile (session 353)
#   sh tools/nak/build2.sh attn_back_tile0_tc_v6 # C-173 (2) A2: attn_back_tile0_tc_v4.comp with -DV6, dP never written, recomputed in pass 2 (session 354)
#   sh tools/nak/build2.sh attn_fwd_tc  # C-168 p.4: causal attention forward on the tensor cores, two passes, P written once (session 282)
#   sh tools/nak/build2.sh attn_fwd_tc_pm # C-169 §81: attn_fwd_tc.comp with -DPMAX: + the partial maxima of att (session 376)
#   sh tools/nak/build2.sh attn_fwd_tc_f1    # C-173 p.3 F1: attn_fwd_tc.comp with -DF1: S kept from pass 1, one product less (session 427)
#   sh tools/nak/build2.sh attn_fwd_tc_f1_pm # C-173 p.3 F1: attn_fwd_tc.comp with -DF1 -DPMAX (session 427)
#   sh tools/nak/build2.sh attn_fwd_fa       # C-173 F step F-b: FlashAttention forward, one pass, lse instead of P (session 430)
#   sh tools/nak/build2.sh attn_fwd_fa_pm    # C-173 F step F-b: attn_fwd_fa.comp with -DPMAX (session 430)
#   sh tools/nak/build2.sh attn_dsum         # C-173 F step F-c: D = sum_e f16(dO) * O per row, an fma chain (session 432)
#   sh tools/nak/build2.sh attn_back_kv_fa   # C-173 F step F-c: FlashAttention backward per key tile: dK, dV, dS f16 half rows (session 432)
#   sh tools/nak/build2.sh attn_back_tile0_tc_h16     # C-173 p.3 D1: attn_back_tile0_tc_v4.comp with -DH16: dS stored as f16 half rows (session 427)
#   sh tools/nak/build2.sh attn_back_tile_tc16_h16    # C-173 p.3 D1: attn_back_tile_tc16_v4.comp with -DH16: reads those half rows (session 427)
#   sh tools/nak/build2.sh attn_back_tile_tc16_h16_dq # C-173 F step F-d: attn_back_tile_tc16_v4.comp with -DH16 -DDQ_ONLY: pass 0 (dQ) alone (session 433)
#   sh tools/nak/build2.sh attn_back_tile_tc16_h16_pm # C-173 p.3 D1: the same with -DPMAX (session 427)
#   sh tools/nak/build2.sh attn_back_tile_tc16_v4_pm # C-169 §81: attn_back_tile_tc16_v4.comp with -DPMAX: + the partial maxima of dqkv (session 376)
#   sh tools/nak/build2.sh attn_fwd_tc_pm_fold            # C-210 R-8: attn_fwd_tc.comp with -DPMAX -DFOLD: P written folded (session 511)
#   sh tools/nak/build2.sh attn_back_tile_tc16_v4_pm_fold # C-210 R-8: attn_back_tile_tc16_v4.comp with -DPMAX -DFOLD (session 511)
#   sh tools/nak/build2.sh attn_back_tile0_tc_v5_fold     # C-210 R-8: attn_back_tile0_tc_v4.comp with -DV5 -DFOLD (session 511)
#   sh tools/nak/build2.sh attn_fwd_tc_fold               # C-210 R-8 step 1b: attn_fwd_tc.comp with -DFOLD (the night chain, no -DPMAX) (session 512)
#   sh tools/nak/build2.sh attn_back_tile_tc16_v4_fold    # C-210 R-8 step 1b: attn_back_tile_tc16_v4.comp with -DFOLD (session 512)
#   sh tools/nak/build2.sh kernel <name> <push-constant bytes>
#
# Needs (Ubuntu 24.04): the apt packages listed in build.sh, plus
#   python3 -m venv $NAK2_HOME/venv && $NAK2_HOME/venv/bin/pip install meson==1.8.3 mako pyyaml packaging
#   cargo install --locked bindgen-cli@0.71.1 cbindgen@0.29.0      (Mesa 26.3 needs Meson >= 1.7, bindgen >= 0.71.1, Rust >= 1.85)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NAK2_HOME=${NAK2_HOME:-$HOME/.cache/cyber-gpu-nak2}
MESA_VER=26.3.1
# Computed by us on the tarball from archive.mesa3d.org (20 Nov 2026); compare with the release announcement.
MESA_SHA256=4e4e438eac7b840a9383988cbb7c08dad8041da544b9319fc26d319fa7348961
SRC=$NAK2_HOME/mesa-$MESA_VER
INST=$NAK2_HOME/inst
CHIP=${NOUVEAU_CHIPSET:-174}   # 0x174 = GA104 (RTX 3070 Ti) -> SM 8.6
MESON=${MESON:-$NAK2_HOME/venv/bin/meson}

case "${1:-}" in
mesa)
    mkdir -p "$NAK2_HOME"; cd "$NAK2_HOME"
    [ -f mesa.tar.xz ] || curl -fsSL -o mesa.tar.xz "https://archive.mesa3d.org/mesa-$MESA_VER.tar.xz"
    echo "$MESA_SHA256  mesa.tar.xz" | sha256sum -c -
    [ -d "$SRC" ] || tar xf mesa.tar.xz
    cd "$SRC"
    PATH=$NAK2_HOME/venv/bin:$HOME/.cargo/bin:/usr/lib/llvm-18/bin:$PATH "$MESON" setup build -Dprefix="$INST" \
        -Dvulkan-drivers=nouveau -Dgallium-drivers= -Dtools=drm-shim -Dplatforms= \
        -Dglx=disabled -Degl=disabled -Dgles1=disabled -Dgles2=disabled -Dopengl=false \
        -Dllvm=enabled -Dbuildtype=release -Dvideo-codecs=
    PATH=$NAK2_HOME/venv/bin:$HOME/.cargo/bin:/usr/lib/llvm-18/bin:$PATH ninja -C build install
    ;;
mma16_f16)
    exec sh "$0" kernel mma16_f16 32
    ;;
mma16_s8)
    exec sh "$0" kernel mma16_s8 32
    ;;
mm_tc)
    exec sh "$0" kernel mm_tc 48
    ;;
mm_tc128)
    exec sh "$0" kernel mm_tc128 48
    ;;
mm_tc_gelu)
    exec sh "$0" kernel mm_tc_gelu 48
    ;;
mm_tc_pf)
    exec sh "$0" kernel mm_tc_pf 48
    ;;
mm_tc_v4)
    exec sh "$0" kernel mm_tc_v4 48
    ;;
mm_tc_v5)
    exec sh "$0" kernel mm_tc_v5 48
    ;;
mm_tc_v6)
    exec sh "$0" kernel mm_tc_v6 48
    ;;
mm_tc_v7)
    exec sh "$0" kernel mm_tc_v7 48
    ;;
mm_tc_v8)
    exec sh "$0" kernel mm_tc_v8 48
    ;;
mm_tc_v8r)
    exec sh "$0" kernel mm_tc_v8r 48
    ;;
mm_tc_v8n)
    GLSL_DEFS=-DV8N; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n 48
    ;;
mm_tc_v8_gelu)
    GLSL_DEFS=-DGELU; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8_gelu 48
    ;;
mm_tc_v8n_gelu)
    GLSL_DEFS="-DV8N -DGELU"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n_gelu 48
    ;;
mm_tc_v7_gelu)
    GLSL_DEFS=-DGELU; KSRC=mm_tc_v7; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v7_gelu 48
    ;;
mm_tc_v8_geluf)
    GLSL_DEFS=-DGELU_FWD; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8_geluf 56
    ;;
mm_tc_v8n_geluf)
    GLSL_DEFS="-DV8N -DGELU_FWD"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n_geluf 56
    ;;
mm_tc_v7_geluf)
    GLSL_DEFS=-DGELU_FWD; KSRC=mm_tc_v7; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v7_geluf 56
    ;;
mm_tc_v8_res)
    GLSL_DEFS=-DRES; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8_res 56
    ;;
mm_tc_v8n_res)
    GLSL_DEFS="-DV8N -DRES"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n_res 56
    ;;
mm_tc_v7_res)
    GLSL_DEFS=-DRES; KSRC=mm_tc_v7; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v7_res 56
    ;;
mm_tc_v8r_res)
    GLSL_DEFS=-DRES; KSRC=mm_tc_v8r; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8r_res 56
    ;;
mm_tc_v8_gelu_pf)
    GLSL_DEFS="-DGELU -DPF"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8_gelu_pf 48
    ;;
mm_tc_v8n_gelu_pf)
    GLSL_DEFS="-DV8N -DGELU -DPF"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n_gelu_pf 48
    ;;
mm_tc_v7_gelu_pf)
    GLSL_DEFS="-DGELU -DPF"; KSRC=mm_tc_v7; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v7_gelu_pf 48
    ;;
mm_tc_v8_res_pf)
    GLSL_DEFS="-DRES -DPF"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8_res_pf 56
    ;;
mm_tc_v8n_res_pf)
    GLSL_DEFS="-DV8N -DRES -DPF"; KSRC=mm_tc_v8; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8n_res_pf 56
    ;;
mm_tc_v7_res_pf)
    GLSL_DEFS="-DRES -DPF"; KSRC=mm_tc_v7; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v7_res_pf 56
    ;;
mm_tc_v8r_res_pf)
    GLSL_DEFS="-DRES -DPF"; KSRC=mm_tc_v8r; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_tc_v8r_res_pf 56
    ;;
mm_tc_v9_nn|mm_tc_v9_nt|mm_tc_v9_tn|mm_tc_v9n_nn|mm_tc_v9n_nt|mm_tc_v9n_tn)
    # C-168 p.3 (session 296): mm_tc_v9.comp, transposes fixed at compile time, slices of 32, no bound checks
    D=""
    case "$1" in mm_tc_v9n_*) D="-DV9N";; esac
    case "$1" in *_nt) D="$D -DOPB_T";; *_tn) D="$D -DOPA_T";; esac
    GLSL_DEFS=$D; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_v10_nt|mm_tc_v10n_nt)
    # C-168 p.3 v10 F1 (session 313, docs/C-168_V10_F16_PROPUNERE.md): mm_tc_v9.comp _nt with -DOPF16, A and B read as f16
    D="-DOPB_T -DOPF16"
    case "$1" in mm_tc_v10n_*) D="-DV9N $D";; esac
    GLSL_DEFS=$D; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_v10_nn|mm_tc_v10n_nn|mm_tc_v10_tn|mm_tc_v10n_tn|mm_tc_v10_nn_t2|mm_tc_v10n_nn_t2|mm_tc_v10_tn_t2|mm_tc_v10n_tn_t2|mm_tc_v10_tn_t2a|mm_tc_v10n_tn_t2a)
    # C-168 p.3 v10 F4a (session 320, docs/C-168_V10_F16_PROPUNERE.md section 15): the transposed operands on f16 (dX = _nn,
    # dW = _tn); default T1 (the opposite layout in shared memory), _t2 = T2 (the transpose in registers), _t2a = T2 on A only
    D="-DOPF16"
    case "$1" in *_tn*) D="-DOPA_T $D";; esac
    case "$1" in mm_tc_v10n_*) D="-DV9N $D";; esac
    case "$1" in *_t2) D="$D -DT2";; *_t2a) D="$D -DT2A";; esac
    GLSL_DEFS=$D; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_v10_tn_add)
    # C-210 VITEZA nr. 5 step (3) (session 490, docs/C-210_V5_ADUNAREA_IN_COADA.md section 3): mm_tc_v10_tn with -DADD,
    # the ending reads C and writes C + v (cap-dW added straight into the accumulator)
    GLSL_DEFS="-DOPA_T -DOPF16 -DADD"; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_d1_l1|mm_tc_d2_nosts|mm_tc_d3_noldg)
    # C-168 p.3 diagnostic (session 301, docs/C-168_P3_DIAG_TIMP.md): mm_tc_v9n_nt with the K step a runtime 0 (d1: loads
    # from L1 only), in addition no stores of the next slice (d2), in addition no loads (d3); TIME ONLY, the result is not mm_tc's
    case "$1" in mm_tc_d1_l1) X=-DDIAG_L1;; mm_tc_d2_nosts) X=-DDIAG_NOSTS;; *) X=-DDIAG_NOLDG;; esac
    GLSL_DEFS="-DV9N -DOPB_T $X"; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_d3h|mm_tc_d3p)
    # C-180 step 1 (session 378, docs/C-180_D3H_PLAN.md): mm_tc_d3_noldg with f16 sums (d3h: f16 accumulators for the
    # whole K loop; d3p: f16 sums per K slice of 32 added into f32); TIME ONLY, the result is not mm_tc's
    case "$1" in mm_tc_d3h) X=-DACC16;; *) X=-DACC16P;; esac
    GLSL_DEFS="-DV9N -DOPB_T -DDIAG_NOLDG $X"; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc_d3q128|mm_tc_d3q256)
    # C-180 step 1b (session 387, docs/C-180_OS601.md §3): mm_tc_d3_noldg with f16 sums promoted into f32 once every
    # 128 / 256 of K (-DACC16Q=L); TIME ONLY, the result is not mm_tc's
    case "$1" in mm_tc_d3q128) X=-DACC16Q=128;; *) X=-DACC16Q=256;; esac
    GLSL_DEFS="-DV9N -DOPB_T -DDIAG_NOLDG $X"; KSRC=mm_tc_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel "$1" 48
    ;;
mm_tc128_v4)
    exec sh "$0" kernel mm_tc128_v4 48
    ;;
q8_rows)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_rows 28
    ;;
q8_rows_cm)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_rows_cm 36
    ;;
q8_wmax)
    exec sh "$0" kernel q8_wmax 24
    ;;
q8_wscale)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_wscale 24
    ;;
q8_wq)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_wq 24
    ;;
q8_wscale_u)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_wscale_u 24
    ;;
q8_wmax_sc)
    FMA_EXACT=1; GLSL_DEFS=-DSCALE; KSRC=q8_wmax; export FMA_EXACT GLSL_DEFS KSRC
    exec sh "$0" kernel q8_wmax_sc 32
    ;;
q8_wmax_cs)
    exec sh "$0" kernel q8_wmax_cs 40
    ;;
q8_wscale_h)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_wscale_h 28
    ;;
colsum_tab)
    exec sh "$0" kernel colsum_tab 16
    ;;
colsum_tab_add)
    GLSL_DEFS=-DADD; KSRC=colsum_tab; export GLSL_DEFS KSRC
    exec sh "$0" kernel colsum_tab_add 16
    ;;
ln_fwd_h16)
    GLSL_DEFS=-DH16; KSRC=ln_fwd; export GLSL_DEFS KSRC
    exec sh "$0" kernel ln_fwd_h16 68
    ;;
f16_copy)
    exec sh "$0" kernel f16_copy 20
    ;;
ln_fwd_q8)
    FMA_EXACT=1; GLSL_DEFS=-DQ8; KSRC=ln_fwd; export FMA_EXACT GLSL_DEFS KSRC
    exec sh "$0" kernel ln_fwd_q8 76
    ;;
ln_fwd_q8_w)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel ln_fwd_q8_w 76
    ;;
q8_rows_w)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_rows_w 28
    ;;
q8_colmax)
    exec sh "$0" kernel q8_colmax 24
    ;;
q8_cols_t)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_cols_t 40
    ;;
q8_cols_t_v2)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_cols_t_v2 40
    ;;
q8_cols_t_v3)
    FMA_EXACT=1; export FMA_EXACT
    exec sh "$0" kernel q8_cols_t_v3 40
    ;;
q8_rescale)
    exec sh "$0" kernel q8_rescale 52
    ;;
mm_s8_v9_nt)
    KSRC=mm_s8_v9; export KSRC
    exec sh "$0" kernel mm_s8_v9_nt 48
    ;;
mm_s8_v9n_nt)
    GLSL_DEFS=-DV9N; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt 48
    ;;
mm_s8_v9_nt_rs)
    GLSL_DEFS=-DRESCALE; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9_nt_rs 64
    ;;
mm_s8_v9n_nt_rs)
    GLSL_DEFS="-DV9N -DRESCALE"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs 64
    ;;
mm_s8_v9n_nt_rs_ns)
    GLSL_DEFS="-DV9N -DRESCALE -DNOSTORE"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_ns 72
    ;;
mm_s8_v9n_nt_rs_pp)
    GLSL_DEFS="-DV9N -DRESCALE -DPERSIST"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_pp 72
    ;;
mm_s8_v9n_nt_rs_res)
    GLSL_DEFS="-DV9N -DRESCALE -DRES"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_res 72
    ;;
mm_s8_v9n_nt_rs_geluf)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU_FWD"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_geluf 72
    ;;
mm_s8_v9n_nt_rs_gelu)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_gelu 64
    ;;
mm_s8_v9n_nt_rs_gelu_pm)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU -DPMAX"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_gelu_pm 80
    ;;
mm_s8_v9n_nt_rs_geluf_pm)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU_FWD -DPMAX"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_geluf_pm 80
    ;;
q8_wscale_g)
    FMA_EXACT=1; GLSL_DEFS="-DPMAX"; KSRC=q8_wscale; export FMA_EXACT GLSL_DEFS KSRC
    exec sh "$0" kernel q8_wscale_g 24
    ;;
mm_s8_v9n_nt_rs_pf)
    GLSL_DEFS="-DV9N -DRESCALE -DPF"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_pf 64
    ;;
mm_s8_v9n_nt_rs_res_pf)
    GLSL_DEFS="-DV9N -DRESCALE -DRES -DPF"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_res_pf 72
    ;;
mm_s8_v9n_nt_rs_geluf_pf)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU_FWD -DPF"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_geluf_pf 72
    ;;
mm_s8_v9n_nt_rs_gelu_pf)
    GLSL_DEFS="-DV9N -DRESCALE -DGELU -DPF"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9n_nt_rs_gelu_pf 64
    ;;
mm_s8_v9h_nt)
    GLSL_DEFS=-DHOLDB; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9h_nt 48
    ;;
mm_s8_v9hn_nt)
    GLSL_DEFS="-DV9N -DHOLDB"; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9hn_nt 48
    ;;
mm_s8_v9r_nt)
    GLSL_DEFS=-DREREADB; KSRC=mm_s8_v9; export GLSL_DEFS KSRC
    exec sh "$0" kernel mm_s8_v9r_nt 48
    ;;
mm_s8)
    exec sh "$0" kernel mm_s8 48
    ;;
attn_back_tile_tc)
    exec sh "$0" kernel attn_back_tile_tc 64
    ;;
attn_back_tile_tc16)
    exec sh "$0" kernel attn_back_tile_tc16 64
    ;;
attn_back_tile_tc16_v4)
    exec sh "$0" kernel attn_back_tile_tc16_v4 64
    ;;
attn_back_tile_tc16_v4pf)
    exec sh "$0" kernel attn_back_tile_tc16_v4pf 64
    ;;
attn_back_tile0_tc)
    exec sh "$0" kernel attn_back_tile0_tc 64
    ;;
attn_back_tile0_tc_v4)
    exec sh "$0" kernel attn_back_tile0_tc_v4 64
    ;;
attn_back_tile0_tc_v5)
    GLSL_DEFS=-DV5; KSRC=attn_back_tile0_tc_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile0_tc_v5 64
    ;;
attn_back_tile0_tc_v6)
    GLSL_DEFS=-DV6; KSRC=attn_back_tile0_tc_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile0_tc_v6 64
    ;;
attn_back_tile0_tc_h16)
    GLSL_DEFS=-DH16; KSRC=attn_back_tile0_tc_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile0_tc_h16 64
    ;;
attn_back_tile_tc16_h16_dq)
    GLSL_DEFS="-DH16 -DDQ_ONLY"; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_h16_dq 64
    ;;
attn_back_tile_tc16_h16)
    GLSL_DEFS=-DH16; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_h16 64
    ;;
attn_back_tile_tc16_h16_pm)
    GLSL_DEFS="-DH16 -DPMAX"; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_h16_pm 76
    ;;
attn_fwd_tc)
    exec sh "$0" kernel attn_fwd_tc 44
    ;;
attn_fwd_tc_pm)
    GLSL_DEFS=-DPMAX; KSRC=attn_fwd_tc; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_tc_pm 60
    ;;
attn_fwd_tc_f1)
    GLSL_DEFS=-DF1; KSRC=attn_fwd_tc; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_tc_f1 44
    ;;
attn_fwd_tc_f1_pm)
    GLSL_DEFS="-DF1 -DPMAX"; KSRC=attn_fwd_tc; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_tc_f1_pm 60
    ;;
attn_back_tile_tc16_v4_pm)
    GLSL_DEFS=-DPMAX; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_v4_pm 76
    ;;
attn_fwd_fa)
    exec sh "$0" kernel attn_fwd_fa 44
    ;;
attn_fwd_fa_pm)
    GLSL_DEFS=-DPMAX; KSRC=attn_fwd_fa; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_fa_pm 60
    ;;
attn_dsum)
    exec sh "$0" kernel attn_dsum 40
    ;;
attn_back_kv_fa)
    exec sh "$0" kernel attn_back_kv_fa 64
    ;;
attn_fwd_tc_pm_fold)
    GLSL_DEFS="-DPMAX -DFOLD"; KSRC=attn_fwd_tc; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_tc_pm_fold 60
    ;;
attn_back_tile_tc16_v4_pm_fold)
    GLSL_DEFS="-DPMAX -DFOLD"; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_v4_pm_fold 76
    ;;
attn_back_tile0_tc_v5_fold)
    GLSL_DEFS="-DV5 -DFOLD"; KSRC=attn_back_tile0_tc_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile0_tc_v5_fold 64
    ;;
attn_fwd_tc_fold)
    GLSL_DEFS=-DFOLD; KSRC=attn_fwd_tc; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_fwd_tc_fold 44
    ;;
attn_back_tile_tc16_v4_fold)
    GLSL_DEFS=-DFOLD; KSRC=attn_back_tile_tc16_v4; export GLSL_DEFS KSRC
    exec sh "$0" kernel attn_back_tile_tc16_v4_fold 64
    ;;
kernel)
    NAME=${2:?nume}; PUSH=${3:?octeti push constants}
    OUT=$HERE/out2; TMP=$(mktemp -d); mkdir -p "$OUT"
    LIB=$(dirname "$(find -L "$INST" -name libnouveau_noop_drm_shim.so | head -1)")
    # KSRC / GLSL_DEFS: one source compiled into two programs (mm_tc_v8n = mm_tc_v8.comp with -DV8N)
    glslangValidator -V --target-env vulkan1.3 ${GLSL_DEFS:-} "$HERE/${KSRC:-$NAME}.comp" -o "$TMP/$NAME.spv"
    if [ "${FMA_EXACT:-0}" = 1 ]; then   # C-169 leg I: keep every fma() fused (spv_fma_exact.py)
        spirv-dis --raw-id "$TMP/$NAME.spv" -o "$TMP/$NAME.dis"
        python3 "$HERE/spv_fma_exact.py" "$TMP/$NAME.dis" "$TMP/$NAME.fma.dis"
        spirv-as --target-env vulkan1.3 --preserve-numeric-ids "$TMP/$NAME.fma.dis" -o "$TMP/$NAME.spv"
    fi
    spirv-val --target-env vulkan1.3 "$TMP/$NAME.spv"
    cc -O1 -Wall -o "$TMP/nak_dump_cm" "$HERE/nak_dump_cm.c" -lvulkan
    VK_ICD_FILENAMES="$INST/share/vulkan/icd.d/nouveau_icd.x86_64.json" \
    LD_PRELOAD="$LIB/libnouveau_noop_drm_shim.so" NOUVEAU_CHIPSET=$CHIP NAK_DEBUG=print MESA_SHADER_CACHE_DISABLE=true \
        "$TMP/nak_dump_cm" "$TMP/$NAME.spv" "$PUSH" > "$TMP/nak.log" 2>&1 || { cat "$TMP/nak.log" >&2; exit 1; }
    grep -q "pipeline compiled" "$TMP/nak.log"
    grep -q "^Encoded shader:" "$TMP/nak.log" || { echo "NAK nu a tiparit codul (cache?)" >&2; exit 1; }
    grep "^coopmat:\|^device:" "$TMP/nak.log" > "$OUT/coopmat_shapes.sm86.txt"
    awk '/NAK IR after/{n=NR} {l[NR]=$0} END{for(i=n;i<=NR;i++) if (l[i] !~ /^pipeline compiled/) print l[i]}' \
        "$TMP/nak.log" > "$OUT/$NAME.sm86.txt"
    awk '/^Encoded shader:/{f=1;next} f&&/^ /{for(i=1;i<=NF;i++) print $i} f&&!/^ /{f=0}' "$TMP/nak.log" \
        | python3 -c "import sys,struct; sys.stdout.buffer.write(b''.join(struct.pack('<I',int(w,16)) for w in sys.stdin.read().split()))" \
        > "$OUT/$NAME.sm86.sass"
    [ -s "$OUT/$NAME.sm86.sass" ] || { echo "binar gol" >&2; exit 1; }
    sha256sum "$OUT/$NAME.sm86.sass"
    rm -rf "$TMP"
    ;;
*)
    echo "usage: $0 mesa|mma16_f16|mma16_s8|mm_tc|mm_tc128|mm_tc_gelu|mm_tc_pf|mm_tc_v4|mm_tc_v5|mm_tc_v6|mm_s8|attn_back_tile_tc|attn_back_tile_tc16|attn_back_tile_tc16_v4|attn_back_tile_tc16_v4pf|attn_back_tile0_tc|attn_back_tile0_tc_v4|attn_back_tile0_tc_v5|attn_back_tile0_tc_v6|attn_fwd_tc|kernel <nume> <octeti>" >&2; exit 2
    ;;
esac
