// mm_s8_v9.comp's K loop and ending for one 128 x BN tile (row0, col0), included by mm_s8_v9.comp: once in every
// program of that source, PP_ROUNDS times one after the other with -DPERSIST (C-169 §70-§71). Not a program by itself.
// The text is the one main() held before session 365, plus the -DPERSIST block before the ending and the -DPMAX lines
// of C-169 §77 (session 373) in and after the ending.
    for (uint it = 0u; it < nk; it++) {
        // The next slice's loads go out now and land while the tensor cores work on this one. No branch: after the last
        // slice the step is 0, the loads re-read the current slice (valid addresses) and what they write into the other
        // stage is never read.
        uint st = it + 1u < nk ? 4u : 0u;
        for (uint s = 0u; s < NUA; s++) {
            ga[s] += st;
            ra[s] = args.a.v[ga[s]];
        }
        for (uint s = 0u; s < NUB; s++) {
            gb[s] += st;
            rb[s] = args.b.v[gb[s]];
        }
#ifdef REREADB
        for (uint i = 0u; i < 4u; i++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa0;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa1;
            coopMatLoad(fa0, sh_, sa + fao + 80u * i, SS, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(fa1, sh_, sa + fao + 80u * i + 2u, SS, gl_CooperativeMatrixLayoutRowMajor);
            for (uint j = 0u; j < 4u; j++) {
                coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> fb0;
                coopMatLoad(fb0, sh_, sa + fbo + 40u * j, SS, gl_CooperativeMatrixLayoutColumnMajor);
                acc[i][j] = coopMatMulAdd(fa0, fb0, acc[i][j]);
            }
            for (uint j = 0u; j < 4u; j++) {
                coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> fb1;
                coopMatLoad(fb1, sh_, sa + fbo + 40u * j + 2u, SS, gl_CooperativeMatrixLayoutColumnMajor);
                acc[i][j] = coopMatMulAdd(fa1, fb1, acc[i][j]);
            }
        }
#elif defined(HOLDB)
        // The 8 B fragments first (k 0..31 and 32..63 of the 4 column groups of 8), then one A row of 16 at a time.
        coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> fb0[4];
        coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> fb1[4];
        for (uint j = 0u; j < 4u; j++) {
            coopMatLoad(fb0[j], sh_, sa + fbo + 40u * j, SS, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(fb1[j], sh_, sa + fbo + 40u * j + 2u, SS, gl_CooperativeMatrixLayoutColumnMajor);
        }
        for (uint i = 0u; i < 4u; i++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa0;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa1;
            coopMatLoad(fa0, sh_, sa + fao + 80u * i, SS, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(fa1, sh_, sa + fao + 80u * i + 2u, SS, gl_CooperativeMatrixLayoutRowMajor);
            for (uint j = 0u; j < 4u; j++) {
                acc[i][j] = coopMatMulAdd(fa0, fb0[j], acc[i][j]);
            }
            for (uint j = 0u; j < 4u; j++) {
                acc[i][j] = coopMatMulAdd(fa1, fb1[j], acc[i][j]);
            }
        }
#else
        // Default: the K half outside. For k 0..31, then k 32..63: the 4 B fragments of the half (8 registers), then one
        // A fragment of 16 rows at a time (4 registers) and its 4 imma. The same ldsm as holding all 8 B fragments
        // (8 x2 + 8 x4 per slice) with 12 fragment registers instead of 24; each accumulator's two imma are 15 apart.
        // Integer sums do not depend on the order, so no order here changes a bit.
        for (uint h = 0u; h < 2u; h++) {
            coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> fb[4];
            for (uint j = 0u; j < 4u; j++) {
                coopMatLoad(fb[j], sh_, sa + fbo + 40u * j + 2u * h, SS, gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0u; i < 4u; i++) {
                coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa;
                coopMatLoad(fa, sh_, sa + fao + 80u * i + 2u * h, SS, gl_CooperativeMatrixLayoutRowMajor);
                for (uint j = 0u; j < 4u; j++) {
                    acc[i][j] = coopMatMulAdd(fa, fb[j], acc[i][j]);
                }
            }
        }
#endif
        // Writing the other stage is safe: everybody passed the barrier that ended the slice which last read it.
        uint nx = STAGE - sa;
        for (uint s = 0u; s < NUA; s++) {
            sh_[nx + oa[s]] = ra[s];
        }
        for (uint s = 0u; s < NUB; s++) {
            sh_[nx + ob[s]] = rb[s];
        }
        barrier();
        sa = nx;
    }

#ifdef PERSIST
    // C-169 §70: the next tile's first slice. Its loads go out now and land during this tile's ending (the addresses
    // the prologue would compute for that tile). Uniform branch: the whole block has the same tile.
    {
        uint ntile = tile + PP_GRID;
        more = ntile < args.tiles;
        if (more) {
            uint nrow0 = (ntile / args.tiles_x) * BM;
            uint ncol0 = (ntile % args.tiles_x) * BN;
            for (uint s = 0u; s < NUA; s++) {
                uint u = tid + s * THREADS;
                ga[s] = (nrow0 + u / 4u) * kq + u % 4u;
                ra[s] = args.a.v[ga[s]];
            }
            for (uint s = 0u; s < NUB; s++) {
                uint u = tid + s * THREADS;
                gb[s] = (ncol0 + u / 4u) * kq + u % 4u;
                rb[s] = args.b.v[gb[s]];
            }
        }
    }
#endif
    // Ending: after the last barrier nobody reads the stages. Warp w stores one accumulator (16x8 i32 = 32 uvec4, two per
    // row) into its own 32 uvec4; lane L copies uvec4 L out = row L / 2, columns 4 * (L % 2) .. +3, as one 16-byte store
    // (+ the 4 bias values, one 16-byte load). A subgroup barrier orders the store, the reads and the next store.
    uint lane = tid % 32u;
    uint so = w * 32u;
    bool bias = (args.flags & BIAS) != 0u;
    uint nq = args.n / 4u;
#ifdef PF
    // S7: the reads of piece (0, 0), issued before its store; inside the loop the reads of the next piece go out before
    // the current one is worked (same values: each index is the one the plain ending would use for that piece).
    uint pr = row0 + wr + lane / 2u;
    uint pq = (col0 + wc) / 4u + lane % 2u;
    float pfa = args.sa.v[pr];
    vec4 pfb = args.sb.v[pq];
#ifndef GELU
    vec4 pfc = vec4(0.0);
    if (bias) {
        pfc = args.bias.v[pq];
    }
#endif
#if defined(RES)
    vec4 pft = args.tail.v[pr * nq + pq];
#elif defined(GELU)
    vec4 pft = args.bias.v[pr * nq + pq];
#endif
#endif
#ifdef PMAX
    // C-169 §77: this lane's maxima of |the value it stores|: pm_r[i] over its 16 columns of row wr + 16 i + lane / 2,
    // pm_c[j][e] over its 4 rows of column wc + 8 j + 4 (lane % 2) + e.
    float pm_r[4];
    vec4 pm_c[4];
    for (uint i = 0u; i < 4u; i++) {
        pm_r[i] = 0.0;
        pm_c[i] = vec4(0.0);
    }
#endif
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = 0u; j < 4u; j++) {
#ifdef PF
            uint f1 = min(i * 4u + j + 1u, 15u);
            uint nr = row0 + wr + 16u * (f1 / 4u) + lane / 2u;
            uint nqq = (col0 + wc + 8u * (f1 % 4u)) / 4u + lane % 2u;
            float nfa = args.sa.v[nr];
            vec4 nfb = args.sb.v[nqq];
#ifndef GELU
            vec4 nfc = vec4(0.0);
            if (bias) {
                nfc = args.bias.v[nqq];
            }
#endif
#if defined(RES)
            vec4 nft = args.tail.v[nr * nq + nqq];
#elif defined(GELU)
            vec4 nft = args.bias.v[nr * nq + nqq];
#endif
#endif
            coopMatStore(acc[i][j], sh_, so, 2u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupBarrier();
            uint gr = row0 + wr + 16u * i + lane / 2u;
            uint gq = (col0 + wc + 8u * j) / 4u + lane % 2u;
            ivec4 v = ivec4(sh_[so + lane]);
#if defined(RESCALE) && defined(GELU)
            // S3b -DGELU: v = the scaled sum (no bias), then mm_tc_gelu.comp's store per component.
#ifdef PF
            precise vec4 y = (vec4(v) * pfa) * pfb;
            vec4 u = pft;
#else
            precise vec4 y = (vec4(v) * args.sa.v[gr]) * args.sb.v[gq];
            vec4 u = args.bias.v[gr * nq + gq];
#endif
            vec4 o;
            for (uint e = 0u; e < 4u; e++) {
                float cdf;
                float pdf;
                gelu_parts(u[e], cdf, pdf);
                o[e] = y[e] * fma(u[e], pdf, cdf);
            }
            args.c.v[gr * nq + gq] = o;
#ifdef PMAX
            {
                vec4 av = abs(o);
                pm_c[j] = max(pm_c[j], av);
                pm_r[i] = max(pm_r[i], max(max(av.x, av.y), max(av.z, av.w)));
            }
#endif
#elif defined(RESCALE)
#ifdef PF
            precise vec4 y = (vec4(v) * pfa) * pfb;
            if (bias) {
                y = y + pfc;
            }
#else
            precise vec4 y = (vec4(v) * args.sa.v[gr]) * args.sb.v[gq];
            if (bias) {
                y = y + args.bias.v[gq];
            }
#endif
#ifdef RES
            // S3b -DRES: vadd.comp's add on the value C would get.
#ifdef PF
            precise vec4 r = y + pft;
#else
            precise vec4 r = y + args.tail.v[gr * nq + gq];
#endif
            args.c.v[gr * nq + gq] = r;
#elif defined(NOSTORE)
            // §63 D2: one compare and one branch per component; a store only on the sentinel's exact bits.
            for (uint e = 0u; e < 4u; e++) {
                if (floatBitsToUint(y[e]) == args.sentinel) {
                    Out1(uint64_t(args.c)).v[(gr * nq + gq) * 4u + e] = y[e];
                }
            }
#else
            args.c.v[gr * nq + gq] = y;
#endif
#ifdef GELU_FWD
            // S3b -DGELU_FWD: gelu_tr.comp mode 0 on the value just written (u = y).
            vec4 act;
            for (uint e = 0u; e < 4u; e++) {
                float cdf;
                float pdf;
                gelu_parts(y[e], cdf, pdf);
                act[e] = y[e] * cdf;
            }
            Act4(uint64_t(args.tail)).v[gr * nq + gq] = act;
#ifdef PMAX
            {
                vec4 av = abs(act);
                pm_c[j] = max(pm_c[j], av);
                pm_r[i] = max(pm_r[i], max(max(av.x, av.y), max(av.z, av.w)));
            }
#endif
#endif
#else
            if (bias) {
                v += args.bias.v[gq];
            }
            args.c.v[gr * nq + gq] = v;
#endif
            subgroupBarrier();
#ifdef PF
            pfa = nfa;
            pfb = nfb;
#ifndef GELU
            pfc = nfc;
#endif
#if defined(RES) || defined(GELU)
            pft = nft;
#endif
#endif
        }
    }
#ifdef PMAX
    // C-169 §77: the partials. Rows: lanes L and L ^ 1 share a row (32 columns of this warp). Columns: the 16 lanes with
    // the same L % 2 share a column (the 64 rows of this warp).
    for (uint i = 0u; i < 4u; i++) {
        pm_r[i] = max(pm_r[i], subgroupShuffleXor(pm_r[i], 1u));
    }
    for (uint x = 2u; x < 32u; x *= 2u) {
        for (uint j = 0u; j < 4u; j++) {
            pm_c[j] = max(pm_c[j], subgroupShuffleXor(pm_c[j], x));
        }
    }
    uint pm_mt = args.n / 64u;
    // NAK 26.3.1 (session 373, on the listing): `wc` used after the ending made the allocator shuffle the accumulators
    // through r0..r3 around every imma of the K loop (299 moves instead of 12, as in §70); `tid & 32u` is the same
    // value (w % 2 = bit 5 of tid; wc = 32 (w % 2)) and keeps the K loop as today's. The nested `?:` became branches:
    // `mix` with a bvec is a plain select.
    // Column partials of row group (row0 + wr) / 64: lane L < 8 writes columns wc + 4 L .. + 3 (= 8 (L / 2) + 4 (L % 2)).
    if (lane < 8u) {
        uint pj = lane / 2u;
        vec4 cv = mix(mix(pm_c[0], pm_c[1], bvec4(pj == 1u)), mix(pm_c[2], pm_c[3], bvec4(pj == 3u)), bvec4(pj >= 2u));
        args.pm.v[(args.m * pm_mt + ((row0 + wr) / 64u) * args.n + col0 + (tid & 32u)) / 4u + lane] = cv;
    }
    // Row partials: the right column warp (wc = 32, tid & 32 != 0) hands its 64 rows to the left one through sh_[128 ..] (after the
    // 2 KiB of scratch; the stages are no longer read), one barrier, the left warp writes max of the two.
    uint pm_o = 128u + (wr / 64u) * 16u + lane / 2u;
    if ((tid & 32u) != 0u && lane % 2u == 0u) {
        sh_[pm_o] = floatBitsToUint(vec4(pm_r[0], pm_r[1], pm_r[2], pm_r[3]));
    }
    barrier();
    if ((tid & 32u) == 0u && lane % 2u == 0u) {
        vec4 o4 = uintBitsToFloat(sh_[pm_o]);
        PmOut1 pr1 = PmOut1(uint64_t(args.pm));
        for (uint i = 0u; i < 4u; i++) {
            uint r = row0 + wr + 16u * i + lane / 2u;
            pr1.v[r * pm_mt + col0 / 64u] = max(pm_r[i], o4[i]);
        }
    }
#endif
