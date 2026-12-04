// mm_s8_v9.comp -DPERSIST (C-169 §70-§71): between two rounds. Not a program by itself.
// Stage 1 is free: the tile's last K barrier ended every read of the stages and the ending only used stage 0's first
// 2 KiB. The barrier after these stores also ends every warp's ending, so the next K loop may write stage 0.
    if (!more) {
        return;
    }
    for (uint s = 0u; s < NUA; s++) {
        sh_[STAGE + oa[s]] = ra[s];
    }
    for (uint s = 0u; s < NUB; s++) {
        sh_[STAGE + ob[s]] = rb[s];
    }
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = coopmat<int, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(0);
        }
    }
    tile += PP_GRID;
    row0 = (tile / args.tiles_x) * BM;
    col0 = (tile % args.tiles_x) * BN;
    sa = STAGE;
    barrier();
