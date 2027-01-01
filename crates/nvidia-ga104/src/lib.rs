//! NVIDIA GA104 backend.
//!
//! What is implemented and safe today:
//! - [`ids`]: PCI device id table (pci.ids, cross-checked with NVIDIA's README);
//! - [`boot`]: decoding of NV_PMC_BOOT_0 / NV_PMC_BOOT_42 (open-gpu-doc, MIT);
//! - [`regs`]: the register allow-list and a read-only BAR0 accessor — there
//!   is no write path to BAR0 in this crate;
//! - [`probe`]: level-0 identification (config space + two BAR0 reads);
//! - [`init`]: the GA10x bring-up sequence as an explicit plan whose
//!   unimplemented steps return `Blocked` with the exact blocker;
//! - [`fb_layout`]: where GSP-RM's regions go in VRAM (pure arithmetic, no access);
//! - [`vbios_diag`]: I3 diagnostic — the VBIOS chain structure listed line by
//!   line (offsets, signatures, PCIR/NPDE fields, breaks), read-only (C-30);
//! - [`fwsec`]: I3, second half — where FWSEC_PROD sits in the VBIOS (read-only,
//!   the ucode bytes are never read);
//! - [`fuse`]: the ucode fuse versions (read-only) that pick the FWSEC/Booter
//!   signature the boot ROM accepts;
//! - [`i6_check`]: what I6 (FWSEC-FRTS) needs, read without writing (fuse,
//!   VRAM size, WPR2 down, FRTS region) — plan docs/FEREASTRA_C-49.md;
//! - [`i6_log`]: reads the I6 journal back from the stick and checks the
//!   write order (C-51: our journal replaces the cancelled tinygrad run);
//! - [`firmware`]: inventory of the NVIDIA-signed firmware files the sequence
//!   needs; I4: the pinned 570.144 GSP set (size + SHA-256) read from the stick;
//! - [`gsp`]: I5–I8 data structures for GSP-RM 570.144 (WPR meta, LibOS
//!   arguments, message queues, RPC elements) — SIMULARE only, no board access;
//! - [`sha256`]: FIPS 180-4 digest for the I4 check;
//! - [`push`]: pushbuffer method headers and GPFIFO entries (clc56f.h, MIT) —
//!   encoding only, unverified on hardware;
//! - [`mmu`]: I9a — VRAM/GPU-VA allocation and the MMU v2 page tables, written
//!   through a `VramWrite` sink — SIMULARE only, no board access;
//! - [`vram_window`]: I9b — that sink on the board: VRAM through the BAR0
//!   window + the MMU TLB invalidate; four registers, journaled, behind
//!   `hw-write` on a real BAR — SIMULARE only;
//! - [`radix3`]: the page list GSP reads to find its image in RAM (pure data);
//! - [`read_tour`]: C-54 — the read-only tour for the automatic loop (facts
//!   `cheie = valoare`, 0 writes, refused if a write is journaled);
//! - [`board_compare`]: C-54 — facts from a board report vs the same tour on
//!   the `gpu-sim` model (pure text);
//! - [`chain`]: C-54 — the window steps in a chain (stop at the first failure,
//!   cleanup always, no writing step without permission, blocked steps never tried);
//! - [`chain_log`]: C-71 — the stick journal of a whole `gpu lant` window,
//!   checked step by step (pure text);
//! - [`launch_cost`]: C-69 — measurement 1 of the one-program target: the
//!   cost of one launch from GPU timestamps (encoding + reading, SIMULARE);
//! - [`kronos_diag`]: C-139 — where a token of Kronos goes wrong on the work
//!   channel: the three ways of sending it, every launch's output read back and
//!   judged, the rows for the stick journal and their reader (SIMULARE);
//! - [`backend`]: the I1 contract for GA104.
//!
//! Sources and licences: docs/GA104_INITIALIZATION.md, docs/PROVENANCE.md.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adam_ram;
pub mod argmax;
pub mod attn_back;
pub mod attn_back128;
pub mod attn_back_h16;
pub mod attn_back_kv_fa;
pub mod attn_back_tile;
pub mod attn_back_tile0;
pub mod attn_back_tile0_2;
pub mod attn_back_tile0_3;
pub mod attn_back_tile0_tc;
pub mod attn_back_tile0_tc_v4;
pub mod attn_back_tile0_tc_v5;
pub mod attn_back_tile0_tc_v6;
pub mod attn_back_tile_2;
pub mod attn_back_tile_3;
pub mod attn_back_tile_4;
pub mod attn_back_tile_tc;
pub mod attn_back_tile_tc16;
pub mod attn_back_tile_tc16_v4;
pub mod attn_back_tile_tc16_v4pf;
pub mod attn_dsum;
pub mod attn_fold;
pub mod attn_fwd;
pub mod attn_fwd128;
pub mod attn_fwd_fa;
pub mod attn_fwd_tc;
pub mod attn_fwd_tc_f1;
pub mod attn_fwd_tc_probe;
pub mod attn_fwd_tile;
pub mod attn_fwd_tile2;
pub mod attn_fwd_tile3;
pub mod attn_p;
pub mod attn_p_tile;
pub mod attn_tc_study;
pub mod attn_tile_probe;
pub mod backend;
pub mod batch_ram;
pub mod board_compare;
pub mod boot;
pub mod c197_lent;
pub mod c197_scurgere;
pub mod c197_verdict;
pub mod c198_ecran;
pub mod c198_lot;
pub mod c198_noapte;
pub mod c201_k1;
pub mod c201_taiat;
pub mod chain;
pub mod chain_log;
pub mod ckpt_guard;
pub mod colsum;
pub mod colsum_part;
pub mod colsum_probe;
pub mod colsum_tab;
pub mod dead_zones;
pub mod driver_split;
pub mod emb_back;
pub mod emb_back_k;
pub mod emb_fwd;
pub mod emb_fwd_k;
pub mod f16_copy;
pub mod f7_long;
pub mod f7_verdict;
pub mod fb_layout;
pub mod firmware;
pub mod flash_step;
pub mod flr_reset;
pub mod fuse;
pub mod fw_check;
pub mod fw_hdr;
pub mod fwsec;
pub mod gelu_tr;
pub mod gfw;
pub mod gnorm;
pub mod grad_accum;
pub mod grid_barrier;
pub mod gsp;
pub mod i6_check;
pub mod i6_log;
pub mod ids;
pub mod init;
pub mod k1_verdict;
pub mod kronos_batch;
pub mod kronos_diag;
pub mod kronos_diet2;
pub mod kronos_fast;
pub mod kronos_gen;
pub mod kronos_layer;
pub mod kronos_model;
pub mod kronos_perf;
pub mod kronos_speed;
pub mod kronos_token;
pub mod launch_cost;
pub mod layernorm256;
pub mod ln_back;
pub mod ln_back_res;
pub mod ln_back_res_cs;
pub mod ln_fwd;
pub mod mm_s8;
pub mod mm_s8_v9;
pub mod mm_tc;
pub mod mm_tc128;
pub mod mm_tc128_v4;
/// C-168 p.3 (session 301): three time-only programs (`mm_tc_v9n_nt` with loads from L1 only / no stores / no loads).
pub mod mm_tc_diag;
pub mod mm_tc_fast_gelu;
pub mod mm_tc_fast_gelu_fwd;
pub mod mm_tc_fast_pf;
pub mod mm_tc_fast_res;
pub mod mm_tc_gelu;
pub mod mm_tc_pf;
pub mod mm_tc_probe;
/// C-168 p.3 v10 F1 (session 313): `mm_tc_v9*_nt` with A and B read as f16 (half the bytes), same bits.
pub mod mm_tc_v10;
pub mod mm_tc_v4;
pub mod mm_tc_v5;
pub mod mm_tc_v6;
pub mod mm_tc_v7;
pub mod mm_tc_v8;
pub mod mm_tc_v8r;
pub mod mm_tc_v9;
pub mod mm_train;
pub mod mm_train_gelu;
pub mod mm_train_tile;
pub mod mm_train_tile_gelu;
pub mod mm_train_variants;
pub mod mma16;
pub mod mma16_probe;
pub mod mmu;
pub mod model_mare;
pub mod nefinit;
pub mod occupancy;
pub mod opt_step;
pub mod opt_step_h16;
pub mod opt_step_h16_v2;
pub mod packs;
pub mod pb1_verdict;
pub mod persistent_study;
pub mod probe;
pub mod program_lint;
pub mod push;
pub mod q8_fused;
pub mod q8_fused32;
pub mod q8_linear;
pub mod q8_matvec;
pub mod q8_matvec32;
pub mod q8_race;
pub mod q8_step;
pub mod q8_train;
pub mod qmd;
pub mod radix3;
pub mod ram_vram;
pub mod read_tour;
pub mod recovery;
pub mod regs;
pub mod sha256;
pub mod token_clock;
pub mod token_ln;
pub mod train_profile;
pub mod train_step;
pub mod transfer;
pub mod v10_head;
pub mod v10_opt;
pub mod v10_step;
pub mod v10_xent16;
pub mod v10_xent_ko16;
pub mod v10_xent_o16;
pub mod v10_xent_r;
pub mod v10_xent_r3;
pub mod variant_log;
pub mod vbios;
pub mod vbios_diag;
pub mod vram_window;
pub mod wave_model;
pub mod xent;
pub mod xent_h16;
pub mod xent_k;
pub mod xent_ko16;
pub mod xent_o16;
pub mod xent_r;
pub mod xent_r3;

pub use backend::Ga104Backend;
