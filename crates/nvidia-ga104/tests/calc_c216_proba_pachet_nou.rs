//! T559 (C-216, centre's note of 30 Dec 20:31 (3) + the OS list `LISTA-PROBA-200-PACHET-NOU.txt`, `40351365…`; rule
//! PN-0…PN-8 in `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §2, written before any board number for this probe).
//! CALCUL on the host only — nothing here runs on (or simulates) the RTX 3070 Ti.
//!
//! The probe's board row is the witness row I16 without `--mareste-16`: the new package already holds 16 layers, so the
//! OS takes the shape from the recipe (P6-605, gate L5) instead of growing 12 → 16 on the processor. Checked here: the
//! board sees the same shape either way, so the library gives the same memory gate, the same arena and the same
//! transit spacing as the MEASURED witness lines (cycle 1744, `7cfb89d`).

use gpu_compute::train::Arch;
use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare::{self as mm, Fit};
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const MIB: u64 = 1 << 20;

#[test]
fn t559_recipe16_is_the_grown_shape() {
    // T559-1: the grown shape (12 from the recipe, then `layers: 16`) = the recipe's 16 layers
    let grown = Arch {
        layers: 16,
        ..mm::arch(12)
    };
    let recipe = mm::arch(16);
    let n: usize = recipe.tensors().iter().map(|t| t.elements()).sum();
    let t1 = grown == recipe && n == 126_383_616;
    println!(
        "T559-1 forma marita == forma din reteta: {} ; {n} greutati (MASURAT 126383616)",
        grown == recipe
    );

    // T559-2: the gate (witness lines: budget arena 5985 MiB; - R-3 228 - R-8 504 = 5253; total 6182; INCAPE marja 1035 at 7474)
    let b = mm::budget(recipe, 6, 4, true).unwrap();
    let arena_mib = b.arena >> 20;
    let saved = (228 + 504) * MIB;
    let real = mm::Budget {
        arena: b.arena - saved,
        ..b
    };
    // The OS prints the total rounded down (`>> 20`); the margin rounds it up (`margin_mib`), hence 6182 and 1035.
    let total_mib = real.total() >> 20;
    let fit = mm::preflight(&real, 7474);
    let margin = real.margin_mib(7474);
    println!(
        "T559-2 budget arena {arena_mib} MiB (MASURAT 5985), dupa R-3 / R-8 {} MiB (5253), total {total_mib} MiB (6182), marja {margin} (1035), {fit:?}",
        real.arena >> 20
    );
    let t2 = arena_mib == 5985
        && real.arena >> 20 == 5253
        && total_mib == 6182
        && margin == 1035
        && matches!(fit, Fit::Fits { .. });

    // T559-3: the transit spacing of the shape at 6 x 512 (witness: 74240 B -> 77824 B)
    let x: Vec<u32> = (0..6u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let p = Plan::new_tiles3(recipe, 6, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
        .resident()
        .unwrap();
    let max = batch_ram::staging_len_max(&p).unwrap();
    let t3 = max == 74_240 && max.next_multiple_of(4096) == 77_824;
    println!(
        "T559-3 staging_len_max {max} B -> spatiul {} B (MASURAT 77824)",
        max.next_multiple_of(4096)
    );

    let all = [t1, t2, t3];
    println!(
        "T559: {} / 3 DA ({all:?})",
        all.iter().filter(|&&b| b).count()
    );
    assert!(
        t1 && t2 && t3,
        "T559: forma din reteta = forma marita pentru placa"
    );
}

/// T561 (centre's result of 31 Dec 09:54, `rezultate/2026-12-31-workstation-p200/REZULTAT.md`, first pass on `cc24ac5`):
/// the board did not run (the package was refused at `reteta.json`), but `verifica-pachet` read the start weights off
/// the stick: `start_f32.kgr` 16 x 768, 12 heads, context 512, vocabulary 16,384, 126,383,616 parameters (MEASURED by
/// the OS on the processor). Checked here: that is exactly the shape T559 computed the gate and transit for, so the
/// repeat with the fixed `reteta.json` meets the same PN-2 / PN-3 / PN-4 numbers. CALCUL only.
#[test]
fn t561_start_on_stick_is_the_gated_shape() {
    let a = mm::arch(16);
    let n: usize = a.tensors().iter().map(|t| t.elements()).sum();
    let fields =
        a.layers == 16 && a.n_emb == 768 && a.heads == 12 && a.ctx == 512 && a.vocab == 16_384;
    // f32 weights: 4 bytes each (e25 PREDICTIE-PN2 Q2-1 counts the start file as 505,534,464 B + header)
    let bytes = n as u64 * 4;
    println!(
        "T561 arch(16): {} straturi x E {}, {} capete, context {}, V {} ; {n} greutati (MASURAT 126383616) ; {bytes} o. f32",
        a.layers, a.n_emb, a.heads, a.ctx, a.vocab
    );
    assert!(
        fields && n == 126_383_616 && bytes == 505_534_464,
        "T561: startul de pe stick = forma portii T559"
    );
}
