//! C-210 nr. 22, point (1) of the centre's 18:40 note (`docs/C-210_M2_P_COMUN.md` §2), T504g, **SIMULARE**: the
//! state's host-RAM pages **above 4 GiB** (6 GiB, 64 GiB, 127 GiB — the workstation has 128 GB) go into our page
//! tables with their whole bus address (`mmu::alloc_sys_mapped`, `ADDRESS_SYS`) and a copy RAM → VRAM → RAM through
//! them lands on exactly those pages, read back by the simulator's own walker (`translate_any`). The board's real
//! DMA address width is NOT known from a source here; nothing in this file ran on the RTX 3070 Ti.

mod common;

use common::{Rig, gpu_runs as run, put_bytes, rig, span, sys_read, sys_write};
use gpu_sim::cmdproc::{Needs, copy_b128_on_cpu};
use gpu_sim::vram::SimVram;
use nvidia_ga104::gsp::golden::GoldenMemory;
use nvidia_ga104::gsp::work_queue::ChannelMemory;
use nvidia_ga104::mmu::{self, PageAttr};
use nvidia_ga104::push::PushBuf;
use nvidia_ga104::transfer::{self, COPY_B128, ROUND_TRIP_WORDS};

const SEED: u32 = 0x210;
const FIRST: u32 = 0x900;
const GIB: u64 = 1 << 30;

/// Scattered pages starting at `at` (every other page, backwards: the OS's frames need not be in order).
fn pages_at(at: u64, n: usize) -> Vec<u64> {
    (0..n as u64).rev().map(|i| at + 2 * i * 0x1000).collect()
}

fn round_trip(r: &mut Rig, src_pages: &[u64], dst_pages: &[u64]) -> Vec<u8> {
    let bytes = src_pages.len() as u64 * 0x1000;
    let src = r.mem.alloc_sys_mapped(src_pages).unwrap();
    let dst = r.mem.alloc_sys_mapped(dst_pages).unwrap();
    for (m, pages) in [(&src, src_pages), (&dst, dst_pages)] {
        for (i, &bus) in pages.iter().enumerate() {
            assert_eq!(
                r.mem.lookup_sys(m.va + i as u64 * 0x1000),
                Some(bus),
                "pagina {i}"
            );
        }
    }
    let mut data = vec![0u8; bytes as usize];
    transfer::fill_pattern(&mut data, SEED).unwrap();
    sys_write(&mut r.sys, &src, &data);
    sys_write(&mut r.sys, &dst, &vec![0xee; bytes as usize]);
    let vbuf = r.mem.alloc_mapped(bytes, 0x1000).unwrap();
    let mut m = || r.mem.alloc_mapped(0x1000, 0x1000).unwrap();
    let (prog, cb0, cb1, q0, q1, rec) = (m(), m(), m(), m(), m(), m());
    let w = r.mem.writer_mut();
    put_bytes(w, prog.pa, COPY_B128);
    put_bytes(
        w,
        cb0.pa,
        &transfer::copy_cbuf(src.va, vbuf.va, bytes).unwrap(),
    );
    put_bytes(
        w,
        cb1.pa,
        &transfer::copy_cbuf(vbuf.va, dst.va, bytes).unwrap(),
    );
    for (q, cb) in [(&q0, &cb0), (&q1, &cb1)] {
        put_bytes(
            w,
            q.pa,
            &transfer::copy_qmd(prog.va, cb.va, bytes)
                .unwrap()
                .to_bytes()
                .unwrap(),
        );
    }
    put_bytes(w, rec.pa, &[0; 48]);
    let mut words = [0u32; ROUND_TRIP_WORDS];
    let mut pb = PushBuf::new(&mut words);
    transfer::encode_round_trip(&mut pb, q0.va, q1.va, rec.va, FIRST).unwrap();
    r.wq.submit(r.mem.writer_mut(), &words).unwrap();
    let loads: Vec<(u64, u64)> = [&prog, &cb0, &cb1, &q0, &q1, &rec, &vbuf]
        .iter()
        .map(|m| span(m))
        .chain([(src.va, src.size), (dst.va, dst.size)])
        .collect();
    let stores = [span(&vbuf), (dst.va, dst.size), (rec.va, 48)];
    run(
        r,
        &[(COPY_B128, copy_b128_on_cpu, Needs::default())],
        &loads,
        &stores,
    )
    .unwrap();
    let recs: Vec<u8> = (0..12)
        .flat_map(|i| {
            r.mem
                .writer_mut()
                .read_u32(rec.pa + 4 * i)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    transfer::analyze_round_trip(&recs, bytes, FIRST).unwrap();
    sys_read(&r.sys, &dst, bytes)
}

/// M2-S4: the copy through pages at 6 GiB (source) and at 64 GiB + 127 GiB (destination) is bit for bit, and every
/// destination page holds its own part (the high bits of the address were not lost on the way).
#[test]
fn t504g_state_pages_above_4_gib() {
    let mut r = rig();
    r.sys = SimVram::new(128 * GIB);
    let src = pages_at(6 * GIB, 8);
    let mut dst = pages_at(64 * GIB, 4);
    dst.extend(pages_at(127 * GIB, 4));
    let back = round_trip(&mut r, &src, &dst);
    assert_eq!(transfer::first_mismatch(&back, SEED), None);
    for (i, &bus) in dst.iter().enumerate() {
        let w = r.sys.read_u64(bus).unwrap() as u32;
        assert_eq!(
            w,
            transfer::pattern_word(SEED, i as u64 * 1024),
            "pagina {i} la {bus:#x}"
        );
        // The same page with the high bits cut (as a 32-bit address would be) was never written.
        assert_eq!(
            r.sys.read_u64(bus & 0xffff_ffff).unwrap(),
            gpu_sim::vram::POISON,
            "{bus:#x} taiat"
        );
    }
    println!("M2-S4: copie RAM -> VRAM -> RAM prin pagini la 6, 64 si 127 GiB: la bit (SIMULARE)");
}

/// Our limit stays the PTE field's (2^52): an address above is refused before anything is written.
#[test]
fn t504h_pte_limit_unchanged() {
    let attr = PageAttr {
        volatile: true,
        read_only: false,
    };
    assert!(mmu::encode_pte_sys(127 * GIB, attr).is_ok());
    assert!(mmu::encode_pte_sys(mmu::SYS_ADDR_LIMIT - 0x1000, attr).is_ok());
    assert!(mmu::encode_pte_sys(mmu::SYS_ADDR_LIMIT, attr).is_err());
    let mut r = rig();
    assert!(
        r.mem
            .alloc_sys_mapped(&[6 * GIB, mmu::SYS_ADDR_LIMIT])
            .is_err()
    );
    assert_eq!(r.mem.lookup_sys(mmu::VA_BASE), None);
}
