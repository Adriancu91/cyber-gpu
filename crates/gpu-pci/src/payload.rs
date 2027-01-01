//! PCIe packet sizes (read-only): the largest data payload a function supports
//! and the one it is set to, its largest read request, and what a larger
//! payload would give on the link (C-221, study `idei/2027-01-01-adrian-drumul-ram-placa`
//! §4.4, probe P-1 "in the board tour, read only").
//!
//! Source: PCI Express Base Specification — Device Capabilities
//! (Max_Payload_Size Supported, bits 2:0), Device Control (Max_Payload_Size,
//! bits 7:5; Max_Read_Request_Size, bits 14:12), Link Control (Read
//! Completion Boundary, bit 3). Sizes are 128 << code. Original code, no
//! foreign code.
//!
//! Nothing here writes to configuration space. Changing a payload size is a
//! write at both ends of the link and goes through the usual probe procedure.

use gpu_core::hal::ConfigSpace;

use crate::caps::{self, CAP_PCIE};
use crate::link;

/// Offsets inside the PCIe capability.
const DEVCAP: u16 = 0x04;
const DEVCTL: u16 = 0x08;
const LNKCTL: u16 = 0x10;

/// Bytes a TLP carries besides its data, used for the ceilings below:
/// header 12–16 B + sequence number 2 B + LCRC 4 B + framing. 20 B is the
/// value that gives the study's 13.63 / 14.61 GB/s at gen3 x16; DLLPs
/// (acks, flow control) are not counted, so real copies sit a little lower.
pub const TLP_OVERHEAD_BYTES: u32 = 20;

/// The packet sizes of one function, as read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieSizes {
    /// Largest payload the function supports (bytes).
    pub mps_supported: u32,
    /// Payload it is set to now (bytes).
    pub mps_set: u32,
    /// Largest read request it may send (bytes).
    pub read_request: u32,
    /// Read Completion Boundary, 64 or 128 bytes.
    pub rcb: u32,
}

fn size(code: u32) -> u32 {
    // Codes 6 and 7 are reserved; clamp so a bad value never shifts past 4096.
    128u32 << code.min(5)
}

/// Read the sizes from the PCIe capability; `None` without one. Reads only.
pub fn pcie_sizes<C: ConfigSpace + ?Sized>(cfg: &mut C) -> Option<PcieSizes> {
    let p = caps::find(cfg, CAP_PCIE)?;
    let devcap = cfg.read32(p + DEVCAP);
    let devctl = cfg.read16(p + DEVCTL) as u32;
    let lnkctl = cfg.read16(p + LNKCTL) as u32;
    Some(PcieSizes {
        mps_supported: size(devcap & 0x7),
        mps_set: size((devctl >> 5) & 0x7),
        read_request: size((devctl >> 12) & 0x7),
        rcb: if lnkctl & 0x8 != 0 { 128 } else { 64 },
    })
}

/// Data ceiling per direction (GB/s) for a payload size: the raw link ceiling
/// × payload ÷ (payload + [`TLP_OVERHEAD_BYTES`]). `None` for an unknown
/// speed code or a zero payload.
pub fn payload_ceiling_gbps(speed: u8, width: u8, payload: u32) -> Option<f64> {
    if payload == 0 {
        return None;
    }
    let raw = link::link_bandwidth_gbps(speed, width)?;
    Some(raw * payload as f64 / (payload + TLP_OVERHEAD_BYTES) as f64)
}

/// What the payload reading says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadVerdict {
    /// The board is set to the largest payload both ends support.
    AtBest,
    /// Both ends support more than the board is set to: a larger payload is
    /// possible, as a write at both ends, with a "da" (never done here).
    LargerPossible,
    /// The port above (or the board) supports only what is set: closed.
    Closed,
    /// Port not read: only the board side is known.
    NoPort,
}

/// The verdict plus the numbers it was made from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PayloadDiagnosis {
    pub verdict: PayloadVerdict,
    /// Largest payload both ends support (board alone without a port).
    pub best_common: u32,
    /// Ceilings (GB/s per direction) at the set and at the best common payload.
    pub now_gbps: Option<f64>,
    pub best_gbps: Option<f64>,
}

/// Decide from the board's sizes and, if read, the port's; `speed` / `width`
/// are the link's current ones (for the ceilings).
pub fn diagnose(
    board: &PcieSizes,
    port: Option<&PcieSizes>,
    speed: u8,
    width: u8,
) -> PayloadDiagnosis {
    let (best_common, verdict) = match port {
        None => (board.mps_supported, PayloadVerdict::NoPort),
        Some(p) => {
            let best = board.mps_supported.min(p.mps_supported);
            let v = if board.mps_set >= best {
                if best > 128 {
                    PayloadVerdict::AtBest
                } else {
                    PayloadVerdict::Closed
                }
            } else {
                PayloadVerdict::LargerPossible
            };
            (best, v)
        }
    };
    PayloadDiagnosis {
        verdict,
        best_common,
        now_gbps: payload_ceiling_gbps(speed, width, board.mps_set),
        best_gbps: payload_ceiling_gbps(speed, width, best_common),
    }
}

impl PayloadVerdict {
    /// Short Romanian text for the tour line `pci.pachet.cauza`.
    pub fn text(self) -> &'static str {
        match self {
            PayloadVerdict::AtBest => "pachetul e la maximul comun al placii si al portului",
            PayloadVerdict::LargerPossible => {
                "ambele capete stiu un pachet mai mare decat cel setat: se poate mari (scriere la ambele capete, doar cu da)"
            }
            PayloadVerdict::Closed => "un capat stie doar pachetul setat: nimic de castigat aici",
            PayloadVerdict::NoPort => "portul de deasupra necitit: nu se poate spune",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Minimal configuration space (SIM) with only a PCIe capability at 0x40.
    struct Cfg {
        regs: Vec<u32>,
        writes: usize,
    }

    impl Cfg {
        fn new(mps_sup: u32, mps_set: u32, mrrs: u32, rcb128: bool) -> Self {
            let mut regs = vec![0u32; 64];
            regs[0] = 0x2482_10de;
            regs[1] = 0x0010_0000; // status: capability list
            regs[0x34 / 4] = 0x40;
            regs[0x40 / 4] = 0x0002_0010; // PCIe cap, version 2, endpoint
            regs[0x44 / 4] = mps_sup;
            regs[0x48 / 4] = mps_set << 5 | mrrs << 12 | 0x0010; // + relaxed ordering bit
            regs[0x50 / 4] = if rcb128 { 0x8 } else { 0 };
            Cfg { regs, writes: 0 }
        }
    }

    impl ConfigSpace for Cfg {
        fn read32(&mut self, offset: u16) -> u32 {
            self.regs.get(offset as usize / 4).copied().unwrap_or(0)
        }
        fn write32(&mut self, _offset: u16, _value: u32) {
            self.writes += 1;
        }
    }

    #[test]
    fn reads_sizes_without_writes() {
        let mut c = Cfg::new(1, 0, 2, true);
        let s = pcie_sizes(&mut c).unwrap();
        assert_eq!(
            s,
            PcieSizes {
                mps_supported: 256,
                mps_set: 128,
                read_request: 512,
                rcb: 128
            }
        );
        assert_eq!(c.writes, 0);
        let mut d = Cfg::new(7, 5, 6, false);
        let s = pcie_sizes(&mut d).unwrap();
        assert_eq!(
            (s.mps_supported, s.mps_set, s.read_request, s.rcb),
            (4096, 4096, 4096, 64)
        );
    }

    #[test]
    fn no_pcie_capability_is_none() {
        let mut c = Cfg::new(1, 0, 2, false);
        c.regs[1] = 0; // no capability list
        assert_eq!(pcie_sizes(&mut c), None);
    }

    #[test]
    fn ceilings_match_the_study() {
        // Study §2: gen3 x16, 13.63 GB/s at 128 B, 14.61 at 256 (CITIT + CALCUL).
        let a = payload_ceiling_gbps(3, 16, 128).unwrap();
        let b = payload_ceiling_gbps(3, 16, 256).unwrap();
        assert!((a - 13.63).abs() < 0.01, "{a}");
        assert!((b - 14.61).abs() < 0.01, "{b}");
        // MĂSURAT down (VRAM -> RAM) 13.529 GB/s = 99.3 % of the 128 B ceiling.
        assert!((13.529 / a - 0.993).abs() < 0.001);
        assert!((b / a - 1.072).abs() < 0.001);
        assert_eq!(payload_ceiling_gbps(3, 16, 0), None);
        assert_eq!(payload_ceiling_gbps(9, 16, 128), None);
    }

    fn sizes(sup: u32, set: u32) -> PcieSizes {
        PcieSizes {
            mps_supported: sup,
            mps_set: set,
            read_request: 512,
            rcb: 64,
        }
    }

    #[test]
    fn verdicts() {
        let d = diagnose(&sizes(256, 128), Some(&sizes(256, 128)), 3, 16);
        assert_eq!(d.verdict, PayloadVerdict::LargerPossible);
        assert_eq!(d.best_common, 256);
        assert!(d.best_gbps.unwrap() > d.now_gbps.unwrap());

        let d = diagnose(&sizes(256, 128), Some(&sizes(128, 128)), 3, 16);
        assert_eq!(d.verdict, PayloadVerdict::Closed);
        assert_eq!(d.best_common, 128);
        assert_eq!(d.best_gbps, d.now_gbps);

        let d = diagnose(&sizes(256, 256), Some(&sizes(512, 256)), 3, 16);
        assert_eq!(d.verdict, PayloadVerdict::AtBest);

        let d = diagnose(&sizes(256, 128), None, 3, 16);
        assert_eq!(d.verdict, PayloadVerdict::NoPort);
        assert_eq!(d.best_common, 256);
        for v in [
            PayloadVerdict::AtBest,
            PayloadVerdict::LargerPossible,
            PayloadVerdict::Closed,
            PayloadVerdict::NoPort,
        ] {
            assert!(v.text().is_ascii() && !v.text().is_empty());
        }
    }
}
