//! The two messages GSP-RM sent on the board before refusing to initialise
//! (test `os-279`, 11 Nov 2026: 843 × `0x1020`, 2 × `0x100c`, then
//! `GSP_INIT_DONE` with `rpc_result = 0x59`), decoded field by field so the
//! journal can say what GSP-RM complained about. Decoding only; nothing here
//! touches the board.
//!
//! - `GSP_POST_NOCAT_RECORD` (0x1020): the payload is
//!   `rpc_gsp_post_nocat_record_v01_00 { NvU32 data; }` and the kernel driver
//!   reads `&data` as an `NV2080CtrlNocatJournalInsertRecord`
//!   (`kernel_gsp.c`, `_kgspRpcGspPostNocatRecord`): a diagnostic record RM on
//!   the GSP asks the CPU side to put in its journal (an assert, an RC error,
//!   a bugcheck…). Layout from `ctrl2080nvd.h`, natural alignment, `NvU64`
//!   fields 8-aligned (offsets checked with a C compiler, test below):
//!
//!   ```text
//!   +0    flags           u32
//!   +8    timestamp       u64
//!   +16   recType         u8      (0 UNKNOWN, 1 BUGCHECK, 2 ENGINE, 3 TDR, 4 RC, 5 ASSERT, 6 ANY)
//!   +20   bugcheck        u32
//!   +24   source[65]      C string
//!   +92   subsystem       u32
//!   +96   errorCode       u64
//!   +104  faultingEngine[65] C string
//!   +172  tdrReason       u32
//!   +176  diagBufferLen   u32
//!   +180  diagBuffer[1024]
//!   size 1208
//!   ```
//!
//!   What the fields mean depends on `recType` (RM `journal.c`, read as a
//!   specification): an **ASSERT** record has `source = "ASSERT"`,
//!   `errorCode` = the assert's code address relative to the start of the RM
//!   image (low 32 bits) with the source line number in the high 32 bits, and
//!   `diagBuffer` = `RM_NOCAT_ASSERT_DIAG_BUFFER { NvU32 callStack[10]; NvU32
//!   count; }` (44 bytes, addresses relative the same way) — numbers we can
//!   journal but not resolve (that would need GSP-RM's own symbols, which we
//!   do not open; RISKS.md). An **RC** record has `source = "RC Error"`;
//!   ENGINE/TDR/BUGCHECK records carry the caller's `source`, `subsystem`,
//!   `errorCode` (often an `NV_STATUS`). The rest of `diagBuffer` is
//!   RM-internal: only its length is journaled.
//! - `UCODE_LIBOS_PRINT` (0x100c): `rpc_ucode_libos_print_v1E_08
//!   { NvU32 ucodeEngDesc; NvU32 libosPrintBufSize; NvU8 libosPrintBuf[]; }`
//!   — a log buffer of another microcode (the PMU) forwarded by GSP-RM
//!   (`_kgspRpcUcodeLibosPrint`). Its content is in LibOS binary log format
//!   (decodable only with that microcode's own symbol tables, which we do not
//!   open — see RISKS.md); the engine descriptor and the size are journaled.
//!
//! Sources (MIT, open-gpu-kernel-modules@570.144): `ctrl2080nvd.h`,
//! `g_rpc-structures.h`, `kernel_gsp.c` — read, re-written (docs/PROVENANCE.md).

use gpu_core::diag::{Event, Journal};

use super::{get_u32, get_u64};

/// `NV2080_NOCAT_JOURNAL_MAX_STR_LEN`.
pub const STR_LEN: usize = 65;
/// `NV2080_NOCAT_JOURNAL_MAX_DIAG_BUFFER`.
pub const DIAG_BUFFER_LEN: usize = 1024;
/// `sizeof(NV2080CtrlNocatJournalInsertRecord)`.
pub const RECORD_SIZE: usize = 1208;

mod off {
    pub const FLAGS: usize = 0;
    pub const TIMESTAMP: usize = 8;
    pub const REC_TYPE: usize = 16;
    pub const BUGCHECK: usize = 20;
    pub const SOURCE: usize = 24;
    pub const SUBSYSTEM: usize = 92;
    pub const ERROR_CODE: usize = 96;
    pub const FAULTING_ENGINE: usize = 104;
    pub const TDR_REASON: usize = 172;
    pub const DIAG_BUFFER_LEN: usize = 176;
    pub const DIAG_BUFFER: usize = 180;
}

const _: () = assert!(off::DIAG_BUFFER + DIAG_BUFFER_LEN <= RECORD_SIZE);

/// `NV2080_NOCAT_JOURNAL_REC_TYPE_*` as a word for the journal.
pub fn rec_type_name(rec_type: u8) -> &'static str {
    match rec_type {
        0 => "UNKNOWN",
        1 => "BUGCHECK",
        2 => "ENGINE",
        3 => "TDR",
        4 => "RC",
        5 => "ASSERT",
        6 => "ANY",
        _ => "?",
    }
}

/// One `NV2080CtrlNocatJournalInsertRecord`, the fixed fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NocatRecord<'a> {
    pub flags: u32,
    pub timestamp: u64,
    pub rec_type: u8,
    pub bugcheck: u32,
    /// `source` up to its NUL (at most 64 bytes).
    pub source: &'a [u8],
    pub subsystem: u32,
    pub error_code: u64,
    /// `faultingEngine` up to its NUL.
    pub faulting_engine: &'a [u8],
    pub tdr_reason: u32,
    pub diag_buffer_len: u32,
    /// The first `diagBufferLen` bytes of `diagBuffer` (at most 1024).
    pub diag_buffer: &'a [u8],
}

/// `NV2080_NOCAT_JOURNAL_REC_TYPE_ASSERT`.
pub const REC_TYPE_ASSERT: u8 = 5;
/// `ASSERT_CALL_STACK_SIZE` (entries of `RM_NOCAT_ASSERT_DIAG_BUFFER.callStack`).
pub const ASSERT_CALL_STACK_SIZE: usize = 10;
/// `sizeof(RM_NOCAT_ASSERT_DIAG_BUFFER)`.
pub const ASSERT_DIAG_SIZE: usize = 4 * ASSERT_CALL_STACK_SIZE + 4;
/// Call-stack entries of an ASSERT record written to the journal.
pub const ASSERT_STACK_JOURNALED: usize = 5;

fn c_str(b: &[u8]) -> &[u8] {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    &b[..end]
}

impl<'a> NocatRecord<'a> {
    /// Decodes the record at the start of a `GSP_POST_NOCAT_RECORD` payload.
    /// `None` if the payload is shorter than the record (the board's were
    /// one 4 KiB element: 80 + 1208 bytes fit).
    pub fn decode(payload: &'a [u8]) -> Option<Self> {
        if payload.len() < RECORD_SIZE {
            return None;
        }
        Some(NocatRecord {
            flags: get_u32(payload, off::FLAGS),
            timestamp: get_u64(payload, off::TIMESTAMP),
            rec_type: payload[off::REC_TYPE],
            bugcheck: get_u32(payload, off::BUGCHECK),
            source: c_str(&payload[off::SOURCE..off::SOURCE + STR_LEN]),
            subsystem: get_u32(payload, off::SUBSYSTEM),
            error_code: get_u64(payload, off::ERROR_CODE),
            faulting_engine: c_str(&payload[off::FAULTING_ENGINE..off::FAULTING_ENGINE + STR_LEN]),
            tdr_reason: get_u32(payload, off::TDR_REASON),
            diag_buffer_len: get_u32(payload, off::DIAG_BUFFER_LEN),
            diag_buffer: &payload[off::DIAG_BUFFER
                ..off::DIAG_BUFFER
                    + (get_u32(payload, off::DIAG_BUFFER_LEN) as usize).min(DIAG_BUFFER_LEN)],
        })
    }

    pub fn is_assert(&self) -> bool {
        self.rec_type == REC_TYPE_ASSERT
    }

    /// An ASSERT record's call stack (addresses relative to the start of the
    /// RM image) and repeat count, when `diagBuffer` has that shape.
    pub fn assert_stack(&self) -> Option<([u32; ASSERT_CALL_STACK_SIZE], u32)> {
        if !self.is_assert() || self.diag_buffer.len() != ASSERT_DIAG_SIZE {
            return None;
        }
        let mut stack = [0u32; ASSERT_CALL_STACK_SIZE];
        for (i, s) in stack.iter_mut().enumerate() {
            *s = get_u32(self.diag_buffer, 4 * i);
        }
        Some((stack, get_u32(self.diag_buffer, 4 * ASSERT_CALL_STACK_SIZE)))
    }

    /// What makes two records "the same complaint": type, error code,
    /// subsystem (the journal prints each distinct one once, then counts).
    pub fn kind(&self) -> (u8, u64, u32) {
        (self.rec_type, self.error_code, self.subsystem)
    }

    /// Writes the record to the journal, one named row per field that says
    /// something (zero fields that carry no information are left out).
    pub fn journal(&self, j: &mut Journal, index: u32) {
        j.push(Event::Value {
            what: "NOCAT: inregistrarea nr.",
            value: index,
        });
        j.push(Event::Value {
            what: "NOCAT: recType (1 BUGCHECK, 2 ENGINE, 3 TDR, 4 RC, 5 ASSERT)",
            value: u32::from(self.rec_type),
        });
        j.push(Event::text(
            "NOCAT: recType",
            rec_type_name(self.rec_type).as_bytes(),
        ));
        if self.is_assert() {
            // journal.c `_rcdbNocatReportAssert`: address | line << 32
            j.push(Event::Value {
                what: "NOCAT ASSERT: adresa assert-ului (fata de inceputul GSP-RM)",
                value: self.error_code as u32,
            });
            j.push(Event::Value {
                what: "NOCAT ASSERT: linia din sursa RM",
                value: (self.error_code >> 32) as u32,
            });
        } else {
            j.push(Event::Value {
                what: "NOCAT: errorCode (32 de biti de jos; de obicei cod NV_STATUS)",
                value: self.error_code as u32,
            });
            if self.error_code >> 32 != 0 {
                j.push(Event::Value {
                    what: "NOCAT: errorCode (32 de biti de sus)",
                    value: (self.error_code >> 32) as u32,
                });
            }
            if let Some(name) = nvidia_rm570::status_name(self.error_code as u32) {
                j.push(Event::text(
                    "NOCAT: errorCode (nume NV_STATUS)",
                    name.as_bytes(),
                ));
            }
        }
        j.push(Event::text("NOCAT: source", self.source));
        j.push(Event::Value {
            what: "NOCAT: subsystem",
            value: self.subsystem,
        });
        if !self.faulting_engine.is_empty() {
            j.push(Event::text("NOCAT: faultingEngine", self.faulting_engine));
        }
        if self.bugcheck != 0 {
            j.push(Event::Value {
                what: "NOCAT: bugcheck",
                value: self.bugcheck,
            });
        }
        if self.tdr_reason != 0 {
            j.push(Event::Value {
                what: "NOCAT: tdrReason",
                value: self.tdr_reason,
            });
        }
        if self.flags != 0 {
            j.push(Event::Value {
                what: "NOCAT: flags",
                value: self.flags,
            });
        }
        match self.assert_stack() {
            Some((stack, count)) => {
                for (i, &a) in stack.iter().take(ASSERT_STACK_JOURNALED).enumerate() {
                    if a == 0 {
                        break;
                    }
                    j.push(Event::Value {
                        what: ASSERT_STACK_WHAT[i],
                        value: a,
                    });
                }
                if count > 1 {
                    j.push(Event::Value {
                        what: "NOCAT ASSERT: de cate ori (count)",
                        value: count,
                    });
                }
            }
            None => j.push(Event::Value {
                what: "NOCAT: diagBufferLen (continut RM intern, nejurnalizat)",
                value: self.diag_buffer_len,
            }),
        }
        j.push(Event::Value {
            what: "NOCAT: timestamp (32 de biti de jos)",
            value: self.timestamp as u32,
        });
    }
}

/// Row names for the journaled call-stack entries (`Event::Value` wants
/// `&'static str`).
const ASSERT_STACK_WHAT: [&str; ASSERT_STACK_JOURNALED] = [
    "NOCAT ASSERT: apel #0 (adresa fata de inceputul GSP-RM)",
    "NOCAT ASSERT: apel #1 (adresa fata de inceputul GSP-RM)",
    "NOCAT ASSERT: apel #2 (adresa fata de inceputul GSP-RM)",
    "NOCAT ASSERT: apel #3 (adresa fata de inceputul GSP-RM)",
    "NOCAT ASSERT: apel #4 (adresa fata de inceputul GSP-RM)",
];

/// `rpc_ucode_libos_print_v1E_08`, the two fixed fields and the buffer bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosPrint<'a> {
    pub ucode_eng_desc: u32,
    pub print_buf_size: u32,
    /// Bytes of `libosPrintBuf` actually present in the payload.
    pub present: u32,
    /// The first `min(present, print_buf_size)` bytes of `libosPrintBuf`,
    /// exactly as received (LibOS binary log format; not decoded).
    pub buf: &'a [u8],
}

/// How many bytes of `libosPrintBuf` are journaled (session 87, after
/// os-280: the two PMU prints were 16 and 24 bytes): 16 words of 4 bytes.
pub const LIBOS_PRINT_JOURNALED: usize = 64;

/// Row names for the journaled words (`Event::Value` wants `&'static str`).
const LIBOS_PRINT_WHAT: [&str; LIBOS_PRINT_JOURNALED / 4] = [
    "UCODE_LIBOS_PRINT: continut, octetii 0..3 (asa cum au venit, LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 4..7 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 8..11 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 12..15 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 16..19 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 20..23 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 24..27 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 28..31 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 32..35 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 36..39 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 40..43 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 44..47 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 48..51 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 52..55 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 56..59 (LE)",
    "UCODE_LIBOS_PRINT: continut, octetii 60..63 (LE)",
];

impl<'a> LibosPrint<'a> {
    pub fn decode(payload: &'a [u8]) -> Option<Self> {
        if payload.len() < 8 {
            return None;
        }
        let present = payload.len() - 8;
        let size = get_u32(payload, 4);
        let n = present.min(size as usize);
        Some(LibosPrint {
            ucode_eng_desc: get_u32(payload, 0),
            print_buf_size: size,
            present: present as u32,
            buf: &payload[8..8 + n],
        })
    }

    /// Journals the two fields and the buffer's first
    /// [`LIBOS_PRINT_JOURNALED`] bytes as little-endian words, **as received**
    /// (the board's log then holds the bytes; nothing is interpreted — that
    /// would need the microcode's own symbol tables, which we do not open).
    /// A tail shorter than 4 bytes is padded with zeros and its length noted.
    pub fn journal(&self, j: &mut Journal) {
        j.push(Event::Value {
            what: "UCODE_LIBOS_PRINT: ucodeEngDesc (descriptorul motorului, RM: ENG_PMU)",
            value: self.ucode_eng_desc,
        });
        j.push(Event::Value {
            what: "UCODE_LIBOS_PRINT: libosPrintBufSize (jurnal LibOS binar, nedecodat)",
            value: self.print_buf_size,
        });
        if self.present != self.print_buf_size {
            j.push(Event::Value {
                what: "UCODE_LIBOS_PRINT: octeti prezenti in mesaj",
                value: self.present,
            });
        }
        let shown = &self.buf[..self.buf.len().min(LIBOS_PRINT_JOURNALED)];
        for (i, chunk) in shown.chunks(4).enumerate() {
            let mut w = [0u8; 4];
            w[..chunk.len()].copy_from_slice(chunk);
            j.push(Event::Value {
                what: LIBOS_PRINT_WHAT[i],
                value: u32::from_le_bytes(w),
            });
        }
        if !shown.len().is_multiple_of(4) {
            j.push(Event::Value {
                what: "UCODE_LIBOS_PRINT: octeti valizi in ultimul cuvant",
                value: (shown.len() % 4) as u32,
            });
        }
        if self.buf.len() > LIBOS_PRINT_JOURNALED {
            j.push(Event::Value {
                what: "UCODE_LIBOS_PRINT: octeti nejurnalizati (peste 64)",
                value: (self.buf.len() - LIBOS_PRINT_JOURNALED) as u32,
            });
        }
    }
}

/// C-216 (proba-24, 29 Dec 2026): `RC_TRIGGERED` (0x1004), the event GSP-RM
/// posts when it resets a channel after an error (on the board at step 11 of
/// proba-24, right after `MMU_FAULT_QUEUED`, both rows). Layout of
/// `rpc_rc_triggered_v17_02` (`g_rpc-structures.h`, open-gpu-kernel-modules
/// 570.144, MIT; read, re-written), natural alignment, offsets printed by a C
/// compiler (test below):
///
/// ```text
/// +0  nv2080EngineType  +4 chid  +8 gfid  +12 exceptLevel  +16 exceptType
/// +20 scope  +24 partitionAttributionId (u16)  +28 mmuFaultAddrLo
/// +32 mmuFaultAddrHi  +36 mmuFaultType  +40 bCallbackNeeded (u8)
/// +44 rcJournalBufferSize  +48 rcJournalBuffer[]
/// ```
///
/// `exceptType` is the Xid (`nverror.h`: 31 = MMU fault seen by FIFO). Only
/// fields RM itself put in the message are read; nothing is sent or written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcTriggered {
    pub engine_type: u32,
    pub chid: u32,
    pub gfid: u32,
    pub except_level: u32,
    pub except_type: u32,
    pub scope: u32,
    pub partition: u16,
    /// `mmuFaultAddrHi << 32 | mmuFaultAddrLo`: the faulting VA (0 when the
    /// error was not an MMU fault).
    pub mmu_fault_va: u64,
    pub mmu_fault_type: u32,
    pub callback_needed: bool,
    pub journal_size: u32,
}

/// `sizeof(rpc_rc_triggered_v17_02)` without the trailing buffer.
pub const RC_TRIGGERED_SIZE: usize = 48;

mod rc_off {
    pub const ENGINE: usize = 0;
    pub const CHID: usize = 4;
    pub const GFID: usize = 8;
    pub const LEVEL: usize = 12;
    pub const TYPE: usize = 16;
    pub const SCOPE: usize = 20;
    pub const PARTITION: usize = 24;
    pub const FAULT_LO: usize = 28;
    pub const FAULT_HI: usize = 32;
    pub const FAULT_TYPE: usize = 36;
    pub const CALLBACK: usize = 40;
    pub const JOURNAL_SIZE: usize = 44;
}

/// The Xids of `nverror.h` (570.144) a compute channel can see, without the
/// `ROBUST_CHANNEL_` prefix (a journal text holds 32 bytes); `None` for the
/// others (the number is journaled anyway).
pub fn xid_name(x: u32) -> Option<&'static str> {
    Some(match x {
        13 => "GR_EXCEPTION",
        31 => "FIFO_ERROR_MMU_ERR_FLT",
        32 => "PBDMA_ERROR",
        43 => "RESETCHANNEL_VERIF_ERROR",
        44 => "GR_FAULT_DURING_CTXSW",
        45 => "PREEMPTIVE_REMOVAL",
        69 => "GR_CLASS_ERROR",
        _ => return None,
    })
}

impl RcTriggered {
    /// `None` if the payload is shorter than the fixed fields.
    pub fn decode(payload: &[u8]) -> Option<Self> {
        if payload.len() < RC_TRIGGERED_SIZE {
            return None;
        }
        let u = |o| get_u32(payload, o);
        Some(RcTriggered {
            engine_type: u(rc_off::ENGINE),
            chid: u(rc_off::CHID),
            gfid: u(rc_off::GFID),
            except_level: u(rc_off::LEVEL),
            except_type: u(rc_off::TYPE),
            scope: u(rc_off::SCOPE),
            partition: u16::from_le_bytes([
                payload[rc_off::PARTITION],
                payload[rc_off::PARTITION + 1],
            ]),
            mmu_fault_va: u64::from(u(rc_off::FAULT_LO)) | (u64::from(u(rc_off::FAULT_HI)) << 32),
            mmu_fault_type: u(rc_off::FAULT_TYPE),
            callback_needed: payload[rc_off::CALLBACK] != 0,
            journal_size: u(rc_off::JOURNAL_SIZE),
        })
    }

    /// The rows for the journal: the Xid (and its name), the engine, the
    /// channel, the level, and — when RM gave one — the faulting VA and the
    /// fault type, as received.
    pub fn journal(&self, j: &mut Journal) {
        j.push(Event::Value {
            what: "RC_TRIGGERED: exceptType (Xid, nverror.h)",
            value: self.except_type,
        });
        if let Some(n) = xid_name(self.except_type) {
            j.push(Event::text("RC_TRIGGERED: Xid", n.as_bytes()));
        }
        j.push(Event::Value {
            what: "RC_TRIGGERED: nv2080EngineType",
            value: self.engine_type,
        });
        j.push(Event::Value {
            what: "RC_TRIGGERED: chid (canalul resetat)",
            value: self.chid,
        });
        j.push(Event::Value {
            what: "RC_TRIGGERED: exceptLevel (0 info, 1 nefatal, 2 fatal)",
            value: self.except_level,
        });
        j.push(Event::Value {
            what: "RC_TRIGGERED: scope",
            value: self.scope,
        });
        if self.mmu_fault_va != 0 || self.mmu_fault_type != 0 {
            j.push(Event::Value {
                what: RC_FAULT_VA_HI,
                value: (self.mmu_fault_va >> 32) as u32,
            });
            j.push(Event::Value {
                what: RC_FAULT_VA_LO,
                value: self.mmu_fault_va as u32,
            });
            j.push(Event::Value {
                what: "RC_TRIGGERED: mmuFaultType (NV_PFAULT_FAULT_TYPE)",
                value: self.mmu_fault_type,
            });
        }
        if self.gfid != 0 || self.partition != 0 {
            j.push(Event::Value {
                what: "RC_TRIGGERED: gfid / partitionAttributionId (<< 16)",
                value: self.gfid | (u32::from(self.partition) << 16),
            });
        }
        j.push(Event::Value {
            what: "RC_TRIGGERED: rcJournalBufferSize (nejurnalizat)",
            value: self.journal_size,
        });
    }
}

/// The two rows that carry the faulting VA (the OS report and the verdicts
/// look them up by these labels).
pub const RC_FAULT_VA_HI: &str = "RC_TRIGGERED: adresa defectului MMU (VA, 32 de biti de sus)";
pub const RC_FAULT_VA_LO: &str = "RC_TRIGGERED: adresa defectului MMU (VA, 32 de biti de jos)";

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec::Vec;

    /// An `RC_TRIGGERED` payload laid out as the C struct (test helper).
    pub(crate) fn rc_triggered(xid: u32, chid: u32, va: u64, fault_type: u32) -> Vec<u8> {
        let mut p = alloc::vec![0u8; RC_TRIGGERED_SIZE + 8];
        super::super::put_u32(&mut p, rc_off::ENGINE, 1);
        super::super::put_u32(&mut p, rc_off::CHID, chid);
        super::super::put_u32(&mut p, rc_off::LEVEL, 2);
        super::super::put_u32(&mut p, rc_off::TYPE, xid);
        super::super::put_u32(&mut p, rc_off::FAULT_LO, va as u32);
        super::super::put_u32(&mut p, rc_off::FAULT_HI, (va >> 32) as u32);
        super::super::put_u32(&mut p, rc_off::FAULT_TYPE, fault_type);
        p[rc_off::CALLBACK] = 1;
        super::super::put_u32(&mut p, rc_off::JOURNAL_SIZE, 8);
        p
    }

    #[test]
    fn rc_triggered_offsets_are_the_c_layout_and_decode() {
        // offsetof() printed by gcc for rpc_rc_triggered_v17_02 (no pragma
        // pack in g_rpc-structures.h): 16 24 28 32 36 40 44, sizeof 48.
        assert_eq!(
            [
                rc_off::TYPE,
                rc_off::PARTITION,
                rc_off::FAULT_LO,
                rc_off::FAULT_HI,
                rc_off::FAULT_TYPE,
                rc_off::CALLBACK,
                rc_off::JOURNAL_SIZE,
                RC_TRIGGERED_SIZE
            ],
            [16, 24, 28, 32, 36, 40, 44, 48]
        );
        let p = rc_triggered(31, 0x13, 0x1010_0000_2000, 2);
        let r = RcTriggered::decode(&p).unwrap();
        assert_eq!(r.except_type, 31);
        assert_eq!(r.chid, 0x13);
        assert_eq!(r.mmu_fault_va, 0x1010_0000_2000);
        assert_eq!(r.mmu_fault_type, 2);
        assert!(r.callback_needed);
        assert_eq!(r.journal_size, 8);
        assert!(RcTriggered::decode(&p[..RC_TRIGGERED_SIZE - 1]).is_none());
        let mut j = Journal::new(64);
        r.journal(&mut j);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        let all = rows.join("\n");
        assert!(all.contains("\"FIFO_ERROR_MMU_ERR_FLT\""), "{all}");
        assert!(
            all.contains(RC_FAULT_VA_HI) && all.contains("0x00001010"),
            "{all}"
        );
        assert!(
            all.contains(RC_FAULT_VA_LO) && all.contains("0x00002000"),
            "{all}"
        );
        // A reset that is not an MMU fault: no address rows.
        let q = RcTriggered::decode(&rc_triggered(13, 1, 0, 0)).unwrap();
        let mut j = Journal::new(64);
        q.journal(&mut j);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(!rows.join("\n").contains(RC_FAULT_VA_LO));
        assert_eq!(xid_name(13), Some("GR_EXCEPTION"));
        assert_eq!(xid_name(12345), None);
    }

    /// Builds a record the way the C struct lays it out.
    pub(crate) fn record(rec_type: u8, error: u64, subsystem: u32, source: &[u8]) -> Vec<u8> {
        record_with_diag(rec_type, error, subsystem, source, &[0xaa; 40])
    }

    pub(crate) fn record_with_diag(
        rec_type: u8,
        error: u64,
        subsystem: u32,
        source: &[u8],
        diag: &[u8],
    ) -> Vec<u8> {
        let mut p = alloc::vec![0u8; RECORD_SIZE];
        super::super::put_u32(&mut p, off::FLAGS, 0);
        super::super::put_u64(&mut p, off::TIMESTAMP, 0x0000_0123_4567_89ab);
        p[off::REC_TYPE] = rec_type;
        p[off::SOURCE..off::SOURCE + source.len()].copy_from_slice(source);
        super::super::put_u32(&mut p, off::SUBSYSTEM, subsystem);
        super::super::put_u64(&mut p, off::ERROR_CODE, error);
        p[off::FAULTING_ENGINE..off::FAULTING_ENGINE + 3].copy_from_slice(b"GSP");
        super::super::put_u32(&mut p, off::DIAG_BUFFER_LEN, diag.len() as u32);
        p[off::DIAG_BUFFER..off::DIAG_BUFFER + diag.len()].copy_from_slice(diag);
        p
    }

    /// An ASSERT record as `_rcdbNocatReportAssert` builds it.
    pub(crate) fn assert_record(addr: u32, line: u32, stack: &[u32], count: u32) -> Vec<u8> {
        let mut diag = alloc::vec![0u8; ASSERT_DIAG_SIZE];
        for (i, &a) in stack.iter().enumerate() {
            super::super::put_u32(&mut diag, 4 * i, a);
        }
        super::super::put_u32(&mut diag, 4 * ASSERT_CALL_STACK_SIZE, count);
        record_with_diag(
            REC_TYPE_ASSERT,
            u64::from(addr) | (u64::from(line) << 32),
            0,
            b"ASSERT",
            &diag,
        )
    }

    #[test]
    fn offsets_are_the_c_layout() {
        // offsetof() printed by a C compiler for the struct in ctrl2080nvd.h
        // (natural alignment, NV_DECLARE_ALIGNED(…, 8) on the two u64s).
        assert_eq!(
            [
                off::FLAGS,
                off::TIMESTAMP,
                off::REC_TYPE,
                off::BUGCHECK,
                off::SOURCE,
                off::SUBSYSTEM,
                off::ERROR_CODE,
                off::FAULTING_ENGINE,
                off::TDR_REASON,
                off::DIAG_BUFFER_LEN,
                off::DIAG_BUFFER,
            ],
            [0, 8, 16, 20, 24, 92, 96, 104, 172, 176, 180]
        );
        assert_eq!(off::DIAG_BUFFER + DIAG_BUFFER_LEN, 1204);
        assert_eq!(RECORD_SIZE, 1208); // 1204 rounded up to the 8-byte alignment
        // The whole record fits one queue element with the headers.
        const { assert!(80 + RECORD_SIZE <= 0x1000) };
    }

    #[test]
    fn a_record_is_decoded_and_journaled() {
        // an ENGINE record with an NV_STATUS error code
        let p = record(2, 0x59, 7, b"GSP-RM");
        let r = NocatRecord::decode(&p).unwrap();
        assert_eq!(r.rec_type, 2);
        assert_eq!(r.error_code, 0x59);
        assert_eq!(r.subsystem, 7);
        assert_eq!(r.source, b"GSP-RM");
        assert_eq!(r.faulting_engine, b"GSP");
        assert_eq!(r.diag_buffer_len, 40);
        assert_eq!(r.diag_buffer, &[0xaa; 40]);
        assert_eq!(r.kind(), (2, 0x59, 7));
        assert!(!r.is_assert());
        assert!(r.assert_stack().is_none());
        assert!(NocatRecord::decode(&p[..RECORD_SIZE - 1]).is_none());
        let mut j = Journal::new(64);
        r.journal(&mut j, 3);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert_eq!(
            rows,
            [
                "valoare NOCAT: inregistrarea nr. = 0x00000003",
                "valoare NOCAT: recType (1 BUGCHECK, 2 ENGINE, 3 TDR, 4 RC, 5 ASSERT) = 0x00000002",
                "text NOCAT: recType = \"ENGINE\"",
                "valoare NOCAT: errorCode (32 de biti de jos; de obicei cod NV_STATUS) = 0x00000059",
                "text NOCAT: errorCode (nume NV_STATUS) = \"NV_ERR_OPERATING_SYSTEM\"",
                "text NOCAT: source = \"GSP-RM\"",
                "valoare NOCAT: subsystem = 0x00000007",
                "text NOCAT: faultingEngine = \"GSP\"",
                "valoare NOCAT: diagBufferLen (continut RM intern, nejurnalizat) = 0x00000028",
                "valoare NOCAT: timestamp (32 de biti de jos) = 0x456789ab",
            ]
        );
        // an error code the header does not list: no name row, the number stays
        let p = record(2, 0xffff_0001_dead_0000, 0, b"");
        let r = NocatRecord::decode(&p).unwrap();
        let mut j = Journal::new(64);
        r.journal(&mut j, 0);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(rows.contains(&String::from(
            "valoare NOCAT: errorCode (32 de biti de jos; de obicei cod NV_STATUS) = 0xdead0000"
        )));
        assert!(rows.contains(&String::from(
            "valoare NOCAT: errorCode (32 de biti de sus) = 0xffff0001"
        )));
        assert!(!rows.iter().any(|r| r.contains("nume NV_STATUS")));
        assert!(rows.contains(&String::from("text NOCAT: source = \"\"")));
    }

    #[test]
    fn an_assert_record_shows_address_line_and_call_stack() {
        let p = assert_record(
            0x0012_3456,
            1234,
            &[0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000],
            3,
        );
        let r = NocatRecord::decode(&p).unwrap();
        assert!(r.is_assert());
        assert_eq!(r.source, b"ASSERT");
        let (stack, count) = r.assert_stack().unwrap();
        assert_eq!(
            &stack[..6],
            &[0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000]
        );
        assert_eq!(count, 3);
        let mut j = Journal::new(64);
        r.journal(&mut j, 1);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert_eq!(
            rows,
            [
                "valoare NOCAT: inregistrarea nr. = 0x00000001",
                "valoare NOCAT: recType (1 BUGCHECK, 2 ENGINE, 3 TDR, 4 RC, 5 ASSERT) = 0x00000005",
                "text NOCAT: recType = \"ASSERT\"",
                "valoare NOCAT ASSERT: adresa assert-ului (fata de inceputul GSP-RM) = 0x00123456",
                "valoare NOCAT ASSERT: linia din sursa RM = 0x000004d2",
                "text NOCAT: source = \"ASSERT\"",
                "valoare NOCAT: subsystem = 0x00000000",
                "text NOCAT: faultingEngine = \"GSP\"",
                "valoare NOCAT ASSERT: apel #0 (adresa fata de inceputul GSP-RM) = 0x00001000",
                "valoare NOCAT ASSERT: apel #1 (adresa fata de inceputul GSP-RM) = 0x00002000",
                "valoare NOCAT ASSERT: apel #2 (adresa fata de inceputul GSP-RM) = 0x00003000",
                "valoare NOCAT ASSERT: apel #3 (adresa fata de inceputul GSP-RM) = 0x00004000",
                "valoare NOCAT ASSERT: apel #4 (adresa fata de inceputul GSP-RM) = 0x00005000",
                "valoare NOCAT ASSERT: de cate ori (count) = 0x00000003",
                "valoare NOCAT: timestamp (32 de biti de jos) = 0x456789ab",
            ]
        );
        // no NV_STATUS name for an address, even if the number matches one
        let p = assert_record(0x59, 1, &[0x10], 1);
        let r = NocatRecord::decode(&p).unwrap();
        let mut j = Journal::new(64);
        r.journal(&mut j, 2);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(!rows.iter().any(|r| r.contains("nume NV_STATUS")));
        assert_eq!(rows.iter().filter(|r| r.contains("apel #")).count(), 1);
        assert!(!rows.iter().any(|r| r.contains("de cate ori")));
        // an ASSERT whose diag buffer has another size: the length row instead
        let p = record_with_diag(REC_TYPE_ASSERT, 5, 0, b"ASSERT", &[1; 20]);
        let r = NocatRecord::decode(&p).unwrap();
        assert!(r.assert_stack().is_none());
        let mut j = Journal::new(64);
        r.journal(&mut j, 2);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(rows.contains(&String::from(
            "valoare NOCAT: diagBufferLen (continut RM intern, nejurnalizat) = 0x00000014"
        )));
    }

    #[test]
    fn libos_print_fields_and_content_words() {
        let mut p = alloc::vec![0u8; 8 + 100];
        super::super::put_u32(&mut p, 0, 0x0000_1234);
        super::super::put_u32(&mut p, 4, 100);
        for (i, b) in p[8..].iter_mut().enumerate() {
            *b = i as u8;
        }
        let l = LibosPrint::decode(&p).unwrap();
        assert_eq!(
            (l.ucode_eng_desc, l.print_buf_size, l.present, l.buf.len()),
            (0x1234, 100, 100, 100)
        );
        let mut j = Journal::new(64);
        l.journal(&mut j);
        // 2 fields + 16 words + "36 bytes not journaled".
        assert_eq!(j.len(), 2 + 16 + 1);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(rows.contains(&String::from(
            "valoare UCODE_LIBOS_PRINT: continut, octetii 0..3 (asa cum au venit, LE) = 0x03020100"
        )));
        assert!(rows.contains(&String::from(
            "valoare UCODE_LIBOS_PRINT: continut, octetii 60..63 (LE) = 0x3f3e3d3c"
        )));
        assert!(rows.contains(&String::from(
            "valoare UCODE_LIBOS_PRINT: octeti nejurnalizati (peste 64) = 0x00000024"
        )));
        assert!(LibosPrint::decode(&p[..7]).is_none());
        // Truncated message: only the present bytes, and the fact is noted.
        let l = LibosPrint::decode(&p[..8 + 42]).unwrap();
        assert_eq!((l.present, l.buf.len()), (42, 42));
        let mut j = Journal::new(64);
        l.journal(&mut j);
        // 2 fields + "present" + 11 words (10 full + 1 partial) + "2 valid bytes in the last".
        assert_eq!(j.len(), 3 + 11 + 1);
        let rows: Vec<String> = j.events().map(|e| alloc::format!("{e}")).collect();
        assert!(rows.contains(&String::from(
            "valoare UCODE_LIBOS_PRINT: continut, octetii 40..43 (LE) = 0x00002928"
        )));
        assert!(rows.contains(&String::from(
            "valoare UCODE_LIBOS_PRINT: octeti valizi in ultimul cuvant = 0x00000002"
        )));
        // The os-280 shape: 16 and 24 bytes -> 4 and 6 words, nothing else.
        let mut p = alloc::vec![0x5au8; 8 + 24];
        super::super::put_u32(&mut p, 0, 0xf3d7_2200);
        super::super::put_u32(&mut p, 4, 24);
        let mut j = Journal::new(64);
        LibosPrint::decode(&p).unwrap().journal(&mut j);
        assert_eq!(j.len(), 2 + 6);
    }
}
