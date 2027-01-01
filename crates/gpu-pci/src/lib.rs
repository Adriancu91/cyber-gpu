//! PCI/PCIe discovery for compute devices.
//!
//! Source: PCI Local Bus Specification 3.0 (header type 0, BAR encoding,
//! capability list) and PCI Express Base Specification (PCIe capability,
//! extended capabilities, Resizable BAR). Original code, no foreign code.
//!
//! Two levels of access:
//! - **read-only** ([`header`], [`bar::decode_bars`], [`caps`], [`report`]):
//!   safe on any device, including the primary display GPU; [`link`]
//!   diagnoses a slow link from the board's and the port's link registers and
//!   [`payload`] reads the packet sizes (C-221 P-1);
//! - **BAR sizing** ([`bar::size_bars`]): writes to configuration space with
//!   memory decode disabled. It requires an explicit [`bar::SizingPermit`]
//!   and restores and verifies every register it touches;
//! - **one Command bit** ([`bus_master`] for DMA, [`mem_space`] for the
//!   C-116 minimal wake-up of a GPU the firmware left with memory decode
//!   off): one write each, read back, behind an explicit permit.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bar;
pub mod bus_master;
pub mod caps;
pub mod flr;
pub mod header;
pub mod link;
pub mod mem_space;
pub mod payload;
pub mod report;

pub use bar::{Bar, BarKind, SizingPermit};
pub use report::DeviceReport;
