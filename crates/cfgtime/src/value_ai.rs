//! Binary value-range and stack-frame abstract interpretation.
//!
//! Computes sound per-block register and stack-slot abstract states
//! ([`StridedInterval`] for absolute values/masks and [`SignedStridedInterval`]
//! for frame-relative stack offsets) across `riscv32`, `riscv64`, `aarch64`, and
//! `x86-64` machine code. The converged states power two downstream analyses:
//!
//! 1. **Stack & Register Memory Resolution**: resolves stack-frame and computed
//!    register addresses before `dcache` and `data_memory` so local stack traffic
//!    is no longer flagged as `unresolved`.
//! 2. **Dead-Branch Pruning**: proves impossible conditional branch outcomes
//!    (such as out-of-bounds panic guards after bitmasks or range checks) and
//!    emits `max_count = 0` flow facts for IPET.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use capstone::RegId;
use capstone::arch::{arm64, riscv, x86};
use cfgtime_schema::{Addr, BlockId, FunctionId};
use petgraph::Direction;
use petgraph::stable_graph::NodeIndex;
use petgraph::visit::EdgeRef;

use crate::arch::{
    DecodedInsn, MemoryWriteSource, ValueEffect, ValueSource, argument_register, normalize_register,
};
use crate::board_profile::BoardProfile;
use crate::cfg::{CfgEdgeKind, CfgFunction, CfgMemoryResolution, CfgTerminator, ProgramCfg};
use crate::flow_facts::BranchOutcome;
use crate::loader::{ArchKind, Image};

const MAX_PRE_WIDEN_VISITS: u32 = 4;
const MAX_VISITS_PER_BLOCK: u32 = 24;
const NARROWING_ROUNDS: usize = 2;
const MAX_AI_STACK_SLOTS: usize = 128;

/// Unsigned strided interval modulo `2^w`: `v in [min, max]` with
/// `(v - min) % stride == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StridedInterval {
    /// Unreachable value.
    Bottom,
    /// Singleton constant.
    Const(u64),
    /// Bounded arithmetic progression `[min, max]` with step `stride >= 1`.
    Strided {
        /// Inclusive lower bound.
        min: u64,
        /// Inclusive upper bound.
        max: u64,
        /// Positive step size (`(max - min) % stride == 0`).
        stride: u64,
    },
    /// Any machine word.
    Top,
}

impl StridedInterval {
    fn from_bounds(min: u64, max: u64, stride: u64) -> Self {
        if min > max {
            return Self::Bottom;
        }
        if min == max {
            return Self::Const(min);
        }
        let s = stride.max(1);
        let aligned_max = min + ((max - min) / s) * s;
        if aligned_max == min {
            Self::Const(min)
        } else {
            Self::Strided {
                min,
                max: aligned_max,
                stride: s,
            }
        }
    }

    fn bounds(self) -> Option<(u64, u64, u64)> {
        match self {
            Self::Bottom | Self::Top => None,
            Self::Const(v) => Some((v, v, 0)),
            Self::Strided { min, max, stride } => Some((min, max, stride)),
        }
    }

    /// Sound lattice join.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            (a, b) => {
                let (Some((a_min, a_max, a_stride)), Some((b_min, b_max, b_stride))) =
                    (a.bounds(), b.bounds())
                else {
                    return Self::Top;
                };
                let lo = a_min.min(b_min);
                let hi = a_max.max(b_max);
                let stride = gcd_u64(gcd_u64(a_stride, b_stride), a_min.abs_diff(b_min)).max(1);
                Self::Strided {
                    min: lo,
                    max: hi,
                    stride,
                }
            }
        }
    }

    /// Bounded widening operator guaranteeing termination on loops.
    #[must_use]
    pub fn widen(self, next: Self) -> Self {
        self.widen_with_thresholds(next, &[])
    }

    /// Threshold-guided widening: snaps expanding upper/lower bounds to the
    /// nearest threshold in `thresholds` (sorted ascending) before escalating
    /// to `Top`, keeping loop induction variables bounded when compared against
    /// constants.
    #[must_use]
    pub fn widen_with_thresholds(self, next: Self, thresholds: &[u64]) -> Self {
        let joined = self.join(next);
        if joined == self {
            return self;
        }
        match (self.bounds(), joined.bounds()) {
            (Some((old_min, old_max, _)), Some((new_min, new_max, new_stride))) => {
                if new_min >= old_min && new_max <= old_max {
                    return joined;
                }
                let hi = if new_max > old_max {
                    let Some(&snap) = thresholds.iter().find(|&&t| t >= new_max) else {
                        return Self::Top;
                    };
                    snap
                } else {
                    new_max
                };
                let lo = if new_min < old_min {
                    thresholds
                        .iter()
                        .rev()
                        .copied()
                        .find(|&t| t <= new_min)
                        .unwrap_or(0)
                } else {
                    new_min
                };
                let stride = if new_stride > 1 && (hi - lo).is_multiple_of(new_stride) {
                    new_stride
                } else {
                    1
                };
                Self::from_bounds(lo, hi, stride)
            }
            _ => Self::Top,
        }
    }

    /// Sound over-approximation of set intersection (`self ∩ other`).
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, _) | (_, Self::Bottom) => Self::Bottom,
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Const(a), Self::Const(b)) => {
                if a == b {
                    Self::Const(a)
                } else {
                    Self::Bottom
                }
            }
            (Self::Const(c), other) | (other, Self::Const(c)) => {
                let Some((min, max, stride)) = other.bounds() else {
                    return Self::Bottom;
                };
                if c >= min && c <= max && (stride <= 1 || (c - min).is_multiple_of(stride)) {
                    Self::Const(c)
                } else {
                    Self::Bottom
                }
            }
            (a, b) => {
                let (Some((a_min, a_max, _)), Some((b_min, b_max, _))) = (a.bounds(), b.bounds())
                else {
                    return Self::Bottom;
                };
                let lo = a_min.max(b_min);
                let hi = a_max.min(b_max);
                if lo > hi {
                    Self::Bottom
                } else {
                    Self::from_bounds(lo, hi, 1)
                }
            }
        }
    }

    /// Sound narrowing operator applied after widening reaches a post-fixpoint.
    #[must_use]
    pub fn narrow(self, refined: Self) -> Self {
        match (self, refined) {
            (_, Self::Bottom) => Self::Bottom,
            (Self::Top, x) | (x, Self::Top) => x,
            (a, b) => a.intersect(b),
        }
    }

    #[must_use]
    fn add_const(self, imm: i64, bits: u8) -> Self {
        let bitmask = mask_for_bits(bits);
        let max_val = i128::from(bitmask);
        match self.bounds() {
            Some((min, max, stride)) => {
                let lo = i128::from(min) + i128::from(imm);
                let hi = i128::from(max) + i128::from(imm);
                if lo >= 0 && hi <= max_val {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    Self::from_bounds(lo as u64, hi as u64, stride)
                } else if min == max {
                    let wrapped = min.wrapping_add_signed(imm) & bitmask;
                    Self::Const(wrapped)
                } else {
                    Self::Top
                }
            }
            None => self,
        }
    }

    #[must_use]
    fn add_interval(self, other: Self, bits: u8) -> Self {
        let bitmask = mask_for_bits(bits);
        match (self.bounds(), other.bounds()) {
            (Some((a_min, a_max, a_stride)), Some((b_min, b_max, b_stride))) => {
                let lo = u128::from(a_min) + u128::from(b_min);
                let hi = u128::from(a_max) + u128::from(b_max);
                if hi <= u128::from(bitmask) {
                    #[allow(clippy::cast_possible_truncation)]
                    Self::from_bounds(lo as u64, hi as u64, gcd_u64(a_stride, b_stride).max(1))
                } else if a_min == a_max && b_min == b_max {
                    Self::Const(a_min.wrapping_add(b_min) & bitmask)
                } else {
                    Self::Top
                }
            }
            (None, _) if self == Self::Bottom => Self::Bottom,
            (_, None) if other == Self::Bottom => Self::Bottom,
            _ => Self::Top,
        }
    }

    #[must_use]
    fn bitand_const(self, mask: u64, bits: u8) -> Self {
        if self == Self::Bottom {
            return Self::Bottom;
        }
        let bitmask = mask_for_bits(bits);
        let effective_mask = mask & bitmask;
        if effective_mask == 0 {
            return Self::Const(0);
        }
        if let Self::Const(val) = self {
            return Self::Const(val & effective_mask);
        }
        // For every unsigned integer `v`, `0 <= (v & mask) <= mask`.
        Self::from_bounds(0, effective_mask, 1)
    }

    #[must_use]
    fn or_const(self, imm: u64, bits: u8) -> Self {
        if self == Self::Bottom {
            return Self::Bottom;
        }
        let bitmask = mask_for_bits(bits);
        if let Self::Const(val) = self {
            Self::Const((val | imm) & bitmask)
        } else {
            Self::Top
        }
    }

    #[must_use]
    fn shl(self, shift: u8, bits: u8) -> Self {
        if shift == 0 {
            return self;
        }
        if u32::from(shift) >= u32::from(bits) {
            return if self == Self::Bottom {
                Self::Bottom
            } else {
                Self::Const(0)
            };
        }
        let bitmask = mask_for_bits(bits);
        match self.bounds() {
            Some((min, max, stride)) => {
                let lo = u128::from(min) << shift;
                let hi = u128::from(max) << shift;
                if hi <= u128::from(bitmask) {
                    let next_stride = (u128::from(stride) << shift).min(u128::from(u64::MAX));
                    #[allow(clippy::cast_possible_truncation)]
                    Self::from_bounds(lo as u64, hi as u64, next_stride as u64)
                } else {
                    Self::Top
                }
            }
            None => self,
        }
    }

    #[must_use]
    fn lshr(self, shift: u8, bits: u8) -> Self {
        if self == Self::Bottom {
            return Self::Bottom;
        }
        if shift == 0 {
            return self;
        }
        if u32::from(shift) >= u32::from(bits) {
            return Self::Const(0);
        }
        let bitmask = mask_for_bits(bits);
        match self.bounds() {
            Some((min, max, stride)) => {
                let lo = min >> shift;
                let hi = max >> shift;
                let next_stride = if stride > 1 && (stride & ((1_u64 << shift) - 1)) == 0 {
                    (stride >> shift).max(1)
                } else {
                    1
                };
                Self::from_bounds(lo, hi, next_stride)
            }
            None => Self::from_bounds(0, bitmask >> shift, 1),
        }
    }

    #[must_use]
    fn ashr(self, shift: u8, bits: u8) -> Self {
        if self == Self::Bottom {
            return Self::Bottom;
        }
        if shift == 0 {
            return self;
        }
        let bitmask = mask_for_bits(bits);
        let sign_bit = 1_u64 << u32::from(bits.saturating_sub(1));
        if let Self::Const(val) = self {
            let masked = val & bitmask;
            let shift_amt = u32::from(shift).min(u32::from(bits.saturating_sub(1)));
            let signed = if (masked & sign_bit) != 0 {
                (masked | !bitmask).cast_signed() >> shift_amt
            } else {
                masked.cast_signed() >> shift_amt
            };
            return Self::Const(signed.cast_unsigned() & bitmask);
        }
        if let Some((_, max, _)) = self.bounds()
            && max < sign_bit
        {
            return self.lshr(shift, bits);
        }
        Self::Top
    }

    #[must_use]
    fn bitfield_extract(self, lsb: u8, width: u8, signed: bool, bits: u8) -> Self {
        if self == Self::Bottom {
            return Self::Bottom;
        }
        if width == 0 {
            return Self::Const(0);
        }
        if !signed {
            if lsb == 0 && u32::from(width) >= u32::from(bits) {
                return self;
            }
            let mask = if width >= 64 {
                u64::MAX
            } else {
                (1_u64 << width) - 1
            };
            return self.lshr(lsb, bits).bitand_const(mask, bits);
        }
        let bitmask = mask_for_bits(bits);
        let width_mask = if width >= 64 {
            u64::MAX
        } else {
            (1_u64 << width) - 1
        };
        let field_sign = 1_u64 << u32::from(width.saturating_sub(1));
        if let Self::Const(val) = self {
            let shifted = (val & bitmask).checked_shr(u32::from(lsb)).unwrap_or(0);
            let field = shifted & width_mask;
            let extended = if width < 64 && (field & field_sign) != 0 {
                field | !width_mask
            } else {
                field
            };
            return Self::Const(extended & bitmask);
        }
        if width < 64
            && let Some((_, max, _)) = self.bounds()
            && ((max & bitmask).checked_shr(u32::from(lsb)).unwrap_or(0)) < field_sign
        {
            return self.lshr(lsb, bits).bitand_const(width_mask, bits);
        }
        Self::Top
    }
}

/// Signed strided interval used for offsets relative to entry `sp_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignedStridedInterval {
    /// Unreachable offset.
    Bottom,
    /// Exact byte displacement from `sp_0`.
    Const(i64),
    /// Bounded range `[min, max]` with step `stride >= 1`.
    Strided {
        /// Inclusive lower offset.
        min: i64,
        /// Inclusive upper offset.
        max: i64,
        /// Positive step size.
        stride: u64,
    },
    /// Unknown stack-relative offset.
    Top,
}

impl SignedStridedInterval {
    fn from_bounds(min: i64, max: i64, stride: u64) -> Self {
        if min > max {
            return Self::Bottom;
        }
        if min == max {
            return Self::Const(min);
        }
        let s = stride.max(1);
        let diff = min.abs_diff(max);
        let steps = diff / s;
        let aligned_max = min.saturating_add_unsigned(steps.saturating_mul(s));
        if aligned_max == min {
            Self::Const(min)
        } else {
            Self::Strided {
                min,
                max: aligned_max,
                stride: s,
            }
        }
    }

    fn bounds(self) -> Option<(i64, i64, u64)> {
        match self {
            Self::Bottom | Self::Top => None,
            Self::Const(v) => Some((v, v, 0)),
            Self::Strided { min, max, stride } => Some((min, max, stride)),
        }
    }

    #[must_use]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            (a, b) => {
                let (Some((a_min, a_max, a_stride)), Some((b_min, b_max, b_stride))) =
                    (a.bounds(), b.bounds())
                else {
                    return Self::Top;
                };
                let lo = a_min.min(b_min);
                let hi = a_max.max(b_max);
                let stride = gcd_u64(gcd_u64(a_stride, b_stride), a_min.abs_diff(b_min)).max(1);
                Self::Strided {
                    min: lo,
                    max: hi,
                    stride,
                }
            }
        }
    }

    #[must_use]
    fn widen(self, next: Self) -> Self {
        let joined = self.join(next);
        if joined == self {
            return self;
        }
        match (self.bounds(), joined.bounds()) {
            (Some((old_min, old_max, _)), Some((new_min, new_max, _)))
                if new_min >= old_min && new_max <= old_max =>
            {
                joined
            }
            _ => Self::Top,
        }
    }

    #[must_use]
    fn add_const(self, imm: i64) -> Self {
        match self.bounds() {
            Some((min, max, stride)) => {
                if let (Some(lo), Some(hi)) = (min.checked_add(imm), max.checked_add(imm)) {
                    Self::from_bounds(lo, hi, stride)
                } else {
                    Self::Top
                }
            }
            None => self,
        }
    }

    #[must_use]
    fn add_unsigned_interval(self, other: StridedInterval) -> Self {
        match (self.bounds(), other.bounds()) {
            (Some((a_min, a_max, a_stride)), Some((b_min, b_max, b_stride))) => {
                let lo = i128::from(a_min) + i128::from(b_min);
                let hi = i128::from(a_max) + i128::from(b_max);
                if let (Ok(lo), Ok(hi)) = (i64::try_from(lo), i64::try_from(hi)) {
                    Self::from_bounds(lo, hi, gcd_u64(a_stride, b_stride).max(1))
                } else {
                    Self::Top
                }
            }
            (None, _) if self == Self::Bottom => Self::Bottom,
            (_, None) if other == StridedInterval::Bottom => Self::Bottom,
            _ => Self::Top,
        }
    }
}

/// Abstract domain value held in a register or stack slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbstractValue {
    /// Unreachable.
    Bottom,
    /// Absolute scalar or global address interval.
    Absolute(StridedInterval),
    /// Frame-relative address (`sp_0 + offset`).
    StackRelative(SignedStridedInterval),
    /// Unknown machine word.
    Top,
}

impl AbstractValue {
    /// Lattice join.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Absolute(a), Self::Absolute(b)) => Self::Absolute(a.join(b)),
            (Self::StackRelative(a), Self::StackRelative(b)) => Self::StackRelative(a.join(b)),
            _ => Self::Top,
        }
    }

    /// Loop-safe widening.
    #[must_use]
    pub fn widen(self, next: Self) -> Self {
        self.widen_with_thresholds(next, &[])
    }

    /// Threshold-guided widening for absolute intervals.
    #[must_use]
    pub fn widen_with_thresholds(self, next: Self, thresholds: &[u64]) -> Self {
        match (self, next) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Absolute(a), Self::Absolute(b)) => {
                Self::Absolute(a.widen_with_thresholds(b, thresholds))
            }
            (Self::StackRelative(a), Self::StackRelative(b)) => Self::StackRelative(a.widen(b)),
            _ => Self::Top,
        }
    }

    /// Sound narrowing after widening converges.
    #[must_use]
    pub fn narrow(self, refined: Self) -> Self {
        match (self, refined) {
            (Self::Top, x) => x,
            (Self::Absolute(a), Self::Absolute(b)) => Self::Absolute(a.narrow(b)),
            (a, _) => a,
        }
    }

    #[must_use]
    fn stack_const(self) -> Option<i64> {
        match self {
            Self::StackRelative(SignedStridedInterval::Const(off)) => Some(off),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CmpSnapshot {
    left_reg: Option<RegId>,
    right_reg: Option<RegId>,
    left: AbstractValue,
    right: AbstractValue,
    eq_ne_only: bool,
}

/// Per-program-point abstract machine state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbstractState {
    regs: BTreeMap<u16, AbstractValue>,
    stack_slots: BTreeMap<i64, AbstractValue>,
    last_cmp: Option<CmpSnapshot>,
}

impl AbstractState {
    fn entry(arch: ArchKind) -> Self {
        let mut regs = BTreeMap::new();
        let sp = sp_register(arch);
        regs.insert(
            normalize_register(arch, sp).0,
            AbstractValue::StackRelative(SignedStridedInterval::Const(0)),
        );
        if let Some(zero) = zero_register(arch) {
            regs.insert(
                normalize_register(arch, zero).0,
                AbstractValue::Absolute(StridedInterval::Const(0)),
            );
        }
        Self {
            regs,
            stack_slots: BTreeMap::new(),
            last_cmp: None,
        }
    }

    /// Reads the abstract value of `reg` (`Top` if untracked, `Const(0)` for RV zero).
    #[must_use]
    pub fn reg(&self, arch: ArchKind, reg: RegId) -> AbstractValue {
        let norm = normalize_register(arch, reg);
        if zero_register(arch).is_some_and(|z| normalize_register(arch, z) == norm) {
            return AbstractValue::Absolute(StridedInterval::Const(0));
        }
        self.regs
            .get(&norm.0)
            .copied()
            .unwrap_or(AbstractValue::Top)
    }

    fn set_reg(&mut self, arch: ArchKind, reg: RegId, value: AbstractValue) {
        let norm = normalize_register(arch, reg);
        if zero_register(arch).is_some_and(|z| normalize_register(arch, z) == norm) {
            return;
        }
        if value == AbstractValue::Top {
            self.regs.remove(&norm.0);
        } else {
            self.regs.insert(norm.0, value);
        }
    }

    fn min_stack_offset(&self) -> Option<i64> {
        let mut best: Option<i64> = None;
        for val in self.regs.values() {
            if let AbstractValue::StackRelative(si) = val
                && let Some((min, _, _)) = si.bounds()
            {
                best = Some(best.map_or(min, |cur| cur.min(min)));
            }
        }
        best
    }

    fn join(&self, other: &Self, arch: ArchKind) -> Self {
        let mut regs = BTreeMap::new();
        let all_keys: BTreeSet<u16> = self.regs.keys().chain(other.regs.keys()).copied().collect();
        for key in all_keys {
            let a = self.reg(arch, RegId(key));
            let b = other.reg(arch, RegId(key));
            let joined = a.join(b);
            if joined != AbstractValue::Top {
                regs.insert(key, joined);
            }
        }

        let mut stack_slots = BTreeMap::new();
        for (slot, val_a) in &self.stack_slots {
            if let Some(val_b) = other.stack_slots.get(slot) {
                let joined = val_a.join(*val_b);
                if joined != AbstractValue::Top {
                    stack_slots.insert(*slot, joined);
                }
            }
        }

        let last_cmp = match (self.last_cmp, other.last_cmp) {
            (Some(a), Some(b)) => Some(CmpSnapshot {
                left_reg: if a.left_reg == b.left_reg {
                    a.left_reg
                } else {
                    None
                },
                right_reg: if a.right_reg == b.right_reg {
                    a.right_reg
                } else {
                    None
                },
                left: a.left.join(b.left),
                right: a.right.join(b.right),
                eq_ne_only: a.eq_ne_only || b.eq_ne_only,
            }),
            _ => None,
        };

        Self {
            regs,
            stack_slots,
            last_cmp,
        }
    }

    fn widen_with_thresholds(&self, next: &Self, arch: ArchKind, thresholds: &[u64]) -> Self {
        let mut regs = BTreeMap::new();
        let all_keys: BTreeSet<u16> = self.regs.keys().chain(next.regs.keys()).copied().collect();
        for key in all_keys {
            let a = self.reg(arch, RegId(key));
            let b = next.reg(arch, RegId(key));
            let widened = a.widen_with_thresholds(b, thresholds);
            if widened != AbstractValue::Top {
                regs.insert(key, widened);
            }
        }

        let mut stack_slots = BTreeMap::new();
        for (slot, val_a) in &self.stack_slots {
            if let Some(val_b) = next.stack_slots.get(slot) {
                let widened = val_a.widen_with_thresholds(*val_b, thresholds);
                if widened != AbstractValue::Top {
                    stack_slots.insert(*slot, widened);
                }
            }
        }

        let last_cmp = if self.last_cmp == next.last_cmp {
            self.last_cmp
        } else {
            None
        };

        Self {
            regs,
            stack_slots,
            last_cmp,
        }
    }

    fn narrow(&self, refined: &Self, arch: ArchKind) -> Self {
        let mut regs = BTreeMap::new();
        let all_keys: BTreeSet<u16> = self
            .regs
            .keys()
            .chain(refined.regs.keys())
            .copied()
            .collect();
        for key in all_keys {
            let a = self.reg(arch, RegId(key));
            let b = refined.reg(arch, RegId(key));
            let narrowed = a.narrow(b);
            if narrowed != AbstractValue::Top {
                regs.insert(key, narrowed);
            }
        }
        Self {
            regs,
            stack_slots: self.stack_slots.clone(),
            last_cmp: self.last_cmp,
        }
    }
}

/// An unreachable conditional-branch outcome proven by abstract interpretation.
#[derive(Clone, Debug)]
pub(crate) struct InferredBranchFact {
    pub(crate) function: FunctionId,
    pub(crate) block: BlockId,
    pub(crate) site: u64,
    pub(crate) outcome: BranchOutcome,
    pub(crate) detail: String,
}

#[derive(Clone, Debug)]
struct FunctionAiSummary {
    entry_states: BTreeMap<NodeIndex, AbstractState>,
    #[allow(dead_code)]
    min_sp_offset: i64,
}

/// Converged interprocedural abstract-interpretation summaries across a program.
#[derive(Clone, Debug, Default)]
pub(crate) struct ProgramAiSummaries {
    summaries: BTreeMap<FunctionId, FunctionAiSummary>,
}

#[must_use]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[must_use]
const fn mask_for_bits(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1_u64 << bits) - 1
    }
}

#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn sp_register(arch: ArchKind) -> RegId {
    match arch {
        ArchKind::X86_64 => RegId(x86::X86Reg::X86_REG_RSP as u16),
        ArchKind::Aarch64 => RegId(arm64::Arm64Reg::ARM64_REG_SP as u16),
        ArchKind::Riscv32 | ArchKind::Riscv64 => RegId(riscv::RiscVReg::RISCV_REG_SP as u16),
    }
}

#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn zero_register(arch: ArchKind) -> Option<RegId> {
    match arch {
        ArchKind::Riscv32 | ArchKind::Riscv64 => {
            Some(RegId(riscv::RiscVReg::RISCV_REG_ZERO as u16))
        }
        ArchKind::Aarch64 => Some(RegId(arm64::Arm64Reg::ARM64_REG_XZR as u16)),
        ArchKind::X86_64 => None,
    }
}

#[must_use]
fn arch_bits(arch: ArchKind) -> u8 {
    match arch {
        ArchKind::Riscv32 => 32,
        ArchKind::Riscv64 | ArchKind::Aarch64 | ArchKind::X86_64 => 64,
    }
}

pub(crate) fn is_preserved_across_call(arch: ArchKind, norm_reg: RegId) -> bool {
    let raw = u32::from(norm_reg.0);
    match arch {
        ArchKind::X86_64 => matches!(
            raw,
            x86::X86Reg::X86_REG_RSP
                | x86::X86Reg::X86_REG_RBP
                | x86::X86Reg::X86_REG_RBX
                | x86::X86Reg::X86_REG_R12
                | x86::X86Reg::X86_REG_R13
                | x86::X86Reg::X86_REG_R14
                | x86::X86Reg::X86_REG_R15
        ),
        ArchKind::Aarch64 => matches!(
            raw,
            arm64::Arm64Reg::ARM64_REG_SP
                | arm64::Arm64Reg::ARM64_REG_X19
                | arm64::Arm64Reg::ARM64_REG_X20
                | arm64::Arm64Reg::ARM64_REG_X21
                | arm64::Arm64Reg::ARM64_REG_X22
                | arm64::Arm64Reg::ARM64_REG_X23
                | arm64::Arm64Reg::ARM64_REG_X24
                | arm64::Arm64Reg::ARM64_REG_X25
                | arm64::Arm64Reg::ARM64_REG_X26
                | arm64::Arm64Reg::ARM64_REG_X27
                | arm64::Arm64Reg::ARM64_REG_X28
                | arm64::Arm64Reg::ARM64_REG_X29
        ),
        ArchKind::Riscv32 | ArchKind::Riscv64 => {
            matches!(
                raw,
                riscv::RiscVReg::RISCV_REG_SP
                    | riscv::RiscVReg::RISCV_REG_S0
                    | riscv::RiscVReg::RISCV_REG_S1
            ) || (riscv::RiscVReg::RISCV_REG_S2..=riscv::RiscVReg::RISCV_REG_S11).contains(&raw)
        }
    }
}

pub(crate) fn parse_aarch64_sp_writeback(mnemonic: &str, operands: &str) -> Option<(i64, bool)> {
    let lower = operands.to_ascii_lowercase();
    let is_sp_mem = lower.contains("[sp,") || lower.contains("[sp]");
    if !is_sp_mem
        || !matches!(
            mnemonic,
            "stp" | "str" | "strb" | "strh" | "ldp" | "ldr" | "ldrb" | "ldrh"
        )
    {
        return None;
    }
    if lower.contains("]!") {
        // Pre-indexed: e.g. `x29, x30, [sp, #-0x20]!`
        let bracket_start = lower.find("[sp,")?;
        let after = &lower[bracket_start + 4..];
        let close = after.find("]!")?;
        let imm = parse_signed_asm_imm(after[..close].trim())?;
        return Some((imm, true));
    }
    if let Some(idx) = lower.find("],") {
        // Post-indexed: e.g. `x29, x30, [sp], #0x20`
        let after = lower[idx + 2..].trim();
        let imm = parse_signed_asm_imm(after)?;
        return Some((imm, false));
    }
    None
}

fn parse_signed_asm_imm(raw: &str) -> Option<i64> {
    let trimmed = raw.trim().trim_start_matches('#').trim();
    if let Some(neg) = trimmed.strip_prefix('-') {
        let magnitude = parse_unsigned_asm_imm(neg.trim())?;
        i64::try_from(magnitude).ok().and_then(i64::checked_neg)
    } else {
        let positive = trimmed.strip_prefix('+').unwrap_or(trimmed).trim();
        let magnitude = parse_unsigned_asm_imm(positive)?;
        i64::try_from(magnitude).ok()
    }
}

fn parse_unsigned_asm_imm(raw: &str) -> Option<u64> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        raw.parse::<u64>().ok()
    }
}

fn snapshot_pre_compare(
    arch: ArchKind,
    bits: u8,
    insn: &DecodedInsn,
    state: &AbstractState,
) -> Option<CmpSnapshot> {
    let bitmask = mask_for_bits(bits);
    if let Some((reg, imm)) = insn.compare {
        Some(CmpSnapshot {
            left_reg: Some(normalize_register(arch, reg)),
            right_reg: None,
            left: state.reg(arch, reg),
            right: AbstractValue::Absolute(StridedInterval::Const(imm & bitmask)),
            eq_ne_only: false,
        })
    } else if let Some((lhs, rhs)) = insn.compare_registers {
        Some(CmpSnapshot {
            left_reg: Some(normalize_register(arch, lhs)),
            right_reg: Some(normalize_register(arch, rhs)),
            left: state.reg(arch, lhs),
            right: state.reg(arch, rhs),
            eq_ne_only: false,
        })
    } else if arch == ArchKind::Aarch64
        && insn.mnemonic == "subs"
        && !insn.operands.trim_start().starts_with('w')
        && let Some(ValueEffect {
            source: ValueSource::AddImmediate { base, imm },
            ..
        }) = insn.value
        && imm <= 0
    {
        Some(CmpSnapshot {
            left_reg: Some(normalize_register(arch, base)),
            right_reg: None,
            left: state.reg(arch, base),
            right: AbstractValue::Absolute(StridedInterval::Const(imm.unsigned_abs() & bitmask)),
            eq_ne_only: false,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_lines)]
fn transfer_instruction(
    arch: ArchKind,
    image: &Image,
    insn: &DecodedInsn,
    state: &mut AbstractState,
) {
    let bits = arch_bits(arch);
    let ptr_bytes = i64::try_from(image.pointer_size()).unwrap_or(8);

    if insn.is_call
        && matches!(
            arch,
            ArchKind::Riscv32 | ArchKind::Riscv64 | ArchKind::Aarch64 | ArchKind::X86_64
        )
    {
        // Keep ABI callee-saved registers & `sp`, clobber caller-saved regs
        // and stack slots (since callee may mutate stack-passed pointers).
        let sp_reg = sp_register(arch);
        let sp_val = state.reg(arch, sp_reg);
        state
            .regs
            .retain(|raw, _| is_preserved_across_call(arch, RegId(*raw)));
        if sp_val != AbstractValue::Top {
            state.set_reg(arch, sp_reg, sp_val);
        }
        if let Some(zero) = zero_register(arch) {
            state.set_reg(
                arch,
                zero,
                AbstractValue::Absolute(StridedInterval::Const(0)),
            );
        }
        state.stack_slots.clear();
        state.last_cmp = None;
        return;
    }

    // Handle AArch64 pre-indexed SP writeback before evaluating memory accesses.
    let mut post_sp_writeback: Option<i64> = None;
    let mut handled_sp_writeback = false;
    if arch == ArchKind::Aarch64
        && let Some((imm, pre_index)) = parse_aarch64_sp_writeback(&insn.mnemonic, &insn.operands)
    {
        let sp_reg = sp_register(arch);
        if pre_index {
            let next_sp = match state.reg(arch, sp_reg) {
                AbstractValue::StackRelative(s) => AbstractValue::StackRelative(s.add_const(imm)),
                _ => AbstractValue::Top,
            };
            state.set_reg(arch, sp_reg, next_sp);
            handled_sp_writeback = true;
        } else {
            post_sp_writeback = Some(imm);
        }
    }

    // Handle x86 `push` before store tracking.
    if arch == ArchKind::X86_64 && insn.mnemonic.starts_with("push") {
        let sp_reg = sp_register(arch);
        let next_sp = match state.reg(arch, sp_reg) {
            AbstractValue::StackRelative(s) => {
                AbstractValue::StackRelative(s.add_const(-ptr_bytes))
            }
            _ => AbstractValue::Top,
        };
        state.set_reg(arch, sp_reg, next_sp);
        state.stack_slots.clear();
        state.last_cmp = None;
        return;
    }

    if arch == ArchKind::X86_64 && insn.mnemonic.starts_with("pop") {
        let sp_reg = sp_register(arch);
        let sp_norm = normalize_register(arch, sp_reg);
        let written_gpr = insn
            .regs_write
            .iter()
            .map(|r| normalize_register(arch, *r))
            .find(|r| *r != sp_norm);
        if let Some(dest) = written_gpr {
            let loaded = state
                .reg(arch, sp_reg)
                .stack_const()
                .and_then(|off| state.stack_slots.get(&off).copied())
                .unwrap_or(AbstractValue::Top);
            state.set_reg(arch, dest, loaded);
        }
        let next_sp = match state.reg(arch, sp_reg) {
            AbstractValue::StackRelative(s) => AbstractValue::StackRelative(s.add_const(ptr_bytes)),
            _ => AbstractValue::Top,
        };
        state.set_reg(arch, sp_reg, next_sp);
        state.last_cmp = None;
        return;
    }

    // Capture compare inputs before applying `insn.value` (so instructions like
    // AArch64 `subs xd, xn, #imm` compare the pre-subtraction source operand).
    let pre_cmp = snapshot_pre_compare(arch, bits, insn, state);

    // Evaluate explicit value effect before clobbering any additional written regs.
    let mut effect_dest: Option<RegId> = None;
    if let Some(effect) = insn.value {
        let norm_dest = normalize_register(arch, effect.dest);
        effect_dest = Some(norm_dest);
        let computed = eval_value_source(arch, image, bits, state, effect.source);
        state.set_reg(arch, norm_dest, computed);
    }

    // Update stack slots on memory writes; invalidate on non-stack writes.
    if let Some(write) = insn.memory_write {
        if let Some(base_off) = state.reg(arch, write.base).stack_const()
            && let Some(slot) = base_off.checked_add(write.disp)
        {
            if state.stack_slots.len() >= MAX_AI_STACK_SLOTS
                && !state.stack_slots.contains_key(&slot)
            {
                state.stack_slots.clear();
            } else {
                let stored = match write.source {
                    MemoryWriteSource::Register(src) => state.reg(arch, src),
                    MemoryWriteSource::Immediate(imm) => {
                        AbstractValue::Absolute(StridedInterval::Const(imm & mask_for_bits(bits)))
                    }
                };
                if stored == AbstractValue::Top {
                    state.stack_slots.remove(&slot);
                } else {
                    state.stack_slots.insert(slot, stored);
                }
            }
        } else {
            // Unknown write address might alias stack locals.
            state.stack_slots.clear();
        }
    } else if insn
        .memory_accesses
        .iter()
        .any(|acc| acc.kind != crate::arch::MemoryAccessKind::Read)
    {
        // Instruction writes to memory without a tracked single-slot `memory_write`
        // (e.g. AArch64 `stp` or indexed store): invalidate cached stack slot values
        // if target might alias stack, unless all accesses are concrete static globals or unknown.
        let non_stack_write = insn.memory_accesses.iter().any(|acc| {
            acc.kind != crate::arch::MemoryAccessKind::Read
                && acc
                    .base
                    .is_none_or(|b| state.reg(arch, b).stack_const().is_none())
        });
        if non_stack_write {
            state.stack_slots.clear();
        }
    }

    if let Some(imm) = post_sp_writeback {
        let sp_reg = sp_register(arch);
        let next_sp = match state.reg(arch, sp_reg) {
            AbstractValue::StackRelative(s) => AbstractValue::StackRelative(s.add_const(imm)),
            _ => AbstractValue::Top,
        };
        state.set_reg(arch, sp_reg, next_sp);
        handled_sp_writeback = true;
    }

    // Any other register written by this instruction (not covered by `effect_dest`,
    // `flags`, or AArch64 SP writeback) conservatively becomes `Top`. Pure compare
    // / test instructions (e.g. AArch64 `cmp`) only write condition flags even if
    // Capstone lists the first operand in `regs_write`.
    let pure_compare = matches!(
        (arch, insn.mnemonic.as_str()),
        (ArchKind::Aarch64, "cmp" | "cmn" | "tst" | "ccmp" | "ccmn")
            | (
                ArchKind::X86_64,
                "cmp"
                    | "cmpl"
                    | "cmpq"
                    | "cmpw"
                    | "cmpb"
                    | "test"
                    | "testl"
                    | "testq"
                    | "testw"
                    | "testb"
            )
    );
    let sp_norm = normalize_register(arch, sp_register(arch));
    for &written in &insn.regs_write {
        let norm = normalize_register(arch, written);
        if is_flags_register(arch, written) || pure_compare {
            continue;
        }
        if Some(norm) == effect_dest {
            continue;
        }
        if handled_sp_writeback && norm == sp_norm {
            continue;
        }
        state.set_reg(arch, norm, AbstractValue::Top);
    }

    // Track compare / flag state.
    if let Some(cmp) = pre_cmp {
        state.last_cmp = Some(cmp);
    } else if modifies_flags(arch, insn) {
        if let Some(dest) = effect_dest {
            state.last_cmp = Some(CmpSnapshot {
                left_reg: Some(dest),
                right_reg: None,
                left: state.reg(arch, dest),
                right: AbstractValue::Absolute(StridedInterval::Const(0)),
                eq_ne_only: true,
            });
        } else {
            state.last_cmp = None;
        }
    }
}

fn eval_value_source(
    arch: ArchKind,
    image: &Image,
    bits: u8,
    state: &AbstractState,
    source: ValueSource,
) -> AbstractValue {
    let bitmask = mask_for_bits(bits);
    match source {
        ValueSource::Immediate(val) | ValueSource::Address(val) => {
            AbstractValue::Absolute(StridedInterval::Const(val & bitmask))
        }
        ValueSource::Copy(src) => state.reg(arch, src),
        ValueSource::AddImmediate { base, imm } => match state.reg(arch, base) {
            AbstractValue::StackRelative(si) => AbstractValue::StackRelative(si.add_const(imm)),
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.add_const(imm, bits)),
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::Top => AbstractValue::Top,
        },
        ValueSource::OrImmediate { base, imm } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.or_const(imm, bits)),
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) | AbstractValue::Top => AbstractValue::Top,
        },
        ValueSource::AndImmediate { base, imm } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.bitand_const(imm, bits)),
            AbstractValue::Top => {
                AbstractValue::Absolute(StridedInterval::Top.bitand_const(imm, bits))
            }
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) => AbstractValue::Top,
        },
        ValueSource::AddRegister {
            base,
            addend,
            shift,
        } => {
            let lhs = state.reg(arch, base);
            let rhs = match state.reg(arch, addend) {
                AbstractValue::Absolute(si) => AbstractValue::Absolute(si.shl(shift, bits)),
                AbstractValue::Bottom => AbstractValue::Bottom,
                AbstractValue::StackRelative(_) | AbstractValue::Top => AbstractValue::Top,
            };
            match (lhs, rhs) {
                (AbstractValue::Absolute(a), AbstractValue::Absolute(b)) => {
                    AbstractValue::Absolute(a.add_interval(b, bits))
                }
                (AbstractValue::StackRelative(a), AbstractValue::Absolute(b)) => {
                    AbstractValue::StackRelative(a.add_unsigned_interval(b))
                }
                (AbstractValue::Absolute(a), AbstractValue::StackRelative(b)) if shift == 0 => {
                    AbstractValue::StackRelative(b.add_unsigned_interval(a))
                }
                (AbstractValue::Bottom, _) | (_, AbstractValue::Bottom) => AbstractValue::Bottom,
                _ => AbstractValue::Top,
            }
        }
        ValueSource::ShiftRegister { base, shift } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.shl(shift, bits)),
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) | AbstractValue::Top => AbstractValue::Top,
        },
        ValueSource::ShiftRightLogical { base, shift } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.lshr(shift, bits)),
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) | AbstractValue::Top => {
                AbstractValue::Absolute(StridedInterval::Top.lshr(shift, bits))
            }
        },
        ValueSource::ShiftRightArithmetic { base, shift } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => AbstractValue::Absolute(si.ashr(shift, bits)),
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) | AbstractValue::Top => AbstractValue::Top,
        },
        ValueSource::BitfieldExtract {
            base,
            lsb,
            width,
            signed,
        } => match state.reg(arch, base) {
            AbstractValue::Absolute(si) => {
                AbstractValue::Absolute(si.bitfield_extract(lsb, width, signed, bits))
            }
            AbstractValue::Bottom => AbstractValue::Bottom,
            AbstractValue::StackRelative(_) | AbstractValue::Top if !signed => {
                AbstractValue::Absolute(
                    StridedInterval::Top.bitfield_extract(lsb, width, false, bits),
                )
            }
            AbstractValue::StackRelative(_) | AbstractValue::Top => AbstractValue::Top,
        },
        ValueSource::Select { left, right } => state.reg(arch, left).join(state.reg(arch, right)),
        ValueSource::LoadFromRegister { base, disp } => state
            .reg(arch, base)
            .stack_const()
            .and_then(|off| off.checked_add(disp))
            .and_then(|slot| state.stack_slots.get(&slot).copied())
            .unwrap_or(AbstractValue::Top),
        ValueSource::LoadAddress(addr) => {
            image.read_pointer(addr).map_or(AbstractValue::Top, |val| {
                AbstractValue::Absolute(StridedInterval::Const(val & bitmask))
            })
        }
        ValueSource::IndexedLoad { .. } => AbstractValue::Top,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn is_flags_register(arch: ArchKind, reg: RegId) -> bool {
    match arch {
        ArchKind::X86_64 => u32::from(reg.0) == x86::X86Reg::X86_REG_EFLAGS,
        ArchKind::Aarch64 => u32::from(reg.0) == arm64::Arm64Reg::ARM64_REG_NZCV,
        ArchKind::Riscv32 | ArchKind::Riscv64 => false,
    }
}

fn modifies_flags(arch: ArchKind, insn: &DecodedInsn) -> bool {
    insn.regs_write
        .iter()
        .any(|reg| is_flags_register(arch, *reg))
        || (arch == ArchKind::Aarch64 && matches!(insn.mnemonic.as_str(), "adds" | "subs" | "ands"))
}

fn collect_function_thresholds(decoded: &[DecodedInsn], bits: u8) -> Vec<u64> {
    let bitmask = mask_for_bits(bits);
    let mut set = BTreeSet::from([0_u64, 1]);
    let mut add = |v: u64| {
        let masked = v & bitmask;
        set.insert(masked);
        set.insert(masked.saturating_sub(1));
        if masked < bitmask {
            set.insert(masked.saturating_add(1));
        }
    };
    for insn in decoded {
        if let Some((_, imm)) = insn.compare {
            add(imm);
        }
        if let Some(effect) = insn.value {
            match effect.source {
                ValueSource::Immediate(imm) | ValueSource::AndImmediate { imm, .. } => add(imm),
                ValueSource::AddImmediate { imm, .. } => {
                    if let Ok(u) = u64::try_from(imm) {
                        add(u);
                    }
                }
                _ => {}
            }
        }
    }
    set.into_iter().collect()
}

fn refine_edge_state(
    arch: ArchKind,
    bits: u8,
    block_last_dec: Option<&DecodedInsn>,
    edge_kind: CfgEdgeKind,
    state: &AbstractState,
) -> Option<AbstractState> {
    if !matches!(edge_kind, CfgEdgeKind::Branch | CfgEdgeKind::Fallthrough) {
        return Some(state.clone());
    }
    let Some(dec_branch) = block_last_dec else {
        return Some(state.clone());
    };
    if !dec_branch.is_conditional || !dec_branch.is_jump {
        return Some(state.clone());
    }
    let taken = edge_kind == CfgEdgeKind::Branch;

    let (lhs_reg, rhs_reg, rhs_val, raw_pred) = match arch {
        ArchKind::Riscv32 | ArchKind::Riscv64 => {
            let pred = decode_branch_predicate(arch, &dec_branch.mnemonic, false)?;
            if let Some((lhs, rhs)) = dec_branch.branch_registers {
                (
                    normalize_register(arch, lhs),
                    Some(normalize_register(arch, rhs)),
                    state.reg(arch, rhs),
                    pred,
                )
            } else if dec_branch.regs_read.len() == 1 {
                let reg = normalize_register(arch, dec_branch.regs_read[0]);
                (
                    reg,
                    None,
                    AbstractValue::Absolute(StridedInterval::Const(0)),
                    pred,
                )
            } else {
                return Some(state.clone());
            }
        }
        ArchKind::Aarch64 | ArchKind::X86_64 => {
            let lower_m = dec_branch.mnemonic.to_ascii_lowercase();
            if matches!(lower_m.as_str(), "cbz" | "cbnz") {
                let reg = normalize_register(arch, *dec_branch.regs_read.first()?);
                let pred = decode_branch_predicate(arch, &lower_m, false)?;
                (
                    reg,
                    None,
                    AbstractValue::Absolute(StridedInterval::Const(0)),
                    pred,
                )
            } else if let Some(cmp) = state.last_cmp {
                let pred = decode_branch_predicate(arch, &lower_m, cmp.eq_ne_only)?;
                if let (AbstractValue::Absolute(l), AbstractValue::Absolute(r)) =
                    (cmp.left, cmp.right)
                {
                    let branch_pred = if taken { pred } else { pred.negate() };
                    if eval_interval_predicate(l, r, branch_pred, bits) == Some(false) {
                        return None;
                    }
                }
                let Some(lreg) = cmp.left_reg else {
                    return Some(state.clone());
                };
                // Only refine if `lreg` still holds the value compared in `cmp`.
                if state.reg(arch, lreg) != cmp.left {
                    return Some(state.clone());
                }
                (lreg, cmp.right_reg, cmp.right, pred)
            } else {
                return Some(state.clone());
            }
        }
    };

    let pred = if taken { raw_pred } else { raw_pred.negate() };
    let mut refined = state.clone();

    let lhs_si = match state.reg(arch, lhs_reg) {
        AbstractValue::Absolute(si) => si,
        AbstractValue::Top => StridedInterval::Top,
        AbstractValue::Bottom => return None,
        AbstractValue::StackRelative(_) => return Some(refined),
    };
    let rhs_si = match rhs_val {
        AbstractValue::Absolute(si) => si,
        AbstractValue::Top => StridedInterval::Top,
        AbstractValue::Bottom => return None,
        AbstractValue::StackRelative(_) => return Some(refined),
    };

    let next_lhs = refine_interval_by_predicate(lhs_si, rhs_si, pred, bits);
    if next_lhs == StridedInterval::Bottom {
        return None;
    }
    if next_lhs != lhs_si {
        refined.set_reg(arch, lhs_reg, AbstractValue::Absolute(next_lhs));
    }
    if let Some(rreg) = rhs_reg {
        let next_rhs = refine_interval_by_predicate(rhs_si, next_lhs, pred.reverse(), bits);
        if next_rhs == StridedInterval::Bottom {
            return None;
        }
        if next_rhs != rhs_si {
            refined.set_reg(arch, rreg, AbstractValue::Absolute(next_rhs));
        }
    }
    Some(refined)
}

fn refine_interval_by_predicate(
    lhs: StridedInterval,
    rhs: StridedInterval,
    pred: CmpPredicate,
    bits: u8,
) -> StridedInterval {
    let bitmask = mask_for_bits(bits);
    let sign_bit = 1_u64 << (bits.saturating_sub(1));
    let Some((r_min, r_max, _)) = rhs.bounds() else {
        return lhs;
    };

    let constraint = match pred {
        CmpPredicate::Eq => rhs,
        CmpPredicate::Ne => {
            if r_min == r_max {
                if lhs == StridedInterval::Const(r_min) {
                    return StridedInterval::Bottom;
                }
                if let Some((l_min, l_max, _)) = lhs.bounds() {
                    if l_min == r_min {
                        return if l_min < l_max {
                            StridedInterval::from_bounds(l_min + 1, l_max, 1)
                        } else {
                            StridedInterval::Bottom
                        };
                    }
                    if l_max == r_min {
                        return if l_min < l_max {
                            StridedInterval::from_bounds(l_min, l_max - 1, 1)
                        } else {
                            StridedInterval::Bottom
                        };
                    }
                }
            }
            return lhs;
        }
        CmpPredicate::UnsignedLt => {
            if r_max == 0 {
                return StridedInterval::Bottom;
            }
            StridedInterval::from_bounds(0, r_max - 1, 1)
        }
        CmpPredicate::UnsignedLe => StridedInterval::from_bounds(0, r_max, 1),
        CmpPredicate::UnsignedGt => {
            if r_min >= bitmask {
                return StridedInterval::Bottom;
            }
            StridedInterval::from_bounds(r_min + 1, bitmask, 1)
        }
        CmpPredicate::UnsignedGe => StridedInterval::from_bounds(r_min, bitmask, 1),
        CmpPredicate::SignedGe => {
            if r_min == r_max && r_min < sign_bit {
                StridedInterval::from_bounds(r_min, sign_bit - 1, 1)
            } else {
                return lhs;
            }
        }
        CmpPredicate::SignedGt => {
            if r_min == r_max && r_min + 1 < sign_bit {
                StridedInterval::from_bounds(r_min + 1, sign_bit - 1, 1)
            } else {
                return lhs;
            }
        }
        CmpPredicate::SignedLt => {
            if r_min == r_max
                && r_min < sign_bit
                && lhs.bounds().is_some_and(|(_, l_max, _)| l_max < sign_bit)
            {
                if r_min == 0 {
                    return StridedInterval::Bottom;
                }
                StridedInterval::from_bounds(0, r_min - 1, 1)
            } else {
                return lhs;
            }
        }
        CmpPredicate::SignedLe => {
            if r_min == r_max
                && r_min < sign_bit
                && lhs.bounds().is_some_and(|(_, l_max, _)| l_max < sign_bit)
            {
                StridedInterval::from_bounds(0, r_min, 1)
            } else {
                return lhs;
            }
        }
    };
    lhs.intersect(constraint)
}

fn solve_function_ai(
    function: &CfgFunction,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
) -> Option<FunctionAiSummary> {
    solve_function_ai_with_entry(
        function,
        decoded_by_fn,
        image,
        &AbstractState::entry(image.arch),
    )
}

#[allow(clippy::too_many_lines)]
fn solve_function_ai_with_entry(
    function: &CfgFunction,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
    initial_entry: &AbstractState,
) -> Option<FunctionAiSummary> {
    let entry = function.cfg.entry?;
    let decoded = decoded_by_fn.get(&function.address)?;
    let decoded_map: BTreeMap<u64, &DecodedInsn> =
        decoded.iter().map(|insn| (insn.address, insn)).collect();
    let bits = arch_bits(image.arch);
    let thresholds = collect_function_thresholds(decoded, bits);

    let mut entry_states: BTreeMap<NodeIndex, AbstractState> = BTreeMap::new();
    entry_states.insert(entry, initial_entry.clone());
    let mut visits: BTreeMap<NodeIndex, u32> = BTreeMap::new();
    let mut worklist = VecDeque::new();
    let mut queued = BTreeSet::new();
    worklist.push_back(entry);
    queued.insert(entry);

    while let Some(node) = worklist.pop_front() {
        queued.remove(&node);
        let visit = visits.entry(node).or_insert(0);
        if *visit >= MAX_VISITS_PER_BLOCK {
            continue;
        }
        *visit += 1;

        let Some(mut state) = entry_states.get(&node).cloned() else {
            continue;
        };
        let block = &function.cfg.graph[node];
        for insn in &block.instructions {
            if let Some(dec) = decoded_map.get(&insn.address) {
                transfer_instruction(image.arch, image, dec, &mut state);
            } else {
                // Unknown instruction decoding fallback: lose volatile state safely.
                state = AbstractState::entry(image.arch);
                state.regs.clear();
            }
        }
        let last_dec = block
            .instructions
            .last()
            .and_then(|insn| decoded_map.get(&insn.address).copied());

        for edge in function.cfg.graph.edges_directed(node, Direction::Outgoing) {
            let target = edge.target();
            let Some(edge_state) =
                refine_edge_state(image.arch, bits, last_dec, edge.weight().kind, &state)
            else {
                continue;
            };
            let changed = match entry_states.get(&target) {
                None => {
                    entry_states.insert(target, edge_state);
                    true
                }
                Some(prev) => {
                    let target_visits = visits.get(&target).copied().unwrap_or(0);
                    let next = if target_visits >= MAX_PRE_WIDEN_VISITS {
                        prev.widen_with_thresholds(&edge_state, image.arch, &thresholds)
                    } else {
                        prev.join(&edge_state, image.arch)
                    };
                    if &next == prev {
                        false
                    } else {
                        entry_states.insert(target, next);
                        true
                    }
                }
            };
            if changed && queued.insert(target) {
                worklist.push_back(target);
            }
        }
    }

    // Bounded narrowing passes: tighten widened post-fixpoint states using edge
    // refinement while remaining strictly sound.
    let ordered_nodes: Vec<NodeIndex> = function.cfg.blocks_by_address.values().copied().collect();
    for _ in 0..NARROWING_ROUNDS {
        let mut incoming_joined: BTreeMap<NodeIndex, AbstractState> = BTreeMap::new();
        incoming_joined.insert(entry, initial_entry.clone());
        for &node in &ordered_nodes {
            let Some(mut state) = entry_states.get(&node).cloned() else {
                continue;
            };
            let block = &function.cfg.graph[node];
            for insn in &block.instructions {
                if let Some(dec) = decoded_map.get(&insn.address) {
                    transfer_instruction(image.arch, image, dec, &mut state);
                } else {
                    state = AbstractState::entry(image.arch);
                    state.regs.clear();
                }
            }
            let last_dec = block
                .instructions
                .last()
                .and_then(|insn| decoded_map.get(&insn.address).copied());
            for edge in function.cfg.graph.edges_directed(node, Direction::Outgoing) {
                let target = edge.target();
                let Some(edge_state) =
                    refine_edge_state(image.arch, bits, last_dec, edge.weight().kind, &state)
                else {
                    continue;
                };
                incoming_joined
                    .entry(target)
                    .and_modify(|acc| *acc = acc.join(&edge_state, image.arch))
                    .or_insert(edge_state);
            }
        }
        let mut tightened = false;
        for (&node, joined_in) in &incoming_joined {
            if let Some(prev) = entry_states.get(&node) {
                let narrowed = prev.narrow(joined_in, image.arch);
                if &narrowed != prev {
                    entry_states.insert(node, narrowed);
                    tightened = true;
                }
            }
        }
        if !tightened {
            break;
        }
    }

    let min_sp_offset = entry_states
        .values()
        .filter_map(AbstractState::min_stack_offset)
        .min()
        .unwrap_or(0);

    Some(FunctionAiSummary {
        entry_states,
        min_sp_offset,
    })
}

fn discover_stack_top(image: &Image, board: Option<&BoardProfile>) -> Option<u64> {
    const STACK_SYMBOLS: &[&str] = &[
        "_stack_top",
        "__stack_top",
        "_estack",
        "__estack",
        "__initial_sp",
    ];
    for sym in &image.symbols {
        if STACK_SYMBOLS.iter().any(|name| sym.name == *name) && sym.canonical_address > 0 {
            return Some(sym.canonical_address & !0xf_u64);
        }
    }
    board.and_then(|profile| {
        profile
            .data_memory_regions()
            .iter()
            .filter(|region| matches!(region.kind_name(), "ram" | "tcm"))
            .filter_map(crate::board_profile::MemoryRegion::end)
            .max()
            .map(|end| end & !0xf_u64)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntrySpDepth {
    Unique(u64),
    Ambiguous,
}

fn return_address_push_bytes(arch: ArchKind) -> u64 {
    match arch {
        ArchKind::X86_64 => 8,
        ArchKind::Aarch64 | ArchKind::Riscv32 | ArchKind::Riscv64 => 0,
    }
}

const MAX_INTERPROC_ROUNDS: usize = 4;
const MAX_PROPAGATED_ARGS: usize = 6;

struct DirectCallGraph {
    call_edges: BTreeMap<FunctionId, Vec<(FunctionId, u64)>>,
    incoming_sites: BTreeMap<FunctionId, Vec<(FunctionId, u64)>>,
    site_is_tail: BTreeMap<(FunctionId, u64), bool>,
    external_or_root_ids: BTreeSet<FunctionId>,
}

#[allow(clippy::too_many_lines)]
fn collect_direct_call_graph(
    program: &ProgramCfg,
    image: &Image,
    explicit_root_addrs: &[u64],
) -> DirectCallGraph {
    let fn_by_addr: BTreeMap<u64, FunctionId> = program
        .functions
        .iter()
        .map(|f| (f.address, f.id.clone()))
        .collect();
    let mut seen = BTreeSet::new();
    let mut call_edges: BTreeMap<FunctionId, Vec<(FunctionId, u64)>> = BTreeMap::new();
    let mut incoming_sites: BTreeMap<FunctionId, Vec<(FunctionId, u64)>> = BTreeMap::new();
    let mut site_is_tail: BTreeMap<(FunctionId, u64), bool> = BTreeMap::new();
    let mut indirect_targets: BTreeSet<FunctionId> = BTreeSet::new();
    let mut address_taken: BTreeSet<u64> = program.pointer_roots.iter().copied().collect();

    for func in &program.functions {
        address_taken.extend(func.cfg.referenced_addresses.iter().copied());
        for &node in func.cfg.blocks_by_address.values() {
            for call in &func.cfg.graph[node].calls {
                let resolved_callee = call
                    .target_function
                    .clone()
                    .or_else(|| call.target.and_then(|addr| fn_by_addr.get(&addr).cloned()));
                let exact_single_target =
                    !call.unresolved && !call.heuristic && call.candidates.is_empty();
                if exact_single_target && let Some(callee) = resolved_callee {
                    if seen.insert((func.id.clone(), callee.clone(), call.site)) {
                        call_edges
                            .entry(func.id.clone())
                            .or_default()
                            .push((callee.clone(), call.site));
                        incoming_sites
                            .entry(callee)
                            .or_default()
                            .push((func.id.clone(), call.site));
                        site_is_tail.insert((func.id.clone(), call.site), call.tail);
                    }
                } else {
                    if let Some(callee) = resolved_callee {
                        indirect_targets.insert(callee);
                    }
                    for cand in &call.candidates {
                        address_taken.insert(cand.target);
                        if let Some(target_fn) = cand
                            .target_function
                            .clone()
                            .or_else(|| fn_by_addr.get(&cand.target).cloned())
                        {
                            indirect_targets.insert(target_fn);
                        }
                    }
                }
            }
        }
    }
    for edge in &program.calls {
        let exact_single_target = !edge.unresolved && !edge.heuristic && edge.candidates.is_empty();
        if exact_single_target && let Some(callee) = edge.callee.as_ref() {
            if seen.insert((edge.caller.clone(), callee.clone(), edge.site.get())) {
                call_edges
                    .entry(edge.caller.clone())
                    .or_default()
                    .push((callee.clone(), edge.site.get()));
                incoming_sites
                    .entry(callee.clone())
                    .or_default()
                    .push((edge.caller.clone(), edge.site.get()));
                site_is_tail
                    .entry((edge.caller.clone(), edge.site.get()))
                    .or_insert(edge.tail);
            }
        } else {
            if let Some(callee) = edge.callee.as_ref() {
                indirect_targets.insert(callee.clone());
            }
            for cand in &edge.candidates {
                indirect_targets.insert(cand.clone());
            }
        }
    }

    let explicit_set: BTreeSet<u64> = explicit_root_addrs.iter().copied().collect();
    let exported_global_addrs: BTreeSet<u64> = image
        .symbols
        .iter()
        .filter(|sym| sym.is_global && sym.canonical_address > 0)
        .map(|sym| sym.canonical_address)
        .collect();
    let mut external_or_root_ids: BTreeSet<FunctionId> =
        program.roots.iter().map(|r| r.function.clone()).collect();
    external_or_root_ids.extend(indirect_targets);
    for func in &program.functions {
        if explicit_set.contains(&func.address)
            || exported_global_addrs.contains(&func.address)
            || address_taken.contains(&func.address)
            || !incoming_sites.contains_key(&func.id)
        {
            external_or_root_ids.insert(func.id.clone());
        }
    }

    DirectCallGraph {
        call_edges,
        incoming_sites,
        site_is_tail,
        external_or_root_ids,
    }
}

#[allow(clippy::too_many_lines)]
fn compute_unique_entry_sp_offsets(
    program: &ProgramCfg,
    call_graph: &DirectCallGraph,
    summaries: &BTreeMap<FunctionId, FunctionAiSummary>,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
    stack_top: Option<u64>,
    explicit_root_addrs: &[u64],
) -> BTreeMap<FunctionId, u64> {
    let explicit_set: BTreeSet<u64> = explicit_root_addrs.iter().copied().collect();
    let mut root_ids: BTreeSet<FunctionId> =
        program.roots.iter().map(|r| r.function.clone()).collect();
    for func in &program.functions {
        if explicit_set.contains(&func.address) || !call_graph.incoming_sites.contains_key(&func.id)
        {
            root_ids.insert(func.id.clone());
        }
    }

    // Build pre-call SP offsets for every direct call site `(caller, site) -> caller_sp_delta`.
    let sp_reg = sp_register(image.arch);
    let mut call_sp_delta: BTreeMap<(FunctionId, u64), Option<u64>> = BTreeMap::new();
    for func in &program.functions {
        let Some(summary) = summaries.get(&func.id) else {
            continue;
        };
        let Some(decoded) = decoded_by_fn.get(&func.address) else {
            continue;
        };
        let decoded_map: BTreeMap<u64, &DecodedInsn> =
            decoded.iter().map(|insn| (insn.address, insn)).collect();
        for &node in func.cfg.blocks_by_address.values() {
            let Some(mut state) = summary.entry_states.get(&node).cloned() else {
                continue;
            };
            for insn in &func.cfg.graph[node].instructions {
                if let Some(&is_tail) = call_graph
                    .site_is_tail
                    .get(&(func.id.clone(), insn.address))
                {
                    let extra = if is_tail {
                        0
                    } else {
                        return_address_push_bytes(image.arch)
                    };
                    let delta = sp_depth_bytes(state.reg(image.arch, sp_reg), stack_top)
                        .map(|d| d.saturating_add(extra));
                    call_sp_delta.insert((func.id.clone(), insn.address), delta);
                }
                if let Some(dec) = decoded_map.get(&insn.address) {
                    transfer_instruction(image.arch, image, dec, &mut state);
                }
            }
        }
    }

    let mut depths: BTreeMap<FunctionId, EntrySpDepth> = BTreeMap::new();
    let mut queue = VecDeque::new();
    for root in &root_ids {
        depths.insert(root.clone(), EntrySpDepth::Unique(0));
        queue.push_back(root.clone());
    }

    let mut relax_steps = 0_usize;
    let max_steps = program.functions.len().saturating_mul(16).max(64);
    while let Some(caller) = queue.pop_front() {
        relax_steps += 1;
        if relax_steps > max_steps {
            break;
        }
        let caller_depth = depths.get(&caller).copied();
        let Some(callees) = call_graph.call_edges.get(&caller) else {
            continue;
        };
        for (callee, site) in callees {
            let edge_delta = call_sp_delta
                .get(&(caller.clone(), *site))
                .copied()
                .flatten();
            let candidate = match (caller_depth, edge_delta) {
                (Some(EntrySpDepth::Unique(base)), Some(delta)) => {
                    EntrySpDepth::Unique(base.saturating_add(delta))
                }
                _ => EntrySpDepth::Ambiguous,
            };
            let updated = match depths.get(callee).copied() {
                None => {
                    depths.insert(callee.clone(), candidate);
                    true
                }
                Some(EntrySpDepth::Unique(existing)) => match candidate {
                    EntrySpDepth::Unique(next) if existing == next => false,
                    _ => {
                        depths.insert(callee.clone(), EntrySpDepth::Ambiguous);
                        true
                    }
                },
                Some(EntrySpDepth::Ambiguous) => false,
            };
            if updated {
                queue.push_back(callee.clone());
            }
        }
    }

    depths
        .into_iter()
        .filter_map(|(id, depth)| match depth {
            EntrySpDepth::Unique(d) => Some((id, d)),
            EntrySpDepth::Ambiguous => None,
        })
        .collect()
}

fn collect_pre_call_arg_states(
    program: &ProgramCfg,
    call_graph: &DirectCallGraph,
    summaries: &BTreeMap<FunctionId, FunctionAiSummary>,
    entry_depths: &BTreeMap<FunctionId, u64>,
    stack_top: Option<u64>,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
) -> BTreeMap<(FunctionId, u64), Vec<(RegId, AbstractValue)>> {
    let ptr_mask = mask_for_bits(arch_bits(image.arch));
    let arg_regs: Vec<RegId> = (0..MAX_PROPAGATED_ARGS)
        .filter_map(|idx| argument_register(image.arch, idx))
        .collect();
    let per_fn = crate::parallel::map_slice(&program.functions, |func| {
        let mut local = Vec::new();
        let Some(summary) = summaries.get(&func.id) else {
            return local;
        };
        let Some(decoded) = decoded_by_fn.get(&func.address) else {
            return local;
        };
        let decoded_map: BTreeMap<u64, &DecodedInsn> =
            decoded.iter().map(|insn| (insn.address, insn)).collect();
        let caller_sp = stack_top.and_then(|top| {
            entry_depths
                .get(&func.id)
                .and_then(|offset| top.checked_sub(*offset))
        });

        for &node in func.cfg.blocks_by_address.values() {
            let Some(mut state) = summary.entry_states.get(&node).cloned() else {
                continue;
            };
            for insn in &func.cfg.graph[node].instructions {
                if call_graph
                    .site_is_tail
                    .contains_key(&(func.id.clone(), insn.address))
                {
                    let mut args = Vec::with_capacity(arg_regs.len());
                    for &reg in &arg_regs {
                        let val = match state.reg(image.arch, reg) {
                            AbstractValue::StackRelative(SignedStridedInterval::Const(off)) => {
                                if let Some(sp) = caller_sp {
                                    let addr = sp.wrapping_add_signed(off) & ptr_mask;
                                    if addr != 0 {
                                        AbstractValue::Absolute(StridedInterval::Const(addr))
                                    } else {
                                        AbstractValue::Top
                                    }
                                } else {
                                    AbstractValue::Top
                                }
                            }
                            AbstractValue::Absolute(si) => AbstractValue::Absolute(si),
                            _ => AbstractValue::Top,
                        };
                        args.push((reg, val));
                    }
                    local.push(((func.id.clone(), insn.address), args));
                }
                if let Some(dec) = decoded_map.get(&insn.address) {
                    transfer_instruction(image.arch, image, dec, &mut state);
                }
            }
        }
        local
    });
    per_fn.into_iter().flatten().collect()
}

fn propagate_interprocedural_summaries(
    program: &ProgramCfg,
    call_graph: &DirectCallGraph,
    entry_depths: &BTreeMap<FunctionId, u64>,
    stack_top: Option<u64>,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
    summaries: &mut BTreeMap<FunctionId, FunctionAiSummary>,
) {
    let mut applied_entries: BTreeMap<FunctionId, AbstractState> = BTreeMap::new();
    for _ in 0..MAX_INTERPROC_ROUNDS {
        let pre_call_args = collect_pre_call_arg_states(
            program,
            call_graph,
            summaries,
            entry_depths,
            stack_top,
            decoded_by_fn,
            image,
        );
        let mut to_recompute: Vec<(usize, AbstractState)> = Vec::new();
        for (idx, func) in program.functions.iter().enumerate() {
            if func.cfg.blocks_by_address.is_empty()
                || call_graph.external_or_root_ids.contains(&func.id)
            {
                continue;
            }
            let Some(sites) = call_graph.incoming_sites.get(&func.id) else {
                continue;
            };
            if sites.is_empty() {
                continue;
            }
            let mut joined_args: BTreeMap<u16, AbstractValue> = BTreeMap::new();
            let mut valid_all_sites = true;
            for (site_idx, site_key) in sites.iter().enumerate() {
                let Some(args) = pre_call_args.get(site_key) else {
                    valid_all_sites = false;
                    break;
                };
                for &(reg, val) in args {
                    let norm = normalize_register(image.arch, reg).0;
                    if site_idx == 0 {
                        joined_args.insert(norm, val);
                    } else {
                        let cur = joined_args
                            .get(&norm)
                            .copied()
                            .unwrap_or(AbstractValue::Top);
                        joined_args.insert(norm, cur.join(val));
                    }
                }
            }
            if !valid_all_sites {
                continue;
            }
            let mut next_entry = AbstractState::entry(image.arch);
            let mut any_non_top = false;
            for (raw_reg, val) in joined_args {
                if val != AbstractValue::Top {
                    next_entry.set_reg(image.arch, RegId(raw_reg), val);
                    any_non_top = true;
                }
            }
            if !any_non_top {
                continue;
            }
            if applied_entries.get(&func.id) != Some(&next_entry) {
                applied_entries.insert(func.id.clone(), next_entry.clone());
                to_recompute.push((idx, next_entry));
            }
        }
        if to_recompute.is_empty() {
            break;
        }
        let recomputed = crate::parallel::map_slice(&to_recompute, |(idx, entry_state)| {
            let func = &program.functions[*idx];
            solve_function_ai_with_entry(func, decoded_by_fn, image, entry_state)
                .map(|summary| (func.id.clone(), summary))
        });
        for (id, summary) in recomputed.into_iter().flatten() {
            summaries.insert(id, summary);
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FunctionStackProfile {
    /// Maximum local stack depth observed in bytes (below function entry SP).
    pub(crate) local_max_bytes: u64,
    /// True if SP ever becomes unresolvable / unbounded along a reachable block.
    pub(crate) sp_unbounded: bool,
    /// Maximum pre-call SP depth observed at each call site address, or `None` if unbounded.
    pub(crate) call_site_depths: BTreeMap<u64, Option<u64>>,
}

fn sp_depth_bytes(value: AbstractValue, stack_top: Option<u64>) -> Option<u64> {
    match value {
        AbstractValue::StackRelative(SignedStridedInterval::Const(off)) => {
            u64::try_from((-off).max(0)).ok()
        }
        AbstractValue::StackRelative(SignedStridedInterval::Strided { min, .. }) => {
            u64::try_from((-min).max(0)).ok()
        }
        AbstractValue::Absolute(StridedInterval::Const(addr)) => {
            stack_top.and_then(|top| top.checked_sub(addr).filter(|delta| *delta <= 1024 * 1024))
        }
        _ => None,
    }
}

/// Collects per-function local stack usage bounds and pre-call stack depths
/// across all reachable basic blocks.
pub(crate) fn collect_function_stack_profiles(
    program: &ProgramCfg,
    image: &Image,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
) -> BTreeMap<FunctionId, FunctionStackProfile> {
    let sp_reg = sp_register(image.arch);
    let stack_top = discover_stack_top(image, None);
    let mut profiles = BTreeMap::new();

    let computed = crate::parallel::map_slice(&program.functions, |func| {
        if func.cfg.blocks_by_address.is_empty() {
            return None;
        }
        let summary = solve_function_ai(func, decoded_by_fn, image)?;
        let decoded = decoded_by_fn.get(&func.address)?;
        let decoded_map: BTreeMap<u64, &DecodedInsn> =
            decoded.iter().map(|insn| (insn.address, insn)).collect();

        let mut profile = FunctionStackProfile::default();
        for &node in func.cfg.blocks_by_address.values() {
            let Some(mut state) = summary.entry_states.get(&node).cloned() else {
                continue;
            };
            match sp_depth_bytes(state.reg(image.arch, sp_reg), stack_top) {
                Some(depth) => profile.local_max_bytes = profile.local_max_bytes.max(depth),
                None => profile.sp_unbounded = true,
            }

            for insn in &func.cfg.graph[node].instructions {
                let pre_depth = sp_depth_bytes(state.reg(image.arch, sp_reg), stack_top);
                if insn.is_call {
                    profile
                        .call_site_depths
                        .entry(insn.address)
                        .and_modify(|existing| match (*existing, pre_depth) {
                            (Some(a), Some(b)) => *existing = Some(a.max(b)),
                            _ => *existing = None,
                        })
                        .or_insert(pre_depth);
                }

                if insn.is_return {
                    // `ret` exits this function frame (on x86-64 Capstone lists `RSP`
                    // in `regs_write` for the return-address pop, which would
                    // otherwise clobber post-instruction SP to `Top`).
                    break;
                }

                if let Some(dec) = decoded_map.get(&insn.address) {
                    transfer_instruction(image.arch, image, dec, &mut state);
                } else {
                    state.set_reg(image.arch, sp_reg, AbstractValue::Top);
                }

                match sp_depth_bytes(state.reg(image.arch, sp_reg), stack_top) {
                    Some(depth) => profile.local_max_bytes = profile.local_max_bytes.max(depth),
                    None => profile.sp_unbounded = true,
                }
            }
        }
        Some((func.id.clone(), profile))
    });
    for (id, profile) in computed.into_iter().flatten() {
        profiles.insert(id, profile);
    }

    profiles
}

/// Runs interprocedural binary value/stack-frame abstract interpretation over
/// `program`, resolves stack-slot and pointer/argument-derived memory accesses
/// before `dcache` and `data_memory`, and returns the converged summaries for
/// downstream dead-branch pruning.
pub(crate) fn analyze_and_resolve_memory(
    program: &mut ProgramCfg,
    image: &Image,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    board: Option<&BoardProfile>,
    explicit_root_addrs: &[u64],
) -> ProgramAiSummaries {
    let solved = crate::parallel::map_slice(&program.functions, |func| {
        solve_function_ai(func, decoded_by_fn, image).map(|summary| (func.id.clone(), summary))
    });
    let mut summaries = BTreeMap::new();
    for (id, summary) in solved.into_iter().flatten() {
        summaries.insert(id, summary);
    }

    let stack_top = discover_stack_top(image, board);
    let call_graph = collect_direct_call_graph(program, image, explicit_root_addrs);
    let entry_depths = compute_unique_entry_sp_offsets(
        program,
        &call_graph,
        &summaries,
        decoded_by_fn,
        image,
        stack_top,
        explicit_root_addrs,
    );
    propagate_interprocedural_summaries(
        program,
        &call_graph,
        &entry_depths,
        stack_top,
        decoded_by_fn,
        image,
        &mut summaries,
    );
    let ram_regions: Vec<_> = board
        .map(|profile| {
            profile
                .data_memory_regions()
                .iter()
                .filter(|r| matches!(r.kind_name(), "ram" | "tcm"))
                .collect()
        })
        .unwrap_or_default();
    let ptr_mask = mask_for_bits(arch_bits(image.arch));

    for func in &mut program.functions {
        resolve_function_memory_accesses(
            func,
            &summaries,
            &entry_depths,
            stack_top,
            decoded_by_fn,
            image,
            &ram_regions,
            ptr_mask,
        );
    }
    ProgramAiSummaries { summaries }
}

#[allow(clippy::too_many_arguments)]
fn resolve_function_memory_accesses(
    func: &mut crate::cfg::CfgFunction,
    summaries: &BTreeMap<FunctionId, FunctionAiSummary>,
    entry_depths: &BTreeMap<FunctionId, u64>,
    stack_top: Option<u64>,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    image: &Image,
    ram_regions: &[&crate::board_profile::MemoryRegion],
    ptr_mask: u64,
) {
    let Some(summary) = summaries.get(&func.id) else {
        return;
    };
    let Some(decoded) = decoded_by_fn.get(&func.address) else {
        return;
    };
    let decoded_map: BTreeMap<u64, &DecodedInsn> =
        decoded.iter().map(|insn| (insn.address, insn)).collect();
    let entry_sp = stack_top.and_then(|top| {
        entry_depths
            .get(&func.id)
            .and_then(|offset| top.checked_sub(*offset))
    });

    let nodes: Vec<NodeIndex> = func.cfg.blocks_by_address.values().copied().collect();
    for node in nodes {
        let Some(mut state) = summary.entry_states.get(&node).cloned() else {
            continue;
        };
        for insn in &mut func.cfg.graph[node].instructions {
            for access in &mut insn.memory_accesses {
                if access.address.is_some() || access.index.is_some() {
                    continue;
                }
                let Some(base_name) = access.base.as_deref() else {
                    continue;
                };
                let Some(dec) = decoded_map.get(&insn.address) else {
                    continue;
                };
                let Some(base_reg) = find_decoded_base_reg(image.arch, dec, access, base_name)
                else {
                    continue;
                };
                match state.reg(image.arch, base_reg) {
                    AbstractValue::StackRelative(SignedStridedInterval::Const(off)) => {
                        if let Some(sp) = entry_sp {
                            let resolved =
                                sp.wrapping_add_signed(off).wrapping_add_signed(access.disp)
                                    & ptr_mask;
                            let in_ram = ram_regions.is_empty()
                                || ram_regions.iter().any(|r| r.contains(resolved));
                            if in_ram && resolved != 0 {
                                access.address = Some(Addr::new(resolved));
                                access.resolution = CfgMemoryResolution::Stack;
                            }
                        }
                    }
                    AbstractValue::Absolute(StridedInterval::Const(base_val)) => {
                        let resolved = base_val.wrapping_add_signed(access.disp) & ptr_mask;
                        if resolved != 0 {
                            let near_stack = stack_top.is_some_and(|top| {
                                top.checked_sub(resolved)
                                    .is_some_and(|delta| delta <= 1024 * 1024)
                            });
                            access.address = Some(Addr::new(resolved));
                            access.resolution = if near_stack {
                                CfgMemoryResolution::Stack
                            } else {
                                CfgMemoryResolution::Register
                            };
                        }
                    }
                    _ => {}
                }
            }
            if let Some(dec) = decoded_map.get(&insn.address) {
                transfer_instruction(image.arch, image, dec, &mut state);
            }
        }
    }
}

fn find_decoded_base_reg(
    arch: ArchKind,
    dec: &DecodedInsn,
    access: &crate::cfg::CfgMemoryAccess,
    base_name: &str,
) -> Option<RegId> {
    if dec.memory_accesses.len() == 1 {
        return dec.memory_accesses[0].base;
    }
    let want_kind = match access.kind {
        crate::cfg::CfgMemoryAccessKind::Read => crate::arch::MemoryAccessKind::Read,
        crate::cfg::CfgMemoryAccessKind::Write => crate::arch::MemoryAccessKind::Write,
        crate::cfg::CfgMemoryAccessKind::ReadWrite => crate::arch::MemoryAccessKind::ReadWrite,
    };
    dec.memory_accesses
        .iter()
        .find(|cand| {
            cand.kind == want_kind
                && cand.disp == access.disp
                && u32::from(cand.width.max(1)) == access.width
        })
        .and_then(|cand| cand.base)
        .or_else(|| (base_name == "sp" || base_name == "rsp").then(|| sp_register(arch)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpPredicate {
    Eq,
    Ne,
    SignedLt,
    SignedLe,
    SignedGt,
    SignedGe,
    UnsignedLt,
    UnsignedLe,
    UnsignedGt,
    UnsignedGe,
}

impl CmpPredicate {
    const fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::SignedLt => Self::SignedGe,
            Self::SignedLe => Self::SignedGt,
            Self::SignedGt => Self::SignedLe,
            Self::SignedGe => Self::SignedLt,
            Self::UnsignedLt => Self::UnsignedGe,
            Self::UnsignedLe => Self::UnsignedGt,
            Self::UnsignedGt => Self::UnsignedLe,
            Self::UnsignedGe => Self::UnsignedLt,
        }
    }

    const fn reverse(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::SignedLt => Self::SignedGt,
            Self::SignedLe => Self::SignedGe,
            Self::SignedGt => Self::SignedLt,
            Self::SignedGe => Self::SignedLe,
            Self::UnsignedLt => Self::UnsignedGt,
            Self::UnsignedLe => Self::UnsignedGe,
            Self::UnsignedGt => Self::UnsignedLt,
            Self::UnsignedGe => Self::UnsignedLe,
        }
    }
}

#[must_use]
fn decode_branch_predicate(
    arch: ArchKind,
    mnemonic: &str,
    eq_ne_only: bool,
) -> Option<CmpPredicate> {
    let lower = mnemonic.to_ascii_lowercase();
    match arch {
        ArchKind::Riscv32 | ArchKind::Riscv64 => {
            let m = lower.strip_prefix("c.").unwrap_or(&lower);
            match m {
                "beq" | "beqz" => Some(CmpPredicate::Eq),
                "bne" | "bnez" => Some(CmpPredicate::Ne),
                "blt" | "bltz" => Some(CmpPredicate::SignedLt),
                "bge" | "bgez" => Some(CmpPredicate::SignedGe),
                "bltu" => Some(CmpPredicate::UnsignedLt),
                "bgeu" => Some(CmpPredicate::UnsignedGe),
                _ => None,
            }
        }
        ArchKind::Aarch64 => {
            if let Some(cond) = lower.strip_prefix("b.") {
                return match cond {
                    "eq" => Some(CmpPredicate::Eq),
                    "ne" => Some(CmpPredicate::Ne),
                    "lt" if !eq_ne_only => Some(CmpPredicate::SignedLt),
                    "le" if !eq_ne_only => Some(CmpPredicate::SignedLe),
                    "gt" if !eq_ne_only => Some(CmpPredicate::SignedGt),
                    "ge" if !eq_ne_only => Some(CmpPredicate::SignedGe),
                    "lo" | "cc" if !eq_ne_only => Some(CmpPredicate::UnsignedLt),
                    "ls" if !eq_ne_only => Some(CmpPredicate::UnsignedLe),
                    "hi" if !eq_ne_only => Some(CmpPredicate::UnsignedGt),
                    "hs" | "cs" if !eq_ne_only => Some(CmpPredicate::UnsignedGe),
                    _ => None,
                };
            }
            match lower.as_str() {
                "cbz" => Some(CmpPredicate::Eq),
                "cbnz" => Some(CmpPredicate::Ne),
                _ => None,
            }
        }
        ArchKind::X86_64 => match lower.as_str() {
            "je" | "jz" => Some(CmpPredicate::Eq),
            "jne" | "jnz" => Some(CmpPredicate::Ne),
            "jl" | "jnge" if !eq_ne_only => Some(CmpPredicate::SignedLt),
            "jle" | "jng" if !eq_ne_only => Some(CmpPredicate::SignedLe),
            "jg" | "jnle" if !eq_ne_only => Some(CmpPredicate::SignedGt),
            "jge" | "jnl" if !eq_ne_only => Some(CmpPredicate::SignedGe),
            "jb" | "jnae" | "jc" if !eq_ne_only => Some(CmpPredicate::UnsignedLt),
            "jbe" | "jna" if !eq_ne_only => Some(CmpPredicate::UnsignedLe),
            "ja" | "jnbe" if !eq_ne_only => Some(CmpPredicate::UnsignedGt),
            "jae" | "jnb" | "jnc" if !eq_ne_only => Some(CmpPredicate::UnsignedGe),
            _ => None,
        },
    }
}

#[allow(clippy::too_many_lines)]
fn eval_interval_predicate(
    left: StridedInterval,
    right: StridedInterval,
    pred: CmpPredicate,
    bits: u8,
) -> Option<bool> {
    let (a_min, a_max, _) = left.bounds()?;
    let (b_min, b_max, _) = right.bounds()?;
    let sign_bit = 1_u64 << (bits.saturating_sub(1));
    let as_signed = |v: u64| -> i64 {
        if bits < 64 && (v & sign_bit) != 0 {
            let ext = v | !mask_for_bits(bits);
            i64::from_ne_bytes(ext.to_ne_bytes())
        } else {
            i64::from_ne_bytes(v.to_ne_bytes())
        }
    };

    match pred {
        CmpPredicate::Eq => {
            if a_max < b_min || b_max < a_min {
                Some(false)
            } else if a_min == a_max && b_min == b_max && a_min == b_min {
                Some(true)
            } else {
                None
            }
        }
        CmpPredicate::Ne => {
            if a_max < b_min || b_max < a_min {
                Some(true)
            } else if a_min == a_max && b_min == b_max && a_min == b_min {
                Some(false)
            } else {
                None
            }
        }
        CmpPredicate::UnsignedLt => {
            if a_max < b_min {
                Some(true)
            } else if a_min >= b_max {
                Some(false)
            } else {
                None
            }
        }
        CmpPredicate::UnsignedLe => {
            if a_max <= b_min {
                Some(true)
            } else if a_min > b_max {
                Some(false)
            } else {
                None
            }
        }
        CmpPredicate::UnsignedGt => {
            if a_min > b_max {
                Some(true)
            } else if a_max <= b_min {
                Some(false)
            } else {
                None
            }
        }
        CmpPredicate::UnsignedGe => {
            if a_min >= b_max {
                Some(true)
            } else if a_max < b_min {
                Some(false)
            } else {
                None
            }
        }
        CmpPredicate::SignedLt
        | CmpPredicate::SignedLe
        | CmpPredicate::SignedGt
        | CmpPredicate::SignedGe => {
            // Only convert non-wrapping intervals where min and max keep sign order.
            let lhs_min = as_signed(a_min);
            let lhs_max = as_signed(a_max);
            let rhs_min = as_signed(b_min);
            let rhs_max = as_signed(b_max);
            if lhs_min > lhs_max || rhs_min > rhs_max {
                return None;
            }
            match pred {
                CmpPredicate::SignedLt => {
                    if lhs_max < rhs_min {
                        Some(true)
                    } else if lhs_min >= rhs_max {
                        Some(false)
                    } else {
                        None
                    }
                }
                CmpPredicate::SignedLe => {
                    if lhs_max <= rhs_min {
                        Some(true)
                    } else if lhs_min > rhs_max {
                        Some(false)
                    } else {
                        None
                    }
                }
                CmpPredicate::SignedGt => {
                    if lhs_min > rhs_max {
                        Some(true)
                    } else if lhs_max <= rhs_min {
                        Some(false)
                    } else {
                        None
                    }
                }
                CmpPredicate::SignedGe => {
                    if lhs_min >= rhs_max {
                        Some(true)
                    } else if lhs_max < rhs_min {
                        Some(false)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
    }
}

/// Evaluates conditional branches against converged abstract states and returns
/// dead-branch facts (`max_count = 0` on the unreachable outcome).
#[allow(clippy::too_many_lines)]
pub(crate) fn infer_dead_branches(
    program: &ProgramCfg,
    image: &Image,
    decoded_by_fn: &BTreeMap<u64, Vec<DecodedInsn>>,
    precomputed: Option<&ProgramAiSummaries>,
) -> Vec<InferredBranchFact> {
    let bits = arch_bits(image.arch);
    let per_fn = crate::parallel::map_slice(&program.functions, |func| {
        let mut local = Vec::new();
        let owned_summary;
        let summary =
            if let Some(cached) = precomputed.and_then(|cache| cache.summaries.get(&func.id)) {
                cached
            } else {
                let Some(solved) = solve_function_ai(func, decoded_by_fn, image) else {
                    return local;
                };
                owned_summary = solved;
                &owned_summary
            };
        let Some(decoded) = decoded_by_fn.get(&func.address) else {
            return local;
        };
        let decoded_map: BTreeMap<u64, &DecodedInsn> =
            decoded.iter().map(|insn| (insn.address, insn)).collect();

        for &node in func.cfg.blocks_by_address.values() {
            let block = &func.cfg.graph[node];
            if block.terminator != CfgTerminator::Branch {
                continue;
            }
            let has_taken = func
                .cfg
                .graph
                .edges_directed(node, Direction::Outgoing)
                .any(|e| e.weight().kind == CfgEdgeKind::Branch);
            let has_fallthrough = func
                .cfg
                .graph
                .edges_directed(node, Direction::Outgoing)
                .any(|e| e.weight().kind == CfgEdgeKind::Fallthrough);
            if !has_taken || !has_fallthrough {
                continue;
            }

            let Some(last_insn) = block.instructions.last() else {
                continue;
            };
            let Some(dec_branch) = decoded_map.get(&last_insn.address) else {
                continue;
            };
            if !dec_branch.is_conditional || !dec_branch.is_jump {
                continue;
            }

            let Some(mut state) = summary.entry_states.get(&node).cloned() else {
                continue;
            };
            for insn in &block.instructions[..block.instructions.len().saturating_sub(1)] {
                if let Some(dec) = decoded_map.get(&insn.address) {
                    transfer_instruction(image.arch, image, dec, &mut state);
                }
            }

            let decision = match image.arch {
                ArchKind::Riscv32 | ArchKind::Riscv64 => {
                    let Some(pred) =
                        decode_branch_predicate(image.arch, &dec_branch.mnemonic, false)
                    else {
                        continue;
                    };
                    if let Some((lhs, rhs)) = dec_branch.branch_registers {
                        if let (AbstractValue::Absolute(l), AbstractValue::Absolute(r)) =
                            (state.reg(image.arch, lhs), state.reg(image.arch, rhs))
                        {
                            eval_interval_predicate(l, r, pred, bits)
                        } else {
                            None
                        }
                    } else if dec_branch.regs_read.len() == 1 {
                        let reg = dec_branch.regs_read[0];
                        if let AbstractValue::Absolute(l) = state.reg(image.arch, reg) {
                            eval_interval_predicate(l, StridedInterval::Const(0), pred, bits)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                ArchKind::Aarch64 | ArchKind::X86_64 => {
                    let lower_m = dec_branch.mnemonic.to_ascii_lowercase();
                    if matches!(lower_m.as_str(), "cbz" | "cbnz") {
                        let Some(reg) = dec_branch.regs_read.first().copied() else {
                            continue;
                        };
                        let Some(pred) = decode_branch_predicate(image.arch, &lower_m, false)
                        else {
                            continue;
                        };
                        if let AbstractValue::Absolute(l) = state.reg(image.arch, reg) {
                            eval_interval_predicate(l, StridedInterval::Const(0), pred, bits)
                        } else {
                            None
                        }
                    } else if let Some(cmp) = state.last_cmp {
                        let Some(pred) =
                            decode_branch_predicate(image.arch, &lower_m, cmp.eq_ne_only)
                        else {
                            continue;
                        };
                        if let (AbstractValue::Absolute(l), AbstractValue::Absolute(r)) =
                            (cmp.left, cmp.right)
                        {
                            eval_interval_predicate(l, r, pred, bits)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };

            let Some(always_taken) = decision else {
                continue;
            };
            let dead_outcome = if always_taken {
                BranchOutcome::NotTaken
            } else {
                BranchOutcome::Taken
            };
            local.push(InferredBranchFact {
                function: func.id.clone(),
                block: block.id.clone(),
                site: dec_branch.address,
                outcome: dead_outcome,
                detail: format!(
                    "value-ai proved branch at 0x{:x} ({}) is always {}",
                    dec_branch.address,
                    dec_branch.mnemonic,
                    if always_taken { "taken" } else { "not-taken" }
                ),
            });
        }
        local
    });

    per_fn.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::{
        AbstractState, AbstractValue, CmpPredicate, SignedStridedInterval, StridedInterval,
        eval_interval_predicate,
    };
    use crate::loader::ArchKind;

    #[test]
    fn strided_interval_arithmetic_and_bitmask_preserve_soundness() {
        let a = StridedInterval::from_bounds(0, 12, 4);
        assert_eq!(
            a.add_const(4, 64),
            StridedInterval::Strided {
                min: 4,
                max: 16,
                stride: 4
            }
        );
        let masked = StridedInterval::Top.bitand_const(3, 64);
        assert_eq!(
            masked,
            StridedInterval::Strided {
                min: 0,
                max: 3,
                stride: 1
            }
        );
        // `idx & 3` < 8 is always true; >= 8 is always false.
        assert_eq!(
            eval_interval_predicate(
                masked,
                StridedInterval::Const(8),
                CmpPredicate::UnsignedLt,
                64
            ),
            Some(true)
        );
        assert_eq!(
            eval_interval_predicate(
                masked,
                StridedInterval::Const(8),
                CmpPredicate::UnsignedGe,
                64
            ),
            Some(false)
        );
        assert_eq!(
            eval_interval_predicate(
                masked,
                StridedInterval::Const(2),
                CmpPredicate::UnsignedLt,
                64
            ),
            None
        );
    }

    #[test]
    fn signed_stack_interval_tracks_frame_offsets_and_widens_cleanly() {
        let s0 = SignedStridedInterval::Const(0);
        let s1 = s0.add_const(-32);
        assert_eq!(s1, SignedStridedInterval::Const(-32));
        let joined = s0.join(s1);
        assert_eq!(
            joined,
            SignedStridedInterval::Strided {
                min: -32,
                max: 0,
                stride: 32
            }
        );
        // Widening a downward growing loop pointer converges to Top.
        assert_eq!(joined.widen(s1.add_const(-32)), SignedStridedInterval::Top);
    }

    #[test]
    fn abstract_state_entry_initializes_sp_and_rv_zero() {
        let rv = AbstractState::entry(ArchKind::Riscv64);
        let sp = super::sp_register(ArchKind::Riscv64);
        let zero = super::zero_register(ArchKind::Riscv64).unwrap();
        assert_eq!(
            rv.reg(ArchKind::Riscv64, sp),
            AbstractValue::StackRelative(SignedStridedInterval::Const(0))
        );
        assert_eq!(
            rv.reg(ArchKind::Riscv64, zero),
            AbstractValue::Absolute(StridedInterval::Const(0))
        );
    }

    #[test]
    fn threshold_widening_narrowing_and_predicate_refinement() {
        let thresholds = [0_u64, 1, 7, 8, 9, 15, 16];
        let a = StridedInterval::Const(0);
        let b = StridedInterval::Const(1);
        let widened = a.widen_with_thresholds(b, &thresholds);
        assert_eq!(widened, StridedInterval::from_bounds(0, 1, 1));
        let widened2 = widened.widen_with_thresholds(StridedInterval::Const(2), &thresholds);
        // Snaps to threshold 7 instead of Top!
        assert_eq!(widened2, StridedInterval::from_bounds(0, 7, 1));

        // Edge refinement on unsigned `x < 8` refines `Top` to `[0, 7]`.
        let refined = super::refine_interval_by_predicate(
            StridedInterval::Top,
            StridedInterval::Const(8),
            CmpPredicate::UnsignedLt,
            64,
        );
        assert_eq!(refined, StridedInterval::from_bounds(0, 7, 1));

        // Subsequent check `x >= 8` on `[0, 7]` evaluates to Bottom (infeasible)!
        let impossible = super::refine_interval_by_predicate(
            refined,
            StridedInterval::Const(8),
            CmpPredicate::UnsignedGe,
            64,
        );
        assert_eq!(impossible, StridedInterval::Bottom);

        // Narrowing tightens `Top` down to refined interval.
        assert_eq!(StridedInterval::Top.narrow(refined), refined);
    }

    #[test]
    fn shift_right_and_bitfield_extract_narrow_top_and_preserve_signs() {
        // Logical right shift narrows `Top` (64-bit) by 61 into `[0, 7]`.
        assert_eq!(
            StridedInterval::Top.lshr(61, 64),
            StridedInterval::from_bounds(0, 7, 1)
        );
        // Unsigned bitfield extract `[4..7)` narrows `Top` to `[0, 7]`.
        assert_eq!(
            StridedInterval::Top.bitfield_extract(4, 3, false, 64),
            StridedInterval::from_bounds(0, 7, 1)
        );
        // Signed 8-bit extract sign-extends `0xfe` -> `-2` (`0xffff_ffff_ffff_fffe`).
        assert_eq!(
            StridedInterval::Const(0x1fe).bitfield_extract(0, 8, true, 64),
            StridedInterval::Const((-2_i64).cast_unsigned())
        );
        // Arithmetic shift right of negative 64-bit value preserves sign bits.
        assert_eq!(
            StridedInterval::Const((-16_i64).cast_unsigned()).ashr(2, 64),
            StridedInterval::Const((-4_i64).cast_unsigned())
        );
    }
}
