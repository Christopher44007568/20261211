use std::cmp::Ordering;

use super::Slot;
use crate::PointId;

pub(super) const MAX_X_BLOCK: usize = 512;
pub(super) const MIN_X_BLOCK: usize = 64;
pub(super) const MERGE_X_LIMIT: usize = 640;

pub(super) const MAX_ID_BLOCK: usize = 512;
pub(super) const MIN_ID_BLOCK: usize = 64;
pub(super) const MERGE_ID_LIMIT: usize = 640;

#[inline]
fn key_x(arena: &[Slot], slot: u32) -> (f64, PointId) {
    let slot = &arena[slot as usize];
    (slot.x, slot.id)
}

#[inline]
fn key_y(arena: &[Slot], slot: u32) -> (f64, PointId) {
    let slot = &arena[slot as usize];
    (slot.y, slot.id)
}

#[inline]
fn cmp_key(a: (f64, PointId), b: (f64, PointId)) -> Ordering {
    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
}

#[derive(Clone, Debug, Default)]
pub(super) struct XBlock {
    pub(super) slots: Vec<u32>,
    pub(super) y_order: Vec<u32>,
}

impl XBlock {
    pub(super) fn from_slot(slot: u32) -> Self {
        Self {
            slots: vec![slot],
            y_order: vec![slot],
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(super) fn last(&self, arena: &[Slot]) -> (f64, PointId) {
        key_x(arena, *self.slots.last().expect("empty x block"))
    }

    pub(super) fn insert(&mut self, arena: &[Slot], slot: u32) {
        let key = key_x(arena, slot);
        let pos = self
            .slots
            .partition_point(|&other| cmp_key(key_x(arena, other), key) == Ordering::Less);
        self.slots.insert(pos, slot);

        let y_key = key_y(arena, slot);
        let y_pos = self
            .y_order
            .partition_point(|&other| cmp_key(key_y(arena, other), y_key) == Ordering::Less);
        self.y_order.insert(y_pos, slot);
    }

    pub(super) fn remove(&mut self, arena: &[Slot], slot: u32) {
        let key = key_x(arena, slot);
        let pos = self
            .slots
            .partition_point(|&other| cmp_key(key_x(arena, other), key) == Ordering::Less);
        if self.slots.get(pos) == Some(&slot) {
            self.slots.remove(pos);
        }
        if let Some(pos) = self.y_order.iter().position(|&other| other == slot) {
            self.y_order.remove(pos);
        }
    }

    pub(super) fn split(&mut self, arena: &[Slot]) -> (Self, Self) {
        let right_slots = self.slots.split_off(self.slots.len() / 2);
        let mut left = Self {
            slots: std::mem::take(&mut self.slots),
            y_order: Vec::new(),
        };
        let mut right = Self {
            slots: right_slots,
            y_order: Vec::new(),
        };
        left.rebuild_y(arena);
        right.rebuild_y(arena);
        (left, right)
    }

    pub(super) fn merged(&self, left: &Self, arena: &[Slot]) -> Self {
        let mut slots = Vec::with_capacity(left.slots.len() + self.slots.len());
        slots.extend_from_slice(&left.slots);
        slots.extend_from_slice(&self.slots);
        let mut merged = Self {
            slots,
            y_order: Vec::new(),
        };
        merged.rebuild_y(arena);
        merged
    }

    #[inline]
    pub(super) fn y_lower(&self, arena: &[Slot], y: f64) -> usize {
        self.y_order
            .partition_point(|&slot| arena[slot as usize].y < y)
    }

    #[inline]
    pub(super) fn y_upper(&self, arena: &[Slot], y: f64) -> usize {
        self.y_order
            .partition_point(|&slot| arena[slot as usize].y < y)
    }

    #[inline]
    pub(super) fn x_lower(&self, arena: &[Slot], x: f64) -> usize {
        self.slots
            .partition_point(|&slot| arena[slot as usize].x < x)
    }

    #[inline]
    pub(super) fn x_upper(&self, arena: &[Slot], x: f64) -> usize {
        self.slots
            .partition_point(|&slot| arena[slot as usize].x < x)
    }

    fn rebuild_y(&mut self, arena: &[Slot]) {
        self.y_order.clear();
        self.y_order.extend_from_slice(&self.slots);
        self.y_order
            .sort_unstable_by(|&a, &b| cmp_key(key_y(arena, a), key_y(arena, b)));
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct IdBlock {
    pub(super) slots: Vec<u32>,
}

impl IdBlock {
    pub(super) fn from_slot(slot: u32) -> Self {
        Self { slots: vec![slot] }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(super) fn last_id(&self, arena: &[Slot]) -> PointId {
        arena[*self.slots.last().expect("empty id block") as usize].id
    }

    pub(super) fn insert(&mut self, arena: &[Slot], slot: u32) {
        let id = arena[slot as usize].id;
        let pos = self
            .slots
            .partition_point(|&other| arena[other as usize].id < id);
        self.slots.insert(pos, slot);
    }

    pub(super) fn remove(&mut self, arena: &[Slot], slot: u32) {
        let id = arena[slot as usize].id;
        let pos = self
            .slots
            .partition_point(|&other| arena[other as usize].id < id);
        if self.slots.get(pos) == Some(&slot) {
            self.slots.remove(pos);
        }
    }

    pub(super) fn find(&self, arena: &[Slot], id: PointId) -> Option<u32> {
        let pos = self
            .slots
            .partition_point(|&slot| arena[slot as usize].id < id);
        let slot = *self.slots.get(pos)?;
        (arena[slot as usize].id == id).then_some(slot)
    }

    pub(super) fn split(&mut self) -> (Self, Self) {
        let right_slots = self.slots.split_off(self.slots.len() / 2);
        let left = Self {
            slots: std::mem::take(&mut self.slots),
        };
        let right = Self { slots: right_slots };
        (left, right)
    }

    pub(super) fn merged(&self, left: &Self) -> Self {
        let mut slots = Vec::with_capacity(left.slots.len() + self.slots.len());
        slots.extend_from_slice(&left.slots);
        slots.extend_from_slice(&self.slots);
        Self { slots }
    }
}
