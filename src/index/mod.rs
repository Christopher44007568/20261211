mod blocks;

use std::cmp::Ordering;
use std::mem::size_of;

use crate::geometry::{Point, Rect};
use crate::PointId;

use blocks::{IdBlock, XBlock};

pub(super) const INVALID_ID: PointId = PointId::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub id: PointId,
    pub x: f64,
    pub y: f64,
}

impl Slot {
    #[inline]
    pub fn point(self) -> Point {
        Point::new(self.x, self.y)
    }
}

#[derive(Clone, Copy, Debug)]
struct Bounds {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

/// A dynamic set of identified points.
///
/// The set supports insertion, deletion, moving an existing point, membership
/// lookup, and half-open rectangle queries.  Point ids are stable and are
/// never reused.  Query results are sorted by ascending id.
#[derive(Clone, Debug)]
pub struct DynamicPointSet {
    arena: Vec<Slot>,
    free_slots: Vec<u32>,
    x_blocks: Vec<XBlock>,
    id_blocks: Vec<IdBlock>,
    len: usize,
    next_id: PointId,
    bounds: Option<Bounds>,
    has_nan: bool,
}

pub type PointSet = DynamicPointSet;

impl Default for DynamicPointSet {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicPointSet {
    pub fn new() -> Self {
        Self {
            arena: Vec::new(),
            free_slots: Vec::new(),
            x_blocks: Vec::new(),
            id_blocks: Vec::new(),
            len: 0,
            next_id: 0,
            bounds: None,
            has_nan: false,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            arena: Vec::with_capacity(capacity),
            free_slots: Vec::new(),
            x_blocks: Vec::new(),
            id_blocks: Vec::new(),
            len: 0,
            next_id: 0,
            bounds: None,
            has_nan: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Inserts a point with a newly allocated id.
    ///
    /// Duplicate coordinates are allowed; each call creates an independent
    /// identity.
    pub fn insert(&mut self, x: f64, y: f64) -> PointId {
        let id = self.allocate_id();
        self.insert_reserved(id, x, y);
        id
    }

    pub fn insert_point(&mut self, point: Point) -> PointId {
        self.insert(point.x, point.y)
    }

    /// Inserts a point with a caller-chosen id.
    ///
    /// Returns `false` when the id is already present or is [`PointId::MAX`],
    /// which is reserved as an internal tombstone.  Generated ids remain
    /// distinct from caller-chosen ids.
    pub fn insert_with_id(&mut self, id: PointId, x: f64, y: f64) -> bool {
        if id == INVALID_ID || self.find_slot(id).is_some() {
            return false;
        }
        self.insert_reserved(id, x, y);
        true
    }

    pub fn insert_at(&mut self, id: PointId, x: f64, y: f64) -> bool {
        self.insert_with_id(id, x, y)
    }

    /// Removes a point.  Returns `false` when the id is not currently present.
    pub fn remove(&mut self, id: PointId) -> bool {
        let Some(slot) = self.find_slot(id) else {
            return false;
        };
        self.detach(slot);
        self.arena[slot as usize].id = INVALID_ID;
        self.free_slots.push(slot);
        self.len -= 1;
        self.maybe_compact();
        true
    }

    pub fn delete(&mut self, id: PointId) -> bool {
        self.remove(id)
    }

    /// Moves an existing point without changing its id.
    ///
    /// Returns `false` and leaves the set unchanged when `id` is absent.
    pub fn update(&mut self, id: PointId, x: f64, y: f64) -> bool {
        let Some(slot) = self.find_slot(id) else {
            return false;
        };
        let index = slot as usize;
        if self.arena[index].x.to_bits() == x.to_bits()
            && self.arena[index].y.to_bits() == y.to_bits()
        {
            return true;
        }
        self.detach(slot);
        self.arena[index].x = x;
        self.arena[index].y = y;
        self.has_nan |= x.is_nan() || y.is_nan();
        self.expand_bounds(x, y);
        self.attach(slot);
        true
    }

    pub fn move_point(&mut self, id: PointId, x: f64, y: f64) -> bool {
        self.update(id, x, y)
    }

    pub fn update_position(&mut self, id: PointId, x: f64, y: f64) -> bool {
        self.update(id, x, y)
    }

    #[inline]
    pub fn contains(&self, id: PointId) -> bool {
        self.find_slot(id).is_some()
    }

    pub fn get(&self, id: PointId) -> Option<Point> {
        let slot = self.find_slot(id)? as usize;
        Some(self.arena[slot].point())
    }

    /// Returns matching ids in ascending order.
    pub fn query(&self, rect: Rect) -> Vec<PointId> {
        let mut out = Vec::new();
        self.query_into(rect, &mut out);
        out
    }

    pub fn query_rect(&self, rect: Rect) -> Vec<PointId> {
        self.query(rect)
    }

    pub fn query_rectangle(&self, rect: Rect) -> Vec<PointId> {
        self.query(rect)
    }

    pub fn range_query(&self, rect: Rect) -> Vec<PointId> {
        self.query(rect)
    }

    /// Clears `out`, writes every matching id, then sorts the ids ascending.
    ///
    /// This method does not alter the point set, including for empty or
    /// no-match queries.
    pub fn query_into(&self, rect: Rect, out: &mut Vec<PointId>) {
        out.clear();
        if rect.is_empty() || self.x_blocks.is_empty() {
            return;
        }
        if let Some(bounds) = self.bounds.filter(|_| !self.has_nan) {
            if rect.min_x <= bounds.min_x
                && rect.min_y <= bounds.min_y
                && rect.max_x > bounds.max_x
                && rect.max_y > bounds.max_y
            {
                out.reserve(self.len);
                for block in &self.id_blocks {
                    for &slot in &block.slots {
                        out.push(self.arena[slot as usize].id);
                    }
                }
                return;
            }
            out.reserve(estimate_matches(self.len, rect, bounds));
        }
        self.scan_matches(rect, &mut |slot| out.push(slot as PointId));
        if out.len() == self.len {
            self.reorder_by_id(out);
        } else {
            for slot in out.iter_mut() {
                *slot = self.arena[*slot as usize].id;
            }
            let large_result = out.len() >= (self.len / 4).max(4096);
            if large_result {
                bitset_sort_ids(out);
            } else {
                out.sort_unstable();
            }
        }
    }

    /// Number of matches without allocating a result vector.
    pub fn count(&self, rect: Rect) -> usize {
        if rect.is_empty() || self.x_blocks.is_empty() {
            return 0;
        }
        let mut count = 0usize;
        self.scan_matches(rect, &mut |_| count += 1);
        count
    }

    /// Total bytes occupied by the live id/x/y point payload.
    #[inline]
    pub fn point_data_bytes(&self) -> usize {
        self.len * size_of::<Slot>()
    }

    /// Total storage owned by the index, including block metadata and spare
    /// capacities.  Query result buffers are not part of the point set.
    pub fn storage_bytes(&self) -> usize {
        let mut bytes = self.arena.capacity() * size_of::<Slot>();
        bytes += self.free_slots.capacity() * size_of::<u32>();
        bytes += self.x_blocks.capacity() * size_of::<XBlock>();
        bytes += self.id_blocks.capacity() * size_of::<IdBlock>();
        for block in &self.x_blocks {
            bytes += block.slots.capacity() * size_of::<u32>();
            bytes += block.y_order.capacity() * size_of::<u32>();
        }
        for block in &self.id_blocks {
            bytes += block.slots.capacity() * size_of::<u32>();
        }
        bytes
    }

    /// Storage divided by the byte size of the live point payload.
    pub fn storage_ratio(&self) -> f64 {
        let point_bytes = self.point_data_bytes();
        if point_bytes == 0 {
            0.0
        } else {
            self.storage_bytes() as f64 / point_bytes as f64
        }
    }

    /// Rebuilds the compact arena and indexes after heavy churn.
    ///
    /// Ids and coordinates are preserved.  This is also invoked
    /// automatically when more than half of the arena consists of free slots.
    pub fn compact(&mut self) {
        let entries: Vec<(PointId, f64, f64)> = self
            .iter()
            .map(|(id, point)| (id, point.x, point.y))
            .collect();
        let next_id = self.next_id;
        let mut rebuilt = Self::with_capacity(entries.len());
        rebuilt.next_id = next_id;
        for (id, x, y) in entries {
            rebuilt.insert_reserved(id, x, y);
        }
        rebuilt.shrink_to_fit();
        *self = rebuilt;
    }

    /// Releases spare capacity in the arena and every index block.
    pub fn shrink_to_fit(&mut self) {
        self.arena.shrink_to_fit();
        self.free_slots.shrink_to_fit();
        self.x_blocks.shrink_to_fit();
        self.id_blocks.shrink_to_fit();
        for block in &mut self.x_blocks {
            block.slots.shrink_to_fit();
            block.y_order.shrink_to_fit();
        }
        for block in &mut self.id_blocks {
            block.slots.shrink_to_fit();
        }
    }

    /// Iterates over active points in ascending id order.
    pub fn iter(&self) -> PointIter<'_> {
        PointIter {
            set: self,
            block: 0,
            pos: 0,
        }
    }

    /// Materializes all active points in ascending id order.
    pub fn snapshot(&self) -> Vec<(PointId, Point)> {
        self.iter().collect()
    }

    fn allocate_id(&mut self) -> PointId {
        loop {
            let id = self.next_id;
            self.next_id = id
                .checked_add(1)
                .expect("dynamic point set exhausted its id space");
            if id != INVALID_ID && self.find_slot(id).is_none() {
                return id;
            }
        }
    }

    fn reorder_by_id(&self, out: &mut Vec<PointId>) {
        if out.len() == self.len {
            out.clear();
            for block in &self.id_blocks {
                for &slot in &block.slots {
                    out.push(self.arena[slot as usize].id);
                }
            }
            return;
        }
        let words = self.arena.len().div_ceil(64);
        let mut marked = vec![0u64; words];
        for &slot in out.iter() {
            let slot = slot as usize;
            marked[slot / 64] |= 1u64 << (slot % 64);
        }
        out.clear();
        for block in &self.id_blocks {
            for &slot in &block.slots {
                let slot_index = slot as usize;
                if marked[slot_index / 64] & (1u64 << (slot_index % 64)) != 0 {
                    out.push(self.arena[slot_index].id);
                }
            }
        }
    }

    fn scan_matches(&self, rect: Rect, emit: &mut impl FnMut(u32)) {
        let first = self
            .x_blocks
            .partition_point(|block| self.coord_x(*block.slots.last().unwrap()) < rect.min_x);
        for block in &self.x_blocks[first..] {
            let first_x = self.coord_x(block.slots[0]);
            if first_x.partial_cmp(&rect.max_x) != Some(Ordering::Less) {
                break;
            }
            let x_lo = block.x_lower(&self.arena, rect.min_x);
            let x_hi = block.x_upper(&self.arena, rect.max_x);
            if x_lo < x_hi {
                if x_lo == 0 && x_hi == block.len() {
                    let y_lo = block.y_lower(&self.arena, rect.min_y);
                    let y_hi = block.y_upper(&self.arena, rect.max_y);
                    for &slot in &block.y_order[y_lo..y_hi] {
                        emit(slot);
                    }
                } else {
                    for &slot in &block.slots[x_lo..x_hi] {
                        let y = self.coord_y(slot);
                        if y >= rect.min_y && y < rect.max_y {
                            emit(slot);
                        }
                    }
                }
            }
            let last_x = self.coord_x(*block.slots.last().unwrap());
            if last_x >= rect.max_x {
                break;
            }
        }
    }

    fn insert_reserved(&mut self, id: PointId, x: f64, y: f64) {
        let slot = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            let slot = u32::try_from(self.arena.len()).expect("too many live point slots");
            self.arena.push(Slot {
                id: INVALID_ID,
                x: 0.0,
                y: 0.0,
            });
            slot
        };
        self.arena[slot as usize] = Slot { id, x, y };
        self.has_nan |= x.is_nan() || y.is_nan();
        self.expand_bounds(x, y);
        self.attach(slot);
        self.len += 1;
    }

    fn attach(&mut self, slot: u32) {
        self.insert_x(slot);
        self.insert_id(slot);
    }

    fn detach(&mut self, slot: u32) {
        self.remove_id(slot);
        self.remove_x(slot);
    }

    fn maybe_compact(&mut self) {
        if self.len == 0 {
            self.arena.clear();
            self.free_slots.clear();
            self.x_blocks.clear();
            self.id_blocks.clear();
            self.bounds = None;
            return;
        }
        if self.arena.len() > 1024 && self.free_slots.len() > self.len {
            self.compact();
        }
    }

    fn expand_bounds(&mut self, x: f64, y: f64) {
        match &mut self.bounds {
            Some(bounds) => {
                bounds.min_x = bounds.min_x.min(x);
                bounds.min_y = bounds.min_y.min(y);
                bounds.max_x = bounds.max_x.max(x);
                bounds.max_y = bounds.max_y.max(y);
            }
            None => {
                self.bounds = Some(Bounds {
                    min_x: x,
                    min_y: y,
                    max_x: x,
                    max_y: y,
                });
            }
        }
    }

    fn insert_x(&mut self, slot: u32) {
        if self.x_blocks.is_empty() {
            self.x_blocks.push(XBlock::from_slot(slot));
            return;
        }
        let key = self.key_x(slot);
        let block_index = self
            .x_blocks
            .partition_point(|block| cmp_key(block.last(&self.arena), key) == Ordering::Less);
        let block_index = block_index.min(self.x_blocks.len() - 1);
        let arena = &self.arena;
        let x_blocks = &mut self.x_blocks;
        x_blocks[block_index].insert(arena, slot);
        if x_blocks[block_index].len() > blocks::MAX_X_BLOCK {
            let (left, right) = x_blocks[block_index].split(arena);
            x_blocks[block_index] = left;
            x_blocks.insert(block_index + 1, right);
        }
    }

    fn remove_x(&mut self, slot: u32) {
        let key = self.key_x(slot);
        let block_index = self
            .x_blocks
            .partition_point(|block| cmp_key(block.last(&self.arena), key) == Ordering::Less);
        if block_index == self.x_blocks.len() {
            return;
        }
        self.x_blocks[block_index].remove(&self.arena, slot);
        if self.x_blocks[block_index].is_empty() {
            self.x_blocks.remove(block_index);
        } else {
            self.try_merge_x(block_index);
        }
    }

    fn try_merge_x(&mut self, index: usize) {
        if self.x_blocks[index].len() >= blocks::MIN_X_BLOCK {
            return;
        }
        let neighbor = if index + 1 < self.x_blocks.len() {
            Some(index + 1)
        } else if index > 0 {
            Some(index - 1)
        } else {
            None
        };
        let Some(neighbor) = neighbor else {
            return;
        };
        if self.x_blocks[index].len() + self.x_blocks[neighbor].len() > blocks::MERGE_X_LIMIT {
            return;
        }
        let (left, right) = if index < neighbor {
            (index, neighbor)
        } else {
            (neighbor, index)
        };
        let arena = &self.arena;
        let blocks = &mut self.x_blocks;
        let right_block = std::mem::take(&mut blocks[right]);
        let merged = right_block.merged(&blocks[left], arena);
        blocks.remove(right);
        blocks[left] = merged;
    }

    fn insert_id(&mut self, slot: u32) {
        if self.id_blocks.is_empty() {
            self.id_blocks.push(IdBlock::from_slot(slot));
            return;
        }
        let id = self.arena[slot as usize].id;
        let block_index = self
            .id_blocks
            .partition_point(|block| block.last_id(&self.arena) < id);
        let block_index = block_index.min(self.id_blocks.len() - 1);
        let arena = &self.arena;
        let id_blocks = &mut self.id_blocks;
        id_blocks[block_index].insert(arena, slot);
        if id_blocks[block_index].len() > blocks::MAX_ID_BLOCK {
            let (left, right) = id_blocks[block_index].split();
            id_blocks[block_index] = left;
            id_blocks.insert(block_index + 1, right);
        }
    }

    fn remove_id(&mut self, slot: u32) {
        let id = self.arena[slot as usize].id;
        let block_index = self
            .id_blocks
            .partition_point(|block| block.last_id(&self.arena) < id);
        if block_index == self.id_blocks.len() {
            return;
        }
        self.id_blocks[block_index].remove(&self.arena, slot);
        if self.id_blocks[block_index].is_empty() {
            self.id_blocks.remove(block_index);
        } else {
            self.try_merge_id(block_index);
        }
    }

    fn try_merge_id(&mut self, index: usize) {
        if self.id_blocks[index].len() >= blocks::MIN_ID_BLOCK {
            return;
        }
        let neighbor = if index + 1 < self.id_blocks.len() {
            Some(index + 1)
        } else if index > 0 {
            Some(index - 1)
        } else {
            None
        };
        let Some(neighbor) = neighbor else {
            return;
        };
        if self.id_blocks[index].len() + self.id_blocks[neighbor].len() > blocks::MERGE_ID_LIMIT {
            return;
        }
        let (left, right) = if index < neighbor {
            (index, neighbor)
        } else {
            (neighbor, index)
        };
        let right_block = std::mem::take(&mut self.id_blocks[right]);
        let merged = right_block.merged(&self.id_blocks[left]);
        self.id_blocks.remove(right);
        self.id_blocks[left] = merged;
    }

    pub(super) fn find_slot(&self, id: PointId) -> Option<u32> {
        let block_index = self
            .id_blocks
            .partition_point(|block| block.last_id(&self.arena) < id);
        let block = self.id_blocks.get(block_index)?;
        block.find(&self.arena, id)
    }

    pub(super) fn key_x(&self, slot: u32) -> (f64, PointId) {
        let slot = &self.arena[slot as usize];
        (slot.x, slot.id)
    }

    #[inline]
    pub(super) fn coord_x(&self, slot: u32) -> f64 {
        self.arena[slot as usize].x
    }

    #[inline]
    pub(super) fn coord_y(&self, slot: u32) -> f64 {
        self.arena[slot as usize].y
    }
}

fn cmp_key(a: (f64, PointId), b: (f64, PointId)) -> Ordering {
    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
}

fn estimate_matches(len: usize, rect: Rect, bounds: Bounds) -> usize {
    let x_fraction = axis_fraction(rect.min_x, rect.max_x, bounds.min_x, bounds.max_x);
    let y_fraction = axis_fraction(rect.min_y, rect.max_y, bounds.min_y, bounds.max_y);
    let estimate = (len as f64 * x_fraction * y_fraction).ceil() as usize;
    estimate
        .saturating_add(estimate / 8)
        .saturating_add(16)
        .min(len)
}

fn axis_fraction(query_min: f64, query_max: f64, bound_min: f64, bound_max: f64) -> f64 {
    if query_min <= bound_min && query_max > bound_max {
        return 1.0;
    }
    if query_max <= bound_min || query_min > bound_max {
        return 0.0;
    }
    let span = bound_max - bound_min;
    if span > 0.0 && span.is_finite() {
        ((query_max.min(bound_max) - query_min.max(bound_min)) / span).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

fn bitset_sort_ids(ids: &mut Vec<PointId>) {
    let max = *ids.iter().max().expect("non-empty result");
    let dense_limit = (ids.len() as u64).saturating_mul(8);
    if max > dense_limit || max > 8_000_000 || ids.len() > u32::MAX as usize {
        ids.sort_unstable();
        return;
    }
    let mut marked = vec![0u64; max as usize / 64 + 1];
    for &id in ids.iter() {
        marked[id as usize / 64] |= 1u64 << (id % 64);
    }
    ids.clear();
    for (word_index, mut word) in marked.into_iter().enumerate() {
        let base = word_index as u64 * 64;
        while word != 0 {
            let bit = word.trailing_zeros() as u64;
            ids.push(base + bit);
            word &= word - 1;
        }
    }
}

pub struct PointIter<'a> {
    set: &'a DynamicPointSet,
    block: usize,
    pos: usize,
}

impl Iterator for PointIter<'_> {
    type Item = (PointId, Point);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(block) = self.set.id_blocks.get(self.block) {
            if self.pos < block.len() {
                let slot = block.slots[self.pos];
                self.pos += 1;
                let entry = self.set.arena[slot as usize];
                return Some((entry.id, entry.point()));
            }
            self.block += 1;
            self.pos = 0;
        }
        None
    }
}
