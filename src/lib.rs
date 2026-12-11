//! A dynamic two-dimensional point set with half-open rectangle queries.
//!
//! Every inserted point receives a stable [`PointId`].  Coordinates may be
//! duplicated; identity is carried by the id, never by `(x, y)`.  A query
//! returns ids in ascending order, which is the same order produced by a full
//! scan sorted by id.
//!
//! Rectangles are half-open: `[min_x, max_x) x [min_y, max_y)`.

mod geometry;
mod index;

pub use geometry::{Point, Rect, Rectangle};
pub use index::{DynamicPointSet, PointSet};

/// Stable identity of a point.
///
/// Ids are never reused after deletion.  `0` is the first id issued by an
/// empty set.
pub type PointId = u64;
