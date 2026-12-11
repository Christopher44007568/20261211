/// A point in two-dimensional space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// A half-open axis-aligned rectangle.
///
/// A point `(x, y)` belongs to the rectangle when all four comparisons hold:
///
/// ```text
/// min_x <= x && x < max_x && min_y <= y && y < max_y
/// ```
///
/// Consequently the lower edges are included and the upper edges are
/// excluded.  A rectangle with `max_x <= min_x` or `max_y <= min_y` is empty.
/// Infinities are accepted, which makes very distant queries useful.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

/// Alternative spelling used by some callers.
pub type Rectangle = Rect;

impl Rect {
    #[inline]
    pub const fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Same as [`Rect::new`], named to make the boundary contract explicit.
    #[inline]
    pub const fn half_open(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self::new(min_x, min_y, max_x, max_y)
    }

    /// A rectangle that covers every finite point, but not `+infinity`.
    #[inline]
    pub const fn all() -> Self {
        Self::new(
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        )
    }

    /// True when no point can satisfy this rectangle.
    #[inline]
    pub fn is_empty(self) -> bool {
        !(self.min_x < self.max_x && self.min_y < self.max_y)
    }

    #[inline]
    pub fn contains(self, point: Point) -> bool {
        point.x >= self.min_x
            && point.x < self.max_x
            && point.y >= self.min_y
            && point.y < self.max_y
    }

    #[inline]
    pub fn contains_xy(self, x: f64, y: f64) -> bool {
        self.contains(Point::new(x, y))
    }
}
