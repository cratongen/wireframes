/// Closed axis-aligned box. The empty box has `min > max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb {
    #[inline]
    pub fn empty() -> Aabb {
        Aabb {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    #[inline]
    pub fn from_triangle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Aabb {
        Aabb {
            min: [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ],
            max: [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ],
        }
    }

    #[inline]
    pub fn from_points(points: &[[f64; 3]]) -> Aabb {
        let Some((&first, rest)) = points.split_first() else {
            return Aabb::empty();
        };
        let mut min = first;
        let mut max = first;
        for &p in rest {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            min[2] = min[2].min(p[2]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
            max[2] = max[2].max(p[2]);
        }
        Aabb { min, max }
    }

    #[inline]
    pub fn union(&self, o: &Aabb) -> Aabb {
        Aabb {
            min: [
                self.min[0].min(o.min[0]),
                self.min[1].min(o.min[1]),
                self.min[2].min(o.min[2]),
            ],
            max: [
                self.max[0].max(o.max[0]),
                self.max[1].max(o.max[1]),
                self.max[2].max(o.max[2]),
            ],
        }
    }

    #[inline]
    pub fn intersects(&self, o: &Aabb) -> bool {
        self.min[0] <= o.max[0]
            && o.min[0] <= self.max[0]
            && self.min[1] <= o.max[1]
            && o.min[1] <= self.max[1]
            && self.min[2] <= o.max[2]
            && o.min[2] <= self.max[2]
    }

    #[inline]
    pub fn contains(&self, p: [f64; 3]) -> bool {
        self.min[0] <= p[0]
            && p[0] <= self.max[0]
            && self.min[1] <= p[1]
            && p[1] <= self.max[1]
            && self.min[2] <= p[2]
            && p[2] <= self.max[2]
    }

    #[inline]
    pub fn contains_box(&self, inner: &Aabb) -> bool {
        self.min[0] <= inner.min[0]
            && inner.max[0] <= self.max[0]
            && self.min[1] <= inner.min[1]
            && inner.max[1] <= self.max[1]
            && self.min[2] <= inner.min[2]
            && inner.max[2] <= self.max[2]
    }

    #[inline]
    pub fn center(&self) -> [f64; 3] {
        [
            0.5 * self.min[0] + 0.5 * self.max[0],
            0.5 * self.min[1] + 0.5 * self.max[1],
            0.5 * self.min[2] + 0.5 * self.max[2],
        ]
    }

    /// Squared distance from `p` to the box, 0 inside.
    #[inline]
    pub fn distance2(&self, p: [f64; 3]) -> f64 {
        let dx = (self.min[0] - p[0]).max(p[0] - self.max[0]).max(0.0);
        let dy = (self.min[1] - p[1]).max(p[1] - self.max[1]).max(0.0);
        let dz = (self.min[2] - p[2]).max(p[2] - self.max[2]).max(0.0);
        (dx * dx + dy * dy) + dz * dz
    }

    #[inline]
    pub fn expand(&self, d: f64) -> Aabb {
        Aabb {
            min: [self.min[0] - d, self.min[1] - d, self.min[2] - d],
            max: [self.max[0] + d, self.max[1] + d, self.max[2] + d],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2]
    }

    #[inline]
    pub(crate) fn half_area(&self) -> f64 {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        dx * dy + dy * dz + dz * dx
    }

    #[inline]
    pub(crate) fn hit_pos_z(&self, p: [f64; 3]) -> bool {
        self.min[0] <= p[0]
            && p[0] <= self.max[0]
            && self.min[1] <= p[1]
            && p[1] <= self.max[1]
            && p[2] <= self.max[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_basics() {
        let b = Aabb::from_points(&[[0.0, 1.0, 2.0], [2.0, -1.0, 3.0]]);
        assert_eq!(
            b,
            Aabb {
                min: [0.0, -1.0, 2.0],
                max: [2.0, 1.0, 3.0]
            }
        );
        assert!(!b.is_empty() && Aabb::empty().is_empty());
        assert!(b.contains([2.0, 1.0, 3.0]) && !b.contains([2.1, 0.0, 2.5]));
        assert_eq!(b.center(), [1.0, 0.0, 2.5]);
        assert_eq!(b.distance2([4.0, 0.0, 2.5]), 4.0);
        assert_eq!(b.distance2([1.0, 0.0, 2.5]), 0.0);
        let touching = Aabb {
            min: [2.0, 1.0, 3.0],
            max: [5.0; 3],
        };
        assert!(b.intersects(&touching));
        assert!(!b.intersects(&touching.expand(-0.5)));
        assert_eq!(Aabb::empty().union(&b), b);
        assert!(!Aabb::empty().intersects(&b));
    }
}
