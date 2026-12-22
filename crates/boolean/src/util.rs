//! Shared topology and key primitives for the boolean crate.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) use wireframes_core::tolerance::key3 as coord_key;
pub(crate) use wireframes_core::topology::UnionFind;

#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add(chunk);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add(b as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

#[inline]
pub(crate) fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[inline]
pub(crate) fn pack_edge(a: u32, b: u32) -> u64 {
    let (x, y) = ekey(a, b);
    ((x as u64) << 32) | (y as u64)
}

#[inline]
pub(crate) fn unpack_edge(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, k as u32)
}

pub(crate) fn sort_dedup<T: Ord>(v: &mut Vec<T>) {
    v.sort_unstable();
    v.dedup();
}

/// Cyclic rotation of `t` starting at its smallest element.
pub(crate) fn rot_min<T: Ord + Copy>(t: [T; 3]) -> [T; 3] {
    let k = (0..3).min_by_key(|&k| t[k]).expect("three corners");
    [t[k], t[(k + 1) % 3], t[(k + 2) % 3]]
}

pub(crate) fn has_dup(t: [u32; 3]) -> bool {
    t[0] == t[1] || t[1] == t[2] || t[0] == t[2]
}

/// Reindexes vertices used by `tris` to `0..kept.len()` in first-seen order.
/// Returns `(kept_old_ids, reindexed_tris, old_to_new)`.
pub(crate) fn compact_verts(
    n_verts: usize,
    tris: impl Iterator<Item = [u32; 3]>,
) -> (Vec<u32>, Vec<[u32; 3]>, Vec<Option<u32>>) {
    let mut new_id = vec![None; n_verts];
    let mut kept = vec![];
    let reindexed = tris
        .map(|t| {
            t.map(|i| {
                *new_id[i as usize].get_or_insert_with(|| {
                    kept.push(i);
                    kept.len() as u32 - 1
                })
            })
        })
        .collect();
    (kept, reindexed, new_id)
}

/// Edge-connected components of `faces`, returning positions in `faces`
/// grouped and ordered by their first position.
pub(crate) fn edge_components(tris: &[[u32; 3]], faces: &[usize]) -> Vec<Vec<usize>> {
    let mut uf = UnionFind::new(faces.len());
    let mut at: HashMap<(u32, u32), u32> = HashMap::new();
    for (k, &f) in faces.iter().enumerate() {
        let t = tris[f];
        for e in 0..3 {
            let key = ekey(t[e], t[(e + 1) % 3]);
            if let Some(&o) = at.get(&key) {
                uf.union(o, k as u32);
            } else {
                at.insert(key, k as u32);
            }
        }
    }
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = vec![];
    for k in 0..faces.len() {
        let r = uf.find(k as u32);
        let next = groups.len();
        let i = *index.entry(r).or_insert(next);
        if i == groups.len() {
            groups.push(vec![]);
        }
        groups[i].push(k);
    }
    groups
}
