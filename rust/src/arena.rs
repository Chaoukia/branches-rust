//! Arena of the branches.
//!
//! The branches are stored by value in fixed-size chunks and referred to by their `u32` index. Chunks are never
//! reallocated: growing the arena never copies the branches already stored, so that the memory never transiently
//! doubles, as it would with a single growing vector holding gigabytes of branches.

use std::ops::{Index, IndexMut};

const SHIFT: usize = 16;
const CHUNK: usize = 1 << SHIFT;
const MASK: usize = CHUNK - 1;

pub struct Arena<T> {
    chunks: Vec<Vec<T>>,
    len: usize,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Arena { chunks: Vec::new(), len: 0 }
    }

    /// Stores `x` and returns its index.
    #[inline]
    pub fn push(&mut self, x: T) -> u32 {
        if self.len & MASK == 0 {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        let i = self.len;
        assert!(i < u32::MAX as usize, "too many branches for 32-bit indices");
        // The last chunk has room: it was allocated with capacity CHUNK and holds fewer than CHUNK elements.
        unsafe { self.chunks.last_mut().unwrap_unchecked() }.push(x);
        self.len += 1;
        i as u32
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.chunks.iter().flat_map(|c| c.iter())
    }
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Index<u32> for Arena<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: u32) -> &T {
        let i = i as usize;
        debug_assert!(i < self.len);
        // Indices are only produced by push, so they are always in bounds.
        unsafe { self.chunks.get_unchecked(i >> SHIFT).get_unchecked(i & MASK) }
    }
}

impl<T> IndexMut<u32> for Arena<T> {
    #[inline(always)]
    fn index_mut(&mut self, i: u32) -> &mut T {
        let i = i as usize;
        debug_assert!(i < self.len);
        unsafe { self.chunks.get_unchecked_mut(i >> SHIFT).get_unchecked_mut(i & MASK) }
    }
}
