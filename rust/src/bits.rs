//! Branch identifiers and bit vector operations.
//!
//! The identifier of a branch is the bitmask of its literals (attribute, value): bit `2 * attribute + value` with the
//! binary encodings, bit `offsets[attribute] + value` with the ordinal one. It is stored as `W` 64-bit words, `W` being
//! chosen when the search is built from the number of literals.
//!
//! The bit vector of a branch, the indicator vector of the examples it contains, is stored packed, 64 examples per
//! word: AND and population counts then process 64 examples per instruction.

/// Folded multiply: the high and low halves of the 128-bit product, XORed. The base of the hash of the identifiers.
#[inline(always)]
pub fn fold_mul(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

/// Identifier of a branch: the bitmask of its literals, on `W` words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Id<const W: usize>(pub [u64; W]);

impl<const W: usize> Id<W> {
    /// The identifier of the root, which has no literal.
    #[inline(always)]
    pub const fn zero() -> Self {
        Id([0; W])
    }

    /// The identifier with one more literal.
    #[inline(always)]
    pub fn with(mut self, bit: usize) -> Self {
        self.0[bit >> 6] |= 1u64 << (bit & 63);
        self
    }

    /// Whether the identifier contains the literal of bit `bit`.
    #[inline(always)]
    pub fn get(&self, bit: usize) -> bool {
        (self.0[bit >> 6] >> (bit & 63)) & 1 == 1
    }

    /// The number of literals, i.e. the depth of the branch.
    #[inline(always)]
    pub fn count(&self) -> u32 {
        let mut c = 0;
        for w in &self.0 {
            c += w.count_ones();
        }
        c
    }

    /// Hash of the identifier, for the memo.
    #[inline(always)]
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0x243f_6a88_85a3_08d3;
        for &w in &self.0 {
            h = fold_mul(h ^ w, 0x9e37_79b9_7f4a_7c15);
        }
        h
    }

    /// Calls `f` on the bit of each literal, in increasing order.
    #[inline(always)]
    pub fn for_each_bit(&self, mut f: impl FnMut(usize)) {
        for (i, &word) in self.0.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                f((i << 6) + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }

    /// The bits of the literals, in increasing order.
    pub fn bits(&self) -> Vec<usize> {
        let mut v = Vec::new();
        self.for_each_bit(|b| v.push(b));
        v
    }
}

/// `dst &= src`.
#[inline(always)]
pub fn and_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d &= *s;
    }
}

/// `dst = a & b`.
#[inline(always)]
pub fn and_to(dst: &mut [u64], a: &[u64], b: &[u64]) {
    for ((d, x), y) in dst.iter_mut().zip(a).zip(b) {
        *d = x & y;
    }
}

/// Number of examples of a bit vector.
#[inline(always)]
pub fn popcount(a: &[u64]) -> u32 {
    let mut c = 0;
    for x in a {
        c += x.count_ones();
    }
    c
}

/// Number of examples of `a & b`.
#[inline(always)]
pub fn popcount_and(a: &[u64], b: &[u64]) -> u32 {
    let mut c = 0;
    for (x, y) in a.iter().zip(b) {
        c += (x & y).count_ones();
    }
    c
}

/// Index of the first example of `a & b`, if any.
#[inline]
pub fn first_and(a: &[u64], b: &[u64]) -> Option<usize> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let w = x & y;
        if w != 0 {
            return Some((i << 6) + w.trailing_zeros() as usize);
        }
    }
    None
}

/// Index of the first example of `a`, if any.
#[inline]
pub fn first(a: &[u64]) -> Option<usize> {
    for (i, &w) in a.iter().enumerate() {
        if w != 0 {
            return Some((i << 6) + w.trailing_zeros() as usize);
        }
    }
    None
}

/// A fast hasher for branch indices (the sets of the rounds of the batch search): std's default hasher (SipHash) is
/// built for untrusted keys and costs several times more.
#[derive(Default, Clone, Copy)]
pub struct IndexHasher(u64);

impl std::hash::Hasher for IndexHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = fold_mul(self.0 ^ b as u64, 0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.0 = fold_mul(self.0 ^ x as u64, 0x9e37_79b9_7f4a_7c15);
    }
}

/// A set of branch indices.
pub type IndexSet = hashbrown::HashSet<u32, std::hash::BuildHasherDefault<IndexHasher>>;
