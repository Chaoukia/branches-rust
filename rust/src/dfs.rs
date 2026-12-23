//! Depth-first branch and bound over binary features, used by the search with binary splits (binary.rs) once it
//! reaches its memory budget: the tips of its best partial solution tree are solved exactly by this search, in
//! parallel, and greedy subtrees complete the tips left open at the end.
//!
//! The objective is that of Branches: the value of a leaf is the proportion of all the examples that are of its
//! majority class, a split costs lambda. A branch has the bound of a new branch of Branches: its terminal value, or the
//! proportion of its examples minus lambda if it can still be split.
//!
//! `solve(S, r, lb)` returns the exact value of a branch (examples S, r levels left), or an upper bound on it that is
//! at most lb. The splits are tried by decreasing accuracy of their two children as leaves; a split is pruned when
//! -lambda plus the bounds of its children is at most the best value found or lb; the left child gets the lower bound
//! the split needs, and the right child too once the left one is solved. At one level left, the children are leaves
//! and their values come from the class counts. Each thread has a memo of solved branches (exact values, or upper
//! bounds at most the lower bound they were computed for), keyed as the search with binary splits keys its branches,
//! and cleared when full.

use crate::bits;
use crate::data::Data;
use hashbrown::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// Tolerance on the comparisons of values: the bounds passed to the children are rounded (lb + lambda - ub).
pub const EPS: f64 = 1e-12;

/// The keys of the memos are 128-bit hashes: their low 64 bits are the hash.
#[derive(Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) ^ b as u64;
        }
    }
    fn write_u128(&mut self, k: u128) {
        self.0 = k as u64;
    }
}

/// Maps with keys that are 128-bit hashes.
pub type KeyMap<V> = HashMap<u128, V, BuildHasherDefault<KeyHasher>>;

/// A 128-bit hash of a set of examples (bit vector) and a depth: XXH3-128 of the words of the bit vector, as
/// little-endian bytes (the same key on every platform), seeded with the depth.
#[inline]
pub fn hash_examples(s: &[u64], depth: u32) -> u128 {
    #[cfg(target_endian = "little")]
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) };
    #[cfg(not(target_endian = "little"))]
    let owned: Vec<u8> = s.iter().flat_map(|w| w.to_le_bytes()).collect();
    #[cfg(not(target_endian = "little"))]
    let bytes: &[u8] = &owned;
    xxhash_rust::xxh3::xxh3_128_with_seed(bytes, depth as u64)
}

/// What the depth-first searches of a solve share.
pub struct Ctx<'a> {
    pub data: &'a Data,
    pub lambd: f64,
    pub n_total: f64,
    pub max_depth: u32,
    /// Random 128-bit code of each literal (the key of a path is the XOR of the codes of its literals).
    pub zobrist: &'a [u128],
    /// Whether branches are keyed by their examples (otherwise by their path).
    pub example_keys: bool,
    pub deadline: Instant,
    pub abort: AtomicBool,
}

#[derive(Clone, Copy)]
struct Memo {
    /// The value of the branch if exact, otherwise an upper bound on it.
    value: f64,
    exact: bool,
    /// The optimal attribute of an exact branch, u16::MAX for a leaf.
    attribute: u16,
}

/// A node of a subtree: a leaf if attribute is None, the children being the left (value 0) and the right (value 1).
#[derive(Clone, Debug)]
pub struct SubNode {
    pub attribute: Option<usize>,
    pub children: [usize; 2],
    /// The predicted class and the number of examples of that class.
    pub pred: u8,
    pub pred_n: u32,
    pub depth: u32,
}

/// A candidate split of a branch: its attribute, the examples and majority count of its children.
#[derive(Clone, Copy)]
struct Cand {
    attribute: usize,
    n: [u32; 2],
    term: [u32; 2],
}

/// The depth-first search of one thread: its memo and buffers.
pub struct Worker<'a> {
    c: &'a Ctx<'a>,
    memo: KeyMap<Memo>,
    cap: usize,
    /// Per depth: the examples of the left child, of the right child, and of each class of the branch.
    left: Vec<Vec<u64>>,
    right: Vec<Vec<u64>>,
    by_class: Vec<Vec<u64>>,
    cands: Vec<Vec<Cand>>,
    counter: u64,
    /// Branches whose splits were enumerated.
    pub expansions: u64,
}

impl<'a> Worker<'a> {
    /// A worker whose memo holds at most `cap` branches.
    pub fn new(c: &'a Ctx<'a>, cap: usize) -> Self {
        let levels = c.max_depth.min(c.data.n_attributes as u32) as usize + 2;
        let (w, k) = (c.data.words, c.data.n_classes);
        Worker {
            c,
            memo: KeyMap::default(),
            cap: cap.max(1024),
            left: vec![vec![0; w]; levels],
            right: vec![vec![0; w]; levels],
            by_class: vec![vec![0; k * w]; levels],
            cands: vec![Vec::new(); levels],
            counter: 0,
            expansions: 0,
        }
    }

    /// Number of examples, majority class (the lowest in case of ties) and its count, of `s`.
    fn counts(&self, s: &[u64]) -> (u32, u8, u32) {
        let (mut n, mut pred, mut best) = (0, 0u8, 0);
        for k in 0..self.c.data.n_classes {
            let x = bits::popcount_and(s, self.c.data.class(k));
            n += x;
            if x > best {
                best = x;
                pred = k as u8;
            }
        }
        (n, pred, best)
    }

    /// Upper bound on the value of a branch with `n` examples, `term` of its majority class and `r` levels left.
    #[inline]
    fn ub(&self, n: u32, term: u32, r: u32) -> f64 {
        let t = term as f64 / self.c.n_total;
        if r == 0 {
            return t;
        }
        let s = n as f64 / self.c.n_total - self.c.lambd;
        if s > t {
            s
        } else {
            t
        }
    }

    /// The candidate splits of `s` (at tree depth `depth`, with the buffers of that depth).
    fn candidates(&mut self, s: &[u64], depth: usize) -> Vec<Cand> {
        let d = self.c.data;
        let (w, k) = (d.words, d.n_classes);
        let mut by_class = std::mem::take(&mut self.by_class[depth]);
        let mut totals = vec![0u32; k];
        for c in 0..k {
            bits::and_to(&mut by_class[c * w..(c + 1) * w], s, d.class(c));
            totals[c] = bits::popcount(&by_class[c * w..(c + 1) * w]);
        }
        let n: u32 = totals.iter().sum();
        let mut cands = std::mem::take(&mut self.cands[depth]);
        cands.clear();
        let mut right = vec![0u32; k];
        for a in 0..d.n_attributes {
            let lit = d.lit(d.offsets[a] + 1);
            let n_right = bits::popcount_and(s, lit);
            if n_right == 0 || n_right == n {
                continue; // Degenerate: the same as not splitting.
            }
            let mut rest = n_right;
            for c in 0..k - 1 {
                right[c] = bits::popcount_and(&by_class[c * w..(c + 1) * w], lit);
                rest -= right[c];
            }
            right[k - 1] = rest;
            let (mut t0, mut t1) = (0, 0);
            for c in 0..k {
                t0 = t0.max(totals[c] - right[c]);
                t1 = t1.max(right[c]);
            }
            cands.push(Cand { attribute: a, n: [n - n_right, n_right], term: [t0, t1] });
        }
        self.by_class[depth] = by_class;
        cands
    }

    /// Checks the time limit every 1024 branches; whether the search must stop.
    #[inline]
    fn tick(&mut self) -> bool {
        self.counter += 1;
        if self.counter & 1023 == 0 && Instant::now() > self.c.deadline {
            self.c.abort.store(true, Relaxed);
        }
        self.c.abort.load(Relaxed)
    }

    /// The key of branch `s` in the memo: the hash of its path (`key`), or of its examples and depth.
    #[inline]
    fn memo_key(&self, s: &[u64], key: u128, depth: u32) -> u128 {
        if self.c.example_keys {
            hash_examples(s, depth)
        } else {
            key
        }
    }

    /// The value of branch `s` (path key `key`, tree depth `depth`): exact, or an upper bound at most `lb`. After an
    /// abort, the values returned are meaningless.
    pub fn solve(&mut self, s: &[u64], key: u128, depth: u32, lb: f64) -> (f64, bool) {
        let c = self.c;
        let r = c.max_depth - depth;
        let (n, _, term) = self.counts(s);
        let t = term as f64 / c.n_total;
        let ub = self.ub(n, term, r);
        if r == 0 || ub <= t {
            return (t, true);
        }
        if ub <= lb {
            return (ub, false);
        }
        let mkey = self.memo_key(s, key, depth);
        if let Some(m) = self.memo.get(&mkey) {
            if m.exact || m.value <= lb {
                return (m.value, m.exact);
            }
        }
        if self.tick() {
            return (ub, false);
        }
        self.expansions += 1;
        let mut cands = self.candidates(s, depth as usize);
        let (mut best, mut attribute, mut ub_rest) = (t, u16::MAX, t);
        if r == 1 {
            // The children are leaves.
            for x in &cands {
                let v = -c.lambd + (x.term[0] + x.term[1]) as f64 / c.n_total;
                if v > best {
                    best = v;
                    attribute = x.attribute as u16;
                }
            }
        } else {
            cands.sort_by(|a, b| (b.term[0] + b.term[1]).cmp(&(a.term[0] + a.term[1])).then(a.attribute.cmp(&b.attribute)));
            let d = c.data;
            let mut left = std::mem::take(&mut self.left[depth as usize]);
            let mut right = std::mem::take(&mut self.right[depth as usize]);
            for x in &cands {
                let target = if best > lb { best } else { lb };
                let (ub0, ub1) = (self.ub(x.n[0], x.term[0], r - 1), self.ub(x.n[1], x.term[1], r - 1));
                let bound = -c.lambd + ub0 + ub1;
                if bound <= target {
                    ub_rest = ub_rest.max(bound);
                    continue;
                }
                let a = x.attribute;
                bits::and_to(&mut left, s, d.lit(d.offsets[a]));
                let (v0, e0) = self.solve(&left, key ^ c.zobrist[d.offsets[a]], depth + 1, target + c.lambd - ub1);
                if c.abort.load(Relaxed) {
                    break;
                }
                if !e0 || -c.lambd + v0 + ub1 <= target {
                    ub_rest = ub_rest.max(-c.lambd + v0 + ub1);
                    continue;
                }
                bits::and_to(&mut right, s, d.lit(d.offsets[a] + 1));
                let (v1, e1) = self.solve(&right, key ^ c.zobrist[d.offsets[a] + 1], depth + 1, target + c.lambd - v0);
                if c.abort.load(Relaxed) {
                    break;
                }
                let v = -c.lambd + v0 + v1;
                if e1 && v > best {
                    best = v;
                    attribute = a as u16;
                } else {
                    ub_rest = ub_rest.max(v);
                }
            }
            self.left[depth as usize] = left;
            self.right[depth as usize] = right;
        }
        self.cands[depth as usize] = cands;
        if c.abort.load(Relaxed) {
            return (ub, false);
        }
        let result = if best >= ub_rest - EPS { Memo { value: best, exact: true, attribute } } else { Memo { value: ub_rest, exact: false, attribute: u16::MAX } };
        if self.memo.len() >= self.cap {
            self.memo.clear();
        }
        self.memo.insert(mkey, result);
        (result.value, result.exact)
    }

    /// The optimal subtree of branch `s`, from the memo (solved again if it was cleared), appended to `out`; returns
    /// the index of its root, None after an abort.
    pub fn subtree(&mut self, s: &[u64], key: u128, depth: u32, out: &mut Vec<SubNode>) -> Option<usize> {
        let c = self.c;
        let (n, pred, term) = self.counts(s);
        let r = c.max_depth - depth;
        let index = out.len();
        out.push(SubNode { attribute: None, children: [0; 2], pred, pred_n: term, depth });
        if r == 0 || self.ub(n, term, r) <= term as f64 / c.n_total {
            return Some(index);
        }
        let mkey = self.memo_key(s, key, depth);
        let m = match self.memo.get(&mkey) {
            Some(m) if m.exact => *m,
            _ => {
                self.solve(s, key, depth, f64::NEG_INFINITY);
                if c.abort.load(Relaxed) {
                    return None;
                }
                *self.memo.get(&mkey).expect("solved branch in the memo")
            }
        };
        if m.attribute == u16::MAX {
            return Some(index);
        }
        let d = c.data;
        let a = m.attribute as usize;
        let mut children = [0; 2];
        for v in 0..2 {
            let mut child = vec![0u64; d.words];
            bits::and_to(&mut child, s, d.lit(d.offsets[a] + v));
            children[v] = self.subtree(&child, key ^ c.zobrist[d.offsets[a] + v], depth + 1, out)?;
        }
        out[index].attribute = Some(a);
        out[index].children = children;
        Some(index)
    }

    /// A leaf for `s` appended to `out` (its majority class).
    pub fn greedy_leaf(&self, s: &[u64], depth: u32, out: &mut Vec<SubNode>) {
        let (_, pred, term) = self.counts(s);
        out.push(SubNode { attribute: None, children: [0; 2], pred, pred_n: term, depth });
    }

    /// A greedy subtree of `s` appended to `out`: at each node the split whose children as leaves classify the most
    /// examples, down to the depth limit, then pruned bottom-up for the objective (a split is kept only if its value
    /// is larger than that of the leaf). Returns its value.
    pub fn greedy(&mut self, s: &[u64], depth: u32, out: &mut Vec<SubNode>) -> f64 {
        let c = self.c;
        let (n, pred, term) = self.counts(s);
        let t = term as f64 / c.n_total;
        let r = c.max_depth - depth;
        let index = out.len();
        out.push(SubNode { attribute: None, children: [0; 2], pred, pred_n: term, depth });
        if r == 0 || self.ub(n, term, r) <= t {
            return t;
        }
        let cands = self.candidates(s, depth as usize);
        let Some(x) = cands.iter().max_by(|a, b| (a.term[0] + a.term[1]).cmp(&(b.term[0] + b.term[1])).then(b.attribute.cmp(&a.attribute))).copied() else {
            self.cands[depth as usize] = cands;
            return t;
        };
        self.cands[depth as usize] = cands;
        let d = c.data;
        let mut value = -c.lambd;
        let mut children = [0; 2];
        for v in 0..2 {
            let mut child = vec![0u64; d.words];
            bits::and_to(&mut child, s, d.lit(d.offsets[x.attribute] + v));
            children[v] = out.len();
            value += self.greedy(&child, depth + 1, out);
        }
        if value > t {
            out[index].attribute = Some(x.attribute);
            out[index].children = children;
            value
        } else {
            out.truncate(index + 1);
            t
        }
    }
}

/// A tip to solve: its OR node in the search graph, its examples, path key and depth.
pub struct Tip {
    pub node: u32,
    pub s: Vec<u64>,
    pub key: u128,
    pub depth: u32,
}

/// Solves the tips in parallel (in the order given), each thread with its worker; returns the optimal value and
/// subtree of each tip solved before the time limit.
pub fn solve_tips(tips: &[Tip], workers: &mut [Worker], ctx: &Ctx) -> Vec<Option<(f64, Vec<SubNode>)>> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(vec![None; tips.len()]);
    std::thread::scope(|scope| {
        for w in workers.iter_mut() {
            let (next, results) = (&next, &results);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= tips.len() || ctx.abort.load(Relaxed) {
                    break;
                }
                let tip = &tips[i];
                let (v, exact) = w.solve(&tip.s, tip.key, tip.depth, f64::NEG_INFINITY);
                if ctx.abort.load(Relaxed) || !exact {
                    break;
                }
                let mut tree = Vec::new();
                if w.subtree(&tip.s, tip.key, tip.depth, &mut tree).is_none() {
                    break;
                }
                results.lock().unwrap()[i] = Some((v, tree));
            });
        }
    });
    results.into_inner().unwrap()
}
