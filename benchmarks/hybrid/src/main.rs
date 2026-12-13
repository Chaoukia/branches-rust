//! Standalone experiment: hybrid Branches. The core of Branches (rust/) is not modified: its binary search is copied
//! into binary.rs with three methods added (BinarySearch::tips, close, partial), and the rest is used as a library.
//!
//! 1. The batch search of Branches (AO*, all the tips per round, `threads` threads) runs until it completes, reaches
//!    the time limit, or the memory of the process reaches `budget_gb`.
//! 2. At the memory budget, it switches to depth-first search: the search graph stops growing, and each round takes
//!    the tips of the best partial solution tree (the unexpanded branches reached from the root through the tops of
//!    the queues, as the selection of a round of the batch search), solves each tip exactly by a depth-first branch
//!    and bound over its remaining depth (the tips shared among `threads` threads, the largest first), then makes the
//!    solved tips complete with their optimal values and backpropagates as a round of the batch search does. The
//!    rounds go on until the root is complete (the tree is optimal) or the time limit. Each thread keeps a memo of at
//!    most `memo_gb / threads` GB across the rounds, cleared when full.
//! 3. The tree is the incumbent of the search graph (the best tree found, Engine::tree), with each solved tip replaced
//!    by its optimal subtree; a tip not solved by the time limit gets a greedy subtree (best split by misclassification,
//!    pruned for the objective).
//!
//! AO* with depth-first search at the tips is exact: the value of the root stays an upper bound on the optimum, and
//! the root becomes complete once the best partial solution tree has only solved tips.
//!
//! Depth-first search of a branch (examples S, remaining depth r, lower bound lb), with the objective of Branches over
//! binary features: the value of a leaf is the proportion of examples of its majority class, a split costs lambda. It
//! returns the exact value of the branch, or an upper bound on it that is at most lb. The splits are tried by
//! decreasing accuracy of their two children as leaves; a split is pruned when -lambda plus the upper bounds of its
//! children (those of new branches of Branches) is at most the best value found or lb; the left child gets the lower
//! bound that the split needs to beat it, and the right child too once the left one is solved. At remaining depth 1,
//! the children are leaves. A branch is identified in the memo by the set of literals of its path (a 128-bit Zobrist
//! hash), as in Branches.
//!
//! With depth2 = 1, a branch with two levels left is solved directly rather than searched (as the depth-two solver of
//! MurTree and STreeD): one pass over its examples counts, for each class, the examples having each feature and each
//! pair of features; the best split of each of its children, and the best split of the branch given them, follow from
//! these counts, in time linear in its examples rather than in all the examples.
//!
//! Usage: hybrid <data.txt> <encoding> <lambd> <max_depth> [time_limit=300] [budget_gb=16] [threads=4] [memo_gb=1] [depth2=0] [batch=-1]
//!
//! batch: of the AO* phase, -1 for all the tips per round (the batch search), 0 for the serial search, -2 for the serial
//! search without the expansion of the sibling of the selected tip. search (argument 11): 1 for the textbook AO* of
//! textbook.rs instead (see there).
//!
//! Usage: hybrid ... [depth2=0] [batch=-1] [search=0]
//!
//! A negative budget skips AO*: the depth-first search solves the whole tree from the root (to test it).
//!
//! The data file holds one example per line, integers separated by spaces, the class in the last column (binary
//! features: the 'binary' or 'multi' encoding). Prints one JSON line with the result (the keys of
//! benchmarks/branches_run.py); the progress goes to stderr.

mod binary;
mod textbook;

use branches_rs::bits;
use branches_rs::data::{Data, Encoding};
use binary::{BinarySearch, PartialNode};
use branches_rs::engine::{Engine, Event, Limits, SolveResult, Status};
use branches_rs::memory::footprint;
use hashbrown::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::Instant;

const GB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Tolerance on the comparisons of values: the bounds passed to the children are rounded (lb + lambda - ub).
const EPS: f64 = 1e-12;

/// The keys of the memo are random 128-bit hashes: their low 64 bits are the hash.
#[derive(Default)]
struct KeyHasher(u64);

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

/// Maps with keys that are random 128-bit hashes.
type KeyMap<V> = HashMap<u128, V, BuildHasherDefault<KeyHasher>>;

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
struct Node {
    attribute: Option<usize>,
    children: [usize; 2],
    /// Examples of the majority class (the prediction), and the depth.
    pred_n: u32,
    depth: u32,
}

/// What the search of every tip shares.
struct Ctx<'a> {
    data: &'a Data,
    lambd: f64,
    n_total: f64,
    max_depth: u32,
    /// Random 128-bit code of each literal; a branch's key is the XOR of the codes of the literals of its path.
    zobrist: Vec<u128>,
    deadline: Instant,
    abort: AtomicBool,
    nodes: AtomicU64,
    /// Depth-two solver: whether it is used, the features of value 1 of each example, the class of each example.
    depth2: bool,
    /// Expansion study: lower bound given to the root of the depth-first search (an oracle target), and whether the memo
    /// is keyed by the set of examples and depth (as STreeD) rather than by the literals of the path.
    root_lb: f64,
    dataset_key: bool,
    features: Vec<Vec<u16>>,
    label: Vec<u8>,
}

/// A candidate split of a branch: its attribute, the examples and the majority count of its children.
#[derive(Clone, Copy)]
struct Cand {
    attribute: usize,
    n: [u32; 2],
    term: [u32; 2],
}

/// The depth-first search of one thread: its memo and buffers.
struct Worker<'a> {
    c: &'a Ctx<'a>,
    memo: KeyMap<Memo>,
    cap: usize,
    /// Per depth: the examples of the left child, of the right child, and of each class of the branch.
    left: Vec<Vec<u64>>,
    right: Vec<Vec<u64>>,
    by_class: Vec<Vec<u64>>,
    cands: Vec<Vec<Cand>>,
    counter: u64,
    /// Calls of solve: the branches visited (the expanded ones are counted by counter).
    visits: u64,
    /// Expansions by levels left (index min(r, 7)).
    by_r: [u64; 8],
    /// Depth-two solver: counts per class of the examples having each feature (k * q + f) and each pair of features
    /// (k * q * q + f1 * q + f2, f1 < f2).
    single: Vec<u32>,
    pair: Vec<u32>,
}

impl<'a> Worker<'a> {
    fn new(c: &'a Ctx<'a>, cap: usize) -> Self {
        let levels = c.max_depth.min(c.data.n_attributes as u32) as usize + 2;
        let (w, k) = (c.data.words, c.data.n_classes);
        Worker {
            c,
            memo: HashMap::default(),
            cap,
            left: vec![vec![0; w]; levels],
            right: vec![vec![0; w]; levels],
            by_class: vec![vec![0; k * w]; levels],
            cands: vec![Vec::new(); levels],
            counter: 0,
            visits: 0,
            by_r: [0; 8],
            single: if c.depth2 { vec![0; k * c.data.n_attributes] } else { Vec::new() },
            pair: if c.depth2 { vec![0; k * c.data.n_attributes * c.data.n_attributes] } else { Vec::new() },
        }
    }

    /// Number of examples and examples of the majority class of `s`.
    fn counts(&self, s: &[u64]) -> (u32, u32) {
        let n = bits::popcount(s);
        let best = (0..self.c.data.n_classes).map(|k| bits::popcount_and(s, self.c.data.class(k))).max().unwrap_or(0);
        (n, best)
    }

    /// Upper bound on the value of a branch with `n` examples, `term` of its majority class and `r` remaining depth.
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

    /// The candidate splits of `s` (at tree depth `depth`, buffers of that depth), with the class counts of each child.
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

    /// Checks the time limit every 1024 branches.
    #[inline]
    fn tick(&mut self) -> bool {
        self.counter += 1;
        if self.counter & 1023 == 0 {
            self.c.nodes.fetch_add(1024, Relaxed);
            if Instant::now() > self.c.deadline {
                self.c.abort.store(true, Relaxed);
            }
        }
        self.c.abort.load(Relaxed)
    }

    /// The value of branch `s` (key `key`, tree depth `depth`), exact or an upper bound at most `lb` (see the module
    /// documentation). After an abort, the values returned are meaningless.
    /// The key of branch `s` in the memo: the hash of its path, or of its examples and depth (Ctx::dataset_key).
    #[inline]
    fn memo_key(&self, s: &[u64], key: u128, depth: u32) -> u128 {
        if !self.c.dataset_key {
            return key;
        }
        let (mut a, mut b) = (0x9E3779B97F4A7C15u64 ^ depth as u64, 0xC2B2AE3D27D4EB4Fu64 ^ (depth as u64) << 32);
        for &w in s {
            a = (a ^ w).wrapping_mul(0xff51afd7ed558ccd);
            a ^= a >> 29;
            b = (b ^ w.rotate_left(17)).wrapping_mul(0xc4ceb9fe1a85ec53);
            b ^= b >> 31;
        }
        ((a as u128) << 64) | b as u128
    }

    fn solve(&mut self, s: &[u64], key: u128, depth: u32, lb: f64) -> (f64, bool) {
        self.visits += 1;
        let mkey = self.memo_key(s, key, depth);
        let c = self.c;
        let r = c.max_depth - depth;
        let (n, term) = self.counts(s);
        let t = term as f64 / c.n_total;
        let ub = self.ub(n, term, r);
        if r == 0 || ub <= t {
            return (t, true);
        }
        if ub <= lb {
            return (ub, false);
        }
        if let Some(m) = self.memo.get(&mkey) {
            if m.exact || m.value <= lb {
                return (m.value, m.exact);
            }
        }
        if self.tick() {
            return (ub, false);
        }
        self.by_r[(r as usize).min(7)] += 1;
        if r == 2 && c.depth2 {
            let (best, attribute) = self.depth_two(s, n, term);
            if self.memo.len() >= self.cap {
                self.memo.clear();
            }
            self.memo.insert(mkey, Memo { value: best, exact: true, attribute });
            return (best, true);
        }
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

    /// The optimal value of branch `s` (n examples, term of its majority class) with two levels left, and its best
    /// attribute (u16::MAX for a leaf), from the counts of its examples per class, feature and pair of features.
    fn depth_two(&mut self, s: &[u64], n: u32, term: u32) -> (f64, u16) {
        let c = self.c;
        let (q, k) = (c.data.n_attributes, c.data.n_classes);
        self.single.fill(0);
        self.pair.fill(0);
        let mut total = vec![0u32; k];
        for (w, &word) in s.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let i = w * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let y = c.label[i] as usize;
                total[y] += 1;
                let f = &c.features[i];
                let (single, pair) = (&mut self.single[y * q..(y + 1) * q], &mut self.pair[y * q * q..(y + 1) * q * q]);
                for (j, &a) in f.iter().enumerate() {
                    single[a as usize] += 1;
                    let row = &mut pair[a as usize * q..(a as usize + 1) * q];
                    for &b in &f[j + 1..] {
                        row[b as usize] += 1;
                    }
                }
            }
        }
        let (n_total, lambd) = (c.n_total, c.lambd);
        let t = term as f64 / n_total;
        let (mut best, mut attribute) = (t, u16::MAX);
        // The features that split the branch.
        let active: Vec<usize> = (0..q).filter(|&a| {
            let m: u32 = (0..k).map(|y| self.single[y * q + a]).sum();
            m > 0 && m < n
        }).collect();
        let pair = |y: usize, a: usize, b: usize| if a < b { self.pair[y * q * q + a * q + b] } else { self.pair[y * q * q + b * q + a] };
        let max_k = |f: &dyn Fn(usize) -> u32| (0..k).map(f).max().unwrap_or(0);
        for &a in &active {
            // Right child (feature a = 1) and left child (a = 0): as leaves, or split once more by the best feature b.
            let right_n = |y: usize| self.single[y * q + a];
            let left_n = |y: usize| total[y] - self.single[y * q + a];
            let mut right = max_k(&right_n) as f64 / n_total;
            let mut left = max_k(&left_n) as f64 / n_total;
            for &b in &active {
                if b == a {
                    continue;
                }
                // Right child split by b: examples with a = 1 and b = 1, and a = 1 and b = 0.
                let rr = max_k(&|y| pair(y, a, b));
                let rl = max_k(&|y| right_n(y) - pair(y, a, b));
                let v = -lambd + (rr + rl) as f64 / n_total;
                if v > right {
                    right = v;
                }
                // Left child split by b: examples with a = 0 and b = 1, and a = 0 and b = 0.
                let lr = max_k(&|y| self.single[y * q + b] - pair(y, a, b));
                let ll = max_k(&|y| left_n(y) - (self.single[y * q + b] - pair(y, a, b)));
                let v = -lambd + (lr + ll) as f64 / n_total;
                if v > left {
                    left = v;
                }
            }
            let v = -lambd + left + right;
            if v > best + EPS {
                best = v;
                attribute = a as u16;
            }
        }
        (best, attribute)
    }

    /// The optimal subtree of branch `s`, from the memo (solved again if it was cleared); None after an abort.
    fn subtree(&mut self, s: &[u64], key: u128, depth: u32, out: &mut Vec<Node>) -> Option<usize> {
        let c = self.c;
        let (n, term) = self.counts(s);
        let r = c.max_depth - depth;
        let index = out.len();
        out.push(Node { attribute: None, children: [0; 2], pred_n: term, depth });
        if r == 0 || self.ub(n, term, r) <= term as f64 / c.n_total {
            return Some(index);
        }
        let m = match self.memo.get(&self.memo_key(s, key, depth)) {
            Some(m) if m.exact => *m,
            _ => {
                self.solve(s, key, depth, f64::NEG_INFINITY);
                if c.abort.load(Relaxed) {
                    return None;
                }
                *self.memo.get(&self.memo_key(s, key, depth)).expect("solved branch in the memo")
            }
        };
        if m.attribute == u16::MAX {
            return Some(index);
        }
        let d = c.data;
        let a = m.attribute as usize;
        let mut child = vec![0u64; d.words];
        let mut children = [0; 2];
        for v in 0..2 {
            bits::and_to(&mut child, s, d.lit(d.offsets[a] + v));
            children[v] = self.subtree(&child.clone(), key ^ c.zobrist[d.offsets[a] + v], depth + 1, out)?;
        }
        out[index].attribute = Some(a);
        out[index].children = children;
        Some(index)
    }

    /// A greedy subtree of `s`: the split whose children as leaves classify the most examples, pruned for the
    /// objective. Returns its value.
    fn greedy(&mut self, s: &[u64], depth: u32, out: &mut Vec<Node>) -> f64 {
        let c = self.c;
        let (n, term) = self.counts(s);
        let t = term as f64 / c.n_total;
        let r = c.max_depth - depth;
        let index = out.len();
        out.push(Node { attribute: None, children: [0; 2], pred_n: term, depth });
        if r == 0 || self.ub(n, term, r) <= t {
            return t;
        }
        let cands = self.candidates(s, depth as usize);
        let Some(x) = cands.iter().max_by(|a, b| (a.term[0] + a.term[1]).cmp(&(b.term[0] + b.term[1])).then(b.attribute.cmp(&a.attribute))).copied() else {
            return t;
        };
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

/// A tip: its branch in the search graph, examples, key and depth.
struct Tip {
    branch: u32,
    s: Vec<u64>,
    key: u128,
    depth: u32,
}

/// The searches of `binary`, whatever the width of their identifiers.
trait Search {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult;
    fn root_complete(&self) -> bool;
    fn n_nodes(&self) -> usize;
    fn expansions(&self) -> u64;
    fn set_expand_sibling(&mut self, on: bool);
    fn tips(&mut self) -> Vec<(u32, Vec<usize>)>;
    fn close(&mut self, solved: &[(u32, f64)]);
    fn partial(&self) -> Vec<PartialNode>;
}

impl<const W: usize> Search for BinarySearch<W> {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult {
        Engine::solve(self, lambd, lim, cb)
    }
    fn root_complete(&self) -> bool {
        Engine::root_complete(self)
    }
    fn n_nodes(&self) -> usize {
        Engine::n_nodes(self)
    }
    fn expansions(&self) -> u64 {
        Engine::stats(self).expansions
    }
    fn set_expand_sibling(&mut self, on: bool) {
        self.expand_sibling = on;
    }
    fn tips(&mut self) -> Vec<(u32, Vec<usize>)> {
        BinarySearch::tips(self)
    }
    fn close(&mut self, solved: &[(u32, f64)]) {
        BinarySearch::close(self, solved)
    }
    fn partial(&self) -> Vec<PartialNode> {
        BinarySearch::partial(self)
    }
}

/// The binary search for the data, with identifiers of the smallest supported width (as engine::build).
fn make(data: Data, max_depth: Option<u32>) -> Box<dyn Search> {
    match data.id_words() {
        1 => Box::new(BinarySearch::<1>::new(data, max_depth)),
        2 => Box::new(BinarySearch::<2>::new(data, max_depth)),
        3 => Box::new(BinarySearch::<3>::new(data, max_depth)),
        4 => Box::new(BinarySearch::<4>::new(data, max_depth)),
        5..=6 => Box::new(BinarySearch::<6>::new(data, max_depth)),
        7..=8 => Box::new(BinarySearch::<8>::new(data, max_depth)),
        9..=12 => Box::new(BinarySearch::<12>::new(data, max_depth)),
        13..=16 => Box::new(BinarySearch::<16>::new(data, max_depth)),
        _ => panic!("At most 1024 literals (attribute, value) are supported."),
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Solves the tips in parallel, the largest first, each thread with its worker; returns the optimal value and
/// subtree of each tip solved before the time limit.
fn solve_tips(tips: &[Tip], workers: &mut [Worker], ctx: &Ctx) -> Vec<Option<(f64, Vec<Node>)>> {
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
                let (v, exact) = w.solve(&tip.s, tip.key, tip.depth, if tips.len() == 1 { ctx.root_lb } else { f64::NEG_INFINITY });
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: {} <data.txt> <encoding> <lambd> <max_depth> [time_limit=300] [budget_gb=16] [threads=4] [memo_gb=1] [depth2=0]", args[0]);
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("cannot read the data file");
    let rows: Vec<Vec<i64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().expect("integer data")).collect())
        .collect();
    let (n_rows, n_cols) = (rows.len(), rows[0].len());
    let values: Vec<i64> = rows.iter().flatten().copied().collect();
    let encoding = Encoding::parse(&args[2]).unwrap();
    assert!(encoding != Encoding::Ordinal, "binary features only: the 'binary' or 'multi' encoding");
    let lambd: f64 = args[3].parse().unwrap();
    let max_depth: u32 = args[4].parse().unwrap();
    let arg = |i: usize, default: f64| args.get(i).map_or(default, |s| s.parse().unwrap());
    let (time_limit, budget_gb, threads, memo_gb) = (arg(5, 300.0), arg(6, 16.0), (arg(7, 4.0) as usize).max(1), arg(8, 1.0));
    let max_depth = if max_depth == 0 { u32::MAX } else { max_depth };

    let start = Instant::now();
    let data = Data::new(&values, n_rows, n_cols, encoding).unwrap();
    let mut seed = 0x5EED_u64;
    let ctx = Ctx {
        data: &data,
        lambd,
        n_total: n_rows as f64,
        max_depth,
        zobrist: (0..data.n_lits).map(|_| ((splitmix(&mut seed) as u128) << 64) | splitmix(&mut seed) as u128).collect(),
        deadline: start + std::time::Duration::from_secs_f64(time_limit),
        abort: AtomicBool::new(false),
        nodes: AtomicU64::new(0),
        depth2: arg(9, 0.0) != 0.0,
        root_lb: args.get(15).map_or(f64::NEG_INFINITY, |s| s.parse().unwrap()),
        dataset_key: arg(16, 0.0) != 0.0,
        features: (0..n_rows).map(|i| (0..data.n_attributes).filter(|&a| data.lit(data.offsets[a] + 1)[i >> 6] >> (i & 63) & 1 == 1).map(|a| a as u16).collect()).collect(),
        label: (0..n_rows).map(|i| (0..data.n_classes).find(|&y| data.class(y)[i >> 6] >> (i & 63) & 1 == 1).unwrap_or(0) as u8).collect(),
    };
    let cap = (((memo_gb * GB) / threads as f64 / 48.0) as usize).max(1024); // About 48 bytes per entry of the memo.
    let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::new(&ctx, cap)).collect();
    let tip_of = |branch: u32, lits: &[usize]| {
        let mut s = data.full.clone();
        let mut key = 0u128;
        for &l in lits {
            bits::and_into(&mut s, data.lit(l));
            key ^= ctx.zobrist[l];
        }
        Tip { branch, s, key, depth: lits.len() as u32 }
    };

    // Textbook AO* (argument 11 = 1): one tip per iteration, children created when first reached.
    if arg(11, 0.0) == 1.0 {
        let mut t = textbook::Textbook::new(&data, lambd, max_depth, &ctx.zobrist);
        t.dataset_key = ctx.dataset_key;
        t.child_rule = arg(12, 0.0) as u32;
        t.batch = arg(13, 0.0) != 0.0;
        t.tie_break = arg(14, 0.0) as u32;
        let o = t.solve(ctx.deadline, (budget_gb * GB) as u64);
        println!(
            "{{\"completed\": {}, \"stopped_by_memory\": {}, \"runtime\": {:.4}, \"iterations\": {}, \"expansions\": {}, \"by_r\": {:?}, \"nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
            o.completed, t.stopped_by_memory, start.elapsed().as_secs_f64(), t.iterations, t.expansions, t.by_r, t.n_nodes(), o.objective, o.accuracy, o.splits, o.leaves, o.depth, footprint().unwrap_or(0) as f64 / GB
        );
        std::process::exit(0);
    }

    // Textbook hybrid (argument 11 = 2): the textbook AO* up to the memory budget, then rounds of parallel depth-first
    // search at the tips of its best partial solution tree, until its root is complete or the time limit.
    if arg(11, 0.0) == 2.0 {
        let mut t = textbook::Textbook::new(&data, lambd, max_depth, &ctx.zobrist);
        t.child_rule = 0;
        t.dataset_key = ctx.dataset_key;
        t.solve(ctx.deadline, (budget_gb * GB) as u64);
        let (switched, switch_time, expansions) = (t.stopped_by_memory, start.elapsed().as_secs_f64(), t.expansions);
        let mut subtrees: std::collections::HashMap<u32, Vec<Node>> = std::collections::HashMap::new();
        let (mut rounds, mut tips_solved, mut idle) = (0u64, 0u64, 0);
        if switched {
            eprintln!("Switched to the depth-first search at {:.1} s ({} expansions).", switch_time, expansions);
            while !t.root_complete() && Instant::now() < ctx.deadline {
                let mut tips: Vec<Tip> = t.tips().iter().map(|(b, lits)| tip_of(*b, &lits.iter().map(|&l| l as usize).collect::<Vec<_>>())).collect();
                idle = if tips.is_empty() { idle + 1 } else { 0 };
                if idle > 1000 {
                    break;
                }
                tips.sort_by_key(|x| std::cmp::Reverse(bits::popcount(&x.s)));
                let results = solve_tips(&tips, &mut workers, &ctx);
                let mut solved = Vec::new();
                for (tip, r) in tips.iter().zip(results) {
                    if let Some((v, tree)) = r {
                        solved.push((tip.branch, v));
                        subtrees.insert(tip.branch, tree);
                    }
                }
                tips_solved += solved.len() as u64;
                t.close(&solved);
                rounds += 1;
                if ctx.abort.load(Relaxed) {
                    break;
                }
            }
        }
        // The best tree found: solved tips replaced by their subtrees, the other tips by greedy subtrees after the switch.
        let (mut correct, mut splits, mut n_leaves, mut depth, mut greedy_tips) = (0u64, 0usize, 0usize, 0u32, 0usize);
        let leaves = t.leaves();
        splits += leaves.len().saturating_sub(1);
        for (b, lits, term, tip) in leaves {
            let mut tree = Vec::new();
            if let Some(sub) = (b != u32::MAX).then(|| subtrees.get(&b)).flatten() {
                tree = sub.clone();
            } else if tip && switched {
                let x = tip_of(b, &lits.iter().map(|&l| l as usize).collect::<Vec<_>>());
                workers[0].greedy(&x.s, x.depth, &mut tree);
                greedy_tips += 1;
            } else {
                tree.push(Node { attribute: None, children: [0; 2], pred_n: term, depth: lits.len() as u32 });
            }
            for n in &tree {
                if n.attribute.is_some() {
                    splits += 1;
                } else {
                    correct += n.pred_n as u64;
                    n_leaves += 1;
                    depth = depth.max(n.depth);
                }
            }
        }
        let accuracy = correct as f64 / n_rows as f64;
        let completed = t.root_complete();
        println!(
            "{{\"completed\": {}, \"stopped_by_memory\": {}, \"switched\": {}, \"switch_time\": {:.3}, \"expansions\": {}, \"rounds\": {}, \"tips_solved\": {}, \"greedy_tips\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"dfs_nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"leaves_compact\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
            completed, false, switched, switch_time, expansions, rounds, tips_solved, greedy_tips, start.elapsed().as_secs_f64(), t.n_nodes(), ctx.nodes.load(Relaxed),
            accuracy - lambd * splits as f64, accuracy, splits, n_leaves, n_leaves, depth, footprint().unwrap_or(0) as f64 / GB
        );
        std::process::exit(0);
    }

    // Test mode: the depth-first search from the root.
    if budget_gb < 0.0 {
        let root = tip_of(0, &[]);
        let r = solve_tips(std::slice::from_ref(&root), &mut workers, &ctx);
        let (objective, tree) = match r.into_iter().next().flatten() {
            Some((v, tree)) => (v, tree),
            None => {
                let mut tree = Vec::new();
                (workers[0].greedy(&root.s, 0, &mut tree), tree)
            }
        };
        let n_leaves = tree.iter().filter(|t| t.attribute.is_none()).count();
        let accuracy = tree.iter().filter(|t| t.attribute.is_none()).map(|t| t.pred_n as f64).sum::<f64>() / n_rows as f64;
        let depth = tree.iter().map(|t| t.depth).max().unwrap_or(0);
        println!(
            "{{\"completed\": {}, \"stopped_by_memory\": false, \"runtime\": {:.4}, \"expansions\": {}, \"visits\": {}, \"by_r\": {:?}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
            !ctx.abort.load(Relaxed),
            start.elapsed().as_secs_f64(),
            workers.iter().map(|w| w.counter).sum::<u64>(),
            workers.iter().map(|w| w.visits).sum::<u64>(),
            (0..8).map(|r| workers.iter().map(|w| w.by_r[r]).sum::<u64>()).collect::<Vec<_>>(),
            objective,
            accuracy,
            tree.len() - n_leaves,
            n_leaves,
            depth,
            footprint().unwrap_or(0) as f64 / GB
        );
        std::process::exit(0);
    }

    // 1. AO* up to the memory budget.
    let lim = Limits {
        n: u64::MAX,
        time_limit,
        print_iter: 100, // The time limit is checked at the progress reports.
        memory_limit: Some((budget_gb * GB) as u64),
        batch: if arg(10, -1.0) == -1.0 { usize::MAX } else { arg(10, -1.0).max(0.0) as usize }, // -2: serial, no sibling.
        threads,
    };
    let mut search = make(Data::new(&values, n_rows, n_cols, encoding).unwrap(), (max_depth != u32::MAX).then_some(max_depth));
    search.set_expand_sibling(arg(10, -1.0) != -2.0);
    let result = search.solve(lambd, &lim, &mut |event| {
        if let Event::Progress(i) = event {
            if i % 10000 == 0 {
                eprintln!("Iteration {} | Memory: {:.2} GB", i, footprint().unwrap_or(0) as f64 / GB);
            }
        }
        true
    });
    let switched = result.status == Status::MemoryLimit;
    let switch_time = start.elapsed().as_secs_f64();
    let nodes_ao = search.n_nodes();

    // 2. Rounds of depth-first search at the tips of the best partial solution tree.
    let mut subtrees: std::collections::HashMap<u32, Vec<Node>> = std::collections::HashMap::new();
    let (mut rounds, mut tips_solved) = (0u64, 0u64);
    if switched {
        eprintln!("Switched to the depth-first search at {:.1} s ({} branches).", switch_time, nodes_ao);
        let mut idle = 0;
        while !search.root_complete() && Instant::now() < ctx.deadline {
            let mut tips: Vec<Tip> = search.tips().iter().map(|(b, lits)| tip_of(*b, lits)).collect();
            // Without tips, the leaves reached are branches made complete through another parent (the search graph is
            // a DAG): the backpropagation updates the branches traversed, as in a round of the batch search.
            idle = if tips.is_empty() { idle + 1 } else { 0 };
            if idle > 1000 {
                break; // Safeguard: no progress.
            }
            tips.sort_by_key(|t| std::cmp::Reverse(bits::popcount(&t.s)));
            let results = solve_tips(&tips, &mut workers, &ctx);
            let mut solved = Vec::new();
            for (tip, r) in tips.iter().zip(results) {
                if let Some((v, tree)) = r {
                    solved.push((tip.branch, v));
                    subtrees.insert(tip.branch, tree);
                }
            }
            tips_solved += solved.len() as u64;
            search.close(&solved);
            rounds += 1;
            if ctx.abort.load(Relaxed) {
                break;
            }
        }
    }

    // 3. The incumbent, with the subtrees of the solved tips, and greedy subtrees at its other tips.
    let incumbent = search.partial();
    let mut correct = 0u64;
    let mut splits = incumbent.iter().filter(|t| t.attribute.is_some()).count();
    let (mut n_leaves, mut depth, mut greedy_tips) = (0usize, 0u32, 0usize);
    let mut leaf_counts = |nodes: &[Node], splits: &mut usize| {
        for n in nodes {
            if n.attribute.is_some() {
                *splits += 1;
            } else {
                correct += n.pred_n as u64;
                n_leaves += 1;
                depth = depth.max(n.depth);
            }
        }
    };
    for node in incumbent.iter().filter(|t| t.attribute.is_none()) {
        if let Some(tree) = subtrees.get(&node.branch) {
            leaf_counts(tree, &mut splits);
            continue;
        }
        // The examples of the leaf, from its literals: recomputed from the branch's path in the incumbent.
        let mut tree = Vec::new();
        let lits = path_literals(&incumbent, node, &data);
        let tip = tip_of(node.branch, &lits);
        if node.tip && switched {
            workers[0].greedy(&tip.s, tip.depth, &mut tree);
            greedy_tips += 1;
        } else {
            let term = (0..data.n_classes).map(|k| bits::popcount_and(&tip.s, data.class(k))).max().unwrap_or(0);
            tree.push(Node { attribute: None, children: [0; 2], pred_n: term, depth: tip.depth });
        }
        leaf_counts(&tree, &mut splits);
    }
    let accuracy = correct as f64 / n_rows as f64;
    let objective = accuracy - lambd * splits as f64;
    let completed = search.root_complete();
    let runtime = start.elapsed().as_secs_f64();
    let memory = footprint().unwrap_or(0) as f64 / GB;
    println!(
        "{{\"completed\": {}, \"stopped_by_memory\": false, \"switched\": {}, \"switch_time\": {:.3}, \"iterations\": {}, \"expansions\": {}, \"rounds\": {}, \"tips_solved\": {}, \"greedy_tips\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"dfs_nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"leaves_compact\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
        completed,
        switched,
        switch_time,
        result.iterations,
        search.expansions(),
        rounds,
        tips_solved,
        greedy_tips,
        runtime,
        nodes_ao,
        ctx.nodes.load(Relaxed),
        objective,
        accuracy,
        splits,
        n_leaves,
        n_leaves,
        depth,
        memory
    );
    std::process::exit(0); // Skip the teardown of the search graph.
}

/// The literals of the path from the root of `tree` to `leaf` (literal of value v of attribute a: offsets[a] + v).
fn path_literals(tree: &[PartialNode], leaf: &PartialNode, data: &Data) -> Vec<usize> {
    // Parent of each node, then the path up from the leaf.
    let mut parent = vec![(usize::MAX, 0usize); tree.len()];
    for (i, t) in tree.iter().enumerate() {
        if t.attribute.is_some() {
            parent[t.children[0]] = (i, 0);
            parent[t.children[1]] = (i, 1);
        }
    }
    let mut i = tree.iter().position(|t| std::ptr::eq(t, leaf)).expect("a node of the tree");
    let mut lits = Vec::new();
    while parent[i].0 != usize::MAX {
        let (p, v) = parent[i];
        lits.push(data.offsets[tree[p].attribute.unwrap()] + v);
        i = p;
    }
    lits
}
