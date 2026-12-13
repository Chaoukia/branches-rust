//! Standalone experiment: the search of Branches with the adaptive discretization of Literati (Upadhya and Cohen,
//! NeurIPS 2026) for numerical features. The core of Branches (rust/) is used as a library and not modified.
//!
//! The search is the serial AO* search of Branches on binary data (rust/src/binary.rs): same evaluation of a branch
//! (its value is an upper bound on the regularised accuracy of a tree rooted at it), same queues of splits, same
//! selection, same backpropagation, same expansion of the selected branch and its sibling. It differs in the splits a
//! branch can take and in the identity of a branch:
//!
//! - The candidate splits of a branch are not a fixed set of binary features but, as in Literati, the thresholds of
//!   a CART tree with `candidates + 1` leaves fitted on the examples of the branch (best-first growth by weighted
//!   Gini gain, thresholds halfway between consecutive values, as Literati's multivariate discretizer): at most
//!   `candidates` splits (feature, threshold), each sending the examples with x[feature] <= threshold to the left.
//!   The search is exact over the trees whose splits are chosen this way at every node, not over all trees.
//! - A branch is identified by the set of examples reaching it and its depth, like Literati's states, rather than
//!   by its literals: two paths reaching the same examples at the same depth share the same branch, whatever
//!   thresholds they used.
//!
//! A second discretizer, `quantile`, chooses the candidate splits of a branch as the `candidates` quantiles of every
//! feature over the examples of the branch (the thresholds are the values at k/candidates of the sorted examples of the
//! branch, k = 1, ..., candidates - 1, without duplicates): the global quantile binarisation of the paper, made
//! conditional on the branch. More candidates per branch than CART's, hence a larger search space and graph.
//!
//! Usage: adaptive <data.txt> <lambd> <max_depth> [time_limit=300] [memory_limit_gb=0] [candidates=16] [print_iter=10000] [discretizer=cart|quantile] [search=ao|textbook]
//!
//! search textbook: the textbook AO* of textbook.rs (children created when first reached, one tip per iteration, the
//! child of largest gap between its bounds) instead of the serial search of Branches.
//!
//! The data file holds one example per line, numbers separated by spaces, the class (an integer) in the last column.
//! Prints one JSON line with the result (the keys of benchmarks/branches_run.py); the progress goes to stderr.

use branches_rs::arena::Arena;
use branches_rs::bits;
use branches_rs::engine::{run, Event, Limits, Status, Stepper};
use branches_rs::heap;
use branches_rs::memory::footprint;
use hashbrown::HashTable;
use std::time::Instant;

mod textbook;

const NONE: u32 = u32::MAX;
const NO_CAND: u16 = u16::MAX;
const NO_KEY: u8 = u8::MAX;
const COMPLETE: u8 = 1;
const TERMINAL: u8 = 2;

/// The data: the features as floats (column-major), the classes as indicator bit vectors.
struct Data {
    n: usize,
    words: usize,
    m: usize,
    k: usize,
    /// x[j * n + i]: feature j of example i.
    x: Vec<f64>,
    y: Vec<u8>,
    /// Indicator vectors of the classes, `words` words each.
    classes: Vec<u64>,
    full: Vec<u64>,
}

impl Data {
    fn read(path: &str) -> Data {
        let text = std::fs::read_to_string(path).expect("cannot read the data file");
        let rows: Vec<Vec<f64>> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split_whitespace().map(|v| v.parse().expect("numerical data")).collect())
            .collect();
        let n = rows.len();
        let m = rows[0].len() - 1;
        let words = n.div_ceil(64);
        let mut x = vec![0.0; m * n];
        let mut y = vec![0u8; n];
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), m + 1, "ragged data");
            for j in 0..m {
                x[j * n + i] = r[j];
            }
            let c = r[m];
            assert!(c >= 0.0 && c < 256.0 && c.fract() == 0.0, "the class must be an integer in 0..256");
            y[i] = c as u8;
        }
        let k = *y.iter().max().unwrap() as usize + 1;
        let mut classes = vec![0u64; k * words];
        for (i, &c) in y.iter().enumerate() {
            classes[c as usize * words + (i >> 6)] |= 1u64 << (i & 63);
        }
        let mut full = vec![u64::MAX; words];
        if n % 64 != 0 {
            full[words - 1] = (1u64 << (n % 64)) - 1;
        }
        Data { n, words, m, k, x, y, classes, full }
    }

    #[inline(always)]
    fn class(&self, c: usize) -> &[u64] {
        &self.classes[c * self.words..(c + 1) * self.words]
    }

    #[inline(always)]
    fn x(&self, j: usize, i: usize) -> f64 {
        self.x[j * self.n + i]
    }
}

/// A branch (see rust/src/graph.rs); its bit vector is in the arena of bit vectors at its own index.
#[derive(Clone, Copy, Debug)]
struct Node {
    /// Upper bound on the optimal value of the branch.
    value: f64,
    /// Best value calculated so far.
    value_greedy: f64,
    /// Hash of (bit vector, depth).
    hash: u64,
    n: u32,
    pred_n: u32,
    /// Index of the expansion of the branch, NONE if it has not been expanded.
    exp: u32,
    depth: u16,
    /// The optimal candidate split, NO_CAND if none.
    cand_opt: u16,
    pred: u8,
    flags: u8,
}

impl Node {
    #[inline(always)]
    fn complete(&self) -> bool {
        self.flags & COMPLETE != 0
    }
    #[inline(always)]
    fn terminal(&self) -> bool {
        self.flags & TERMINAL != 0
    }
    #[inline(always)]
    fn value_terminal(&self, n_total: f64) -> f64 {
        self.pred_n as f64 / n_total
    }
}

/// An entry of the queue of a branch: its split with respect to a candidate (see rust/src/binary.rs).
#[derive(Clone, Copy, Debug)]
struct Entry {
    value: f64,
    children: [u32; 2],
    cand: u16,
    mask: u8,
    key: u8,
}

/// The expansion of a branch: its queue (after its compaction, only the entry of its optimal candidate) and its
/// candidate splits (feature, threshold).
struct Expansion {
    entries: Box<[Entry]>,
    cands: Box<[(u16, f64)]>,
}

#[inline(always)]
fn value_complete(e: &Entry, nodes: &Arena<Node>) -> f64 {
    match e.mask {
        3 => 0.0,
        2 => nodes[e.children[0]].value,
        1 => nodes[e.children[1]].value,
        _ => nodes[e.children[0]].value + nodes[e.children[1]].value,
    }
}

#[inline(always)]
fn better(a: &Entry, b: &Entry, nodes: &Arena<Node>) -> bool {
    if a.value != b.value {
        return a.value > b.value;
    }
    let (ca, cb) = (value_complete(a, nodes), value_complete(b, nodes));
    if ca != cb {
        return ca > cb;
    }
    a.cand < b.cand
}

/// Arena of the bit vectors of the branches, in chunks of about 8 MB that are never reallocated.
struct BvArena {
    words: usize,
    per_chunk: usize,
    chunks: Vec<Vec<u64>>,
    len: usize,
}

impl BvArena {
    fn new(words: usize) -> Self {
        BvArena { words, per_chunk: ((1 << 20) / words).max(1), chunks: Vec::new(), len: 0 }
    }

    fn push(&mut self, bv: &[u64]) -> u32 {
        if self.len % self.per_chunk == 0 {
            self.chunks.push(Vec::with_capacity(self.per_chunk * self.words));
        }
        self.chunks.last_mut().unwrap().extend_from_slice(bv);
        self.len += 1;
        (self.len - 1) as u32
    }

    #[inline(always)]
    fn get(&self, i: u32) -> &[u64] {
        let i = i as usize;
        let (c, r) = (i / self.per_chunk, i % self.per_chunk);
        &self.chunks[c][r * self.words..(r + 1) * self.words]
    }
}

#[inline]
fn hash_bv(bv: &[u64], depth: u16) -> u64 {
    let mut h = 0x9E3779B97F4A7C15u64 ^ (depth as u64).wrapping_mul(0xD6E8FEB86659FD93);
    for &w in bv {
        h = (h ^ w).wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 29;
    }
    h
}

#[inline]
fn majority_lowest(counts: &[u32]) -> (u8, u32) {
    let mut best = 0;
    for c in 1..counts.len() {
        if counts[c] > counts[best] {
            best = c;
        }
    }
    (best as u8, counts[best])
}

#[inline]
fn gini(counts: &[u32], n: u32) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let n = n as f64;
    1.0 - counts.iter().map(|&c| (c as f64 / n).powi(2)).sum::<f64>()
}

struct CartSplit {
    feature: usize,
    threshold: f64,
    gain: f64,
    imp_l: f64,
    imp_r: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Discretizer {
    Cart,
    Quantile,
}

struct Search {
    data: Data,
    discretizer: Discretizer,
    lambd: f64,
    n_total: f64,
    max_depth: u32,
    candidates: usize,
    nodes: Arena<Node>,
    bvs: BvArena,
    table: HashTable<u32>,
    exps: Vec<Expansion>,
    root: u32,
    expansions: u64,
    // Buffers.
    path: Vec<u32>,
    treated: Vec<u32>,
    generation: u32,
    idx: Vec<u32>,
    bv_l: Vec<u64>,
    bv_r: Vec<u64>,
    counts: Vec<u32>,
    cands: Vec<(u16, f64)>,
    entries: Vec<Entry>,
    sort_buf: Vec<(f64, u8)>,
}

impl Search {
    fn new(data: Data, max_depth: u32, candidates: usize, discretizer: Discretizer) -> Self {
        let (words, k) = (data.words, data.k);
        Search {
            discretizer,
            lambd: 0.0,
            n_total: data.n as f64,
            max_depth,
            candidates,
            nodes: Arena::new(),
            bvs: BvArena::new(words),
            table: HashTable::new(),
            exps: Vec::new(),
            root: NONE,
            expansions: 0,
            path: Vec::new(),
            treated: vec![0; if discretizer == Discretizer::Cart { candidates.max(1) } else { candidates * data.m }],
            generation: 0,
            idx: Vec::new(),
            bv_l: vec![0; words],
            bv_r: vec![0; words],
            counts: vec![0; k],
            cands: Vec::new(),
            entries: Vec::new(),
            sort_buf: Vec::new(),
            data,
        }
    }

    /// A new branch with class counts `counts` at depth `depth`, evaluated as Branches does (graph::new_node).
    fn new_node(&self, counts: &[u32], depth: u16, hash: u64) -> Node {
        let n: u32 = counts.iter().sum();
        let (pred, pred_n) = majority_lowest(counts);
        let value_terminal = pred_n as f64 / self.n_total;
        let mut node = Node { value: value_terminal, value_greedy: value_terminal, hash, n, pred_n, exp: NONE, depth, cand_opt: NO_CAND, pred, flags: 0 };
        if (depth as u32) < self.max_depth {
            let value_split = -self.lambd + n as f64 / self.n_total;
            node.value = if value_terminal > value_split { value_terminal } else { value_split };
            if node.value == value_terminal {
                node.flags = COMPLETE | TERMINAL;
            }
        } else {
            node.flags = COMPLETE | TERMINAL;
        }
        node
    }

    fn find(&self, bv: &[u64], depth: u16, hash: u64) -> Option<u32> {
        let (nodes, bvs) = (&self.nodes, &self.bvs);
        self.table.find(hash, |&i| nodes[i].hash == hash && nodes[i].depth == depth && bvs.get(i) == bv).copied()
    }

    fn insert(&mut self, node: Node, bv: &[u64]) -> u32 {
        let Search { nodes, bvs, table, .. } = self;
        let i = nodes.push(node);
        let j = bvs.push(bv);
        debug_assert_eq!(i, j);
        table.insert_unique(node.hash, i, |&x| nodes[x].hash);
        i
    }

    /// The child of the branch being expanded whose bit vector is `bv`: found in the memo, or created and stored.
    fn child(&mut self, bv: &[u64], depth: u16) -> (u32, Node) {
        let h = hash_bv(bv, depth);
        if let Some(i) = self.find(bv, depth, h) {
            return (i, self.nodes[i]);
        }
        for c in 0..self.data.k {
            self.counts[c] = bits::popcount_and(bv, self.data.class(c));
        }
        let node = self.new_node(&self.counts, depth, h);
        (self.insert(node, bv), node)
    }

    /// Best split of a CART node (its examples `idx`) across all features, as Literati's find_best_split: the
    /// largest Gini gain, ties kept to the first found (lowest feature, lowest threshold).
    fn cart_best_split(&mut self, idx: &[u32], parent_imp: f64) -> Option<CartSplit> {
        let (k, n) = (self.data.k, idx.len());
        if n < 2 {
            return None;
        }
        let mut total = vec![0u32; k];
        for &i in idx {
            total[self.data.y[i as usize] as usize] += 1;
        }
        let mut best: Option<CartSplit> = None;
        let mut best_gain = 0.0;
        let mut left = vec![0u32; k];
        let mut right = vec![0u32; k];
        let mut buf = std::mem::take(&mut self.sort_buf);
        for j in 0..self.data.m {
            buf.clear();
            buf.extend(idx.iter().map(|&i| (self.data.x(j, i as usize), self.data.y[i as usize])));
            buf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            left.fill(0);
            right.copy_from_slice(&total);
            for i in 0..n - 1 {
                let c = buf[i].1 as usize;
                left[c] += 1;
                right[c] -= 1;
                if buf[i].0 == buf[i + 1].0 {
                    continue;
                }
                let (nl, nr) = ((i + 1) as u32, (n - i - 1) as u32);
                let (imp_l, imp_r) = (gini(&left, nl), gini(&right, nr));
                let gain = parent_imp - (nl as f64 / n as f64) * imp_l - (nr as f64 / n as f64) * imp_r;
                if gain > best_gain && gain > 1e-15 {
                    best_gain = gain;
                    best = Some(CartSplit { feature: j, threshold: (buf[i].0 + buf[i + 1].0) / 2.0, gain, imp_l, imp_r });
                }
            }
        }
        self.sort_buf = buf;
        best
    }

    /// Candidate splits of the branch whose examples are `idx`: the splits of a CART tree with `candidates + 1`
    /// leaves grown best-first by weighted gain (Literati's multivariate discretizer), as distinct (feature,
    /// threshold) pairs sorted by feature then threshold.
    fn cart_candidates(&mut self, idx: &[u32], out: &mut Vec<(u16, f64)>) {
        out.clear();
        let k = self.data.k;
        let mut counts = vec![0u32; k];
        for &i in idx {
            counts[self.data.y[i as usize] as usize] += 1;
        }
        let imp = gini(&counts, idx.len() as u32);
        let split = self.cart_best_split(idx, imp);
        // CART nodes: (examples, pending split); a heap of (weighted gain, creation id, node) for the leaves to split.
        let mut cnodes: Vec<(Vec<u32>, Option<CartSplit>)> = vec![(idx.to_vec(), split)];
        let mut heap: Vec<(f64, usize)> = Vec::new();
        if let Some(s) = &cnodes[0].1 {
            heap.push((s.gain * idx.len() as f64, 0));
        }
        let pop = |heap: &mut Vec<(f64, usize)>| -> Option<usize> {
            // Largest weighted gain; among equal gains (within 1e-12), the oldest node, as Literati.
            let mut best = 0;
            for i in 1..heap.len() {
                let (g, id) = heap[i];
                let (gb, idb) = heap[best];
                if ((g - gb).abs() < 1e-12 && id < idb) || ((g - gb).abs() >= 1e-12 && g > gb) {
                    best = i;
                }
            }
            (!heap.is_empty()).then(|| heap.swap_remove(best).1)
        };
        let mut leaves = 1;
        while leaves < self.candidates + 1 {
            let Some(p) = pop(&mut heap) else { break };
            let split = cnodes[p].1.take().unwrap();
            let parent_idx = std::mem::take(&mut cnodes[p].0);
            out.push((split.feature as u16, split.threshold));
            let (mut l, mut r) = (Vec::new(), Vec::new());
            for &i in &parent_idx {
                if self.data.x(split.feature, i as usize) <= split.threshold {
                    l.push(i);
                } else {
                    r.push(i);
                }
            }
            for (sub, imp) in [(l, split.imp_l), (r, split.imp_r)] {
                let s = self.cart_best_split(&sub, imp);
                let id = cnodes.len();
                if let Some(s) = &s {
                    heap.push((s.gain * sub.len() as f64, id));
                }
                cnodes.push((sub, s));
            }
            leaves += 1;
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.partial_cmp(&b.1).unwrap()));
        out.dedup();
    }

    /// Candidate splits of the branch whose examples are `idx` with the quantile discretizer: for every feature, its
    /// quantiles over the examples of the branch (the values at positions k * n / candidates of the sorted values),
    /// without duplicates and without the maximum (a degenerate split).
    fn quantile_candidates(&mut self, idx: &[u32], out: &mut Vec<(u16, f64)>) {
        out.clear();
        let n = idx.len();
        let mut values: Vec<f64> = Vec::with_capacity(n);
        for j in 0..self.data.m {
            values.clear();
            values.extend(idx.iter().map(|&i| self.data.x(j, i as usize)));
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let max = values[n - 1];
            let mut last = f64::NAN;
            for q in 1..self.candidates {
                let t = values[(q * n / self.candidates).min(n - 1)];
                if t != last && t < max {
                    out.push((j as u16, t));
                    last = t;
                }
            }
        }
    }

    /// Expands branch `b`: computes its candidate splits and its queue (BinarySearch::plan + apply, serially).
    fn expand(&mut self, b: u32) {
        let node = self.nodes[b];
        debug_assert!(node.exp == NONE);
        let (words, k, n) = (self.data.words, self.data.k, self.data.n);
        let depth = node.depth + 1;
        let mut idx = std::mem::take(&mut self.idx);
        idx.clear();
        {
            let bv = self.bvs.get(b);
            for (w, &word) in bv.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    idx.push((w * 64 + x.trailing_zeros() as usize) as u32);
                    x &= x - 1;
                }
            }
        }
        let mut cands = std::mem::take(&mut self.cands);
        match self.discretizer {
            Discretizer::Cart => self.cart_candidates(&idx, &mut cands),
            Discretizer::Quantile => self.quantile_candidates(&idx, &mut cands),
        }

        let lambd = self.lambd;
        let mut value_greedy = node.value_greedy;
        let mut cand_opt = node.cand_opt;
        let mut entries = std::mem::take(&mut self.entries);
        entries.clear();
        let mut bv_l = std::mem::take(&mut self.bv_l);
        let mut bv_r = std::mem::take(&mut self.bv_r);
        for (ci, &(j, t)) in cands.iter().enumerate() {
            bv_r.fill(0);
            for &i in &idx {
                if self.data.x(j as usize, i as usize) > t {
                    bv_r[(i >> 6) as usize] |= 1u64 << (i & 63);
                }
            }
            let n_r = bits::popcount(&bv_r);
            if n_r == 0 || n_r == node.n {
                continue; // Degenerate split.
            }
            {
                let bv = self.bvs.get(b);
                for w in 0..words {
                    bv_l[w] = bv[w] & !bv_r[w];
                }
            }
            let (l, nl) = self.child(&bv_l, depth);
            let (r, nr) = self.child(&bv_r, depth);
            let value = nl.value + nr.value;
            let mut mask = 0u8;
            let mut key = NO_KEY;
            let mut value_greedy_min = f64::INFINITY;
            if !nl.complete() {
                mask |= 1;
                key = 0;
                value_greedy_min = nl.value_greedy;
            }
            if !nr.complete() {
                mask |= 2;
                if nr.value_greedy < value_greedy_min {
                    key = 1;
                }
            }
            entries.push(Entry { value, children: [l, r], cand: ci as u16, mask, key });
            let value_children_greedy = -lambd + nl.value_greedy + nr.value_greedy;
            if value_children_greedy > value_greedy {
                cand_opt = ci as u16;
                value_greedy = value_children_greedy;
            }
        }
        let _ = (k, n);
        {
            let nodes = &self.nodes;
            heap::heapify(&mut entries, |a, b| better(a, b, nodes));
        }
        let mut updated = node;
        updated.value_greedy = value_greedy;
        updated.cand_opt = cand_opt;
        let value_terminal = updated.value_terminal(self.n_total);
        if let Some(top) = entries.first() {
            updated.value = top.value - lambd;
            if top.mask == 0 {
                updated.flags |= COMPLETE;
            }
            if updated.value <= value_terminal {
                updated.flags |= COMPLETE | TERMINAL;
                updated.value = value_terminal;
            }
        } else {
            updated.flags |= COMPLETE | TERMINAL;
            updated.value = value_terminal;
        }
        updated.exp = self.exps.len() as u32;
        self.exps.push(Expansion { entries: entries.clone().into_boxed_slice(), cands: cands.clone().into_boxed_slice() });
        self.expansions += 1;
        self.nodes[b] = updated;
        self.idx = idx;
        self.cands = cands;
        self.entries = entries;
        self.bv_l = bv_l;
        self.bv_r = bv_r;
        if updated.complete() {
            self.compact(b);
        }
    }

    /// Releases the queue of a complete branch, keeping only the entry of its optimal candidate.
    fn compact(&mut self, b: u32) {
        let node = self.nodes[b];
        let e = node.exp as usize;
        let kept: Box<[Entry]> = if node.terminal() || node.cand_opt == NO_CAND {
            Vec::new().into_boxed_slice()
        } else {
            let entry = *self.exps[e].entries.iter().find(|x| x.cand == node.cand_opt).expect("optimal candidate in the queue");
            vec![entry].into_boxed_slice()
        };
        self.exps[e].entries = kept;
    }

    /// Backpropagation at a parent (BinarySearch::update_parent).
    fn update_parent(&mut self, pi: u32) {
        let lambd = self.lambd;
        let n_total = self.n_total;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.treated.fill(0);
            self.generation = 1;
        }
        let generation = self.generation;
        let e = self.nodes[pi].exp as usize;
        loop {
            let top = self.exps[e].entries[0];
            let c = top.cand as usize;
            if self.treated[c] == generation {
                break;
            }
            if top.mask == 0 {
                let p = &mut self.nodes[pi];
                p.flags |= COMPLETE;
                p.cand_opt = top.cand;
                let x = -lambd + top.value;
                if x > p.value_greedy {
                    p.value_greedy = x;
                }
                let value_terminal = p.value_terminal(n_total);
                p.value = if x > value_terminal { x } else { value_terminal };
                if p.value == value_terminal {
                    p.flags |= TERMINAL;
                    p.cand_opt = NO_CAND;
                }
                return;
            }
            let value_complete = value_complete(&top, &self.nodes);
            let mut value = value_complete;
            let mut value_greedy = value_complete;
            let mut value_greedy_min = f64::INFINITY;
            let mut key = top.key;
            let mut discard = 0u8;
            for c in 0..2 {
                if (top.mask >> c) & 1 == 0 {
                    continue;
                }
                let child = &self.nodes[top.children[c]];
                value += child.value;
                value_greedy += child.value_greedy;
                if child.complete() {
                    discard |= 1 << c;
                } else if child.value_greedy < value_greedy_min {
                    value_greedy_min = child.value_greedy;
                    key = c as u8;
                }
            }
            let mask = top.mask & !discard;
            let value_greedy = -lambd + value_greedy;
            let p = &mut self.nodes[pi];
            if value_greedy > p.value_greedy {
                p.cand_opt = top.cand;
                p.value_greedy = value_greedy;
            }
            let entry = Entry { value, children: top.children, cand: top.cand, mask, key };
            let nodes = &self.nodes;
            heap::replace_top(&mut self.exps[e].entries, entry, |a, b| better(a, b, nodes));
            self.treated[c] = generation;
        }
        let top = self.exps[e].entries[0];
        let p = &mut self.nodes[pi];
        let value_terminal = p.value_terminal(n_total);
        let x = -lambd + top.value;
        p.value = if value_terminal > x { value_terminal } else { x };
        if p.value == value_terminal {
            p.flags |= COMPLETE | TERMINAL;
            p.cand_opt = NO_CAND;
            return;
        }
        if top.mask == 0 {
            p.flags |= COMPLETE;
        }
    }

    fn select(&mut self) {
        self.path.clear();
        let mut b = self.root;
        self.path.push(b);
        loop {
            let node = &self.nodes[b];
            if node.exp == NONE || node.complete() {
                break;
            }
            let top = &self.exps[node.exp as usize].entries[0];
            debug_assert!(top.key != NO_KEY);
            b = top.children[top.key as usize];
            self.path.push(b);
        }
    }

    fn initialise(&mut self) {
        let counts: Vec<u32> = (0..self.data.k).map(|c| bits::popcount(self.data.class(c))).collect();
        let full = self.data.full.clone();
        let h = hash_bv(&full, 0);
        let root = self.new_node(&counts, 0, h);
        self.root = self.insert(root, &full);
        if !root.complete() {
            self.expand(self.root);
        }
    }

    /// The tree: (split (feature, threshold) or None, children, prediction, depth); the root is node 0.
    #[allow(clippy::type_complexity)]
    fn tree(&self) -> Vec<(Option<(usize, f64)>, [usize; 2], u8, u32)> {
        let mut tree = Vec::new();
        let mut stack = vec![(self.root, usize::MAX, 0usize)];
        while let Some((b, parent, position)) = stack.pop() {
            let n = &self.nodes[b];
            let index = tree.len();
            let split = if n.terminal() || n.exp == NONE || n.cand_opt == NO_CAND {
                None
            } else {
                let exp = &self.exps[n.exp as usize];
                exp.entries.iter().find(|e| e.cand == n.cand_opt).map(|e| {
                    let (j, t) = exp.cands[e.cand as usize];
                    ((j as usize, t), e.children)
                })
            };
            tree.push((split.map(|s| s.0), [usize::MAX; 2], n.pred, n.depth as u32));
            if parent != usize::MAX {
                tree[parent].1[position] = index;
            }
            if let Some((_, children)) = split {
                stack.push((children[1], index, 1));
                stack.push((children[0], index, 0));
            }
        }
        tree
    }
}

impl Stepper for Search {
    fn root_complete(&self) -> bool {
        self.nodes[self.root].complete()
    }

    /// One iteration: the selected branch and its sibling are expanded, then the path is backpropagated.
    fn step(&mut self) {
        self.select();
        let path = std::mem::take(&mut self.path);
        let b = path[path.len() - 1];
        let parent = path[path.len() - 2];
        let top = self.exps[self.nodes[parent].exp as usize].entries[0];
        let sibling = top.children[1 - top.key as usize];
        if !self.nodes[b].complete() {
            self.expand(b);
        }
        let s = self.nodes[sibling];
        if !s.complete() && s.exp == NONE {
            self.expand(sibling);
        }
        for i in (0..path.len() - 1).rev() {
            let p = path[i];
            self.update_parent(p);
            if self.nodes[p].complete() {
                self.compact(p);
            }
        }
        self.path = path;
    }

    /// The batch search is not implemented: a round is one serial iteration.
    fn step_batch(&mut self, _k: usize) {
        self.step();
    }

    fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    fn pending_growth(&self, headroom: usize) -> u64 {
        if self.table.len() + headroom < self.table.capacity() {
            return 0;
        }
        let capacity = (2 * self.table.capacity()).max(1024);
        ((capacity * 8 / 7).next_power_of_two() * 5) as u64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <data.txt> <lambd> <max_depth> [time_limit=300] [memory_limit_gb=0] [candidates=16] [print_iter=10000] [discretizer=cart|quantile]", args[0]);
        std::process::exit(2);
    }
    let arg = |i: usize, default: f64| args.get(i).map_or(default, |s| s.parse().unwrap());
    let data = Data::read(&args[1]);
    let lambd: f64 = args[2].parse().unwrap();
    let max_depth = arg(3, 0.0) as u32;
    let memory_limit_gb = arg(5, 0.0);
    let lim = Limits {
        n: u64::MAX,
        time_limit: arg(4, 300.0),
        print_iter: arg(7, 10000.0) as u64,
        memory_limit: (memory_limit_gb > 0.0).then(|| (memory_limit_gb * 1024f64.powi(3)) as u64),
        batch: 0,
        threads: 0,
    };
    let discretizer = match args.get(8).map(String::as_str) {
        None | Some("cart") => Discretizer::Cart,
        Some("quantile") => Discretizer::Quantile,
        Some(d) => panic!("unknown discretizer {d}: cart or quantile"),
    };
    let mut search = Search::new(data, if max_depth == 0 { u32::MAX } else { max_depth }, arg(6, 16.0) as usize, discretizer);
    search.lambd = lambd;
    let start = Instant::now();
    if args.get(9).map(String::as_str) == Some("textbook") {
        let mut t = textbook::Textbook::new(search);
        let (objective, accuracy, splits, leaves, depth) = t.solve(start + std::time::Duration::from_secs_f64(lim.time_limit), lim.memory_limit);
        println!(
            "{{\"completed\": {}, \"stopped_by_memory\": {}, \"iterations\": {}, \"expansions\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
            t.complete(), t.stopped_by_memory, t.iterations, t.expansions, start.elapsed().as_secs_f64(), t.n_nodes(), objective, accuracy, splits, leaves, depth,
            footprint().unwrap_or(0) as f64 / 1024f64.powi(3),
        );
        return;
    }
    search.initialise();
    let result = run(&mut search, &lim, &mut |event| {
        if let Event::Progress(i) = event {
            eprintln!("Iteration {} | Memory: {:.2} GB", i, footprint().unwrap_or(0) as f64 / 1024f64.powi(3));
        }
        true
    });
    let runtime = start.elapsed().as_secs_f64();

    let tree = search.tree();
    let data = &search.data;
    let mut correct = 0;
    for i in 0..data.n {
        let mut node = 0;
        while let Some((j, t)) = tree[node].0 {
            node = if data.x(j, i) <= t { tree[node].1[0] } else { tree[node].1[1] };
        }
        correct += (tree[node].2 == data.y[i]) as usize;
    }
    let accuracy = correct as f64 / data.n as f64;
    let leaves = tree.iter().filter(|t| t.0.is_none()).count();
    let splits = tree.len() - leaves;
    let depth = tree.iter().filter(|t| t.0.is_none()).map(|t| t.3).max().unwrap_or(0);
    println!(
        "{{\"completed\": {}, \"stopped_by_memory\": {}, \"status\": \"{}\", \"iterations\": {}, \"expansions\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"max_rss_gb\": {:.3}}}",
        search.root_complete(),
        result.status == Status::MemoryLimit,
        result.status.as_str(),
        result.iterations,
        search.expansions,
        runtime,
        search.n_nodes(),
        accuracy - lambd * splits as f64,
        accuracy,
        splits,
        leaves,
        depth,
        footprint().unwrap_or(0) as f64 / 1024f64.powi(3),
    );
}
