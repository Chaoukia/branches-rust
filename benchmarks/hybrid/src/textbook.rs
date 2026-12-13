//! Textbook AO* for the objective of Branches over binary features, written for the experiments (rust/ is not used for
//! the search, only for the data and bit vectors).
//!
//! The search graph has OR nodes (branches: the terminal action or one of their splits) and AND nodes (splits: both
//! children must be solved). It differs from Branches in what an iteration creates:
//!
//! - Expanding an OR node evaluates all its splits from class counts (each child's examples and majority count give
//!   its bound, as for a new branch of Branches) but creates none of their children: a split stores the counts of its
//!   two children, and a child OR node is created only when the selection reaches it (looked up in the memo first:
//!   the graph is a DAG).
//! - An iteration selects one tip and expands it alone: from the root, the split of highest upper bound of each
//!   incomplete OR node, then the incomplete child of that split with the largest gap between its upper and lower
//!   bounds; no sibling is expanded.
//! - An OR node is complete as soon as its upper bound (the terminal action or its best split, by upper bounds) meets
//!   its lower bound (the best tree found below it: the terminal action or its best split, by lower bounds; a child
//!   not created counts as a leaf). This covers the terminal action proven optimal, a split whose children are both
//!   complete, and a solved split that no open split can beat.
//! - Children at the depth limit are leaves: their values are exact, so a branch with one level left is complete as
//!   soon as it is expanded, without creating any node.
//!
//! The values of the OR nodes on the selection path are recomputed from their children at each iteration (a child
//! shared by several parents may have changed through another one), then those of the path bottom-up after the
//! expansion.

use branches_rs::bits;
use branches_rs::data::Data;
use hashbrown::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

const NONE: u32 = u32::MAX;
const EPS: f64 = 1e-12;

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

/// An AND node: the split of an OR node with respect to an attribute. Its children (left: value 0, right: value 1)
/// are created when first reached; until then, their examples and majority counts give their bounds.
#[derive(Clone, Copy)]
struct Split {
    attribute: u16,
    child: [u32; 2],
    n: [u32; 2],
    term: [u32; 2],
}

/// An OR node: a branch.
struct OrNode {
    /// Zobrist hash of the literals of its path, and the literals.
    key: u128,
    lits: Vec<u16>,

    term: u32,
    depth: u32,
    /// Upper and lower bounds on its value (equal once complete).
    ub: f64,
    lb: f64,
    complete: bool,
    /// Index of its splits in Textbook::splits, NONE before its expansion.
    exp: u32,
    /// Its best split by lower bounds (NONE: the terminal action), and by upper bounds (to select).
    best: u32,
    sel: u32,
}

pub struct Textbook<'a> {
    data: &'a Data,
    lambd: f64,
    n_total: f64,
    max_depth: u32,
    zobrist: &'a [u128],
    nodes: Vec<OrNode>,
    splits: Vec<Vec<Split>>,
    memo: HashMap<u128, u32, BuildHasherDefault<KeyHasher>>,
    pub expansions: u64,
    /// Expansions by levels left (index min(r, 7)).
    pub by_r: [u64; 8],
    pub iterations: u64,
    /// Child of a selected split to go into: 0, the largest gap between its bounds; 1, the lowest lower bound (the rule
    /// of Branches: the child with the lowest value of its best tree found); 2, the most examples; 3, the largest upper
    /// bound.
    pub child_rule: u32,
    /// Batch rounds: each iteration expands all the tips of the best partial solution tree (both incomplete children of
    /// each selected split), still creating no child on expansion; the child rule is then unused.
    pub batch: bool,
    /// Ties between splits of equal upper bound (common: a split whose children are both new has the bound n/N - 3
    /// lambda): 0, the first attribute; 1, the higher lower bound (the better tree found so far), then the first.
    pub tie_break: u32,
    /// Expansion study: OR nodes identified by their set of examples and depth (as STreeD) rather than by the literals
    /// of their path: two paths reaching the same examples share the node.
    pub dataset_key: bool,
    pub stopped_by_memory: bool,
    s: Vec<u64>,
    by_class: Vec<u64>,
    path: Vec<u32>,
}

/// The result of a search.
pub struct Outcome {
    pub completed: bool,
    pub objective: f64,
    pub accuracy: f64,
    pub splits: usize,
    pub leaves: usize,
    pub depth: u32,
}

impl<'a> Textbook<'a> {
    pub fn new(data: &'a Data, lambd: f64, max_depth: u32, zobrist: &'a [u128]) -> Self {
        let mut t = Textbook {
            data,
            lambd,
            n_total: data.n_total as f64,
            max_depth,
            zobrist,
            nodes: Vec::new(),
            splits: Vec::new(),
            memo: HashMap::default(),
            expansions: 0,
            by_r: [0; 8],
            iterations: 0,
            child_rule: 0,
            batch: false,
            tie_break: 0,
            dataset_key: false,
            stopped_by_memory: false,
            s: vec![0; data.words],
            by_class: vec![0; data.n_classes * data.words],
            path: Vec::new(),
        };
        let term = (0..data.n_classes).map(|k| bits::popcount(data.class(k))).max().unwrap_or(0);
        t.create(0, Vec::new(), data.n_total as u32, term);
        t
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Bounds and completeness of a branch with `n` examples, `term` of its majority class and `r` levels left, not
    /// expanded.
    #[inline]
    fn bounds(&self, n: u32, term: u32, r: u32) -> (f64, f64, bool) {
        let t = term as f64 / self.n_total;
        if r == 0 {
            return (t, t, true);
        }
        let s = n as f64 / self.n_total - self.lambd;
        let u = if s > t { s } else { t };
        (u, t, u <= t + EPS)
    }

    fn create(&mut self, key: u128, lits: Vec<u16>, n: u32, term: u32) -> u32 {
        let depth = lits.len() as u32;
        let (ub, lb, complete) = self.bounds(n, term, self.max_depth - depth);
        let i = self.nodes.len() as u32;
        self.nodes.push(OrNode { key, lits, term, depth, ub, lb, complete, exp: NONE, best: NONE, sel: NONE });
        self.memo.insert(key, i);
        i
    }

    /// Bounds and completeness of child `v` of split `sp`, whose children have `r` levels left.
    #[inline]
    fn child(&self, sp: &Split, v: usize, r: u32) -> (f64, f64, bool) {
        if sp.child[v] != NONE {
            let c = &self.nodes[sp.child[v] as usize];
            (c.ub, c.lb, c.complete)
        } else {
            self.bounds(sp.n[v], sp.term[v], r)
        }
    }

    /// Recomputes the bounds of the expanded OR node `b` from its splits.
    fn evaluate(&mut self, b: u32) {
        let node = &self.nodes[b as usize];
        let r = self.max_depth - node.depth - 1;
        let t = node.term as f64 / self.n_total;
        let (mut ub, mut lb, mut best, mut sel, mut best_u, mut sel_l) = (t, t, NONE, NONE, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (i, sp) in self.splits[node.exp as usize].iter().enumerate() {
            let (u0, l0, _) = self.child(sp, 0, r);
            let (u1, l1, _) = self.child(sp, 1, r);
            let (eu, el) = (-self.lambd + u0 + u1, -self.lambd + l0 + l1);
            if eu > best_u + EPS || (self.tie_break == 1 && eu > best_u - EPS && el > sel_l + EPS) {
                best_u = if eu > best_u { eu } else { best_u };
                sel = i as u32;
                sel_l = el;
            }
            if el > lb {
                lb = el;
                best = i as u32;
            }
        }
        if best_u > ub {
            ub = best_u;
        }
        let node = &mut self.nodes[b as usize];
        node.ub = ub;
        node.lb = lb;
        node.best = best;
        node.sel = sel;
        node.complete = ub <= lb + EPS;
    }

    /// Expands the OR node `b`: evaluates all its splits from class counts, creating none of their children.
    fn expand(&mut self, b: u32) {
        self.expansions += 1;
        self.by_r[((self.max_depth - self.nodes[b as usize].depth) as usize).min(7)] += 1;
        let d = self.data;
        let (w, k) = (d.words, d.n_classes);
        self.s.copy_from_slice(&d.full);
        for &l in &self.nodes[b as usize].lits {
            bits::and_into(&mut self.s, d.lit(l as usize));
        }
        let mut totals = vec![0u32; k];
        for c in 0..k {
            bits::and_to(&mut self.by_class[c * w..(c + 1) * w], &self.s, d.class(c));
            totals[c] = bits::popcount(&self.by_class[c * w..(c + 1) * w]);
        }
        let n: u32 = totals.iter().sum();
        let mut splits = Vec::new();
        let mut right = vec![0u32; k];
        for a in 0..d.n_attributes {
            let lit = d.lit(d.offsets[a] + 1);
            let n_right = bits::popcount_and(&self.s, lit);
            if n_right == 0 || n_right == n {
                continue; // Degenerate (attributes of the path included).
            }
            let mut rest = n_right;
            for c in 0..k - 1 {
                right[c] = bits::popcount_and(&self.by_class[c * w..(c + 1) * w], lit);
                rest -= right[c];
            }
            right[k - 1] = rest;
            let (mut t0, mut t1) = (0, 0);
            for c in 0..k {
                t0 = t0.max(totals[c] - right[c]);
                t1 = t1.max(right[c]);
            }
            splits.push(Split { attribute: a as u16, child: [NONE; 2], n: [n - n_right, n_right], term: [t0, t1] });
        }
        self.nodes[b as usize].exp = self.splits.len() as u32;
        self.splits.push(splits);
        self.evaluate(b);
    }

    /// One iteration: selects a tip, creating the OR nodes reached for the first time, expands it, and updates the
    /// path bottom-up.
    fn step(&mut self) {
        self.iterations += 1;
        let mut path = std::mem::take(&mut self.path);
        path.clear();
        let mut b = 0u32;
        loop {
            path.push(b);
            if self.nodes[b as usize].exp == NONE {
                self.expand(b);
                break;
            }
            self.evaluate(b); // Its children may have changed through other parents.
            let node = &self.nodes[b as usize];
            if node.complete {
                break;
            }
            let (e, i) = (node.exp as usize, node.sel as usize);
            let r = self.max_depth - node.depth - 1;
            let sp = self.splits[e][i];
            // The incomplete child with the largest score (see child_rule).
            let mut v = NONE as usize;
            let mut best_score = f64::NEG_INFINITY;
            for c in 0..2 {
                let (u, l, done) = self.child(&sp, c, r);
                let score = match self.child_rule {
                    0 => u - l,
                    1 => -l,
                    2 => sp.n[c] as f64,
                    _ => u,
                };
                if !done && score > best_score {
                    best_score = score;
                    v = c;
                }
            }
            debug_assert!(v != NONE as usize, "a selected split has an incomplete child");
            b = self.child_node(b, i, v);
            if self.nodes[b as usize].complete {
                break; // Found complete in the memo: the path is updated.
            }
        }
        for &p in path.iter().rev() {
            if self.nodes[p as usize].exp != NONE {
                self.evaluate(p);
            }
        }
        self.path = path;
    }

    /// The child `v` of split `i` of the OR node `b`, created if it does not exist (looked up in the memo first).
    /// The key of the child of OR node `b` with the literal `lit` added: the hash of its path, or of its examples and
    /// depth (dataset_key).
    fn child_key(&mut self, b: u32, lit: usize) -> u128 {
        let node = &self.nodes[b as usize];
        if !self.dataset_key {
            return node.key ^ self.zobrist[lit];
        }
        let d = self.data;
        self.s.copy_from_slice(d.lit(lit));
        for &l in &node.lits {
            bits::and_into(&mut self.s, d.lit(l as usize));
        }
        let depth = node.depth as u64 + 1;
        let (mut a, mut c) = (0x9E3779B97F4A7C15u64 ^ depth, 0xC2B2AE3D27D4EB4Fu64 ^ depth << 32);
        for &w in &self.s {
            a = (a ^ w).wrapping_mul(0xff51afd7ed558ccd);
            a ^= a >> 29;
            c = (c ^ w.rotate_left(17)).wrapping_mul(0xc4ceb9fe1a85ec53);
            c ^= c >> 31;
        }
        ((a as u128) << 64) | c as u128
    }

    fn child_node(&mut self, b: u32, i: usize, v: usize) -> u32 {
        let (e, key) = (self.nodes[b as usize].exp as usize, self.nodes[b as usize].key);
        let sp = self.splits[e][i];
        if sp.child[v] != NONE {
            return sp.child[v];
        }
        let lit = self.data.offsets[sp.attribute as usize] + v;
        let _ = key;
        let k = self.child_key(b, lit);
        let id = match self.memo.get(&k) {
            Some(&id) => id,
            None => {
                let mut lits = self.nodes[b as usize].lits.clone();
                lits.push(lit as u16);
                self.create(k, lits, sp.n[v], sp.term[v])
            }
        };
        self.splits[e][i].child[v] = id;
        id
    }

    /// One batch round: collects the tips of the best partial solution tree (both incomplete children of the selected
    /// split of each incomplete OR node reached from the root, created if needed), expands them all, then updates the
    /// OR nodes traversed by decreasing depth.
    fn step_batch(&mut self) {
        self.iterations += 1;
        let mut internal: Vec<u32> = Vec::new();
        let mut tips: Vec<u32> = Vec::new();
        let mut seen: HashMap<u32, (), BuildHasherDefault<KeyHasher>> = HashMap::default();
        let mut stack = vec![0u32];
        while let Some(b) = stack.pop() {
            if seen.insert(b, ()).is_some() {
                continue; // Reached through another parent.
            }
            if self.nodes[b as usize].exp == NONE {
                tips.push(b);
                continue;
            }
            self.evaluate(b);
            if self.nodes[b as usize].complete {
                continue;
            }
            internal.push(b);
            let (e, i) = (self.nodes[b as usize].exp as usize, self.nodes[b as usize].sel as usize);
            let r = self.max_depth - self.nodes[b as usize].depth - 1;
            for v in 0..2 {
                let sp = self.splits[e][i];
                if self.child(&sp, v, r).2 {
                    continue;
                }
                let c = self.child_node(b, i, v);
                if !self.nodes[c as usize].complete {
                    stack.push(c);
                }
            }
        }
        for &t in &tips {
            if !self.nodes[t as usize].complete {
                self.expand(t);
            }
        }
        internal.sort_by_key(|&b| std::cmp::Reverse(self.nodes[b as usize].depth));
        for &b in &internal {
            self.evaluate(b);
        }
    }

    /// Hybrid search: the tips of the best partial solution tree (both incomplete children of the selected split of each
    /// incomplete OR node reached from the root, created if needed; the unexpanded ones are the tips), with the literals
    /// of their path. The OR nodes traversed are kept for `close`.
    pub fn tips(&mut self) -> Vec<(u32, Vec<u16>)> {
        let mut internal = std::mem::take(&mut self.path);
        internal.clear();
        let mut tips = Vec::new();
        let mut seen: HashMap<u32, (), BuildHasherDefault<KeyHasher>> = HashMap::default();
        let mut stack = vec![0u32];
        while let Some(b) = stack.pop() {
            if self.nodes[b as usize].complete || seen.insert(b, ()).is_some() {
                continue;
            }
            if self.nodes[b as usize].exp == NONE {
                tips.push((b, self.nodes[b as usize].lits.clone()));
                continue;
            }
            self.evaluate(b);
            if self.nodes[b as usize].complete {
                continue;
            }
            internal.push(b);
            let (e, i) = (self.nodes[b as usize].exp as usize, self.nodes[b as usize].sel as usize);
            let r = self.max_depth - self.nodes[b as usize].depth - 1;
            for v in 0..2 {
                let sp = self.splits[e][i];
                if !self.child(&sp, v, r).2 {
                    let c = self.child_node(b, i, v);
                    stack.push(c);
                }
            }
        }
        self.path = internal;
        tips
    }

    /// Hybrid search: makes the tips `solved` (OR node, optimal value) complete, then updates the OR nodes traversed by
    /// the last call to `tips` by decreasing depth. A solved tip stays unexpanded: its subtree is kept by the caller.
    pub fn close(&mut self, solved: &[(u32, f64)]) {
        for &(b, v) in solved {
            let n = &mut self.nodes[b as usize];
            n.ub = v;
            n.lb = v;
            n.complete = true;
        }
        let mut internal = std::mem::take(&mut self.path);
        internal.sort_by_key(|&b| std::cmp::Reverse(self.nodes[b as usize].depth));
        for &b in &internal {
            self.evaluate(b);
        }
        self.path = internal;
    }

    pub fn root_complete(&self) -> bool {
        self.nodes[0].complete
    }

    /// The leaves of the best tree found (the best splits by lower bounds followed from the root): (OR node or NONE for
    /// a child not created, literals of its path, majority count, whether it is a tip: not complete).
    pub fn leaves(&self) -> Vec<(u32, Vec<u16>, u32, bool)> {
        let mut out = Vec::new();
        let mut stack = vec![0u32];
        while let Some(b) = stack.pop() {
            let node = &self.nodes[b as usize];
            if node.exp == NONE || node.best == NONE {
                out.push((b, node.lits.clone(), node.term, !node.complete));
                continue;
            }
            let sp = self.splits[node.exp as usize][node.best as usize];
            let r = self.max_depth - node.depth - 1;
            for v in 0..2 {
                if sp.child[v] != NONE {
                    stack.push(sp.child[v]);
                } else {
                    let mut lits = node.lits.clone();
                    lits.push((self.data.offsets[sp.attribute as usize] + v) as u16);
                    out.push((NONE, lits, sp.term[v], !self.bounds(sp.n[v], sp.term[v], r).2));
                }
            }
        }
        out
    }

    /// Runs until the root is complete, the deadline, or the memory of the process exceeds `memory_limit` bytes (both
    /// checked every 1024 iterations).
    pub fn solve(&mut self, deadline: Instant, memory_limit: u64) -> Outcome {
        while !self.nodes[0].complete {
            if self.batch {
                self.step_batch();
            } else {
                self.step();
            }
            if self.iterations & 1023 == 0 {
                if Instant::now() > deadline {
                    break;
                }
                if branches_rs::memory::footprint().is_some_and(|f| f > memory_limit) {
                    self.stopped_by_memory = true;
                    break;
                }
            }
        }
        // The best tree found: the best splits by lower bounds followed from the root; a child not created is a leaf.
        let (mut correct, mut splits, mut leaves, mut depth) = (0u64, 0usize, 0usize, 0u32);
        let mut stack = vec![(0u32, None::<(u32, u32)>)]; // (node, or a leaf given by (majority count, depth))
        while let Some((b, leaf)) = stack.pop() {
            if let Some((term, d)) = leaf {
                correct += term as u64;
                leaves += 1;
                depth = depth.max(d);
                continue;
            }
            let node = &self.nodes[b as usize];
            if node.exp == NONE || node.best == NONE {
                correct += node.term as u64;
                leaves += 1;
                depth = depth.max(node.depth);
                continue;
            }
            splits += 1;
            let sp = self.splits[node.exp as usize][node.best as usize];
            for v in 0..2 {
                if sp.child[v] != NONE {
                    stack.push((sp.child[v], None));
                } else {
                    stack.push((0, Some((sp.term[v], node.depth + 1))));
                }
            }
        }
        let accuracy = correct as f64 / self.n_total;
        Outcome { completed: self.nodes[0].complete, objective: accuracy - self.lambd * splits as f64, accuracy, splits, leaves, depth }
    }
}
