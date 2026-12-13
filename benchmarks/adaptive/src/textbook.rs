//! Textbook AO* with the adaptive discretization of this crate (the candidate splits of a branch are computed from its
//! examples, Literati's search space), as benchmarks/hybrid/src/textbook.rs is for binary features:
//!
//! - Expanding an OR node (a branch: its examples and depth) computes its candidate splits and, for each, the class
//!   counts of its two children, which give their bounds; no child is created. A child is created (its examples
//!   computed, looked up in the memo by examples and depth) only when the selection reaches it.
//! - An iteration selects one tip and expands it: from the root, the split of highest upper bound of each incomplete
//!   OR node, then the incomplete child of that split with the largest gap between its upper and lower bounds.
//! - An OR node is complete as soon as its upper bound meets its lower bound (the best tree found below it, a child not
//!   created counting as a leaf).
//!
//! The candidates are those of the discretizer of `Search` (CART thresholds, or quantiles), whose functions are reused.

use super::*;

/// An AND node: a candidate split of an OR node; its children are created when first reached.
#[derive(Clone, Copy)]
struct Split {
    feature: u16,
    threshold: f64,
    child: [u32; 2],
    n: [u32; 2],
    term: [u32; 2],
}

/// An OR node; its examples are in the arena of bit vectors at its own index.
struct OrNode {
    hash: u64,
    term: u32,
    depth: u16,
    ub: f64,
    lb: f64,
    complete: bool,
    exp: u32,
    best: u32,
    sel: u32,
}

pub struct Textbook {
    /// For its data, discretizer, candidates and buffers.
    s: Search,
    nodes: Vec<OrNode>,
    bvs: BvArena,
    table: HashTable<u32>,
    splits: Vec<Vec<Split>>,
    pub expansions: u64,
    pub iterations: u64,
    pub stopped_by_memory: bool,
    path: Vec<u32>,
}

/// Bounds of a branch with `n` examples, `term` of its majority class, at depth `depth`, not expanded.
fn bounds(n: u32, term: u32, depth: u32, max_depth: u32, lambd: f64, n_total: f64) -> (f64, f64, bool) {
    let t = term as f64 / n_total;
    if depth >= max_depth {
        return (t, t, true);
    }
    let s = n as f64 / n_total - lambd;
    let u = if s > t { s } else { t };
    (u, t, u <= t + EPS)
}

const EPS: f64 = 1e-12;

impl Textbook {
    pub fn new(s: Search) -> Self {
        let words = s.data.words;
        let mut t = Textbook { s, nodes: Vec::new(), bvs: BvArena::new(words), table: HashTable::new(), splits: Vec::new(), expansions: 0, iterations: 0, stopped_by_memory: false, path: Vec::new() };
        let full = t.s.data.full.clone();
        let counts: Vec<u32> = (0..t.s.data.k).map(|c| bits::popcount(t.s.data.class(c))).collect();
        let (n, term) = (counts.iter().sum(), *counts.iter().max().unwrap());
        t.create(&full, 0, n, term);
        t
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    fn create(&mut self, bv: &[u64], depth: u16, n: u32, term: u32) -> u32 {
        let hash = hash_bv(bv, depth);
        let (ub, lb, complete) = bounds(n, term, depth as u32, self.s.max_depth, self.s.lambd, self.s.n_total);
        let i = self.nodes.len() as u32;
        self.nodes.push(OrNode { hash, term, depth, ub, lb, complete, exp: NONE, best: NONE, sel: NONE });
        let j = self.bvs.push(bv);
        debug_assert_eq!(i, j);
        let nodes = &self.nodes;
        self.table.insert_unique(hash, i, |&x| nodes[x as usize].hash);
        i
    }

    #[inline]
    fn child(&self, sp: &Split, v: usize, depth: u32) -> (f64, f64, bool) {
        if sp.child[v] != NONE {
            let c = &self.nodes[sp.child[v] as usize];
            (c.ub, c.lb, c.complete)
        } else {
            bounds(sp.n[v], sp.term[v], depth, self.s.max_depth, self.s.lambd, self.s.n_total)
        }
    }

    fn evaluate(&mut self, b: u32) {
        let node = &self.nodes[b as usize];
        let depth = node.depth as u32 + 1;
        let (lambd, n_total) = (self.s.lambd, self.s.n_total);
        let t = node.term as f64 / n_total;
        let (mut ub, mut lb, mut best, mut sel, mut best_u) = (t, t, NONE, NONE, f64::NEG_INFINITY);
        for (i, sp) in self.splits[node.exp as usize].iter().enumerate() {
            let (u0, l0, _) = self.child(sp, 0, depth);
            let (u1, l1, _) = self.child(sp, 1, depth);
            let (eu, el) = (-lambd + u0 + u1, -lambd + l0 + l1);
            if eu > best_u + EPS {
                best_u = eu;
                sel = i as u32;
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

    /// The examples of OR node `b`, as indices.
    fn examples(&self, b: u32, idx: &mut Vec<u32>) {
        idx.clear();
        for (w, &word) in self.bvs.get(b).iter().enumerate() {
            let mut x = word;
            while x != 0 {
                idx.push((w * 64 + x.trailing_zeros() as usize) as u32);
                x &= x - 1;
            }
        }
    }

    /// Expands OR node `b`: its candidate splits with the class counts of their children; no child is created.
    fn expand(&mut self, b: u32) {
        self.expansions += 1;
        let mut idx = std::mem::take(&mut self.s.idx);
        self.examples(b, &mut idx);
        let mut cands = std::mem::take(&mut self.s.cands);
        match self.s.discretizer {
            Discretizer::Cart => self.s.cart_candidates(&idx, &mut cands),
            Discretizer::Quantile => self.s.quantile_candidates(&idx, &mut cands),
        }
        let k = self.s.data.k;
        let mut total = vec![0u32; k];
        for &i in &idx {
            total[self.s.data.y[i as usize] as usize] += 1;
        }
        let n = idx.len() as u32;
        let mut right = vec![0u32; k];
        let mut splits = Vec::with_capacity(cands.len());
        for &(j, t) in &cands {
            right.fill(0);
            for &i in &idx {
                if self.s.data.x(j as usize, i as usize) > t {
                    right[self.s.data.y[i as usize] as usize] += 1;
                }
            }
            let n_r: u32 = right.iter().sum();
            if n_r == 0 || n_r == n {
                continue;
            }
            let (mut t0, mut t1) = (0, 0);
            for c in 0..k {
                t0 = t0.max(total[c] - right[c]);
                t1 = t1.max(right[c]);
            }
            splits.push(Split { feature: j, threshold: t, child: [NONE; 2], n: [n - n_r, n_r], term: [t0, t1] });
        }
        self.s.idx = idx;
        self.s.cands = cands;
        self.nodes[b as usize].exp = self.splits.len() as u32;
        self.splits.push(splits);
        self.evaluate(b);
    }

    /// Child `v` of split `i` of OR node `b`, created if needed (looked up in the memo by examples and depth).
    fn child_node(&mut self, b: u32, i: usize, v: usize) -> u32 {
        let e = self.nodes[b as usize].exp as usize;
        let sp = self.splits[e][i];
        if sp.child[v] != NONE {
            return sp.child[v];
        }
        let words = self.s.data.words;
        let mut bv = vec![0u64; words];
        {
            let parent = self.bvs.get(b);
            for (w, &word) in parent.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let i = w * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    if (self.s.data.x(sp.feature as usize, i) > sp.threshold) == (v == 1) {
                        bv[w] |= 1u64 << (i & 63);
                    }
                }
            }
        }
        let depth = self.nodes[b as usize].depth + 1;
        let hash = hash_bv(&bv, depth);
        let found = {
            let (nodes, bvs) = (&self.nodes, &self.bvs);
            self.table.find(hash, |&x| nodes[x as usize].hash == hash && nodes[x as usize].depth == depth && bvs.get(x) == &bv[..]).copied()
        };
        let id = match found {
            Some(id) => id,
            None => self.create(&bv, depth, sp.n[v], sp.term[v]),
        };
        self.splits[e][i].child[v] = id;
        id
    }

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
            self.evaluate(b);
            let node = &self.nodes[b as usize];
            if node.complete {
                break;
            }
            let (e, i, depth) = (node.exp as usize, node.sel as usize, node.depth as u32 + 1);
            let sp = self.splits[e][i];
            let (mut v, mut gap) = (usize::MAX, -1.0);
            for c in 0..2 {
                let (u, l, done) = self.child(&sp, c, depth);
                if !done && u - l > gap {
                    gap = u - l;
                    v = c;
                }
            }
            b = self.child_node(b, i, v);
            if self.nodes[b as usize].complete {
                break;
            }
        }
        for &p in path.iter().rev() {
            if self.nodes[p as usize].exp != NONE {
                self.evaluate(p);
            }
        }
        self.path = path;
    }

    pub fn complete(&self) -> bool {
        self.nodes[0].complete
    }

    /// Runs until the root is complete, the deadline or the memory limit (checked every 64 iterations: an expansion
    /// fits a CART tree). Returns (objective, accuracy, splits, leaves, depth) of the best tree found.
    pub fn solve(&mut self, deadline: Instant, memory_limit: Option<u64>) -> (f64, f64, usize, usize, u32) {
        while !self.nodes[0].complete {
            self.step();
            if self.iterations & 63 == 0 {
                if Instant::now() > deadline {
                    break;
                }
                if memory_limit.is_some_and(|m| footprint().is_some_and(|f| f > m)) {
                    self.stopped_by_memory = true;
                    break;
                }
            }
        }
        let (mut correct, mut splits, mut leaves, mut depth) = (0u64, 0usize, 0usize, 0u32);
        let mut stack = vec![(0u32, None::<(u32, u32)>)];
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
                depth = depth.max(node.depth as u32);
                continue;
            }
            splits += 1;
            let sp = self.splits[node.exp as usize][node.best as usize];
            for v in 0..2 {
                if sp.child[v] != NONE {
                    stack.push((sp.child[v], None));
                } else {
                    stack.push((0, Some((sp.term[v], node.depth as u32 + 1))));
                }
            }
        }
        let accuracy = correct as f64 / self.s.n_total;
        (accuracy - self.s.lambd * splits as f64, accuracy, splits, leaves, depth)
    }
}
