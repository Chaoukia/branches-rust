//! Search with binary data: binary classification ('binary' encoding) and multiclass classification ('multi'
//! encoding). The literal (attribute, value) has bit `2 * attribute + value`: the left child of a split has value 0,
//! the right child value 1.
//!
//! Hybrid Branches: an AO* search on the AND/OR graph of the decision trees (an OR node is a branch, which takes the
//! terminal action or one of its splits; an AND node is a split, both of whose children must be solved), followed, at a
//! memory budget, by depth-first search at the tips of its best partial solution tree.
//!
//! The AO* search (the classic search of Branches is on the branch classic-branches):
//!
//! - A branch is identified by a 128-bit hash of its examples and depth (Key::Examples, the default: two paths reaching
//!   the same examples share the branch), or of the literals of its path (Key::Literals). The memo stores the hash only,
//!   checked against the number of examples and of the majority class of the branch on a match.
//! - Expanding an OR node evaluates all its splits from class counts (each child's examples and majority count give its
//!   bounds, as those of a new branch of Branches) but creates none of their children: a child OR node is created when
//!   the selection first reaches it (looked up in the memo first: the graph is a DAG).
//! - Each iteration selects one tip and expands it alone: from the root, the split of highest upper bound of each
//!   incomplete OR node, then the incomplete child of that split chosen by the child rule (ChildRule::Gap by default:
//!   the largest gap between its upper and lower bounds, the child whose value can drop the most).
//! - An OR node is complete as soon as its upper bound (the terminal action or its best split, by upper bounds) meets
//!   its lower bound (the best tree found below it: the terminal action or its best split, by lower bounds, a child not
//!   created counting as a leaf). Children at the depth limit are leaves with exact values.
//!
//! The switch (BinaryOptions::dfs_switch, the default, with a memory limit): once the memory reaches the limit minus a
//! margin, the graph stops growing, and each round takes the tips of the best partial solution tree, solves them
//! exactly by depth-first branch and bound (dfs.rs) on `threads` threads, the largest first, makes them complete with
//! their optimal values and updates the graph, until the root is complete or the time limit.
//!
//! The tree returned is the best tree found (the best splits by lower bounds followed from the root), with each solved
//! tip replaced by its optimal subtree and, with BinaryOptions::greedy (the default), each open tip by a greedy subtree.

use crate::bits;
use crate::data::Data;
use crate::dfs::{hash_examples, solve_tips, Ctx, SubNode, Tip, Worker, EPS};
use crate::engine::{BinaryOptions, ChildRule, Engine, Event, Key, Limits, NodeExport, SolveResult, Stats, Status, TreeNode};
use crate::memory::footprint;
use hashbrown::HashTable;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

const NONE: u32 = u32::MAX;

/// An AND node: the split of an OR node with respect to an attribute. Its children (left: value 0, right: value 1) are
/// created when first reached; until then, their examples and majority counts give their bounds.
#[derive(Clone, Copy)]
struct Split {
    attribute: u16,
    child: [u32; 2],
    n: [u32; 2],
    term: [u32; 2],
}

/// An OR node: a branch. Its examples are those of the path through which it was created (parent and literal).
struct OrNode {
    key: u128,
    parent: u32,
    lit: u16,
    depth: u16,
    n: u32,
    term: u32,
    /// Upper and lower bounds on its value (equal once complete).
    ub: f64,
    lb: f64,
    complete: bool,
    /// Index of its splits, NONE before its expansion.
    exp: u32,
    /// Its best split by lower bounds (NONE: the terminal action), and by upper bounds (to select).
    best: u32,
    sel: u32,
}

/// The AND/OR graph of the AO* search and its buffers.
struct Graph {
    lambd: f64,
    n_total: f64,
    max_depth: u32,
    opts: BinaryOptions,
    nodes: Vec<OrNode>,
    splits: Vec<Box<[Split]>>,
    table: HashTable<u32>,
    expansions: u64,
    s: Vec<u64>,
    by_class: Vec<u64>,
    path: Vec<u32>,
}

impl Graph {
    fn new(d: &Data, lambd: f64, max_depth: u32, opts: BinaryOptions) -> Graph {
        let mut g = Graph {
            lambd,
            n_total: d.n_total as f64,
            max_depth,
            opts,
            nodes: Vec::new(),
            splits: Vec::new(),
            table: HashTable::new(),
            expansions: 0,
            s: vec![0; d.words],
            by_class: vec![0; d.n_classes * d.words],
            path: Vec::new(),
        };
        let term = (0..d.n_classes).map(|k| bits::popcount(d.class(k))).max().unwrap_or(0);
        let key = if opts.key == Key::Examples { hash_examples(&d.full, 0) } else { 0 };
        g.create(key, NONE, 0, 0, d.n_total as u32, term);
        g
    }

    /// Bounds and completeness of a branch with `n` examples, `term` of its majority class and `r` levels left, not
    /// expanded (those of a new branch of Branches).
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

    fn create(&mut self, key: u128, parent: u32, lit: u16, depth: u16, n: u32, term: u32) -> u32 {
        let (ub, lb, complete) = self.bounds(n, term, self.max_depth - depth as u32);
        let i = self.nodes.len() as u32;
        self.nodes.push(OrNode { key, parent, lit, depth, n, term, ub, lb, complete, exp: NONE, best: NONE, sel: NONE });
        let nodes = &self.nodes;
        self.table.insert_unique(key as u64, i, |&x| nodes[x as usize].key as u64);
        i
    }

    /// The literals of the path of OR node `b`.
    fn lits(&self, mut b: u32) -> Vec<usize> {
        let mut out = Vec::new();
        while self.nodes[b as usize].parent != NONE {
            out.push(self.nodes[b as usize].lit as usize);
            b = self.nodes[b as usize].parent;
        }
        out
    }

    /// The examples of the path `lits` into `out`.
    fn examples_of(d: &Data, lits: &[usize], out: &mut [u64]) {
        out.copy_from_slice(&d.full);
        for &l in lits {
            bits::and_into(out, d.lit(l));
        }
    }

    /// The path key (XOR of the codes of its literals) of the path `lits`.
    fn path_key(z: &[u128], lits: &[usize]) -> u128 {
        lits.iter().fold(0, |k, &l| k ^ z[l])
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
        let r = self.max_depth - node.depth as u32 - 1;
        let t = node.term as f64 / self.n_total;
        let (mut ub, mut lb, mut best, mut sel, mut best_u) = (t, t, NONE, NONE, f64::NEG_INFINITY);
        for (i, sp) in self.splits[node.exp as usize].iter().enumerate() {
            let (u0, l0, _) = self.child(sp, 0, r);
            let (u1, l1, _) = self.child(sp, 1, r);
            let (eu, el) = (-self.lambd + u0 + u1, -self.lambd + l0 + l1);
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

    /// Expands the OR node `b`: evaluates all its splits from class counts, creating none of their children.
    fn expand(&mut self, d: &Data, b: u32) {
        self.expansions += 1;
        let (w, k) = (d.words, d.n_classes);
        let lits = self.lits(b);
        let mut s = std::mem::take(&mut self.s);
        Graph::examples_of(d, &lits, &mut s);
        let mut totals = vec![0u32; k];
        for c in 0..k {
            bits::and_to(&mut self.by_class[c * w..(c + 1) * w], &s, d.class(c));
            totals[c] = bits::popcount(&self.by_class[c * w..(c + 1) * w]);
        }
        let n: u32 = totals.iter().sum();
        let mut splits = Vec::new();
        let mut right = vec![0u32; k];
        for a in 0..d.n_attributes {
            let lit = d.lit(d.offsets[a] + 1);
            let n_right = bits::popcount_and(&s, lit);
            if n_right == 0 || n_right == n {
                continue; // Degenerate (the attributes of the path included).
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
        self.s = s;
        self.nodes[b as usize].exp = self.splits.len() as u32;
        self.splits.push(splits.into_boxed_slice());
        self.evaluate(b);
    }

    /// Child `v` of split `i` of OR node `b`, created if needed (looked up in the memo first, the hash checked against
    /// the number of examples and of the majority class).
    fn child_node(&mut self, d: &Data, z: &[u128], b: u32, i: usize, v: usize) -> u32 {
        let e = self.nodes[b as usize].exp as usize;
        let sp = self.splits[e][i];
        if sp.child[v] != NONE {
            return sp.child[v];
        }
        let lit = d.offsets[sp.attribute as usize] + v;
        let depth = self.nodes[b as usize].depth + 1;
        let key = match self.opts.key {
            Key::Literals => self.nodes[b as usize].key ^ z[lit],
            Key::Examples => {
                let mut lits = self.lits(b);
                lits.push(lit);
                let mut s = std::mem::take(&mut self.s);
                Graph::examples_of(d, &lits, &mut s);
                let h = hash_examples(&s, depth as u32);
                self.s = s;
                h
            }
        };
        let (n, term) = (sp.n[v], sp.term[v]);
        let found = {
            let nodes = &self.nodes;
            self.table.find(key as u64, |&x| {
                let c = &nodes[x as usize];
                c.key == key && c.n == n && c.term == term && c.depth == depth
            })
        };
        let id = match found {
            Some(&id) => id,
            None => self.create(key, b, lit as u16, depth, n, term),
        };
        self.splits[e][i].child[v] = id;
        id
    }

    /// One iteration: selects a tip, creating the OR nodes reached for the first time, expands it, and updates the path
    /// bottom-up.
    fn step(&mut self, d: &Data, z: &[u128]) {
        let mut path = std::mem::take(&mut self.path);
        path.clear();
        let mut b = 0u32;
        loop {
            path.push(b);
            if self.nodes[b as usize].exp == NONE {
                self.expand(d, b);
                break;
            }
            self.evaluate(b); // Its children may have changed through other parents.
            let node = &self.nodes[b as usize];
            if node.complete {
                break;
            }
            let (e, i, r) = (node.exp as usize, node.sel as usize, self.max_depth - node.depth as u32 - 1);
            let sp = self.splits[e][i];
            let mut v = 2;
            let mut best_score = f64::NEG_INFINITY;
            for c in 0..2 {
                let (u, l, done) = self.child(&sp, c, r);
                let score = match self.opts.child_rule {
                    ChildRule::Gap => u - l,
                    ChildRule::Examples => sp.n[c] as f64,
                    ChildRule::Upper => u,
                    ChildRule::Lower => l,
                    ChildRule::LowestLower => -l,
                };
                if !done && score > best_score {
                    best_score = score;
                    v = c;
                }
            }
            debug_assert!(v < 2, "a selected split has an incomplete child");
            b = self.child_node(d, z, b, i, v);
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

    /// The tips of the best partial solution tree: both incomplete children of the selected split of each incomplete OR
    /// node reached from the root (created if needed); the unexpanded ones are the tips. The OR nodes traversed are
    /// kept for `close`.
    fn tips(&mut self, d: &Data, z: &[u128]) -> Vec<u32> {
        let mut internal = std::mem::take(&mut self.path);
        internal.clear();
        let mut tips = Vec::new();
        let mut seen: HashMap<u32, ()> = HashMap::new();
        let mut stack = vec![0u32];
        while let Some(b) = stack.pop() {
            if self.nodes[b as usize].complete || seen.insert(b, ()).is_some() {
                continue;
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
            let (e, i, r) = (self.nodes[b as usize].exp as usize, self.nodes[b as usize].sel as usize, self.max_depth - self.nodes[b as usize].depth as u32 - 1);
            for v in 0..2 {
                let sp = self.splits[e][i];
                if !self.child(&sp, v, r).2 {
                    stack.push(self.child_node(d, z, b, i, v));
                }
            }
        }
        self.path = internal;
        tips
    }

    /// Makes the tips `solved` (OR node, optimal value) complete, then updates the OR nodes traversed by the last call
    /// to `tips` by decreasing depth. A solved tip stays unexpanded: its subtree is kept by the caller.
    fn close(&mut self, solved: &[(u32, f64)]) {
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
}

/// A leaf of the best tree found: its OR node (NONE for a child not created), the literals of its path, whether it is
/// open (not complete), and its index in the tree being built.
struct Leaf {
    node: u32,
    lits: Vec<usize>,
    open: bool,
    index: usize,
}

pub struct BinarySearch {
    data: Data,
    max_depth: u32,
    /// Random 128-bit code of each literal (path keys).
    zobrist: Vec<u128>,
    g: Option<Graph>,
    /// Optimal subtrees of the tips solved by the depth-first search.
    subtrees: HashMap<u32, Vec<SubNode>>,
    /// The tree returned, built at the end of `solve`.
    tree: Option<Vec<TreeNode>>,
    stats: Stats,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl BinarySearch {
    pub fn new(data: Data, max_depth: Option<u32>) -> Self {
        let mut seed = 0x5EED_u64;
        let zobrist = (0..data.n_lits).map(|_| ((splitmix(&mut seed) as u128) << 64) | splitmix(&mut seed) as u128).collect();
        let max_depth = max_depth.unwrap_or(u32::MAX).min(data.n_attributes as u32);
        BinarySearch { data, max_depth, zobrist, g: None, subtrees: HashMap::new(), tree: None, stats: Stats::default() }
    }

    /// Rounds of depth-first search at the tips of the best partial solution tree, until the root is complete, the
    /// deadline or an interruption (returned true).
    fn dfs_rounds(&mut self, lim: &Limits, lambd: f64, deadline: Instant, cb: &mut dyn FnMut(Event) -> bool) -> bool {
        let (data, zobrist) = (&self.data, &self.zobrist);
        let g = self.g.as_mut().unwrap();
        let ctx = Ctx {
            data,
            lambd,
            n_total: data.n_total as f64,
            max_depth: self.max_depth,
            zobrist,
            example_keys: g.opts.key == Key::Examples,
            deadline,
            abort: AtomicBool::new(false),
        };
        let threads = if lim.threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { lim.threads };
        let cap = (g.opts.memo / threads as u64 / 48) as usize; // About 48 bytes per entry of a memo.
        let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::new(&ctx, cap)).collect();
        let mut idle = 0;
        let mut interrupted = false;
        while !g.nodes[0].complete && Instant::now() < deadline {
            let mut tips: Vec<Tip> = g
                .tips(data, zobrist)
                .into_iter()
                .map(|b| {
                    let lits = g.lits(b);
                    let mut s = vec![0u64; data.words];
                    Graph::examples_of(data, &lits, &mut s);
                    Tip { node: b, s, key: Graph::path_key(zobrist, &lits), depth: lits.len() as u32 }
                })
                .collect();
            // Without tips, the leaves reached were made complete through another parent: the update still applies.
            idle = if tips.is_empty() { idle + 1 } else { 0 };
            if idle > 1000 {
                break;
            }
            tips.sort_by_key(|t| std::cmp::Reverse(bits::popcount(&t.s)));
            let results = solve_tips(&tips, &mut workers, &ctx);
            let mut solved = Vec::new();
            for (tip, r) in tips.iter().zip(results) {
                if let Some((v, tree)) = r {
                    solved.push((tip.node, v));
                    self.subtrees.insert(tip.node, tree);
                }
            }
            self.stats.tips_solved += solved.len() as u64;
            g.close(&solved);
            self.stats.rounds += 1;
            if ctx.abort.load(Relaxed) {
                break;
            }
            if !cb(Event::Tick) {
                interrupted = true;
                break;
            }
        }
        self.stats.dfs_expansions = workers.iter().map(|w| w.expansions).sum();
        interrupted
    }

    /// The best tree found: the best splits by lower bounds followed from the root, the solved tips replaced by their
    /// subtrees, and with `greedy` the open tips by greedy subtrees.
    fn build_tree(&mut self, lambd: f64, greedy: bool) {
        let (data, zobrist, g) = (&self.data, &self.zobrist, self.g.as_ref().unwrap());
        let ctx = Ctx {
            data,
            lambd,
            n_total: data.n_total as f64,
            max_depth: self.max_depth,
            zobrist,
            example_keys: g.opts.key == Key::Examples,
            deadline: Instant::now() + Duration::from_secs(1 << 30),
            abort: AtomicBool::new(false),
        };
        let mut worker = Worker::new(&ctx, 1024);
        // The top of the tree, from the graph; its leaves are completed below.
        let mut tree: Vec<TreeNode> = Vec::new();
        let mut leaves: Vec<Leaf> = Vec::new();
        let mut stack: Vec<(u32, Vec<usize>, usize, usize)> = vec![(0, Vec::new(), usize::MAX, 0)]; // (node, path, parent, position)
        while let Some((b, lits, parent, position)) = stack.pop() {
            let index = tree.len();
            tree.push(TreeNode { attribute: None, children: Vec::new(), pred: 0, depth: lits.len() as u32 });
            if parent != usize::MAX {
                tree[parent].children[position] = index;
            }
            let node = &g.nodes[b as usize];
            if node.exp == NONE || node.best == NONE {
                leaves.push(Leaf { node: b, lits, open: !node.complete, index });
                continue;
            }
            let sp = g.splits[node.exp as usize][node.best as usize];
            tree[index].attribute = Some(sp.attribute as usize);
            tree[index].children = vec![usize::MAX; 2];
            let r = self.max_depth - node.depth as u32 - 1;
            for v in (0..2).rev() {
                let mut child_lits = lits.clone();
                child_lits.push(data.offsets[sp.attribute as usize] + v);
                if sp.child[v] != NONE {
                    stack.push((sp.child[v], child_lits, index, v));
                } else {
                    // A child not created: a leaf, open if its bounds differ.
                    let i = tree.len();
                    tree.push(TreeNode { attribute: None, children: Vec::new(), pred: 0, depth: child_lits.len() as u32 });
                    tree[index].children[v] = i;
                    let open = !g.bounds(sp.n[v], sp.term[v], r).2;
                    leaves.push(Leaf { node: NONE, lits: child_lits, open, index: i });
                }
            }
        }
        let mut s = vec![0u64; data.words];
        for leaf in leaves {
            Graph::examples_of(data, &leaf.lits, &mut s);
            let depth = leaf.lits.len() as u32;
            let mut sub = Vec::new();
            if let Some(t) = (leaf.node != NONE).then(|| self.subtrees.get(&leaf.node)).flatten() {
                sub = t.clone();
            } else if leaf.open && greedy {
                worker.greedy(&s, depth, &mut sub);
                self.stats.greedy_tips += (sub.len() > 1) as u64;
            } else {
                worker.greedy_leaf(&s, depth, &mut sub);
            }
            // The root of the subtree takes the place of the leaf; its descendants are appended.
            let offset = tree.len();
            let shift = |j: usize| if j == 0 { leaf.index } else { offset + j - 1 };
            for (j, n) in sub.iter().enumerate() {
                let node = TreeNode {
                    attribute: n.attribute,
                    children: if n.attribute.is_some() { vec![shift(n.children[0]), shift(n.children[1])] } else { Vec::new() },
                    pred: n.pred as u32,
                    depth: n.depth,
                };
                if j == 0 {
                    tree[leaf.index] = node;
                } else {
                    tree.push(node);
                }
            }
        }
        self.tree = Some(tree);
    }
}

impl Engine for BinarySearch {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult {
        let opts = lim.binary;
        self.g = Some(Graph::new(&self.data, lambd, self.max_depth, opts));
        self.subtrees.clear();
        self.tree = None;
        self.stats = Stats::default();
        let start = Instant::now();
        let deadline = start + Duration::from_secs_f64(lim.time_limit.clamp(0.0, 1e9));
        let threshold = lim.memory_limit.map(|m| if opts.dfs_switch { m.saturating_sub(opts.switch_margin) } else { m });
        let print_iter = lim.print_iter.max(1);
        let (mut i, mut status) = (0u64, None);
        let mut switched = false;
        {
            let (data, zobrist) = (&self.data, &self.zobrist);
            let g = self.g.as_mut().unwrap();
            while !g.nodes[0].complete {
                if i >= lim.n {
                    status = Some(Status::Incomplete);
                    break;
                }
                i += 1;
                g.step(data, zobrist);
                if i & 1023 == 0 && !cb(Event::Tick) {
                    status = Some(Status::Interrupted);
                    break;
                }
                if i % print_iter == 0 && !cb(Event::Progress(i)) {
                    status = Some(Status::Interrupted);
                    break;
                }
                if i & 127 == 0 {
                    if Instant::now() > deadline {
                        status = Some(Status::TimeOut);
                        break;
                    }
                    if threshold.is_some_and(|t| footprint().is_some_and(|f| f > t)) {
                        if opts.dfs_switch {
                            switched = true;
                        } else {
                            status = Some(Status::MemoryLimit);
                        }
                        break;
                    }
                }
            }
        }
        self.stats.expansions = self.g.as_ref().unwrap().expansions;
        if switched {
            self.stats.switched = true;
            self.stats.switch_time = start.elapsed().as_secs_f64();
            if self.dfs_rounds(lim, lambd, deadline, cb) {
                status = Some(Status::Interrupted);
            }
        }
        let complete = self.g.as_ref().unwrap().nodes[0].complete;
        let status = if complete { Status::Complete } else { status.unwrap_or(Status::TimeOut) };
        self.build_tree(lambd, opts.greedy && status != Status::Complete);
        SolveResult { iterations: i + self.stats.rounds, status }
    }

    fn root_complete(&self) -> bool {
        self.g.as_ref().is_some_and(|g| g.nodes[0].complete)
    }

    fn n_nodes(&self) -> usize {
        self.g.as_ref().map_or(0, |g| g.nodes.len())
    }

    fn tree(&self) -> Vec<TreeNode> {
        match &self.tree {
            Some(t) => t.clone(),
            None => {
                let k = (0..self.data.n_classes).max_by_key(|&k| (bits::popcount(self.data.class(k)), std::cmp::Reverse(k))).unwrap_or(0);
                vec![TreeNode { attribute: None, children: Vec::new(), pred: k as u32, depth: 0 }]
            }
        }
    }

    fn export(&self) -> Vec<NodeExport> {
        let Some(g) = &self.g else { return Vec::new() };
        let n_total = self.data.n_total as f64;
        (0..g.nodes.len() as u32)
            .map(|b| {
                let n = &g.nodes[b as usize];
                let mut lits = g.lits(b);
                lits.sort_unstable();
                NodeExport {
                    lits,
                    value: n.ub,
                    value_greedy: n.lb,
                    value_terminal: n.term as f64 / n_total,
                    complete: n.complete,
                    terminal: n.complete && n.best == NONE,
                    attribute_opt: (n.exp != NONE && n.best != NONE).then(|| g.splits[n.exp as usize][n.best as usize].attribute as usize),
                    has_children: n.exp != NONE,
                    pred: 0,
                }
            })
            .collect()
    }

    fn stats(&self) -> Stats {
        self.stats
    }
}
