//! Search with binary data: binary classification ('binary' encoding) and multiclass classification ('multi'
//! encoding). Port of branch_binary.py and branch_binary_multi.py, which differ only in the counts of the classes.
//!
//! The literal (attribute, value) has bit `2 * attribute + value` in the identifiers: the left child of a split with
//! respect to an attribute has value 0, the right child value 1.

use crate::arena::Arena;
use crate::bits::{self, Id};
use crate::data::{Data, Encoding};
use crate::engine::{extract_tree, run, Engine, Event, Limits, NodeExport, SolveResult, Stepper, TreeNode};
use crate::graph::{pending_vec_growth, majority_first, majority_lowest, new_node, Graph, Node, Params, NONE, NO_ATTRIBUTE};
use crate::heap;

const NO_KEY: u8 = u8::MAX;

/// An entry of the queue of a branch: the split of the branch with respect to an attribute.
///
/// The Python implementation also stores value_complete, the sum of the values of the children found complete (those
/// no longer in `mask`). It is not stored here (24 bytes per entry instead of 32): the value of a complete branch never
/// changes, so value_complete is the sum of the values of the children outside `mask`, and with at most two terms this
/// sum does not depend on the order of the additions: it is computed bit for bit as the Python implementation.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// Sum of the values of the children.
    pub value: f64,
    /// The left and right children.
    pub children: [u32; 2],
    pub attribute: u16,
    /// Bitmask of the incomplete children (bit 0: left, bit 1: right).
    pub mask: u8,
    /// The incomplete child to explore (lowest value_greedy), NO_KEY if none.
    pub key: u8,
}

/// Sum of the values of the complete children of an entry: those outside its mask.
#[inline(always)]
fn value_complete<const W: usize>(e: &Entry, nodes: &Arena<Node<W>>) -> f64 {
    match e.mask {
        3 => 0.0,
        2 => nodes[e.children[0]].value,
        1 => nodes[e.children[1]].value,
        _ => nodes[e.children[0]].value + nodes[e.children[1]].value,
    }
}

/// Order of the queues: Python's heapq on the tuples (-value, -value_complete, attribute, ...).
#[inline(always)]
fn better<const W: usize>(a: &Entry, b: &Entry, nodes: &Arena<Node<W>>) -> bool {
    if a.value != b.value {
        return a.value > b.value;
    }
    let (ca, cb) = (value_complete(a, nodes), value_complete(b, nodes));
    if ca != cb {
        return ca > cb;
    }
    a.attribute < b.attribute
}

pub struct BinarySearch<const W: usize> {
    data: Data,
    p: Params,
    g: Graph<W>,
    /// The queues of the expanded branches, as heaps; after the compaction of a branch, only the entry of its optimal
    /// attribute (to retrieve the Decision Tree), or none.
    exps: Vec<Box<[Entry]>>,
    root: u32,
    // Buffers.
    /// Bit vector of the branch being expanded.
    bv: Vec<u64>,
    /// Bit vectors of its examples of each class.
    bvy: Vec<u64>,
    /// Class counts of the branch being expanded.
    counts_b: Vec<u32>,
    counts: Vec<u32>,
    path: Vec<u32>,
    /// Attributes whose split is not degenerate at the parent of the branch being expanded.
    allowed: Vec<u64>,
    /// Attributes treated by update_parent: treated[a] == generation.
    treated: Vec<u32>,
    generation: u32,
    entries: Vec<Entry>,
}

impl<const W: usize> BinarySearch<W> {
    pub fn new(data: Data, max_depth: Option<u32>) -> Self {
        let p = Params {
            lambd: 0.0,
            n_total: data.n_total as f64,
            max_depth: max_depth.unwrap_or(u32::MAX),
            n_attributes: data.n_attributes as u32,
        };
        let (words, k, q) = (data.words, data.n_classes, data.n_attributes);
        BinarySearch {
            p,
            g: Graph::new(),
            exps: Vec::new(),
            root: NONE,
            bv: vec![0; words],
            bvy: vec![0; k * words],
            counts_b: vec![0; k],
            counts: vec![0; k],
            path: Vec::new(),
            allowed: vec![0; q.div_ceil(64)],
            treated: vec![0; q],
            generation: 0,
            entries: Vec::new(),
            data,
        }
    }

    /// Evaluates the root and splits it with respect to every attribute (LatticeBinary.initialise).
    fn initialise(&mut self) {
        let k = self.data.n_classes;
        for c in 0..k {
            self.counts[c] = bits::popcount(self.data.class(c));
        }
        let (pred, pred_n) = if self.data.encoding == Encoding::Multi {
            // As class_counts.majority: ties broken by the first example.
            majority_first(&self.counts, |c| bits::first(self.data.class(c)).unwrap())
        } else {
            majority_lowest(&self.counts)
        };
        let root = new_node(Id::zero(), self.data.n_total as u32, pred, pred_n, &self.p);
        self.root = self.g.insert(root);
        self.expand(self.root, None);
    }

    /// Class counts of the examples of the branch being expanded that have the literal `lit`, in self.counts.
    #[inline]
    fn count(&mut self, lit: usize) -> u32 {
        let words = self.data.words;
        let m = self.data.lit(lit);
        let mut n = 0;
        for c in 0..self.data.n_classes {
            let x = bits::popcount_and(&self.bvy[c * words..(c + 1) * words], m);
            self.counts[c] = x;
            n += x;
        }
        n
    }

    /// Creates the branch `id` with the class counts self.counts.
    #[inline]
    fn create(&mut self, id: Id<W>) -> u32 {
        let n: u32 = self.counts.iter().sum();
        let (pred, pred_n) = majority_lowest(&self.counts);
        self.g.insert(new_node(id, n, pred, pred_n, &self.p))
    }

    /// Expands branch `b`, whose parent on the selection path is `parent` (None for the root): splits it with respect
    /// to each of its remaining attributes, creating the children that are not in the memo yet.
    fn expand(&mut self, b: u32, parent: Option<u32>) {
        let words = self.data.words;
        let k = self.data.n_classes;
        let node = self.g.nodes[b];
        debug_assert!(node.exp == NONE, "The branch has already been expanded.");
        let id = node.id;

        // Bit vector of the branch: the conjunction of the indicator vectors of its literals.
        self.bv.copy_from_slice(&self.data.full);
        id.for_each_bit(|l| bits::and_into(&mut self.bv, self.data.lit(l)));
        for c in 0..k {
            bits::and_to(&mut self.bvy[c * words..(c + 1) * words], &self.bv, self.data.class(c));
            self.counts_b[c] = bits::popcount(&self.bvy[c * words..(c + 1) * words]);
        }
        let n_b = node.n_samples;

        // An attribute whose split is degenerate at the parent (all its examples have the same value) is degenerate
        // at the branch too: it is skipped. These are the attributes without an entry in the parent's queue.
        let prune = parent.is_some();
        if let Some(parent) = parent {
            self.allowed.fill(0);
            for e in self.exps[self.g.nodes[parent].exp as usize].iter() {
                let a = e.attribute as usize;
                self.allowed[a >> 6] |= 1u64 << (a & 63);
            }
        }

        let lambd = self.p.lambd;
        let mut value_greedy = node.value_greedy;
        let mut attribute_opt = node.attribute_opt;
        self.entries.clear();
        for a in 0..self.data.n_attributes {
            let (bit_l, bit_r) = (2 * a, 2 * a + 1);
            if id.get(bit_l) || id.get(bit_r) {
                continue; // Attribute already used by the branch.
            }
            if prune && (self.allowed[a >> 6] >> (a & 63)) & 1 == 0 {
                continue;
            }
            let (id_l, id_r) = (id.with(bit_l), id.with(bit_r));
            let (l, r) = match self.g.find(&id_l) {
                Some(l) => {
                    let n_l = self.g.nodes[l].n_samples;
                    if n_l == n_b || n_l == 0 {
                        continue; // Degenerate split.
                    }
                    match self.g.find(&id_r) {
                        Some(r) => (l, r),
                        None => {
                            self.count(bit_r);
                            (l, self.create(id_r))
                        }
                    }
                }
                None => match self.g.find(&id_r) {
                    Some(r) => {
                        let n_r = self.g.nodes[r].n_samples;
                        if n_r == n_b || n_r == 0 {
                            continue;
                        }
                        self.count(bit_l);
                        (self.create(id_l), r)
                    }
                    None => {
                        let n_r = self.count(bit_r);
                        if n_r == n_b || n_r == 0 {
                            continue;
                        }
                        let r = self.create(id_r);
                        for c in 0..k {
                            self.counts[c] = self.counts_b[c] - self.counts[c];
                        }
                        (self.create(id_l), r)
                    }
                },
            };

            let (nl, nr) = (self.g.nodes[l], self.g.nodes[r]);
            let value = nl.value + nr.value;
            let value_children_greedy = nl.value_greedy + nr.value_greedy;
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
            self.entries.push(Entry { value, children: [l, r], attribute: a as u16, mask, key });
            let value_children_greedy = -lambd + value_children_greedy;
            if value_children_greedy > value_greedy {
                attribute_opt = a as u16;
                value_greedy = value_children_greedy;
            }
        }

        let nodes = &self.g.nodes;
        heap::heapify(&mut self.entries, |a, b| better(a, b, nodes));
        let exp = self.exps.len() as u32;
        self.exps.push(Box::from(&self.entries[..]));
        let n_total = self.p.n_total;
        let node = &mut self.g.nodes[b];
        node.value_greedy = value_greedy;
        node.attribute_opt = attribute_opt;
        node.exp = exp;
        let value_terminal = node.value_terminal(n_total);
        if let Some(top) = self.entries.first() {
            node.value = top.value - lambd;
            if top.mask == 0 {
                node.set_complete(); // The best split has complete children only.
            }
            if node.value <= value_terminal {
                node.set_complete();
                node.set_terminal();
                node.value = value_terminal;
            }
        } else {
            // Every split is degenerate.
            node.set_complete();
            node.set_terminal();
            node.value = value_terminal;
        }
        if node.complete() {
            self.compact(b);
        }
    }

    /// Releases the queue of a complete branch, keeping only the children of its optimal attribute.
    fn compact(&mut self, b: u32) {
        let node = self.g.nodes[b];
        let e = node.exp as usize;
        let kept: Box<[Entry]> = if node.terminal() || node.attribute_opt == NO_ATTRIBUTE {
            Vec::new().into_boxed_slice()
        } else {
            let entry = *self.exps[e].iter().find(|x| x.attribute == node.attribute_opt).expect("optimal attribute in the queue");
            vec![entry].into_boxed_slice()
        };
        self.exps[e] = kept;
    }

    /// Updates a parent during backpropagation (LatticeBinary.update_parent): re-evaluates the entries at the top of
    /// its queue until the top is an entry already re-evaluated.
    fn update_parent(&mut self, pi: u32) {
        let lambd = self.p.lambd;
        let n_total = self.p.n_total;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.treated.fill(0);
            self.generation = 1;
        }
        let generation = self.generation;
        let e = self.g.nodes[pi].exp as usize;
        loop {
            let top = self.exps[e][0];
            let a = top.attribute as usize;
            if self.treated[a] == generation {
                break;
            }
            if top.mask == 0 {
                // The best split has complete children only: the parent is complete.
                let p = &mut self.g.nodes[pi];
                p.set_complete();
                p.attribute_opt = top.attribute;
                let x = -lambd + top.value;
                if x > p.value_greedy {
                    p.value_greedy = x;
                }
                let value_terminal = p.value_terminal(n_total);
                p.value = if x > value_terminal { x } else { value_terminal };
                if p.value == value_terminal {
                    p.set_terminal();
                    p.attribute_opt = NO_ATTRIBUTE;
                }
                return;
            }
            let value_complete = value_complete(&top, &self.g.nodes);
            let mut value = value_complete;
            let mut value_greedy = value_complete;
            let mut value_greedy_min = f64::INFINITY;
            let mut key = top.key;
            let mut discard = 0u8;
            for c in 0..2 {
                if (top.mask >> c) & 1 == 0 {
                    continue;
                }
                let child = &self.g.nodes[top.children[c]];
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
            let p = &mut self.g.nodes[pi];
            if value_greedy > p.value_greedy {
                p.attribute_opt = top.attribute;
                p.value_greedy = value_greedy;
            }
            let entry = Entry { value, children: top.children, attribute: top.attribute, mask, key };
            let nodes = &self.g.nodes;
            heap::replace_top(&mut self.exps[e], entry, |a, b| better(a, b, nodes));
            self.treated[a] = generation;
        }
        let top = self.exps[e][0];
        let p = &mut self.g.nodes[pi];
        let value_terminal = p.value_terminal(n_total);
        let x = -lambd + top.value;
        p.value = if value_terminal > x { value_terminal } else { x };
        if p.value == value_terminal {
            p.set_complete();
            p.set_terminal();
            p.attribute_opt = NO_ATTRIBUTE;
            return;
        }
        if top.mask == 0 {
            p.set_complete();
        }
    }

    /// Selects the most promising branch, following the tops of the queues from the root, into self.path.
    fn select(&mut self) {
        self.path.clear();
        let mut b = self.root;
        self.path.push(b);
        loop {
            let node = &self.g.nodes[b];
            if node.exp == NONE || node.complete() {
                break;
            }
            let top = &self.exps[node.exp as usize][0];
            debug_assert!(top.key != NO_KEY);
            b = top.children[top.key as usize];
            self.path.push(b);
        }
    }

    fn backpropagate(&mut self, path: &[u32]) {
        for i in (0..path.len() - 1).rev() {
            let p = path[i];
            self.update_parent(p);
            if self.g.nodes[p].complete() {
                self.compact(p);
            }
        }
    }
}

impl<const W: usize> Stepper for BinarySearch<W> {
    fn root_complete(&self) -> bool {
        self.g.nodes[self.root].complete()
    }

    fn n_nodes(&self) -> usize {
        self.g.len()
    }

    fn pending_growth(&self, headroom: usize) -> u64 {
        self.g.pending_growth(headroom) + pending_vec_growth(&self.exps, headroom)
    }

    /// One iteration of solve_binary: the selected branch and its sibling are expanded, then the values are
    /// backpropagated.
    fn step(&mut self) {
        self.select();
        let path = std::mem::take(&mut self.path);
        let b = path[path.len() - 1];
        let parent = path[path.len() - 2];
        let top = self.exps[self.g.nodes[parent].exp as usize][0];
        let sibling = top.children[1 - top.key as usize];
        if !self.g.nodes[b].complete() {
            self.expand(b, Some(parent));
        }
        let s = self.g.nodes[sibling];
        if !s.complete() && s.exp == NONE {
            self.expand(sibling, Some(parent));
        }
        self.backpropagate(&path);
        self.path = path;
    }
}

impl<const W: usize> Engine for BinarySearch<W> {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult {
        self.p.lambd = lambd;
        if self.root == NONE {
            self.initialise();
        }
        run(self, lim, cb)
    }

    fn root_complete(&self) -> bool {
        self.root != NONE && self.g.nodes[self.root].complete()
    }

    fn n_nodes(&self) -> usize {
        self.g.len()
    }

    fn tree(&self) -> Vec<TreeNode> {
        if self.root == NONE {
            return vec![TreeNode { attribute: None, children: Vec::new(), pred: 0, depth: 0 }];
        }
        let nodes = &self.g.nodes;
        extract_tree(
            self.root,
            |b| {
                let n = &nodes[b];
                if n.terminal() || n.exp == NONE || n.attribute_opt == NO_ATTRIBUTE || self.exps[n.exp as usize].is_empty() {
                    return None;
                }
                let e = self.exps[n.exp as usize].iter().find(|e| e.attribute == n.attribute_opt)?;
                Some((n.attribute_opt as usize, e.children.to_vec()))
            },
            |b| (nodes[b].pred as u32, nodes[b].depth()),
        )
    }

    fn export(&self) -> Vec<NodeExport> {
        let n_total = self.p.n_total;
        self.g
            .nodes
            .iter()
            .map(|n| NodeExport {
                lits: n.id.bits(),
                value: n.value,
                value_greedy: n.value_greedy,
                value_terminal: n.value_terminal(n_total),
                complete: n.complete(),
                terminal: n.terminal(),
                attribute_opt: (n.attribute_opt != NO_ATTRIBUTE).then_some(n.attribute_opt as usize),
                has_children: n.exp != NONE && !self.exps[n.exp as usize].is_empty(),
                pred: n.pred as u32,
            })
            .collect()
    }
}
