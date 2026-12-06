//! Search with ordinally encoded data (multiclass classification). Port of branch_ordinal.py.
//!
//! The literal (attribute, value) has bit `offsets[attribute] + value` in the identifiers; a split with respect to an
//! attribute has one child per category of the attribute.

use crate::bits::{self, Id};
use crate::data::Data;
use crate::engine::{extract_tree, run, Engine, Event, Limits, NodeExport, SolveResult, Stepper, TreeNode};
use crate::graph::{pending_vec_growth, majority_first, new_node, Graph, Params, NONE, NO_ATTRIBUTE};
use crate::heap;

const NO_KEY: u16 = u16::MAX;

/// An entry of the queue of a branch: the split of the branch with respect to an attribute.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// Sum of the values of the children.
    pub value: f64,
    /// Sum of the values of the children found complete during backpropagation (those no longer in `mask`).
    pub value_complete: f64,
    /// Bitmask of the incomplete children (bit c for the child of category c).
    pub mask: u64,
    /// Index of the first child in the children of the expansion; the children follow by category.
    pub start: u32,
    pub attribute: u16,
    /// The incomplete child to explore (lowest value_greedy), NO_KEY if none.
    pub key: u16,
}

/// Order of the queues: Python's heapq on the tuples (-value, value_complete, attribute, ...).
#[inline(always)]
fn better(a: &Entry, b: &Entry) -> bool {
    if a.value != b.value {
        return a.value > b.value;
    }
    if a.value_complete != b.value_complete {
        return a.value_complete < b.value_complete;
    }
    a.attribute < b.attribute
}

/// The children and the queue of an expanded branch.
pub struct Expansion {
    entries: Box<[Entry]>,
    children: Box<[u32]>,
}

pub struct OrdinalSearch<const W: usize> {
    data: Data,
    p: Params,
    g: Graph<W>,
    exps: Vec<Expansion>,
    root: u32,
    // Buffers.
    bv: Vec<u64>,
    bvy: Vec<u64>,
    counts: Vec<u32>,
    path: Vec<u32>,
    used: Vec<bool>,
    entries: Vec<Entry>,
    children: Vec<u32>,
}

impl<const W: usize> OrdinalSearch<W> {
    pub fn new(data: Data, max_depth: Option<u32>) -> Self {
        let p = Params {
            lambd: 0.0,
            n_total: data.n_total as f64,
            max_depth: max_depth.unwrap_or(u32::MAX),
            n_attributes: data.n_attributes as u32,
        };
        let (words, k, q) = (data.words, data.n_classes, data.n_attributes);
        OrdinalSearch {
            p,
            g: Graph::new(),
            exps: Vec::new(),
            root: NONE,
            bv: vec![0; words],
            bvy: vec![0; k * words],
            counts: vec![0; k],
            path: Vec::new(),
            used: vec![false; q],
            entries: Vec::new(),
            children: Vec::new(),
            data,
        }
    }

    /// Evaluates the root.
    fn initialise(&mut self) {
        for c in 0..self.data.n_classes {
            self.counts[c] = bits::popcount(self.data.class(c));
        }
        let (pred, pred_n) = majority_first(&self.counts, |c| bits::first(self.data.class(c)).unwrap());
        let root = new_node(Id::zero(), self.data.n_total as u32, pred, pred_n, &self.p);
        self.root = self.g.insert(root);
    }

    /// The child of the branch being expanded with the literal `lit`, created if it is not in the memo.
    #[inline]
    fn child(&mut self, id: Id<W>, lit: usize) -> u32 {
        if let Some(c) = self.g.find(&id) {
            return c;
        }
        let words = self.data.words;
        let m = self.data.lit(lit);
        let mut n = 0;
        for c in 0..self.data.n_classes {
            let x = bits::popcount_and(&self.bvy[c * words..(c + 1) * words], m);
            self.counts[c] = x;
            n += x;
        }
        let (pred, pred_n) = if n == 0 {
            (0, 0)
        } else {
            // As class_counts.majority: ties broken by the first example of the branch.
            let bvy = &self.bvy;
            majority_first(&self.counts, |c| bits::first_and(&bvy[c * words..(c + 1) * words], m).unwrap())
        };
        self.g.insert(new_node(id, n, pred, pred_n, &self.p))
    }

    /// Expands branch `b`: splits it with respect to each of its remaining attributes.
    fn expand(&mut self, b: u32) {
        let words = self.data.words;
        let node = self.g.nodes[b];
        debug_assert!(node.exp == NONE, "The branch has already been expanded.");
        let id = node.id;
        self.bv.copy_from_slice(&self.data.full);
        self.used.fill(false);
        id.for_each_bit(|l| {
            bits::and_into(&mut self.bv, self.data.lit(l));
            self.used[self.data.attribute_of_lit[l] as usize] = true;
        });
        for c in 0..self.data.n_classes {
            bits::and_to(&mut self.bvy[c * words..(c + 1) * words], &self.bv, self.data.class(c));
        }

        let lambd = self.p.lambd;
        let mut value_greedy = node.value_greedy;
        let mut attribute_opt = node.attribute_opt;
        self.entries.clear();
        self.children.clear();
        for a in 0..self.data.n_attributes {
            if self.used[a] {
                continue;
            }
            let start = self.children.len() as u32;
            let offset = self.data.offsets[a];
            let mut value = 0.0;
            let mut value_complete = 0.0;
            let mut value_children_greedy = 0.0;
            let mut mask = 0u64;
            let mut key = NO_KEY;
            let mut value_greedy_min = f64::INFINITY;
            for c in 0..self.data.categories[a] {
                let child = self.child(id.with(offset + c), offset + c);
                self.children.push(child);
                let ch = &self.g.nodes[child];
                value += ch.value;
                value_children_greedy += ch.value_greedy;
                if ch.complete() {
                    value_complete += ch.value;
                } else {
                    mask |= 1u64 << c;
                    if ch.value_greedy < value_greedy_min {
                        key = c as u16;
                        value_greedy_min = ch.value_greedy;
                    }
                }
            }
            self.entries.push(Entry { value, value_complete, mask, start, attribute: a as u16, key });
            let value_children_greedy = -lambd + value_children_greedy;
            if value_children_greedy > value_greedy {
                attribute_opt = a as u16;
                value_greedy = value_children_greedy;
            }
        }

        heap::heapify(&mut self.entries, better);
        let exp = self.exps.len() as u32;
        self.exps.push(Expansion { entries: Box::from(&self.entries[..]), children: Box::from(&self.children[..]) });
        let n_total = self.p.n_total;
        let node = &mut self.g.nodes[b];
        node.value_greedy = value_greedy;
        node.attribute_opt = attribute_opt;
        node.exp = exp;
        let top = self.entries[0];
        node.value = top.value - lambd;
        if top.mask == 0 {
            node.set_complete(); // The best split has complete children only.
        }
        let value_terminal = node.value_terminal(n_total);
        if node.value <= value_terminal {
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
        self.exps[e] = if node.terminal() || node.attribute_opt == NO_ATTRIBUTE {
            Expansion { entries: Vec::new().into_boxed_slice(), children: Vec::new().into_boxed_slice() }
        } else {
            let x = &self.exps[e];
            let mut entry = *x.entries.iter().find(|x| x.attribute == node.attribute_opt).expect("optimal attribute in the queue");
            let start = entry.start as usize;
            let children: Box<[u32]> = Box::from(&x.children[start..start + self.data.categories[node.attribute_opt as usize]]);
            entry.start = 0;
            Expansion { entries: vec![entry].into_boxed_slice(), children }
        };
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
            let x = &self.exps[node.exp as usize];
            let top = &x.entries[0];
            debug_assert!(top.key != NO_KEY);
            b = x.children[top.start as usize + top.key as usize];
            self.path.push(b);
        }
    }

    /// Lattice.backpropagate: updates the entry of each parent on the path that contains its child on the path.
    fn backpropagate(&mut self, path: &[u32]) {
        let lambd = self.p.lambd;
        let n_total = self.p.n_total;
        let mut b = path[path.len() - 1];
        for i in (0..path.len() - 1).rev() {
            let pi = path[i];
            let e = self.g.nodes[pi].exp as usize;
            let top = self.exps[e].entries[0];
            let mut value_complete = top.value_complete;
            let mut mask = top.mask;
            let mut key = top.key;
            let branch = &self.g.nodes[b];
            if branch.complete() {
                value_complete += branch.value;
                mask &= !(1u64 << key);
            }
            let mut value = value_complete;
            let mut value_greedy = value_complete;
            let mut value_greedy_min = f64::INFINITY;
            let start = top.start as usize;
            for c in 0..self.data.categories[top.attribute as usize] {
                if (mask >> c) & 1 == 0 {
                    continue;
                }
                let child = &self.g.nodes[self.exps[e].children[start + c]];
                value += child.value;
                value_greedy += child.value_greedy;
                if child.value_greedy < value_greedy_min {
                    value_greedy_min = child.value_greedy;
                    key = c as u16;
                }
            }
            let value_greedy = -lambd + value_greedy;
            let p = &mut self.g.nodes[pi];
            if value_greedy > p.value_greedy {
                p.attribute_opt = top.attribute;
                p.value_greedy = value_greedy;
            }
            let entry = Entry { value, value_complete, mask, start: top.start, attribute: top.attribute, key };
            heap::replace_top(&mut self.exps[e].entries, entry, better);
            let top = self.exps[e].entries[0];
            let p = &mut self.g.nodes[pi];
            let value_terminal = p.value_terminal(n_total);
            let value_parent = -lambd + top.value;
            p.value = if value_terminal > value_parent { value_terminal } else { value_parent };
            if p.value == value_terminal {
                p.set_complete();
                p.set_terminal();
            }
            if top.mask == 0 {
                p.set_complete();
            }
            if p.complete() {
                self.compact(pi);
            }
            b = pi;
        }
    }
}

impl<const W: usize> Stepper for OrdinalSearch<W> {
    fn root_complete(&self) -> bool {
        self.g.nodes[self.root].complete()
    }

    fn n_nodes(&self) -> usize {
        self.g.len()
    }

    fn pending_growth(&self, headroom: usize) -> u64 {
        self.g.pending_growth(headroom) + pending_vec_growth(&self.exps, headroom)
    }

    /// One iteration of solve_ordinal.
    fn step(&mut self) {
        self.select();
        let path = std::mem::take(&mut self.path);
        let b = path[path.len() - 1];
        if !self.g.nodes[b].complete() {
            self.expand(b);
        }
        self.backpropagate(&path);
        self.path = path;
    }
}

impl<const W: usize> Engine for OrdinalSearch<W> {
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
                if n.terminal() || n.exp == NONE || n.attribute_opt == NO_ATTRIBUTE {
                    return None;
                }
                let x = &self.exps[n.exp as usize];
                let e = x.entries.iter().find(|e| e.attribute == n.attribute_opt)?;
                let start = e.start as usize;
                let a = n.attribute_opt as usize;
                Some((a, x.children[start..start + self.data.categories[a]].to_vec()))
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
                has_children: n.exp != NONE && !self.exps[n.exp as usize].entries.is_empty(),
                pred: n.pred as u32,
            })
            .collect()
    }
}
