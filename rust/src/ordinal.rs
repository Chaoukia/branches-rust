//! Search with ordinally encoded data (multiclass classification). Port of branch_ordinal.py.
//!
//! The literal (attribute, value) has bit `offsets[attribute] + value` in the identifiers; a split with respect to an
//! attribute has one child per category of the attribute.

use crate::bits::{self, Id, IndexSet};
use crate::data::Data;
use crate::engine::{count_round, extract_tree, run, Engine, Event, Limits, NodeExport, SolveResult, Stats, Stepper, TreeNode};
use crate::crew::{Crew, SendPtr};
use crate::graph::{majority_first, new_node, pending_vec_growth, Graph, Node, Params, NONE, NO_ATTRIBUTE};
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

/// Buffers of an expansion (one per thread).
#[derive(Default)]
struct Scratch {
    bv: Vec<u64>,
    bvy: Vec<u64>,
    counts: Vec<u32>,
    used: Vec<bool>,
}

impl Scratch {
    fn new(data: &Data) -> Self {
        let (words, k, q) = (data.words, data.n_classes, data.n_attributes);
        Scratch { bv: vec![0; words], bvy: vec![0; k * words], counts: vec![0; k], used: vec![false; q] }
    }
}

/// In a plan, a child is referred to by its index in the arena, or, with this flag, by its index in the new
/// branches of the plan.
const NEW: u32 = 1 << 31;

/// A planned expansion (see OrdinalSearch::plan). Its buffers are reused from an expansion to the next.
#[derive(Default)]
struct Plan<const W: usize> {
    b: u32,
    /// The expanded branch, updated (except its expansion index).
    node: Option<Node<W>>,
    /// The new children.
    new: Vec<Node<W>>,
    /// The children, as references (see NEW).
    children: Vec<u32>,
    /// The queue, in the order of a heap; `start` indexes `children`.
    entries: Vec<Entry>,
}

pub struct OrdinalSearch<const W: usize> {
    data: Data,
    p: Params,
    g: Graph<W>,
    exps: Vec<Expansion>,
    root: u32,
    // Buffers.
    scratch: Scratch,
    path: Vec<u32>,
    plan_buffer: Plan<W>,
    resolved: Vec<u32>,
    // Batch search (step_batch), as in binary.rs.
    crew: Option<Crew>,
    threads: usize,
    scratches: Vec<Scratch>,
    plans: Vec<Plan<W>>,
    round_visited: IndexSet,
    round_expanded: IndexSet,
    /// Branches of the round through which the selection descended: (branch, depth, range in round_categories of
    /// the categories of the children it descended into).
    round_internal: Vec<(u32, u32, usize, usize)>,
    round_categories: Vec<u16>,
    round_leaves: Vec<u32>,
    stats: Stats,
}

impl<const W: usize> OrdinalSearch<W> {
    pub fn new(data: Data, max_depth: Option<u32>) -> Self {
        let p = Params {
            lambd: 0.0,
            n_total: data.n_total as f64,
            max_depth: max_depth.unwrap_or(u32::MAX),
            n_attributes: data.n_attributes as u32,
        };
        OrdinalSearch {
            p,
            g: Graph::new(),
            exps: Vec::new(),
            root: NONE,
            scratch: Scratch::new(&data),
            path: Vec::new(),
            plan_buffer: Plan::default(),
            resolved: Vec::new(),
            crew: None,
            threads: 0,
            scratches: Vec::new(),
            plans: Vec::new(),
            round_visited: IndexSet::default(),
            round_expanded: IndexSet::default(),
            round_internal: Vec::new(),
            round_categories: Vec::new(),
            round_leaves: Vec::new(),
            stats: Stats::default(),
            data,
        }
    }

    /// Evaluates the root.
    fn initialise(&mut self) {
        let counts: Vec<u32> = (0..self.data.n_classes).map(|c| bits::popcount(self.data.class(c))).collect();
        let (pred, pred_n) = majority_first(&counts, |c| bits::first(self.data.class(c)).unwrap());
        let root = new_node(Id::zero(), self.data.n_total as u32, pred, pred_n, &self.p);
        self.root = self.g.insert(root);
    }

    /// The child of the branch being planned with the literal `lit`: from the memo, or new (pushed in `new`); its
    /// reference (see NEW) and its branch.
    #[inline]
    fn child(&self, s: &mut Scratch, new: &mut Vec<Node<W>>, id: Id<W>, lit: usize) -> (u32, Node<W>) {
        if let Some(c) = self.g.find(&id) {
            return (c, self.g.nodes[c]);
        }
        let words = self.data.words;
        let m = self.data.lit(lit);
        let mut n = 0;
        for c in 0..self.data.n_classes {
            let x = bits::popcount_and(&s.bvy[c * words..(c + 1) * words], m);
            s.counts[c] = x;
            n += x;
        }
        let (pred, pred_n) = if n == 0 {
            (0, 0)
        } else {
            // As class_counts.majority: ties broken by the first example of the branch.
            let bvy = &s.bvy;
            majority_first(&s.counts, |c| bits::first_and(&bvy[c * words..(c + 1) * words], m).unwrap())
        };
        let node = new_node(id, n, pred, pred_n, &self.p);
        new.push(node);
        ((new.len() - 1) as u32 | NEW, node)
    }

    /// Plans the expansion of branch `b`: splits it with respect to each of its remaining attributes. Only reads the
    /// search graph (see BinarySearch::plan).
    fn plan(&self, b: u32, s: &mut Scratch, out: &mut Plan<W>) {
        let words = self.data.words;
        let node = self.g.nodes[b];
        debug_assert!(node.exp == NONE, "The branch has already been expanded.");
        let id = node.id;
        s.bv.copy_from_slice(&self.data.full);
        s.used.fill(false);
        id.for_each_bit(|l| {
            bits::and_into(&mut s.bv, self.data.lit(l));
            s.used[self.data.attribute_of_lit[l] as usize] = true;
        });
        for c in 0..self.data.n_classes {
            bits::and_to(&mut s.bvy[c * words..(c + 1) * words], &s.bv, self.data.class(c));
        }

        let lambd = self.p.lambd;
        let mut value_greedy = node.value_greedy;
        let mut attribute_opt = node.attribute_opt;
        out.b = b;
        out.new.clear();
        out.children.clear();
        out.entries.clear();
        let (new, children, entries) = (&mut out.new, &mut out.children, &mut out.entries);
        for a in 0..self.data.n_attributes {
            if s.used[a] {
                continue;
            }
            let start = children.len() as u32;
            let offset = self.data.offsets[a];
            let mut value = 0.0;
            let mut value_complete = 0.0;
            let mut value_children_greedy = 0.0;
            let mut mask = 0u64;
            let mut key = NO_KEY;
            let mut value_greedy_min = f64::INFINITY;
            for c in 0..self.data.categories[a] {
                let (child, ch) = self.child(s, new, id.with(offset + c), offset + c);
                children.push(child);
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
            entries.push(Entry { value, value_complete, mask, start, attribute: a as u16, key });
            let value_children_greedy = -lambd + value_children_greedy;
            if value_children_greedy > value_greedy {
                attribute_opt = a as u16;
                value_greedy = value_children_greedy;
            }
        }

        heap::heapify(entries, better);
        let mut updated = node;
        updated.value_greedy = value_greedy;
        updated.attribute_opt = attribute_opt;
        let top = entries[0];
        updated.value = top.value - lambd;
        if top.mask == 0 {
            updated.set_complete(); // The best split has complete children only.
        }
        let value_terminal = updated.value_terminal(self.p.n_total);
        if updated.value <= value_terminal {
            updated.set_complete();
            updated.set_terminal();
            updated.value = value_terminal;
        }
        out.node = Some(updated);
    }

    /// Applies a planned expansion: stores its new children, its queue, and the updates of the expanded branch. With
    /// `shared`, other expansions of the round may have stored the same new children: they are looked up first.
    fn apply(&mut self, plan: &Plan<W>, shared: bool) {
        self.resolved.clear();
        for &node in &plan.new {
            let i = if shared { self.g.find_or_insert(node) } else { self.g.insert(node) };
            self.resolved.push(i);
        }
        let resolved = &self.resolved;
        let children: Box<[u32]> = plan.children.iter().map(|&c| if c & NEW != 0 { resolved[(c & !NEW) as usize] } else { c }).collect();
        let mut node = plan.node.expect("a planned expansion");
        node.exp = self.exps.len() as u32;
        self.exps.push(Expansion { entries: Box::from(&plan.entries[..]), children });
        self.stats.expansions += 1;
        self.g.nodes[plan.b] = node;
        if node.complete() {
            self.compact(plan.b);
        }
    }

    /// Expands branch `b` (plans and applies its expansion).
    fn expand(&mut self, b: u32) {
        let mut s = std::mem::take(&mut self.scratch);
        let mut plan = std::mem::take(&mut self.plan_buffer);
        self.plan(b, &mut s, &mut plan);
        self.apply(&plan, false);
        self.scratch = s;
        self.plan_buffer = plan;
    }


    /// Selection of the batch search: descends from `b` through the incomplete children of the best split of each
    /// branch (the child of `key` first, so that the first leaf is the one of the serial selection), until k leaves
    /// (unexpanded or complete branches) are reached.
    fn descend(&mut self, b: u32, k: usize) {
        self.round_visited.insert(b);
        let e = self.g.nodes[b].exp as usize;
        let top = self.exps[e].entries[0];
        let n_categories = self.data.categories[top.attribute as usize] as u16;
        let mut descended: Vec<u16> = Vec::new();
        for c in std::iter::once(top.key).chain((0..n_categories).filter(|&c| c != top.key)) {
            if c == NO_KEY || (top.mask >> c) & 1 == 0 {
                continue;
            }
            if self.round_leaves.len() >= k {
                break;
            }
            descended.push(c);
            let child = self.exps[e].children[top.start as usize + c as usize];
            if self.round_visited.contains(&child) {
                continue; // Reached through another parent (the search graph is a DAG).
            }
            let n = &self.g.nodes[child];
            if n.complete() || n.exp == NONE {
                self.round_visited.insert(child);
                self.round_leaves.push(child);
            } else {
                self.descend(child, k);
            }
        }
        descended.sort_unstable();
        let start = self.round_categories.len();
        self.round_categories.extend_from_slice(&descended);
        self.round_internal.push((b, self.g.nodes[b].depth(), start, descended.len()));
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
        for i in (0..path.len() - 1).rev() {
            let pi = path[i];
            // The child on the path is the child of `key` of the top entry of its parent.
            let key = self.exps[self.g.nodes[pi].exp as usize].entries[0].key;
            self.update_node(pi, &[key]);
        }
    }

    /// Updates the top entry of branch `pi`, whose children of categories `descended` (in increasing order) were on
    /// selection paths: those found complete are moved to the complete children.
    fn update_node(&mut self, pi: u32, descended: &[u16]) {
        let lambd = self.p.lambd;
        let n_total = self.p.n_total;
        {
            let e = self.g.nodes[pi].exp as usize;
            let top = self.exps[e].entries[0];
            let mut value_complete = top.value_complete;
            let mut mask = top.mask;
            let mut key = top.key;
            for &c in descended {
                let branch = &self.g.nodes[self.exps[e].children[top.start as usize + c as usize]];
                if branch.complete() {
                    value_complete += branch.value;
                    mask &= !(1u64 << c);
                }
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
        }
    }
}

impl<const W: usize> Stepper for OrdinalSearch<W> {
    /// One round of the batch search: selects up to k leaves of the best partial solution tree, expands them, then
    /// backpropagates the branches of the round by decreasing depth, so that a parent is updated once all its
    /// children of the round are.
    fn step_batch(&mut self, k: usize) {
        self.round_visited.clear();
        self.round_expanded.clear();
        self.round_internal.clear();
        self.round_categories.clear();
        self.round_leaves.clear();
        if self.g.nodes[self.root].exp == NONE {
            self.round_leaves.push(self.root); // The root is expanded in the first round.
        } else {
            self.descend(self.root, k);
        }
        let leaves = std::mem::take(&mut self.round_leaves);
        self.stats.leaves += leaves.len() as u64;

        let mut tips = Vec::with_capacity(leaves.len());
        for &b in &leaves {
            let n = &self.g.nodes[b];
            if !n.complete() && n.exp == NONE && self.round_expanded.insert(b) {
                tips.push(b);
            }
        }
        // Planned in parallel against the search graph as it was before the round, applied in the order of the tips.
        let mut plans = std::mem::take(&mut self.plans);
        if plans.len() < tips.len() {
            plans.resize_with(tips.len(), Plan::default);
        }
        match &self.crew {
            Some(crew) if tips.len() > 1 => {
                let mut scratches = std::mem::take(&mut self.scratches);
                scratches.resize_with(crew.workers(), || Scratch::new(&self.data));
                let (scratches_ptr, plans_ptr) = (SendPtr(scratches.as_mut_ptr()), SendPtr(plans.as_mut_ptr()));
                let this = &*self;
                // Worker w uses scratches[w] only, item i writes plans[i] only: no two threads access the same buffer.
                crew.run(tips.len(), &|w, i| unsafe {
                    this.plan(tips[i], &mut *scratches_ptr.get().add(w), &mut *plans_ptr.get().add(i));
                });
                self.scratches = scratches;
            }
            _ => {
                let mut s = std::mem::take(&mut self.scratch);
                for (i, &b) in tips.iter().enumerate() {
                    self.plan(b, &mut s, &mut plans[i]);
                }
                self.scratch = s;
            }
        }
        let shared = tips.len() > 1;
        for plan in &plans[..tips.len()] {
            self.apply(plan, shared);
        }
        self.plans = plans;
        let expansions = tips.len() as u64;
        count_round(&mut self.stats, expansions);

        let mut internal = std::mem::take(&mut self.round_internal);
        internal.sort_by(|a, b| b.1.cmp(&a.1)); // Stable: decreasing depth.
        let categories = std::mem::take(&mut self.round_categories);
        for &(p, _, start, len) in &internal {
            self.update_node(p, &categories[start..start + len]);
        }
        self.round_internal = internal;
        self.round_categories = categories;
        self.round_leaves = leaves;
    }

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
        self.threads = lim.threads;
        if self.root == NONE {
            self.initialise();
        }
        // The workers of the batch search, for the duration of the search.
        self.crew = (lim.batch > 1 && lim.threads != 1).then(|| Crew::new(lim.threads));
        let result = run(self, lim, cb);
        self.crew = None;
        result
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

    fn stats(&self) -> Stats {
        self.stats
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
