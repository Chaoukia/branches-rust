//! Copy of rust/src/binary.rs (the core of Branches, left unchanged), with `crate::` replaced by `branches_rs::` and
//! the option expand_sibling (step), and additions at the end for the hybrid search (benchmarks/hybrid/src/main.rs): `tips`, the tips of the best partial
//! solution tree (the selection of a round of the batch search); `close`, which makes solved tips complete with their
//! optimal value and backpropagates as a round does; and `partial`, the incumbent tree with its branches. The rest of
//! the file is the original.
//!
//! Search with binary data: binary classification ('binary' encoding) and multiclass classification ('multi'
//! encoding). Port of branch_binary.py and branch_binary_multi.py, which differ only in the counts of the classes.
//!
//! The literal (attribute, value) has bit `2 * attribute + value` in the identifiers: the left child of a split with
//! respect to an attribute has value 0, the right child value 1.

use branches_rs::arena::Arena;
use branches_rs::bits::{self, Id, IndexSet};
use branches_rs::data::{Data, Encoding};
use branches_rs::engine::{count_round, extract_tree, run, Engine, Event, Limits, NodeExport, SolveResult, Stats, Stepper, TreeNode};
use branches_rs::crew::{Crew, SendPtr};
use branches_rs::graph::{majority_first, majority_lowest, new_node, pending_vec_growth, Graph, Node, Params, NONE, NO_ATTRIBUTE};
use branches_rs::heap;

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

/// Buffers of an expansion (one per thread).
#[derive(Default)]
struct Scratch {
    /// Bit vector of the branch being expanded.
    bv: Vec<u64>,
    /// Bit vectors of its examples of each class.
    bvy: Vec<u64>,
    /// Class counts of the branch being expanded.
    counts_b: Vec<u32>,
    counts: Vec<u32>,
    /// Attributes whose split is not degenerate at the parent of the branch being expanded.
    allowed: Vec<u64>,
}

impl Scratch {
    fn new(data: &Data) -> Self {
        let (words, k, q) = (data.words, data.n_classes, data.n_attributes);
        Scratch { bv: vec![0; words], bvy: vec![0; k * words], counts_b: vec![0; k], counts: vec![0; k], allowed: vec![0; q.div_ceil(64)] }
    }
}

/// In a plan, a child is referred to by its index in the arena, or, with this flag, by its index in the new
/// branches of the plan.
const NEW: u32 = 1 << 31;

/// An entry of a planned queue: as Entry, with the values of its children (to order the queue before the new
/// children are stored), and its children as references (see NEW).
#[derive(Clone, Copy)]
struct PlanEntry {
    value: f64,
    values: [f64; 2],
    children: [u32; 2],
    attribute: u16,
    mask: u8,
    key: u8,
}

/// The order of `better`, on planned entries.
#[inline(always)]
fn better_plan(a: &PlanEntry, b: &PlanEntry) -> bool {
    if a.value != b.value {
        return a.value > b.value;
    }
    let complete = |e: &PlanEntry| match e.mask {
        3 => 0.0,
        2 => e.values[0],
        1 => e.values[1],
        _ => e.values[0] + e.values[1],
    };
    let (ca, cb) = (complete(a), complete(b));
    if ca != cb {
        return ca > cb;
    }
    a.attribute < b.attribute
}

/// A planned expansion (see BinarySearch::plan). Its buffers are reused from an expansion to the next.
#[derive(Default)]
struct Plan<const W: usize> {
    b: u32,
    /// The expanded branch, updated (except its expansion index).
    node: Option<Node<W>>,
    /// The new children.
    new: Vec<Node<W>>,
    /// The queue, in the order of a heap.
    entries: Vec<PlanEntry>,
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
    scratch: Scratch,
    path: Vec<u32>,
    /// Attributes treated by update_parent: treated[a] == generation.
    treated: Vec<u32>,
    generation: u32,
    plan_buffer: Plan<W>,
    resolved: Vec<u32>,
    // Batch search (step_batch).
    /// The workers planning the expansions of a round (during solve), their buffers and the plans of the round.
    crew: Option<Crew>,
    threads: usize,
    scratches: Vec<Scratch>,
    plans: Vec<Plan<W>>,
    /// Branches reached by the selection of the round.
    round_visited: IndexSet,
    /// Branches expanded in the round.
    round_expanded: IndexSet,
    /// Branches of the round through which the selection descended, with their depth: they are backpropagated.
    round_internal: Vec<(u32, u32)>,
    /// Leaves of the round: (branch, parent through which it was reached, its value of the parent's best attribute).
    round_leaves: Vec<(u32, u32, u8)>,
    stats: Stats,
    /// Addition for the experiments: whether the serial search expands the sibling of the selected tip (true, as
    /// Branches) or the selected tip only (false, as textbook AO*).
    pub expand_sibling: bool,
}

impl<const W: usize> BinarySearch<W> {
    pub fn new(data: Data, max_depth: Option<u32>) -> Self {
        let p = Params {
            lambd: 0.0,
            n_total: data.n_total as f64,
            max_depth: max_depth.unwrap_or(u32::MAX),
            n_attributes: data.n_attributes as u32,
        };
        let q = data.n_attributes;
        BinarySearch {
            p,
            g: Graph::new(),
            exps: Vec::new(),
            root: NONE,
            scratch: Scratch::new(&data),
            path: Vec::new(),
            treated: vec![0; q],
            generation: 0,
            plan_buffer: Plan::default(),
            resolved: Vec::new(),
            crew: None,
            threads: 0,
            scratches: Vec::new(),
            plans: Vec::new(),
            round_visited: IndexSet::default(),
            round_expanded: IndexSet::default(),
            round_internal: Vec::new(),
            round_leaves: Vec::new(),
            stats: Stats::default(),
            expand_sibling: true,
            data,
        }
    }

    /// Evaluates the root and splits it with respect to every attribute (LatticeBinary.initialise).
    fn initialise(&mut self) {
        let counts: Vec<u32> = (0..self.data.n_classes).map(|c| bits::popcount(self.data.class(c))).collect();
        let (pred, pred_n) = if self.data.encoding == Encoding::Multi {
            // As class_counts.majority: ties broken by the first example.
            majority_first(&counts, |c| bits::first(self.data.class(c)).unwrap())
        } else {
            majority_lowest(&counts)
        };
        let root = new_node(Id::zero(), self.data.n_total as u32, pred, pred_n, &self.p);
        self.root = self.g.insert(root);
        self.expand(self.root, None);
    }

    /// Plans the expansion of branch `b`, whose parent on the selection path is `parent` (None for the root): splits it
    /// with respect to each of its remaining attributes. Only reads the search graph, so that the expansions of a round
    /// can be planned in parallel: the children that are not in the memo yet are returned as new branches, and the
    /// queue and the updates of `b` are computed but not applied (see apply).
    fn plan(&self, b: u32, parent: Option<u32>, s: &mut Scratch, out: &mut Plan<W>) {
        let words = self.data.words;
        let k = self.data.n_classes;
        let node = self.g.nodes[b];
        debug_assert!(node.exp == NONE, "The branch has already been expanded.");
        let id = node.id;

        // Bit vector of the branch: the conjunction of the indicator vectors of its literals.
        s.bv.copy_from_slice(&self.data.full);
        id.for_each_bit(|l| bits::and_into(&mut s.bv, self.data.lit(l)));
        for c in 0..k {
            bits::and_to(&mut s.bvy[c * words..(c + 1) * words], &s.bv, self.data.class(c));
            s.counts_b[c] = bits::popcount(&s.bvy[c * words..(c + 1) * words]);
        }
        let n_b = node.n_samples;

        // An attribute whose split is degenerate at the parent (all its examples have the same value) is degenerate
        // at the branch too: it is skipped. These are the attributes without an entry in the parent's queue.
        let prune = parent.is_some();
        if let Some(parent) = parent {
            s.allowed.fill(0);
            for e in self.exps[self.g.nodes[parent].exp as usize].iter() {
                let a = e.attribute as usize;
                s.allowed[a >> 6] |= 1u64 << (a & 63);
            }
        }

        let lambd = self.p.lambd;
        let mut value_greedy = node.value_greedy;
        let mut attribute_opt = node.attribute_opt;
        out.b = b;
        out.new.clear();
        out.entries.clear();
        let new = &mut out.new;
        let entries = &mut out.entries;
        // A new child: stored in the plan, referred to with the flag NEW.
        let mut add = |node: Node<W>| -> (u32, Node<W>) {
            new.push(node);
            ((new.len() - 1) as u32 | NEW, node)
        };
        for a in 0..self.data.n_attributes {
            let (bit_l, bit_r) = (2 * a, 2 * a + 1);
            if id.get(bit_l) || id.get(bit_r) {
                continue; // Attribute already used by the branch.
            }
            if prune && (s.allowed[a >> 6] >> (a & 63)) & 1 == 0 {
                continue;
            }
            let (id_l, id_r) = (id.with(bit_l), id.with(bit_r));
            let old = |i: u32| (i, self.g.nodes[i]);
            let ((l, nl), (r, nr)) = match self.g.find(&id_l) {
                Some(l) => {
                    let n_l = self.g.nodes[l].n_samples;
                    if n_l == n_b || n_l == 0 {
                        continue; // Degenerate split.
                    }
                    match self.g.find(&id_r) {
                        Some(r) => (old(l), old(r)),
                        None => {
                            self.count(s, bit_r);
                            (old(l), add(self.create(id_r, &s.counts)))
                        }
                    }
                }
                None => match self.g.find(&id_r) {
                    Some(r) => {
                        let n_r = self.g.nodes[r].n_samples;
                        if n_r == n_b || n_r == 0 {
                            continue;
                        }
                        self.count(s, bit_l);
                        (add(self.create(id_l, &s.counts)), old(r))
                    }
                    None => {
                        let n_r = self.count(s, bit_r);
                        if n_r == n_b || n_r == 0 {
                            continue;
                        }
                        let r = add(self.create(id_r, &s.counts));
                        for c in 0..k {
                            s.counts[c] = s.counts_b[c] - s.counts[c];
                        }
                        (add(self.create(id_l, &s.counts)), r)
                    }
                },
            };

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
            entries.push(PlanEntry { value, values: [nl.value, nr.value], children: [l, r], attribute: a as u16, mask, key });
            let value_children_greedy = -lambd + value_children_greedy;
            if value_children_greedy > value_greedy {
                attribute_opt = a as u16;
                value_greedy = value_children_greedy;
            }
        }

        heap::heapify(entries, better_plan);
        let mut updated = node;
        updated.value_greedy = value_greedy;
        updated.attribute_opt = attribute_opt;
        let value_terminal = updated.value_terminal(self.p.n_total);
        if let Some(top) = entries.first() {
            updated.value = top.value - lambd;
            if top.mask == 0 {
                updated.set_complete(); // The best split has complete children only.
            }
            if updated.value <= value_terminal {
                updated.set_complete();
                updated.set_terminal();
                updated.value = value_terminal;
            }
        } else {
            // Every split is degenerate.
            updated.set_complete();
            updated.set_terminal();
            updated.value = value_terminal;
        }
        out.node = Some(updated);
    }

    /// Class counts of the examples of the branch being planned that have the literal `lit`, in s.counts.
    #[inline]
    fn count(&self, s: &mut Scratch, lit: usize) -> u32 {
        let words = self.data.words;
        let m = self.data.lit(lit);
        let mut n = 0;
        for c in 0..self.data.n_classes {
            let x = bits::popcount_and(&s.bvy[c * words..(c + 1) * words], m);
            s.counts[c] = x;
            n += x;
        }
        n
    }

    /// The new branch `id`, with class counts `counts`.
    #[inline]
    fn create(&self, id: Id<W>, counts: &[u32]) -> Node<W> {
        let n: u32 = counts.iter().sum();
        let (pred, pred_n) = majority_lowest(counts);
        new_node(id, n, pred, pred_n, &self.p)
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
        let child = |c: u32| if c & NEW != 0 { resolved[(c & !NEW) as usize] } else { c };
        // The order of the heap is kept: the entries compare as their plans did.
        let entries: Box<[Entry]> = plan
            .entries
            .iter()
            .map(|e| Entry { value: e.value, children: [child(e.children[0]), child(e.children[1])], attribute: e.attribute, mask: e.mask, key: e.key })
            .collect();
        let mut node = plan.node.expect("a planned expansion");
        node.exp = self.exps.len() as u32;
        self.exps.push(entries);
        self.stats.expansions += 1;
        self.g.nodes[plan.b] = node;
        if node.complete() {
            self.compact(plan.b);
        }
    }

    /// Expands branch `b` (plans and applies its expansion).
    fn expand(&mut self, b: u32, parent: Option<u32>) {
        let mut s = std::mem::take(&mut self.scratch);
        let mut plan = std::mem::take(&mut self.plan_buffer);
        self.plan(b, parent, &mut s, &mut plan);
        self.apply(&plan, false);
        self.scratch = s;
        self.plan_buffer = plan;
    }

    /// Selection of the batch search: descends from `b` through the incomplete children of the best split of each
    /// branch (the child of `key` first, so that the first leaf is the one of the serial selection), until k leaves
    /// (unexpanded or complete branches) are reached.
    fn descend(&mut self, b: u32, k: usize) {
        self.round_visited.insert(b);
        let top = self.exps[self.g.nodes[b].exp as usize][0];
        let order = if top.key == 1 { [1, 0] } else { [0, 1] };
        for c in order {
            if (top.mask >> c) & 1 == 0 {
                continue;
            }
            if self.round_leaves.len() >= k {
                break;
            }
            let child = top.children[c];
            if self.round_visited.contains(&child) {
                continue; // Reached through another parent (the search graph is a DAG).
            }
            let n = &self.g.nodes[child];
            if n.complete() || n.exp == NONE {
                self.round_visited.insert(child);
                self.round_leaves.push((child, b, c as u8));
            } else {
                self.descend(child, k);
            }
        }
        self.round_internal.push((b, self.g.nodes[b].depth()));
    }

    /// Adds `b` to the tips of the round, unless it is complete, already expanded or already a tip.
    fn add_tip(&mut self, tips: &mut Vec<(u32, u32)>, b: u32, parent: u32) {
        let n = &self.g.nodes[b];
        if !n.complete() && n.exp == NONE && self.round_expanded.insert(b) {
            tips.push((b, parent));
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
    /// One round of the batch search: selects up to k leaves of the best partial solution tree, expands them (with
    /// their siblings, as the serial search), then backpropagates the branches of the round by decreasing depth, so
    /// that a parent is updated once all its children of the round are.
    fn step_batch(&mut self, k: usize) {
        self.round_visited.clear();
        self.round_expanded.clear();
        self.round_internal.clear();
        self.round_leaves.clear();
        self.descend(self.root, k);
        let leaves = std::mem::take(&mut self.round_leaves);
        self.stats.leaves += leaves.len() as u64;

        // The tips: the unexpanded leaves and their siblings.
        let mut tips = Vec::with_capacity(2 * leaves.len());
        for &(b, parent, c) in &leaves {
            self.add_tip(&mut tips, b, parent);
            let sibling = self.exps[self.g.nodes[parent].exp as usize][0].children[1 - c as usize];
            self.add_tip(&mut tips, sibling, parent);
        }
        // Their expansions are planned in parallel, against the search graph as it was before the round, then applied
        // in the order of the tips: the search does not depend on the number of threads.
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
                    let (b, parent) = tips[i];
                    this.plan(b, Some(parent), &mut *scratches_ptr.get().add(w), &mut *plans_ptr.get().add(i));
                });
                self.scratches = scratches;
            }
            _ => {
                let mut s = std::mem::take(&mut self.scratch);
                for (i, &(b, parent)) in tips.iter().enumerate() {
                    self.plan(b, Some(parent), &mut s, &mut plans[i]);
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
        for &(p, _) in &internal {
            self.update_parent(p);
            if self.g.nodes[p].complete() {
                self.compact(p);
            }
        }
        self.round_internal = internal;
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
        if self.expand_sibling && !s.complete() && s.exp == NONE {
            self.expand(sibling, Some(parent));
        }
        self.backpropagate(&path);
        self.path = path;
    }
}

impl<const W: usize> Engine for BinarySearch<W> {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult {
        self.p.lambd = lambd;
        self.threads = lim.threads;
        // The workers of the batch search, for the duration of the search.
        if self.root == NONE {
            self.initialise();
        }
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
                if n.terminal() || n.exp == NONE || n.attribute_opt == NO_ATTRIBUTE || self.exps[n.exp as usize].is_empty() {
                    return None;
                }
                let e = self.exps[n.exp as usize].iter().find(|e| e.attribute == n.attribute_opt)?;
                Some((n.attribute_opt as usize, e.children.to_vec()))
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
                has_children: n.exp != NONE && !self.exps[n.exp as usize].is_empty(),
                pred: n.pred as u32,
            })
            .collect()
    }
}

/// A node of a tree read from the search graph (see BinarySearch::partial).
#[derive(Clone, Debug)]
pub struct PartialNode {
    /// The splitting attribute, None for a leaf.
    pub attribute: Option<usize>,
    /// The left (value 0) and right (value 1) children, indices in the tree.
    pub children: [usize; 2],
    /// The branch in the search graph.
    pub branch: u32,
    /// For a leaf: whether its branch is not complete (its optimal subtree is unknown).
    pub tip: bool,
}

impl<const W: usize> BinarySearch<W> {
    /// The tips of the best partial solution tree: the unexpanded incomplete branches reached from the root through
    /// the incomplete children of the top of each queue (the selection of a round of the batch search, without a
    /// limit), with the bits of their literals. The branches traversed are kept for `close`.
    pub fn tips(&mut self) -> Vec<(u32, Vec<usize>)> {
        self.round_visited.clear();
        self.round_internal.clear();
        self.round_leaves.clear();
        if self.g.nodes[self.root].complete() {
            return Vec::new();
        }
        self.descend(self.root, usize::MAX);
        let nodes = &self.g.nodes;
        self.round_leaves.iter().filter(|&&(b, _, _)| !nodes[b].complete() && nodes[b].exp == NONE).map(|&(b, _, _)| (b, nodes[b].id.bits())).collect()
    }

    /// Makes the tips `solved` (branch, optimal value) complete, then backpropagates the branches traversed by the
    /// last call to `tips` by decreasing depth, as a round of the batch search does after its expansions. A solved tip
    /// stays unexpanded: its optimal subtree is kept by the caller.
    pub fn close(&mut self, solved: &[(u32, f64)]) {
        let n_total = self.p.n_total;
        for &(b, value) in solved {
            let n = &mut self.g.nodes[b];
            n.value = value;
            n.value_greedy = value;
            n.set_complete();
            if value <= n.value_terminal(n_total) {
                n.set_terminal();
            }
        }
        let mut internal = std::mem::take(&mut self.round_internal);
        internal.sort_by(|a, b| b.1.cmp(&a.1)); // Stable: decreasing depth.
        for &(p, _) in &internal {
            self.update_parent(p);
            if self.g.nodes[p].complete() {
                self.compact(p);
            }
        }
        self.round_internal = internal;
    }

    /// The incumbent: the optimal attributes (best tree found so far) followed from the root, as Engine::tree, with
    /// the branch of each node.
    pub fn partial(&self) -> Vec<PartialNode> {
        let nodes = &self.g.nodes;
        if self.root == NONE {
            return vec![PartialNode { attribute: None, children: [0; 2], branch: NONE, tip: true }];
        }
        let split = |b: u32| -> Option<(usize, [u32; 2])> {
            let n = &nodes[b];
            if n.terminal() || n.exp == NONE || n.attribute_opt == NO_ATTRIBUTE || self.exps[n.exp as usize].is_empty() {
                return None;
            }
            let e = self.exps[n.exp as usize].iter().find(|e| e.attribute == n.attribute_opt)?;
            Some((n.attribute_opt as usize, e.children))
        };
        let mut tree = Vec::new();
        let mut stack = vec![(self.root, usize::MAX, 0usize)];
        while let Some((b, parent, position)) = stack.pop() {
            let index = tree.len();
            let s = split(b);
            tree.push(PartialNode { attribute: s.map(|s| s.0), children: [0; 2], branch: b, tip: s.is_none() && !nodes[b].complete() });
            if parent != usize::MAX {
                tree[parent].children[position] = index;
            }
            if let Some((_, children)) = s {
                stack.push((children[1], index, 1));
                stack.push((children[0], index, 0));
            }
        }
        tree
    }
}
