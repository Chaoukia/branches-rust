//! The interface of the searches, independent of the width of the identifiers, and the main loop of `solve`.

use crate::binary::BinarySearch;
use crate::data::{Data, Encoding};
use crate::memory::footprint;
use crate::ordinal::OrdinalSearch;
use std::time::Instant;

/// Limits of a call to `solve`.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum number of iterations.
    pub n: u64,
    /// Number of iterations between two progress reports; the time limit is checked at these reports.
    pub print_iter: u64,
    /// Time limit in seconds.
    pub time_limit: f64,
    /// The search stops once the memory of the process exceeds this number of bytes (checked every 100 iterations).
    pub memory_limit: Option<u64>,
    /// 0: the serial search (one selection path per iteration). k >= 1 (usize::MAX: no limit, all the tips): batch search, each iteration (round) selects
    /// up to k leaves of the best partial solution tree, expands them, then backpropagates level by level (see
    /// Stepper::step_batch). With k = 1, the batch search is the serial one.
    pub batch: usize,
    /// Batch search (multiway splits): number of threads planning the expansions of a round (0: as many as cores).
    /// Binary splits: number of threads of the depth-first search after the switch (0: as many as cores).
    pub threads: usize,
    /// Options of the search with binary splits (see binary.rs); the search with multiway splits ignores them.
    pub binary: BinaryOptions,
}

/// How the search with binary splits identifies a branch in its memo.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Key {
    /// A 128-bit hash of its examples and depth: two paths reaching the same examples share the branch.
    Examples,
    /// A 128-bit hash of the literals of its path.
    Literals,
}

/// Which child of the selected split the search with binary splits goes into (the incomplete one with the largest
/// score).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ChildRule {
    /// The largest gap between its upper and lower bounds: the child whose value can drop the most.
    Gap,
    /// The most examples.
    Examples,
    /// The largest upper bound.
    Upper,
    /// The largest lower bound (the value of the best tree found below it).
    Lower,
    /// The lowest lower bound: the rule of the classic search of Branches.
    LowestLower,
}

impl Key {
    pub fn parse(s: &str) -> Result<Key, String> {
        match s {
            "examples" => Ok(Key::Examples),
            "literals" => Ok(Key::Literals),
            _ => Err("key must be 'examples' or 'literals'.".into()),
        }
    }
}

impl ChildRule {
    pub fn parse(s: &str) -> Result<ChildRule, String> {
        match s {
            "gap" => Ok(ChildRule::Gap),
            "examples" => Ok(ChildRule::Examples),
            "upper" => Ok(ChildRule::Upper),
            "lower" => Ok(ChildRule::Lower),
            "lowest_lower" => Ok(ChildRule::LowestLower),
            _ => Err("child_rule must be 'gap', 'examples', 'upper', 'lower' or 'lowest_lower'.".into()),
        }
    }
}

/// Options of the search with binary splits.
#[derive(Clone, Copy, Debug)]
pub struct BinaryOptions {
    pub key: Key,
    pub child_rule: ChildRule,
    /// With a memory limit: switch to depth-first search at the tips of the best partial solution tree once the memory
    /// reaches the limit minus `switch_margin` bytes, rather than stopping at the limit.
    pub dfs_switch: bool,
    pub switch_margin: u64,
    /// Total size in bytes of the memos of the depth-first search (one per thread, cleared when full).
    pub memo: u64,
    /// At the end of the search, complete each tip of the tree returned that is not solved with a greedy subtree.
    pub greedy: bool,
}

impl Default for BinaryOptions {
    fn default() -> Self {
        BinaryOptions { key: Key::Examples, child_rule: ChildRule::Gap, dfs_switch: true, switch_margin: 2 << 30, memo: 1 << 30, greedy: true }
    }
}

/// Numbers of the THREADS threads whose parallel runtime is estimated by Stats::rounds_threads.
pub const THREADS: [u64; 4] = [2, 4, 8, 12];

/// Counters of a search, to evaluate batch selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Number of expansions.
    pub expansions: u64,
    /// Number of leaves selected (expanded tips and complete branches reached), batch search only.
    pub leaves: u64,
    /// Sum over the rounds of ceil(expansions of the round / threads), for each number of THREADS: the number of
    /// expansion steps of a parallel search with that many threads, if all expansions took the same time.
    pub rounds_threads: [u64; 4],
    /// Search with binary splits: whether it switched to depth-first search, when (seconds), its rounds, the tips they
    /// solved, the expansions of the depth-first search, and the tips completed with a greedy subtree at the end.
    pub switched: bool,
    pub switch_time: f64,
    pub rounds: u64,
    pub tips_solved: u64,
    pub dfs_expansions: u64,
    pub greedy_tips: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// The root is complete: the Decision Tree is optimal.
    Complete,
    /// The maximum number of iterations was reached.
    Incomplete,
    TimeOut,
    MemoryLimit,
    /// The callback asked to stop (e.g. a KeyboardInterrupt).
    Interrupted,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Complete => "complete",
            Status::Incomplete => "incomplete",
            Status::TimeOut => "timeout",
            Status::MemoryLimit => "memory",
            Status::Interrupted => "interrupted",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SolveResult {
    /// As the Python implementation: the index of the last iteration, plus one if the loop ended normally.
    pub iterations: u64,
    pub status: Status,
}

/// Calls of the main loop to its caller; returning false stops the search.
pub enum Event {
    /// Every `print_iter` iterations, with the index of the iteration.
    Progress(u64),
    /// Every 1024 iterations, to let the caller handle signals.
    Tick,
}

/// One iteration of a search.
pub trait Stepper {
    fn root_complete(&self) -> bool;
    fn step(&mut self);
    /// One round of the batch search, selecting up to k leaves.
    fn step_batch(&mut self, k: usize);
    fn n_nodes(&self) -> usize;
    /// Bytes allocated at once by the growths of the search's tables that may happen within the next `headroom`
    /// new branches (see Graph::pending_growth).
    fn pending_growth(&self, headroom: usize) -> u64;
}

/// The main loop of `solve`, as in the Python implementation.
pub fn run<S: Stepper>(s: &mut S, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult {
    let start = Instant::now();
    let print_iter = lim.print_iter.max(1);
    let mut i: u64 = 1;
    let mut nodes_checked = s.n_nodes();
    while i <= lim.n && !s.root_complete() {
        if let Some(limit) = lim.memory_limit {
            // Every 100 iterations, before the iteration starts (the search graph is consistent). The memory grows
            // gradually, except when the memo doubles: the new table is allocated while the old one still exists. If
            // that may happen before the next check (within twice the branches created since the last one), the
            // memory it allocates counts too, so that the search stops before the jump rather than after it.
            if i % 100 == 0 {
                let nodes = s.n_nodes();
                let headroom = 2 * (nodes - nodes_checked) + 1024;
                nodes_checked = nodes;
                if footprint().is_some_and(|f| f + s.pending_growth(headroom) > limit) {
                    return SolveResult { iterations: i - 1, status: Status::MemoryLimit };
                }
            }
        }
        if lim.batch == 0 {
            s.step();
        } else {
            s.step_batch(lim.batch);
        }
        if i & 1023 == 0 && !cb(Event::Tick) {
            return SolveResult { iterations: i, status: Status::Interrupted };
        }
        if i % print_iter == 0 {
            if !cb(Event::Progress(i)) {
                return SolveResult { iterations: i, status: Status::Interrupted };
            }
            if start.elapsed().as_secs_f64() > lim.time_limit {
                return SolveResult { iterations: i, status: Status::TimeOut };
            }
        }
        i += 1;
    }
    let status = if s.root_complete() { Status::Complete } else { Status::Incomplete };
    SolveResult { iterations: i, status }
}

/// A node of the Decision Tree retrieved from the search graph.
#[derive(Clone, Debug)]
pub struct TreeNode {
    /// The splitting attribute, None for a leaf.
    pub attribute: Option<usize>,
    /// Indices of the children in the tree, by value of the attribute.
    pub children: Vec<usize>,
    pub pred: u32,
    pub depth: u32,
}

/// A branch of the search graph, to compare searches.
#[derive(Clone, Debug)]
pub struct NodeExport {
    /// Bits of the literals.
    pub lits: Vec<usize>,
    pub value: f64,
    pub value_greedy: f64,
    pub value_terminal: f64,
    pub complete: bool,
    pub terminal: bool,
    pub attribute_opt: Option<usize>,
    /// Whether the branch holds children (not after its compaction, unless it keeps those of its optimal attribute).
    pub has_children: bool,
    pub pred: u32,
}

pub trait Engine {
    fn solve(&mut self, lambd: f64, lim: &Limits, cb: &mut dyn FnMut(Event) -> bool) -> SolveResult;
    fn root_complete(&self) -> bool;
    fn n_nodes(&self) -> usize;
    /// The Decision Tree: the optimal attributes followed from the root; the root is node 0.
    fn tree(&self) -> Vec<TreeNode>;
    fn export(&self) -> Vec<NodeExport>;
    fn stats(&self) -> Stats;
}

/// Accounts the expansions of a round in the counters of the estimated parallel runtime.
pub fn count_round(stats: &mut Stats, expansions: u64) {
    for (r, t) in stats.rounds_threads.iter_mut().zip(THREADS) {
        *r += expansions.div_ceil(t);
    }
}

/// Builds the search for the data, with identifiers of the smallest supported width.
pub fn build(data: Data, max_depth: Option<u32>) -> Result<Box<dyn Engine>, String> {
    macro_rules! make {
        ($w:literal) => {
            match data.encoding {
                Encoding::Ordinal => Box::new(OrdinalSearch::<$w>::new(data, max_depth)) as Box<dyn Engine>,
                Encoding::Binary | Encoding::Multi => Box::new(BinarySearch::new(data, max_depth)) as Box<dyn Engine>,
            }
        };
    }
    Ok(match data.id_words() {
        1 => make!(1),
        2 => make!(2),
        3 => make!(3),
        4 => make!(4),
        5..=6 => make!(6),
        7..=8 => make!(8),
        9..=12 => make!(12),
        13..=16 => make!(16),
        _ => return Err("At most 1024 literals (attribute, value) are supported.".into()),
    })
}

/// Prediction of the tree for an example `x` (its attributes), as `predict` of the Python implementation.
pub fn predict(tree: &[TreeNode], x: &[i64]) -> u32 {
    let mut node = &tree[0];
    while let Some(a) = node.attribute {
        let v = x[a];
        if v < 0 || v as usize >= node.children.len() {
            return node.pred; // A value not observed during training.
        }
        node = &tree[node.children[v as usize]];
    }
    node.pred
}

/// Builds the tree from the root `root` of a search graph, following the optimal attributes: `split(node)` gives the
/// splitting attribute and the children of a node, None for a leaf; `leaf(node)` its prediction and depth.
pub fn extract_tree(root: u32, split: impl Fn(u32) -> Option<(usize, Vec<u32>)>, leaf: impl Fn(u32) -> (u32, u32)) -> Vec<TreeNode> {
    let mut tree = Vec::new();
    let mut stack = vec![(root, usize::MAX, 0usize)]; // (branch, parent in the tree, position among its children)
    while let Some((b, parent, position)) = stack.pop() {
        let (pred, depth) = leaf(b);
        let index = tree.len();
        let split = split(b);
        tree.push(TreeNode { attribute: split.as_ref().map(|s| s.0), children: Vec::new(), pred, depth });
        if parent != usize::MAX {
            tree[parent].children[position] = index;
        }
        if let Some((_, children)) = split {
            tree[index].children = vec![usize::MAX; children.len()];
            for (position, &c) in children.iter().enumerate().rev() {
                stack.push((c, index, position));
            }
        }
    }
    tree
}
