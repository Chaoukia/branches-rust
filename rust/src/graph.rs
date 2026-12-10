//! The branches and the memo shared by the searches: the arena of the branches and a hash table of their indices.

use crate::arena::Arena;
use crate::bits::Id;
use hashbrown::HashTable;

pub const NONE: u32 = u32::MAX;
pub const NO_ATTRIBUTE: u16 = u16::MAX;

const COMPLETE: u8 = 1;
const TERMINAL: u8 = 2;

/// A branch.
///
/// Its depth (the number of literals), its remaining attributes (those without a literal) and its value of the terminal
/// action (`pred_n / n_total`) are not stored: they are derived from `id` and `pred_n`.
#[derive(Clone, Copy, Debug)]
pub struct Node<const W: usize> {
    /// Bitmask of the literals of the branch.
    pub id: Id<W>,
    /// Upper bound on the optimal value of the branch.
    pub value: f64,
    /// Best value calculated so far.
    pub value_greedy: f64,
    /// Number of examples of the branch.
    pub n_samples: u32,
    /// Number of examples of the predicted class.
    pub pred_n: u32,
    /// Index of the expansion of the branch (its children and queue), NONE if it has not been expanded.
    pub exp: u32,
    /// The optimal attribute, NO_ATTRIBUTE if none.
    pub attribute_opt: u16,
    /// The predicted class.
    pub pred: u8,
    flags: u8,
}

impl<const W: usize> Node<W> {
    /// Whether the search down the branch is complete.
    #[inline(always)]
    pub fn complete(&self) -> bool {
        self.flags & COMPLETE != 0
    }

    /// Whether the terminal action is optimal at the branch.
    #[inline(always)]
    pub fn terminal(&self) -> bool {
        self.flags & TERMINAL != 0
    }

    #[inline(always)]
    pub fn set_complete(&mut self) {
        self.flags |= COMPLETE;
    }

    #[inline(always)]
    pub fn set_terminal(&mut self) {
        self.flags |= TERMINAL;
    }

    /// Value of the terminal action: the proportion of examples correctly classified by the prediction.
    #[inline(always)]
    pub fn value_terminal(&self, n_total: f64) -> f64 {
        self.pred_n as f64 / n_total
    }

    #[inline(always)]
    pub fn depth(&self) -> u32 {
        self.id.count()
    }
}

/// Parameters of the search.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub lambd: f64,
    pub n_total: f64,
    /// Branches at this depth cannot be split.
    pub max_depth: u32,
    pub n_attributes: u32,
}

/// A new branch, evaluated as Branch.evaluate of the Python implementation.
///
/// `n` examples, of which `pred_n` of the predicted class `pred`.
#[inline]
pub fn new_node<const W: usize>(id: Id<W>, n: u32, pred: u8, pred_n: u32, p: &Params) -> Node<W> {
    let depth = id.count();
    let value_terminal = pred_n as f64 / p.n_total;
    let mut node = Node {
        id,
        value: value_terminal,
        value_greedy: value_terminal,
        n_samples: n,
        pred_n,
        exp: NONE,
        attribute_opt: NO_ATTRIBUTE,
        pred,
        flags: 0,
    };
    // The branch can be split if attributes remain (one attribute per literal) and the maximum depth is not reached.
    if depth < p.n_attributes && depth < p.max_depth {
        let value_split = -p.lambd + (n as f64 / p.n_total);
        node.value = if value_terminal > value_split { value_terminal } else { value_split };
        if node.value == value_terminal {
            node.flags = COMPLETE | TERMINAL; // The terminal action is proven optimal.
        }
    } else {
        node.flags = COMPLETE | TERMINAL;
    }
    node
}

/// The predicted class and its count: the class with the most examples, the lowest one in case of ties.
#[inline]
pub fn majority_lowest(counts: &[u32]) -> (u8, u32) {
    let mut best = 0;
    for k in 1..counts.len() {
        if counts[k] > counts[best] {
            best = k;
        }
    }
    (best as u8, counts[best])
}

/// The predicted class and its count: the class with the most examples, in case of ties the one whose first example
/// comes first in the data. `first(k)` is the index of the first example of class k in the branch.
#[inline]
pub fn majority_first(counts: &[u32], first: impl Fn(usize) -> usize) -> (u8, u32) {
    let (best, n) = majority_lowest(counts);
    let mut best = best as usize;
    if n > 0 && counts.iter().filter(|&&c| c == n).count() > 1 {
        let mut best_first = first(best);
        for k in best + 1..counts.len() {
            if counts[k] == n {
                let f = first(k);
                if f < best_first {
                    best = k;
                    best_first = f;
                }
            }
        }
    }
    (best as u8, n)
}

/// The branches and the memo, which maps the identifier of a branch to its index in the arena.
///
/// The hash table stores the 4-byte indices only: the identifiers are read from the arena.
pub struct Graph<const W: usize> {
    pub nodes: Arena<Node<W>>,
    table: HashTable<u32>,
}

impl<const W: usize> Graph<W> {
    pub fn new() -> Self {
        Graph { nodes: Arena::new(), table: HashTable::new() }
    }

    #[inline]
    pub fn find(&self, id: &Id<W>) -> Option<u32> {
        let nodes = &self.nodes;
        self.table.find(id.hash(), |&i| nodes[i].id == *id).copied()
    }

    /// Stores a branch which is not in the memo yet.
    #[inline]
    pub fn insert(&mut self, node: Node<W>) -> u32 {
        if self.table.len() == self.table.capacity() {
            self.grow();
        }
        let h = node.id.hash();
        let Graph { nodes, table } = self;
        let i = nodes.push(node);
        // There is room: the hasher is never called.
        table.insert_unique(h, i, |&j| nodes[j].id.hash());
        i
    }

    /// The index of the branch with the identifier of `node`, which is stored if it is not in the memo yet.
    #[inline]
    pub fn find_or_insert(&mut self, node: Node<W>) -> u32 {
        match self.find(&node.id) {
            Some(i) => i,
            None => self.insert(node),
        }
    }

    /// Doubles the capacity of the memo. Rather than letting the hash table rehash its entries in the order of its
    /// buckets, which reads the identifiers in random order from the arena, a new table is filled by reading the
    /// arena sequentially (a resize took 15% of the runtime on large search graphs).
    #[cold]
    fn grow(&mut self) {
        let capacity = (2 * self.table.capacity()).max(1024);
        let mut table = HashTable::with_capacity(capacity);
        for (i, node) in self.nodes.iter().enumerate() {
            table.insert_unique(node.id.hash(), i as u32, |&j: &u32| self.nodes[j].id.hash());
        }
        self.table = table;
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Bytes allocated by the next growth of the memo if it happens within the next `headroom` insertions, 0
    /// otherwise. During a growth, the old and the new tables coexist: the memory jumps by the size of the new table.
    pub fn pending_growth(&self, headroom: usize) -> u64 {
        if self.table.len() + headroom < self.table.capacity() {
            return 0;
        }
        let capacity = (2 * self.table.capacity()).max(1024);
        let buckets = (capacity * 8 / 7).next_power_of_two();
        (buckets * (std::mem::size_of::<u32>() + 1)) as u64 // An index and a control byte per bucket.
    }
}

/// Bytes allocated by the next growth of a vector if it happens within the next `headroom` pushes, 0 otherwise.
pub fn pending_vec_growth<T>(v: &Vec<T>, headroom: usize) -> u64 {
    if v.len() + headroom < v.capacity() {
        return 0;
    }
    (2 * v.capacity().max(headroom) * std::mem::size_of::<T>()) as u64
}

impl<const W: usize> Default for Graph<W> {
    fn default() -> Self {
        Self::new()
    }
}
