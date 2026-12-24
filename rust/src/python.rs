//! The Python extension module `branches._core`: the class `Search`, used by python/branches/_search.py.

use crate::data::{Data, Encoding};
use crate::engine::{build, BinaryOptions, ChildRule, Engine, Event, Key, Limits};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The search graph of Branches.
#[pyclass(unsendable, module = "branches._core")]
struct Search {
    engine: Option<Box<dyn Engine>>,
}

impl Search {
    fn engine(&mut self) -> PyResult<&mut Box<dyn Engine>> {
        self.engine.as_mut().ok_or_else(|| PyRuntimeError::new_err("The search graph has been released (reinitialise)."))
    }
}

#[pymethods]
impl Search {
    /// data: bytes of the data matrix (int64, row-major, n_rows x n_cols, the last column is the class).
    /// encoding: 'ordinal', 'binary' or 'multi'. max_depth: None for no maximum depth.
    #[new]
    #[pyo3(signature = (data, n_rows, n_cols, encoding, max_depth=None))]
    fn new(data: &Bound<'_, PyBytes>, n_rows: usize, n_cols: usize, encoding: &str, max_depth: Option<u32>) -> PyResult<Self> {
        let bytes = data.as_bytes();
        if bytes.len() != n_rows * n_cols * 8 {
            return Err(PyValueError::new_err("The data does not have the given shape."));
        }
        let values: Vec<i64> = bytes.chunks_exact(8).map(|b| i64::from_ne_bytes(b.try_into().unwrap())).collect();
        let encoding = Encoding::parse(encoding).map_err(PyValueError::new_err)?;
        let data = Data::new(&values, n_rows, n_cols, encoding).map_err(PyValueError::new_err)?;
        let engine = build(data, max_depth).map_err(PyValueError::new_err)?;
        Ok(Search { engine: Some(engine) })
    }

    /// Runs the search. progress(i) is called every print_iter iterations, before the time limit is checked.
    /// Returns (i, status) with status in {'complete', 'incomplete', 'timeout', 'memory', 'interrupted'}.
    /// Binary splits: key ('examples' or 'literals'), child_rule ('gap', 'examples', 'upper', 'lower' or 'lowest_lower'),
    /// dfs_switch, switch_margin and memo (bytes), greedy (see engine::BinaryOptions); threads are those of the
    /// depth-first search. Multiway splits: batch and threads of the batch search.
    #[pyo3(signature = (lambd, n, print_iter, time_limit, memory_limit=None, progress=None, batch=0, threads=0, key="examples", child_rule="gap", dfs_switch=true, switch_margin=2u64 << 30, memo=1u64 << 30, greedy=true))]
    fn solve(
        &mut self,
        py: Python<'_>,
        lambd: f64,
        n: u64,
        print_iter: u64,
        time_limit: f64,
        memory_limit: Option<u64>,
        progress: Option<Py<PyAny>>,
        batch: i64,
        threads: usize,
        key: &str,
        child_rule: &str,
        dfs_switch: bool,
        switch_margin: u64,
        memo: u64,
        greedy: bool,
    ) -> PyResult<(u64, &'static str)> {
        let binary = BinaryOptions {
            key: Key::parse(key).map_err(PyValueError::new_err)?,
            child_rule: ChildRule::parse(child_rule).map_err(PyValueError::new_err)?,
            dfs_switch,
            switch_margin,
            memo,
            greedy,
        };
        let engine = self.engine()?;
        let mut error: Option<PyErr> = None;
        let mut cb = |event: Event| -> bool {
            let r = match event {
                Event::Progress(i) => match &progress {
                    Some(f) => f.call1(py, (i,)).map(|_| ()),
                    None => Ok(()),
                },
                Event::Tick => py.check_signals(),
            };
            match r {
                Ok(()) => true,
                Err(e) => {
                    error = Some(e);
                    false
                }
            }
        };
        let batch = if batch < 0 { usize::MAX } else { batch as usize }; // -1: all the tips.
        let lim = Limits { n, print_iter, time_limit, memory_limit, batch, threads, binary };
        let result = engine.solve(lambd, &lim, &mut cb);
        if let Some(e) = error {
            return Err(e);
        }
        Ok((result.iterations, result.status.as_str()))
    }

    /// Whether the root is complete, i.e. the search proved the optimality of its Decision Tree.
    fn root_complete(&mut self) -> PyResult<bool> {
        Ok(self.engine()?.root_complete())
    }

    /// Counters of the search: (expansions, leaves selected, estimated parallel rounds for 2, 4, 8 and 12 threads).
    fn stats(&mut self) -> PyResult<(u64, u64, Vec<u64>)> {
        let s = self.engine()?.stats();
        Ok((s.expansions, s.leaves, s.rounds_threads.to_vec()))
    }

    /// Number of branches in the search graph.
    fn n_branches(&mut self) -> PyResult<usize> {
        Ok(self.engine()?.n_nodes())
    }

    /// The Decision Tree, as a list of nodes (attribute or -1 for a leaf, children indices, predicted class, depth);
    /// the root is node 0.
    fn tree(&mut self) -> PyResult<Vec<(i64, Vec<usize>, u32, u32)>> {
        Ok(self
            .engine()?
            .tree()
            .into_iter()
            .map(|t| (t.attribute.map_or(-1, |a| a as i64), t.children, t.pred, t.depth))
            .collect())
    }

    /// Every branch of the search graph: (bits of the literals, value, value_greedy, value_terminal, complete,
    /// terminal, attribute_opt or -1, has children, pred). To compare searches.
    #[allow(clippy::type_complexity)]
    fn export(&mut self) -> PyResult<Vec<(Vec<usize>, f64, f64, f64, bool, bool, i64, bool, u32)>> {
        Ok(self
            .engine()?
            .export()
            .into_iter()
            .map(|e| {
                (
                    e.lits,
                    e.value,
                    e.value_greedy,
                    e.value_terminal,
                    e.complete,
                    e.terminal,
                    e.attribute_opt.map_or(-1, |a| a as i64),
                    e.has_children,
                    e.pred,
                )
            })
            .collect())
    }

    /// Releases the search graph.
    fn release(&mut self) {
        self.engine = None;
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Search>()?;
    Ok(())
}
