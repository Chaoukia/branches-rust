//! Command-line runner of the search, without Python, for benchmarking and profiling.
//!
//! Usage: branches <data.txt> <encoding> <lambd> [n=0] [time_limit=300] [print_iter=10000] [memory_limit_gb=0] [batch=0] [threads=0]
//!
//! n = 0: no maximum number of iterations; memory_limit_gb = 0: no memory limit; batch = 0: serial search, batch = k:
//! batch search selecting up to k leaves per round, batch = -1: all the tips (see engine::Limits::batch); threads: of
//! the batch search, 0 for as many as cores.
//!
//! The data file holds one example per line, integers separated by spaces, the class in the last column (the format
//! of data/preprocessed). Prints one JSON line with the result.

use branches_rs::data::{Data, Encoding};
use branches_rs::engine::{build, predict, Event, Limits, TreeNode};
use branches_rs::memory::footprint;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <data.txt> <encoding> <lambd> [n] [time_limit] [print_iter] [memory_limit_gb] [batch] [threads]", args[0]);
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("cannot read the data file");
    let rows: Vec<Vec<i64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().expect("integer data")).collect())
        .collect();
    let (n_rows, n_cols) = (rows.len(), rows[0].len());
    let values: Vec<i64> = rows.iter().flatten().copied().collect();
    let encoding = Encoding::parse(&args[2]).unwrap();
    let lambd: f64 = args[3].parse().unwrap();
    let arg = |i: usize, default: f64| args.get(i).map_or(default, |s| s.parse().unwrap());
    let n = arg(4, 0.0) as u64;
    let memory_limit_gb = arg(7, 0.0);
    let lim = Limits {
        n: if n == 0 { u64::MAX } else { n },
        time_limit: arg(5, 300.0),
        print_iter: arg(6, 10000.0) as u64,
        memory_limit: (memory_limit_gb > 0.0).then(|| (memory_limit_gb * 1024f64.powi(3)) as u64),
        batch: if arg(8, 0.0) < 0.0 { usize::MAX } else { arg(8, 0.0) as usize },
        threads: arg(9, 0.0) as usize,
    };

    let data = Data::new(&values, n_rows, n_cols, encoding).unwrap();
    let mut engine = build(data, None).unwrap();
    let start = Instant::now();
    let result = engine.solve(lambd, &lim, &mut |event| {
        if let Event::Progress(i) = event {
            eprintln!("Iteration {} | Memory: {:.2} GB", i, footprint().unwrap_or(0) as f64 / 1024f64.powi(3));
        }
        true
    });
    let runtime = start.elapsed().as_secs_f64();
    let memory = footprint().unwrap_or(0) as f64 / 1024f64.powi(3);

    let tree = engine.tree();
    let correct = rows.iter().filter(|r| predict(&tree, &r[..n_cols - 1]) as i64 == r[n_cols - 1]).count();
    let accuracy = correct as f64 / n_rows as f64;
    let leaves: Vec<&TreeNode> = tree.iter().filter(|t| t.attribute.is_none()).collect();
    let splits = tree.len() - leaves.len();
    let depth = leaves.iter().map(|t| t.depth).max().unwrap_or(0);
    let stats = engine.stats();
    println!(
        "{{\"batch\": {}, \"threads\": {}, \"iterations\": {}, \"expansions\": {}, \"selected\": {}, \"rounds_threads\": {:?}, \"status\": \"{}\", \"complete\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"footprint_gb\": {:.3}}}",
        if lim.batch == usize::MAX { -1 } else { lim.batch as i64 },
        lim.threads,
        result.iterations,
        stats.expansions,
        stats.leaves,
        stats.rounds_threads,
        result.status.as_str(),
        engine.root_complete(),
        runtime,
        engine.n_nodes(),
        accuracy - lambd * splits as f64,
        accuracy,
        splits,
        leaves.len(),
        depth,
        memory
    );
}
