//! Command-line runner of the search, without Python, for benchmarking and profiling.
//!
//! Usage: branches <data.txt> <encoding> <lambd> [n=5000000] [time_limit=300] [print_iter=10000] [memory_limit_gb]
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
        eprintln!("Usage: {} <data.txt> <encoding> <lambd> [n] [time_limit] [print_iter] [memory_limit_gb]", args[0]);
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
    let lim = Limits {
        n: arg(4, 5e6) as u64,
        time_limit: arg(5, 300.0),
        print_iter: arg(6, 10000.0) as u64,
        memory_limit: args.get(7).map(|s| (s.parse::<f64>().unwrap() * 1024f64.powi(3)) as u64),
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
    println!(
        "{{\"iterations\": {}, \"status\": \"{}\", \"complete\": {}, \"runtime\": {:.4}, \"nodes\": {}, \"objective\": {}, \"accuracy\": {}, \"splits\": {}, \"leaves\": {}, \"depth\": {}, \"footprint_gb\": {:.3}}}",
        result.iterations,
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
