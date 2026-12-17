mod eig;
mod graph;
mod pcd;

use graph::{Csr, Graph};
use pcd::Orders;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

fn rng(seed: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(seed)
}

fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn random_search(a: &Csr, r: &mut Xoshiro256PlusPlus) -> Vec<u8> {
    let x0 = pcd::random_start(a.n, r);
    pcd::search(a, &x0, Orders::Random(r), 1.0, 1.0 / a.n as f64, 50)
}

fn cl1_replicate(g: &Graph, seed: u64) -> f64 {
    let mut r = rng(seed);
    let a = g.permuted_csr(&mut r);
    let (_, u) = eig::leading_eigen(&a);
    let beta = 1.0 / a.n as f64;
    let mut best: Option<(f64, Vec<u8>)> = None;
    let mut consider = |x: Vec<u8>| {
        let f = pcd::objective(&a, &x, 1.0, beta);
        if best.as_ref().map_or(true, |(bf, _)| f > *bf) {
            best = Some((f, x));
        }
    };
    for _ in 0..5 {
        consider(random_search(&a, &mut r));
    }
    let init: Vec<u8> = u.iter().map(|&v| if v >= 0.0 { 1 } else { 2 }).collect();
    consider(pcd::search(&a, &init, Orders::Random(&mut r), 1.0, beta, 50));
    pcd::pol_e(&a, &best.unwrap().1)
}

fn run_kernel(kernel: &str, g: &Graph, seed: u64) -> f64 {
    let mut r = rng(seed);
    match kernel {
        "permute_signs" => {
            let t = Instant::now();
            let _ = g.permuted_csr(&mut r);
            t.elapsed().as_secs_f64()
        }
        "cl1_replicate" => {
            let t = Instant::now();
            let _ = cl1_replicate(g, seed);
            t.elapsed().as_secs_f64()
        }
        "leading_eigen" => {
            let a = g.permuted_csr(&mut r);
            let t = Instant::now();
            let _ = eig::leading_eigen(&a);
            t.elapsed().as_secs_f64()
        }
        "pcd_local_search" => {
            let a = g.permuted_csr(&mut r);
            let x0 = pcd::random_start(a.n, &mut r);
            let beta = 1.0 / a.n as f64;
            let t = Instant::now();
            let x = pcd::search(&a, &x0, Orders::Random(&mut r), 1.0, beta, 50);
            let _ = pcd::objective(&a, &x, 1.0, beta);
            t.elapsed().as_secs_f64()
        }
        other => panic!("unknown kernel {other}"),
    }
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let sub = args[1].as_str();
    let opts: HashMap<&str, &str> = args[2..].chunks(2)
        .map(|c| (c[0].trim_start_matches("--"), c[1].as_str())).collect();
    let int = |k: &str| opts[k].parse::<u64>().unwrap();
    let g = graph::read_tsv(opts["graph"]);
    match sub {
        "measure" => {
            let (kernel, reps, warmup, threads, seed) =
                (opts["kernel"], int("reps"), int("warmup"), int("threads") as usize, int("seed"));
            for w in 1..=warmup {
                run_kernel(kernel, &g, seed + 1_000_000 + w);
            }
            println!("startup,{}", t0.elapsed().as_secs_f64());
            if threads == 1 {
                for r in 1..=reps {
                    println!("{kernel},1,{r},{},{}", run_kernel(kernel, &g, seed + r), rss_mb());
                }
            } else {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let wall = match kernel {
                    "leading_eigen" => {
                        let inputs: Vec<Csr> = (1..=reps).map(|r| g.permuted_csr(&mut rng(seed + r))).collect();
                        let t = Instant::now();
                        pool.install(|| inputs.par_iter().for_each(|a| { eig::leading_eigen(a); }));
                        t.elapsed()
                    }
                    "pcd_local_search" => {
                        let mut inputs: Vec<_> = (1..=reps).map(|r| {
                            let mut rr = rng(seed + r);
                            let a = g.permuted_csr(&mut rr);
                            let x0 = pcd::random_start(a.n, &mut rr);
                            (a, x0, rr)
                        }).collect();
                        let t = Instant::now();
                        pool.install(|| inputs.par_iter_mut().for_each(|(a, x0, rr)| {
                            let beta = 1.0 / a.n as f64;
                            let x = pcd::search(a, x0, Orders::Random(rr), 1.0, beta, 50);
                            let _ = pcd::objective(a, &x, 1.0, beta);
                        }));
                        t.elapsed()
                    }
                    _ => {
                        let t = Instant::now();
                        pool.install(|| (1..=reps).into_par_iter().for_each(|r| { run_kernel(kernel, &g, seed + r); }));
                        t.elapsed()
                    }
                };
                println!("{kernel},{threads},-1,{},{}", wall.as_secs_f64() / reps as f64, rss_mb());
            }
        }
        "eig" => {
            let (value, vector) = eig::leading_eigen(&g.csr());
            println!("{}", serde_json::json!({"value": value, "vector": vector}));
        }
        "pcd-replay" => {
            let fx: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(opts["fixture"]).unwrap()).unwrap();
            let x0: Vec<u8> = fx["pcd"]["x0"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
            let orders: Vec<Vec<usize>> = fx["pcd"]["orders"].as_array().unwrap().iter()
                .map(|o| o.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect())
                .collect();
            let a = g.csr();
            let beta = 1.0 / a.n as f64;
            let x = pcd::search(&a, &x0, Orders::Replay(&orders), 1.0, beta, 50);
            let f = pcd::objective(&a, &x, 1.0, beta);
            println!("{}", serde_json::json!({"x": x, "objective": f}));
        }
        "cl1-stats" => {
            let (reps, seed, threads) = (int("reps"), int("seed"), int("threads") as usize);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let vals: Vec<f64> = pool.install(|| (1..=reps).into_par_iter().map(|r| cl1_replicate(&g, seed + r)).collect());
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64 - 1.0)).sqrt();
            println!("{}", serde_json::json!({"mean": mean, "sd": sd, "reps": reps}));
        }
        other => panic!("unknown subcommand {other}"),
    }
}
