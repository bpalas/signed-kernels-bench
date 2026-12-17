use crate::graph::Csr;
use nalgebra::{DMatrix, SymmetricEigen};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::FRAC_1_SQRT_2;

const BASIS: usize = 60;
const KEEP: usize = 20;
const TOL: f64 = 1e-10;
const BREAKDOWN: f64 = 1e-14;
const MAX_RESTARTS: usize = 1000;
const CHUNK: usize = 512;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    let mut acc = [0.0f64; 8];
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f64>() + tail
}

fn axpy(c: f64, x: &[f64], y: &mut [f64]) {
    y.iter_mut().zip(x).for_each(|(yv, xv)| *yv += c * xv);
}

fn column(v: &[f64], n: usize, i: usize) -> &[f64] {
    &v[i * n..(i + 1) * n]
}

fn rows(n: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..n).step_by(CHUNK).map(move |r| r..(r + CHUNK).min(n))
}

fn orthogonalize(v: &[f64], n: usize, cols: usize, w: &mut [f64], h: &mut [f64]) -> f64 {
    let before = dot(w, w).sqrt();
    for i in 0..cols {
        h[i] = dot(column(v, n, i), w);
    }
    for i in 0..cols {
        axpy(-h[i], column(v, n, i), w);
    }
    let after = dot(w, w).sqrt();
    if after >= FRAC_1_SQRT_2 * before {
        return after;
    }
    for i in 0..cols {
        let c = dot(column(v, n, i), w);
        h[i] += c;
        axpy(-c, column(v, n, i), w);
    }
    dot(w, w).sqrt()
}

/// Largest algebraic eigenpair by thick-restart Lanczos (Wu-Simon).
pub fn leading_eigen(a: &Csr) -> (f64, Vec<f64>) {
    let n = a.n;
    let m = n.min(BASIS);
    let keep = KEEP.min(m.saturating_sub(1));
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
    let mut v = vec![0.0; n * (m + 1)];
    let mut u = vec![0.0; n * keep];
    let mut t = DMatrix::<f64>::zeros(m, m);
    let mut h = vec![0.0; m];
    let mut w = vec![0.0; n];
    v[..n].fill(1.0 / (n as f64).sqrt());
    let mut k = 0;
    for _ in 0..MAX_RESTARTS {
        let mut beta = 0.0;
        for j in k..m {
            let (head, tail) = v.split_at_mut((j + 1) * n);
            let next = &mut tail[..n];
            a.matvec(column(head, n, j), &mut w);
            beta = orthogonalize(head, n, j + 1, &mut w, &mut h);
            t[(j, j)] = h[j];
            if beta < BREAKDOWN && j + 1 < m {
                beta = 0.0;
                loop {
                    w.iter_mut().for_each(|x| *x = rng.gen::<f64>() - 0.5);
                    if orthogonalize(head, n, j + 1, &mut w, &mut h) > BREAKDOWN {
                        break;
                    }
                }
                let s = dot(&w, &w).sqrt();
                next.iter_mut().zip(&w).for_each(|(q, x)| *q = x / s);
            } else if beta > 0.0 {
                next.iter_mut().zip(&w).for_each(|(q, x)| *q = x / beta);
            } else {
                next.fill(0.0);
            }
            if j + 1 < m {
                t[(j, j + 1)] = beta;
                t[(j + 1, j)] = beta;
            }
        }
        let eig = SymmetricEigen::new(t.clone());
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&x, &y| eig.eigenvalues[y].total_cmp(&eig.eigenvalues[x]));
        let theta = eig.eigenvalues[order[0]];
        let residual = (beta * eig.eigenvectors[(m - 1, order[0])]).abs();
        if residual <= TOL * theta.abs().max(f64::EPSILON.powf(2.0 / 3.0)) || m == n {
            let y = eig.eigenvectors.column(order[0]);
            let mut x = vec![0.0; n];
            for l in 0..m {
                axpy(y[l], column(&v, n, l), &mut x);
            }
            let s = dot(&x, &x).sqrt();
            let imax = x.iter().enumerate()
                .fold((0, 0.0f64), |acc, (i, val)| if val.abs() > acc.1 { (i, val.abs()) } else { acc }).0;
            let s = if x[imax] < 0.0 { -s } else { s };
            x.iter_mut().for_each(|val| *val /= s);
            return (theta, x);
        }
        u.fill(0.0);
        for r in rows(n) {
            for i in 0..keep {
                let ui = &mut u[i * n + r.start..i * n + r.end];
                for l in 0..m {
                    axpy(eig.eigenvectors[(l, order[i])], &v[l * n + r.start..l * n + r.end], ui);
                }
            }
        }
        v[..n * keep].copy_from_slice(&u);
        v.copy_within(m * n..(m + 1) * n, keep * n);
        t.fill(0.0);
        for i in 0..keep {
            t[(i, i)] = eig.eigenvalues[order[i]];
            let s = beta * eig.eigenvectors[(m - 1, order[i])];
            t[(i, keep)] = s;
            t[(keep, i)] = s;
        }
        k = keep;
    }
    panic!("lanczos did not converge");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::build_csr;

    fn dense_leading(a: &Csr) -> (f64, Vec<f64>) {
        let mut d = DMatrix::<f64>::zeros(a.n, a.n);
        for i in 0..a.n {
            for p in a.indptr[i]..a.indptr[i + 1] {
                d[(i, a.indices[p])] += a.data[p];
            }
        }
        let eig = SymmetricEigen::new(d);
        let idx = eig.eigenvalues.imax();
        (eig.eigenvalues[idx], eig.eigenvectors.column(idx).iter().copied().collect())
    }

    fn check(a: &Csr) -> f64 {
        let (value, vector) = leading_eigen(a);
        let (expected, reference) = dense_leading(a);
        assert!((value - expected).abs() <= 1e-9 * expected.abs().max(1.0), "{value} vs {expected}");
        assert!((dot(&vector, &vector) - 1.0).abs() < 1e-12);
        assert!(dot(&vector, &reference).abs() > 1.0 - 1e-8);
        let imax = vector.iter().enumerate()
            .fold((0, 0.0f64), |acc, (i, x)| if x.abs() > acc.1 { (i, x.abs()) } else { acc }).0;
        assert!(vector[imax] > 0.0);
        value
    }

    fn graph(n: usize, edges: &[(usize, usize, i8)]) -> Csr {
        let u: Vec<usize> = edges.iter().map(|e| e.0).collect();
        let v: Vec<usize> = edges.iter().map(|e| e.1).collect();
        let s: Vec<i8> = edges.iter().map(|e| e.2).collect();
        build_csr(n, &u, &v, &s)
    }

    #[test]
    fn complete_positive_graph() {
        let n = 100;
        let edges: Vec<_> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j, 1))).collect();
        let value = check(&graph(n, &edges));
        assert!((value - (n as f64 - 1.0)).abs() < 1e-9);
    }

    #[test]
    fn path_with_small_gap() {
        let n = 200;
        let edges: Vec<_> = (0..n - 1).map(|i| (i, i + 1, 1)).collect();
        let value = check(&graph(n, &edges));
        let exact = 2.0 * (std::f64::consts::PI / (n as f64 + 1.0)).cos();
        assert!((value - exact).abs() < 1e-9);
    }

    #[test]
    fn component_missed_by_start_vector() {
        let cycle = 100;
        let mut edges: Vec<_> = (0..cycle).map(|i| (i, (i + 1) % cycle, 1)).collect();
        for i in 0..5 {
            for j in 5..10 {
                edges.push((cycle + i, cycle + j, -1));
            }
        }
        let value = check(&graph(cycle + 10, &edges));
        assert!((value - 5.0).abs() < 1e-9);
    }

    #[test]
    fn random_signed_graph() {
        let n = 300;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut edges = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                if rng.gen::<f64>() < 0.02 {
                    edges.push((i, j, if rng.gen::<f64>() < 0.6 { 1 } else { -1 }));
                }
            }
        }
        check(&graph(n, &edges));
    }
}
