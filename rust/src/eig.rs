use crate::graph::Csr;
use nalgebra::{DMatrix, SymmetricEigen};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize(x: &mut [f64]) {
    let s = dot(x, x).sqrt();
    x.iter_mut().for_each(|v| *v /= s);
}

/// Largest algebraic eigenpair. Lanczos with full reorthogonalization in
/// blocks of up to 60 vectors, restarted from the Ritz vector until the
/// residual is below 1e-10 (the tolerance of the Julia reference).
pub fn leading_eigen(a: &Csr) -> (f64, Vec<f64>) {
    let n = a.n;
    let block = n.min(60);
    let mut start = vec![1.0 / (n as f64).sqrt(); n];
    for _ in 0..2000 {
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(block);
        let (mut alpha, mut beta) = (Vec::with_capacity(block), Vec::with_capacity(block));
        let mut q = start.clone();
        normalize(&mut q);
        let mut w = vec![0.0; n];
        let mut last_beta = 0.0;
        for j in 0..block {
            a.matvec(&q, &mut w);
            alpha.push(dot(&w, &q));
            basis.push(q.clone());
            for _ in 0..2 {
                for b in &basis {
                    let c = dot(&w, b);
                    w.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
                }
            }
            last_beta = dot(&w, &w).sqrt();
            if last_beta < 1e-14 || j + 1 == block {
                break;
            }
            beta.push(last_beta);
            q = w.iter().map(|x| x / last_beta).collect();
        }
        let k = alpha.len();
        let mut t = DMatrix::zeros(k, k);
        for i in 0..k {
            t[(i, i)] = alpha[i];
            if i + 1 < k {
                t[(i, i + 1)] = beta[i];
                t[(i + 1, i)] = beta[i];
            }
        }
        let eig = SymmetricEigen::new(t);
        let (idx, theta) = eig.eigenvalues.iter().enumerate()
            .fold((0, f64::NEG_INFINITY), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        let y = eig.eigenvectors.column(idx);
        let mut x = vec![0.0; n];
        for (i, b) in basis.iter().enumerate() {
            x.iter_mut().zip(b).for_each(|(xv, bv)| *xv += y[i] * bv);
        }
        normalize(&mut x);
        let residual = (last_beta * y[k - 1]).abs();
        if residual <= 1e-10 || last_beta < 1e-14 || k == n {
            let imax = x.iter().enumerate()
                .fold((0, 0.0f64), |acc, (i, v)| if v.abs() > acc.1 { (i, v.abs()) } else { acc }).0;
            if x[imax] < 0.0 {
                x.iter_mut().for_each(|v| *v = -*v);
            }
            return (theta, x);
        }
        start = x;
    }
    panic!("lanczos did not converge");
}
