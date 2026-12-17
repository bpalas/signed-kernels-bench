use crate::graph::Csr;
use rand::seq::SliceRandom;
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub enum Orders<'a> {
    Replay(&'a [Vec<usize>]),
    Random(&'a mut Xoshiro256PlusPlus),
}

pub fn search(a: &Csr, x0: &[u8], mut orders: Orders, alpha: f64, beta: f64, max_iter: usize) -> Vec<u8> {
    let n = a.n;
    let mut x = x0.to_vec();
    let mut m = vec![[0.0f64; 3]; n];
    let mut sizes = [0.0f64; 3];
    for j in 0..n {
        if x[j] == 0 {
            continue;
        }
        sizes[x[j] as usize] += 1.0;
        for p in a.indptr[j]..a.indptr[j + 1] {
            m[a.indices[p]][x[j] as usize] += a.data[p];
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    for it in 0..max_iter {
        let visit: &[usize] = match &mut orders {
            Orders::Replay(o) => &o[it],
            Orders::Random(rng) => {
                order.shuffle(&mut **rng);
                &order
            }
        };
        let mut changed = false;
        for &i in visit {
            let orig = x[i] as usize;
            let eta = m[i][1] + m[i][2];
            let mut gains = [0.0f64; 3];
            for c in 1..3 {
                let sc = sizes[c] - if orig == c { 1.0 } else { 0.0 };
                gains[c] = (1.0 + alpha) * m[i][c] - alpha * eta - beta * (2.0 * sc + 1.0);
            }
            let mut best = 0;
            for c in 1..3 {
                if gains[c] > gains[best] {
                    best = c;
                }
            }
            if best != orig && gains[best] > gains[orig] + 1e-12 {
                for p in a.indptr[i]..a.indptr[i + 1] {
                    if orig > 0 {
                        m[a.indices[p]][orig] -= a.data[p];
                    }
                    if best > 0 {
                        m[a.indices[p]][best] += a.data[p];
                    }
                }
                if orig > 0 {
                    sizes[orig] -= 1.0;
                }
                if best > 0 {
                    sizes[best] += 1.0;
                }
                x[i] = best as u8;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    x
}

pub fn random_start(n: usize, rng: &mut Xoshiro256PlusPlus) -> Vec<u8> {
    (0..n).map(|_| rng.gen_range(0..3u8)).collect()
}

pub fn counts(a: &Csr, x: &[u8]) -> (f64, f64, f64, f64) {
    let (mut ip, mut in_, mut ep, mut en) = (0.0, 0.0, 0.0, 0.0);
    for j in 0..a.n {
        for p in a.indptr[j]..a.indptr[j + 1] {
            let i = a.indices[p];
            if i < j && x[i] != 0 && x[j] != 0 {
                let w = a.data[p];
                if x[i] == x[j] {
                    if w > 0.0 { ip += w } else { in_ -= w }
                } else if w < 0.0 {
                    en -= w
                } else {
                    ep += w
                }
            }
        }
    }
    (ip, in_, ep, en)
}

pub fn objective(a: &Csr, x: &[u8], alpha: f64, beta: f64) -> f64 {
    let (ip, in_, ep, en) = counts(a, x);
    let s1 = x.iter().filter(|&&v| v == 1).count() as f64;
    let s2 = x.iter().filter(|&&v| v == 2).count() as f64;
    (ip - in_) + alpha * (en - ep) - beta * (s1 * s1 + s2 * s2)
}

pub fn pol_e(a: &Csr, x: &[u8]) -> f64 {
    let (ip, in_, ep, en) = counts(a, x);
    let total = ip + in_ + ep + en;
    if total == 0.0 { f64::NAN } else { (ip + en - in_ - ep) / total }
}
