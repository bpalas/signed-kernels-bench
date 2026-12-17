use rand::seq::SliceRandom;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::io::{BufRead, BufReader};

pub struct Graph {
    pub n: usize,
    pub u: Vec<usize>,
    pub v: Vec<usize>,
    pub sign: Vec<i8>,
}

pub struct Csr {
    pub n: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

pub fn read_tsv(path: &str) -> Graph {
    let file = std::fs::File::open(path).expect("graph file");
    let mut lines = BufReader::new(file).lines();
    let head = lines.next().unwrap().unwrap();
    let mut it = head.split_whitespace().map(|x| x.parse::<usize>().unwrap());
    let (n, m) = (it.next().unwrap(), it.next().unwrap());
    let (mut u, mut v, mut sign) = (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
    for line in lines.take(m) {
        let line = line.unwrap();
        let mut p = line.split_whitespace();
        u.push(p.next().unwrap().parse().unwrap());
        v.push(p.next().unwrap().parse().unwrap());
        sign.push(p.next().unwrap().parse().unwrap());
    }
    Graph { n, u, v, sign }
}

pub fn build_csr(n: usize, u: &[usize], v: &[usize], s: &[i8]) -> Csr {
    let m = u.len();
    let mut indptr = vec![0usize; n + 1];
    for k in 0..m {
        indptr[u[k] + 1] += 1;
        indptr[v[k] + 1] += 1;
    }
    for i in 0..n {
        indptr[i + 1] += indptr[i];
    }
    let mut fill = indptr[..n].to_vec();
    let mut indices = vec![0usize; 2 * m];
    let mut data = vec![0f64; 2 * m];
    for k in 0..m {
        let (a, b, x) = (u[k], v[k], s[k] as f64);
        indices[fill[a]] = b;
        data[fill[a]] = x;
        fill[a] += 1;
        indices[fill[b]] = a;
        data[fill[b]] = x;
        fill[b] += 1;
    }
    Csr { n, indptr, indices, data }
}

impl Graph {
    pub fn csr(&self) -> Csr {
        build_csr(self.n, &self.u, &self.v, &self.sign)
    }

    pub fn permuted_csr(&self, rng: &mut Xoshiro256PlusPlus) -> Csr {
        let mut s = self.sign.clone();
        s.shuffle(rng);
        build_csr(self.n, &self.u, &self.v, &s)
    }
}

impl Csr {
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let mut acc = 0.0;
            for p in self.indptr[i]..self.indptr[i + 1] {
                acc += self.data[p] * x[self.indices[p]];
            }
            y[i] = acc;
        }
    }
}
