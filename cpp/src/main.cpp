#include <Spectra/SymEigsSolver.h>
#include <nlohmann/json.hpp>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Rng = std::mt19937_64;

struct Graph {
  long n = 0;
  std::vector<long> u, v;
  std::vector<int> sign;
};

struct Csr {
  long n = 0;
  std::vector<long> indptr, indices;
  std::vector<double> data;
  void matvec(const double* x, double* y) const {
    for (long i = 0; i < n; ++i) {
      double acc = 0;
      for (long p = indptr[i]; p < indptr[i + 1]; ++p) acc += data[p] * x[indices[p]];
      y[i] = acc;
    }
  }
};

struct CsrOp {
  using Scalar = double;
  const Csr& a;
  Eigen::Index rows() const { return a.n; }
  Eigen::Index cols() const { return a.n; }
  void perform_op(const double* x, double* y) const { a.matvec(x, y); }
};

Graph read_tsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  Graph g;
  long m;
  in >> g.n >> m;
  g.u.resize(m); g.v.resize(m); g.sign.resize(m);
  for (long k = 0; k < m; ++k) in >> g.u[k] >> g.v[k] >> g.sign[k];
  return g;
}

Csr build_csr(long n, const std::vector<long>& u, const std::vector<long>& v, const std::vector<int>& s) {
  long m = u.size();
  Csr a;
  a.n = n;
  a.indptr.assign(n + 1, 0);
  for (long k = 0; k < m; ++k) { a.indptr[u[k] + 1]++; a.indptr[v[k] + 1]++; }
  for (long i = 0; i < n; ++i) a.indptr[i + 1] += a.indptr[i];
  std::vector<long> fill(a.indptr.begin(), a.indptr.end() - 1);
  a.indices.resize(2 * m); a.data.resize(2 * m);
  for (long k = 0; k < m; ++k) {
    long x = u[k], y = v[k];
    a.indices[fill[x]] = y; a.data[fill[x]++] = s[k];
    a.indices[fill[y]] = x; a.data[fill[y]++] = s[k];
  }
  return a;
}

Csr permuted_csr(const Graph& g, Rng& rng) {
  std::vector<int> s = g.sign;
  std::shuffle(s.begin(), s.end(), rng);
  return build_csr(g.n, g.u, g.v, s);
}

std::pair<double, std::vector<double>> leading_eigen(const Csr& a) {
  CsrOp op{a};
  Spectra::SymEigsSolver<CsrOp> eigs(op, 1, std::min<long>(a.n, 60));
  Eigen::VectorXd init = Eigen::VectorXd::Constant(a.n, 1.0 / std::sqrt(double(a.n)));
  eigs.init(init.data());
  eigs.compute(Spectra::SortRule::LargestAlge, 1000, 1e-10);
  if (eigs.info() != Spectra::CompInfo::Successful) throw std::runtime_error("spectra did not converge");
  Eigen::VectorXd u = eigs.eigenvectors().col(0);
  u.normalize();
  Eigen::Index imax;
  u.cwiseAbs().maxCoeff(&imax);
  if (u[imax] < 0) u = -u;
  return {eigs.eigenvalues()[0], std::vector<double>(u.data(), u.data() + u.size())};
}

std::vector<int> pcd_search(const Csr& a, std::vector<int> x, const std::vector<std::vector<long>>* replay,
                            Rng* rng, double alpha, double beta, int max_iter) {
  long n = a.n;
  std::vector<double> M(3 * n, 0.0);
  double sizes[3] = {0, 0, 0};
  for (long j = 0; j < n; ++j) {
    if (x[j] == 0) continue;
    sizes[x[j]] += 1;
    for (long p = a.indptr[j]; p < a.indptr[j + 1]; ++p) M[3 * a.indices[p] + x[j]] += a.data[p];
  }
  std::vector<long> order(n);
  for (long i = 0; i < n; ++i) order[i] = i;
  for (int it = 0; it < max_iter; ++it) {
    if (!replay) std::shuffle(order.begin(), order.end(), *rng);
    const std::vector<long>& visit = replay ? (*replay)[it] : order;
    bool changed = false;
    for (long i : visit) {
      int orig = x[i];
      double eta = M[3 * i + 1] + M[3 * i + 2];
      double gains[3] = {0, 0, 0};
      for (int c = 1; c < 3; ++c) {
        double sc = sizes[c] - (orig == c ? 1 : 0);
        gains[c] = (1 + alpha) * M[3 * i + c] - alpha * eta - beta * (2 * sc + 1);
      }
      int best = 0;
      for (int c = 1; c < 3; ++c) if (gains[c] > gains[best]) best = c;
      if (best != orig && gains[best] > gains[orig] + 1e-12) {
        for (long p = a.indptr[i]; p < a.indptr[i + 1]; ++p) {
          if (orig > 0) M[3 * a.indices[p] + orig] -= a.data[p];
          if (best > 0) M[3 * a.indices[p] + best] += a.data[p];
        }
        if (orig > 0) sizes[orig] -= 1;
        if (best > 0) sizes[best] += 1;
        x[i] = best;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return x;
}

void counts(const Csr& a, const std::vector<int>& x, double c[4]) {
  c[0] = c[1] = c[2] = c[3] = 0;
  for (long j = 0; j < a.n; ++j)
    for (long p = a.indptr[j]; p < a.indptr[j + 1]; ++p) {
      long i = a.indices[p];
      if (i < j && x[i] != 0 && x[j] != 0) {
        double w = a.data[p];
        if (x[i] == x[j]) { if (w > 0) c[0] += w; else c[1] -= w; }
        else if (w < 0) c[3] -= w;
        else c[2] += w;
      }
    }
}

double objective(const Csr& a, const std::vector<int>& x, double alpha, double beta) {
  double c[4];
  counts(a, x, c);
  double s1 = std::count(x.begin(), x.end(), 1), s2 = std::count(x.begin(), x.end(), 2);
  return (c[0] - c[1]) + alpha * (c[3] - c[2]) - beta * (s1 * s1 + s2 * s2);
}

double pol_e(const Csr& a, const std::vector<int>& x) {
  double c[4];
  counts(a, x, c);
  double total = c[0] + c[1] + c[2] + c[3];
  return total == 0 ? NAN : (c[0] + c[3] - c[1] - c[2]) / total;
}

std::vector<int> random_start(long n, Rng& rng) {
  std::uniform_int_distribution<int> label(0, 2);
  std::vector<int> x0(n);
  for (auto& v : x0) v = label(rng);
  return x0;
}

std::vector<int> random_search(const Csr& a, Rng& rng) {
  return pcd_search(a, random_start(a.n, rng), nullptr, &rng, 1.0, 1.0 / a.n, 50);
}

double cl1_replicate(const Graph& g, unsigned long seed) {
  Rng rng(seed);
  Csr a = permuted_csr(g, rng);
  auto [value, u] = leading_eigen(a);
  double beta = 1.0 / a.n, best_f = -INFINITY;
  std::vector<int> best;
  auto consider = [&](std::vector<int> x) {
    double f = objective(a, x, 1.0, beta);
    if (f > best_f) { best_f = f; best = std::move(x); }
  };
  for (int r = 0; r < 5; ++r) consider(random_search(a, rng));
  std::vector<int> init(a.n);
  for (long i = 0; i < a.n; ++i) init[i] = u[i] >= 0 ? 1 : 2;
  consider(pcd_search(a, init, nullptr, &rng, 1.0, beta, 50));
  return pol_e(a, best);
}

double run_kernel(const std::string& kernel, const Graph& g, unsigned long seed) {
  Rng rng(seed);
  auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
  if (kernel == "permute_signs") { auto t = Clock::now(); permuted_csr(g, rng); return since(t); }
  if (kernel == "cl1_replicate") { auto t = Clock::now(); cl1_replicate(g, seed); return since(t); }
  Csr a = permuted_csr(g, rng);
  if (kernel == "leading_eigen") { auto t = Clock::now(); leading_eigen(a); return since(t); }
  if (kernel == "pcd_local_search") {
    std::vector<int> x0 = random_start(a.n, rng);
    double beta = 1.0 / a.n;
    auto t = Clock::now();
    auto x = pcd_search(a, std::move(x0), nullptr, &rng, 1.0, beta, 50);
    objective(a, x, 1.0, beta);
    return since(t);
  }
  throw std::runtime_error("unknown kernel " + kernel);
}

double rss_mb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::stod(line.substr(6)) / 1024.0;
  return NAN;
}

int main(int argc, char** argv) {
  auto t0 = Clock::now();
  std::string sub = argv[1];
  std::map<std::string, std::string> opt;
  for (int i = 2; i + 1 < argc; i += 2) opt[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto num = [&](const char* k) { return std::stoul(opt.at(k)); };
  Graph g = read_tsv(opt.at("graph"));
  if (sub == "measure") {
    std::string kernel = opt.at("kernel");
    unsigned long reps = num("reps"), warmup = num("warmup"), seed = num("seed");
    int threads = num("threads");
    for (unsigned long w = 1; w <= warmup; ++w) run_kernel(kernel, g, seed + 1000000 + w);
    std::cout << "startup," << std::chrono::duration<double>(Clock::now() - t0).count() << "\n";
    if (threads == 1) {
      for (unsigned long r = 1; r <= reps; ++r)
        std::cout << kernel << ",1," << r << "," << run_kernel(kernel, g, seed + r) << "," << rss_mb() << "\n";
    } else {
      bool prepared = kernel == "leading_eigen" || kernel == "pcd_local_search";
      if (!prepared && kernel != "permute_signs" && kernel != "cl1_replicate")
        throw std::runtime_error("unknown kernel " + kernel);
      std::vector<Csr> inputs;
      std::vector<std::vector<int>> starts;
      std::vector<Rng> rngs;
      if (prepared) {
        for (unsigned long r = 1; r <= reps; ++r) {
          Rng rng(seed + r);
          inputs.push_back(permuted_csr(g, rng));
          if (kernel == "pcd_local_search") starts.push_back(random_start(g.n, rng));
          rngs.push_back(rng);
        }
      }
      auto t = Clock::now();
#pragma omp parallel for num_threads(threads) schedule(dynamic)
      for (long r = 1; r <= long(reps); ++r) {
        long k = r - 1;
        if (kernel == "leading_eigen") leading_eigen(inputs[k]);
        else if (kernel == "pcd_local_search") {
          double beta = 1.0 / g.n;
          auto x = pcd_search(inputs[k], starts[k], nullptr, &rngs[k], 1.0, beta, 50);
          objective(inputs[k], x, 1.0, beta);
        }
        else run_kernel(kernel, g, seed + r);
      }
      double wall = std::chrono::duration<double>(Clock::now() - t).count();
      std::cout << kernel << "," << threads << ",-1," << wall / reps << "," << rss_mb() << "\n";
    }
  } else if (sub == "eig") {
    auto [value, vec] = leading_eigen(build_csr(g.n, g.u, g.v, g.sign));
    std::cout << nlohmann::json{{"value", value}, {"vector", vec}}.dump() << "\n";
  } else if (sub == "pcd-replay") {
    std::ifstream in(opt.at("fixture"));
    auto fx = nlohmann::json::parse(in);
    auto x0 = fx["pcd"]["x0"].get<std::vector<int>>();
    auto orders = fx["pcd"]["orders"].get<std::vector<std::vector<long>>>();
    Csr a = build_csr(g.n, g.u, g.v, g.sign);
    auto x = pcd_search(a, x0, &orders, nullptr, 1.0, 1.0 / a.n, 50);
    std::cout << nlohmann::json{{"x", x}, {"objective", objective(a, x, 1.0, 1.0 / a.n)}}.dump() << "\n";
  } else if (sub == "cl1-stats") {
    unsigned long reps = num("reps"), seed = num("seed");
    int threads = num("threads");
    std::vector<double> vals(reps);
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (long r = 1; r <= long(reps); ++r) vals[r - 1] = cl1_replicate(g, seed + r);
    double mean = 0, ss = 0;
    for (double v : vals) mean += v;
    mean /= reps;
    for (double v : vals) ss += (v - mean) * (v - mean);
    std::cout << nlohmann::json{{"mean", mean}, {"sd", std::sqrt(ss / (reps - 1))}, {"reps", reps}}.dump() << "\n";
  } else {
    throw std::runtime_error("unknown subcommand " + sub);
  }
  return 0;
}
