// Fredkin-Koehler boundary operator by FMM, on fmmgen-generated operators.
//
// Sources are boundary triangles carrying dipole quadrature points, targets
// are boundary nodes. A triangle is never split between cells, so every
// (node, triangle) pair is handled either entirely by the expansions or
// entirely by a precomputed sparse matrix of exact Lindholm integrals, and no
// near-field subtraction is needed.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>
#include "operators.h"
static_assert(FMMGEN_OUTPUTSIZE == 1, "generate with potential=True, field=False");

extern "C" void boundary_element(double *xp, double *x1, double *x2, double *x3,
                                 double *res, double *T);

using std::vector;
typedef std::array<double, 3> V3;
static inline V3 sub(const double *a, const double *b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
static inline double dot(const V3 &a, const V3 &b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static inline V3 cross(const V3 &a, const V3 &b) {
  return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
static inline double norm(const V3 &a) { return std::sqrt(dot(a, a)); }

// ---------------------------------------------------------------- tree
struct Cell {
  double c[3], r;
  int begin, end, level;
  int child[8], nchild;
};

struct Tree {
  int n, nv, ncrit;
  vector<Cell> cells;
  vector<int> perm;               // tree position -> element
  vector<vector<int>> levels;
  const double *verts;            // n * nv * 3
  vector<double> cen;

  void build(int n_, int nv_, const double *v, int ncrit_) {
    n = n_; nv = nv_; verts = v; ncrit = ncrit_;
    cen.assign(3*(size_t)n, 0.0);
    for (int e = 0; e < n; e++)
      for (int k = 0; k < nv; k++)
        for (int d = 0; d < 3; d++) cen[3*e+d] += v[3*(e*nv+k)+d] / nv;
    perm.resize(n);
    std::iota(perm.begin(), perm.end(), 0);
    make(0, n, 0);
    for (size_t i = 0; i < cells.size(); i++) {
      if ((int)levels.size() <= cells[i].level) levels.resize(cells[i].level + 1);
      levels[cells[i].level].push_back((int)i);
    }
    verts = nullptr;
  }

  int make(int begin, int end, int level) {
    Cell C;
    C.begin = begin; C.end = end; C.level = level; C.nchild = 0;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = begin; i < end; i++)
      for (int k = 0; k < nv; k++)
        for (int d = 0; d < 3; d++) {
          double x = verts[3*(perm[i]*nv+k)+d];
          lo[d] = std::min(lo[d], x); hi[d] = std::max(hi[d], x);
        }
    for (int d = 0; d < 3; d++) C.c[d] = 0.5*(lo[d]+hi[d]);
    double r2 = 0;
    for (int i = begin; i < end; i++)
      for (int k = 0; k < nv; k++) {
        V3 q = sub(&verts[3*(perm[i]*nv+k)], C.c);
        r2 = std::max(r2, dot(q, q));
      }
    C.r = std::sqrt(r2);
    int id = (int)cells.size();
    cells.push_back(C);
    if (end - begin <= ncrit || level > 40) return id;
    // split only along axes that are long, so flat films give quadtrees
    double ext = std::max({hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]});
    bool use[3];
    for (int d = 0; d < 3; d++) use[d] = (hi[d]-lo[d]) > 0.5*ext;
    double mid[3] = {C.c[0], C.c[1], C.c[2]};
    auto oct = [&](int e) {
      int o = 0;
      for (int d = 0; d < 3; d++) if (use[d] && cen[3*e+d] > mid[d]) o |= 1 << d;
      return o;
    };
    std::stable_sort(perm.begin()+begin, perm.begin()+end,
                     [&](int a, int b) { return oct(a) < oct(b); });
    int s = begin;
    vector<std::pair<int,int>> parts;
    while (s < end) {
      int e = s, o = oct(perm[s]);
      while (e < end && oct(perm[e]) == o) e++;
      parts.push_back({s, e});
      s = e;
    }
    if (parts.size() == 1) return id;   // coincident centroids: stay a leaf
    for (auto &p : parts) {
      int ch = make(p.first, p.second, level+1);
      cells[id].child[cells[id].nchild++] = ch;
    }
    return id;
  }
};

struct Pair { int t, s; };

static void group(vector<Pair> &L, vector<int64_t> &off, size_t nc) {
  off.assign(nc+1, 0);
  for (auto &p : L) off[p.t+1]++;
  for (size_t i = 0; i < nc; i++) off[i+1] += off[i];
  vector<int64_t> cur(off.begin(), off.end()-1);
  vector<Pair> out(L.size());
  for (auto &p : L) out[cur[p.t]++] = p;
  L.swap(out);
}

// ---------------------------------------------------------------- far field
struct Far {
  std::shared_ptr<Tree> S, T;
  int order = 0, nqs = 0, nqt = 0;
  double theta = 0;
  vector<double> xs, xt;                 // quadrature points in tree order
  vector<Pair> m2l, near;
  vector<int64_t> m2l_off, near_off;
  vector<double> M, L;
  size_t ms = 0, ls = 0;

  bool ok(const Cell &a, const Cell &b) const {
    V3 d = sub(a.c, b.c);
    return a.r + b.r < theta * norm(d);
  }
  void walk(int a, int b) {
    const Cell &A = T->cells[a], &B = S->cells[b];
    if (ok(A, B)) { m2l.push_back({a, b}); return; }
    if (!A.nchild && !B.nchild) { near.push_back({a, b}); return; }
    if (!B.nchild || (A.nchild && A.r >= B.r)) {
      for (int i = 0; i < A.nchild; i++) walk(A.child[i], b);
    } else {
      for (int i = 0; i < B.nchild; i++) walk(a, B.child[i]);
    }
  }
  static void reorder(const Tree &t, int nq, const double *x, vector<double> &out) {
    out.resize(3*(size_t)t.n*nq);
    for (int i = 0; i < t.n; i++)
      std::memcpy(&out[3*(size_t)i*nq], &x[3*(size_t)t.perm[i]*nq], 24*nq);
  }
  void finish(int order_, double theta_) {
    order = order_; theta = theta_;
    walk(0, 0);
    group(m2l, m2l_off, T->cells.size());
    group(near, near_off, T->cells.size());
    set_order(order);
  }
  void set_order(int o) {                // the near field does not depend on it
    order = o;
    ms = FMMGEN_MULTIPOLESIZE[order]; ls = FMMGEN_LOCALSIZE[order];
    M.resize(ms*S->cells.size()); L.resize(ls*T->cells.size());
  }

  // mu: dipoles at source quadrature points, element order (n_s, nqs, 3).
  // out: -potential at the targets, in tree order.
  void apply(const double *mu, double *out) {
    const auto &sc = S->cells; const auto &tc = T->cells;
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (size_t i = 0; i < sc.size(); i++) std::memset(&M[ms*i], 0, 8*ms);
      #pragma omp for schedule(static)
      for (size_t i = 0; i < tc.size(); i++) std::memset(&L[ls*i], 0, 8*ls);
      #pragma omp for schedule(dynamic, 8)
      for (size_t i = 0; i < sc.size(); i++) {
        const Cell &C = sc[i];
        if (C.nchild) continue;
        for (int e = C.begin; e < C.end; e++) {
          const double *m = &mu[3*(size_t)S->perm[e]*nqs];
          for (int q = 0; q < nqs; q++) {
            const double *x = &xs[3*((size_t)e*nqs+q)];
            S2Mc(C.c[0]-x[0], C.c[1]-x[1], C.c[2]-x[2],
                 const_cast<double*>(m+3*q), &M[ms*i], order);
          }
        }
      }
      for (int l = (int)S->levels.size()-1; l >= 0; l--) {
        #pragma omp for schedule(dynamic, 4)
        for (size_t k = 0; k < S->levels[l].size(); k++) {
          int i = S->levels[l][k];
          const Cell &P = sc[i];
          for (int j = 0; j < P.nchild; j++) {
            const Cell &C = sc[P.child[j]];
            M2Mc(P.c[0]-C.c[0], P.c[1]-C.c[1], P.c[2]-C.c[2],
                 &M[ms*P.child[j]], &M[ms*i], order);
          }
        }
      }
      #pragma omp for schedule(dynamic, 4)
      for (size_t i = 0; i < tc.size(); i++)
        for (int64_t k = m2l_off[i]; k < m2l_off[i+1]; k++) {
          const Cell &B = sc[m2l[k].s];
          M2Lc(tc[i].c[0]-B.c[0], tc[i].c[1]-B.c[1], tc[i].c[2]-B.c[2],
               &M[ms*m2l[k].s], &L[ls*i], order);
        }
      for (size_t l = 0; l < T->levels.size(); l++) {
        #pragma omp for schedule(dynamic, 4)
        for (size_t k = 0; k < T->levels[l].size(); k++) {
          int i = T->levels[l][k];
          const Cell &P = tc[i];
          for (int j = 0; j < P.nchild; j++) {
            const Cell &C = tc[P.child[j]];
            L2Lc(C.c[0]-P.c[0], C.c[1]-P.c[1], C.c[2]-P.c[2],
                 &L[ls*i], &L[ls*P.child[j]], order);
          }
        }
      }
      #pragma omp for schedule(dynamic, 8)
      for (size_t i = 0; i < tc.size(); i++) {
        const Cell &C = tc[i];
        if (C.nchild) continue;
        for (size_t q = (size_t)C.begin*nqt; q < (size_t)C.end*nqt; q++) {
          double *F = &out[q];
          *F = 0;
          L2Pc(xt[3*q]-C.c[0], xt[3*q+1]-C.c[1], xt[3*q+2]-C.c[2], &L[ls*i], F, order);
        }
      }
    }
  }
};

// ---------------------------------------------------------------- FK variant
struct FK {
  Far f;
  int nn, nt;
  vector<int> tri;
  vector<int64_t> ptr;
  vector<int> col;
  vector<double> val, diag, mu, out, shape, warea;
};

extern "C" void *fk_new(int nn, const double *x, int nt, const int *tri,
                        const double *diag, int nq, const double *bary,
                        const double *w, int order, double theta, int ncrit) {
  FK *k = new FK;
  k->nn = nn; k->nt = nt;
  k->tri.assign(tri, tri+3*nt);
  k->diag.assign(diag, diag+nn);
  vector<double> v(9*(size_t)nt), q(3*(size_t)nt*nq);
  k->warea.resize(3*(size_t)nt*nq);
  k->shape.assign(bary, bary+3*nq);
  for (int t = 0; t < nt; t++) {
    for (int c = 0; c < 3; c++)
      for (int d = 0; d < 3; d++) v[9*t+3*c+d] = x[3*tri[3*t+c]+d];
    V3 N = cross(sub(&v[9*t+3], &v[9*t]), sub(&v[9*t+6], &v[9*t]));  // 2 * area * normal
    for (int i = 0; i < nq; i++)
      for (int d = 0; d < 3; d++) {
        q[3*(t*(size_t)nq+i)+d] = bary[3*i]*v[9*t+d] + bary[3*i+1]*v[9*t+3+d] + bary[3*i+2]*v[9*t+6+d];
        k->warea[3*(t*(size_t)nq+i)+d] = 0.5 * w[i] * N[d];
      }
  }
  Far &f = k->f;
  f.S = std::make_shared<Tree>(); f.T = std::make_shared<Tree>();
  f.S->build(nt, 3, v.data(), ncrit);
  f.T->build(nn, 1, x, ncrit);
  f.nqs = nq; f.nqt = 1;
  Far::reorder(*f.S, nq, q.data(), f.xs);
  Far::reorder(*f.T, 1, x, f.xt);
  f.finish(order, theta);

  // exact near field, one CSR row per node
  vector<vector<std::pair<int,double>>> rows(nn);
  #pragma omp parallel
  {
    vector<double> acc(nn, 0.0);
    vector<char> hit(nn, 0);
    vector<int> cols;
    double T0[3] = {0, 0, 0}, be[3];
    #pragma omp for schedule(dynamic, 4)
    for (size_t c = 0; c < f.T->cells.size(); c++) {
      const Cell &C = f.T->cells[c];
      for (int i = C.begin; i < C.end && f.near_off[c] < f.near_off[c+1]; i++) {
        int node = f.T->perm[i];
        cols.clear();
        for (int64_t p = f.near_off[c]; p < f.near_off[c+1]; p++) {
          const Cell &B = f.S->cells[f.near[p].s];
          for (int j = B.begin; j < B.end; j++) {
            int t = f.S->perm[j];
            boundary_element(const_cast<double*>(&x[3*node]), &v[9*t], &v[9*t+3], &v[9*t+6], be, T0);
            for (int a = 0; a < 3; a++) {
              int m = tri[3*t+a];
              if (!hit[m]) { hit[m] = 1; cols.push_back(m); }
              acc[m] += be[a];
            }
          }
        }
        std::sort(cols.begin(), cols.end());
        for (int m : cols) { rows[node].push_back({m, acc[m]}); acc[m] = 0; hit[m] = 0; }
      }
    }
  }
  k->ptr.assign(nn+1, 0);
  for (int i = 0; i < nn; i++) k->ptr[i+1] = k->ptr[i] + rows[i].size();
  k->col.resize(k->ptr[nn]); k->val.resize(k->ptr[nn]);
  for (int i = 0; i < nn; i++)
    for (size_t j = 0; j < rows[i].size(); j++) {
      k->col[k->ptr[i]+j] = rows[i][j].first; k->val[k->ptr[i]+j] = rows[i][j].second;
    }
  k->mu.resize(3*(size_t)nt*nq); k->out.resize(nn);
  return k;
}

extern "C" void fk_apply(void *h, const double *u, double *phi) {
  FK *k = (FK*)h;
  const int nq = k->f.nqs;
  #pragma omp parallel for schedule(static)
  for (int t = 0; t < k->nt; t++)
    for (int i = 0; i < nq; i++) {
      double s = 0;
      for (int a = 0; a < 3; a++) s += k->shape[3*i+a] * u[k->tri[3*t+a]];
      for (int d = 0; d < 3; d++) {
        size_t p = 3*(t*(size_t)nq+i)+d;
        k->mu[p] = s * k->warea[p];
      }
    }
  k->f.apply(k->mu.data(), k->out.data());
  // fmmgen's P2P is -mu.R/R^3 with R = target - source, which is exactly the
  // sign of the Lindholm double layer for outward normals.
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < k->nn; i++) {
    int node = k->f.T->perm[i];
    double s = k->diag[node]*u[node] - k->out[i] / (4*M_PI);
    for (int64_t j = k->ptr[node]; j < k->ptr[node+1]; j++) s += k->val[j]*u[k->col[j]];
    phi[node] = s;
  }
}
// Exact (all-Lindholm) values at a few nodes: the reference for tuning.
extern "C" void fk_exact(int ns, const int *nodes, const double *x, int nt, const int *tri,
                         const double *diag, const double *u, double *phi) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < ns; i++) {
    double be[3], T0[3] = {0, 0, 0}, s = diag[nodes[i]]*u[nodes[i]];
    double *X = const_cast<double*>(x);
    for (int t = 0; t < nt; t++) {
      boundary_element(X+3*nodes[i], X+3*tri[3*t], X+3*tri[3*t+1], X+3*tri[3*t+2], be, T0);
      for (int a = 0; a < 3; a++) s += be[a]*u[tri[3*t+a]];
    }
    phi[i] = s;
  }
}
extern "C" void fk_stats(void *h, int64_t *o) {
  FK *k = (FK*)h;
  o[0] = k->col.size(); o[1] = k->f.m2l.size(); o[2] = k->f.near.size();
  o[3] = k->col.size()*12 + k->ptr.size()*8 + 8*(k->f.M.size()+k->f.L.size());
}
extern "C" void fk_set_order(void *h, int o) { ((FK*)h)->f.set_order(o); }
extern "C" void fk_free(void *h) { delete (FK*)h; }

// ---------------------------------------------------------------- raw checks
extern "C" int max_order() { return FMMGEN_MAXORDER - 1; }
extern "C" void p2p(const double *R, const double *mu, double *F) {
  *F = 0;
  P2P(R[0], R[1], R[2], const_cast<double*>(mu), F);
}

// Threaded dense matvec: a fair baseline for the existing dense BEM.
extern "C" void dense_apply(int n, const double *B, const double *u, double *y) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    double s = 0; const double *b = B + (size_t)i*n;
    #pragma omp simd reduction(+:s)
    for (int j = 0; j < n; j++) s += b[j]*u[j];
    y[i] = s;
  }
}
