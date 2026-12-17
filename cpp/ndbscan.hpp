// ndbscan: exact DBSCAN for points in any number of dimensions.
//
// The algorithm is the grid method of Wang, Gu and Shun, "Theoretically Efficient
// and Practical Parallel DBSCAN" (SIGMOD 2020), whose implementation this package
// started from. Space is cut into cells of side just under eps / sqrt(d), so any two
// points in one cell are neighbors:
//
//   1. Points are grouped by cell with a parallel radix sort of integer cell keys.
//   2. A cell holding at least min_samples points is all core points. In the other
//      cells each point counts its neighbors in the cells that can hold any.
//   3. Cells with core points are joined with a lock-free union-find whenever some
//      pair of their core points is within eps.
//   4. Each other point takes the cluster of its nearest core point within eps.
//
// Neighbor cells come from a precomputed stencil in 1 to 4 dimensions (one hash
// lookup per row of cells) and from a k-d tree over the cells above that, where a
// stencil grows too large. Results do not depend on the thread count: clusters are
// numbered in order of their lowest-index core point, as scikit-learn numbers them,
// and a border point within eps of several clusters takes the nearest core point
// (ties to the lower label).

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "threadpool.hpp"

namespace ndbscan {

using index_t = std::uint32_t;  // point and cell indices

// --------------------------------------------------------------------------- threads

// Chunked parallel loops over [0, n). The chunking depends only on n, the grain and
// the thread count, so results kept per chunk can be combined in chunk order.
class Workers {
 public:
  struct Split {
    size_t count, size, n;
  };

  Workers(ForkJoinPool* pool, size_t threads) : pool_(pool), threads_(pool ? threads : 1) {}

  size_t threads() const { return threads_; }

  Split split(size_t n, size_t grain) const {
    if (n == 0) return {0, 1, 0};
    size_t count = threads_ <= 1 ? 1 : std::min(threads_ * 8, std::max<size_t>(1, n / grain));
    const size_t size = (n + count - 1) / count;
    count = (n + size - 1) / size;
    return {count, size, n};
  }

  // f(chunk, begin, end)
  template <class F>
  void for_chunks(const Split& s, F&& f) const {
    if (s.count == 0) return;
    if (s.count == 1 || threads_ <= 1) {
      for (size_t c = 0; c < s.count; ++c) f(c, c * s.size, std::min(s.n, (c + 1) * s.size));
      return;
    }
    std::atomic<size_t> next{0};
    pool_->parallel([&] {
      for (size_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < s.count;)
        f(c, c * s.size, std::min(s.n, (c + 1) * s.size));
    });
  }

  template <class F>
  void for_chunks(size_t n, size_t grain, F&& f) const {
    for_chunks(split(n, grain), std::forward<F>(f));
  }

  template <class F>
  void for_each(size_t n, size_t grain, F&& f) const {
    for_chunks(n, grain, [&](size_t, size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) f(i);
    });
  }

 private:
  ForkJoinPool* pool_;
  size_t threads_;
};

// Stable parallel LSD radix sort of (key, value) pairs on the low `bits` bits of key.
inline void radix_sort(const Workers& w, std::vector<std::uint64_t>& key, std::vector<index_t>& val,
                       int bits) {
  const size_t n = key.size();
  if (n < (size_t(1) << 14)) {
    std::vector<index_t> order(n);
    std::iota(order.begin(), order.end(), index_t(0));
    std::stable_sort(order.begin(), order.end(), [&](index_t a, index_t b) { return key[a] < key[b]; });
    std::vector<std::uint64_t> k2(n);
    std::vector<index_t> v2(n);
    for (size_t i = 0; i < n; ++i) {
      k2[i] = key[order[i]];
      v2[i] = val[order[i]];
    }
    key.swap(k2);
    val.swap(v2);
    return;
  }
  constexpr int R = 11;
  constexpr size_t B = size_t(1) << R;
  std::vector<std::uint64_t> k2(n);
  std::vector<index_t> v2(n);
  const auto s = w.split(n, size_t(1) << 15);
  std::vector<size_t> hist(s.count * B);
  for (int shift = 0; shift < bits; shift += R) {
    std::fill(hist.begin(), hist.end(), size_t(0));
    w.for_chunks(s, [&](size_t c, size_t b, size_t e) {
      size_t* h = &hist[c * B];
      for (size_t i = b; i < e; ++i) ++h[(key[i] >> shift) & (B - 1)];
    });
    size_t sum = 0;
    for (size_t d = 0; d < B; ++d)
      for (size_t c = 0; c < s.count; ++c) {
        const size_t t = hist[c * B + d];
        hist[c * B + d] = sum;
        sum += t;
      }
    w.for_chunks(s, [&](size_t c, size_t b, size_t e) {
      size_t* h = &hist[c * B];
      for (size_t i = b; i < e; ++i) {
        const size_t o = h[(key[i] >> shift) & (B - 1)]++;
        k2[o] = key[i];
        v2[o] = val[i];
      }
    });
    key.swap(k2);
    val.swap(v2);
  }
}

// Lock-free union-find whose root is always the smallest member, so the final
// partition and its roots do not depend on the order of the unions.
class UnionFind {
 public:
  explicit UnionFind(size_t n) : parent_(n) {
    for (size_t i = 0; i < n; ++i) parent_[i].store(index_t(i), std::memory_order_relaxed);
  }

  index_t find(index_t x) {
    for (;;) {
      index_t p = parent_[x].load(std::memory_order_relaxed);
      if (p == x) return x;
      const index_t g = parent_[p].load(std::memory_order_relaxed);
      if (g != p) parent_[x].compare_exchange_weak(p, g, std::memory_order_relaxed);
      x = g;
    }
  }

  void unite(index_t a, index_t b) {
    for (;;) {
      a = find(a);
      b = find(b);
      if (a == b) return;
      if (a < b) std::swap(a, b);
      index_t expected = a;
      if (parent_[a].compare_exchange_strong(expected, b, std::memory_order_acq_rel)) return;
    }
  }

 private:
  std::vector<std::atomic<index_t>> parent_;
};

// --------------------------------------------------------------------------- engine

// D > 0 fixes the dimension at compile time; D == 0 reads it at run time.
template <int D, class T>
class Engine {
 public:
  Engine(const T* X, size_t n, int d, double eps, size_t min_samples, const Workers& w)
      : X_(X), n_(n), d_(D > 0 ? D : d), eps2_(eps * eps), min_samples_(min_samples), w_(w) {
    if (!(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("eps must be positive and finite");
    if (min_samples < 1) throw std::invalid_argument("min_samples must be at least 1");
    if (n >= size_t(std::numeric_limits<index_t>::max()))
      throw std::invalid_argument("too many points (at most 2**32 - 2)");
    eps_ = eps;
  }

  void run(std::int32_t* labels, bool* core_out) {
    if (n_ == 0) return;
    // NDBSCAN_TIMING=1 prints the time of each phase to stderr.
    static const bool timing = std::getenv("NDBSCAN_TIMING") != nullptr;
    auto t = std::chrono::steady_clock::now();
    auto phase = [&](const char* name) {
      if (!timing) return;
      const auto now = std::chrono::steady_clock::now();
      std::fprintf(stderr, "  %-12s %8.2f ms\n", name, std::chrono::duration<double, std::milli>(now - t).count());
      t = now;
    };
    bounds();
    phase("bounds");
    sort_into_cells();
    phase("cells");
    build_neighbor_index();
    phase("index");
    mark_core();
    phase("core");
    group_core_first();
    phase("group");
    connect();
    phase("connect");
    number_clusters();
    phase("number");
    assign_border_and_write(labels, core_out);
    phase("border");
    if (timing)
      std::fprintf(stderr, "  %zu points, %zu cells, %s\n", n_, ncell_, use_stencil() ? "stencil" : "tree");
  }

 private:
  // ---- small geometry helpers
  int dim() const { return D > 0 ? D : d_; }
  const T* pt(size_t row) const { return &P_[row * dim()]; }
  const T* lo(index_t c) const { return &lo_[size_t(c) * dim()]; }
  const T* hi(index_t c) const { return &hi_[size_t(c) * dim()]; }
  const std::int64_t* cc(index_t c) const { return &cc_[size_t(c) * dim()]; }
  index_t size(index_t c) const { return start_[c + 1] - start_[c]; }

  double dist2(const T* a, const T* b) const {
    double s = 0;
    for (int k = 0; k < dim(); ++k) {
      const double t = double(a[k]) - double(b[k]);
      s += t * t;
    }
    return s;
  }
  double min_dist2(const T* p, const T* l, const T* h) const {
    double s = 0;
    for (int k = 0; k < dim(); ++k) {
      const double x = p[k];
      const double t = x < l[k] ? double(l[k]) - x : (x > h[k] ? x - double(h[k]) : 0.0);
      s += t * t;
    }
    return s;
  }
  double max_dist2(const T* p, const T* l, const T* h) const {
    double s = 0;
    for (int k = 0; k < dim(); ++k) {
      const double t = std::max(std::abs(double(p[k]) - l[k]), std::abs(double(h[k]) - p[k]));
      s += t * t;
    }
    return s;
  }
  double box_dist2(const T* l1, const T* h1, const T* l2, const T* h2) const {
    double s = 0;
    for (int k = 0; k < dim(); ++k) {
      const double t = std::max({0.0, double(l1[k]) - h2[k], double(l2[k]) - h1[k]});
      s += t * t;
    }
    return s;
  }
  void box_of(const T* rows, size_t count, T* l, T* h) const {
    const int dd = dim();
    for (int k = 0; k < dd; ++k) l[k] = h[k] = rows[k];
    for (size_t i = 1; i < count; ++i)
      for (int k = 0; k < dd; ++k) {
        const T x = rows[i * dd + k];
        l[k] = std::min(l[k], x);
        h[k] = std::max(h[k], x);
      }
  }

  // ---- 1. bounds and cell size
  void bounds() {
    const int dd = dim();
    const auto s = w_.split(n_, 1 << 15);
    std::vector<double> mn(s.count * dd, std::numeric_limits<double>::infinity());
    std::vector<double> mx(s.count * dd, -std::numeric_limits<double>::infinity());
    std::atomic<bool> finite{true};
    w_.for_chunks(s, [&](size_t c, size_t b, size_t e) {
      double* l = &mn[c * dd];
      double* h = &mx[c * dd];
      bool ok = true;
      for (size_t i = b; i < e; ++i)
        for (int k = 0; k < dd; ++k) {
          const double x = X_[i * dd + k];
          ok &= std::isfinite(x);
          l[k] = std::min(l[k], x);
          h[k] = std::max(h[k], x);
        }
      if (!ok) finite.store(false, std::memory_order_relaxed);
    });
    if (!finite.load()) throw std::invalid_argument("input contains NaN or infinity");
    min_.assign(dd, std::numeric_limits<double>::infinity());
    std::vector<double> max(dd, -std::numeric_limits<double>::infinity());
    double mag = 0;
    for (size_t c = 0; c < s.count; ++c)
      for (int k = 0; k < dd; ++k) {
        min_[k] = std::min(min_[k], mn[c * dd + k]);
        max[k] = std::max(max[k], mx[c * dd + k]);
      }
    for (int k = 0; k < dd; ++k) mag = std::max({mag, std::abs(min_[k]), std::abs(max[k])});

    // Cells are a hair smaller than eps / sqrt(d) so that floating-point rounding can
    // never put two points farther apart than eps into one cell. The margin covers the
    // rounding of coordinates of magnitude `mag` measured in units of eps.
    tol_ = 1e-9 + 64 * std::numeric_limits<double>::epsilon() * (1 + mag / eps_);
    if (tol_ > 0.01) throw std::invalid_argument("eps is too small for the coordinate magnitudes");
    side_ = eps_ / std::sqrt(double(dd)) * (1 - tol_);
    inv_side_ = 1 / side_;
    // Cells whose separation measure sum(max(|offset| - 1, 0)^2) is at most this hold
    // possible neighbors (see neighbor_measure).
    reach_ = std::int64_t(std::floor(double(dd) / ((1 - tol_) * (1 - tol_)) * (1 + 1e-12)));
    eps_in2_ = eps2_ * (1 - tol_) * (1 - tol_);
    eps_out2_ = eps2_ * (1 + tol_) * (1 + tol_);

    ext_.resize(dd);
    for (int k = 0; k < dd; ++k) {
      const double cells = std::floor((max[k] - min_[k]) * inv_side_) + 1;
      if (cells > 9e18) throw std::invalid_argument("eps is too small for the extent of the data");
      ext_[k] = std::int64_t(cells);
    }
    // Pack cell coordinates into one 64-bit key when the grid fits.
    packed_ = true;
    std::uint64_t total = 1;
    const std::uint64_t limit = std::uint64_t(1) << 62;
    for (int k = 0; k < dd && packed_; ++k) {
      if (std::uint64_t(ext_[k]) > limit / total) packed_ = false;
      else total *= std::uint64_t(ext_[k]);
    }
    stride_.assign(dd, 1);
    for (int k = dd - 2; k >= 0; --k) stride_[k] = packed_ ? stride_[k + 1] * ext_[k + 1] : 0;
    key_bits_ = 64;
    if (packed_) {
      key_bits_ = 1;
      while (key_bits_ < 64 && (total - 1) >> key_bits_) ++key_bits_;
    }
  }

  std::int64_t cell_coord(const T* p, int k) const {
    const std::int64_t c = std::int64_t((double(p[k]) - min_[k]) * inv_side_);
    return std::min(std::max<std::int64_t>(c, 0), ext_[k] - 1);
  }

  std::uint64_t cell_key(const T* p) const {
    const int dd = dim();
    if (packed_) {
      std::uint64_t key = 0;
      for (int k = 0; k < dd; ++k) key += std::uint64_t(cell_coord(p, k)) * std::uint64_t(stride_[k]);
      return key;
    }
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < dd; ++k) {
      h ^= std::uint64_t(cell_coord(p, k)) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      h *= 0xBF58476D1CE4E5B9ull;
      h ^= h >> 31;
    }
    return h;
  }

  // ---- 2. sort points by cell, copy them in that order, find the cells
  void sort_into_cells() {
    const int dd = dim();
    std::vector<std::uint64_t> key(n_);
    orig_.resize(n_);
    w_.for_each(n_, 1 << 14, [&](size_t i) {
      key[i] = cell_key(&X_[i * dd]);
      orig_[i] = index_t(i);
    });
    radix_sort(w_, key, orig_, key_bits_);

    if (!packed_) {
      // Hashed keys: a run of equal hashes may mix cells. Order such runs by coordinates.
      for (size_t b = 0; b < n_;) {
        size_t e = b + 1;
        while (e < n_ && key[e] == key[b]) ++e;
        if (e - b > 1) {
          bool mixed = false;
          for (size_t i = b + 1; i < e && !mixed; ++i)
            for (int k = 0; k < dd && !mixed; ++k)
              mixed = cell_coord(&X_[size_t(orig_[i]) * dd], k) != cell_coord(&X_[size_t(orig_[b]) * dd], k);
          if (mixed)
            std::stable_sort(orig_.begin() + b, orig_.begin() + e, [&](index_t x, index_t y) {
              for (int k = 0; k < dd; ++k) {
                const auto cx = cell_coord(&X_[size_t(x) * dd], k);
                const auto cy = cell_coord(&X_[size_t(y) * dd], k);
                if (cx != cy) return cx < cy;
              }
              return false;
            });
        }
        b = e;
      }
    }

    P_.resize(n_ * dd);
    w_.for_each(n_, 1 << 14, [&](size_t i) {
      std::memcpy(&P_[i * dd], &X_[size_t(orig_[i]) * dd], sizeof(T) * dd);
    });

    // Cell boundaries: where the key (or, for hashed keys, the coordinates) change.
    auto starts_cell = [&](size_t i) {
      if (i == 0) return true;
      if (key[i] != key[i - 1]) return true;
      if (packed_) return false;
      for (int k = 0; k < dd; ++k)
        if (cell_coord(pt(i), k) != cell_coord(pt(i - 1), k)) return true;
      return false;
    };
    const auto s = w_.split(n_, 1 << 15);
    std::vector<size_t> count(s.count + 1, 0);
    w_.for_chunks(s, [&](size_t c, size_t b, size_t e) {
      size_t t = 0;
      for (size_t i = b; i < e; ++i) t += starts_cell(i);
      count[c + 1] = t;
    });
    for (size_t c = 0; c < s.count; ++c) count[c + 1] += count[c];
    ncell_ = count[s.count];
    start_.resize(ncell_ + 1);
    start_[ncell_] = index_t(n_);
    w_.for_chunks(s, [&](size_t c, size_t b, size_t e) {
      size_t j = count[c];
      for (size_t i = b; i < e; ++i)
        if (starts_cell(i)) start_[j++] = index_t(i);
    });

    cc_.resize(ncell_ * dd);
    lo_.resize(ncell_ * dd);
    hi_.resize(ncell_ * dd);
    w_.for_each(ncell_, 1 << 10, [&](size_t c) {
      const T* first = pt(start_[c]);
      for (int k = 0; k < dd; ++k) cc_[c * dd + k] = cell_coord(first, k);
      box_of(first, size(index_t(c)), &lo_[c * dd], &hi_[c * dd]);
    });
  }

  // ---- 3. neighbor cells
  //
  // Two cells whose coordinates differ by `offset` can hold points within eps of each
  // other only if sum(max(|offset_k| - 1, 0)^2) <= reach_.
  std::int64_t neighbor_measure(const std::int64_t* a, const std::int64_t* b) const {
    std::int64_t s = 0;
    for (int k = 0; k < dim(); ++k) {
      const std::int64_t g = std::max<std::int64_t>(std::abs(a[k] - b[k]) - 1, 0);
      s += g * g;
    }
    return s;
  }

  bool use_stencil() const { return packed_ && D >= 1 && D <= 4; }

  void build_neighbor_index() {
    if (use_stencil())
      build_rows();
    else
      build_tree();
  }

  // Stencil mode. Cells are sorted by packed key, so a row (all coordinates but the
  // last) is a contiguous run of cells sorted by the last coordinate.
  struct RowOffset {
    std::int64_t delta[4];  // offsets of the leading coordinates
    std::int64_t key_delta;  // change in row key
    std::int64_t reach;      // largest |last offset| for this row
    bool before;             // lexicographically before the center row
  };

  void build_rows() {
    const int dd = dim();
    const int lead = dd - 1;
    // Rows
    auto row_key = [&](index_t c) {
      std::int64_t r = 0;
      for (int k = 0; k < lead; ++k) r += cc(c)[k] * (stride_[k] / ext_[dd - 1]);
      return std::uint64_t(r);
    };
    row_of_.resize(ncell_);
    for (size_t c = 0; c < ncell_;) {
      size_t e = c + 1;
      const std::uint64_t r = row_key(index_t(c));
      while (e < ncell_ && row_key(index_t(e)) == r) ++e;
      for (size_t j = c; j < e; ++j) row_of_[j] = index_t(row_start_.size());
      row_start_.push_back(index_t(c));
      row_keys_.push_back(r);
      c = e;
    }
    row_start_.push_back(index_t(ncell_));
    // Hash table row key -> row
    size_t cap = 16;
    while (cap < 2 * row_keys_.size()) cap <<= 1;
    hash_mask_ = cap - 1;
    hash_key_.assign(cap, 0);
    hash_row_.assign(cap, 0);
    for (size_t r = 0; r < row_keys_.size(); ++r) {
      size_t h = hash64(row_keys_[r]) & hash_mask_;
      while (hash_key_[h]) h = (h + 1) & hash_mask_;
      hash_key_[h] = row_keys_[r] + 1;
      hash_row_[h] = index_t(r);
    }
    // Stencil rows
    std::int64_t span = 1;
    while ((span) * (span) <= reach_) ++span;  // |offset| - 1 <= sqrt(reach)
    std::vector<std::int64_t> delta(lead, -span);
    rows_.clear();
    for (;;) {
      std::int64_t used = 0;
      for (int k = 0; k < lead; ++k) {
        const std::int64_t g = std::max<std::int64_t>(std::abs(delta[k]) - 1, 0);
        used += g * g;
      }
      if (used <= reach_) {
        RowOffset r{};
        std::int64_t last = 0;
        while ((last) * (last) <= reach_ - used) ++last;  // max |offset_last| - 1 = last - 1
        r.reach = last;
        r.key_delta = 0;
        bool before = false, decided = false;
        for (int k = 0; k < lead; ++k) {
          r.delta[k] = delta[k];
          r.key_delta += delta[k] * (stride_[k] / ext_[dd - 1]);
          if (!decided && delta[k] != 0) {
            before = delta[k] < 0;
            decided = true;
          }
        }
        r.before = before;
        rows_.push_back(r);
      }
      int k = 0;
      while (k < lead && delta[k] == span) delta[k++] = -span;
      if (k == lead) break;
      ++delta[k];
    }
  }

  static std::uint64_t hash64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return x;
  }

  std::int64_t find_row(std::uint64_t key) const {
    size_t h = hash64(key) & hash_mask_;
    while (hash_key_[h]) {
      if (hash_key_[h] == key + 1) return hash_row_[h];
      h = (h + 1) & hash_mask_;
    }
    return -1;
  }

  // Calls f(j) for each cell j that can hold neighbors of points in cell c, c itself
  // included. With `before`, only cells j < c.
  template <class F>
  void for_each_neighbor(index_t c, bool before, F&& f) const {
    if (use_stencil())
      stencil_neighbors(c, before, f);
    else
      tree_neighbors(c, before, f);
  }

  template <class F>
  void stencil_neighbors(index_t c, bool before, F& f) const {
    const int dd = dim();
    const int lead = dd - 1;
    const std::int64_t* x = cc(c);
    const std::int64_t center = row_keys_[row_of_[c]];
    const std::int64_t xl = x[dd - 1];
    for (const RowOffset& r : rows_) {
      const bool same = r.key_delta == 0 && std::all_of(r.delta, r.delta + lead, [](std::int64_t v) { return v == 0; });
      if (before && !same && !r.before) continue;
      bool inside = true;
      for (int k = 0; k < lead; ++k) {
        const std::int64_t v = x[k] + r.delta[k];
        inside &= v >= 0 && v < ext_[k];
      }
      if (!inside) continue;
      const std::int64_t row = same ? std::int64_t(row_of_[c]) : find_row(std::uint64_t(center + r.key_delta));
      if (row < 0) continue;
      const std::int64_t lo_last = xl - r.reach, hi_last = before && same ? xl - 1 : xl + r.reach;
      index_t b = row_start_[row], e = row_start_[row + 1];
      for (index_t hi = e; hi - b > 8;) {  // first cell with last coordinate >= lo_last
        const index_t mid = b + (hi - b) / 2;
        if (cc(mid)[dd - 1] < lo_last) b = mid + 1;
        else hi = mid;
      }
      for (index_t j = b; j < e; ++j) {
        const std::int64_t l = cc(j)[dd - 1];
        if (l < lo_last) continue;
        if (l > hi_last) break;
        f(j);
      }
    }
  }

  // Tree mode: a k-d tree over the integer coordinates of the cells.
  struct Node {
    index_t begin, end;
    std::int32_t left, right;  // -1 for leaves
  };
  static constexpr index_t kLeaf = 12;

  void build_tree() {
    const int dd = dim();
    tree_cells_.resize(ncell_);
    std::iota(tree_cells_.begin(), tree_cells_.end(), index_t(0));
    const size_t max_nodes = 2 * (ncell_ / (kLeaf / 2) + 1) + 1;
    nodes_.resize(max_nodes);
    node_lo_.resize(max_nodes * dd);
    node_hi_.resize(max_nodes * dd);
    next_node_.store(0);
    // Build the top of the tree serially, then the subtrees in parallel.
    std::vector<std::pair<std::int32_t, std::int32_t>> pending;  // (node, depth)
    const size_t serial_size = std::max<size_t>(ncell_ / (w_.threads() * 8), 4 * kLeaf);
    const std::int32_t root = new_node(0, index_t(ncell_));
    std::vector<std::int32_t> stack{root};
    while (!stack.empty()) {
      const std::int32_t v = stack.back();
      stack.pop_back();
      if (nodes_[v].end - nodes_[v].begin > serial_size) {
        split_node(v);
        if (nodes_[v].left >= 0) {
          stack.push_back(nodes_[v].left);
          stack.push_back(nodes_[v].right);
        }
      } else {
        pending.emplace_back(v, 0);
      }
    }
    w_.for_each(pending.size(), 1, [&](size_t i) {
      std::vector<std::int32_t> st{pending[i].first};
      while (!st.empty()) {
        const std::int32_t v = st.back();
        st.pop_back();
        split_node(v);
        if (nodes_[v].left >= 0) {
          st.push_back(nodes_[v].left);
          st.push_back(nodes_[v].right);
        }
      }
    });
    tree_root_ = root;
  }

  std::int32_t new_node(index_t b, index_t e) {
    const int dd = dim();
    const std::int32_t v = next_node_.fetch_add(1, std::memory_order_relaxed);
    nodes_[v] = {b, e, -1, -1};
    std::int64_t* l = &node_lo_[size_t(v) * dd];
    std::int64_t* h = &node_hi_[size_t(v) * dd];
    for (int k = 0; k < dd; ++k) l[k] = h[k] = cc(tree_cells_[b])[k];
    for (index_t i = b + 1; i < e; ++i)
      for (int k = 0; k < dd; ++k) {
        const std::int64_t x = cc(tree_cells_[i])[k];
        l[k] = std::min(l[k], x);
        h[k] = std::max(h[k], x);
      }
    return v;
  }

  void split_node(std::int32_t v) {
    const int dd = dim();
    const index_t b = nodes_[v].begin, e = nodes_[v].end;
    if (e - b <= kLeaf) return;
    const std::int64_t* l = &node_lo_[size_t(v) * dd];
    const std::int64_t* h = &node_hi_[size_t(v) * dd];
    int axis = 0;
    for (int k = 1; k < dd; ++k)
      if (h[k] - l[k] > h[axis] - l[axis]) axis = k;
    if (h[axis] == l[axis]) return;  // all cells equal: cannot happen, cells are distinct
    const index_t m = b + (e - b) / 2;
    std::nth_element(tree_cells_.begin() + b, tree_cells_.begin() + m, tree_cells_.begin() + e,
                     [&](index_t x, index_t y) { return cc(x)[axis] < cc(y)[axis]; });
    nodes_[v].left = new_node(b, m);
    nodes_[v].right = new_node(m, e);
  }

  template <class F>
  void tree_neighbors(index_t c, bool before, F& f) const {
    const int dd = dim();
    const std::int64_t* x = cc(c);
    std::int32_t stack[128];
    int top = 0;
    stack[top++] = tree_root_;
    while (top) {
      const std::int32_t v = stack[--top];
      const std::int64_t* l = &node_lo_[size_t(v) * dd];
      const std::int64_t* h = &node_hi_[size_t(v) * dd];
      std::int64_t s = 0;
      for (int k = 0; k < dd && s <= reach_; ++k) {
        const std::int64_t gap = x[k] < l[k] ? l[k] - x[k] : (x[k] > h[k] ? x[k] - h[k] : 0);
        const std::int64_t g = std::max<std::int64_t>(gap - 1, 0);
        s += g * g;
      }
      if (s > reach_) continue;
      const Node& node = nodes_[v];
      if (node.left < 0) {
        for (index_t i = node.begin; i < node.end; ++i) {
          const index_t j = tree_cells_[i];
          if (before && j >= c) continue;
          if (neighbor_measure(x, cc(j)) <= reach_) f(j);
        }
      } else {
        stack[top++] = node.right;
        stack[top++] = node.left;
      }
    }
  }

  // ---- 4. core points
  void mark_core() {
    core_.assign(n_, 0);
    w_.for_chunks(ncell_, 16, [&](size_t, size_t cb, size_t ce) {
      std::vector<index_t> nbrs;
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci);
        const index_t nc = size(c);
        if (nc >= min_samples_) {
          std::fill(&core_[start_[c]], &core_[start_[c]] + nc, std::uint8_t(1));
          continue;
        }
        nbrs.clear();
        nbrs.push_back(c);
        for_each_neighbor(c, false, [&](index_t j) {
          if (j != c) nbrs.push_back(j);
        });
        for (index_t i = start_[c]; i < start_[c + 1]; ++i) {
          const T* p = pt(i);
          size_t count = nc;  // the point's own cell: all within eps
          for (size_t t = 1; t < nbrs.size() && count < min_samples_; ++t) {
            const index_t j = nbrs[t];
            if (min_dist2(p, lo(j), hi(j)) > eps_out2_) continue;
            if (max_dist2(p, lo(j), hi(j)) <= eps_in2_) {
              count += size(j);
              continue;
            }
            for (index_t q = start_[j]; q < start_[j + 1] && count < min_samples_; ++q)
              count += dist2(p, pt(q)) <= eps2_;
          }
          core_[i] = count >= min_samples_;
        }
      }
    });
  }

  // Reorder each cell so its core points come first, and shrink the cell boxes to them.
  void group_core_first() {
    const int dd = dim();
    ncore_.resize(ncell_);
    w_.for_chunks(ncell_, 64, [&](size_t, size_t cb, size_t ce) {
      std::vector<T> rows;
      std::vector<index_t> ids;
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci), b = start_[c], e = start_[c + 1];
        index_t k = 0;
        for (index_t i = b; i < e; ++i) k += core_[i];
        ncore_[c] = k;
        if (k == 0 || k == e - b) continue;
        rows.assign(&P_[size_t(b) * dd], &P_[size_t(e) * dd]);
        ids.assign(&orig_[b], &orig_[e]);
        index_t front = b, back = b + k;
        for (index_t i = b; i < e; ++i) {
          const index_t to = core_[i] ? front++ : back++;
          std::memcpy(&P_[size_t(to) * dd], &rows[size_t(i - b) * dd], sizeof(T) * dd);
          orig_[to] = ids[i - b];
        }
        std::fill(&core_[b], &core_[b] + k, std::uint8_t(1));
        std::fill(&core_[b] + k, &core_[e], std::uint8_t(0));
        box_of(pt(b), k, &lo_[size_t(c) * dd], &hi_[size_t(c) * dd]);
      }
    });
  }

  // ---- 5. join cells whose core points are within eps
  void connect() {
    uf_ = std::make_unique<UnionFind>(ncell_);
    w_.for_chunks(ncell_, 16, [&](size_t, size_t cb, size_t ce) {
      std::vector<index_t> a, b;
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci);
        if (!ncore_[c]) continue;
        for_each_neighbor(c, true, [&](index_t j) {
          if (!ncore_[j]) return;
          if (box_dist2(lo(c), hi(c), lo(j), hi(j)) > eps_out2_) return;
          if (uf_->find(c) == uf_->find(j)) return;
          if (linked(c, j, a, b)) uf_->unite(c, j);
        });
      }
    });
  }

  // Whether some core point of cell i is within eps of some core point of cell j.
  bool linked(index_t i, index_t j, std::vector<index_t>& a, std::vector<index_t>& b) const {
    const index_t ni = ncore_[i], nj = ncore_[j];
    if (size_t(ni) * nj <= 256) return any_pair(start_[i], ni, start_[j], nj);
    a.clear();
    b.clear();
    for (index_t p = start_[i]; p < start_[i] + ni; ++p)
      if (min_dist2(pt(p), lo(j), hi(j)) <= eps_out2_) a.push_back(p);
    if (a.empty()) return false;
    for (index_t q = start_[j]; q < start_[j] + nj; ++q)
      if (min_dist2(pt(q), lo(i), hi(i)) <= eps_out2_) b.push_back(q);
    if (b.empty()) return false;
    return dual(a.data(), a.size(), b.data(), b.size());
  }

  bool any_pair(index_t pb, index_t pn, index_t qb, index_t qn) const {
    for (index_t p = pb; p < pb + pn; ++p)
      for (index_t q = qb; q < qb + qn; ++q)
        if (dist2(pt(p), pt(q)) <= eps2_) return true;
    return false;
  }

  // Bichromatic test on two point sets: split the larger at its median along its
  // widest axis and recurse into the halves whose boxes come within eps.
  bool dual(index_t* a, size_t na, index_t* b, size_t nb) const {
    if (na * nb <= 1024) {
      for (size_t s = 0; s < na; ++s)
        for (size_t t = 0; t < nb; ++t)
          if (dist2(pt(a[s]), pt(b[t])) <= eps2_) return true;
      return false;
    }
    if (na < nb) {
      std::swap(a, b);
      std::swap(na, nb);
    }
    const int dd = dim();
    T bl[64], bh[64], al[64], ah[64];
    // Box of the smaller set and widest axis of the larger
    set_box(b, nb, bl, bh);
    set_box(a, na, al, ah);
    int axis = 0;
    for (int k = 1; k < dd; ++k)
      if (double(ah[k]) - al[k] > double(ah[axis]) - al[axis]) axis = k;
    const size_t m = na / 2;
    std::nth_element(a, a + m, a + na, [&](index_t x, index_t y) { return pt(x)[axis] < pt(y)[axis]; });
    T l1[64], h1[64], l2[64], h2[64];
    set_box(a, m, l1, h1);
    set_box(a + m, na - m, l2, h2);
    const double d1 = box_dist2(l1, h1, bl, bh), d2 = box_dist2(l2, h2, bl, bh);
    if (d1 <= d2) {
      if (d1 <= eps_out2_ && dual(a, m, b, nb)) return true;
      return d2 <= eps_out2_ && dual(a + m, na - m, b, nb);
    }
    if (d2 <= eps_out2_ && dual(a + m, na - m, b, nb)) return true;
    return d1 <= eps_out2_ && dual(a, m, b, nb);
  }

  void set_box(const index_t* ids, size_t count, T* l, T* h) const {
    const int dd = dim();
    for (int k = 0; k < dd; ++k) l[k] = h[k] = pt(ids[0])[k];
    for (size_t i = 1; i < count; ++i)
      for (int k = 0; k < dd; ++k) {
        const T x = pt(ids[i])[k];
        l[k] = std::min(l[k], x);
        h[k] = std::max(h[k], x);
      }
  }

  // ---- 6. number clusters by their lowest-index core point
  void number_clusters() {
    std::vector<std::atomic<index_t>> first(ncell_);
    w_.for_each(ncell_, 1 << 10, [&](size_t c) { first[c].store(std::numeric_limits<index_t>::max(), std::memory_order_relaxed); });
    w_.for_each(ncell_, 256, [&](size_t ci) {
      const index_t c = index_t(ci);
      if (!ncore_[c]) return;
      index_t m = std::numeric_limits<index_t>::max();
      for (index_t i = start_[c]; i < start_[c] + ncore_[c]; ++i) m = std::min(m, orig_[i]);
      std::atomic<index_t>& slot = first[uf_->find(c)];
      index_t cur = slot.load(std::memory_order_relaxed);
      while (m < cur && !slot.compare_exchange_weak(cur, m, std::memory_order_relaxed)) {
      }
    });
    std::vector<std::pair<index_t, index_t>> roots;  // (first point, root cell)
    for (size_t c = 0; c < ncell_; ++c)
      if (ncore_[c] && uf_->find(index_t(c)) == c) roots.emplace_back(first[c].load(), index_t(c));
    std::sort(roots.begin(), roots.end());
    label_of_root_.assign(ncell_, -1);
    for (size_t k = 0; k < roots.size(); ++k) label_of_root_[roots[k].second] = std::int32_t(k);
    cell_label_.resize(ncell_);
    w_.for_each(ncell_, 1 << 10, [&](size_t c) {
      cell_label_[c] = ncore_[c] ? label_of_root_[uf_->find(index_t(c))] : -1;
    });
  }

  // ---- 7. border points take the nearest core point within eps; write results
  void assign_border_and_write(std::int32_t* labels, bool* core_out) {
    w_.for_chunks(ncell_, 16, [&](size_t, size_t cb, size_t ce) {
      std::vector<index_t> nbrs;
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci), b = start_[c], e = start_[c + 1];
        for (index_t i = b; i < b + ncore_[c]; ++i) {
          labels[orig_[i]] = cell_label_[c];
          core_out[orig_[i]] = true;
        }
        if (ncore_[c] == e - b) continue;
        nbrs.clear();
        for_each_neighbor(c, false, [&](index_t j) {
          if (ncore_[j]) nbrs.push_back(j);
        });
        for (index_t i = b + ncore_[c]; i < e; ++i) {
          const T* p = pt(i);
          double best = std::numeric_limits<double>::infinity();
          std::int32_t label = -1;
          for (index_t j : nbrs) {
            if (min_dist2(p, lo(j), hi(j)) > eps_out2_) continue;
            for (index_t q = start_[j]; q < start_[j] + ncore_[j]; ++q) {
              const double d2 = dist2(p, pt(q));
              if (d2 <= eps2_ && (d2 < best || (d2 == best && cell_label_[j] < label))) {
                best = d2;
                label = cell_label_[j];
              }
            }
          }
          labels[orig_[i]] = label;
          core_out[orig_[i]] = false;
        }
      }
    });
  }

  // ---- state
  const T* X_;
  size_t n_;
  int d_;
  double eps_ = 0, eps2_, eps_in2_ = 0, eps_out2_ = 0, tol_ = 0, side_ = 0, inv_side_ = 0;
  size_t min_samples_;
  const Workers& w_;

  std::vector<double> min_;
  std::vector<std::int64_t> ext_, stride_;
  bool packed_ = true;
  int key_bits_ = 64;
  std::int64_t reach_ = 0;

  std::vector<T> P_;            // points in cell order
  std::vector<index_t> orig_;   // cell order -> input index
  std::vector<std::uint8_t> core_;
  size_t ncell_ = 0;
  std::vector<index_t> start_;  // cell -> first point, ncell_ + 1 entries
  std::vector<std::int64_t> cc_;  // cell -> integer coordinates
  std::vector<T> lo_, hi_;      // cell -> box of its points (core points once grouped)
  std::vector<index_t> ncore_;

  // stencil mode
  std::vector<RowOffset> rows_;
  std::vector<index_t> row_of_, row_start_;
  std::vector<std::uint64_t> row_keys_, hash_key_;
  std::vector<index_t> hash_row_;
  size_t hash_mask_ = 0;

  // tree mode
  std::vector<index_t> tree_cells_;
  std::vector<Node> nodes_;
  std::vector<std::int64_t> node_lo_, node_hi_;
  std::atomic<std::int32_t> next_node_{0};
  std::int32_t tree_root_ = 0;

  std::unique_ptr<UnionFind> uf_;
  std::vector<std::int32_t> label_of_root_, cell_label_;
};

// --------------------------------------------------------------------------- entry point

inline size_t default_threads() {
  if (const char* e = std::getenv("NDBSCAN_NUM_THREADS")) {
    const long v = std::strtol(e, nullptr, 10);
    if (v > 0) return size_t(v);
  }
  const unsigned h = std::thread::hardware_concurrency();
  return h ? h : 1;
}

// One persistent pool shared by calls; a call that finds it busy (another thread is
// clustering) runs on a pool of its own.
class PoolLease {
 public:
  explicit PoolLease(size_t threads) {
    if (threads <= 1) return;
    static std::mutex mutex;
    static std::unique_ptr<ForkJoinPool> shared;
    static size_t shared_threads = 0;
    lock_ = std::unique_lock<std::mutex>(mutex, std::try_to_lock);
    if (lock_.owns_lock()) {
      if (!shared || shared_threads != threads) {
        shared.reset();
        shared = std::make_unique<ForkJoinPool>(threads);
        shared_threads = threads;
      }
      pool_ = shared.get();
    } else {
      own_ = std::make_unique<ForkJoinPool>(threads);
      pool_ = own_.get();
    }
  }
  ForkJoinPool* get() const { return pool_; }

 private:
  std::unique_lock<std::mutex> lock_;
  std::unique_ptr<ForkJoinPool> own_;
  ForkJoinPool* pool_ = nullptr;
};

template <class T>
void dbscan(const T* X, size_t n, int d, double eps, size_t min_samples, std::int32_t* labels,
            bool* core, size_t threads = 0) {
  if (d < 1) throw std::invalid_argument("points need at least one dimension");
  if (d > 64) throw std::invalid_argument("at most 64 dimensions are supported");
  if (threads == 0) threads = default_threads();
  // Small inputs are not worth waking the pool.
  threads = std::max<size_t>(1, std::min(threads, n / 4096 + 1));
  PoolLease lease(threads);
  Workers w(lease.get(), threads);
  switch (d) {
#define NDBSCAN_DIM(k) \
  case k:              \
    Engine<k, T>(X, n, d, eps, min_samples, w).run(labels, core); \
    return;
    NDBSCAN_DIM(1)
    NDBSCAN_DIM(2)
    NDBSCAN_DIM(3)
    NDBSCAN_DIM(4)
    NDBSCAN_DIM(5)
    NDBSCAN_DIM(6)
    NDBSCAN_DIM(7)
    NDBSCAN_DIM(8)
#undef NDBSCAN_DIM
    default:
      Engine<0, T>(X, n, d, eps, min_samples, w).run(labels, core);
  }
}

}  // namespace ndbscan
