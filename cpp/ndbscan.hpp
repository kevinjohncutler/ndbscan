// ndbscan: exact DBSCAN for points in any number of dimensions.
//
// The algorithm is the grid method of Wang, Gu and Shun, "Theoretically Efficient
// and Practical Parallel DBSCAN" (SIGMOD 2020), whose implementation this package
// started from. Space is cut into cells of side just under eps / sqrt(d), so any two
// points in one cell are neighbors:
//
//   1. Points are grouped by cell with a parallel radix sort of integer cell keys
//      (lexicographic in the cell coordinates).
//   2. A cell holding at least min_samples points is all core points. In the other
//      cells each point counts its neighbors in the cells that can hold any.
//   3. Cells with core points are joined with a lock-free union-find whenever some
//      pair of their core points is within eps.
//   4. Each other point takes the cluster of its nearest core point within eps.
//
// Neighbor cells come from one of two indexes. Up to 4 dimensions, a stencil: the
// cell offsets that can hold neighbors, by rows of cells with one hash lookup per
// row, nearest first. From 5 dimensions (and for sparse 4-D data), where a stencil
// grows too large, a tree over the boxes of the cells' points that prunes on real
// distances. With the tree, step 3 walks the tree against itself, visiting each
// pair of nearby cells once. Results do not depend on the index or on the thread
// count: clusters are numbered in order of their lowest-index core point, as
// scikit-learn numbers them, and a border point within eps of several clusters
// takes the nearest core point (ties to the lower label).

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
#include <string>
#include <thread>
#include <type_traits>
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

// An allocator whose resize() leaves new elements of trivial types uninitialized.
// Large buffers use it so that the parallel loop that first writes them also takes
// their page faults, spread over all threads, instead of one thread zeroing them all
// first (tens of milliseconds for a million points on Linux).
template <class T>
struct NoInit : std::allocator<T> {
  NoInit() = default;
  template <class U>
  NoInit(const NoInit<U>&) noexcept {}
  template <class U>
  struct rebind {
    using other = NoInit<U>;
  };
  template <class U>
  void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
    ::new (static_cast<void*>(p)) U;
  }
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
  }
};
// Not on macOS, where page faults taken by many threads of one process contend in the
// kernel and one thread zero-filling first is faster (15% on dense 5D input).
#if defined(__APPLE__)
template <class T>
using buffer = std::vector<T>;
#else
template <class T>
using buffer = std::vector<T, NoInit<T>>;
#endif

// Stable parallel LSD radix sort of (key, value) pairs on the low `bits` bits of key.
inline void radix_sort(const Workers& w, buffer<std::uint64_t>& key, buffer<index_t>& val, int bits) {
  const size_t n = key.size();
  if (n < (size_t(1) << 14)) {
    std::vector<index_t> order(n);
    std::iota(order.begin(), order.end(), index_t(0));
    std::stable_sort(order.begin(), order.end(), [&](index_t a, index_t b) { return key[a] < key[b]; });
    buffer<std::uint64_t> k2(n);
    buffer<index_t> v2(n);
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
  buffer<std::uint64_t> k2(n);
  buffer<index_t> v2(n);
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
    const bool timing = std::getenv("NDBSCAN_TIMING") != nullptr;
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
    build_core_index();
    phase("group");
    connect();
    phase("connect");
    number_clusters();
    phase("number");
    assign_border_and_write(labels, core_out);
    phase("border");
    if (timing)
      std::fprintf(stderr, "  %zu points, %zu cells, %s\n", n_, ncell_, mode_ == Index::stencil ? "stencil" : "tree");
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
    // Cells whose separation measure sum(max(|offset| - 1, 0)^2) is at most this can
    // hold points within eps of each other (see Trie).
    reach_ = std::int64_t(std::floor(double(dd) / ((1 - tol_) * (1 - tol_)) * (1 + 1e-12)));
    eps_in2_ = eps2_ * (1 - tol_) * (1 - tol_);
    eps_out2_ = eps2_ * (1 + tol_) * (1 + tol_);

    ext_.resize(dd);
    for (int k = 0; k < dd; ++k) {
      const double cells = std::floor((max[k] - min_[k]) * inv_side_) + 1;
      if (cells > 4e18) throw std::invalid_argument("eps is too small for the extent of the data");
      ext_[k] = std::int64_t(cells);
    }
    // Sort keys: consecutive axes packed into 64-bit words, last axis fastest, so the
    // sort order is lexicographic in the cell coordinates.
    groups_.clear();
    for (int k = 0; k < dd;) {
      Group g{k, k, 1, {}};
      std::uint64_t total = 1;
      while (g.end < dd && std::uint64_t(ext_[g.end]) <= (std::uint64_t(1) << 62) / total)
        total *= std::uint64_t(ext_[g.end++]);
      if (g.end == g.begin) {
        g.end = g.begin + 1;
        total = std::uint64_t(ext_[g.begin]);
      }
      g.stride.assign(g.end - g.begin, 1);
      for (int a = g.end - g.begin - 2; a >= 0; --a)
        g.stride[a] = g.stride[a + 1] * std::uint64_t(ext_[g.begin + a + 1]);
      while (g.bits < 64 && ((total - 1) >> g.bits)) ++g.bits;
      groups_.push_back(g);
      k = g.end;
    }
  }

  std::int64_t cell_coord(const T* p, int k) const {
    const std::int64_t c = std::int64_t((double(p[k]) - min_[k]) * inv_side_);
    return std::min(std::max<std::int64_t>(c, 0), ext_[k] - 1);
  }

  struct Group {
    int begin, end, bits;
    std::vector<std::uint64_t> stride;
  };

  std::uint64_t group_key(const T* p, const Group& g) const {
    std::uint64_t key = 0;
    for (int k = g.begin; k < g.end; ++k) key += std::uint64_t(cell_coord(p, k)) * g.stride[k - g.begin];
    return key;
  }

  // ---- 2. sort points by cell, copy them in that order, find the cells
  void sort_into_cells() {
    const int dd = dim();
    orig_.resize(n_);
    std::iota(orig_.begin(), orig_.end(), index_t(0));
    buffer<std::uint64_t> key(n_);
    for (size_t g = groups_.size(); g-- > 0;) {  // least significant group first
      w_.for_each(n_, 1 << 14, [&](size_t i) { key[i] = group_key(&X_[size_t(orig_[i]) * dd], groups_[g]); });
      radix_sort(w_, key, orig_, groups_[g].bits);
    }
    P_.resize(n_ * dd);
    w_.for_each(n_, 1 << 14, [&](size_t i) {
      std::memcpy(&P_[i * dd], &X_[size_t(orig_[i]) * dd], sizeof(T) * dd);
    });

    // A cell starts where the key changes (with one group) or any coordinate does.
    const bool one = groups_.size() == 1;
    auto starts_cell = [&](size_t i) {
      if (i == 0) return true;
      if (one) return key[i] != key[i - 1];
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
  //
  // Stencil over rows of cells (1 to 4 dimensions, one sort key). Cells are sorted
  // by packed key, so a row (all coordinates but the last) is a contiguous run of
  // cells sorted by the last coordinate. A query visits a fixed list of row offsets,
  // nearest first, with one hash lookup per row.
  class Stencil {
   public:
    void build(const Engine& g, const std::vector<index_t>& cells) {
      const int dd = g.dim();
      lead_ = dd - 1;
      last_ = dd - 1;
      cell_ = cells;
      last_coord_.resize(cells.size());
      for (size_t i = 0; i < cells.size(); ++i) last_coord_[i] = g.cc(cells[i])[last_];
      // Row key: the packed key without the last axis.
      row_stride_.assign(lead_, 0);
      for (int k = 0; k < lead_; ++k) row_stride_[k] = std::int64_t(g.groups_[0].stride[k] / g.groups_[0].stride[last_]);
      auto row_key = [&](size_t i) {
        std::int64_t r = 0;
        for (int k = 0; k < lead_; ++k) r += g.cc(cells[i])[k] * row_stride_[k];
        return std::uint64_t(r);
      };
      row_start_.clear();
      std::vector<std::uint64_t> keys;
      for (size_t i = 0; i < cells.size();) {
        const std::uint64_t r = row_key(i);
        size_t e = i + 1;
        while (e < cells.size() && row_key(e) == r) ++e;
        row_start_.push_back(index_t(i));
        keys.push_back(r);
        i = e;
      }
      row_start_.push_back(index_t(cells.size()));
      size_t cap = 16;
      while (cap < 2 * keys.size()) cap <<= 1;
      mask_ = cap - 1;
      hash_key_.assign(cap, 0);
      hash_row_.assign(cap, 0);
      for (size_t r = 0; r < keys.size(); ++r) {
        size_t h = hash64(keys[r]) & mask_;
        while (hash_key_[h]) h = (h + 1) & mask_;
        hash_key_[h] = keys[r] + 1;
        hash_row_[h] = index_t(r);
      }
      // Row offsets within reach, nearest first.
      const std::int64_t reach = g.reach_;
      std::int64_t span = 1;
      while (span * span <= reach) ++span;
      std::vector<std::int64_t> delta(lead_, -span);
      offsets_.clear();
      for (;;) {
        std::int64_t used = 0;
        for (int k = 0; k < lead_; ++k) {
          const std::int64_t gap = std::max<std::int64_t>(std::abs(delta[k]) - 1, 0);
          used += gap * gap;
        }
        if (used <= reach) {
          Offset o{};
          o.used = used;
          std::int64_t m = 1;
          while (m * m <= reach - used) ++m;
          o.reach = m;
          bool decided = false;
          for (int k = 0; k < lead_; ++k) {
            o.delta[k] = delta[k];
            o.key_delta += delta[k] * row_stride_[k];
            o.dist += delta[k] * delta[k];
            if (!decided && delta[k] != 0) {
              o.before = delta[k] < 0;
              decided = true;
            }
          }
          o.same = !decided;
          offsets_.push_back(o);
        }
        int k = 0;
        while (k < lead_ && delta[k] == span) delta[k++] = -span;
        if (k == lead_) break;
        ++delta[k];
      }
      std::stable_sort(offsets_.begin(), offsets_.end(),
                       [](const Offset& a, const Offset& b) { return a.dist < b.dist; });
      ext_ = g.ext_;
    }

    // Calls f(cell) for each indexed cell within reach of coordinates x, nearest rows
    // first, until f returns true. With `before`, only cells before x.
    template <class F>
    void for_each(const std::int64_t* x, bool before, F& f) const {
      if (cell_.empty()) return;
      std::int64_t center = 0;
      for (int k = 0; k < lead_; ++k) center += x[k] * row_stride_[k];
      const std::int64_t xl = x[last_];
      for (const Offset& o : offsets_) {
        if (before && !o.same && !o.before) continue;
        bool inside = true;
        for (int k = 0; k < lead_; ++k) {
          const std::int64_t v = x[k] + o.delta[k];
          inside &= v >= 0 && v < ext_[k];
        }
        if (!inside) continue;
        const std::int64_t row = find(std::uint64_t(center + o.key_delta));
        if (row < 0) continue;
        const std::int64_t lo = xl - o.reach, hi = before && o.same ? xl - 1 : xl + o.reach;
        index_t b = row_start_[row], e = row_start_[row + 1];
        for (index_t top = e; top - b > 8;) {
          const index_t mid = b + (top - b) / 2;
          if (last_coord_[mid] < lo) b = mid + 1;
          else top = mid;
        }
        for (index_t i = b; i < e; ++i) {
          if (last_coord_[i] < lo) continue;
          if (last_coord_[i] > hi) break;
          if (f(cell_[i])) return;
        }
      }
    }

   private:
    struct Offset {
      std::int64_t delta[4] = {0, 0, 0, 0};
      std::int64_t key_delta = 0, reach = 0, used = 0, dist = 0;
      bool before = false, same = false;
    };

    static std::uint64_t hash64(std::uint64_t x) {
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdull;
      x ^= x >> 33;
      return x;
    }

    std::int64_t find(std::uint64_t key) const {
      size_t h = hash64(key) & mask_;
      while (hash_key_[h]) {
        if (hash_key_[h] == key + 1) return hash_row_[h];
        h = (h + 1) & mask_;
      }
      return -1;
    }

    int lead_ = 0, last_ = 0;
    std::vector<index_t> cell_, row_start_, hash_row_;
    std::vector<std::int64_t> last_coord_, row_stride_, ext_;
    std::vector<std::uint64_t> hash_key_;
    std::vector<Offset> offsets_;
    size_t mask_ = 0;
  };

  // Bounding-volume tree over cells, by the boxes of their points. Prunes on real
  // distances, so it stays tight in many dimensions where the cell stencil does not.
  // Built in parallel: cells sorted along a Morton curve of their grid coordinates
  // and cut into spatially coherent chunks, one median-split subtree per chunk, and
  // a balanced tree over the chunk roots.
  class BoxTree {
   public:
    void build(const Engine& g, const std::vector<index_t>& cells) {
      g_ = &g;
      dd_ = g.dim();
      const size_t m = cells.size();
      cell_.assign(cells.begin(), cells.end());
      nodes_.clear();
      root_ = -1;
      if (m == 0) return;
      // Morton order: `bits` per axis, coordinates shifted down to fit.
      const int bits = std::max(1, std::min(21, 64 / dd_));
      std::vector<int> shift(dd_, 0);
      for (int k = 0; k < dd_; ++k)
        while ((g.ext_[k] - 1) >> (bits + shift[k])) ++shift[k];
      buffer<std::uint64_t> code(m);
      g.w_.for_each(m, 1 << 12, [&](size_t i) {
        const std::int64_t* x = g.cc(cells[i]);
        std::uint64_t c = 0;
        for (int b = bits - 1; b >= 0; --b)
          for (int k = 0; k < dd_; ++k) c = (c << 1) | ((std::uint64_t(x[k]) >> (shift[k] + b)) & 1);
        code[i] = c;
      });
      radix_sort(g.w_, code, cell_, std::min(64, bits * dd_));
      // Chunks, each with its own block of nodes.
      const size_t chunks = std::max<size_t>(1, std::min(g.w_.threads() * 8, m / (4 * kLeaf)));
      std::vector<size_t> begin(chunks + 1), base(chunks + 1);
      for (size_t c = 0; c <= chunks; ++c) begin[c] = m * c / chunks;
      base[0] = 0;
      for (size_t c = 0; c < chunks; ++c) base[c + 1] = base[c] + 2 * ((begin[c + 1] - begin[c]) / (kLeaf / 2) + 1);
      const size_t total = base[chunks] + 2 * chunks;
      nodes_.resize(total);
      lo_.resize(total * dd_);
      hi_.resize(total * dd_);
      std::vector<std::int32_t> roots(chunks);
      g.w_.for_each(chunks, 1, [&](size_t c) {
        std::int32_t next = std::int32_t(base[c]);
        roots[c] = grow(index_t(begin[c]), index_t(begin[c + 1]), next);
      });
      // Balanced tree over the chunk roots.
      std::int32_t next = std::int32_t(base[chunks]);
      while (roots.size() > 1) {
        std::vector<std::int32_t> up;
        for (size_t i = 0; i + 1 < roots.size(); i += 2) {
          const std::int32_t v = next++;
          join(v, roots[i], roots[i + 1]);
          up.push_back(v);
        }
        if (roots.size() % 2) up.push_back(roots.back());
        roots.swap(up);
      }
      root_ = roots[0];
    }

    // Calls f(cell) for cells whose box comes within sqrt(reach2) of box [l, h] (a
    // point when l == h), nearer subtrees first, until f returns true. With `before`
    // (a cell index), only cells below it.
    template <class F>
    void near_box(const T* l, const T* h, double reach2, index_t before, F& f) const {
      if (root_ < 0 || g_->box_dist2(l, h, lo(root_), hi(root_)) > reach2) return;
      std::int32_t stack[160];
      int top = 0;
      stack[top++] = root_;
      while (top) {
        const Node& n = nodes_[stack[--top]];
        if (n.left < 0) {
          for (index_t i = n.begin; i < n.end; ++i) {
            const index_t c = cell_[i];
            if (c < before && g_->box_dist2(l, h, g_->lo(c), g_->hi(c)) <= reach2 && f(c)) return;
          }
          continue;
        }
        const double dl = g_->box_dist2(l, h, lo(n.left), hi(n.left));
        const double dr = g_->box_dist2(l, h, lo(n.right), hi(n.right));
        // (not near/far: Windows headers define those as macros)
        const std::int32_t closer = dl <= dr ? n.left : n.right, farther = dl <= dr ? n.right : n.left;
        if (std::max(dl, dr) <= reach2) stack[top++] = farther;
        if (std::min(dl, dr) <= reach2) stack[top++] = closer;
      }
    }

    // Calls f(a, b) once for each unordered pair of distinct cells whose boxes come
    // within sqrt(reach2), from several threads at once. A dual-tree walk: each pair
    // of nearby subtrees is visited once, instead of one root-to-leaf search per cell.
    template <class F>
    void self_join(double reach2, F&& f) const {
      if (root_ < 0) return;
      using Pair = std::pair<std::int32_t, std::int32_t>;
      // Expand the top of the walk breadth-first until there is enough to share out.
      std::vector<Pair> tasks{{root_, root_}}, next;
      const size_t want = g_->w_.threads() * 64;
      while (tasks.size() < want) {
        next.clear();
        bool grew = false;
        for (const Pair& p : tasks) grew |= expand(p, reach2, next);
        tasks.swap(next);
        if (!grew) break;
      }
      g_->w_.for_each(tasks.size(), 1, [&](size_t t) {
        std::vector<Pair> stack{tasks[t]}, kids;
        while (!stack.empty()) {
          const Pair p = stack.back();
          stack.pop_back();
          const Node &a = nodes_[p.first], &b = nodes_[p.second];
          if (a.left < 0 && b.left < 0) {
            leaf_pairs(p, reach2, f);
            continue;
          }
          kids.clear();
          expand(p, reach2, kids);
          stack.insert(stack.end(), kids.begin(), kids.end());
        }
      });
    }

   private:
    struct Node {
      index_t begin, end;
      std::int32_t left, right;  // -1 for leaves
    };

    // Child pairs of a node pair that come within reach (the pair itself when both
    // are leaves). Returns whether it split anything.
    bool expand(const std::pair<std::int32_t, std::int32_t>& p, double reach2,
                std::vector<std::pair<std::int32_t, std::int32_t>>& out) const {
      const auto [x, y] = p;
      const Node &a = nodes_[x], &b = nodes_[y];
      if (a.left < 0 && b.left < 0) {
        out.push_back(p);
        return false;
      }
      auto within = [&](std::int32_t u, std::int32_t v) {
        return g_->box_dist2(lo(u), hi(u), lo(v), hi(v)) <= reach2;
      };
      if (x == y) {
        out.push_back({a.left, a.left});
        out.push_back({a.right, a.right});
        if (within(a.left, a.right)) out.push_back({a.left, a.right});
        return true;
      }
      // Split the node with more cells (a leaf cannot split).
      const bool split_a = b.left < 0 || (a.left >= 0 && a.end - a.begin >= b.end - b.begin);
      if (split_a) {
        if (within(a.left, y)) out.push_back({a.left, y});
        if (within(a.right, y)) out.push_back({a.right, y});
      } else {
        if (within(x, b.left)) out.push_back({x, b.left});
        if (within(x, b.right)) out.push_back({x, b.right});
      }
      return true;
    }

    template <class F>
    void leaf_pairs(const std::pair<std::int32_t, std::int32_t>& p, double reach2, F& f) const {
      const Node &a = nodes_[p.first], &b = nodes_[p.second];
      for (index_t i = a.begin; i < a.end; ++i) {
        const index_t ci = cell_[i];
        for (index_t k = p.first == p.second ? i + 1 : b.begin; k < b.end; ++k) {
          const index_t ck = cell_[k];
          if (g_->box_dist2(g_->lo(ci), g_->hi(ci), g_->lo(ck), g_->hi(ck)) <= reach2) f(ci, ck);
        }
      }
    }
    static constexpr index_t kLeaf = 8;

    const T* lo(std::int32_t v) const { return &lo_[size_t(v) * dd_]; }
    const T* hi(std::int32_t v) const { return &hi_[size_t(v) * dd_]; }

    // Median-split subtree over cell_[b, e), nodes taken from `next` onward.
    std::int32_t grow(index_t b, index_t e, std::int32_t& next) {
      const std::int32_t v = next++;
      nodes_[v] = {b, e, -1, -1};
      T* l = &lo_[size_t(v) * dd_];
      T* h = &hi_[size_t(v) * dd_];
      for (int k = 0; k < dd_; ++k) {
        l[k] = std::numeric_limits<T>::infinity();
        h[k] = -std::numeric_limits<T>::infinity();
      }
      for (index_t i = b; i < e; ++i)
        for (int k = 0; k < dd_; ++k) {
          l[k] = std::min(l[k], g_->lo(cell_[i])[k]);
          h[k] = std::max(h[k], g_->hi(cell_[i])[k]);
        }
      if (e - b <= kLeaf) return v;
      int axis = 0;
      for (int k = 1; k < dd_; ++k)
        if (double(h[k]) - l[k] > double(h[axis]) - l[axis]) axis = k;
      const index_t mid = b + (e - b) / 2;
      std::nth_element(cell_.begin() + b, cell_.begin() + mid, cell_.begin() + e, [&](index_t x, index_t y) {
        return double(g_->lo(x)[axis]) + g_->hi(x)[axis] < double(g_->lo(y)[axis]) + g_->hi(y)[axis];
      });
      const std::int32_t left = grow(b, mid, next);
      const std::int32_t right = grow(mid, e, next);
      nodes_[v].left = left;
      nodes_[v].right = right;
      return v;
    }

    void join(std::int32_t v, std::int32_t a, std::int32_t b) {
      // Chunk roots are joined in order, so a node's cells stay one range of cell_.
      nodes_[v] = {nodes_[a].begin, nodes_[b].end, a, b};
      for (int k = 0; k < dd_; ++k) {
        lo_[size_t(v) * dd_ + k] = std::min(lo(a)[k], lo(b)[k]);
        hi_[size_t(v) * dd_ + k] = std::max(hi(a)[k], hi(b)[k]);
      }
    }

    const Engine* g_ = nullptr;
    int dd_ = 0;
    std::int32_t root_ = -1;
    buffer<index_t> cell_;
    std::vector<Node> nodes_;
    buffer<T> lo_, hi_;
  };

  enum class Index { stencil, tree };

  // The neighbor index: the stencil up to 3 dimensions, the tree from 5, and in 4
  // the stencil when cells hold 1.5 points or more on average (it enumerates many
  // empty cells around isolated points, where the tree is faster). These follow
  // benchmarks on dense, clustered and uniform data. NDBSCAN_INDEX=stencil|tree
  // overrides the choice, for benchmarks and tests.
  Index choose_index() const {
    const bool stencil_ok = D >= 1 && D <= 4 && groups_.size() == 1;
    if (const char* e = std::getenv("NDBSCAN_INDEX")) {
      const std::string v(e);
      if (v == "stencil" && stencil_ok) return Index::stencil;
      if (v == "tree") return Index::tree;
    }
    if (!stencil_ok) return Index::tree;
    if (dim() <= 3) return Index::stencil;
    return 2 * n_ >= 3 * ncell_ ? Index::stencil : Index::tree;
  }

  void build_neighbor_index() {
    mode_ = choose_index();
    std::vector<index_t> all(ncell_);
    std::iota(all.begin(), all.end(), index_t(0));
    if (mode_ == Index::stencil) all_stencil_.build(*this, all);
    if (mode_ == Index::tree) all_tree_.build(*this, all);
  }

  // Cells with core points. The tree always gets its own index (cell boxes have
  // shrunk to the core points); the grid indexes only when core cells are a minority.
  void build_core_index() {
    std::vector<index_t> cells;
    for (size_t c = 0; c < ncell_; ++c)
      if (ncore_[c]) cells.push_back(index_t(c));
    core_only_ = mode_ == Index::tree || cells.size() < ncell_ * 3 / 4;
    if (!core_only_) return;
    if (mode_ == Index::stencil) core_stencil_.build(*this, cells);
    if (mode_ == Index::tree) core_tree_.build(*this, cells);
  }

  // Calls f(j) for each cell j that can hold neighbors of points in cell c, c itself
  // included; with `before`, only cells j < c. `with_core` restricts to cells with core
  // points.
  template <class F>
  void for_each_neighbor(index_t c, bool before, bool with_core, F&& f) const {
    if (with_core && !core_only_) {
      auto g = [&](index_t j) { return ncore_[j] && f(j); };
      all_neighbors(c, before, g);
      return;
    }
    const bool core = with_core;
    switch (mode_) {
      case Index::stencil:
        (core ? core_stencil_ : all_stencil_).for_each(cc(c), before, f);
        break;
      case Index::tree:
        (core ? core_tree_ : all_tree_).near_box(lo(c), hi(c), eps_out2_, before ? c : ~index_t(0), f);
        break;
    }
  }

  template <class F>
  void all_neighbors(index_t c, bool before, F& f) const {
    switch (mode_) {
      case Index::stencil: all_stencil_.for_each(cc(c), before, f); break;
      case Index::tree: all_tree_.near_box(lo(c), hi(c), eps_out2_, before ? c : ~index_t(0), f); break;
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
        if (nc == 1) {
          // One point: count while enumerating, nearest cells first, and stop early.
          const T* p = pt(start_[c]);
          size_t count = 1;
          for_each_neighbor(c, false, false, [&](index_t j) {
            if (j == c || min_dist2(p, lo(j), hi(j)) > eps_out2_) return false;
            if (max_dist2(p, lo(j), hi(j)) <= eps_in2_) {
              count += size(j);
            } else {
              for (index_t q = start_[j]; q < start_[j + 1] && count < min_samples_; ++q)
                count += dist2(p, pt(q)) <= eps2_;
            }
            return count >= min_samples_;
          });
          core_[start_[c]] = count >= min_samples_;
          continue;
        }
        nbrs.clear();
        nbrs.push_back(c);
        for_each_neighbor(c, false, false, [&](index_t j) {
          if (j != c) nbrs.push_back(j);
          return false;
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
  // With the tree, connect by one walk of the tree against itself rather than a search
  // per cell. NDBSCAN_CONNECT=walk|search overrides, for benchmarks and tests.
  static bool walk_connect() {
    const char* e = std::getenv("NDBSCAN_CONNECT");
    return !(e && std::string(e) == "search");
  }

  void connect() {
    uf_ = std::make_unique<UnionFind>(ncell_);
    if (mode_ == Index::tree && walk_connect()) {
      // One walk of the core-cell tree against itself finds every nearby pair once.
      static thread_local std::vector<index_t> a, b;
      core_tree_.self_join(eps_out2_, [&](index_t i, index_t j) {
        if (uf_->find(i) != uf_->find(j) && linked(i, j, a, b)) uf_->unite(i, j);
      });
      return;
    }
    w_.for_chunks(ncell_, 16, [&](size_t, size_t cb, size_t ce) {
      std::vector<index_t> a, b;
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci);
        if (!ncore_[c]) continue;
        for_each_neighbor(c, true, true, [&](index_t j) {
          if (box_dist2(lo(c), hi(c), lo(j), hi(j)) > eps_out2_) return false;
          if (uf_->find(c) == uf_->find(j)) return false;
          if (linked(c, j, a, b)) uf_->unite(c, j);
          return false;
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
      std::vector<T> bl(dim()), bh(dim());
      for (size_t ci = cb; ci < ce; ++ci) {
        const index_t c = index_t(ci), b = start_[c], e = start_[c + 1];
        for (index_t i = b; i < b + ncore_[c]; ++i) {
          labels[orig_[i]] = cell_label_[c];
          core_out[orig_[i]] = true;
        }
        if (ncore_[c] == e - b) continue;
        nbrs.clear();
        auto add = [&](index_t j) {
          nbrs.push_back(j);
          return false;
        };
        if (mode_ == Index::tree) {
          // The cell's box has shrunk to its core points: query with the box of the rest.
          box_of(pt(b + ncore_[c]), e - b - ncore_[c], bl.data(), bh.data());
          core_tree_.near_box(bl.data(), bh.data(), eps_out2_, ~index_t(0), add);
        } else {
          for_each_neighbor(c, false, true, add);
        }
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
  std::vector<std::int64_t> ext_;
  std::vector<Group> groups_;
  std::int64_t reach_ = 0;

  buffer<T> P_;                 // points in cell order
  buffer<index_t> orig_;        // cell order -> input index
  std::vector<std::uint8_t> core_;
  size_t ncell_ = 0;
  buffer<index_t> start_;       // cell -> first point, ncell_ + 1 entries
  buffer<std::int64_t> cc_;     // cell -> integer coordinates
  buffer<T> lo_, hi_;           // cell -> box of its points (core points once grouped)
  buffer<index_t> ncore_;

  Index mode_ = Index::stencil;
  Stencil all_stencil_, core_stencil_;
  BoxTree all_tree_, core_tree_;
  bool core_only_ = false;

  std::unique_ptr<UnionFind> uf_;
  std::vector<std::int32_t> label_of_root_;
  buffer<std::int32_t> cell_label_;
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
