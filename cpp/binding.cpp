// Python binding for ndbscan.hpp: ndbscan._backend._impl.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "ndbscan.hpp"

namespace py = pybind11;

template <class T>
static py::tuple run(py::array_t<T, py::array::c_style> X, double eps, long long min_samples,
                     long long n_threads) {
  if (X.ndim() != 2) throw std::invalid_argument("X must be a 2-D array of shape (n_points, n_dims)");
  if (min_samples < 1) throw std::invalid_argument("min_samples must be at least 1");
  if (n_threads < 0) throw std::invalid_argument("n_threads must be 0 (all cores) or positive");
  const size_t n = size_t(X.shape(0));
  const int d = int(X.shape(1));
  py::array_t<std::int32_t> labels(n);
  py::array_t<bool> core(n);
  const T* x = X.data();
  std::int32_t* l = labels.mutable_data();
  bool* c = core.mutable_data();
  {
    py::gil_scoped_release release;
    ndbscan::dbscan<T>(x, n, d, eps, size_t(min_samples), l, c, size_t(n_threads));
  }
  return py::make_tuple(labels, core);
}

PYBIND11_MODULE(_impl, m) {
  m.doc() = "Exact parallel DBSCAN for points in any number of dimensions.";
  m.def("dbscan_f32", &run<float>, py::arg("X"), py::arg("eps"), py::arg("min_samples"),
        py::arg("n_threads") = 0);
  m.def("dbscan_f64", &run<double>, py::arg("X"), py::arg("eps"), py::arg("min_samples"),
        py::arg("n_threads") = 0);
}
