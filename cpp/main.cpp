#include <vector>
#include <functional>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "solver.hpp" 

namespace py = pybind11;

PYBIND11_MODULE(sde, m) {
    m.doc() = "Simulación estocástica en C++";

    // Camino browniano
    py::class_<BrownianPath>(m, "BrownianPath")
        .def(py::init<double, int, int>(), py::arg("T"), py::arg("pasos"), py::arg("semilla"))
        .def_readwrite("camino", &BrownianPath::camino);

    // Puente browniano
    py::class_<BrownianBridge>(m, "BrownianBridge")
        .def(py::init<double, const BrownianPath&>(), py::arg("T"), py::arg("W"))
        .def_readwrite("camino", &BrownianBridge::camino);

    // Camino geométrico exacto
    py::class_<ExactGeomPath>(m, "ExactGeomPath")
        .def(py::init<double, double, double, double, const BrownianPath&>(),
             py::arg("X0"), py::arg("T"), py::arg("mu"), py::arg("sigma"), py::arg("W"))
        .def("get_trayectoria", &ExactGeomPath::get_trayectoria);

    // Euler-Maruyama
    py::class_<EulerMaruyama>(m, "EulerMaruyama")
        .def(py::init<int>(), py::arg("pasos"))
        .def("get_trayectoria", &EulerMaruyama::get_trayectoria)
        .def("solve", &EulerMaruyama::solve, 
             py::arg("X0"), py::arg("T"), py::arg("mu"), py::arg("sigma"), py::arg("W"))
        .def("solve_mc",
        [](const EulerMaruyama& self,
            double X0,
            double T,
            std::uintptr_t mu_addr,
            std::uintptr_t sigma_addr,
            const std::vector<BrownianPath>& W_batch) {
            auto mu = reinterpret_cast<Func2D>(mu_addr);
            auto sigma = reinterpret_cast<Func2D>(sigma_addr);
            py::gil_scoped_release release;
            return self.solve_mc(X0, T, mu, sigma, W_batch);
        });

    // Milstein
    py::class_<Milstein>(m, "Milstein")
        .def(py::init<int>(), py::arg("pasos"))
        .def("get_trayectoria", &Milstein::get_trayectoria)
        .def("solve", &Milstein::solve, 
             py::arg("X0"), py::arg("T"), py::arg("mu"), py::arg("sigma"), py::arg("sigma_x"), py::arg("W"))
        .def("solve_mc",
        [](const Milstein& self,
            double X0,
            double T,
            std::uintptr_t mu_addr,
            std::uintptr_t sigma_addr,
            std::uintptr_t sigma_x_addr,
            const std::vector<BrownianPath>& W_batch) {
            auto mu = reinterpret_cast<Func2D>(mu_addr);
            auto sigma = reinterpret_cast<Func2D>(sigma_addr);
            auto sigma_x = reinterpret_cast<Func2D>(sigma_x_addr);
            py::gil_scoped_release release;
            return self.solve_mc(X0, T, mu, sigma, sigma_x, W_batch);
        });
}