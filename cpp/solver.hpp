#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <omp.h>

using Func2D = double (*)(double, double);

class BrownianPath {
    public:
        std::vector<double> camino;

        BrownianPath(double T, int pasos, int semilla) {
            double dt = T / pasos;
            double sqrtdt = sqrt(dt);
            std::mt19937 gen(semilla);
            std::normal_distribution<double> normal(0.0, 1.0);

            camino.resize(pasos + 1);
            camino[0] = 0.0;
            for (int i = 0; i < pasos; ++i) {
                double W = normal(gen) * sqrtdt;
                camino[i+1] = camino[i] + W;
            }
        }
};

class BrownianBridge {
    public:
        std::vector<double> camino;

        BrownianBridge(double T, const BrownianPath& W) {
            int pasos = W.camino.size() - 1;
            double dt = T / pasos;

            camino.resize(pasos + 1);
            for (int i = 0; i <= pasos; ++i) {
                double t = i * dt;
                camino[i] = W.camino[i] - (t / T) * W.camino[pasos];
            }
        }
};

class ExactGeomPath {
    private:
        std::vector<double> camino;

    public:

        ExactGeomPath(double X0, double T, double mu, double sigma, const BrownianPath& W) {
            int pasos = W.camino.size() - 1;
            double dt = T / pasos;
            
            camino.resize(pasos + 1);
            camino[0] = X0;

            for (int i = 0; i < pasos; ++i) {
                double dW = W.camino[i+1] - W.camino[i];
                camino[i+1] = camino[i] * exp((mu - 0.5 * sigma * sigma) * dt + sigma * dW);
            }
        }

        std::vector<double> get_trayectoria() const {
            return camino;
        }
};

class EulerMaruyama {
    private:
        std::vector<double> trayectoria;

    public:
        EulerMaruyama(int pasos) {
            trayectoria.resize(pasos + 1);
        }

        std::vector<double> get_trayectoria() const {
            return trayectoria;
        }

        void solve(double X0, double T, 
                std::function<double(double,double)> mu, 
                std::function<double(double,double)> sigma,
                const BrownianPath& W) {

            int pasos_camino = W.camino.size() - 1;
            int pasos_trayectoria = trayectoria.size() - 1;

            if (pasos_camino % pasos_trayectoria != 0) {
                throw std::runtime_error("El tamaño del camino browniano no es múltiplo del número de pasos.");
            }

            int inc = pasos_camino / pasos_trayectoria;
            double dt = T / pasos_trayectoria;
            
            trayectoria[0] = X0;

            for (int i = 0; i < pasos_trayectoria; ++i) {
                double t_i = i * dt;
                double dW = W.camino[(i + 1) * inc] - W.camino[i * inc];
                
                trayectoria[i+1] = trayectoria[i] + mu(t_i, trayectoria[i]) * dt + sigma(t_i, trayectoria[i]) * dW;
            }
        }

        std::vector<std::vector<double>> solve_mc(
                double X0,
                double T,
                Func2D mu,
                Func2D sigma,
                const std::vector<BrownianPath>& W_batch) const {

            int pasos_trayectoria = static_cast<int>(trayectoria.size()) - 1;
            int n_realizaciones = static_cast<int>(W_batch.size());
            double dt = T / pasos_trayectoria;

            std::vector<std::vector<double>> trayectorias(
                n_realizaciones, std::vector<double>(pasos_trayectoria + 1));

            #pragma omp parallel for schedule(static)
            for (int k = 0; k < n_realizaciones; ++k) {
                const auto& W = W_batch[k];
                int pasos_camino = static_cast<int>(W.camino.size()) - 1;
                int inc = pasos_camino / pasos_trayectoria;
                auto& trayectoria = trayectorias[k];
                trayectoria[0] = X0;

                for (int i = 0; i < pasos_trayectoria; ++i) {
                    double t_i = i * dt;
                    double dW = W.camino[(i + 1) * inc] - W.camino[i * inc];
                    double x_i = trayectoria[i];
                    trayectoria[i + 1] = x_i + mu(t_i, x_i) * dt + sigma(t_i, x_i) * dW;
                }
            }

            return trayectorias;
        }
};

class Milstein {
    private:
        std::vector<double> trayectoria;

    public:
        Milstein(int pasos) {
            trayectoria.resize(pasos + 1);
        }

        std::vector<double> get_trayectoria() const {
            return trayectoria;
        }

        void solve(double X0, 
                   double T, 
                   std::function<double(double,double)> mu, 
                   std::function<double(double,double)> sigma,
                   std::function<double(double,double)> sigma_x,
                   const BrownianPath& W) {

            int pasos_camino = W.camino.size() - 1;
            int pasos_trayectoria = trayectoria.size() - 1;

            if (pasos_camino % pasos_trayectoria != 0) {
                throw std::runtime_error("El tamaño del camino browniano no es múltiplo del número de pasos.");
            }

            int inc = pasos_camino / pasos_trayectoria;
            double dt = T / pasos_trayectoria;
            
            trayectoria[0] = X0;

            for (int i = 0; i < pasos_trayectoria; ++i) {
                double t_i = i * dt;
                double dW = W.camino[(i + 1) * inc] - W.camino[i * inc];
                
                trayectoria[i+1] = trayectoria[i] + mu(t_i, trayectoria[i]) * dt + sigma(t_i, trayectoria[i]) * dW + 0.5 * sigma(t_i, trayectoria[i]) * sigma_x(t_i, trayectoria[i]) * (dW*dW - dt);
            }
        }

        std::vector<std::vector<double>> solve_mc(
            double X0,
            double T,
            Func2D mu,
            Func2D sigma,
            Func2D sigma_x,
            const std::vector<BrownianPath>& W_batch) const {

        int pasos_trayectoria = static_cast<int>(trayectoria.size()) - 1;
        int n_realizaciones = static_cast<int>(W_batch.size());
        double dt = T / pasos_trayectoria;

        std::vector<std::vector<double>> trayectorias(
            n_realizaciones, std::vector<double>(pasos_trayectoria + 1));

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < n_realizaciones; ++k) {
            const auto& W = W_batch[k];
            int pasos_camino = static_cast<int>(W.camino.size()) - 1;
            int inc = pasos_camino / pasos_trayectoria;
            auto& trayectoria = trayectorias[k];
            trayectoria[0] = X0;

            for (int i = 0; i < pasos_trayectoria; ++i) {
                double t_i = i * dt;
                double dW = W.camino[(i + 1) * inc] - W.camino[i * inc];
                double x_i = trayectoria[i];
                double s_i = sigma(t_i, x_i);
                double sx_i = sigma_x(t_i, x_i);

                trayectoria[i + 1] = x_i
                    + mu(t_i, x_i) * dt
                    + s_i * dW
                    + 0.5 * s_i * sx_i * (dW * dW - dt);
            }
        }

        return trayectorias;
    }
};