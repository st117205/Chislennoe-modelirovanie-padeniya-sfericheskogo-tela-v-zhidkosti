#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double g = 9.8;

struct Params {
    double d;      // diameter, m
    double rho;    // body density, kg/m^3
    double rho_f;  // fluid density, kg/m^3
    double nu;     // kinematic viscosity, m^2/s
};

struct State {
    double v;
    double z;
};

struct Sample {
    double t;
    State s;
};

double drag_coefficient(double Re) {
    if (Re <= 1.0) {
        return 24.0 / Re;
    }
    if (Re < 400.0) {
        return 24.0 / std::pow(Re, 0.646);
    }
    if (Re < 3.0e5) {
        return 0.5;
    }
    if (Re < 2.0e6) {
        return 0.000366 * std::pow(Re, 0.4275);
    }
    return 0.18;
}

double drag_coefficient_derivative(double Re) {
    if (Re <= 1.0) {
        return -24.0 / (Re * Re);
    }
    if (Re < 400.0) {
        return -24.0 * 0.646 * std::pow(Re, -1.646);
    }
    if (Re < 3.0e5) {
        return 0.0;
    }
    if (Re < 2.0e6) {
        return 0.000366 * 0.4275 * std::pow(Re, -0.5725);
    }
    return 0.0;
}

double acceleration(double v, const Params& p) {
    const double alpha = 1.0 / (1.0 + 0.5 * p.rho_f / p.rho);
    const double beta = (1.0 - p.rho_f / p.rho) * g;
    const double gamma = 3.0 * p.rho_f / (4.0 * p.rho * p.d);

    if (v == 0.0) {
        return alpha * beta;
    }

    const double Re = std::abs(v) * p.d / p.nu;
    return alpha * (beta - gamma * v * std::abs(v) * drag_coefficient(Re));
}

double acceleration_derivative(double v, const Params& p) {
    const double alpha = 1.0 / (1.0 + 0.5 * p.rho_f / p.rho);
    const double gamma = 3.0 * p.rho_f / (4.0 * p.rho * p.d);

    if (v == 0.0) {
        return -alpha * gamma * (24.0 * p.nu / p.d);
    }

    const double Re = std::abs(v) * p.d / p.nu;
    const double cd = drag_coefficient(Re);
    const double cd_prime = drag_coefficient_derivative(Re);

    return -alpha * gamma *
           (2.0 * std::abs(v) * cd + v * v * cd_prime * p.d / p.nu);
}

State rhs(const State& s, const Params& p) {
    return {acceleration(s.v, p), s.v};
}

State rk4_step(const State& s, double h, const Params& p) {
    const State k1 = rhs(s, p);
    const State k2 = rhs({s.v + 0.5 * h * k1.v, s.z + 0.5 * h * k1.z}, p);
    const State k3 = rhs({s.v + 0.5 * h * k2.v, s.z + 0.5 * h * k2.z}, p);
    const State k4 = rhs({s.v + h * k3.v, s.z + h * k3.z}, p);

    return {s.v + h * (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v) / 6.0,
            s.z + h * (k1.z + 2.0 * k2.z + 2.0 * k3.z + k4.z) / 6.0};
}

State implicit_euler_step(const State& s, double h, const Params& p) {
    double v = s.v;

    for (int iteration = 0; iteration < 100; ++iteration) {
        const double residual = v - s.v - h * acceleration(v, p);
        const double derivative = 1.0 - h * acceleration_derivative(v, p);
        const double delta = -residual / derivative;

        v += delta;
        if (std::abs(delta) <= 1e-12 * std::max(1.0, std::abs(v))) {
            break;
        }
        if (iteration == 99) {
            throw std::runtime_error("Newton method did not converge");
        }
    }

    return {v, s.z + h * v};
}

std::vector<Sample> integrate_rk4(const Params& p, double h, double t_max) {
    const int steps = static_cast<int>(std::lround(t_max / h));
    State s{0.0, 0.0};

    std::vector<Sample> result;
    result.reserve(steps + 1);
    result.push_back({0.0, s});

    for (int i = 1; i <= steps; ++i) {
        s = rk4_step(s, h, p);
        result.push_back({i * h, s});
    }

    return result;
}

std::vector<Sample> integrate_implicit_euler(const Params& p, double h,
                                             double t_max) {
    const int steps = static_cast<int>(std::lround(t_max / h));
    State s{0.0, 0.0};

    std::vector<Sample> result;
    result.reserve(steps + 1);
    result.push_back({0.0, s});

    for (int i = 1; i <= steps; ++i) {
        s = implicit_euler_step(s, h, p);
        result.push_back({i * h, s});
    }

    return result;
}

void write_csv(const std::string& path, const std::vector<Sample>& data) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    out << "t,v,z\n" << std::setprecision(15);
    for (const Sample& sample : data) {
        out << sample.t << ',' << sample.s.v << ',' << sample.s.z << '\n';
    }
}

double analytical_terminal_velocity(const Params& p, double cd) {
    const double beta = (1.0 - p.rho_f / p.rho) * g;
    const double gamma = 3.0 * p.rho_f / (4.0 * p.rho * p.d);
    return std::sqrt(beta / (gamma * cd));
}

}  // namespace

int main() {
    try {
        std::filesystem::create_directories("results");

        const Params steel{0.01, 8000.0, 1.22, 1.49e-5};
        const std::vector<Sample> scenario1 = integrate_rk4(steel, 0.1, 10.0);
        write_csv("results/scenario1_rk4_h0.1.csv", scenario1);

        const double v1_end = scenario1.back().s.v;
        const double v_terminal = analytical_terminal_velocity(steel, 0.5);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Scenario 1 (RK4, h = 0.1 s)\n";
        std::cout << "  v(10) = " << v1_end << " m/s\n";
        std::cout << "  analytical terminal velocity (cd = 0.5) = "
                  << v_terminal << " m/s\n";
        std::cout << "  relative difference = "
                  << 100.0 * std::abs(v_terminal - v1_end) / v_terminal
                  << " %\n\n";

        const Params ball{0.036, 1.22, 1000.0, 1.0e-6};
        const std::vector<Sample> scenario2_rk4_h01 =
            integrate_rk4(ball, 0.1, 0.5);
        const std::vector<Sample> scenario2_rk4_h001 =
            integrate_rk4(ball, 0.01, 0.5);
        const std::vector<Sample> scenario2_implicit =
            integrate_implicit_euler(ball, 0.1, 0.5);

        write_csv("results/scenario2_rk4_h0.1.csv", scenario2_rk4_h01);
        write_csv("results/scenario2_rk4_h0.01.csv", scenario2_rk4_h001);
        write_csv("results/scenario2_implicit_euler_h0.1.csv",
                  scenario2_implicit);

        std::cout << "Scenario 2 (t = 0.5 s)\n";
        std::cout << "  RK4, h = 0.1 s:           v = "
                  << scenario2_rk4_h01.back().s.v << " m/s\n";
        std::cout << "  RK4, h = 0.01 s:          v = "
                  << scenario2_rk4_h001.back().s.v << " m/s\n";
        std::cout << "  implicit Euler, h = 0.1 s: v = "
                  << scenario2_implicit.back().s.v << " m/s\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }

    return 0;
}
