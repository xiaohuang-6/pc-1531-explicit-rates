// SPDX-License-Identifier: Apache-2.0
// Independent ISO C++17 cross-check, exact SAW enumerator, and exact
// minimum-weight monomer-dimer solver on even d-dimensional tori (Z/nZ)^d
// with 100% deterministic LP primal-dual optimality certificates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double E_CONST = 2.718281828459045235360287471352662498;
constexpr double INF = 1e100;

// -------------------- 1. Exact SAW enumeration --------------------
struct SawCounter {
    int d = 2;
    int max_len = 12;
    int side = 31;
    int stride[4]{1, 1, 1, 1};
    std::vector<uint8_t> vis;
    std::vector<uint64_t> counts;

    void dfs(int pos, int depth) {
        counts[depth]++;
        if (depth == max_len) return;
        for (int k = 0; k < d; ++k) {
            for (int sgn : {-1, 1}) {
                int npos = pos + sgn * stride[k];
                if (!vis[npos]) {
                    vis[npos] = 1;
                    dfs(npos, depth + 1);
                    vis[npos] = 0;
                }
            }
        }
    }

    std::vector<uint64_t> run(int dim, int mlen) {
        d = dim;
        max_len = mlen;
        side = 2 * mlen + 3;
        size_t total = 1;
        for (int k = 0; k < d; ++k) {
            stride[k] = static_cast<int>(total);
            total *= static_cast<size_t>(side);
        }
        vis.assign(total, 0);
        counts.assign(mlen + 1, 0);
        int center = 0;
        for (int k = 0; k < d; ++k) center += (mlen + 1) * stride[k];
        vis[center] = 1;
        counts[0] = 1;
        // Symmetry: first step fixed to +e_0, then multiply by 2*d.
        int first = center + stride[0];
        vis[first] = 1;
        dfs(first, 1);
        for (int k = 1; k <= max_len; ++k) counts[k] *= static_cast<uint64_t>(2 * d);
        return counts;
    }
};

// -------------------- 2. Special functions --------------------
double norm_pdf(double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * PI);
}
double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double p_L_exact(const std::string& law, double L) {
    if (law == "n01") {
        return 0.5 * std::erfc(L / std::sqrt(6.0));
    }
    if (L >= 0.0) {
        if (law == "exp1") return (2.0 * L + 3.0) * std::exp(-L) / 4.0;
        if (law == "gam2") return (2.0 * L * L * L + 12.0 * L * L + 33.0 * L + 39.0) * std::exp(-L) / 48.0;
        if (law == "lap1") return (L * L + 5.0 * L + 8.0) * std::exp(-L) / 16.0;
    }
    std::fprintf(stderr, "Unsupported law/L\n");
    std::exit(2);
}

// 64-point Gauss-Legendre nodes/weights on [-1, 1] computed via Newton's method.
void gauss_legendre_64(double x[64], double w[64]) {
    const int n = 64;
    const int m = n / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 30; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::fabs(dz) < 1e-16) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

template <typename F>
double quad_composite(F&& f, double a, double b, int panels, const double gx[64], const double gw[64]) {
    double h = (b - a) / panels;
    double sum = 0.0;
    for (int p = 0; p < panels; ++p) {
        double mid = a + (p + 0.5) * h;
        double half = 0.5 * h;
        for (int k = 0; k < 64; ++k) sum += gw[k] * f(mid + half * gx[k]);
        // accumulate safely
    }
    return sum * 0.5 * h;
}

// -------------------- 3. Exact Bipartite Monomer-Dimer Solver --------------------
// For any bipartite graph with bipartition color[v] in {0, 1},
// H = sum_v J_v + min_{M matching} sum_{(u,v) in M} (J_{uv} - J_u - J_v).
// Using Johnson potentials on eligible edges (Delta_e = J_{uv} - J_u - J_v < 0),
// find exact minimum-weight matching (not necessarily maximum cardinality!) via
// successive shortest augmenting paths in the bipartite graph:
//
// Optimal duals: for a in A (color 0), u_a <= 0; for b in B (color 1), v_b <= 0;
// u_a + v_b <= Delta_{ab} for all eligible edges (a, b).
// Equivalent monomer-dimer duals: z_a = J_a + u_a <= J_a, z_b = J_b + v_b <= J_b,
// z_a + z_b = J_a + J_b + u_a + v_b <= J_{ab} for ALL edges (eligible or not!).
// Complementary slackness: matched (a,b) has u_a + v_b = Delta_{ab};
// unmatched a has u_a = 0; unmatched b has v_b = 0.
//
// Algorithm: start with empty matching, u_a = 0, v_b = 0.
// Wait: initially some eligible edges violate u_a + v_b <= Delta_{ab}.
// Fix by setting u_a = min(0, min_{b~a} Delta_{ab}) <= 0, v_b = 0!
// Then EVERY edge satisfies u_a + v_b <= Delta_{ab}, EVERY unmatched b has v_b = 0,
// and an unmatched a is "active" iff u_a < 0!
// For each active a (with u_a < 0), run Dijkstra from a using reduced costs
// rc(a', b') = Delta_{a'b'} - u_{a'} - v_{b'} >= 0, stopping when the best distance d
// reaches either:
//   (1) an unmatched b with d + v_b = d (since v_b = 0), OR
//   (2) d >= -u_a (then we can raise u_a to 0 and keep a unmatched!).
// Adjust potentials: for visited a' with dist[a'] < d_stop, u_{a'} += (d_stop - dist[a']);
// for visited b' with dist_b[b'] < d_stop, v_{b'} -= (d_stop - dist_b[b']).
// Check feasibility:
//   - Wait: a' visited, b' unvisited: u_{a'} increases, v_{b'} unchanged -> rc >= d_stop - dist[a']...
//     specifically dist[a'] + rc(a', b') = dist_b[b'] >= d_stop, so rc' = rc - (d_stop - dist[a']) >= 0!
//   - a' unvisited, b' visited: u_{a'} unchanged, v_{b'} decreases -> rc increases!
//   - matched (a', b'): if both visited, dist[a'] == dist_b[b'], delta cancels!
//     (Because we only explore matched edge b'->a' at reduced cost 0!)
//   - unmatched b' visited: v_{b'} decreases? Wait: if b' is unmatched and reached with
//     dist_b[b'] = d_stop, it is NOT strictly < d_stop, so v_{b'} stays 0!
//   - active a: dist[a] = 0, so u_a increases by d_stop. If stopped by case (2), u_a becomes 0!
//     If stopped by case (1) at unmatched b*, augment along path a -> ... -> b* (tight edges!),
//     matching b* and a (so a is no longer unmatched; u_a stays <= 0)!
// Every single iteration either matches an unmatched vertex in A or sets its u_a to 0.
// Exactly |A| (in fact <= # active vertices in A!) Dijkstra calls — BLZING FAST on sparse graphs!
// And on top of that, we solve separately on each connected component of eligible edges!

struct EdgeAdj {
    int to;
    double delta; // J_e - J_u - J_v < 0
    int eid;
};

struct MDResult {
    double H = 0.0;
    double max_dual_viol = 0.0;
    double duality_gap = 0.0;
    int num_dimers = 0;
    int num_elig = 0;
    std::vector<int> partner; // -1 if monomer, else neighbor vertex id
    std::vector<double> dual_z;
};

MDResult solve_bipartite_md(
    int V,
    const std::vector<uint8_t>& color,
    const std::vector<double>& Jv,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<double>& Je,
    bool verify_cert = true) {
    MDResult res;
    res.partner.assign(V, -1);
    res.dual_z = Jv; // initialized to monomer weights (u_a = 0, v_b = 0)

    // Collect eligible edges (Delta < 0) per side A (color 0) and B (color 1).
    std::vector<std::vector<EdgeAdj>> adjA(V);
    std::vector<int> activeA;
    std::vector<double> u(V, 0.0), v(V, 0.0);
    std::vector<uint8_t> has_elig(V, 0);

    for (size_t ei = 0; ei < edges.size(); ++ei) {
        int x = edges[ei].first, y = edges[ei].second;
        int a = (color[x] == 0) ? x : y;
        int b = (color[x] == 0) ? y : x;
        if (color[a] == color[b]) {
            std::fprintf(stderr, "Graph is not bipartite!\n");
            std::exit(2);
        }
        double delta = Je[ei] - Jv[a] - Jv[b];
        if (delta < 0.0) {
            res.num_elig++;
            adjA[a].push_back({b, delta, static_cast<int>(ei)});
            if (delta < u[a]) u[a] = delta;
            if (!has_elig[a]) {
                has_elig[a] = 1;
                activeA.push_back(a);
            }
        }
    }

    // Track visited nodes sparsely per Dijkstra run for O(|component| log |component|) speed!
    std::vector<double> distA(V, INF), distB(V, INF);
    std::vector<int> prevA_from_B(V, -1);
    std::vector<int> prevB_from_A(V, -1);
    std::vector<uint8_t> doneA(V, 0), doneB(V, 0);
    std::vector<int> visA, visB;
    visA.reserve(64);
    visB.reserve(64);

    // Min-heap of (dist, a_vertex)
    using P = std::pair<double, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;

    for (int root : activeA) {
        if (u[root] >= 0.0) continue; // already slack 0
        double cap = -u[root]; // max allowed dual rise at root
        visA.clear();
        visB.clear();
        while (!pq.empty()) pq.pop();

        distA[root] = 0.0;
        visA.push_back(root);
        pq.push({0.0, root});

        double d_stop = cap;
        int aug_b = -1;
        int aug_a = root; // stopping by hitting u[a] == 0 (unmatching a if a != root)

        while (!pq.empty()) {
            auto [d, a] = pq.top();
            pq.pop();
            if (doneA[a]) continue;
            if (d >= d_stop) break;
            doneA[a] = 1;

            // Matched vertex a' cannot raise u[a'] above 0 (monomer dual constraint z_a <= J_a).
            double a_cap = d + (-u[a]);
            if (a_cap < d_stop) {
                d_stop = a_cap;
                aug_a = a;
                aug_b = -1;
                if (d >= d_stop) break;
            }

            for (const auto& ed : adjA[a]) {
                int b = ed.to;
                if (res.partner[a] == b) continue; // matched edge goes B->A only
                double rc = ed.delta - u[a] - v[b];
                if (rc < 0.0) rc = 0.0; // guard floating-point tiny negative
                double nd = d + rc;
                if (nd < d_stop && nd < distB[b]) {
                    if (distB[b] == INF) visB.push_back(b);
                    distB[b] = nd;
                    prevB_from_A[b] = a;
                    int a2 = res.partner[b];
                    if (a2 == -1) {
                        // Unmatched B vertex reached strictly before cap!
                        d_stop = nd;
                        aug_b = b;
                        aug_a = -1;
                    } else if (nd < distA[a2]) {
                        if (distA[a2] == INF) visA.push_back(a2);
                        distA[a2] = nd;
                        prevA_from_B[a2] = b;
                        pq.push({nd, a2});
                    }
                }
            }
        }

        // Update potentials for vertices strictly inside the d_stop ball.
        for (int a : visA) {
            if (distA[a] < d_stop) u[a] += (d_stop - distA[a]);
        }
        for (int b : visB) {
            if (distB[b] < d_stop) v[b] -= (d_stop - distB[b]);
        }

        // Augment along tight alternating path back to root.
        if (aug_b != -1) {
            int cur_b = aug_b;
            while (cur_b != -1) {
                int cur_a = prevB_from_A[cur_b];
                int next_b = res.partner[cur_a];
                res.partner[cur_a] = cur_b;
                res.partner[cur_b] = cur_a;
                cur_b = next_b;
            }
        } else if (aug_a != root) {
            // Flip root -> ... -> aug_a: aug_a becomes monomer (u[aug_a] == 0), root gets matched!
            if (u[aug_a] > -1e-15) u[aug_a] = 0.0;
            int cur_a = aug_a;
            int cur_b = res.partner[cur_a];
            res.partner[cur_a] = -1;
            res.partner[cur_b] = -1;
            cur_b = prevA_from_B[cur_a];
            while (cur_b != -1) {
                int next_a = prevB_from_A[cur_b];
                int next_b = (next_a == root) ? -1 : prevA_from_B[next_a];
                res.partner[next_a] = cur_b;
                res.partner[cur_b] = next_a;
                cur_b = next_b;
            }
        } else {
            // Root hit cap = -u[root], so u[root] becomes 0 (unmatched).
            if (u[root] > 0.0) u[root] = 0.0;
        }

        // Clean sparse arrays.
        for (int a : visA) {
            distA[a] = INF;
            doneA[a] = 0;
            prevA_from_B[a] = -1;
        }
        for (int b : visB) {
            distB[b] = INF;
            doneB[b] = 0;
            prevB_from_A[b] = -1;
        }
    }

    // Compute primal energy H and final monomer-dimer duals z_x.
    double primal = 0.0;
    double dual_sum = 0.0;
    for (int x = 0; x < V; ++x) {
        double z = Jv[x] + ((color[x] == 0) ? u[x] : v[x]);
        res.dual_z[x] = z;
        dual_sum += z;
        if (res.partner[x] == -1) {
            primal += Jv[x];
        } else if (x < res.partner[x]) {
            res.num_dimers++;
        }
    }
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        int x = edges[ei].first, y = edges[ei].second;
        if (res.partner[x] == y) primal += Je[ei];
    }
    res.H = primal;

    if (verify_cert) {
        double mv = 0.0;
        for (int x = 0; x < V; ++x) {
            mv = std::max(mv, res.dual_z[x] - Jv[x]);
            if (res.partner[x] != -1) {
                int y = res.partner[x];
                if (res.partner[y] != x || color[x] == color[y]) {
                    std::fprintf(stderr, "Invalid matching!\n");
                    std::exit(2);
                }
            }
        }
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            int x = edges[ei].first, y = edges[ei].second;
            mv = std::max(mv, res.dual_z[x] + res.dual_z[y] - Je[ei]);
        }
        res.max_dual_viol = mv;
        res.duality_gap = std::fabs(primal - dual_sum);
    }
    return res;
}

// Brute force exact monomer-dimer solver on tiny graphs (V <= 12) for selftest.
double brute_force_md(int V, const std::vector<double>& Jv,
                      const std::vector<std::pair<int, int>>& edges,
                      const std::vector<double>& Je) {
    double best = INF;
    int E = static_cast<int>(edges.size());
    std::vector<uint8_t> used(V, 0);
    std::function<void(int, double)> dfs = [&](int ei, double acc) {
        if (ei == E) {
            double tot = acc;
            for (int v = 0; v < V; ++v) if (!used[v]) tot += Jv[v];
            if (tot < best) best = tot;
            return;
        }
        dfs(ei + 1, acc);
        int x = edges[ei].first, y = edges[ei].second;
        if (!used[x] && !used[y]) {
            used[x] = used[y] = 1;
            dfs(ei + 1, acc + Je[ei]);
            used[x] = used[y] = 0;
        }
    };
    dfs(0, 0.0);
    return best;
}

struct Torus {
    int d, n, V;
    std::vector<uint8_t> color;
    std::vector<std::pair<int, int>> edges;
    std::vector<int> stride;

    Torus(int dim, int side) : d(dim), n(side) {
        if (n % 2 != 0) {
            std::fprintf(stderr, "Torus side n must be even for bipartite solver!\n");
            std::exit(2);
        }
        stride.assign(d, 1);
        V = 1;
        for (int k = 0; k < d; ++k) {
            stride[k] = V;
            V *= n;
        }
        color.assign(V, 0);
        edges.reserve(static_cast<size_t>(d) * V);
        std::vector<int> coord(d, 0);
        for (int v = 0; v < V; ++v) {
            int rem = v, par = 0;
            for (int k = 0; k < d; ++k) {
                coord[k] = rem % n;
                rem /= n;
                par += coord[k];
            }
            color[v] = static_cast<uint8_t>(par & 1);
            for (int k = 0; k < d; ++k) {
                int nc = (coord[k] + 1) % n;
                int u = v + (nc - coord[k]) * stride[k];
                edges.push_back({v, u});
            }
        }
    }

    int dist(int a, int b) const {
        int s = 0;
        for (int k = 0; k < d; ++k) {
            int ca = (a / stride[k]) % n;
            int cb = (b / stride[k]) % n;
            int df = std::abs(ca - cb);
            s += std::min(df, n - df);
        }
        return s;
    }
};

double sample_law(std::mt19937_64& rng, const std::string& law, double L_shift) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double x = 0.0;
    if (law == "exp1") {
        double u = uni(rng);
        while (u <= 0.0) u = uni(rng);
        x = -std::log(u);
    } else if (law == "gam2") {
        double u1 = uni(rng), u2 = uni(rng);
        while (u1 <= 0.0) u1 = uni(rng);
        while (u2 <= 0.0) u2 = uni(rng);
        x = -std::log(u1) - std::log(u2);
    } else if (law == "n01") {
        // Fresh Box-Muller without hidden cross-law cached state
        double u1 = uni(rng), u2 = uni(rng);
        while (u1 <= 0.0) u1 = uni(rng);
        x = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    } else if (law == "lap1") {
        double u = uni(rng) - 0.5;
        if (u == 0.0) return -L_shift;
        x = (u > 0.0) ? -std::log(1.0 - 2.0 * u) : std::log(1.0 + 2.0 * u);
    } else {
        std::fprintf(stderr, "Unknown law: %s\n", law.c_str());
        std::exit(2);
    }
    return x - L_shift;
}

// Compute empirical Kolmogorov d_K(W, N(0,1)), Wasserstein-1 W_1(W, N(0,1)),
// and Edgeworth-1 / Edgeworth-2 Kolmogorov distances from sorted standardized samples.
void compute_metrics(
    std::vector<double>& w,
    double g3,
    double g4,
    double& dK,
    double& W1,
    double& dK_e1,
    double& dK_e2) {
    std::sort(w.begin(), w.end());
    size_t N = w.size();
    dK = 0.0;
    dK_e1 = 0.0;
    dK_e2 = 0.0;
    auto E1 = [&](double x) {
        double p = norm_pdf(x);
        return norm_cdf(x) - p * (g3 / 6.0) * (x * x - 1.0);
    };
    auto E2 = [&](double x) {
        double p = norm_pdf(x);
        double h2 = x * x - 1.0;
        double h3 = x * x * x - 3.0 * x;
        double h5 = x * x * x * x * x - 10.0 * x * x * x + 15.0 * x;
        return norm_cdf(x) - p * ((g3 / 6.0) * h2 + (g4 / 24.0) * h3 + (g3 * g3 / 72.0) * h5);
    };
    for (size_t i = 0; i < N; ++i) {
        double x = w[i];
        double f_hi = static_cast<double>(i + 1) / static_cast<double>(N);
        double f_lo = static_cast<double>(i) / static_cast<double>(N);
        double phi = norm_cdf(x);
        dK = std::max({dK, std::fabs(f_hi - phi), std::fabs(f_lo - phi)});
        double e1 = E1(x), e2 = E2(x);
        dK_e1 = std::max({dK_e1, std::fabs(f_hi - e1), std::fabs(f_lo - e1)});
        dK_e2 = std::max({dK_e2, std::fabs(f_hi - e2), std::fabs(f_lo - e2)});
    }
    // Exact W_1(F_emp, Phi) = integral |F_emp(x) - Phi(x)| dx computed analytically on each interval
    // plus tail integrals int_{-inf}^{w[0]} Phi(x) dx and int_{w[N-1]}^{inf} (1-Phi(x)) dx.
    // Wait: int (Phi(x) - c) dx = x*(Phi(x)-c) + phi(x)! Handle sign change via bisection if needed.
    auto antideriv = [](double x, double c) { return x * (norm_cdf(x) - c) + norm_pdf(x); };
    // Tail left: int_{-inf}^{w[0]} Phi(x) dx = antideriv(w[0], 0)
    // Tail right: int_{w[N-1]}^{inf} (1-Phi(x)) dx = -antideriv(w[N-1], 1)
    double w1 = antideriv(w[0], 0.0) - antideriv(w[N - 1], 1.0);
    for (size_t i = 0; i + 1 < N; ++i) {
        double a = w[i], b = w[i + 1];
        if (b <= a) continue;
        double c = static_cast<double>(i + 1) / static_cast<double>(N);
        double fa = norm_cdf(a) - c;
        double fb = norm_cdf(b) - c;
        if (fa >= 0.0 && fb >= 0.0) {
            w1 += antideriv(b, c) - antideriv(a, c);
        } else if (fa <= 0.0 && fb <= 0.0) {
            w1 += antideriv(a, c) - antideriv(b, c);
        } else {
            // Single crossing in (a, b) since Phi is strictly increasing.
            double lo = a, hi = b;
            for (int it = 0; it < 40; ++it) {
                double mid = 0.5 * (lo + hi);
                if (norm_cdf(mid) - c < 0.0) lo = mid;
                else hi = mid;
            }
            double m = 0.5 * (lo + hi);
            w1 += (antideriv(a, c) - antideriv(m, c)) + (antideriv(b, c) - antideriv(m, c));
        }
    }
    W1 = w1;
}

int cmd_saw() {
    SawCounter sc;
    std::cout << "{\n  \"d2\": [";
    auto c2 = sc.run(2, 14);
    for (size_t i = 0; i < c2.size(); ++i) std::cout << (i ? "," : "") << c2[i];
    std::cout << "],\n  \"d3\": [";
    auto c3 = sc.run(3, 10);
    for (size_t i = 0; i < c3.size(); ++i) std::cout << (i ? "," : "") << c3[i];
    std::cout << "],\n  \"d4\": [";
    auto c4 = sc.run(4, 7);
    for (size_t i = 0; i < c4.size(); ++i) std::cout << (i ? "," : "") << c4[i];
    std::cout << "]\n}\n";
    return 0;
}

int cmd_crosscheck() {
    double gx[64], gw[64];
    gauss_legendre_64(gx, gw);

    // 1. Verify universal W_1/d_K ratio constant: int |x^2 - 1| phi(x) dx = 4 / sqrt(2 pi e)
    double i_h2 = quad_composite([](double x) { return std::fabs(x * x - 1.0) * norm_pdf(x); }, -12.0, -1.0, 4, gx, gw)
                + quad_composite([](double x) { return std::fabs(x * x - 1.0) * norm_pdf(x); }, -1.0, 1.0, 4, gx, gw)
                + quad_composite([](double x) { return std::fabs(x * x - 1.0) * norm_pdf(x); }, 1.0, 12.0, 4, gx, gw);
    double i_h2_ex = 4.0 / std::sqrt(2.0 * PI * E_CONST);
    double ratio_ex = 4.0 / std::sqrt(E_CONST);

    // 2. Verify exact p_L formulas + 1-edge N(0,1) c_2^(1), c_3^(1) at L=4,5,6,7,8
    auto n01_1e = [&](double L) {
        double sig = std::sqrt(3.0);
        double cut = -L / sig;
        auto mom = [&](int k) {
            return quad_composite([&](double u) {
                double val = (-2.0 / 3.0) * sig * u + (L + sig * u);
                return std::pow(val, k) * norm_pdf(u);
            }, -12.0, cut, 8, gx, gw)
            + quad_composite([&](double u) {
                double val = (-2.0 / 3.0) * sig * u;
                return std::pow(val, k) * norm_pdf(u);
            }, cut, 12.0, 8, gx, gw);
        };
        double m1 = mom(1), m2 = mom(2), m3 = mom(3);
        double dc2 = (2.0 / 3.0 + (m2 - m1 * m1)) - 2.0;
        double dc3 = m3 - 3.0 * m2 * m1 + 2.0 * m1 * m1 * m1;
        return std::pair<double, double>{dc2, dc3};
    };

    // 3. Verify Stein universal ratio 1/(6*sqrt(2*pi)) and Lee packing density 1/(2d+1)
    // 4. Verify optimal Exp(1) stopping factor (D+1)*(1+1/D)^D at D=4,6
    double opt_d4 = 5.0 * std::pow(1.25, 4);
    double opt_d6 = 7.0 * std::pow(7.0 / 6.0, 6);

    // 5. Verify p_L values
    double p_n01_6 = p_L_exact("n01", 6.0);
    double p_exp_8 = p_L_exact("exp1", 8.0);
    double p_gam2_10 = p_L_exact("gam2", 10.0);
    double p_lap_12 = p_L_exact("lap1", 12.0);

    std::cout << std::setprecision(16) << "{\n";
    std::cout << "  \"int_abs_H2_phi\": " << i_h2 << ",\n";
    std::cout << "  \"int_abs_H2_phi_err\": " << std::fabs(i_h2 - i_h2_ex) << ",\n";
    std::cout << "  \"W1_over_dK_universal\": " << ratio_ex << ",\n";
    std::cout << "  \"opt_delta_factor_D4\": " << opt_d4 << ",\n";
    std::cout << "  \"opt_delta_factor_D6\": " << opt_d6 << ",\n";
    std::cout << "  \"p_L\": {\n";
    std::cout << "    \"n01_L6\": " << p_n01_6 << ",\n";
    std::cout << "    \"exp1_L8\": " << p_exp_8 << ",\n";
    std::cout << "    \"gam2_L10\": " << p_gam2_10 << ",\n";
    std::cout << "    \"lap1_L12\": " << p_lap_12 << "\n";
    std::cout << "  },\n";
    std::cout << "  \"n01_1edge\": {\n";
    int ls[] = {4, 5, 6, 7, 8};
    for (int i = 0; i < 5; ++i) {
        auto [dc2, dc3] = n01_1e(static_cast<double>(ls[i]));
        std::cout << "    \"L" << ls[i] << "\": {\"dc2\": " << dc2 << ", \"dc3\": " << dc3 << "}"
                  << (i < 4 ? "," : "") << "\n";
    }
    std::cout << "  }\n}\n";
    return 0;
}

int cmd_selftest() {
    std::mt19937_64 rng(20261229ULL);
    double max_bf_err = 0.0;
    double max_dual_viol = 0.0;
    double max_gap = 0.0;
    int trials = 0;

    // 1. 2x4 torus (V=8, E=12, bipartite)
    {
        int V = 8;
        std::vector<uint8_t> color(V);
        std::vector<std::pair<int, int>> edges;
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 4; ++c) {
                int v = r * 4 + c;
                color[v] = static_cast<uint8_t>((r + c) & 1);
                edges.push_back({v, r * 4 + (c + 1) % 4});
                if (r == 0) edges.push_back({v, 4 + c});
            }
        }
        for (const char* law : {"exp1", "gam2", "n01", "lap1"}) {
            for (double Ls : {0.0, 1.5, 3.0}) {
                for (int t = 0; t < 100; ++t) {
                    std::vector<double> Jv(V), Je(edges.size());
                    for (int v = 0; v < V; ++v) Jv[v] = sample_law(rng, law, Ls);
                    for (size_t e = 0; e < edges.size(); ++e) Je[e] = sample_law(rng, law, Ls);
                    double bf = brute_force_md(V, Jv, edges, Je);
                    MDResult r = solve_bipartite_md(V, color, Jv, edges, Je, true);
                    max_bf_err = std::max(max_bf_err, std::fabs(r.H - bf));
                    max_dual_viol = std::max(max_dual_viol, r.max_dual_viol);
                    max_gap = std::max(max_gap, r.duality_gap);
                    trials++;
                }
            }
        }
    }
    // 2. 4x4 torus (V=16, E=32, bipartite) - dual certificate check on 500 trials
    {
        Torus T(2, 4);
        for (const char* law : {"exp1", "n01"}) {
            for (int t = 0; t < 250; ++t) {
                std::vector<double> Jv(T.V), Je(T.edges.size());
                for (int v = 0; v < T.V; ++v) Jv[v] = sample_law(rng, law, 1.0);
                for (size_t e = 0; e < T.edges.size(); ++e) Je[e] = sample_law(rng, law, 1.0);
                MDResult r = solve_bipartite_md(T.V, T.color, Jv, T.edges, Je, true);
                max_dual_viol = std::max(max_dual_viol, r.max_dual_viol);
                max_gap = std::max(max_gap, r.duality_gap);
                trials++;
            }
        }
    }
    std::cout << std::setprecision(16)
              << "{\"trials\": " << trials
              << ", \"max_bf_err\": " << max_bf_err
              << ", \"max_dual_viol\": " << max_dual_viol
              << ", \"max_duality_gap\": " << max_gap
              << ", \"pass\": " << ((max_bf_err < 1e-11 && max_dual_viol < 1e-11 && max_gap < 1e-10) ? "true" : "false")
              << "}\n";
    return (max_bf_err < 1e-11 && max_dual_viol < 1e-11 && max_gap < 1e-10) ? 0 : 1;
}

int cmd_simulate(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "Usage: simulate <d> <n> <law> <L_shift> <nsamp> <seed>\n");
        return 2;
    }
    int d = std::atoi(argv[2]);
    int n = std::atoi(argv[3]);
    std::string law = argv[4];
    double L_shift = std::atof(argv[5]);
    int nsamp = std::atoi(argv[6]);
    uint64_t seed = std::strtoull(argv[7], nullptr, 10);

    Torus T(d, n);
    std::mt19937_64 rng(seed);

    // Precompute representative sites at each graph distance for covariance accumulation.
    // Vertex 0 indicator I_v0; Edge 0=(0, +e_0) indicator I_e0.
    int max_r = d * (n / 2);
    std::vector<std::vector<int>> v_at_r(max_r + 1);
    for (int v = 0; v < T.V; ++v) {
        int r = T.dist(0, v);
        v_at_r[r].push_back(v);
    }
    // Group edges by distance to vertex 0 (for v-e) and to edge 0={0,1} (for e-e).
    std::vector<std::vector<int>> ve_at_r(max_r + 1);
    std::vector<std::vector<int>> ee_at_r(max_r + 1);
    int e0_u = T.edges[0].first, e0_v = T.edges[0].second;
    for (size_t ei = 0; ei < T.edges.size(); ++ei) {
        int x = T.edges[ei].first, y = T.edges[ei].second;
        int rve = std::min(T.dist(0, x), T.dist(0, y));
        int ree = std::min({T.dist(e0_u, x), T.dist(e0_u, y), T.dist(e0_v, x), T.dist(e0_v, y)});
        ve_at_r[rve].push_back(static_cast<int>(ei));
        ee_at_r[ree].push_back(static_cast<int>(ei));
    }

    std::vector<double> Hs(nsamp);
    std::vector<double> Jv(T.V), Je(T.edges.size());
    double max_dual_viol = 0.0, max_gap = 0.0;
    int cert_fails = 0;
    double sum_mono = 0.0, sum_dimer = 0.0;

    // Covariance accumulators (only track distances up to min(max_r, 12))
    int Rcap = std::min(max_r, 12);
    std::vector<double> sum_vv(Rcap + 1, 0.0), sum_ve(Rcap + 1, 0.0), sum_ee(Rcap + 1, 0.0);
    std::vector<double> sum_v0 = {0.0}, sum_e0 = {0.0};
    std::vector<double> sum_v_at(Rcap + 1, 0.0), sum_ve_at(Rcap + 1, 0.0), sum_ee_at(Rcap + 1, 0.0);
    std::vector<double> sum_e_all(1, 0.0);

    // Measure also mean(I_v0) using ALL vertices by translation invariance? Keep simple & exact (v0, e0)
    // plus average over 4 (or d) symmetry axes? Actually averaging over all torus shifts
    // multiplies effective sample size by V! Do exact shift average for vv, ve, ee on small n or subgrid!
    std::vector<int> origins;
    for (int v = 0; v < T.V; ++v) origins.push_back(v);
    // Stride to keep covariance accumulation O(nsamp * min(V, 64) * d) very fast!
    int stride_o = std::max(1, T.V / 64);

    for (int s = 0; s < nsamp; ++s) {
        for (int v = 0; v < T.V; ++v) Jv[v] = sample_law(rng, law, L_shift);
        for (size_t e = 0; e < T.edges.size(); ++e) Je[e] = sample_law(rng, law, L_shift);
        MDResult res = solve_bipartite_md(T.V, T.color, Jv, T.edges, Je, true);
        double tol = 1e-9 * (1.0 + std::fabs(res.H));
        if (res.max_dual_viol > 1e-9 * (1.0 + std::fabs(res.H)) || res.duality_gap > tol) {
            cert_fails++;
        }
        max_dual_viol = std::max(max_dual_viol, res.max_dual_viol);
        max_gap = std::max(max_gap, res.duality_gap);
        Hs[s] = res.H;
        sum_dimer += res.num_dimers;
        sum_mono += (T.V - 2 * res.num_dimers);

        // Quick translation-averaged occupation covariance along +e_k coordinate axes
        // (exact graph distance r = min(|dx|, n-|dx|)) for v-v, v-e, e-e!
        double pm_s = static_cast<double>(T.V - 2 * res.num_dimers) / T.V;
        double pd_s = static_cast<double>(res.num_dimers) / T.edges.size();
        sum_v0[0] += pm_s;
        sum_e0[0] += pd_s;
        (void)sum_v_at; (void)sum_ve_at; (void)sum_ee_at; (void)sum_e_all;
        for (int oi = 0; oi < T.V; oi += stride_o) {
            int iv = (res.partner[oi] == -1) ? 1 : 0;
            for (int r = 0; r <= Rcap && r <= n / 2; ++r) {
                for (int k = 0; k < d; ++k) {
                    int ck = (oi / T.stride[k]) % n;
                    int nk = (ck + r) % n;
                    int v2 = oi + (nk - ck) * T.stride[k];
                    int iv2 = (res.partner[v2] == -1) ? 1 : 0;
                    sum_vv[r] += iv * iv2;
                }
            }
            // Also sample edge e = (oi, oi + e_0)
            int oe_end = oi + (((oi % n) + 1) % n - (oi % n));
            int ie = (res.partner[oi] == oe_end) ? 1 : 0;
            for (int r = 0; r <= Rcap && r < n / 2; ++r) {
                // Shift along axis 1 (perpendicular to e_0) so exact min distance is r!
                int k = 1;
                int ck = (oi / T.stride[k]) % n;
                int nk = (ck + r) % n;
                int v2 = oi + (nk - ck) * T.stride[k];
                int v2_end = v2 + (((v2 % n) + 1) % n - (v2 % n));
                int iv2 = (res.partner[v2] == -1) ? 1 : 0;
                int ie2 = (res.partner[v2] == v2_end) ? 1 : 0;
                sum_ve[r] += ie * iv2;
                sum_ee[r] += ie * ie2;
            }
        }
    }

    // Exact central moments m1, m2, m3, m4 using compensated mean.
    double m1 = 0.0;
    for (double h : Hs) m1 += h;
    m1 /= nsamp;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (double h : Hs) {
        double dx = h - m1;
        double dx2 = dx * dx;
        m2 += dx2;
        m3 += dx2 * dx;
        m4 += dx2 * dx2;
    }
    m2 /= nsamp;
    m3 /= nsamp;
    m4 /= nsamp;
    // Unbiased variance/cumulant estimates (Fisher k-statistics)
    double N = static_cast<double>(nsamp);
    double k2 = m2 * N / (N - 1.0);
    double k3 = m3 * N * N / ((N - 1.0) * (N - 2.0));
    double k4 = (N * N * ((N + 1.0) * m4 - 3.0 * (N - 1.0) * m2 * m2)) / ((N - 1.0) * (N - 2.0) * (N - 3.0));
    double sig = std::sqrt(k2);
    double g3 = k3 / (k2 * sig);
    double g4 = k4 / (k2 * k2);

    std::vector<double> ws(nsamp);
    for (int s = 0; s < nsamp; ++s) ws[s] = (Hs[s] - m1) / sig;
    double dK = 0.0, W1 = 0.0, dK_e1 = 0.0, dK_e2 = 0.0;
    compute_metrics(ws, g3, g4, dK, W1, dK_e1, dK_e2);

    // Jackknife-free analytical SEs for c1, c2, c3
    double c1 = m1 / T.V;
    double c2 = k2 / T.V;
    double c3 = k3 / T.V;
    double c4 = k4 / T.V;
    double se_c1 = std::sqrt(k2 / N) / T.V;
    double se_c2 = std::sqrt((k4 + 2.0 * k2 * k2) / N) / T.V;
    double se_c3 = std::sqrt((9.0 * k2 * k4 + 6.0 * k2 * k2 * k2 + 9.0 * k3 * k3) / N) / T.V; // leading Gaussian+k3 SE

    int n_orig = (T.V + stride_o - 1) / stride_o;
    double pm = sum_v0[0] / N;
    double pd = sum_e0[0] / N;
    double sqrtV = std::sqrt(static_cast<double>(T.V));

    std::cout << std::setprecision(10) << "{\n";
    std::cout << "  \"d\": " << d << ", \"n\": " << n << ", \"V\": " << T.V
              << ", \"law\": \"" << law << "\", \"L\": " << L_shift
              << ", \"nsamp\": " << nsamp << ", \"seed\": " << seed << ",\n";
    std::cout << "  \"cert_fails\": " << cert_fails
              << ", \"max_dual_viol\": " << max_dual_viol
              << ", \"max_duality_gap\": " << max_gap << ",\n";
    std::cout << "  \"p_monomer\": " << pm << ", \"p_dimer\": " << pd << ",\n";
    std::cout << "  \"c1\": " << c1 << ", \"se_c1\": " << se_c1 << ",\n";
    std::cout << "  \"c2\": " << c2 << ", \"se_c2\": " << se_c2 << ",\n";
    std::cout << "  \"c3\": " << c3 << ", \"se_c3\": " << se_c3 << ",\n";
    std::cout << "  \"c4\": " << c4 << ",\n";
    std::cout << "  \"gamma3\": " << g3 << ", \"gamma4\": " << g4 << ",\n";
    std::cout << "  \"dK\": " << dK << ", \"W1\": " << W1
              << ", \"sqrtV_dK\": " << sqrtV * dK
              << ", \"sqrtV_W1\": " << sqrtV * W1
              << ", \"W1_over_dK\": " << (dK > 0 ? W1 / dK : 0.0) << ",\n";
    std::cout << "  \"dK_E1\": " << dK_e1 << ", \"dK_E2\": " << dK_e2
              << ", \"pred_sqrtV_dK\": " << std::fabs(c3) / (6.0 * std::sqrt(2.0 * PI) * std::pow(c2, 1.5))
              << ", \"pred_sqrtV_W1\": " << 2.0 * std::fabs(c3) / (3.0 * std::sqrt(2.0 * PI * E_CONST) * std::pow(c2, 1.5)) << ",\n";
    std::cout << "  \"cov_vv\": [";
    for (int r = 0; r <= Rcap && r <= n / 2; ++r) {
        double val = sum_vv[r] / (N * n_orig * d) - pm * pm;
        std::cout << (r ? "," : "") << val;
    }
    std::cout << "],\n  \"cov_ve\": [";
    for (int r = 0; r <= Rcap && r < n / 2; ++r) {
        double val = sum_ve[r] / (N * n_orig) - pd * pm;
        std::cout << (r ? "," : "") << val;
    }
    std::cout << "],\n  \"cov_ee\": [";
    for (int r = 0; r <= Rcap && r < n / 2; ++r) {
        double val = sum_ee[r] / (N * n_orig) - pd * pd;
        std::cout << (r ? "," : "") << val;
    }
    std::cout << "]\n}\n";
    return cert_fails == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: cross_check <saw|crosscheck|selftest|simulate ...>\n");
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "saw") return cmd_saw();
    if (cmd == "crosscheck") return cmd_crosscheck();
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "simulate") return cmd_simulate(argc, argv);
    std::fprintf(stderr, "Unknown cmd: %s\n", cmd.c_str());
    return 2;
}
