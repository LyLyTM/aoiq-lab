import unittest
from fractions import Fraction as F

from aoiq_lab.core import *


class TestThreeRoutes(unittest.TestCase):
    CASES = [
        (dist({1: F(1, 2), 2: F(1, 2)}), dist({1: F(1, 3), 3: F(2, 3)})),
        (dist({2: F(1, 2), 4: F(1, 2)}), dist({1: F(1, 2), 2: F(1, 2)})),
        (dist({1: F(4, 5), 11: F(1, 5)}), dist({1: F(1, 2), 2: F(1, 2)})),
        (dist({3: 1}), dist({1: F(4, 5), 11: F(1, 5)})),
        (dist({1: F(1, 2), 3: F(1, 2)}), dist({1: F(1, 2), 3: F(1, 2)})),
    ]

    def test_backward_forward_agree(self):
        for X, T in self.CASES:
            for C in range(1, 5):
                b = backward_age(X, T, C)
                f = forward_age(X, T, C)
                self.assertEqual(b.age_poly, f.age_poly)
                self.assertEqual(b.throughput, f.throughput)

    def test_post_offer_agrees(self):
        for X, T in self.CASES[:3]:
            for C in range(1, 4):
                b = backward_age(X, T, C)
                coeffs, thr, _, _ = post_offer_age(X, T, C, 14)
                for k in range(15):
                    want = b.age_poly[k] if k < len(b.age_poly) else F(0)
                    self.assertEqual(coeffs[k], want)
                self.assertEqual(thr, b.throughput)

    def test_age_pmf_normalized(self):
        for X, T in self.CASES:
            for C in (1, 2, 3):
                r = backward_age(X, T, C)
                self.assertEqual(sum(r.age_poly, F(0)), F(1))
                self.assertEqual(r.age_poly[0], F(0))

    def test_occupancy_and_blocking(self):
        X, T = self.CASES[0]
        for C in range(1, 5):
            r = backward_age(X, T, C)
            self.assertEqual(sum(r.occupancy, F(0)), F(1))
            self.assertEqual(r.blocking,
                             F(1) - r.throughput * mean(X))
            self.assertTrue(F(0) <= r.blocking <= F(1))

    def test_local_terms_sum_to_one(self):
        # sum_j b_j(1) = 1: every admission counted once (Section III-B)
        X, T = self.CASES[4]
        r = backward_age(X, T, 4)
        total = sum((sum(bj, F(0)) for bj in r.b), F(0))
        self.assertEqual(total, F(1))
        self.assertEqual(sum(r.delay_poly, F(0)), F(1))  # a_0(1) = 1
        e0_at_1 = [sum((row[i] for row in r.e[0]), F(0)) for i in range(3)]
        self.assertEqual(e0_at_1, r.pi[0])  # e_0(1) = pi_0

    def test_simulation_matches(self):
        X, T = self.CASES[0]
        r = backward_age(X, T, 2)
        mean_mc, viol_mc = simulate(X, T, 2, slots=300000, seed=7)
        self.assertAlmostEqual(mean_mc, float(r.mean_age), delta=0.05)
        self.assertAlmostEqual(viol_mc[4], float(violation(r, 4)),
                               delta=0.01)


class TestDeterministicAndTies(unittest.TestCase):
    def test_no_queue_when_service_beats_gap(self):
        # P(T > X) = 0: all capacities share one age law (Theorem 3)
        X = dist({3: F(1, 2), 5: F(1, 2)})
        T = dist({1: F(1, 2), 3: F(1, 2)})
        laws = [backward_age(X, T, C).age_poly for C in (1, 2, 4)]
        self.assertEqual(laws[0], laws[1])
        self.assertEqual(laws[0], laws[2])
        out = certified_optimum(X, T, 8)
        self.assertEqual(out["tie"], "P(T>X)=0")

    def test_threshold_below_min_service(self):
        X = dist({1: F(1, 2), 3: F(1, 2)})
        T = dist({3: F(1, 2), 5: F(1, 2)})
        r = backward_age(X, T, 2)
        self.assertEqual(violation(r, 2), F(1))
        self.assertEqual(certified_optimum(X, T, 2)["tie"], "h<t0")

    def test_periodic_deterministic(self):
        r = backward_age(dist({2: 1}), dist({3: 1}), 2)
        f = forward_age(dist({2: 1}), dist({3: 1}), 2)
        self.assertEqual(r.age_poly, f.age_poly)
        self.assertEqual(sum(r.age_poly, F(0)), F(1))

    def test_saturated_mean_grows_by_mu_t(self):
        X = dist({1: F(3, 4), 2: F(1, 4)})
        T = dist({2: F(1, 2), 4: F(1, 2)})
        means = [backward_age(X, T, C).mean_age for C in range(2, 6)]
        for a, b in zip(means, means[1:]):
            self.assertEqual(b - a, mean(T))


class TestGeometric(unittest.TestCase):
    def test_remark4_endpoints(self):
        p, gamma = F(1, 4), F(1, 2)
        self.assertEqual(geo_mean(p, gamma, 1), F(27, 5))
        self.assertEqual(geo_mean(p, gamma, 2), F(91, 17))
        inf = geo_infinite(p, gamma, 8)
        self.assertEqual(inf["mean"], F(11, 2))
        self.assertAlmostEqual(float(geo_violation(p, gamma, 1, 8)),
                               0.173953, places=6)
        self.assertAlmostEqual(float(geo_violation(p, gamma, 2, 8)),
                               0.164058, places=6)
        self.assertAlmostEqual(float(inf["violation"]), 0.175516,
                               places=6)

    def test_mixture_c1_series_exact(self):
        # C=1 geometric mixture vs memoryless series formula, exact
        p, gamma = F(1, 3), F(1, 2)
        first, second = geo_gap_c1_age_coeffs(
            p,
            lambda t: gamma * (1 - gamma) ** (t - 1),
            lambda k: (1 - gamma) ** k,
            60)
        denom = F(1) / gamma + (1 - p) / p
        coeffs = [(a + b) / denom for a, b in zip(first, second)]
        self.assertEqual(F(1) - sum(coeffs, F(0)),
                         geo_violation(p, gamma, 1, 60))
        # mean = sum_{h>=0} V(h)
        total = sum(float(geo_violation(p, gamma, 2, h))
                    for h in range(160))
        self.assertAlmostEqual(total, float(geo_mean(p, gamma, 2)),
                               delta=1e-9)

    def test_optimal_rule_vs_brute_force(self):
        p, gamma = F(1, 4), F(1, 2)
        for h in (4, 8, 16, 32, 64, 128):
            c_star = geo_optimal_capacity(p, gamma, h)
            vals = {C: geo_violation(p, gamma, C, h)
                    for C in range(1, c_star + 4)}
            self.assertEqual(min(vals, key=vals.get), c_star)
        self.assertEqual(geo_optimal_capacity(p, gamma, 128), 19)

    def test_capacity_one_when_p_ge_gamma(self):
        self.assertEqual(geo_optimal_capacity(F(1, 2), F(1, 4), 50), 1)
        self.assertEqual(geo_optimal_capacity(F(1, 3), F(1, 3), 50), 1)

    def test_growth_law(self):
        p, gamma = F(1, 4), F(1, 2)
        c, ell = geo_growth_constants(p, gamma)
        for h in (200, 400):
            approx = c * (h + 1)
            import math
            approx += math.log(h + 1) / (2 * ell)
            exact = geo_optimal_capacity(p, gamma, h)
            self.assertLess(abs(exact - approx), 2.0)

    def test_violation_star_rate(self):
        # V_*(h) ~ b^{h+1}/eta, eta = 1-p/gamma (Theorem 4)
        p, gamma = F(1, 4), F(1, 2)
        h = 120
        c_star = geo_optimal_capacity(p, gamma, h)
        v = float(geo_violation(p, gamma, c_star, h))
        approx = float((1 - p) ** (h + 1)) / float(1 - p / gamma)
        self.assertAlmostEqual(v / approx, 1.0, delta=0.05)


class TestWorkloadBound(unittest.TestCase):
    CASES = [
        (dist({1: F(4, 5), 11: F(1, 5)}), dist({1: F(1, 2), 2: F(1, 2)})),
        (dist({1: F(1, 2), 3: F(1, 2)}), dist({1: F(1, 2), 3: F(1, 2)})),
    ]

    def test_bound_dominates(self):
        for X, T in self.CASES:
            t0 = min(T)
            for K in (2, 3, 4):
                m_k = 1 + (K - 1) * t0
                for h in (None, 8):
                    bound = workload_bound(X, T, m_k, h)
                    for C in range(K, K + 3):
                        self.assertGreaterEqual(
                            capacity_cost(X, T, C, h), bound)

    def test_bound_monotone_in_m(self):
        X, T = self.CASES[0]
        vals = [workload_bound(X, T, m, 8) for m in range(1, 10)]
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b)

    def test_certified_optimum(self):
        X, T = self.CASES[0]
        out = certified_optimum(X, T, 8)
        self.assertIsNotNone(out["K"])
        best = min(out["costs"].values())
        self.assertGreater(out["bounds"][out["K"]], best)
        # brute force beyond K cannot beat it
        for C in range(out["K"], out["K"] + 3):
            self.assertGreater(capacity_cost(X, T, C, 8), best)


class TestRationalExample(unittest.TestCase):
    def test_lemma3_clock_matches_paper(self):
        fnum, fden = rational_pgf(F(1, 2), F(3, 5), F(1, 2))
        alpha, Q, _ = lemma3_clock(fnum, fden)
        self.assertEqual(Q, [[F(0), F(9, 22), F(0)],
                             [F(0), F(0), F(101, 270)],
                             [F(165, 202), F(-297, 202), F(11, 10)]])

    def test_representation_recovers_masses(self):
        fnum, fden = rational_pgf(F(1, 2), F(3, 5), F(1, 2))
        alpha, Q, _ = lemma3_clock(fnum, fden)
        q = [F(1) - sum(row, F(0)) for row in Q]
        coeffs = pgf_series(fnum, fden, 12)
        vec = alpha[:]
        for k in range(1, 12):
            mass = sum(vec[i] * q[i] for i in range(3))
            self.assertEqual(mass, coeffs[k])
            vec = row_mat(vec, Q)

    def test_local_terms_at_half(self):
        r = rational_example_age(F(1, 2), 2)
        self.assertAlmostEqual(float(r["b"][0]), 0.27044034, places=8)
        self.assertAlmostEqual(float(r["b"][1]), 0.14948830, places=8)
        self.assertAlmostEqual(float(r["a0"]), 0.33327390, places=8)
        self.assertAlmostEqual(float(r["e0ell"]), 0.13798827, places=8)
        self.assertAlmostEqual(float(r["H"]), 0.23667514, places=8)
        self.assertEqual(r["Gz"], F(4070, 9683))

    def test_table1_throughput(self):
        want = [0.47002581, 0.53259462, 0.55477423, 0.56538079,
                0.57099535, 0.57408410]
        for C in range(1, 7):
            r = rational_example_age(F(1, 2), C)
            self.assertAlmostEqual(float(r["throughput"]),
                                   want[C - 1], places=8)

    def test_table1_mean_violation_dft(self):
        mean_age, viol8, _ = rational_example_table(2, N=128)
        self.assertAlmostEqual(mean_age, 2.70622237, places=6)
        self.assertAlmostEqual(viol8, 0.00885939, places=6)


class TestTruncationAndExamples(unittest.TestCase):
    def test_table2_rows(self):
        want = {8: (0.12714410, 0.109503208),
                16: (0.13210569, 0.012477362),
                32: (0.13263251, 0.001503286)}
        for M, (v, bound) in want.items():
            row = vii_b_row(M)
            self.assertAlmostEqual(row["violation"], v, places=7)
            self.assertAlmostEqual(float(row["bound"]), bound, places=8)

    def test_sparse_means(self):
        # mu_X = 149/56, mu_T = 37/14 (Section VII-B)
        for kind, want in (("X", F(149, 56)), ("T", F(37, 14))):
            total = sum(float(sparse_survival(kind, k))
                        for k in range(20000))
            self.assertAlmostEqual(total, float(want), delta=1e-9)

    def test_poly_tail_moments(self):
        # E T = 2, E T^2 = 6 for eq. (34), via survival sums + tail
        s1 = sum(float(poly_tail_service_survival(k))
                 for k in range(200000))
        s2 = sum((2 * k + 1) * float(poly_tail_service_survival(k))
                 for k in range(200000))
        self.assertAlmostEqual(s1, 2.0, delta=1e-6)
        self.assertAlmostEqual(s2, 6.0, delta=1e-4)
        self.assertEqual(poly_tail_f(128), F(4, 130 * 131))

    def test_vii_c_capacity_one_wins_at_128(self):
        first, second = geo_gap_c1_age_coeffs(
            F(1, 4), poly_tail_service_pmf, poly_tail_service_survival,
            128)
        coeffs = [(a + b) / 5 for a, b in zip(first, second)]
        v1 = F(1) - sum(coeffs, F(0))
        self.assertLess(float(v1), 5.402e-5)
        lam2, _ = poly_tail_throughput(2)
        self.assertAlmostEqual(lam2, 0.23985215127, delta=1e-9)
        self.assertGreater(lam2 * float(poly_tail_f(128)), 5.633e-5)
        self.assertGreater(lam2 * float(poly_tail_f(128)), float(v1))

    def test_remark1_prefix_cannot_determine_age1(self):
        n = 20
        A = dist({1: F(1, 2), n + 1: F(1, 2)})
        B = dist({1: F(1, 2), n: F(1, 4), n + 2: F(1, 4)})
        self.assertEqual(mean(A), mean(B))
        pa = backward_age(dist({2: 1}), A, 1).age_pmf[1]
        pb = backward_age(dist({2: 1}), B, 1).age_pmf[1]
        self.assertEqual(pa, remark1_age1(A))
        self.assertEqual(pb, remark1_age1(B))
        self.assertNotEqual(pa, pb)


if __name__ == "__main__":
    unittest.main()
