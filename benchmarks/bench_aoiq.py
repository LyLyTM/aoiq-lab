"""15-table benchmark for aoiq-lab (arXiv:2612.28057).

Exact Fraction arithmetic unless a table says float/DFT/MC.
Run: python3 -u benchmarks/bench_aoiq.py
"""
import math
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoiq_lab.core import *  # noqa: E402


def table(title):
    print(f"\n=== {title} ===")


def main():
    t_start = time.time()

    table("1. Three exact routes agree (backward / forward / post-offer)")
    cases = [
        ("X~{1,2} T~{1,3}", dist({1: F(1, 2), 2: F(1, 2)}),
         dist({1: F(1, 3), 3: F(2, 3)})),
        ("bursty gap", dist({1: F(4, 5), 11: F(1, 5)}),
         dist({1: F(1, 2), 2: F(1, 2)})),
        ("var service", dist({3: 1}), dist({1: F(4, 5), 11: F(1, 5)})),
        ("balanced", dist({1: F(1, 2), 3: F(1, 2)}),
         dist({1: F(1, 2), 3: F(1, 2)})),
    ]
    for name, X, T in cases:
        for C in (1, 2, 3, 4):
            b = backward_age(X, T, C)
            f = forward_age(X, T, C)
            coeffs, thr, _, _ = post_offer_age(X, T, C, 14)
            ok = (b.age_poly == f.age_poly and thr == b.throughput
                  and all(coeffs[k] == (b.age_poly[k]
                                        if k < len(b.age_poly) else F(0))
                          for k in range(15)))
            print(f"{name:18s} C={C} mean={float(b.mean_age):.6f} "
                  f"thr={float(b.throughput):.6f} agree={ok}")

    table("2. Capacity sweep: bursty gaps (mean vs deadline conflict)")
    X = dist({1: F(4, 5), 11: F(1, 5)})
    T = dist({1: F(1, 2), 2: F(1, 2)})
    for C in range(1, 9):
        r = backward_age(X, T, C)
        print(f"C={C} mean={float(r.mean_age):.4f} "
              f"V8={float(violation(r, 8)):.5f} "
              f"V16={float(violation(r, 16)):.5f} "
              f"thr={float(r.throughput):.4f} "
              f"block={float(r.blocking):.4f} "
              f"occ0={float(r.occupancy[0]):.4f}")

    table("3. Capacity sweep: balanced load mu_X = mu_T = 2")
    X = T = dist({1: F(1, 2), 3: F(1, 2)})
    for C in range(1, 9):
        r = backward_age(X, T, C)
        print(f"C={C} mean={float(r.mean_age):.4f} "
              f"V8={float(violation(r, 8)):.5f} "
              f"thr={float(r.throughput):.4f} "
              f"block={float(r.blocking):.4f}")

    table("4. Saturated load: mean age linear in C, throughput capped")
    X = dist({1: F(3, 4), 2: F(1, 4)})
    T = dist({2: F(1, 2), 4: F(1, 2)})
    for C in range(1, 9):
        r = backward_age(X, T, C)
        print(f"C={C} mean={float(r.mean_age):.4f} "
              f"V8={float(violation(r, 8)):.5f} "
              f"thr={float(r.throughput):.4f} (1/mu_T={1/3:.4f})")

    table("5. Tie cases: P(T>X)=0 and h<t0 (Theorem 3 exceptions)")
    X = dist({3: F(1, 2), 5: F(1, 2)})
    T = dist({1: F(1, 2), 3: F(1, 2)})
    for C in (1, 2, 4):
        r = backward_age(X, T, C)
        print(f"P(T>X)=0 C={C} mean={float(r.mean_age):.6f} "
              f"V4={float(violation(r, 4)):.6f}")
    X = dist({1: F(1, 2), 3: F(1, 2)})
    T = dist({3: F(1, 2), 5: F(1, 2)})
    r = backward_age(X, T, 2)
    print(f"h=2<t0=3: V2={float(violation(r, 2)):.6f} "
          f"V8={float(violation(r, 8)):.6f}")

    table("6. Position decomposition b_j(1) and delay/idle split")
    X = dist({1: F(4, 5), 11: F(1, 5)})
    T = dist({1: F(1, 2), 2: F(1, 2)})
    for C in (2, 4, 6):
        r = backward_age(X, T, C)
        bj = [float(sum(x, F(0))) for x in r.b]
        print(f"C={C} b_j(1)={[round(v, 4) for v in bj]} "
              f"E[B]={float(poly_mean(r.delay_poly)):.4f} "
              f"E[I]={float(r.idle_mean):.4f} "
              f"ybar={float(r.ybar):.4f}")

    table("7. Geometric mixture vs brute-force capacity scan")
    p, gamma = F(1, 4), F(1, 2)
    for h in (4, 8, 16, 32, 64, 128):
        c_star = geo_optimal_capacity(p, gamma, h)
        vals = {C: geo_violation(p, gamma, C, h)
                for C in range(1, c_star + 4)}
        print(f"h={h:4d} C_h={c_star:3d} "
              f"V*={float(vals[c_star]):.6g} "
              f"brute_argmin={min(vals, key=vals.get)}")

    table("8. Theorem 4 growth: C_h vs c(h+1)+log(h+1)/(2 ell_*)")
    c, ell = geo_growth_constants(p, gamma)
    print(f"c={c:.6f} ell_*={ell:.6f} eta={float(1 - p / gamma)}")
    for h in (50, 100, 200, 400, 800):
        exact = geo_optimal_capacity(p, gamma, h)
        approx = c * (h + 1) + math.log(h + 1) / (2 * ell)
        v = float(geo_violation(p, gamma, exact, h))
        rate = float((1 - p) ** (h + 1)) / float(1 - p / gamma)
        print(f"h={h:4d} C_h={exact:4d} approx={approx:8.2f} "
              f"diff={exact - approx:+.2f} V*/(b^(h+1)/eta)={v / rate:.4f}")

    table("9. Remark 4 endpoints C=1, 2, infinity (geo p=1/4, g=1/2)")
    for C in (1, 2):
        print(f"C={C} mean={geo_mean(p, gamma, C)} "
              f"({float(geo_mean(p, gamma, C)):.6f}) "
              f"V8={float(geo_violation(p, gamma, C, 8)):.6f}")
    inf = geo_infinite(p, gamma, 8)
    print(f"C=inf mean={inf['mean']} ({float(inf['mean']):.6f}) "
          f"V8={float(inf['violation']):.6f}")

    table("10. Workload bound and certified finite search (Theorem 3)")
    cases2 = [
        ("bursty gap", dist({1: F(4, 5), 11: F(1, 5)}),
         dist({1: F(1, 2), 2: F(1, 2)})),
        ("balanced", dist({1: F(1, 2), 3: F(1, 2)}),
         dist({1: F(1, 2), 3: F(1, 2)})),
    ]
    for name, X, T in cases2:
        for h in (None, 8, 16):
            out = certified_optimum(X, T, h)
            print(f"{name:12s} h={h} stop K={out['K']} "
                  f"argmin={out['argmin']} "
                  f"costs={ {k: round(float(v), 5) for k, v in out['costs'].items()} } "
                  f"l_K={float(out['bounds'][out['K']]):.5f}")

    table("11. Rational signed example VII-A: exact z=1/2 + Table I")
    r = rational_example_age(F(1, 2), 2)
    print(f"b0={float(r['b'][0]):.8f} (paper 0.27044034) "
          f"b1={float(r['b'][1]):.8f} (0.14948830)")
    print(f"a0={float(r['a0']):.8f} (0.33327390) "
          f"e0.ell={float(r['e0ell']):.8f} (0.13798827) "
          f"H2(1/2)={float(r['H']):.8f} (0.23667514) "
          f"G(1/2)={r['Gz']}")
    paper = [(0.47002581, 2.48626228, 0.00929440),
             (0.53259462, 2.70622237, 0.00885939),
             (0.55477423, 2.96206068, 0.01144039),
             (0.56538079, 3.17314091, 0.01705450),
             (0.57099535, 3.33349204, 0.02552528),
             (0.57408410, 3.44988519, 0.03548331)]
    for C in range(1, 7):
        thr = float(rational_example_age(F(1, 2), C)["throughput"])
        mean_age, viol8, _ = rational_example_table(C, N=128)
        print(f"C={C} thr={thr:.8f} (paper {paper[C-1][0]}) "
              f"mean={mean_age:.8f} (paper {paper[C-1][1]}) "
              f"V8={viol8:.8f} (paper {paper[C-1][2]})")

    table("12. Certified truncation VII-B: Table II (float + bound)")
    for M in (8, 16, 32, 64, 128):
        row = vii_b_row(M)
        print(f"M={M:4d} V2(8) capped={row['violation']:.8f} "
              f"bound={float(row['bound']):.9f} "
              f"interval=[{row['violation'] - float(row['bound']):.8f}, "
              f"{row['violation'] + float(row['bound']):.8f}]")

    table("13. Equal moments, different optimum VII-C (h=128)")
    first, second = geo_gap_c1_age_coeffs(
        F(1, 4), poly_tail_service_pmf, poly_tail_service_survival, 128)
    coeffs = [(a + b) / 5 for a, b in zip(first, second)]
    v1 = F(1) - sum(coeffs, F(0))
    lam2, _ = poly_tail_throughput(2)
    print(f"poly-tail service: E T=2, E T^2=6 (survival sums), "
          f"V1(128)={float(v1):.6g} (paper <5.402e-5)")
    print(f"lambda_2={lam2:.11f} (paper 0.23985215126..128) "
          f"lambda_2 f_T(128)={lam2 * float(poly_tail_f(128)):.6g} "
          f"(paper >5.633e-5) -> C=1 optimal")
    print(f"geometric service same moments: "
          f"C_128={geo_optimal_capacity(F(1, 4), F(1, 2), 128)}")

    table("14. Remark 1: same prefix+mean, different p_age(1)")
    for n in (10, 20, 40):
        A = dist({1: F(1, 2), n + 1: F(1, 2)})
        B = dist({1: F(1, 2), n: F(1, 4), n + 2: F(1, 4)})
        pa = backward_age(dist({2: 1}), A, 1).age_pmf[1]
        pb = backward_age(dist({2: 1}), B, 1).age_pmf[1]
        print(f"n={n} mean={float(mean(A)):.2f} both, "
              f"p_age(1) A={float(pa):.8f} B={float(pb):.8f} "
              f"diff={float(pb - pa):.8f}")

    table("15. Monte Carlo vs exact; variance at fixed means")
    X = dist({1: F(1, 2), 2: F(1, 2)})
    T = dist({1: F(1, 3), 3: F(2, 3)})
    r = backward_age(X, T, 2)
    mean_mc, viol_mc = simulate(X, T, 2, slots=400000, seed=3)
    print(f"exact mean={float(r.mean_age):.4f} MC={mean_mc:.4f} "
          f"exact V4={float(violation(r, 4)):.4f} MC={viol_mc[4]:.4f}")
    # same mu_X=3, mu_T=2, increasing service variance
    X = dist({2: F(1, 2), 4: F(1, 2)})
    for name, T in [("T=2 det", dist({2: 1})),
                    ("T in {1,3}", dist({1: F(1, 2), 3: F(1, 2)})),
                    ("T in {1,6}", dist({1: F(4, 5), 6: F(1, 5)})),
                    ("T in {1,11}", dist({1: F(9, 10), 11: F(1, 10)}))]:
        row = []
        for C in (1, 2, 3):
            rr = backward_age(X, T, C)
            row.append(f"C{C}: mean={float(rr.mean_age):.3f} "
                       f"V8={float(violation(rr, 8)):.4f}")
        print(f"{name:12s} var={float(moment(T, 2) - mean(T) ** 2):.2f} "
              + " | ".join(row))

    print(f"\ntotal {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
