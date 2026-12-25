"""Deterministic exact checks for the matched-ridge example. No model or data dependencies."""
from fractions import Fraction as F
from itertools import product


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def mv(A, x):
    return tuple(dot(row, x) for row in A)


def solve(A, b):
    # Exact elimination, with no dependence on the eigenbasis in the proof.
    a = [[F(z) for z in (*row, c)] for row, c in zip(A, b)]
    for i in range(len(a)):
        j = next(k for k in range(i, len(a)) if a[k][i])
        a[i], a[j] = a[j], a[i]
        a[i] = [z / a[i][i] for z in a[i]]
        for j in range(len(a)):
            if i != j:
                a[j] = [z - a[j][i] * u for z, u in zip(a[j], a[i])]
    return tuple(row[-1] for row in a)


def ridge(K, t, alpha):
    cols = tuple(zip(*K))
    A = [[dot(x, y) + alpha * (i == j) for j, y in enumerate(cols)] for i, x in enumerate(cols)]
    return solve(A, mv(cols, t))


def plus(x):
    return 1 if x >= 0 else -1


def activity(y, a, rho):
    # Direct minimization on the two half-lines, positive branch first on ties.
    candidates = [b * max(0, (2*y + rho*b*a)/(2+rho)) for b in (1, -1)]
    return min(candidates, key=lambda s: 2*(abs(s)-y)**2 + rho*(s-a)**2)


K = ((1, 0), (0, -1), (1, 1))
Y = (1, 1, 2)
ALPHA = F(1, 3)
ZERO = (F(0),)*3


def step(w, lam, rho=F(2), v=F(0)):
    mu = 2*ALPHA*(1+rho*v)/(rho*(1+(rho+2)*v))
    z = mv(K, w)
    s = [activity(y, u-l/rho, rho) for y, u, l in zip(Y, z, lam)]
    new = tuple((l+rho*(a-u))/(1+rho*v) for l, a, u in zip(lam, s, z))
    return ridge(K, tuple(a+l/rho for a, l in zip(s, new)), mu), new


def check_branches():
    checks = 0
    for rho, v in product(map(F, [1, 2, 5]), (F(0), F(1, 7), F(1), F(10))):
        for b in product((1, -1), repeat=3):
            t = tuple(i*y for i, y in zip(b, Y))
            w = ridge(K, t, ALPHA)
            z = mv(K, w)
            lam = tuple(2*(i-j)/(1+(rho+2)*v) for i, j in zip(t, z))
            threshold = 2/((rho+2)*(1+rho*v))
            feasible = all(i*u/y > threshold or (i*u/y == threshold and i == 1)
                           for i, u, y in zip(b, z, Y))
            assert (step(w, lam, rho, v) == (w, lam)) == feasible
            checks += 1
    return checks


def check_history(initial, gamma=F(1, 2), steps=8):
    rho = 2*gamma/(1-gamma)
    v = (2-rho)/rho**2
    assert 0 < rho <= 2 and 2*(1+rho*v) == rho*(1+(rho+2)*v)
    w = plain = initial
    lam = ZERO
    history = ZERO
    trace = []
    for _ in range(steps):
        z = mv(K, w)
        t = tuple(plus(u-h)*y for u, h, y in zip(z, history, Y))
        history = tuple(gamma*(h+i-u) for h, i, u in zip(history, t, z))
        w, lam = step(w, lam, rho, v)
        assert w == ridge(K, t, ALPHA) and lam == tuple(rho*h for h in history)
        plain = ridge(K, tuple(plus(u)*y for u, y in zip(mv(K, plain), Y)), ALPHA)
        trace.append((plain, w))
    return trace


def risk(w):
    # Evaluation only. No query is passed into either update.
    queries = ((1, -2), (2, 1))
    truth = (1, 1)
    return sum((abs(dot(q, w))-abs(dot(q, truth)))**2 for q in queries)/2


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the exact checks")
    bad, good = (F(27, 20), F(-3, 20)), (F(9, 10),)*2
    assert ridge(K, Y, ALPHA) == bad
    trace = check_history((1, F(-1, 4)))
    assert trace[0] == (bad, bad) and trace[1:] == [(bad, good)]*7
    assert check_history((1, 1)) == [(good, good)]*8
    assert risk(bad) == F(5, 16) and risk(good) == F(1, 20)
    assert check_history(bad)[1] == (bad, good)
    # The second-step boundary includes the positive tie. The asymptotic
    # boundary concerns a later switch and differs from the two-step boundary.
    for i in range(1, 51):
        gamma = F(i, 100)
        path = check_history((1, F(-1, 4)), gamma, steps=16)
        assert path[0] == (bad, bad)
        assert path[1] == (bad, good if gamma > F(1, 5) else bad)
        assert any(pc != bad for _, pc in path) == (gamma > F(3, 20))
    # Independent samples of the closed-form lower bound, including beta=1.
    for beta in [F(i, 20) for i in range(81)] + [F(1000)]:
        u, c = 1/(1+beta), 2/(3+beta)
        first = ridge(K, Y, beta)
        assert first == (u+c, c-u)
        assert risk(first) == 5*((u-F(3, 5))**2+(c-F(4, 5))**2) >= F(4, 45)
        second = ridge(K, tuple(plus(z)*y for z, y in zip(mv(K, first), Y)), beta)
        assert second == (first if beta <= 1 else (3/(3+beta),)*2)
        assert risk(second) >= F(4, 45)
    assert ridge(K, (1,-1,2), F(0)) == (1,1)
    print("PASS: 50 matched residual coefficients, 82 fixed penalty controls")
    # The known class can also be recovered by an unregularized quadratic lift.
    phi = tuple((x*x, x*y, y*y) for x, y in K)
    assert ridge(phi, tuple(y*y for y in Y), 0) == (1, 2, 1)
    # Exact H from G=K K' and alpha=1. Two Gram matrices have identical spectra.
    G1 = ((3, 0), (0, F(1, 3)))
    G2 = ((F(5, 3), F(4, 3)), (F(4, 3), F(5, 3)))
    for G, margin in [(G1, F(1, 4)), (G2, F(3, 4))]:
        assert G[0][0]+G[1][1] == F(10, 3) and G[0][0]*G[1][1]-G[1][0]**2 == 1
        assert min(mv(G, solve([[G[i][j]+(i == j) for j in range(2)] for i in range(2)], (1, 1)))) == margin
    print("fixed-point checks:", check_branches(), " | matched query MSE:", risk(bad), "->", risk(good))
    print("PASS: rotation, exact update, residual recurrence, matched start, tie and quadratic controls")


if __name__ == "__main__":
    main()
