/* Redistricting trees: growth of one tree or a sum of trees in which all possible boundaries of a feature vote.
 *
 * For a district with sample weights w and residuals r, every possible boundary c of a feature has a gain G(c).
 *   softness   T = 2 tau s2 + rho max G      (s2 = residual variance after the best single boundary)
 *   weights    p(c) ~ exp(G(c) / T)          over all possible boundaries of the feature
 *   vote       v(x) = sum of p(c) over c < x
 *   score      reduction of the squared error by a straight-line fit of r to v inside the district
 * The pair of district and feature with the largest score is divided. The weights v w and (1 - v) w enter the two new
 * districts, and the effects of all rules are fitted together with a penalty.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { S_GAIN = 0, S_VOTE = 1 };                                      /* score of a feature */
enum { V_SINGLE = 0, V_FULL = 1, V_RAMP = 2, V_NEAR_BEST = 3, V_FIXED = 4 }; /* form of the vote */

typedef struct { const float *X; const int *ord; int n, d; double ml, tau, rho; int score, vote; double *g, *cut, *cum, *p, *v; } Ctx;
typedef struct { double score, gmax, T, thr, a, b; int f, kn; } Cand;
typedef struct { int par, side, tree; double *w, *kx, *kc; Cand c; } District;

/* gains of all possible boundaries of feature f; returns their number */
static int gains(Ctx *q, int f, const double *w, const double *r, double W, double S) {
    const float *x = q->X + (size_t)f * q->n; const int *o = q->ord + (size_t)f * q->n;
    int m = 0, have = 0; double wl = 0, sl = 0, base = S * S / W; float px = 0;
    for (int j = 0; j < q->n; j++) {
        int i = o[j]; if (w[i] < 1e-9) continue;
        if (have && x[i] > px && wl >= q->ml && W - wl >= q->ml) {
            double sr = S - sl, g = sl * sl / wl + sr * sr / (W - wl) - base;
            q->g[m] = g > 0 ? g : 0; q->cut[m] = .5 * ((double)px + x[i]); q->cum[m] = wl; m++;
        }
        wl += w[i]; sl += w[i] * r[i]; px = x[i]; have = 1;
    }
    return m;
}

/* weights of the boundaries of one feature: steps (kx, kc) of the vote and the interval [a, b] of the contested region or ramp */
static void weigh(Ctx *q, int m, double W, double S, double Q, Cand *c, double *kx, double *kc) {
    int km = 0, kn = 0; for (int j = 1; j < m; j++) if (q->g[j] > q->g[km]) km = j;
    double gm = q->g[km], s2 = (Q - S * S / W - gm) / W; if (s2 < 1e-12) s2 = 1e-12;
    double T = q->vote >= V_NEAR_BEST ? 0 : 2 * q->tau * s2 + q->rho * gm, Z = 0, acc = 0;
    c->gmax = gm; c->T = T; c->thr = c->a = c->b = q->cut[km]; c->score = gm;
    if (q->vote == V_FULL || q->vote == V_RAMP) {
        for (int j = 0; j < m; j++) { double e = T > 0 ? (q->g[j] - gm) / T : (j == km ? 0 : -99); q->p[j] = e > -30 ? exp(e) : 0; Z += q->p[j]; }
        double ql = q->cut[m - 1], qh = ql; int fl = 0, fh = 0;
        for (int j = 0; j < m; j++) {
            acc += q->p[j] / Z; if (q->p[j] > 0) { kx[kn] = q->cut[j]; kc[kn++] = acc; }
            if (!fl && acc >= .1) { fl = 1; ql = q->cut[j]; } if (!fh && acc >= .9) { fh = 1; qh = q->cut[j]; }
        }
        c->a = ql; c->b = qh;
        if (q->vote == V_RAMP) { double e = (qh - ql) / 8; c->a -= e; c->b += e; } /* straight line through the 10 % and 90 % points */
    } else if (q->vote == V_NEAR_BEST && m >= 2) { /* adjacent boundaries with at least (1 - rho) of the best gain */
        int u = km, v = km; while (u > 0 && q->g[u - 1] >= (1 - q->rho) * gm) u--; while (v < m - 1 && q->g[v + 1] >= (1 - q->rho) * gm) v++;
        c->a = q->cut[u]; c->b = q->cut[v];
    } else if (q->vote == V_FIXED && m >= 8) { /* a fixed share rho of the samples on each side of the best boundary */
        int u = km, v = km; while (u > 0 && q->cum[km] - q->cum[u - 1] <= q->rho * W) u--; while (v < m - 1 && q->cum[v + 1] - q->cum[km] <= q->rho * W) v++;
        c->a = q->cut[u]; c->b = q->cut[v];
    }
    if (!kn) { kx[0] = c->thr; kc[0] = 1; kn = 1; }
    c->kn = kn;
}

static void vote(const Ctx *q, const Cand *c, const double *kx, const double *kc, double *v) {
    const float *x = q->X + (size_t)c->f * q->n; const int *o = q->ord + (size_t)c->f * q->n; int n = q->n, u = 0;
    if (q->vote == V_FULL) for (int j = 0; j < n; j++) { int i = o[j]; while (u < c->kn && kx[u] < x[i]) u++; v[i] = u ? kc[u - 1] : 0; }
    else for (int i = 0; i < n; i++) v[i] = q->vote != V_SINGLE && c->b > c->a ? (x[i] <= c->a ? 0 : x[i] >= c->b ? 1 : (x[i] - c->a) / (c->b - c->a)) : (x[i] > c->thr);
}

static void search(Ctx *q, const double *r, District *D, double *tx, double *tc) {
    int n = q->n; const double *w = D->w; double W = 0, S = 0, Q = 0;
    for (int i = 0; i < n; i++) { W += w[i]; S += w[i] * r[i]; Q += w[i] * r[i] * r[i]; }
    D->c.score = -1; if (W < 2 * q->ml) return;
    for (int f = 0; f < q->d; f++) {
        int m = gains(q, f, w, r, W, S); if (!m) continue;
        Cand c; c.f = f; weigh(q, m, W, S, Q, &c, tx, tc);
        if (q->score == S_VOTE) {
            vote(q, &c, tx, tc, q->v); double A = 0, B = 0, C = 0;
            for (int i = 0; i < n; i++) { double z = w[i] * q->v[i]; A += z; B += z * r[i]; C += z * q->v[i]; }
            double cov = B - A * S / W, var = C - A * A / W; c.score = var > 1e-9 ? cov * cov / var : -1;
        }
        if (c.score > D->c.score) { D->c = c; memcpy(D->kx, tx, c.kn * 8); memcpy(D->kc, tc, c.kn * 8); }
    }
}

/* returns the number of rules; for every rule: earlier rule, its side, feature, tree, score, best gain, T, best boundary, interval, steps of the vote */
int grow(const float *X, const int *ord, const double *y, int n, int d, int splits, int trees, double ml, double tau, double rho, int score, int votekind,
         int fractional, double lam, int *par, int *side, int *feat, int *tree, double *sc, double *gm, double *Te, double *thr, double *lo, double *hi, int *nk, double *kx, double *kc) {
    Ctx C = {X, ord, n, d, ml, tau, rho, score, votekind, malloc(n * 8), malloc(n * 8), malloc(n * 8), malloc(n * 8), malloc(n * 8)}, *q = &C;
    int K = splits + 1, nd = 0, nt = 0, ns = 0; double my = 0; for (int i = 0; i < n; i++) my += y[i]; my /= n;
    double *r = malloc(n * 8), *tx = malloc(n * 8), *tc = malloc(n * 8), *v = malloc(n * 8), *P = malloc((size_t)K * n * 8), *A = calloc(K * K, 8), *L = malloc(K * K * 8), *b0 = calloc(K, 8), *b = calloc(K, 8);
    District *D = calloc(2 * splits + 4, sizeof(District)); for (int i = 0; i < n; i++) r[i] = y[i] - my;
#define NEW(p_, s_, t_) { D[nd].par = p_; D[nd].side = s_; D[nd].tree = t_; D[nd].w = malloc(n * 8); D[nd].kx = malloc(n * 8); D[nd].kc = malloc(n * 8); nd++; }
#define ROOT { NEW(-1, 0, nt) nt++; for (int i = 0; i < n; i++) D[nd - 1].w[i] = 1; }
    ROOT
    while (ns < splits) {
        int k = -1; double best = 1e-9;
        for (int a = 0; a < nd; a++) { search(q, r, &D[a], tx, tc); if (D[a].c.score > best) { best = D[a].c.score; k = a; } }
        if (k < 0) break;
        Cand c = D[k].c; vote(q, &c, D[k].kx, D[k].kc, v); int root = D[k].par < 0, t = D[k].tree;
        par[ns] = D[k].par; side[ns] = D[k].side; feat[ns] = c.f; tree[ns] = t; sc[ns] = c.score; gm[ns] = c.gmax; Te[ns] = c.T; thr[ns] = c.thr; lo[ns] = c.a; hi[ns] = c.b; nk[ns] = c.kn;
        memcpy(kx + (size_t)ns * n, D[k].kx, c.kn * 8); memcpy(kc + (size_t)ns * n, D[k].kc, c.kn * 8);
        /* function of the rule: difference between the two sides, scaled by their weights, with mean zero over all samples */
        double *w = D[k].w, *ph = P + (size_t)ns * n, nl = 1e-9, nr = 1e-9, mu = 0; for (int i = 0; i < n; i++) { nl += w[i] * (1 - v[i]); nr += w[i] * v[i]; }
        double z = sqrt(nl * nr * (nl + nr)); for (int i = 0; i < n; i++) { ph[i] = w[i] * ((1 - v[i]) * nr - v[i] * nl) / z; mu += ph[i]; } mu /= n; for (int i = 0; i < n; i++) ph[i] -= mu;
        for (int s = 0; s <= ns; s++) { double *p2 = P + (size_t)s * n, u = 0; for (int i = 0; i < n; i++) u += ph[i] * p2[i]; A[ns * K + s] = A[s * K + ns] = u; }
        A[ns * K + ns] += lam / (nl + nr) + 1e-8; for (int i = 0; i < n; i++) b0[ns] += ph[i] * (y[i] - my);
        const float *x = X + (size_t)c.f * n; NEW(ns, 1, t) w = D[k].w;
        for (int i = 0; i < n; i++) { double u = fractional ? v[i] : (x[i] > c.thr); D[nd - 1].w[i] = w[i] * u; w[i] *= 1 - u; }
        D[k].par = ns; D[k].side = 0; ns++;
        /* joint fit of all effects with the penalty, and new residuals */
        for (int j = 0; j < ns; j++) { b[j] = b0[j]; for (int i = j; i < ns; i++) { double u = A[i * K + j]; for (int s = 0; s < j; s++) u -= L[i * K + s] * L[j * K + s]; L[i * K + j] = i == j ? sqrt(u > 1e-14 ? u : 1e-14) : u / L[j * K + j]; } }
        for (int i = 0; i < ns; i++) { for (int s = 0; s < i; s++) b[i] -= L[i * K + s] * b[s]; b[i] /= L[i * K + i]; }
        for (int i = ns - 1; i >= 0; i--) { for (int s = i + 1; s < ns; s++) b[i] -= L[s * K + i] * b[s]; b[i] /= L[i * K + i]; }
        for (int i = 0; i < n; i++) r[i] = y[i] - my; for (int s = 0; s < ns; s++) { double *p2 = P + (size_t)s * n; for (int i = 0; i < n; i++) r[i] -= b[s] * p2[i]; }
        if (root && nt < trees) ROOT
    }
    for (int a = 0; a < nd; a++) { free(D[a].w); free(D[a].kx); free(D[a].kc); }
    free(D); free(q->g); free(q->cut); free(q->cum); free(q->p); free(q->v); free(r); free(tx); free(tc); free(v); free(P); free(A); free(L); free(b0); free(b);
    return ns;
}
