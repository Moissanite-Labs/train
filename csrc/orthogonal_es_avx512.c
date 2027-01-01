/*
 * Compile without global ISA flags so the fallback runs on baseline CPUs.
 * cc -std=c11 -O3 -Wall -Wextra -Werror orthogonal_es_avx512.c -lm -o es
 *
 * Each invocation consumes a single whitespace-delimited request on stdin.
 * fwht   n vector[n]
 * step   n P sigma eta theta[n] signs[n] (row positive negative)[P]
 * rollout uses the step format with only row indices, scoring -||x||^2.
 * quad   n sigma theta[n] linear[n] signs[n] symmetric_hessian[n*n]
 * backend and bench take no data. Pass --scalar before any command to
 * suppress vector dispatch. The exact request uses signed 64-bit inputs.
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define VECTOR __attribute__((target("avx512f")))
#endif

/* Use the same rounding points in both implementations. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

enum { MAX_N = 1 << 20, MAX_QUAD = 128 };
typedef __int128 i128;

static _Noreturn void invalid(void)
{
    fputs("invalid input\n", stderr);
    exit(2);
}

static _Noreturn void overflow(void)
{
    fputs("arithmetic overflow\n", stderr);
    exit(3);
}

static int next_char(void)
{
    int ch;
    do {
        ch = getchar();
    } while (isspace(ch));
    return ch;
}

static const char *token(void)
{
    static char buf[128];
    int ch = next_char();
    size_t len = 0;
    while (ch != EOF && !isspace(ch)) {
        if (len == sizeof(buf) - 1 || ch == 0)
            invalid();
        buf[len++] = (char)ch;
        ch = getchar();
    }
    if (!len)
        invalid();
    buf[len] = '\0';
    return buf;
}

static void finish_input(void)
{
    if (next_char() != EOF || ferror(stdin))
        invalid();
}

static int64_t integer(void)
{
    const char *s = token();
    char *end;
    errno = 0;
    intmax_t x = strtoimax(s, &end, 10);
    if (errno || *end || x < INT64_MIN || x > INT64_MAX)
        invalid();
    return (int64_t)x;
}

static int bounded(int lo, int hi)
{
    int64_t x = integer();
    if (x < lo || x > hi)
        invalid();
    return (int)x;
}

static int read_sign(void)
{
    int s = bounded(-1, 1);
    if (!s)
        invalid();
    return s;
}

static double real(void)
{
    const char *s = token();
    char *end;
    errno = 0;
    double x = strtod(s, &end);
    if (*end || !isfinite(x) || (errno && x == 0.0))
        invalid();
    return x;
}

static i128 add(i128 a, i128 b)
{
    i128 y;
    if (__builtin_add_overflow(a, b, &y))
        overflow();
    return y;
}

static i128 sub(i128 a, i128 b)
{
    i128 y;
    if (__builtin_sub_overflow(a, b, &y))
        overflow();
    return y;
}

static i128 mul(i128 a, i128 b)
{
    i128 y;
    if (__builtin_mul_overflow(a, b, &y))
        overflow();
    return y;
}

static void print_integer(i128 x)
{
    char digits[40];
    int len = 0;
    if (x < 0)
        putchar('-');
    do {
        /* Taking the absolute value only of the digit also handles INT128_MIN. */
        digits[len++] = (char)('0' + abs((int)(x % 10)));
        x /= 10;
    } while (x);
    while (len)
        putchar(digits[--len]);
}

static int walsh(int row, int col)
{
    return __builtin_parity((unsigned)(row & col)) ? -1 : 1;
}

typedef struct {
    int n;
    int64_t sigma, theta[MAX_QUAD], linear[MAX_QUAD], h[MAX_QUAD][MAX_QUAD];
    int sign[MAX_QUAD];
} Quadratic;

/* Evaluate 2 f(theta + mode * sigma * z), without a division by two. */
static i128 twice_value(const Quadratic *q, int row, int mode)
{
    i128 x[MAX_QUAD];
    for (int i = 0; i < q->n; ++i) {
        int z = q->sign[i] * walsh(row, i);
        x[i] = (i128)q->theta[i] + (i128)mode * q->sigma * z;
    }
    i128 y = 0;
    for (int i = 0; i < q->n; ++i) {
        i128 acc = 2 * (i128)q->linear[i];
        for (int j = 0; j < q->n; ++j)
            acc = add(acc, mul(q->h[i][j], x[j]));
        y = add(y, mul(x[i], acc));
    }
    return y;
}

static void quadratic(int n)
{
    Quadratic q;
    q.n = n;
    q.sigma = integer();
    if (q.sigma <= 0)
        invalid();
    for (int i = 0; i < n; ++i)
        q.theta[i] = integer();
    for (int i = 0; i < n; ++i)
        q.linear[i] = integer();
    for (int i = 0; i < n; ++i)
        q.sign[i] = read_sign();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            q.h[i][j] = integer();
            if (j < i && q.h[i][j] != q.h[j][i])
                invalid();
        }
    }
    finish_input();

    i128 v[MAX_QUAD];
    for (int r = 0; r < n; ++r) {
        i128 pos = twice_value(&q, r, 1);
        i128 neg = twice_value(&q, r, -1);
        v[r] = sub(pos, neg);
    }
    for (int h = 1; h < n; h *= 2) {
        for (int base = 0; base < n; base += 2 * h) {
            for (int i = base; i < base + h; ++i) {
                i128 a = v[i], b = v[i + h];
                v[i] = add(a, b);
                v[i + h] = sub(a, b);
            }
        }
    }

    i128 divisor = (i128)4 * q.sigma * n;
    for (int i = 0; i < n; ++i) {
        i128 expected = q.linear[i];
        for (int j = 0; j < n; ++j)
            expected = add(expected, mul(q.h[i][j], q.theta[j]));
        i128 estimate = (v[i] / divisor) * q.sign[i];
        if (v[i] % divisor || estimate != expected) {
            fputs("gradient mismatch\n", stderr);
            exit(4);
        }
        v[i] = estimate;
    }
    for (int i = 0; i < n; ++i) {
        print_integer(v[i]);
        putchar(i + 1 == n ? '\n' : ' ');
    }
}

static bool has_vector(void)
{
#ifdef VECTOR
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return false;
#endif
}

#ifdef VECTOR
VECTOR static void vector_fwht(double *v, int n)
{
    /* First three distances pair lanes by XOR with 1, 2 and 4. */
    const __m512i lanes = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    for (int i = 0; i < n; i += 8) {
        __m512d a = _mm512_loadu_pd(v + i);
        for (int h = 1; h <= 4; h *= 2) {
            __m512i idx = _mm512_xor_si512(lanes, _mm512_set1_epi64(h));
            __m512d b = _mm512_permutexvar_pd(idx, a);
            __mmask8 high = h == 1 ? 0xaa : h == 2 ? 0xcc : 0xf0;
            a = _mm512_mask_sub_pd(_mm512_add_pd(a, b), high, b, a);
        }
        _mm512_storeu_pd(v + i, a);
    }
    for (int h = 8; h < n; h *= 2) {
        for (int base = 0; base < n; base += 2 * h) {
            for (int i = base; i < base + h; i += 8) {
                __m512d a = _mm512_loadu_pd(v + i);
                __m512d b = _mm512_loadu_pd(v + i + h);
                _mm512_storeu_pd(v + i, _mm512_add_pd(a, b));
                _mm512_storeu_pd(v + i + h, _mm512_sub_pd(a, b));
            }
        }
    }
}

VECTOR static void vector_commit(double *theta, const double *v, const double *sign,
                                 int n, double scale)
{
    __m512d alpha = _mm512_set1_pd(scale);
    for (int i = 0; i < n; i += 8) {
        __m512d g = _mm512_mul_pd(_mm512_loadu_pd(sign + i), _mm512_loadu_pd(v + i));
        __m512d x = _mm512_loadu_pd(theta + i);
        _mm512_storeu_pd(theta + i, _mm512_add_pd(x, _mm512_mul_pd(alpha, g)));
    }
}
#endif

/* In-place, unnormalised Sylvester transform. n must be a positive power of 2. */
static void fwht(double *v, int n, bool vector)
{
#ifdef VECTOR
    if (vector && n >= 8) {
        vector_fwht(v, n);
        return;
    }
#else
    (void)vector;
#endif
    for (int h = 1; h < n; h *= 2) {
        for (int base = 0; base < n; base += 2 * h) {
            for (int i = base; i < base + h; ++i) {
                double a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
}

/* v holds positive minus negative rewards, zero outside the selected rows.
 * Reconstruct the unnormalised sum D H^T v and perform gradient ascent. */
static void hd_step(double *theta, double *v, const double *sign, int n,
                    double scale, bool vector)
{
    fwht(v, n, vector);
#ifdef VECTOR
    if (vector && n >= 8) {
        vector_commit(theta, v, sign, n, scale);
        return;
    }
#endif
    for (int i = 0; i < n; ++i)
        theta[i] += scale * (sign[i] * v[i]);
}

static double step_scale(double eta, double sigma, int pairs)
{
    double denominator = 2.0 * sigma * pairs;
    double scale = eta / denominator;
    if (!isfinite(denominator) || !isfinite(scale))
        overflow();
    return scale;
}

#ifdef VECTOR
VECTOR static void vector_direction(double *z, const double *d, int n, int row)
{
    /* Within each 8-column tile the same sign mask repeats up to negation. */
    unsigned mask = 0;
    for (int i = 0; i < 8; ++i)
        if (walsh(row, i) < 0)
            mask |= 1u << i;
    for (int i = 0; i < n; i += 8) {
        __mmask8 flip = (__mmask8)(walsh(row, i) > 0 ? mask : ~mask);
        __m512d x = _mm512_loadu_pd(d + i);
        _mm512_storeu_pd(z + i, _mm512_mask_sub_pd(x, flip, _mm512_setzero_pd(), x));
    }
}
#endif

static void direction(double *z, const double *d, int n, int row, bool vector)
{
#ifdef VECTOR
    if (vector && n >= 8) {
        vector_direction(z, d, n, row);
        return;
    }
#else
    (void)vector;
#endif
    for (int i = 0; i < n; ++i)
        z[i] = walsh(row, i) > 0 ? d[i] : -d[i];
}

/* Two separate rewards for f(x) = -||x||^2. No directional derivative shortcut. */
static double reward_difference(const double *theta, const double *z, int n, double sigma)
{
    double pos = 0.0, neg = 0.0;
    for (int i = 0; i < n; ++i) {
        double delta = sigma * z[i];
        double a = theta[i] + delta;
        double b = theta[i] - delta;
        pos -= a * a;
        neg -= b * b;
    }
    return pos - neg;
}

static void floating(int n, bool step, bool rollout, bool vector)
{
    /* One zeroed allocation, with a byte per row for duplicate rejection. */
    double *v = calloc((size_t)n, 4 * sizeof(double) + 1);
    if (!v)
        exit(1);
    double *theta = v + n, *sign = theta + n, *z = sign + n;
    unsigned char *used = (unsigned char *)(z + n);
    if (step) {
        int pairs = bounded(1, n);
        double sigma = real();
        double eta = real();
        if (sigma <= 0)
            invalid();
        for (int i = 0; i < n; ++i)
            theta[i] = real();
        for (int i = 0; i < n; ++i)
            sign[i] = read_sign();
        for (int k = 0; k < pairs; ++k) {
            int r = bounded(0, n - 1);
            if (used[r])
                invalid();
            used[r] = 1;
            if (rollout) {
                direction(z, sign, n, r, vector);
                v[r] = reward_difference(theta, z, n, sigma);
            } else {
                double pos = real();
                double neg = real();
                v[r] = pos - neg;
            }
        }
        finish_input();
        hd_step(theta, v, sign, n, step_scale(eta, sigma, pairs), vector);
    } else {
        for (int i = 0; i < n; ++i)
            v[i] = real();
        finish_input();
        fwht(v, n, vector);
    }

    const double *out = step ? theta : v;
    for (int i = 0; i < n; ++i)
        if (!isfinite(out[i]))
            overflow();
    for (int i = 0; i < n; ++i)
        printf("%a%c", out[i], i + 1 == n ? '\n' : ' ');
    free(v);
}

/* Timing and random draws are independent of the certificate requests. */
/* SplitMix64 with the upper 53 bits mapped to [-1,1) for Marsaglia polar. */
static uint64_t draw(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void gaussian(double *z, int n, uint64_t *state)
{
    for (int i = 0; i < n; i += 2) {
        double u, v, s;
        do {
            u = (draw(state) >> 11) * 0x1p-52 - 1.0;
            v = (draw(state) >> 11) * 0x1p-52 - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        double factor = sqrt(-2.0 * log(s) / s);
        z[i] = u * factor;
        z[i + 1] = v * factor;
    }
}

enum { PAIRS = 32, SAMPLES = 9, MAX_BENCH = 65536 };
typedef struct {
    uint64_t state;
    double theta[MAX_BENCH], v[MAX_BENCH], z[MAX_BENCH], sign[MAX_BENCH];
    unsigned char used[MAX_BENCH];
} Simulation;

static void simulate(Simulation *sim, int n, bool hd, bool vector)
{
    const double sigma = 1.0 / 128, eta = 1.0 / 8192;
    const double scale = step_scale(eta, sigma, PAIRS);
    double *theta = sim->theta, *v = sim->v, *z = sim->z, *sign = sim->sign;
    memset(v, 0, sizeof(double) * n);
    if (hd) {
        memset(sim->used, 0, (size_t)n);
        for (int i = 0; i < n; ++i)
            sign[i] = (draw(&sim->state) & 1) ? -1.0 : 1.0;
        for (int k = 0; k < PAIRS; ++k) {
            int row;
            do {
                row = (int)(draw(&sim->state) & (uint64_t)(n - 1));
            } while (sim->used[row]);
            sim->used[row] = 1;
            direction(z, sign, n, row, vector);
            v[row] = reward_difference(theta, z, n, sigma);
        }
        hd_step(theta, v, sign, n, scale, vector);
    } else {
        for (int k = 0; k < PAIRS; ++k) {
            gaussian(z, n, &sim->state);
            double diff = reward_difference(theta, z, n, sigma);
            for (int i = 0; i < n; ++i)
                v[i] += diff * z[i];
        }
        for (int i = 0; i < n; ++i)
            theta[i] += scale * v[i];
    }
}

static double seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        exit(1);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static double median(double times[SAMPLES])
{
    for (int i = 1; i < SAMPLES; ++i) {
        double x = times[i];
        int j = i;
        while (j > 0 && times[j - 1] > x) {
            times[j] = times[j - 1];
            --j;
        }
        times[j] = x;
    }
    return times[SAMPLES / 2];
}

static double checksum(const Simulation *sim, int n)
{
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += sim->theta[i] * sim->theta[i];
    if (!isfinite(sum))
        overflow();
    return sum;
}

static void benchmark(bool vector)
{
    Simulation *sims = calloc(2, sizeof(Simulation));
    if (!sims)
        exit(1);
    puts("backend,d,p,reps,hd_us,gaussian_us,hd_gflops,gaussian_gflops,"
         "speedup,hd_checksum,gaussian_checksum");
    for (int bits = 12; bits <= 16; ++bits) {
        int n = 1 << bits, reps = MAX_BENCH / n;
        double times[2][SAMPLES];
        for (int m = 0; m < 2; ++m) {
            sims[m].state = 1234;
            for (int i = 0; i < n; ++i)
                sims[m].theta[i] = ((i * 17) % 31 - 15) / 128.0;
            simulate(&sims[m], n, m == 0, vector);
        }
        for (int sample = 0; sample < SAMPLES; ++sample) {
            for (int order = 0; order < 2; ++order) {
                int m = (sample + order) % 2;
                double start = seconds();
                for (int rep = 0; rep < reps; ++rep)
                    simulate(&sims[m], n, m == 0, vector);
                times[m][sample] = (seconds() - start) * 1e6 / reps;
            }
        }
        /* Logical FLOPs for scoring and updating only. Direction generation
         * and random draws are timed but excluded from the operation count. */
        double hd = median(times[0]), dense = median(times[1]);
        double common = 7.0 * PAIRS * n + PAIRS + 3;
        double hd_ops = common + (bits + 3.0) * n;
        double dense_ops = common + (2.0 * PAIRS + 2.0) * n;
        printf("%s,%d,%d,%d,%.3f,%.3f,%.4f,%.4f,%.3f,%a,%a\n",
               vector ? "avx512" : "scalar", n, PAIRS, reps,
               hd, dense, hd_ops / (1000 * hd), dense_ops / (1000 * dense),
               dense / hd, checksum(sims, n), checksum(sims + 1, n));
    }
    free(sims);
}

int main(int argc, char **argv)
{
    bool scalar = argc > 1 && !strcmp(argv[1], "--scalar");
    if (argc != 2 + scalar) {
        fputs("usage: es [--scalar] backend|fwht|step|rollout|quad|bench\n", stderr);
        return 2;
    }
    bool vector = !scalar && has_vector();
    const char *command = argv[1 + scalar];
    if (!strcmp(command, "backend")) {
        puts(vector ? "avx512" : "scalar");
    } else if (!strcmp(command, "bench")) {
        benchmark(vector);
    } else {
        bool quad = !strcmp(command, "quad");
        bool rollout = !strcmp(command, "rollout");
        bool step = rollout || !strcmp(command, "step");
        if (!quad && !step && strcmp(command, "fwht"))
            invalid();
        int n = bounded(1, quad ? MAX_QUAD : MAX_N);
        if (n & (n - 1))
            invalid();
        if (quad)
            quadratic(n);
        else
            floating(n, step, rollout, vector);
    }
    return fflush(stdout) || ferror(stdout) ? 1 : 0;
}
