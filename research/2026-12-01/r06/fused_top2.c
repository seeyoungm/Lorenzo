/* Lorenzo R06. Compile in standard IEEE mode: never use -ffast-math. */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Rank and certify in one pass, keep first winner on ties. The first NaN
   index is returned for consistency with NumPy argmax, but any nonfinite
   prefix entry invalidates certification, so the index is not used in lieu
   of full evaluation. A conversion float->double is exact for binary32. */
#define RUN_GATE(NAME, TYPE, EPSILON)                                           \
void NAME(const TYPE *x, size_t m, size_t n, double radius,                     \
          ptrdiff_t *winner, uint8_t *done) {                                   \
    for (size_t r = 0; r < m; ++r) {                                             \
        const TYPE *row = x + r*n;                                              \
        size_t im = 0; int valid = 1;                                           \
        double first = -INFINITY, second = -INFINITY;                           \
        for (size_t j = 0; j < n; ++j) {                                        \
            double a = row[j];                                                 \
            if (isnan(a)) { im = j; valid = 0; break; }                          \
            if (!isfinite(a)) valid = 0;                                        \
            if (a > first) { second = first; first = a; im = j; }               \
            else if (a > second) second = a;                                    \
        }                                                                      \
        winner[r] = (ptrdiff_t)im;                                              \
        done[r] = 0;                                                           \
        if (valid) {                                                           \
            double threshold = 2*radius;                                       \
            double margin = first - second;                                    \
            double guard = (16*(EPSILON)) * (fabs(first) + fabs(second)          \
                                               + threshold + 1);                \
            done[r] = isfinite(margin) && isfinite(guard)                       \
                       && margin > threshold + guard;                          \
        }                                                                      \
    }                                                                          \
}
RUN_GATE(lorenzo_f64, double, DBL_EPSILON)
RUN_GATE(lorenzo_f32, float, FLT_EPSILON)
