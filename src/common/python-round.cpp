#include "python-round.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

double python_round(double x, int digits) {
    if (digits < 0 || digits > 3) throw std::invalid_argument("python_round() takes from 0 to 3 digits");
    // x = m * 2^e exactly; x * 10^digits rounded half to even, then divided, which IEEE division rounds once. m < 2^53,
    // so m * 1000 < 2^63.
    if (!std::isfinite(x) || x == 0) return x;
    uint64_t scale = 1;
    for (int i = 0; i < digits; i++) scale *= 10;
    int e;
    const double f = std::frexp(std::fabs(x), &e);
    const uint64_t m = (uint64_t) std::ldexp(f, 53);
    const int shift = 53 - e;
    const uint64_t scaled = m * scale;
    uint64_t q;
    if (shift <= 0) {
        q = scaled << -shift;
    } else if (shift >= 64) {
        q = 0;
    } else {
        q = scaled >> shift;
        const uint64_t rest = scaled & ((uint64_t(1) << shift) - 1), half = uint64_t(1) << (shift - 1);
        if (rest > half || (rest == half && (q & 1))) q++;
    }
    const double r = (double) q / (double) scale;
    return x < 0 ? -r : r;
}

double shortest_decimal(float v) {
    char text[32];
    for (int digits = 1;; digits++) {
        std::snprintf(text, sizeof text, "%.*g", digits, (double) v);
        if ((float) std::strtod(text, nullptr) == v) return std::strtod(text, nullptr);
    }
}
