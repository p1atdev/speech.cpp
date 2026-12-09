#pragma once

/**
 * `x` rounded as Python's round(x, digits) rounds a float, for `digits` from 0 to 3: the nearest double to the multiple of
 * 10^-digits nearest to x's exact value, ties to even.
 */
double python_round(double x, int digits);

/**
 * The shortest decimal that reads back as `v` in float32, as a double: the value a configuration or the official code
 * writes (0.7) for one a model file holds in float32 (0.699999988079071), which a request rounds back to `v`.
 */
double shortest_decimal(float v);
