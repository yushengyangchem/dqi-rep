// Fixed-point flooding min-sum for binary syndrome decoding.
#include <algorithm>
#include <cstdint>
#include <vector>

struct Decoder {
  int n, m, rounds, prior, clip, numerator, denominator;
  std::vector<std::vector<int>> rows, cols;
  std::vector<int> vm, cm;

  Decoder(int n_, int m_, int count, const int *checks, const int *variables,
          int rounds_, int prior_, int clip_, int num, int den)
      : n(n_), m(m_), rounds(rounds_), prior(prior_), clip(clip_),
        numerator(num), denominator(den), rows(n), cols(m), vm(count),
        cm(count) {
    for (int e = 0; e < count; ++e) {
      rows[checks[e]].push_back(e);
      cols[variables[e]].push_back(e);
    }
  }

  void decode(const uint8_t *syndrome, uint8_t *error) {
    std::fill(vm.begin(), vm.end(), prior);
    for (int t = 0; t < rounds; ++t) {
      for (int i = 0; i < n; ++i) {
        const auto &edges = rows[i];
        if (edges.empty())
          continue;
        bool sign = (syndrome[i / 8] >> (i % 8)) & 1;
        int min1 = clip, min2 = clip, argmin = -1;
        for (int e : edges) {
          sign ^= vm[e] < 0;
          int mag = std::abs(vm[e]);
          if (mag < min1) {
            min2 = min1;
            min1 = mag;
            argmin = e;
          } else if (mag < min2) {
            min2 = mag;
          }
        }
        for (int e : edges) {
          int mag = e == argmin ? min2 : min1;
          if (edges.size() > 1)
            mag = mag * numerator / denominator;
          cm[e] = (sign ^ (vm[e] < 0)) ? -mag : mag;
        }
      }
      std::fill(error, error + (m + 7) / 8, 0);
      for (int j = 0; j < m; ++j) {
        int total = prior;
        for (int e : cols[j])
          total += cm[e];
        if (total < 0)
          error[j / 8] |= 1 << (j % 8);
        for (int e : cols[j])
          vm[e] = std::clamp(total - cm[e], -clip, clip);
      }
    }
  }
};

extern "C" {
void *create_decoder(int n, int m, int count, const int *checks,
                     const int *variables, int rounds, int prior, int clip,
                     int numerator, int denominator) {
  return new Decoder(n, m, count, checks, variables, rounds, prior, clip,
                     numerator, denominator);
}
void decode_syndrome(void *handle, const uint8_t *syndrome, uint8_t *error) {
  static_cast<Decoder *>(handle)->decode(syndrome, error);
}
void destroy_decoder(void *handle) { delete static_cast<Decoder *>(handle); }
}
