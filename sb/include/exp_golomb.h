#ifndef NPB_EXP_GOLOMB_H
#define NPB_EXP_GOLOMB_H

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace npb {
class bit_writer {
public:
	std::vector<uint64_t> words;
	uint64_t bits = 0;
	void put(uint64_t value, unsigned count) {
		if (count > 64) throw "invalid bit count";
		for (unsigned i = count; i > 0; --i) {
			if ((bits & 63) == 0) words.push_back(0);
			if ((value >> (i - 1)) & 1) words.back() |= uint64_t(1) << (63 - (bits & 63));
			++bits;
		}
	}
};

class bit_reader {
	const uint64_t* words_;
	uint64_t size_;
public:
	uint64_t pos;
	bit_reader(const uint64_t* words, uint64_t size, uint64_t offset = 0) : words_(words), size_(size), pos(offset) {}
	uint64_t get(unsigned count) {
		if (count > 64 || pos + count > size_) throw "bit stream truncated";
		uint64_t value = 0;
		for (unsigned i = 0; i < count; ++i) {
			value = (value << 1) | ((words_[pos >> 6] >> (63 - (pos & 63))) & 1);
			++pos;
		}
		return value;
	}
	void seek(uint64_t offset) { if (offset > size_) throw "bit offset out of range"; pos = offset; }
};

inline uint64_t eg_cost(uint64_t x, unsigned k) {
	uint64_t q = (x >> k) + 1;
	unsigned lg = 0;
	while (q >>= 1) ++lg;
	return uint64_t(2) * lg + 1 + k;
}
// k minimizing sum_i freq[i]*eg_cost(i, k), for ranks i = 0, 1, ...
inline unsigned eg_best_k_ranks(const std::vector<uint64_t>& freq) {
	unsigned best = 0;
	double best_cost = 0;
	for (unsigned k = 0; k < 64; ++k) {
		double cost = 0;
		for (size_t i = 0; i < freq.size(); ++i) cost += (double)freq[i] * eg_cost(i, k);
		if (k == 0 || cost < best_cost) best_cost = cost, best = k;
	}
	return best;
}
inline unsigned eg_best_k(const std::vector<uint64_t>& values) {
	if (values.empty()) return 0;
	unsigned best = 0;
	uint64_t best_cost = UINT64_MAX;
	for (unsigned k = 0; k < 64; ++k) {
		uint64_t cost = 0;
		for (uint64_t x : values) {
			uint64_t c = eg_cost(x, k);
			if (UINT64_MAX - cost < c) { cost = UINT64_MAX; break; }
			cost += c;
		}
		if (cost < best_cost) best_cost = cost, best = k;
	}
	return best;
}
inline void eg_write(bit_writer& out, uint64_t x, unsigned k) {
	uint64_t q = (x >> k) + 1;
	unsigned lg = 0;
	for (uint64_t t = q; t > 1; t >>= 1) ++lg;
	for (unsigned i = 0; i < lg; ++i) out.put(0, 1);
	out.put(q, lg + 1);
	if (k) out.put(x & ((uint64_t(1) << k) - 1), k);
}
inline uint64_t eg_read(bit_reader& in, unsigned k) {
	unsigned lg = 0;
	while (in.get(1) == 0) { if (++lg >= 64) throw "invalid Exp-Golomb code"; }
	uint64_t q = (uint64_t(1) << lg) | (lg ? in.get(lg) : 0);
	uint64_t rem = k ? in.get(k) : 0;
	if (lg + k >= 64 && q > (UINT64_MAX >> k)) throw "Exp-Golomb overflow";
	return ((q - 1) << k) | rem;
}
}
#endif
