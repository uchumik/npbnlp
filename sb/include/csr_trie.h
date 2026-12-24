#ifndef NPBNLP_CSR_TRIE_H
#define NPBNLP_CSR_TRIE_H
#include<vector>
#include<cstdint>
#include<algorithm>
#include<cstddef>
#include<limits>
#include<utility>
namespace npbnlp {
	class csr_trie {
	public:
		std::vector<uint32_t> first_child;
		std::vector<uint16_t> sym;
		std::vector<uint64_t> has_terminal;
		std::vector<uint32_t> rank_dir;
		void allocate(size_t n) {
			if (n == 0 || n > std::numeric_limits<uint32_t>::max()) throw "invalid CSR trie node count";
			first_child.assign(n + 1, static_cast<uint32_t>(n));
			sym.assign(n, 0);
			has_terminal.assign((n + 63) / 64, 0);
			rank_dir.assign((n + 63) / 64 + 1, 0);
		}
		size_t size() const { return sym.size(); }
		void set_terminal(uint32_t node) {
			if (node >= size()) throw "CSR terminal node out of range";
			has_terminal[node / 64] |= uint64_t(1) << (node % 64);
		}
		void build_rank() {
			uint32_t total = 0;
			for (size_t i = 0; i < has_terminal.size(); ++i) {
				rank_dir[i] = total;
				total += static_cast<uint32_t>(__builtin_popcountll(has_terminal[i]));
			}
			rank_dir[has_terminal.size()] = total;
		}
		bool terminal(uint32_t node) const { return (has_terminal[node / 64] >> (node % 64)) & 1; }
		void validate() const {
			if (sym.empty() || first_child.size() != sym.size() + 1 || first_child.back() != sym.size()) throw "invalid CSR arrays";
			if (has_terminal.size() != (sym.size() + 63) / 64 || rank_dir.size() != has_terminal.size() + 1) throw "invalid CSR rank arrays";
			if (first_child[0] != 1) throw "invalid CSR root range";
			for (size_t i = 0; i < sym.size(); ++i) {
				if (first_child[i] > first_child[i + 1] || first_child[i + 1] > sym.size()) throw "invalid CSR child range";
				for (uint32_t j = first_child[i] + 1; j < first_child[i + 1]; ++j) if (sym[j - 1] >= sym[j]) throw "unsorted CSR children";
			}
			uint32_t count = 0;
			for (size_t i = 0; i < has_terminal.size(); ++i) {
				if (rank_dir[i] != count) throw "invalid CSR rank directory";
				count += static_cast<uint32_t>(__builtin_popcountll(has_terminal[i]));
			}
			if (rank_dir.back() != count) throw "invalid CSR terminal count";
		}
		uint32_t payload_index(uint32_t node) const {
			uint32_t bit = node % 64;
			uint64_t mask = bit ? ((uint64_t(1) << bit) - 1) : 0;
			return rank_dir[node / 64] + static_cast<uint32_t>(__builtin_popcountll(has_terminal[node / 64] & mask));
		}
		int32_t child(uint32_t parent, uint16_t label) const {
			uint32_t lo = first_child[parent], hi = first_child[parent + 1];
			while (lo < hi) {
				uint32_t mid = lo + (hi - lo) / 2;
				if (sym[mid] < label) lo = mid + 1; else hi = mid;
			}
			return lo < first_child[parent + 1] && sym[lo] == label ? static_cast<int32_t>(lo) : -1;
		}
	};
}
#endif
