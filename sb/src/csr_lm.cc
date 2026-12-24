#include"csr_lm.h"
#include"math.h"
#include<cstdio>
#include<cstring>
#include<cmath>
using namespace std;
using namespace npbnlp;

csr_lm::csr_lm(int n):_n(n),_v(1) {}

int csr_lm::load(const char *file, bool infer_only) {
	(void)infer_only;
	FILE *fp = fopen(file, "rb");
	if (!fp) return 1;
	auto read = [&](void *p, size_t size, size_t count) {
		if (count && fread(p, size, count, fp) != count) throw "failed to read CSR model";
	};
	try {
		char magic[8]; uint32_t version, V, M, N, P;
		read(magic, 1, 8);
		if (memcmp(magic, "NPBCSRA1", 8) != 0) throw "invalid CSR model magic";
		read(&version, 4, 1); read(&V, 4, 1); read(&M, 4, 1); read(&N, 4, 1); read(&P, 4, 1);
		if (version != 2 || V == 0 || V > (uint32_t)INT32_MAX || M > 65535 || N == 0) throw "unsupported CSR model header";
		vector<uint32_t> rank_to_raw(M);
		read(rank_to_raw.data(), 4, M);
		_trie.allocate(N);
		read(_trie.first_child.data(), 4, (size_t)N+1);
		read(_trie.sym.data(), 2, N);
		uint32_t words;
		read(&words, 4, 1);
		if (words != (N+63)/64) throw "invalid CSR terminal bit count";
		read(_trie.has_terminal.data(), 8, words);
		read(_trie.rank_dir.data(), 4, (size_t)words+1);
		_trie.validate();
		if (_trie.rank_dir.back() != P) throw "invalid CSR payload count";
		_A.resize(P); _D.resize(P); _items.resize(P);
		for (uint32_t i = 0; i < P; ++i) {
			uint32_t count;
			read(&_A[i], sizeof(double), 1); read(&_D[i], sizeof(double), 1); read(&count, 4, 1);
			_items[i].resize(count);
			for (uint32_t j = 0; j < count; ++j) {
				uint16_t rank; double value;
				read(&rank, 2, 1); read(&value, sizeof(double), 1);
				_items[i][j] = make_pair(rank, value);
			}
		}
		_raw_to_rank.clear(); _raw_to_rank.reserve(M);
		for (uint32_t i = 0; i < M; ++i) _raw_to_rank.emplace(rank_to_raw[i], (uint16_t)i);
		_v = (int)V;
		fclose(fp);
	} catch (...) { fclose(fp); throw; }
	return 0;
}

double csr_lm::_lp(word& w, int i, int n) {
	double lp = -log((double)_v);
	if (n == 0) return lp;
	vector<pair<int,uint32_t>> z;
	uint32_t node = 0; int len = 0;
	if (_trie.terminal(node)) z.emplace_back(len, _trie.payload_index(node));
	for (int j = i-1; j > i-n; --j) {
		auto it = _raw_to_rank.find(w[j]);
		if (it == _raw_to_rank.end()) break;
		int32_t child = _trie.child(node, it->second);
		if (child < 0) break;
		node = (uint32_t)child; ++len;
		if (_trie.terminal(node)) z.emplace_back(len, _trie.payload_index(node));
	}
	auto target = _raw_to_rank.find(w[i]);
	for (size_t j = 0; j < z.size(); ++j) {
		uint32_t p = z[j].second;
		double A = _A[p], D = _D[p];
		lp += log(A) - log(D);
		double v = 0.0;
		if (target != _raw_to_rank.end()) {
			auto& items = _items[p];
			auto it = lower_bound(items.begin(), items.end(), target->second, [](const auto& a, uint16_t b) { return a.first < b; });
			if (it != items.end() && it->first == target->second) v = it->second;
		}
		if (v > 0.0)
			lp = math::lse(lp, log(v) - log(D));
	}
	return lp;
}

double csr_lm::_lp(sentence& s, int i, int n) {
	double lp = -log((double)_v);
	if (n == 0) return lp;
	vector<pair<int,uint32_t>> z;
	uint32_t node = 0; int len = 0;
	if (_trie.terminal(node)) z.emplace_back(len, _trie.payload_index(node));
	for (int j = i-1; j > i-n; --j) {
		auto it = _raw_to_rank.find((uint32_t)s[j]);
		if (it == _raw_to_rank.end()) break;
		int32_t child = _trie.child(node, it->second);
		if (child < 0) break;
		node = (uint32_t)child; ++len;
		if (_trie.terminal(node)) z.emplace_back(len, _trie.payload_index(node));
	}
	auto target = _raw_to_rank.find((uint32_t)s[i]);
	for (size_t j = 0; j < z.size(); ++j) {
		uint32_t p = z[j].second;
		double A = _A[p], D = _D[p];
		lp += log(A) - log(D);
		double v = 0.0;
		if (target != _raw_to_rank.end()) {
			auto& items = _items[p];
			auto it = lower_bound(items.begin(), items.end(), target->second, [](const auto& a, uint16_t b) { return a.first < b; });
			if (it != items.end() && it->first == target->second) v = it->second;
		}
		if (v > 0.0)
			lp = math::lse(lp, log(v) - log(D));
	}
	return lp;
}
double csr_lm::lp(word& w) { double result = 0; for (auto i = 0; i <= w.len; ++i) result += lp(w, i); return result; }
double csr_lm::lp(sentence& s) { double result = 0; for (auto i = 0; i <= s.size(); ++i) result += lp(s, i); return result; }
double csr_lm::lp(word& w, int i) { return _lp(w, i, _n); }
double csr_lm::lp(sentence& s, int i) { return _lp(s, i, _n); }
