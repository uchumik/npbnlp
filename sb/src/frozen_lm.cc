#include"frozen_lm.h"
#include"math.h"
#include<string>
#include<cstdio>
using namespace std;
using namespace npbnlp;

frozen_lm::frozen_lm(int n):_n(n),_v(1),_nz(new sda<frozen_restaurant>(0)) {}

double frozen_lm::_lp(word& w, int i, int n) {
	double lp = -log((double)_v);
	if (n == 0) return lp;
	auto z = _nz->cs_search(w, i-1, n-1);
	for (size_t j = 0; j < z.size(); ++j) {
		auto& r = _nz->val(z[j].second);
		lp += log(r.A) - log(r.D);
		double v = r.v(w[i]);
		if (v > 0.0)
			lp = math::lse(lp, log(v) - log(r.D));
	}
	return lp;
}

double frozen_lm::_lp(sentence& s, int i, int n) {
	double lp = -log((double)_v);
	if (n == 0) return lp;
	auto z = _nz->cs_search(s, i-1, n-1);
	for (size_t j = 0; j < z.size(); ++j) {
		auto& r = _nz->val(z[j].second);
		lp += log(r.A) - log(r.D);
		double v = r.v(s[i]);
		if (v > 0.0)
			lp = math::lse(lp, log(v) - log(r.D));
	}
	return lp;
}

double frozen_lm::lp(word& w) {
	double result = 0;
	for (auto i = 0; i <= w.len; ++i) result += lp(w, i);
	return result;
}
double frozen_lm::lp(sentence& s) {
	double result = 0;
	for (auto i = 0; i <= s.size(); ++i) result += lp(s, i);
	return result;
}
double frozen_lm::lp(word& w, int i) { return _lp(w, i, _n); }
double frozen_lm::lp(sentence& s, int i) { return _lp(s, i, _n); }

int frozen_lm::load(const char *file, bool infer_only) {
	(void)infer_only;
	FILE *fp = fopen(file, "rb");
	if (!fp) return 1;
	if (fread(&_n, sizeof(int), 1, fp) != 1 || fread(&_v, sizeof(int), 1, fp) != 1) {
		fclose(fp);
		return 1;
	}
	fclose(fp);
	string nz(file);
	nz += ".nz";
	return _nz->load(nz.c_str(), frozen_restaurant::val_reader, frozen_restaurant::key_reader);
}
