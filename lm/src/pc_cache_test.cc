#include"rd.h"
#include"seed.h"
#include"generator.h"
#include<cmath>
#include<cstdio>
#include<random>
#include<vector>

using namespace std;
using namespace npbnlp;

static int copied_ln_draw(vector<double> t) {
	if (t.size() == 1)
		return 0;
	double z = 0;
	for (int i = 0; i < (int)t.size(); ++i)
		z = math::lse(z, t[i], (i == 0));
	vector<double> p(t.size(), 0);
	double c = 0;
	// This uses the same expression and order as rd::ln_draw.
	for (int i = 0; i < (int)t.size(); ++i) {
		p[i] = exp(t[i]-z);
		c += p[i];
	}
	return rd::draw(c, p);
}

int main() {
	mt19937 random(102);
	uniform_int_distribution<int> length(1, 5000);
	uniform_real_distribution<double> log_probability(-100, 0);
	for (int n = 0; n < 10000; ++n) {
		vector<double> t(length(random));
		for (double& v : t)
			v = log_probability(random);
		seed::create()->set(7000 + n);
		generator::reseed();
		int first = rd::ln_draw(t);
		seed::create()->set(7000 + n);
		generator::reseed();
		int second = copied_ln_draw(t);
		if (first != second) {
			fprintf(stderr, "pc normalization mismatch n=%d first=%d second=%d\n", n, first, second);
			return 1;
		}
	}
	puts("pc normalization: all 10000 vectors matched");
	return 0;
}
