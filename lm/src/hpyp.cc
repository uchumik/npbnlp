#include"hpyp.h"
#include"math.h"
#include"beta.h"
#include"poisson.h"
#include"convinience.h"
#include"chartype.h"
#include"wordtype.h"
#include"lpb_cache.h"
#include"pc_cache.h"
#include"vpyp.h"
#include<random>
#include<chrono>
#ifdef _OPENMP
#include<omp.h>
#endif

using namespace std;
using namespace npbnlp;
using gamma_dist = gamma_distribution<>;

namespace npbnlp {
	static lpb_key word_key(const hpyp *p, word& w, unsigned char kind, bool m) {
		lpb_key k{p, kind, {w.len}};
		for (int i = 0; i < w.len; ++i)
			k._value.push_back((int)w[i]);
		if (m)
			k._value.insert(k._value.end(), w.m.begin(), w.m.end());
		return k;
	}
	static lpb_key chunk_key(const hpyp *p, chunk& b, unsigned char kind, bool n) {
		lpb_key k{p, kind, {b.len}};
		for (int i = 0; i < b.len + 1; ++i) {
			k._value.push_back(b[i]);
			word& w = b.wd(i);
			k._value.push_back(w.len);
			for (int j = 0; j < w.len; ++j) k._value.push_back((int)w[j]);
			if (n) {
				k._value.push_back(b.n[i]);
				k._value.insert(k._value.end(), w.m.begin(), w.m.end());
			}
		}
		return k;
	}
}

#define VOCAB 1
#define STRENGTH 1
#define DISCOUNT 0.5
#define POISSON_A 0.2
#define POISSON_B 0.1
#define MAXLEN 100
#define DEFAULT_H log(1e-4)

hpyp::hpyp():_n(1),_a(1),_b(1),_hl(DEFAULT_H),_base(NULL),_v(VOCAB),_h(new context),_discount(new vector<double>(_n, DISCOUNT)),_strength(new vector<double>(_n, STRENGTH)),_bc(nullptr),_cbc(nullptr),/*_poisson(nullptr),*/_lambda(nullptr),/*_w(nullptr),*/_f(0)/*_f(nullptr)*/,_length(nullptr)/*,_lambda(nullptr)*/  {
	++lpb_generation;
}

hpyp::hpyp(int n, double a, double b):_n(n),_a(a),_b(b),_hl(DEFAULT_H),_base(NULL),_v(VOCAB),_h(new context),_discount(new vector<double>(_n, DISCOUNT)),_strength(new vector<double>(_n, STRENGTH)),_bc(nullptr),_cbc(nullptr),/*_poisson(nullptr),*/_lambda(nullptr),/*_w(nullptr),*/_f(0)/*_f(nullptr)*/,_length(nullptr)/*,_lambda(nullptr)*/  {
	++lpb_generation;
}

hpyp::hpyp(const hpyp& lm):_n(lm._n),_a(lm._a),_b(lm._b),_hl(lm._hl),_v(lm._v),_h(lm._h),_discount(lm._discount),_strength(lm._strength),_bc(lm._bc),_cbc(lm._cbc),_lambda(lm._lambda),_f(lm._f),_length(lm._length) {
	++lpb_generation;
}

hpyp::hpyp(hpyp&& lm):_n(lm._n),_a(lm._a),_b(lm._b),_hl(lm._hl),_v(lm._v),_h(lm._h),_discount(lm._discount),_strength(lm._strength),_bc(lm._bc),_cbc(lm._cbc),_lambda(lm._lambda),_f(lm._f),_length(lm._length) {
	++lpb_generation;
}

hpyp& hpyp::operator=(const hpyp& lm) {
	++lpb_generation;
	_n = lm._n;
	_a = lm._a;
	_b = lm._b;
	_hl = lm._hl;
	_v = lm._v;
	_h = lm._h;
	_bc = lm._bc;
	_cbc = lm._cbc;
	_discount = lm._discount;
	_strength = lm._strength;
	_lambda = lm._lambda;
	_length = lm._length;
	_f = lm._f;
	_base = lm._base;
	return *this;
}

hpyp& hpyp::operator=(const hpyp&& lm) noexcept {
	++lpb_generation;
	_n = lm._n;
	_a = lm._a;
	_b = lm._b;
	_hl = lm._hl;
	_v = lm._v;
	_h = lm._h;
	_bc = lm._bc;
	_cbc = lm._cbc;
	_discount = lm._discount;
	_strength = lm._strength;
	_lambda = lm._lambda;
	_length = lm._length;
	_f = lm._f;
	_base = lm._base;
	return *this;
}

hpyp::~hpyp() {
	++lpb_generation;
}

void hpyp::save(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "wb")) == NULL)
		throw "failed to open save file in hpyp::save";
	save(fp);
	fclose(fp);
}

void hpyp::save(FILE *fp) {
	if (fwrite(&_n, sizeof(int), 1, fp) != 1)
		throw "failed to write _n in hpyp::save";
	if (fwrite(&_a, sizeof(double), 1, fp) != 1)
		throw "failed to write _a in hpyp::save";
	if (fwrite(&_b, sizeof(double), 1, fp) != 1)
		throw "failed to write _b in hpyp::save";
	if (fwrite(&_v, sizeof(int), 1, fp) != 1)
		throw "failed to write _v in hpyp::save";
	if (fwrite(&(*_discount)[0], sizeof(double), _discount->size(), fp) != _discount->size())
		throw "failed to write _discount in hpyp::save";
	if (fwrite(&(*_strength)[0], sizeof(double), _strength->size(), fp) != _strength->size())
		throw "failed to write _strength in hpyp::save";
	int poisson_size = (_lambda)? _lambda->size() : 0;
	if (fwrite(&poisson_size, sizeof(int), 1, fp) != 1)
		throw "failed to write size of poisson_dist in hpyp::save";
	if (poisson_size != 0) {
		if (fwrite(&(*_lambda)[0], sizeof(double), _lambda->size(), fp) != _lambda->size())
			throw "failed to write _poisson in hpyp::save";
		if (fwrite(&_f, sizeof(int), 1, fp) != 1)
			throw "failed to write length_dist denominator in hpyp::save";
		int n = _length->size();
		if (fwrite(&n, sizeof(int), 1, fp) != 1)
			throw "failed to write number of length_dist in hpyp::save";
		if (fwrite(&(*_length)[0], sizeof(double), _length->size(), fp) != _length->size())
			throw "failed to write _length in hpyp::save";

	}
	_h->save(fp);
}

void hpyp::load(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "rb")) == NULL)
		throw "failed to open model file in hpyp::load";
	load(fp);
	fclose(fp);
}

void hpyp::load(FILE *fp) {
	++lpb_generation;
	if (fread(&_n, sizeof(int), 1, fp) != 1)
		throw "failed to read _n in hpyp::load";
	if (fread(&_a, sizeof(double), 1, fp) != 1)
		throw "failed to read _a in hpyp::load";
	if (fread(&_b, sizeof(double), 1, fp) != 1)
		throw "failed to read _b in hpyp::load";
	if (fread(&_v, sizeof(int), 1, fp) != 1)
		throw "failed to read _v in hpyp::load";
	_discount->resize(_n);
	_strength->resize(_n);
	if (fread(&(*_discount)[0], sizeof(double), _n, fp) != (size_t)_n)
		throw "failed to read _discount in hpyp::load";
	if (fread(&(*_strength)[0], sizeof(double), _n, fp) != (size_t)_n)
		throw "failed to read _strength in hpyp::load";
	int poisson_size = 0;
	if (fread(&poisson_size, sizeof(int), 1, fp) != 1)
		throw "failed to read size of poisson_ddist in hpyp::load";
	if (poisson_size) {
		_lambda = shared_ptr<vector<double> >(new vector<double>(poisson_size, 0));
		if (fread(&(*_lambda)[0], sizeof(double), poisson_size, fp) != (size_t)poisson_size)
			throw "failed to read _poisson in hpyp::load";
		if (fread(&_f, sizeof(int),1,fp) != 1)
			throw "failed to read length_dist denominator in hpyp::load";
		int n = 0;
		if (fread(&n, sizeof(int), 1, fp) != 1)
			throw "failed to number of length_dist in hpyp::load";
		_length = shared_ptr<vector<double> >(new vector<double>(n, 0.));
		if (fread(&(*_length)[0], sizeof(double), n, fp) != (size_t)n)
			throw "failed to read _length in hpyp::load";

	}
	_h->load(fp);
}

void hpyp::set_h(double h) {
	++lpb_generation;
	_hl = h;
	if (_base)
		_base->set_h(h);
}

int hpyp::n() const {
	return _n;
}

double hpyp::discount(int n) const {
	if (n < 0 || n >= _n) {
		throw "found access to out of range n >= _n: at discount param";
	}
	return (*_discount)[n];
}

double hpyp::strength(int n) const {
	if (n < 0 || n >= _n) {
		throw "found access to out of range n >= _n: at strength param";
	}
	return (*_strength)[n];
}

double hpyp::alpha(int n) const {
	return 0;
}

context* hpyp::find(nsentence& s, int i) const {
	context *h = _h.get();
	for (int m = 1; m < _n; ++m) {
		context *c = h->find(s[i-m]);
		if (c)
			h = c;
		else
			break;
	}
	return h;
}

context* hpyp::find(sentence& s, int i) const {
	context *h = _h.get(); // root
	for (int m = 1; m < _n; ++m) {
		context *c = h->find(s[i-m]);
		if (c)
			h = c;
		else
			break;
	}
	return h;
}

context* hpyp::find(chunk& b, int i) const {
	context *h = _h.get();
	for (int m = 1; m < _n; ++m) {
		context *c = h->find(b[i-m]);
		if (c)
			h = c;
		else
			break;
	}
	return h;
}

context* hpyp::find(word& w, int i) const {
	context *h = _h.get();
	for (int m = 1; m < _n; ++m) {
		context *c = h->find(w[i-m]);
		if (c)
			h = c;
		else
			break;
	}
	return h;
}

context* hpyp::make(nsentence& s, int i) {
	context *h = _h.get();
	for (int m = 1; m < _n; ++m) {
		h = h->make(s[i-m]);
	}
	return h;
}

context* hpyp::make(sentence& s, int i) {
	context *h = _h.get();//&(*_h);
	for (int m = 1; m < _n; ++m) {
		h = h->make(s[i-m]);
	}
	return h;
}

context* hpyp::make(chunk& b, int i) {
	context *h = _h.get();
	for (int m = 1; m < _n; ++m) {
		h = h->make(b[i-m]);
	}
	return h;
}

context* hpyp::make(word& w, int i) {
	context *h = _h.get();//&(*_h);
	for (int m = 1; m < _n; ++m) {
		h = h->make(w[i-m]);
	}
	return h;
}

void hpyp::set_base(hpyp *b) {
	++lpb_generation;
	_base = b;
	if (_base)
		_base->set_h(_hl);
}

void hpyp::set_v(int v) {
	if (v < 1)
		throw "found invalid vocab setting";
	_v = v;
	++lpb_generation;
}

int hpyp::v() const {
	return _v;
}

double hpyp::pr(chunk& c, const context *h) {
	return exp(hpyp::lp(c, h));
}

// Hierarchical Pitman-Yor predictive at context h, with discount d_n and
// strength theta_n at depth n:
//
//   p(w|h) = (c_w - d t_w)/(c + theta) + (theta + d t)/(c + theta) * p(w|parent)
//
// c_w and t_w are the customers and tables serving w at h, c and t their totals.
// The recursion bottoms out at the root, where the base measure takes over.
// Everything below is that expression in logs, so the two terms are combined
// with logsumexp rather than added.  The parent call is class-qualified: a
// derived vpyp overrides lp() with a mixture over depths, and re-entering that
// here would change the distribution the backoff walks.
double hpyp::pr(word& w, const context *h) {
	return exp(hpyp::lp(w, h));
}

double hpyp::pr(int k, const context *h) {
	return exp(hpyp::lp(k, h));
}

double hpyp::lp(chunk& ch, const context *h) {
	if (!h) {
		return _lpb(ch);
	}
	double lpr = 0;
	double c = h->c();
	double t = h->t();
	double cu = h->cu(ch.id);
	double tu = h->tu(ch.id);
	int n = h->n();
	double a = cu-(*_discount)[n]*tu;
	double b = (*_strength)[n]+(*_discount)[n]*t;
	double d = (*_strength)[n]+c;
	if (a == 0.)
		lpr = log(b)+hpyp::lp(ch,h->parent())-log(d);
	else
		lpr = math::lse(log(a)-log(d), log(b)+hpyp::lp(ch, h->parent())-log(d));
	return lpr;

}

double hpyp::lp(word& w, const context *h) {
	if (!h) {
		return _lpb(w);
	}
	bool chk = false;
	double lpr = 0;
	double c = h->c();
	double t = h->t();
	double cu = h->cu(w.id);
	double tu = h->tu(w.id);
	int n = h->n();
	double a = cu-(*_discount)[n]*tu;
	double b = (*_strength)[n]+(*_discount)[n]*t;
	double d = (*_strength)[n]+c;
	if (a == 0.)
		lpr = log(b)+hpyp::lp(w,h->parent())-log(d);
	else
		lpr = math::lse(log(a)-log(d), log(b)+hpyp::lp(w, h->parent())-log(d));
	return lpr;
}

double hpyp::lp(int k, const context *h) {
	if (!h)
		return -log(_v);
	double lpr = 0;
	double c = h->c();
	double t = h->t();
	double cu = h->cu(k);
	double tu = h->tu(k);
	int n = h->n();
	double a = cu-(*_discount)[n]*tu;
	double b = (*_strength)[n]+(*_discount)[n]*t;
	double d = (*_strength)[n]+c;
	// Evaluate log((a+b p)/d) with logsumexp(log(a/d), log(b)+log p-log d).
	if (a == 0.)
		lpr = log(b)+hpyp::lp(k,h->parent())-log(d);
	else
		lpr = math::lse(log(a)-log(d), log(b)+hpyp::lp(k, h->parent())-log(d));
	return lpr;
}

context* hpyp::h() const {
	return _h.get();
}

double hpyp::_prb(chunk& c) const {
	return exp(_lpb(c));
}

double hpyp::_prb(word& w) const {
	return exp(_lpb(w));
}

double hpyp::_lpb(chunk& b) const {
	if (!_base)
		return -log(_v);
	lpb_key key = chunk_key(this, b, 0, dynamic_cast<const vpyp*>(_base) != nullptr);
	double cached;
	if (lpb_cache_enabled() && lpb_cache_find(key, cached)) {
		if (lpb_cache_check())
			lpb_cache_verify(cached, _lpb_compute(b), key);
		return cached;
	}
	double lp = _lpb_compute(b);
	if (lpb_cache_enabled())
		lpb_cache_store(key, lp);
	return lp;
	//return lp;
}

double hpyp::_lpb_compute(chunk& b) const {
	double lp = 0;
	for (int i = 0; i < b.len+1; ++i) {
		int n = _base->n();
		const context *h = _base->h();
		for (int j = 1; j < n; ++j) {
			const context *c = h->find(b[i-j]);
			if (!c)
				break;
			else
				h = c;
		}
		//lp += _base->lp(b[i], h);
		lp += _base->lp(b.wd(i), h);
		if (lp < _hl)
			break;
	}
	return max(_hl,lp);
	//return lp;
}

double hpyp::_lpb(word& w) const {
	if (!_base)
		return -log(_v);
	lpb_key key = word_key(this, w, 1, false);
	double cached;
	if (lpb_cache_enabled() && lpb_cache_find(key, cached)) {
		if (lpb_cache_check())
			lpb_cache_verify(cached, _lpb_compute(w), key);
		return cached;
	}
	double lp = _lpb_compute(w);
	if (lpb_cache_enabled())
		lpb_cache_store(key, lp);
	return lp;
}

double hpyp::_lpb_compute(word& w) const {
	double correct = 0;
	if (_lambda != nullptr)
		correct = _correct(w);
	double lp = correct;
	for (int i = 0; i < w.len+1; ++i) {
		int n = _base->n();
		const context *h = _base->h();
		for (int j = 1; j < n; ++j) {
			const context *c = h->find(w[i-j]);
			if (!c)
				break;
			else
				h = c;
		}
		lp += _base->lp(w[i], h);
		if (lp < _hl)
			break;
	}
	return max(_hl,lp);
}

double hpyp::_correct(word& w) const {
	type t = wordtype::get(w);
	poisson_distribution po;
	double lp = po.lp((*_lambda)[t], w.len);
	if (w.len < (int)_length->size())
		lp -= (*_length)[w.len];
	else if (_f)
		lp += log(_f);
	return lp;
}

void hpyp::_sample(vector<unsigned int>& w) {
	_sample(w, nullptr, nullptr);
}

void hpyp::_sample(vector<unsigned int>& w, pc_cache *cache, pc_stats *stats) {
	unsigned int k = w[0];
	do {
		context *h = _base->h();
		for (int m = 1; m < _base->n() && (int)w.size()-m >= 0; ++m) {
			context *c = h->find(w[(int)w.size()-m]);
			if (c)
				h = c;
			else
				break;
		}
		if (cache)
			k = h->sample(_base, *cache, *stats);
		else {
			if (stats)
				++stats->draws;
			k = h->sample(_base);
		}
		if (k)
			w.push_back(k);
	} while ((w.size() == 1 && k == 0) || (k != 0 && w.size() < MAXLEN));
}

void hpyp::_estimate_length(int n) {
	auto started = chrono::steady_clock::now();
	if (_length == nullptr) {
		_length = shared_ptr<vector<double> >(new vector<double>);
		_f = 0;
	} else {
		_length->clear();
		_f = 0;
	}
	vector<vector<unsigned int> > k(n,vector<unsigned int>(1, 0));
	unique_ptr<pc_cache> cache;
	vector<pc_stats> stats;
	if (pc_cache_enabled())
		cache.reset(new pc_cache(_base->h()));
#ifdef _OPENMP
	if (pc_cache_enabled() || pc_cache_stats_enabled())
		stats.resize(omp_get_max_threads());
#else
	if (pc_cache_enabled() || pc_cache_stats_enabled())
		stats.resize(1);
#endif
#ifdef _OPENMP
#pragma omp parallel for
#endif
	for (auto i = 0; i < n; ++i) {
		if (pc_cache_enabled() || pc_cache_stats_enabled())
			_sample(k[i], cache.get(), &stats[
#ifdef _OPENMP
				omp_get_thread_num()
#else
				0
#endif
			]);
		else
			_sample(k[i]);
	}
	for (auto i = 0; i < n; ++i) {
		word w(k[i], 1, (int)k[i].size()-1);
		if ((int)_length->size() <= w.len) {
			// add-one smoothing: _f counts the pseudo count of every slot
			int prev = _length->size();
			_length->resize(w.len+1, 1.);
			_f += (int)_length->size()-prev;
		}
		(*_length)[w.len] += 1.;
		++_f;
	}
#ifdef _OPENMP
#pragma omp parallel for
#endif
	for (auto i = 0; i < (int)_length->size(); ++i) {
		if ((*_length)[i])
			(*_length)[i] = log((*_length)[i])-log(_f);
		else if (_f)
			(*_length)[i] = -log(_f);
	}
	if (pc_cache_stats_enabled()) {
		unsigned long draws = 0;
		unsigned long hits = 0;
		for (const pc_stats& s : stats) {
			draws += s.draws;
			hits += s.hits;
		}
		double wall = chrono::duration<double>(chrono::steady_clock::now()-started).count();
		cerr << "PC_CACHE wall_s=" << wall << " draws=" << draws << " hits=" << hits
			<< " entries=" << (cache ? cache->entries() : 0)
			<< " mem_mb=" << (cache ? cache->bytes() / (1024. * 1024.) : 0.) << "\n";
	}
}

void hpyp::_estimate_poisson() {
	if (_lambda == nullptr) {
		_lambda = shared_ptr<vector<double> >(new vector<double>(chartype::n, 0));
	}
	vector<double> a(chartype::n, POISSON_A);
	vector<double> b(chartype::n, POISSON_B);
	_h->estimate_l(a, b, _bc.get());
	shared_ptr<generator> g = generator::create();
	gamma_dist gm;
	for (auto i = 0; i < chartype::n; ++i) {
		gamma_dist::param_type param(a[i], 1./b[i]);
		gm.param(param);
		(*_lambda)[i] = gm((*g)());
	}
}

bool hpyp::add(int k, context *h) {
	++lpb_generation;
	bool add_to_parent = false;
	while (h && (add_to_parent = h->add(k, this))) {
		h = h->parent();
		if (!h)
			++_v;
	}
	return add_to_parent;
}

void hpyp::add(word& w, context *h) {
	++lpb_generation;
	if (add(w.id, h) && _base) {
		lock_guard<mutex> m(_mutex);
		if (_bc == nullptr) {
			_bc = shared_ptr<base_corpus>(new base_corpus);
		}
		wrap::add_a(w, _base);
		(*_bc)[w.id].push_back(w);
	}
}

void hpyp::add(chunk& c, context *h) {
	++lpb_generation;
	if (add(c.id, h) && _base) {
		lock_guard<mutex> m(_mutex);
		if (_cbc == nullptr) {
			_cbc = shared_ptr<cbase_corpus>(new cbase_corpus);
		}
		wrap::add_a(c, _base);
		(*_cbc)[c.id].push_back(c);
	}
}

bool hpyp::remove(int k, context *h) {
	++lpb_generation;
	bool remove_from_parent = false;
	while (h && (remove_from_parent = h->remove(k))){
		h = h->parent();
		if (!h)
			--_v;
	}
	return remove_from_parent;
}

void hpyp::remove(word& w, context *h) {
	++lpb_generation;
	if (remove(w.id, h) && _base) {
		lock_guard<mutex> m(_mutex);
		int size = (*_bc)[w.id].size();
		int id = (*generator::create())()()%size;
		word& b = (*_bc)[w.id][id];
		wrap::remove_a(b, _base);
		(*_bc)[w.id].erase((*_bc)[w.id].begin()+id);
		if ((*_bc)[w.id].empty()) {
			_bc->erase(w.id);
		}
	}
	if (_bc && _bc->empty())
		_bc = nullptr;
}

void hpyp::remove(chunk& c, context *h) {
	++lpb_generation;
	if (remove(c.id, h) && _base) {
		lock_guard<mutex> m(_mutex);
		int size = (*_cbc)[c.id].size();
		int id = (*generator::create())()()%size;
		chunk& b = (*_cbc)[c.id][id];
		wrap::remove_a(b, _base);
		(*_cbc)[c.id].erase((*_cbc)[c.id].begin()+id);
		if ((*_cbc)[c.id].empty())
			_cbc->erase(c.id);
	}
	if (_cbc && _cbc->empty())
		_cbc = nullptr;
}

void hpyp::estimate(int iter) {
	++lpb_generation;
	_h->cleanup();
	beta_distribution be;
	gamma_dist gm;
	shared_ptr<generator> g = generator::create();
	for (int i = 0; i < iter; ++i) {
		lock_guard<mutex> m(_mutex);
		vector<double> discount_a(_n);
		vector<double> discount_b(_n);
		vector<double> strength_a(_n);
		vector<double> strength_b(_n);
		_h->estimate_d(discount_a, discount_b, this);
		_h->estimate_t(strength_a, strength_b, this);
#ifdef _OPENMP
#pragma omp parallel for
#endif
		for (int j = 0; j < _n; ++j) {
			gamma_dist::param_type param(_a+strength_a[j], 1./(_b-strength_b[j]));
			gm.param(param);
			(*_discount)[j] = be(_a+discount_a[j],_b+discount_b[j]);
			(*_strength)[j] = gm((*g)());
		}
	}
	//_cache.clear();
}

void hpyp::poisson_correction(int n) {
	++lpb_generation;
	if (_bc != nullptr) {
		lock_guard<mutex> m(_mutex);
		_estimate_length(n);
		_estimate_poisson();
	}
}

void hpyp::gibbs(int iter) {
	++lpb_generation;
	if (!_base || _bc == nullptr)
		return;
	for (int i = 0; i < iter; ++i) {
		for (auto it = _bc->begin(); it != _bc->end(); ++it) {
			int size = it->second.size();
			int rd[size] = {0};
			rd::shuffle(rd, size);
			for (int j = 0; j < size; ++j) {
				lock_guard<mutex> m(_mutex);
				wrap::remove_a(it->second[j], _base);
				wrap::add_a(it->second[j], _base);
			}
		}
	}
}

int hpyp::draw_k(context *h) {
	return h->sample(this);
}

// Draw the depth for a VPYLM-style variable order.  Depth d weighs
//
//   stop_d * prod_{j<d} pass_j * p_d(w)
//
// where stop and pass are the node-local Beta posteriors and p_d is the plain
// HPYP probability at that depth.  The candidate is pushed before pass_d is
// folded in, so depth d carries only the passes of the depths above it.
int hpyp::draw_n(word& w, int i) {
	vector<double> table;
	int j = 1;
	double ln_pr_pass = 0;
	double ln_pr_stop = 0;
	double lp_cache = 0;
	context *c = h();
	do {
		if (c) {
			int s = c->stop();
			int p = c->pass();
			lp_cache = hpyp::lp(w[i], c);
			ln_pr_stop = log(s) - log(s+p);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += log(p) - log(s+p);
			c = c->find(w[i-j]);
		} else {
			ln_pr_stop = -log(2);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += -log(2);
		}
	} while (i-j >= -1 && j++ < _n);
	return 1+rd::ln_draw(table);
}

int hpyp::draw_n(chunk& b, int i) {
	vector<double> table;
	int j = 1;
	double ln_pr_pass = 0;
	double ln_pr_stop = 0;
	double lp_cache = 0;
	context *c = h();
	do {
		if (c) {
			int s = c->stop();
			int p = c->pass();
			lp_cache = hpyp::lp(b[i], c);
			ln_pr_stop = log(s) - log(s+p);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += log(p) - log(s+p);
			c = c->find(b[i-j]);
		} else {
			ln_pr_stop = -log(2);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += -log(2);
		}
	} while (i-j >= -1 && j++ < _n);
	return 1+rd::ln_draw(table);
}

int hpyp::draw_n(sentence& sq, int i) {
	vector<double> table;
	int j = 1;
	double ln_pr_pass = 0;
	double ln_pr_stop = 0;
	double lp_cache = 0;
	context *c = h();
	do {
		if (c) {
			int s = c->stop();
			int p = c->pass();
			lp_cache = hpyp::lp(sq[i], c);
			ln_pr_stop = log(s) - log(s+p);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += log(p) - log(s+p);
			c = c->find(sq[i-j]);
		} else {
			ln_pr_stop = -log(2);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += -log(2);
		}
	} while (i-j >= -1 && j++ < _n);
	return 1+rd::ln_draw(table);
}

int hpyp::draw_n(nsentence& sq, int i) {
	vector<double> table;
	int j = 1;
	double ln_pr_pass = 0;
	double ln_pr_stop = 0;
	double lp_cache = 0;
	context *c = h();
	do {
		if (c) {
			int s = c->stop();
			int p = c->pass();
			lp_cache = hpyp::lp(sq[i], c);
			ln_pr_stop = log(s) - log(s+p);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += log(p) - log(s+p);
			c = c->find(sq[i-j]);
		} else {
			ln_pr_stop = -log(2);
			table.push_back(lp_cache+ln_pr_stop+ln_pr_pass);
			ln_pr_pass += -log(2);
		}
	} while (i-j >= -1 && j++ < _n);
	return 1+rd::ln_draw(table);
}

context* hpyp::find(word& w, int i, int n) const {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		context *d = c->find(w[i-m]);
		if (d)
			c = d;
		else
			break;
	}
	return c;
}

context* hpyp::find(chunk& b, int i, int n) const {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		context *d = c->find(b[i-m]);
		if (d)
			c = d;
		else
			break;
	}
	return c;
}

context* hpyp::find(sentence& s, int i, int n) const {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		context *d = c->find(s[i-m]);
		if (d)
			c = d;
		else
			break;
	}
	return c;
}

context* hpyp::find(nsentence& s, int i, int n) const {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		context *d = c->find(s[i-m]);
		if (d)
			c = d;
		else
			break;
	}
	return c;
}

context* hpyp::make(word& w, int i, int n) {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		c = c->make(w[i-m]);
	}
	return c;
}

context* hpyp::make(chunk& b, int i, int n) {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		c = c->make(b[i-m]);
	}
	return c;
}

context* hpyp::make(sentence& s, int i, int n) {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		c = c->make(s[i-m]);
	}
	return c;
}

context* hpyp::make(nsentence& s, int i, int n) {
	context *c = h();
	for (int m = 1; m < n; ++m) {
		c = c->make(s[i-m]);
	}
	return c;
}
