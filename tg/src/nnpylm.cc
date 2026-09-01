#include"nnpylm.h"
#include"convinience.h"
#include"vtable.h"
#include"rd.h"
#include"wordtype.h"
#include"chunktype.h"
#include"negative_binomial.h"
#include"beta.h"
#include<cmath>
#ifdef _OPENMP
#include<omp.h>
#endif

#define C 1
#define A 1.
#define B 1.
#define CHUNK_CDF_TH 0.90
#define CLENGTH_LO 5
#define CLENGTH_HI 12
#define L 50
#define ZERO 1e-16
#define DEFAULT_H log(1e-4)
using namespace std;
using namespace npbnlp;

static unordered_map<int, int> freq;
static negative_binomial nb;

//nnpylm::nnpylm(int n, npylm *lm): _n(n), _lm(lm), _chunk(new hpyp(_n)), _word(lm->_word), _letter(lm->_letter) {
nnpylm::nnpylm(int n, int m, int l): _n(n), _dur_mu(0.5), _dur_kappa(2.0), _dur_r(0.0), _max_chunk(0), _chunk(new hpyp(_n)), _word(new hpyp(m)), _letter(new vpyp(l)), _num(new vector<int>(chunktype2::n, 0)), _change(new vector<int>(chunktype2::n, 0)), _len(new vector<int>(chunktype2::n, 0)), _words(new vector<int>(chunktype2::n, 0)), _lprior(new vector<double>(chunktype2::n, 0)), _cprior(new vector<double>(chunktype2::n, 0)), _chsize(new vector<int>(chunktype2::n, 0)) {
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	_clength_lo = CLENGTH_LO;
	_clength_hi = CLENGTH_HI;
	_clength_cdf = CHUNK_CDF_TH;
	_maxlen = shared_ptr<vector<int> >(new vector<int>(chunktype2::n, 0));
	_chunk->set_base(_word.get());
	_word->set_base(_letter.get());
	beta_distribution be;
	for (auto& p : *_lprior) p = be(A, B);
	for (auto& p : *_cprior) p = be(A, B);
	_update_chsize();
}

nnpylm::nnpylm():_n(1), _dur_mu(0.5), _dur_kappa(2.0), _dur_r(0.0), _max_chunk(0), _chunk(new hpyp(_n)), _word(new hpyp(2)), _letter(new vpyp(10)), _num(new vector<int>(chunktype2::n, 0)), _change(new vector<int>(chunktype2::n, 0)), _len(new vector<int>(chunktype2::n, 0)), _words(new vector<int>(chunktype2::n, 0)), _lprior(new vector<double>(chunktype2::n, 0)), _cprior(new vector<double>(chunktype2::n, 0)), _chsize(new vector<int>(chunktype2::n, 0)) {
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	_clength_lo = CLENGTH_LO;
	_clength_hi = CLENGTH_HI;
	_clength_cdf = CHUNK_CDF_TH;
	_maxlen = shared_ptr<vector<int> >(new vector<int>(chunktype2::n, 0));
	_chunk->set_base(_word.get());
	_word->set_base(_letter.get());
	beta_distribution be;
	for (auto& p : *_lprior) p = be(A, B);
	for (auto& p : *_cprior) p = be(A, B);
	_update_chsize();
}

nnpylm::~nnpylm() {
}

void nnpylm::set_h(double h) {
	set_h(h, h);
}

void nnpylm::set_clength_prior(int lo, int hi, double cdf) {
	if (lo > 0)
		_clength_lo = lo;
	if (hi > 0)
		_clength_hi = hi;
	if (cdf > 0 && cdf < 1)
		_clength_cdf = cdf;
	_update_chsize();
}

void nnpylm::set_h(double chunk_h, double word_h) {
	_hl = chunk_h;
	_hl_word = word_h;
	// set_h walks the base chain, so the word level is set second to override
	// what the chunk level just wrote into it.
	_chunk->set_h(chunk_h);
	_word->set_h(word_h);
}

void nnpylm::set_duration_prior(double mu, double kappa, double r) {
	_dur_mu = mu;
	_dur_kappa = kappa;
	_dur_r = r;
}

void nnpylm::set_max_chunk(int n) {
	_max_chunk = n;
	_update_chsize();
}

void nnpylm::add(nsentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<cid> dic = cid::create();
	for (auto i = 0; i < s.size(); ++i) {
		chunk& c = s.ch(i);
		if ((*dic)[c] == 1) { // unk
			c.id = dic->index(c);
		} else {
			c.id = (*dic)[c];
		}
		freq[c.id]++;
		int ct = c.type;
		if (ct < 0)
			continue;
		int change = 0;
		type t = wordtype::get(c.wd(0));
		for (auto j = 0; j < c.len; ++j) {
			type u = wordtype::get(c.wd(j));
			if (t != u)
				++change;
			t = u;
		}
		if (c.len > (*_maxlen)[ct])
			(*_maxlen)[ct] = c.len;
		(*_words)[ct]++;
		(*_num)[ct] += c.len-1;
		(*_len)[ct] += c.len;
		(*_change)[ct] += change;
	}
	wrap::add_a(s, _chunk.get());
}

void nnpylm::remove(nsentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<cid> dic = cid::create();
	for (auto i = 0; i < s.size(); ++i) {
		chunk& c = s.ch(i);
		freq[c.id]--;
		if (freq[c.id] == 0) {
			dic->remove(c);
			freq.erase(c.id);
		}
		int ct = c.type;
		if (ct < 0)
			continue;
		int change = 0;
		type t = wordtype::get(c.wd(0));
		for (auto j = 0; j < c.len; ++j) {
			type u = wordtype::get(c.wd(j));
			if (t != u)
				++change;
			t = u;
		}
		(*_words)[ct]--;
		(*_num)[ct] -= c.len-1;
		(*_len)[ct] -= c.len;
		(*_change)[ct] -= change;
	}
	wrap::remove_a(s, _chunk.get());
}

void nnpylm::estimate(int iter) {
	_chunk->gibbs(iter);
	_word->gibbs(iter);
	_chunk->estimate(iter);
	_word->estimate(iter);
	_letter->estimate(iter);
	beta_distribution be;
	for (auto t = 0; t < chunktype2::n; ++t) {
		double kappa = _dur_kappa;
		if (_dur_r > 0 && (*_words)[t] > 0)
			kappa = _dur_r * (*_words)[t];
		(*_lprior)[t] = be(kappa*_dur_mu+(*_words)[t], kappa*(1.-_dur_mu)+(*_num)[t]);
		(*_cprior)[t] = be(A+(*_len)[t]-(*_change)[t], B+(*_change)[t]);
	}
	_update_chsize();
}

void nnpylm::poisson_correction(int n) {
	_word->poisson_correction(n);
}

/* void nnpylm::set(int v) {
	if (v > 0)
		_letter->set_v(v);
} */

int nnpylm::n() {
	return _n;
}

int nnpylm::m() {
	return _word->n();
}

int nnpylm::l() {
	return _letter->n();
}

void nnpylm::save(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "wb")) == NULL)
		throw "failed to open save file in nnpylm::save";
	try {
		_chunk->save(fp);
		_word->save(fp);
		_letter->save(fp);
		int n = _lprior->size();
		if (fwrite(&n, sizeof(int), 1, fp) != 1)
			throw "failed to save prior class num in nnpylm::save";
		if (fwrite(_lprior->data(), sizeof(double), n, fp) != (size_t)n)
			throw "failed to save type duration prior in nnpylm::save";
		if (fwrite(_cprior->data(), sizeof(double), n, fp) != (size_t)n)
			throw "failed to save type change prior in nnpylm::save";
		if (fwrite(&_dur_mu, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_mu in nnpylm::save";
		if (fwrite(&_dur_kappa, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_kappa in nnpylm::save";
		if (fwrite(&_dur_r, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_r in nnpylm::save";
		if (fwrite(&_max_chunk, sizeof(int), 1, fp) != 1)
			throw "failed to save _max_chunk in nnpylm::save";
		if (fwrite(&_hl, sizeof(double), 1, fp) != 1)
			throw "failed to save _hl in nnpylm::save";
		if (fwrite(&_hl_word, sizeof(double), 1, fp) != 1)
			throw "failed to save _hl_word in nnpylm::save";
		if (fwrite(&_clength_lo, sizeof(int), 1, fp) != 1)
			throw "failed to save _clength_lo in nnpylm::save";
		if (fwrite(&_clength_hi, sizeof(int), 1, fp) != 1)
			throw "failed to save _clength_hi in nnpylm::save";
		if (fwrite(&_clength_cdf, sizeof(double), 1, fp) != 1)
			throw "failed to save _clength_cdf in nnpylm::save";
	} catch (const char *ex) {
		throw ex;
	}
	fclose(fp);
}

void nnpylm::load(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "rb")) == NULL)
		throw "failed to open model file in nnpylm::load";
	try {
		_chunk->load(fp);
		_word->load(fp);
		_letter->load(fp);
		_n = _chunk->n();
		int n = 0;
		if (fread(&n, sizeof(int), 1, fp) != 1)
			throw "failed to read prior class num in nnpylm::load";
		_lprior->resize(n);
		_cprior->resize(n);
		if (fread(_lprior->data(), sizeof(double), n, fp) != (size_t)n)
			throw "failed to load type duration prior in nnpylm::load";
		if (fread(_cprior->data(), sizeof(double), n, fp) != (size_t)n)
			throw "failed to load type change prior in nnpylm::load";
		double dur_mu = 0.5;
		double dur_kappa = 2.0;
		double dur_r = 0.0;
		int max_chunk = 0;
		if (fread(&dur_mu, sizeof(double), 1, fp) == 1)
			_dur_mu = dur_mu;
		if (fread(&dur_kappa, sizeof(double), 1, fp) == 1)
			_dur_kappa = dur_kappa;
		if (fread(&dur_r, sizeof(double), 1, fp) == 1)
			_dur_r = dur_r;
		if (fread(&max_chunk, sizeof(int), 1, fp) == 1)
			_max_chunk = max_chunk;
		if (fread(&_hl, sizeof(double), 1, fp) != 1)
			_hl = DEFAULT_H;
		if (fread(&_hl_word, sizeof(double), 1, fp) != 1)
			_hl_word = _hl;
		if (fread(&_clength_lo, sizeof(int), 1, fp) != 1)
			_clength_lo = CLENGTH_LO;
		if (fread(&_clength_hi, sizeof(int), 1, fp) != 1)
			_clength_hi = CLENGTH_HI;
		if (fread(&_clength_cdf, sizeof(double), 1, fp) != 1)
			_clength_cdf = CHUNK_CDF_TH;
		set_h(_hl, _hl_word);
		_update_chsize();
	} catch (const char *ex) {
		throw ex;
	}
}

nsentence nnpylm::sample(nio& f, int i) {
	clattice2 l(f, i, *_chsize);
	vt dp;
	_type_prior(l);
	for (auto t = 0; t < (int)l.c.size(); ++t) {
		for (auto j = 0; j < l.size(t); ++j) {
			const context *c = _chunk->h();
			chunk& ch = l.ch(t, j+1);
			double ln_prior = l.prior[t][j];
			for (auto k = 0; k < l.size(t-ch.len); ++k) {
				chunk& prev = l.ch(t-ch.len, k+1);
				const context *h = NULL;
				if (_n > 1)
					h = c->find(prev.id);
				if (h)
					_forward(l, t-ch.len-prev.len, h, ln_prior, ch, prev, dp[t][j], dp[t-ch.len][k], _n-1, false);
				else
					_forward(l, t-ch.len-prev.len, c, ln_prior, ch, prev, dp[t][j], dp[t-ch.len][k], _n-1, true);
			}
		}
	}
	nsentence s;
	chunk *ch = l.cp(l.c.size(), 1); // eos
	int t = (int)l.c.size()-ch->len;
	while (t >= 0) {
		const context *c = _chunk->h();
		vector<double> table(l.size(t), 1.);
		for (auto k = 0; k < l.size(t); ++k) {
			chunk& prev = l.ch(t, k+1);
			const context *h = NULL;
			if (_n > 1)
				h = c->find(prev.id);
			if (h)
				_backward(l, t-prev.len, h, *ch, table[k], dp[t][k], _n-1, false);
			else
				_backward(l, t-prev.len, c, *ch, table[k], dp[t][k], _n-1, true);
		}
		int len = 1+rd::ln_draw(table);
		ch = l.cp(t, len);
		s.c.push_back(*ch);
		t -= len;
	}
	reverse(s.c.begin(), s.c.end());
	s.n.resize(s.c.size(), 0);
	return s;
}

nsentence nnpylm::parse(nio& f, int i) {
	clattice2 l(f, i, *_chsize);
	vt dp;
	_type_prior(l);
	for (auto t = 0; t < (int)l.c.size(); ++t) {
		for (auto j = 0; j < l.size(t); ++j) {
			const context *c = _chunk->h();
			chunk& ch = l.ch(t, j+1);
			double ln_prior = l.prior[t][j];
			for (auto k = 0; k < l.size(t-ch.len); ++k) {
				chunk& prev = l.ch(t-ch.len, k+1);
				const context *h = NULL;
				if (_n > 1)
					h = c->find(prev.id);
				if (h)
					_forward(l, t-ch.len-prev.len, h, ln_prior, ch, prev, dp[t][j], dp[t-ch.len][k], _n-1, false);
				else
					_forward(l, t-ch.len-prev.len, c, ln_prior, ch, prev, dp[t][j], dp[t-ch.len][k], _n-1, true);
			}
		}
	}
	nsentence s;
	chunk *ch = l.cp(l.c.size(), 1); // eos
	int t = (int)l.c.size()-ch->len;
	while (t >= 0) {
		const context *c = _chunk->h();
		vector<double> table(l.size(t), 1.);
		for (auto k = 0; k < l.size(t); ++k) {
			chunk& prev = l.ch(t, k+1);
			const context *h = NULL;
			if (_n > 1)
				h = c->find(prev.id);
			if (h)
				_backward(l, t-prev.len, h, *ch, table[k], dp[t][k], _n-1, false);
			else
				_backward(l, t-prev.len, c, *ch, table[k], dp[t][k], _n-1, true);
		}
		int len = 1+rd::best(table);
		ch = l.cp(t, len);
		s.c.push_back(*ch);
		t -= len;
	}
	reverse(s.c.begin(), s.c.end());
	s.n.resize(s.c.size(), 0);
	return s;
}

void nnpylm::_forward(clattice2& l, int i, const context *c, double& ln_prior, chunk& ch, chunk& p, vt& a, vt& b, int n, bool unk) {
	if (n <= 1) {
		a.v = math::lse(a.v, b.v+_chunk->lp(ch, c)+ln_prior, !a.is_init());
		if (!a.is_init())
			a.set(true);
	} else {
		for (auto j = 0; j < l.size(i); ++j) {
			chunk& prev = l.ch(i, j+1);
			const context *h = NULL;
			if (!unk)
				h = c->find(prev.id);
			if (h)
				_forward(l, i-prev.len, h, ln_prior, ch, prev, a[p.len-1], b[j], n-1, false);
			else
				_forward(l, i-prev.len, c, ln_prior, ch, prev, a[p.len-1], b[j], n-1, true);
		}
	}
}

void nnpylm::_backward(clattice2& l, int i, const context *c, chunk& ch, double& lpr, vt& b, int n, bool unk) {
	if (n <= 1) {
		lpr = math::lse(lpr, b.v+_chunk->lp(ch, c), (lpr == 1.));
	} else {
		for (auto j = 0; j < l.size(i); ++j) {
			chunk& prev = l.ch(i, j+1);
			const context *h = NULL;
			if (!unk)
				h = c->find(prev.id);
			if (h)
				_backward(l, i-prev.len, h, ch, lpr, b[j], n-1, false);
			else
				_backward(l, i-prev.len, c, ch, lpr, b[j], n-1, true);
		}
	}
}

void nnpylm::_type_prior(clattice2& l) {
	l.prior.resize(l.c.size());
	for (auto t = 0; t < (int)l.c.size(); ++t) {
		l.prior[t].resize(l.c[t].size(), 0);
		for (auto i = 0; i < (int)l.c[t].size(); ++i) {
			chunk& c = l.c[t][i];
			int ct = c.type;
			if (ct < 0)
				continue;
			int change = 0;
			type tp = wordtype::get(c.wd(0));
			for (auto j = 0; j < c.len; ++j) {
				type u = wordtype::get(c.wd(j));
				if (tp != u)
					++change;
				tp = u;
			}
			double pr_dur = max(ZERO, nb.density((*_lprior)[ct], 1, c.len-1));
			double pr_chg = max(ZERO, nb.density((*_cprior)[ct], c.len-change, change));
			l.prior[t][i] = log(pr_dur)+log(pr_chg);
		}
	}
}

void nnpylm::_update_chsize() {
	for (auto k = 0; k < chunktype2::n; ++k) {
		if (_max_chunk > 0) {
			(*_chsize)[k] = _max_chunk;
			continue;
		}
		double cdf = 0;
		int l = 1;
		for (; cdf < _clength_cdf && l < L; ++l)
			cdf = nb.cdf((*_lprior)[k], 1, l-1);
		if (l < _clength_lo)
			l = _clength_lo;
		if (l > _clength_hi)
			l = _clength_hi;
		// a cap below what this epoch already assigned would take the current
		// state out of the lattice, so the window only closes as the
		// assignments themselves shorten
		if (l < (*_maxlen)[k])
			l = (*_maxlen)[k];
		(*_maxlen)[k] = 0;
		(*_chsize)[k] = l;
	}
}

