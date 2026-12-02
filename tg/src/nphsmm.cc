#include"nphsmm.h"
#include"convinience.h"
#include"rd.h"
#include"beta.h"
#include"wordtype.h"
#include"chunktype.h"
#include"negative_binomial.h"
#include"lpb_cache.h"
#include<algorithm>
#include<cmath>
#include<cstring>
#ifdef _OPENMP
#include<omp.h>
#endif

#define C 1
#define K 300
#define A 1.
#define B 1.
#define CHUNK_CDF_TH 0.999
#define L 50
#define ZERO 1e-16
#define DEFAULT_H log(1e-4)
using namespace std;
using namespace npbnlp;


static unordered_map<int, int> cfreq;
static unordered_map<int, int> kfreq;
static negative_binomial nb;

nphsmm::nphsmm(): _n(1), _cn(1), _m(2), _l(10), _k(20), _out(0), _v(C), _K(K), _a(1), _b(1), _class(new hpyp(_n)), _chunk(new vector<shared_ptr<hpyp> >), _word(new vector<shared_ptr<hpyp> >), _letter(new vector<shared_ptr<vpyp> >), _prior(new vector<double>(chunktype2::n, 0)), _length(new vector<int>(chunktype2::n, 0)), _num(new vector<int>(chunktype2::n, 0)), _change(new vector<int>(chunktype2::n, 0)), _clength(new vector<int>(chunktype2::n, 0)), _cprior(new vector<double>(chunktype2::n, 0)), _dur_mu(0.5), _dur_kappa(2.0), _dur_r(0.0), _max_chunk(0), _words(new vector<int>(chunktype2::n, 0)) {
	for (auto i = 0; i < _k+1; ++i) {
		_chunk->push_back(shared_ptr<hpyp>(new hpyp(_cn)));
		_word->push_back(shared_ptr<hpyp>(new hpyp(_m)));
		_letter->push_back(shared_ptr<vpyp>(new vpyp(_l)));
		(*_word)[i]->set_base((*_letter)[i].get());
		(*_chunk)[i]->set_base((*_word)[i].get());
	}
	beta_distribution be;
	for (auto& p : *_prior) p = be(A, B);
	for (auto& p : *_cprior) p = be(A, B);
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	_update_clength();
}

nphsmm::nphsmm(int n, int m, int l, int k): _n(n), _cn(1), _m(m), _l(l), _k(k), _out(0), _v(C), _K(K), _a(1), _b(1), _class(new hpyp(_n)), _chunk(new vector<shared_ptr<hpyp> >), _word(new vector<shared_ptr<hpyp> >), _letter(new vector<shared_ptr<vpyp> >), _prior(new vector<double>(chunktype2::n, 0)), _length(new vector<int>(chunktype2::n, 0)), _num(new vector<int>(chunktype2::n, 0)), _change(new vector<int>(chunktype2::n, 0)), _clength(new vector<int>(chunktype2::n, 0)), _cprior(new vector<double>(chunktype2::n, 0)), _dur_mu(0.5), _dur_kappa(2.0), _dur_r(0.0), _max_chunk(0), _words(new vector<int>(chunktype2::n, 0)) {
	for (auto i = 0; i < _k+1; ++i) {
		_chunk->push_back(shared_ptr<hpyp>(new hpyp(_cn)));
		_word->push_back(shared_ptr<hpyp>(new hpyp(_m)));
		_letter->push_back(shared_ptr<vpyp>(new vpyp(_l)));
		(*_word)[i]->set_base((*_letter)[i].get());
		(*_chunk)[i]->set_base((*_word)[i].get());
	}
	beta_distribution be;
	for (auto& p : *_prior) p = be(A, B);
	for (auto& p : *_cprior) p = be(A, B);
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	_update_clength();
}

nphsmm::nphsmm(int n, int cn, int m, int l, int k): _n(n), _cn(cn), _m(m), _l(l), _k(k), _out(0), _v(C), _K(K), _a(1), _b(1), _dur_mu(0.5), _dur_kappa(2.0), _dur_r(0.0), _max_chunk(0), _class(new hpyp(_n)), _chunk(new vector<shared_ptr<hpyp> >), _word(new vector<shared_ptr<hpyp> >), _letter(new vector<shared_ptr<vpyp> >), _prior(new vector<double>(chunktype2::n, 0)), _length(new vector<int>(chunktype2::n, 0)), _num(new vector<int>(chunktype2::n, 0)), _change(new vector<int>(chunktype2::n, 0)), _clength(new vector<int>(chunktype2::n, 0)), _cprior(new vector<double>(chunktype2::n, 0)), _words(new vector<int>(chunktype2::n, 0)) {
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	//_class->set_v(K);
	for (auto i = 0; i < _k+1; ++i) {
		_chunk->push_back(shared_ptr<hpyp>(new hpyp(_cn)));
		_word->push_back(shared_ptr<hpyp>(new hpyp(_m)));
		_letter->push_back(shared_ptr<vpyp>(new vpyp(_l)));
		(*_word)[i]->set_base((*_letter)[i].get());
		(*_chunk)[i]->set_base((*_word)[i].get());
	}
	beta_distribution be;
	for (auto& p : *_prior) p = be(A, B);
	for (auto& p : *_cprior) p = be(A, B);
	_hl = DEFAULT_H;
	_hl_word = DEFAULT_H;
	_update_clength();
}

nphsmm::~nphsmm() {
}

void nphsmm::set_h(double h) {
	set_h(h, h);
}

void nphsmm::set_h(double chunk_h, double word_h) {
	_hl = chunk_h;
	_hl_word = word_h;
	_class->set_h(chunk_h);
	// set_h walks the base chain, so the word level is set second to override
	// what the chunk level just wrote into it.
	for (auto i = 0; i < (int)_chunk->size(); ++i) {
		(*_chunk)[i]->set_h(chunk_h);
		(*_word)[i]->set_h(word_h);
	}
}

/* void nphsmm::set(int v, int k) {
	_v = v;
	_K = k;
	_k = min(_k, _K);
	for (auto it = _letter->begin(); it != _letter->end(); ++it) {
		(*it)->set_v(_v);
	}
	//_class->set_v(_K);
} */

void nphsmm::set_k(int k) {
	if (k <= 0)
		return;
	_K = k;
	_k = min(_k, _K);
}

void nphsmm::set_duration_prior(double mu, double kappa, double r) {
	_dur_mu = mu;
	_dur_kappa = kappa;
	_dur_r = r;
}

void nphsmm::set_max_chunk(int n) {
	_max_chunk = n;
	_update_clength();
}

int nphsmm::n() {
	return _n;
}

int nphsmm::cn() {
	return _cn;
}

int nphsmm::m() {
	return _m;
}

int nphsmm::l() {
	return _l;
}

void nphsmm::slice(double a, double b) {
	if (a <= 0 || b <= 0) {
		return;
	}
	_a = a;
	_b = b;
}

void nphsmm::save(const char *file) {
	FILE *fp = fopen(file, "wb");
	if (!fp)
		throw "failed to open save file in nphsmm::save";
	try {
		if (fwrite(&_n, sizeof(int), 1, fp) != 1 || fwrite(&_m, sizeof(int), 1, fp) != 1 || fwrite(&_l, sizeof(int), 1, fp) != 1 || fwrite(&_k, sizeof(int), 1, fp) != 1 || fwrite(&_v, sizeof(int), 1, fp) != 1 || fwrite(&_K, sizeof(int), 1, fp) != 1 || fwrite(&_a, sizeof(double), 1, fp) != 1 || fwrite(&_b, sizeof(double), 1, fp) != 1)
			throw "failed to write header in nphsmm::save";
		int n = _prior->size();
		if (n < 1 || n > 1024 || _cprior->size() != (size_t)n)
			throw "invalid prior size in nphsmm::save";
		if (fwrite(&n, sizeof(int), 1, fp) != 1 || fwrite(_prior->data(), sizeof(double), n, fp) != (size_t)n || fwrite(_cprior->data(), sizeof(double), n, fp) != (size_t)n)
			throw "failed to write priors in nphsmm::save";
		_class->save(fp);
		for (auto i = 0; i < _k+1; ++i) {
			(*_chunk)[i]->save(fp);
			(*_word)[i]->save(fp);
			(*_letter)[i]->save(fp);
		}
		const char magic[8] = {'N', 'P', 'H', 'S', 'M', 'M', 'X', '1'};
		int version = 1;
		if (fwrite(magic, 1, sizeof(magic), fp) != sizeof(magic) || fwrite(&version, sizeof(int), 1, fp) != 1 || fwrite(&_dur_mu, sizeof(double), 1, fp) != 1 || fwrite(&_dur_kappa, sizeof(double), 1, fp) != 1 || fwrite(&_dur_r, sizeof(double), 1, fp) != 1 || fwrite(&_max_chunk, sizeof(int), 1, fp) != 1 || fwrite(&_hl, sizeof(double), 1, fp) != 1 || fwrite(&_hl_word, sizeof(double), 1, fp) != 1 || fwrite(&_cn, sizeof(int), 1, fp) != 1)
			throw "failed to write extension in nphsmm::save";
	} catch (...) {
		fclose(fp);
		throw;
	}
	fclose(fp);
}

void nphsmm::load(const char *file) {
	_out = 0;
	FILE *fp = fopen(file, "rb");
	if (!fp)
		throw "failed to open save file in nphsmm::load";
	try {
		if (fread(&_n, sizeof(int), 1, fp) != 1 || fread(&_m, sizeof(int), 1, fp) != 1 || fread(&_l, sizeof(int), 1, fp) != 1 || fread(&_k, sizeof(int), 1, fp) != 1 || fread(&_v, sizeof(int), 1, fp) != 1 || fread(&_K, sizeof(int), 1, fp) != 1 || fread(&_a, sizeof(double), 1, fp) != 1 || fread(&_b, sizeof(double), 1, fp) != 1)
			throw "failed to read header in nphsmm::load";
		if (!std::isfinite(_a) || !std::isfinite(_b))
			throw "non-finite header in nphsmm::load";
		int x = 0;
		if (fread(&x, sizeof(int), 1, fp) != 1)
			throw "failed to read format discriminator in nphsmm::load";
		bool main_format = x > 8;
		int n = x;
		if (main_format) {
			if (n < chunktype2::n || n > 1024)
				throw "unsupported prior size in nphsmm::load";
			_prior->resize(n);
			_cprior->resize(n);
			if (fread(_prior->data(), sizeof(double), n, fp) != (size_t)n || fread(_cprior->data(), sizeof(double), n, fp) != (size_t)n)
				throw "failed to read priors in nphsmm::load";
		} else {
			if (fseek(fp, -(long)sizeof(int), SEEK_CUR) != 0)
				throw "failed to rewind format discriminator in nphsmm::load";
		}
		_class->load(fp);
		while ((int)_chunk->size() < _k+1) {
			int k = _chunk->size();
			_chunk->push_back(shared_ptr<hpyp>(new hpyp(_cn)));
			_word->push_back(shared_ptr<hpyp>(new hpyp(_m)));
			_letter->push_back(shared_ptr<vpyp>(new vpyp(_l)));
			(*_chunk)[k]->set_base((*_word)[k].get());
			(*_word)[k]->set_base((*_letter)[k].get());
		}
		for (auto i = 0; i < _k+1; ++i) {
			(*_chunk)[i]->load(fp);
			(*_word)[i]->load(fp);
			(*_letter)[i]->load(fp);
		}
		if (!main_format) {
			if (fread(&n, sizeof(int), 1, fp) != 1 || n < chunktype2::n || n > 1024)
				throw "invalid prior size in nphsmm::load";
			_prior->resize(n);
			_cprior->resize(n);
			if (fread(_prior->data(), sizeof(double), n, fp) != (size_t)n || fread(_cprior->data(), sizeof(double), n, fp) != (size_t)n)
				throw "failed to read priors in nphsmm::load";
		}
		for (int i = 0; i < n; ++i)
			if (!isfinite((*_prior)[i]) || !isfinite((*_cprior)[i]))
				throw "non-finite prior in nphsmm::load";
		_dur_mu = 0.5;
		_dur_kappa = 2.0;
		_dur_r = 0.0;
		_max_chunk = 0;
		_hl = DEFAULT_H;
		_hl_word = _hl;
		_cn = _chunk->empty() ? _n : (*_chunk)[0]->n();
		if (main_format) {
			char magic[8];
			size_t got = fread(magic, 1, sizeof(magic), fp);
			if (got == 0 && feof(fp)) {
				/* Main format without extension. */
			} else if (got != sizeof(magic) || memcmp(magic, "NPHSMMX1", sizeof(magic)) != 0) {
				throw "unknown trailer in nphsmm::load";
			} else {
				int version = 0;
				if (fread(&version, sizeof(int), 1, fp) != 1 || version != 1 || fread(&_dur_mu, sizeof(double), 1, fp) != 1 || fread(&_dur_kappa, sizeof(double), 1, fp) != 1 || fread(&_dur_r, sizeof(double), 1, fp) != 1 || fread(&_max_chunk, sizeof(int), 1, fp) != 1 || fread(&_hl, sizeof(double), 1, fp) != 1 || fread(&_hl_word, sizeof(double), 1, fp) != 1 || fread(&_cn, sizeof(int), 1, fp) != 1)
					throw "invalid extension in nphsmm::load";
				if (fgetc(fp) != EOF)
					throw "unknown trailer in nphsmm::load";
			}
		} else {
			double value;
			int ivalue;
			if (fread(&value, sizeof(double), 1, fp) == 1) _dur_mu = value;
			if (fread(&value, sizeof(double), 1, fp) == 1) _dur_kappa = value;
			if (fread(&value, sizeof(double), 1, fp) == 1) _dur_r = value;
			if (fread(&ivalue, sizeof(int), 1, fp) == 1) _max_chunk = ivalue;
			if (fread(&_hl, sizeof(double), 1, fp) != 1) _hl = DEFAULT_H;
			if (fread(&_hl_word, sizeof(double), 1, fp) != 1) _hl_word = _hl;
			if (fread(&_cn, sizeof(int), 1, fp) != 1) _cn = _chunk->empty() ? _n : (*_chunk)[0]->n();
		}
		if (!isfinite(_dur_mu) || !isfinite(_dur_kappa) || !isfinite(_dur_r) || !isfinite(_hl) || !isfinite(_hl_word))
			throw "non-finite extension in nphsmm::load";
		set_h(_hl, _hl_word);
		_update_clength();
	} catch (...) {
		fclose(fp);
		throw;
	}
	fclose(fp);
}

void nphsmm::init(nsentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<cid> dic = cid::create();
	for (int i = 0; i < s.size(); ++i) {
		chunk& x = s.ch(i);
		if ((*dic)[x] == 1) { // unk
			x.id = dic->index(x);
		} else {
			x.id = (*dic)[x];
		}
		cfreq[x.id]++;
		context *h = _class->h();
		for (int j = 1; j < _n; ++j) {
			chunk& ch = s.ch(i-j);
			h = h->make(ch.k);
		}
		lpb_clear();
		vector<double> table;
		for (int k = 1; k < _k+1; ++k) {
			const context *c = (*_chunk)[k]->h();
			for (int j = 1; j < _cn; ++j) {
				chunk& ch = s.ch(i-j);
				context *d = c->find(ch.id);
				if (!d)
					break;
				c = d;
			}
			double lp = _class->lp(k, h)+(*_chunk)[k]->lp(x, c);
			table.push_back(lp);
		}
		x.k = 1+rd::ln_draw(table);
		if (x.k == _k) {
			_resize();
		}
		if (x.type >= 0) {
			int change = 0;
			type t = wordtype::get(x.wd(0));
			for (auto j = 0; j < x.len; ++j) {
				type u = wordtype::get(x.wd(j));
				if (t != u)
					++change;
				t = u;
			}
			++(*_words)[x.type];
			(*_num)[x.type] += x.len-1;
			(*_length)[x.type] += x.len;
			(*_change)[x.type] += change;
		}
		context *c = (*_chunk)[x.k]->make(s, i);
		(*_chunk)[x.k]->add(x, c);
		_class->add(x.k, h);
		kfreq[x.k]++;
	}
	// eos
	context *h = (*_chunk)[0]->make(s, s.size());
	(*_chunk)[0]->add(s.ch(s.size()), h);
	context *c = _class->h();
	int eos = s.size();
	for (int j = 1; j < _n; ++j) {
		chunk& ch = s.ch(eos-j);
		c = c->make(ch.k);
	}
	_class->add(s.ch(s.size()).k, c);
}

void nphsmm::add(nsentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<cid> dic = cid::create();
	for (auto i = 0; i < s.size(); ++i) {
		chunk& ch = s.ch(i);
		if ((*dic)[ch] == 1) {
			ch.id = dic->index(ch);
		} else {
			ch.id = (*dic)[ch];
		}
		cfreq[ch.id]++;
		kfreq[ch.k]++;
		if (ch.type >= 0) {
			int change = 0;
			type t = wordtype::get(ch.wd(0));
			for (auto j = 0; j < ch.len; ++j) {
				type u = wordtype::get(ch.wd(j));
				if (t != u)
					++change;
				t = u;
			}
			++(*_words)[ch.type];
			(*_num)[ch.type] += ch.len-1;
			(*_length)[ch.type] += ch.len;
			(*_change)[ch.type] += change;
		}
	}
	int rd[s.size()+1] = {0};
	rd::shuffle(rd, s.size()+1);
	for (int i = 0; i < s.size()+1; ++i) {
		chunk& ch = s.ch(rd[i]);
		context *h = (*_chunk)[ch.k]->make(s, rd[i]);
		(*_chunk)[ch.k]->add(ch, h);
		context *c = _class->h();
		for (int j = 1; j < _n; ++j) {
			chunk& x = s.ch(rd[i]-j);
			c = c->make(x.k);
		}
		_class->add(ch.k, c);
		if (ch.k == _k)
			_resize();
	}
	if (_out > 0)
		--_out;
	if (_out == 0) {
		while (_k > 1 && kfreq[_k] == 0 && kfreq[_k-1] == 0)
			_shrink();
	}
}

void nphsmm::remove(nsentence& s) {
	lock_guard<mutex> m(_mutex);
	++_out;
	shared_ptr<cid> dic = cid::create();
	for (auto i = 0; i < s.size(); ++i) {
		chunk& ch = s.ch(i);
		cfreq[ch.id]--;
		kfreq[ch.k]--;
		if (cfreq[ch.id] == 0) {
			dic->remove(ch);
			cfreq.erase(ch.id);
		}
		if (ch.type >= 0) {
			int change = 0;
			type t = wordtype::get(ch.wd(0));
			for (auto j = 0; j < ch.len; ++j) {
				type u = wordtype::get(ch.wd(j));
				if (t != u)
					++change;
				t = u;
			}
			--(*_words)[ch.type];
			(*_num)[ch.type] -= ch.len-1;
			(*_length)[ch.type] -= ch.len;
			(*_change)[ch.type] -= change;
		}
	}
	for (int i = 0; i < s.size()+1; ++i) {
		chunk& ch = s.ch(i);
		context *h = (*_chunk)[ch.k]->find(s, i);
		if (!h)
			throw "emission context not found in nphsmm::remove";
		(*_chunk)[ch.k]->remove(ch, h);
		context *c = _class->h();
		for (int j = 1; j < _n && c; ++j) {
			chunk& x = s.ch(i-j);
			c = c->find(x.k);
		}
		if (!c)
			throw "class context not found in nphsmm::remove";
		_class->remove(ch.k, c);
	}
}

void nphsmm::estimate(int iter) {
	for (int i = 1; i < _k+1; ++i) {
		(*_chunk)[i]->gibbs(iter);
		(*_word)[i]->gibbs(iter);
		(*_chunk)[i]->estimate(iter);
		(*_word)[i]->estimate(iter);
		(*_letter)[i]->estimate(iter);
	}
	_class->estimate(iter);
	beta_distribution be;
	for (auto t = 0; t < chunktype2::n; ++t) {
		double kappa = _dur_kappa;
		if (_dur_r > 0 && (*_words)[t] > 0)
			kappa = _dur_r * (*_words)[t];
		(*_prior)[t] = be(kappa*_dur_mu+(*_words)[t], kappa*(1.-_dur_mu)+(*_num)[t]);
		(*_cprior)[t] = be(A+(*_length)[t]-(*_change)[t], B+(*_change)[t]);
	}
	_update_clength();
}

void nphsmm::_update_clength() {
	for (auto k = 0; k < chunktype2::n; ++k) {
		if (_max_chunk > 0) {
			(*_clength)[k] = _max_chunk;
			continue;
		}
		double cdf = 0;
		int l = 1;
		for (; cdf < CHUNK_CDF_TH && l < L; ++l)
			cdf = nb.cdf((*_prior)[k], 1, l-1);
		(*_clength)[k] = l;
	}
}

void nphsmm::poisson_correction(int n) {
	for (int i = 1; i < _k+1; ++i) {
		(*_word)[i]->poisson_correction(n);
	}
}

nsentence nphsmm::parse(nio& f, int i) {
	return _minfer(f, i, true, NULL);
}

nsentence nphsmm::sample(nio& f, int i) {
	return _minfer(f, i, false, NULL);
}

nsentence nphsmm::sample(nio& f, int i, nsentence *cur) {
	return _minfer(f, i, false, cur);
}

void nphsmm::_slice(clattice2& l, nsentence *cur) {
	beta_distribution be;
	vector<vector<int> > anchor(l.c.size());
	for (auto t = 0; t < (int)l.c.size(); ++t)
		anchor[t].resize(l.size(t), 0);
	if (cur) {
		int t = -1;
		for (auto c = cur->c.begin(); c != cur->c.end(); ++c) {
			t += c->len;
			if (t >= 0 && t < (int)l.c.size() && c->len <= l.size(t))
				anchor[t][c->len-1] = c->k;
		}
	}
	for (auto t = 0; t < (int)l.c.size(); ++t) {
		for (auto j = 0; j < l.size(t); ++j) {
			chunk& c = l.ch(t, j+1);
			double z = 0;
			vector<double> table;
			for (auto k = 1; k < _k+1; ++k) {
				double lp = (*_chunk)[k]->lp(c, (*_chunk)[k]->h())+_class->lp(k, _class->h());
				z = math::lse(z, lp, (z==0));
				table.push_back(lp);
			}
			for (auto i = table.begin(); i != table.end(); ++i) {
				*i -= z;
			}
			int id = anchor[t][j]-1;
			if (id < 0 || id >= _k)
				id = rd::ln_draw(table);
			double mu = log(be(_a, _b))+table[id];
			for (auto i = 0; i < (int)table.size(); ++i) {
				if (table[i] >= mu)
					l.k[t][j].push_back(i+1);
			}
			if (anchor[t][j] && find(l.k[t][j].begin(), l.k[t][j].end(), anchor[t][j]) == l.k[t][j].end())
				throw "slice removed the current nphsmm state";
		}
	}
}

nsentence nphsmm::_minfer(nio& f, int i, bool best, nsentence *cur) {
	lpb_clear();
	clattice2 l(f, i, *_clength);
	vt dp, am, trm, bos;
	_slice(l, cur);
	_length_prior(l);
	int nw = _cn-1;
	int nc = max(_n-1, 1);
	vt *node = &bos;
	for (int d = 0; d < nw+nc; ++d)
		node = &(*node)[0];
	node->v = 0;
	node->set(true);
	_mfill(l, dp, am, bos, trm);

	nsentence s;
	chunk *eos = l.cp(l.c.size(), 1);
	int t = (int)l.c.size()-eos->len;
	int dims = 2+nw+nc-1;
	auto walk = [&](auto&& self, vt& node, int d, vector<int>& path, const auto& visit) -> void {
		for (auto it = node.begin(); it != node.end(); ++it) {
			vt& child = *(it->second);
			path.push_back(it->first);
			if (d+1 == dims)
				visit(path, child);
			else
				self(self, child, d+1, path, visit);
			path.pop_back();
		}
	};
	vector<double> tbl;
	vector<vector<int> > states;
	vector<int> path;
	walk(walk, dp[t], 0, path, [&](const vector<int>& state, vt& leaf) {
		if (!leaf.is_init())
			return;
		const context *ctx = (*_chunk)[eos->k]->h();
		bool unk = false;
		int pos = t;
		for (int q = 0; q < nw; ++q) {
			int len = (q == 0) ? state[0] : state[1+q];
			chunk& y = (len > 0 && pos >= 0) ? l.ch(pos, len) : l.ch(-1, 1);
			const context *h = !unk ? ctx->find(y.id) : NULL;
			ctx = h ? h : ctx;
			unk = unk || !h;
			pos -= y.len;
		}
		vector<int> rc(1, state[1]);
		for (int q = 0; q < nc-1; ++q)
			rc.push_back(state[2+nw+q]);
		tbl.push_back(leaf.v+(*_chunk)[eos->k]->lp(*eos, ctx)+_mtr(eos->k, rc, trm));
		states.push_back(state);
	});
	if (tbl.empty())
		throw "failed to construct backward table in nphsmm::_minfer";
	vector<int> state = states[best ? rd::best(tbl) : rd::ln_draw(tbl)];
	while (t >= 0) {
		int P = state[1];
		int J = state[0];
		chunk& w = l.ch(t, J);
		w.k = P;
		s.c.push_back(w);
		int tn = t-w.len;
		if (tn < 0)
			break;
		vector<double> tb;
		vector<vector<int> > paths;
		vector<int> candidate;
		walk(walk, dp[tn], 0, candidate, [&](const vector<int>& prev, vt& leaf) {
			if (!leaf.is_init())
				return;
			if (nw >= 1 && prev[0] != state[2])
				return;
			for (int q = 1; q < nw; ++q)
				if (prev[1+q] != state[2+q])
					return;
			if (nc >= 2 && prev[1] != state[2+nw])
				return;
			for (int q = 1; q < nc-1; ++q)
				if (prev[1+nw+q] != state[2+nw+q])
					return;
			vector<int> rc;
			if (nc == 1)
				rc.push_back(prev[1]);
			else {
				for (int q = 0; q < nc-1; ++q)
					rc.push_back(state[2+nw+q]);
				rc.push_back(prev[2+nw+nc-2]);
			}
			tb.push_back(leaf.v+_mtr(P, rc, trm));
			paths.push_back(prev);
		});
		if (tb.empty())
			throw "failed to draw a predecessor state in nphsmm::_minfer";
		state = paths[best ? rd::best(tb) : rd::ln_draw(tb)];
		t = tn;
	}

	reverse(s.c.begin(), s.c.end());
	s.n.resize(s.c.size(), 0);
	return s;
}

void nphsmm::_mfill(clattice2& l, vt& dp, vt& am, vt& bos, vt& trm) {
	int nw = _cn-1;
	for (int t = 0; t < (int)l.c.size(); ++t) {
		for (int j = 0; j < l.size(t); ++j) {
			chunk& ch = l.ch(t, j+1);
			int s = t-ch.len;
			vt& as = (s < 0) ? bos : am[s];
			if (!as.is_init())
				continue;
			for (auto pt = l.begin(t, j); pt != l.end(t, j); ++pt) {
				int p = *pt;
				_mchain(l, s, nw, (*_chunk)[p]->h(), false, ch, p, l.prior[t][j], as,
				        dp[t][ch.len][p], (nw >= 1) ? am[t][ch.len] : am[t], trm);
			}
		}
	}
}

void nphsmm::_mchain(clattice2& l, int pos, int d, const context *c, bool unk, chunk& ch, int p, double ln_prior, vt& as, vt& dpn, vt& an, vt& trm) {
	if (d <= 0) {
		vector<int> rc;
		_mcls(max(_n-1, 1), rc, as, dpn, an[p], trm, p, ln_prior+(*_chunk)[p]->lp(ch, c));
		return;
	}
	for (auto it = as.begin(); it != as.end(); ++it) {
		int lam = it->first;
		vt& child = *(it->second);
		if (!child.is_init())
			continue;
		chunk& y = (lam > 0 && pos >= 0) ? l.ch(pos, lam) : l.ch(-1, 1);
		const context *h = !unk ? c->find(y.id) : NULL;
		_mchain(l, pos-y.len, d-1, h ? h : c, unk || !h, ch, p, ln_prior, child,
		        dpn[lam], (d > 1) ? an[lam] : an, trm);
	}
}

void nphsmm::_mcls(int e, vector<int>& rc, vt& as, vt& dpn, vt& an, vt& trm, int p, double base) {
	if (e <= 1) {
		double x = 0;
		bool init = false;
		for (auto it = as.begin(); it != as.end(); ++it) {
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			rc.push_back(it->first);
			x = math::lse(x, _mtr(p, rc, trm)+child.v, !init);
			rc.pop_back();
			init = true;
		}
		if (!init)
			return;
		dpn.v = base+x;
		dpn.set(true);
		an.v = math::lse(an.v, dpn.v, !an.is_init());
		an.set(true);
		return;
	}
	for (auto it = as.begin(); it != as.end(); ++it) {
		vt& child = *(it->second);
		if (!child.is_init())
			continue;
		rc.push_back(it->first);
		_mcls(e-1, rc, child, dpn[it->first], an[it->first], trm, p, base);
		rc.pop_back();
	}
}

double nphsmm::_mtr(int p, vector<int>& rc, vt& trm) {
	vt *node = &trm;
	for (auto r = rc.begin(); r != rc.end(); ++r)
		node = &(*node)[*r];
	vt& leaf = (*node)[p];
	if (!leaf.is_init()) {
		const context *u = _class->h();
		int d = 0;
		for (auto r = rc.begin(); r != rc.end() && d < _n-1; ++r, ++d) {
			const context *next = u->find(*r);
			if (!next)
				break;
			u = next;
		}
		leaf.v = _class->lp(p, u);
		leaf.set(true);
	}
	return leaf.v;
}

void nphsmm::_mtable(clattice2& l, int pos, int d, int e, const context *c, bool unk, chunk& ch, vt& as, vt& trm, vector<int>& cl, vector<int>& cr, vector<double>& tbl, vector<vector<int> >& lpath, vector<vector<int> >& rpath) {
	if (d > 0) {
		for (auto it = as.begin(); it != as.end(); ++it) {
			int lam = it->first;
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			chunk& y = (lam > 0 && pos >= 0) ? l.ch(pos, lam) : l.ch(-1, 1);
			const context *h = !unk ? c->find(y.id) : NULL;
			cl.push_back(lam);
			_mtable(l, pos-y.len, d-1, e, h ? h : c, unk || !h, ch, child, trm, cl, cr, tbl, lpath, rpath);
			cl.pop_back();
		}
	} else if (e > 1) {
		for (auto it = as.begin(); it != as.end(); ++it) {
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			cr.push_back(it->first);
			_mtable(l, pos, 0, e-1, c, unk, ch, child, trm, cl, cr, tbl, lpath, rpath);
			cr.pop_back();
		}
	} else {
		double em = (*_chunk)[ch.k]->lp(ch, c);
		for (auto it = as.begin(); it != as.end(); ++it) {
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			cr.push_back(it->first);
			tbl.push_back(em+_mtr(ch.k, cr, trm)+child.v);
			lpath.push_back(cl);
			rpath.push_back(cr);
			cr.pop_back();
		}
	}
}

void nphsmm::_length_prior(clattice2& l) {
	l.prior.resize(l.c.size());
	for (auto t = 0; t < (int)l.c.size(); ++t) {
		l.prior[t].resize(l.c[t].size(), 0);
		for (auto i = 0; i < (int)l.c[t].size(); ++i) {
			chunk& c = l.c[t][i];
			if (c.type < 0)
				continue;
			int change = 0;
			type tp = wordtype::get(c.wd(0));
			for (auto j = 0; j < c.len; ++j) {
				type u = wordtype::get(c.wd(j));
				if (tp != u)
					++change;
				tp = u;
			}
			double pr_dur = max(ZERO, nb.density((*_prior)[c.type], 1, c.len-1));
			double pr_chg = max(ZERO, nb.density((*_cprior)[c.type], c.len-change, change));
			l.prior[t][i] = log(pr_dur)+log(pr_chg);
		}
	}
}

void nphsmm::_resize() {
	if (_k+1 > _K)
		return;
	++_k;
	_chunk->push_back(shared_ptr<hpyp>(new hpyp(_cn)));
	_word->push_back(shared_ptr<hpyp>(new hpyp(_m)));
	_letter->push_back(shared_ptr<vpyp>(new vpyp(_l)));
	(*_chunk)[_k]->set_base((*_word)[_k].get());
	(*_word)[_k]->set_base((*_letter)[_k].get());
	(*_chunk)[_k]->set_h(_hl);
	(*_word)[_k]->set_h(_hl_word);
}

void nphsmm::_shrink() {
	--_k;
	_chunk->pop_back();
	_word->pop_back();
	_letter->pop_back();
}

