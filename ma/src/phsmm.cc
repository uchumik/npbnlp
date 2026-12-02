#include"phsmm.h"
#include"convinience.h"
#include"rd.h"
#include"wordtype.h"
#include"vtable.h"
#include"lattice.h"
#include"generator.h"
#include"negative_binomial.h"
#include"lpb_cache.h"
#include<random>
#include<algorithm>
#ifdef _OPENMP
#include<omp.h>
#endif

#define C 1
#define K 300
#define ZERO 1e-16

#define A 1.
#define B 1.
#define DEFAULT_H log(1e-4)

using namespace std;
using namespace npbnlp;


static unordered_map<int, int> wfreq;
static unordered_map<int, int> pfreq;
static negative_binomial nb;

phsmm::phsmm():_n(1),_m(10),_l(2),_k(20),_out(0),_v(C),_K(K),_a(1),_b(1),_dur_mu(0.5),_dur_kappa(2.0),_dur_r(0.0),_pos(new hpyp(_l)),_word(new vector<shared_ptr<hpyp> >),_letter(new vector<shared_ptr<vpyp> >),_lprior(new vector<double>(chartype::n, 0)),_cprior(new vector<double>(chartype::n, 0)),_num(new vector<int>(chartype::n, 0)),_change(new vector<int>(chartype::n, 0)),_len(new vector<int>(chartype::n, 0)),_words(new vector<int>(chartype::n, 0)) {
	_hl = DEFAULT_H;
	for (auto i = 0; i < _k+1; ++i) {
		_word->push_back(shared_ptr<hpyp>(new hpyp(_n)));
		_letter->push_back(shared_ptr<vpyp>(new vpyp(_m)));
		(*_word)[i]->set_base((*_letter)[i].get());
	}
	beta_distribution be;
	// duration prior
	for (auto& p : *_lprior)
		p = be(A, B);
	// type change prior
	for (auto& p : *_cprior)
		p = be(A, B);
}

phsmm::phsmm(int n, int m, int l, int k):_n(n),_m(m),_l(l),_k(k),_out(0),_v(C),_K(K),_a(1),_b(1),_dur_mu(0.5),_dur_kappa(2.0),_dur_r(0.0),_pos(new hpyp(_l)),_word(new vector<shared_ptr<hpyp> >),_letter(new vector<shared_ptr<vpyp> >),_lprior(new vector<double>(chartype::n,0)),_cprior(new vector<double>(chartype::n, 0)),_num(new vector<int>(chartype::n,0)),_change(new vector<int>(chartype::n, 0)),_len(new vector<int>(chartype::n, 0)),_words(new vector<int>(chartype::n, 0)) {
	_hl = DEFAULT_H;
	for (auto i = 0; i < _k+1; ++i) {
		_word->push_back(shared_ptr<hpyp>(new hpyp(_n)));
		_letter->push_back(shared_ptr<vpyp>(new vpyp(_m)));
		(*_word)[i]->set_base((*_letter)[i].get());
	}
	beta_distribution be;
	// duration prior
	for (auto& p : *_lprior)
		p = be(A, B);
	// type change prior
	for (auto& p : *_cprior)
		p = be(A, B);
}

phsmm::~phsmm() {
}

void phsmm::set_h(double h) {
	_hl = h;
	_pos->set_h(h);
	for (auto i = 0; i < (int)_word->size(); ++i)
		(*_word)[i]->set_h(h);
}

/* void phsmm::set(int v, int k) {
	_v = v;
	_K = k;
	_k = min(_k, _K);
	for (auto it = _letter->begin(); it != _letter->end(); ++it) {
		(*it)->set_v(_v);
	}
	//_pos->set_v(k);
} */

void phsmm::set_k(int k) {
	if (k <= 0)
		return;
	_K = k;
	_k = min(_k, _K);
}

void phsmm::set_duration_prior(double mu, double kappa, double r) {
	_dur_mu = mu;
	_dur_kappa = kappa;
	_dur_r = r;
}

int phsmm::n() {
	return _n;
}

int phsmm::m() {
	return _m;
}

int phsmm::l() {
	return _l;
}

void phsmm::slice(double a, double b) {
	if (a <= 0 || b <= 0) {
		return;
	}
	_a = a;
	_b = b;
}

void phsmm::save(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "wb")) == NULL)
		throw "failed to open save file in phsmm::save";
	try {
		if (fwrite(&_n, sizeof(int), 1, fp) != 1)
			throw "failed to write _n in phsmm::save";
		if (fwrite(&_m, sizeof(int), 1, fp) != 1)
			throw "failed to write _m in phsmm::save";
		if (fwrite(&_l, sizeof(int), 1, fp) != 1)
			throw "failed to write _l in phsmm::save";
		if (fwrite(&_k, sizeof(int), 1, fp) != 1)
			throw "failed to write _k in phsmm::save";
		if (fwrite(&_v, sizeof(int), 1, fp) != 1)
			throw "failed to write _v in phsmm::save";
		if (fwrite(&_K, sizeof(int), 1, fp) != 1)
			throw "failed to write _K in phsmm::save";
		_pos->save(fp);
		for (auto i = 0; i < _k+1; ++i) {
			(*_word)[i]->save(fp);
			(*_letter)[i]->save(fp);
		}
		int n = _cprior->size();
		if (fwrite(&n, sizeof(int), 1, fp) != 1)
			throw "failed to save prior class num in phsmm::save";
		if (fwrite(_lprior->data(), sizeof(double), n, fp) != n)
			throw "failed to save duration prior in phsmm::save";
		if (fwrite(_cprior->data(), sizeof(double), n, fp) != n)
			throw "failed to save type change prior in phsmm::save";
		if (fwrite(&_dur_mu, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_mu in phsmm::save";
		if (fwrite(&_dur_kappa, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_kappa in phsmm::save";
		if (fwrite(&_dur_r, sizeof(double), 1, fp) != 1)
			throw "failed to save _dur_r in phsmm::save";
		if (fwrite(&_hl, sizeof(double), 1, fp) != 1)
			throw "failed to save _hl in phsmm::save";
	} catch (const char *ex) {
		throw ex;
	}
	fclose(fp);
}

void phsmm::load(const char *file) {
	_out = 0;
	FILE *fp = NULL;
	if ((fp = fopen(file, "rb")) == NULL)
		throw "failed to open save file in phsmm::load";
	try {
		if (fread(&_n, sizeof(int), 1, fp) != 1)
			throw "failed to read _n in phsmm::load";
		if (fread(&_m, sizeof(int), 1, fp) != 1)
			throw "failed to read _m in phsmm::load";
		if (fread(&_l, sizeof(int), 1, fp) != 1)
			throw "failed to read _l in phsmm::load";
		if (fread(&_k, sizeof(int), 1, fp) != 1)
			throw "failed to read _k in phsmm::load";
		if (fread(&_v, sizeof(int), 1, fp) != 1)
			throw "failed to read _v in phsmm::load";
		if (fread(&_K, sizeof(int), 1, fp) != 1)
			throw "failed to read _K in phsmm::load";
		_pos->load(fp);
		while ((int)_word->size() < _k+1) {
			_word->push_back(shared_ptr<hpyp>(new hpyp(_n)));
			_letter->push_back(shared_ptr<vpyp>(new vpyp(_m)));
			(*_word)[_word->size()-1]->set_base((*_letter)[_word->size()-1].get());
		}
		for (auto i = 0; i < _k+1; ++i) {
			(*_word)[i]->load(fp);
			(*_letter)[i]->load(fp);
		}
		int n = 0;
		if (fread(&n, sizeof(int), 1, fp) != 1)
			throw "failed to read prior class num in phsmm::load";
		_lprior->resize(n);
		_cprior->resize(n);
		if (fread(_lprior->data(), sizeof(double), n, fp) != n)
			throw "failed to read duration prior in phsmm::load";
		if (fread(_cprior->data(), sizeof(double), n, fp) != n)
			throw "failed to read type change prior in phsmm::load";
		double dur_mu = 0.5;
		double dur_kappa = 2.0;
		double dur_r = 0.0;
		if (fread(&dur_mu, sizeof(double), 1, fp) == 1)
			_dur_mu = dur_mu;
		if (fread(&dur_kappa, sizeof(double), 1, fp) == 1)
			_dur_kappa = dur_kappa;
		if (fread(&dur_r, sizeof(double), 1, fp) == 1)
			_dur_r = dur_r;
		if (fread(&_hl, sizeof(double), 1, fp) != 1)
			_hl = DEFAULT_H;
		set_h(_hl);
	} catch (const char *ex) {
		throw ex;
	}
	fclose(fp);
}

/*
 // random init
void phsmm::init(sentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<wid> dic = wid::create();
	uniform_int_distribution<> u(1, _k-1);
	shared_ptr<generator> g = generator::create();
	for (int i = 0; i < s.size(); ++i) {
		word& x = s.wd(i);
		x.pos = u((*g)());
		if ((*dic)[x] == 1) { // unk
			x.id = dic->index(x);
		} else {
			x.id = (*dic)[x];
		}
		wfreq[x.id]++;
		context *p = _pos->h();
		for (int j = 1; j < _l; ++j) {
			word& w = s.wd(i-j);
			p = p->make(w.pos);
		}
		context *h = (*_word)[x.pos]->make(s, i);
		(*_word)[x.pos]->add(x, h);
		_pos->add(x.pos, p);
		pfreq[x.pos]++;
	}
	// eos
	context *h = (*_word)[0]->make(s, s.size());
	(*_word)[0]->add(s.wd(s.size()),h);
	context *p = _pos->h();
	int eos = s.size();
	for (int j = 1; j < _l; ++j) {
		word& w = s.wd(eos-j);
		p = p->make(w.pos);
	}
	_pos->add(s.wd(s.size()).pos, p);
}
*/

// initialization by model
void phsmm::init(sentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<wid> dic = wid::create();
	for (int i = 0; i < s.size(); ++i) {
		word& x = s.wd(i);
		if ((*dic)[x] == 1) { // unk
			x.id = dic->index(x);
		} else {
			x.id = (*dic)[x];
		}
		wfreq[x.id]++;
		context *p = _pos->h();
		for (int j = 1; j < _l; ++j) {
			word& w = s.wd(i-j);
			p = p->make(w.pos);
			//context *q = p->make(w.pos);
			//if (!q)
			//	break;
			//p = q;
		}
		lpb_clear();
		vector<double> table;
		for (int k = 1; k < _k+1; ++k) {
			const context *c = (*_word)[k]->h();
			for (int j = 1; j < _n; ++j) {
				word& w = s.wd(i-j);
				context *d = c->find(w.id);
				if (!d)
					break;
				c = d;
			}
			double lp = _pos->lp(k, p)+(*_word)[k]->lp(x, c);
			table.push_back(lp);
		}
		int pos = 1+rd::ln_draw(table);
		x.pos = pos;
		if (pos == _k) {
			_resize();
		}
		context *h = (*_word)[pos]->make(s, i);
		(*_word)[pos]->add(x, h);
		_pos->add(pos, p);
		pfreq[pos]++;
		type wt = wordtype::get(x);
		++(*_words)[wt];
		type t = chartype::get(x[0]);
		for (int j = 1; j < x.len; ++j) {
			type u = chartype::get(x[j]);
			if (t != u)
				++(*_change)[wt];
			t = u;
		}
		(*_len)[wt] += x.len;
		(*_num)[wt] += x.len-1;
	}
	// eos
	context *h = (*_word)[0]->make(s, s.size());
	(*_word)[0]->add(s.wd(s.size()),h);
	context *p = _pos->h();
	int eos = s.size();
	for (int j = 1; j < _l; ++j) {
		word& w = s.wd(eos-j);
		p = p->make(w.pos);
	}
	_pos->add(s.wd(s.size()).pos, p);
}

void phsmm::add(sentence& s) {
	lock_guard<mutex> m(_mutex);
	shared_ptr<wid> dic = wid::create();
	for (auto i = 0; i < s.size(); ++i) {
		word& w = s.wd(i);
		if ((*dic)[w] == 1) {
			w.id = dic->index(w);
		} else {
			w.id = (*dic)[w];
		}
		wfreq[w.id]++;
		pfreq[w.pos]++;
	}
	int rd[s.size()+1] = {0};
	rd::shuffle(rd, s.size()+1);
	for (int i = 0; i < s.size()+1; ++i) {
		word& w = s.wd(rd[i]);
		context *h = (*_word)[w.pos]->make(s, rd[i]);
		(*_word)[w.pos]->add(w, h);
		// update pos arrangement
		context *p = _pos->h();
		for (int j = 1; j < _l; ++j) {
			word& x = s.wd(rd[i]-j);
			p = p->make(x.pos);
		}
		_pos->add(w.pos, p);
		if (w.pos == _k)
			_resize();
		if (!w.id) // skip bos/eos
			continue;
		type wt = wordtype::get(w);
		++(*_words)[wt];
		type t = chartype::get(w[0]);
		for (int j = 1; j < w.len; ++j) {
			type u = chartype::get(w[j]);
			if (t != u)
				++(*_change)[wt];
			t = u;
		}
		(*_len)[wt] += w.len;
		(*_num)[wt] += w.len-1;
	}
	if (_out > 0)
		--_out;
	if (_out == 0) {
		while (_k > 1 && pfreq[_k] == 0 && pfreq[_k-1] == 0)
			_shrink();
	}
}

void phsmm::remove(sentence& s) {
	lock_guard<mutex> m(_mutex);
	++_out;
	shared_ptr<wid> dic = wid::create();
	for (auto i = 0; i < s.size(); ++i) {
		word& w = s.wd(i);
		wfreq[w.id]--;
		pfreq[w.pos]--;
		if (wfreq[w.id] == 0) {
			dic->remove(w);
			wfreq.erase(w.id);
		}
	}
	for (int i = 0; i < s.size()+1; ++i) {
		word& w = s.wd(i);
		context *h = (*_word)[w.pos]->find(s, i);
		(*_word)[w.pos]->remove(w, h);
		// update pos arrangement
		context *p = _pos->h();
		for (int j = 1; j < _l; ++j) {
			word& x = s.wd(i-j);
			p = p->find(x.pos);
		}
		_pos->remove(w.pos, p);
		if (!w.id) // skip bos/eos
			continue;
		type wt = wordtype::get(w);
		--(*_words)[wt];
		type t = chartype::get(w[0]);
		for (int j = 1; j < w.len; ++j) {
			type u = chartype::get(w[j]);
			if (t != u)
				--(*_change)[wt];
			t = u;
		}
		(*_len)[wt] -= w.len;
		(*_num)[wt] -= w.len-1;
	}
}

void phsmm::estimate(int iter) {
	for (int i = 1; i < _k+1; ++i) {
		(*_word)[i]->gibbs(iter);
		(*_word)[i]->estimate(iter);
		(*_letter)[i]->estimate(iter);
	}
	_pos->estimate(iter);
	// type change prior and duration prior
	beta_distribution be;
	for (auto t = 0; t < chartype::n; ++t) {
		// Each word contributes one termination and len-1 continuations.
		double kappa = _dur_kappa;
		if (_dur_r > 0 && (*_words)[t] > 0)
			kappa = _dur_r * (*_words)[t];
		(*_lprior)[t] = be(kappa*_dur_mu+(*_words)[t], kappa*(1.-_dur_mu)+(*_num)[t]);
		// _type_prior scores a word as density(p, len-change, change), so the
		// successes the likelihood counts sum to _len-_change, not _num-_change.
		// The len-1 adjacent pairs would give _num-_change, but density() returns
		// 0 for x <= 0 and a length-1 word has no pair, so the call carries one
		// extra success and the posterior has to match it.
		(*_cprior)[t] = be(A+(*_len)[t]-(*_change)[t], B+(*_change)[t]);
	}
}

void phsmm::poisson_correction(int n) {
	for (int i = 1; i < _k+1; ++i) {
		(*_word)[i]->poisson_correction(n);
	}
}

sentence phsmm::parse(io& f, int i) {
	return _minfer(f, i, true, NULL);
}

sentence phsmm::sample(io& f, int i) {
	return _minfer(f, i, false, NULL);
}

sentence phsmm::sample(io& f, int i, sentence *cur) {
	return _minfer(f, i, false, cur);
}

void phsmm::_slice(lattice& l, sentence *cur) {
	beta_distribution be;
	vector<vector<int> > anchor(l.w.size());
	for (auto t = 0; t < (int)l.w.size(); ++t)
		anchor[t].resize(l.size(t), 0);
	// During Gibbs sampling, use the removed sentence as the slice anchor.  Its
	// cells therefore stay in the permitted lattice; parse has no such state.
	if (cur) {
		int t = -1;
		for (auto w = cur->w.begin(); w != cur->w.end(); ++w) {
			t += w->len;
			if (t >= 0 && t < (int)l.w.size() && w->len <= l.size(t))
				anchor[t][w->len-1] = w->pos;
		}
	}
	for (auto t = 0; t < (int)l.w.size(); ++t) {
		// marginarize \sum_k p(c_{t-j+1}^t, k)
		//vector<double> lpw;
		for (auto j = 0; j < l.size(t); ++j) {
			word& w = l.wd(t, j+1);
			double z = 0; // p(c_{t-j+1}^t)
			vector<double> table;
			for (auto k = 1; k < _k+1; ++k) {
				double lp = (*_word)[k]->lp(w, (*_word)[k]->h())+_pos->lp(k, _pos->h());
				z = math::lse(z, lp, (z==0));
				table.push_back(lp);
			}
			// p(k|c_{t-j+1}~t)
			for (auto i = table.begin(); i != table.end(); ++i) {
				*i -= z;
			}
			//lpw.push_back(z);
			// for slice pos
			/*
			   for (auto k = 1; k < _k+1; ++k) {
			// p(k|c_{t-j+1}~t)
			double lp = (*_word)[k]->lp(*w, (*_word)[k]->h())+_pos->lp(k, _pos->h())-z;
			table.push_back(lp);
			}
			*/
			//w->pos = rd::ln_draw(table)+1;
			int id = anchor[t][j]-1;
			if (id < 0 || id >= _k)
				id = rd::ln_draw(table);
			double mu = log(be(_a, _b))+table[id];
			for (auto i = 0; i < (int)table.size(); ++i) {
				if (table[i] >= mu)
					l.k[t][j].push_back(i+1);
			}
			if (anchor[t][j] && find(l.k[t][j].begin(), l.k[t][j].end(), anchor[t][j]) == l.k[t][j].end())
				throw "slice removed the current phsmm state";

		}
		/*
		//uniform_int_distribution<> v(1, l.size(t));
		//int len = v((*g)()); // for slice words
		int len = 1+rd::ln_draw(lpw);
		double nu = log(be(_a, _b))+lpw[len-1];
		for (auto j = 0; j < lpw.size(); ++j) {
		if (lpw[j] < nu) {
		l.check[t][j] = 1;
		}
		}
		*/
	}
}

void phsmm::_type_prior(lattice& l) {
	l.prior.resize(l.w.size());
	for (auto t = 0; t < (int)l.w.size(); ++t) {
		l.prior[t].resize(l.size(t), 0);
		for (auto j = 0; j < l.size(t); ++j) {
			word& w = l.wd(t, j+1);
			type wt = wordtype::get(w);
			type tp = chartype::get(w[0]);
			int change = 0;
			for (auto k = 1; k < w.len; ++k) {
				type u = chartype::get(w[k]);
				if (tp != u)
					++change;
				tp = u;
			}
			double pr_dur = max(ZERO, nb.density((*_lprior)[wt], 1, w.len-1));
			double pr_chg = max(ZERO, nb.density((*_cprior)[wt], w.len-change, change));
			l.prior[t][j] = log(pr_dur)+log(pr_chg);
		}
	}
}

sentence phsmm::_minfer(io& f, int i, bool best, sentence *cur) {
	lpb_clear();
	lattice l(f, i);
	vt dp, am, trm, bos;
	_slice(l, cur);
	_type_prior(l);
	int nw = _n-1;
	int nc = max(_l-1, 1);
	vt *node = &bos;
	for (int d = 0; d < nw+nc; ++d)
		node = &(*node)[0];
	node->v = 0;
	node->set(true);
	_mfill(l, dp, am, bos, trm);

	sentence s;
	word *eos = l.wp(l.w.size(), 1);
	int t = (int)l.w.size()-eos->len;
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
		const context *ctx = (*_word)[eos->pos]->h();
		bool unk = false;
		int pos = t;
		for (int q = 0; q < nw; ++q) {
			int len = (q == 0) ? state[0] : state[1+q];
			word& y = (len > 0 && pos >= 0) ? l.wd(pos, len) : l.wd(-1, 1);
			const context *h = !unk ? ctx->find(y.id) : NULL;
			ctx = h ? h : ctx;
			unk = unk || !h;
			pos -= y.len;
		}
		vector<int> rc(1, state[1]);
		for (int q = 0; q < nc-1; ++q)
			rc.push_back(state[2+nw+q]);
		tbl.push_back(leaf.v+(*_word)[eos->pos]->lp(*eos, ctx)+_mtr(eos->pos, rc, trm));
		states.push_back(state);
	});
	if (tbl.empty())
		throw "failed to construct backward table in phsmm::_minfer";
	vector<int> state = states[best ? rd::best(tbl) : rd::ln_draw(tbl)];
	while (t >= 0) {
		int P = state[1];
		int J = state[0];
		word& w = l.wd(t, J);
		w.pos = P;
		s.w.push_back(w);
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
			throw "failed to draw a predecessor state in phsmm::_minfer";
		state = paths[best ? rd::best(tb) : rd::ln_draw(tb)];
		t = tn;
	}

	reverse(s.w.begin(), s.w.end());
	s.n.resize(s.w.size(), 0);
	return s;
}

void phsmm::_mfill(lattice& l, vt& dp, vt& am, vt& bos, vt& trm) {
	int nw = _n-1;
	for (int t = 0; t < (int)l.w.size(); ++t) {
		for (int j = 0; j < l.size(t); ++j) {
			word& w = l.wd(t, j+1);
			int s = t-w.len;
			vt& as = (s < 0) ? bos : am[s];
			if (!as.is_init())
				continue;
			for (auto pt = l.sbegin(t, j); pt != l.send(t, j); ++pt) {
				int p = *pt;
				_mchain(l, s, nw, (*_word)[p]->h(), false, w, p, l.prior[t][j], as,
				        dp[t][w.len][p], (nw >= 1) ? am[t][w.len] : am[t], trm);
			}
		}
	}
}

void phsmm::_mchain(lattice& l, int pos, int d, const context *c, bool unk, word& w, int p, double ln_prior, vt& as, vt& dpn, vt& an, vt& trm) {
	if (d <= 0) {
		vector<int> rc;
		_mcls(max(_l-1, 1), rc, as, dpn, an[p], trm, p, ln_prior+(*_word)[p]->lp(w, c));
		return;
	}
	for (auto it = as.begin(); it != as.end(); ++it) {
		int lam = it->first;
		vt& child = *(it->second);
		if (!child.is_init())
			continue;
		word& y = (lam > 0 && pos >= 0) ? l.wd(pos, lam) : l.wd(-1, 1);
		const context *h = (!unk) ? c->find(y.id) : NULL;
		_mchain(l, pos-y.len, d-1, h ? h : c, unk || !h, w, p, ln_prior, child,
		        dpn[lam], (d > 1) ? an[lam] : an, trm);
	}
}

void phsmm::_mcls(int e, vector<int>& rc, vt& as, vt& dpn, vt& an, vt& trm, int p, double base) {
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

double phsmm::_mtr(int p, vector<int>& rc, vt& trm) {
	vt *node = &trm;
	for (auto r = rc.begin(); r != rc.end(); ++r)
		node = &(*node)[*r];
	vt& leaf = (*node)[p];
	if (!leaf.is_init()) {
		const context *u = _pos->h();
		int d = 0;
		for (auto r = rc.begin(); r != rc.end() && d < _l-1; ++r, ++d) {
			const context *next = u->find(*r);
			if (!next)
				break;
			u = next;
		}
		leaf.v = _pos->lp(p, u);
		leaf.set(true);
	}
	return leaf.v;
}

void phsmm::_mtable(lattice& l, int pos, int d, int e, const context *c, bool unk, word& w, vt& as, vt& trm, vector<int>& cl, vector<int>& cr, vector<double>& tbl, vector<vector<int> >& lpath, vector<vector<int> >& rpath) {
	if (d > 0) {
		for (auto it = as.begin(); it != as.end(); ++it) {
			int lam = it->first;
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			word& y = (lam > 0 && pos >= 0) ? l.wd(pos, lam) : l.wd(-1, 1);
			const context *h = (!unk) ? c->find(y.id) : NULL;
			cl.push_back(lam);
			_mtable(l, pos-y.len, d-1, e, h ? h : c, unk || !h, w, child, trm, cl, cr, tbl, lpath, rpath);
			cl.pop_back();
		}
	} else if (e > 1) {
		for (auto it = as.begin(); it != as.end(); ++it) {
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			cr.push_back(it->first);
			_mtable(l, pos, 0, e-1, c, unk, w, child, trm, cl, cr, tbl, lpath, rpath);
			cr.pop_back();
		}
	} else {
		double em = (*_word)[w.pos]->lp(w, c);
		for (auto it = as.begin(); it != as.end(); ++it) {
			vt& child = *(it->second);
			if (!child.is_init())
				continue;
			cr.push_back(it->first);
			tbl.push_back(em+_mtr(w.pos, cr, trm)+child.v);
			lpath.push_back(cl);
			rpath.push_back(cr);
			cr.pop_back();
		}
	}
}

void phsmm::_resize() {
	if (_k+1 > _K)
		return;
	++_k;
	_word->push_back(shared_ptr<hpyp>(new hpyp(_n)));
	_letter->push_back(shared_ptr<vpyp>(new vpyp(_m)));
	(*_word)[_k]->set_base((*_letter)[_k].get());
	(*_word)[_k]->set_h(_hl);
}

void phsmm::_shrink() {
	--_k;
	_word->pop_back();
	_letter->pop_back();
}

