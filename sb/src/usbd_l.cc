#include"usbd_l.h"
#include"kn.h"
#include"hpy.h"
#include"frozen_lm.h"
#ifndef USBD_NO_CSR
#include"csr_lm.h"
#endif
#include"beta.h"
#include"rd.h"
#include<random>
#define BUFSIZE 256

using namespace std;
using namespace npbnlp;

usbd_l::usbd_l():usbd_l(3, smoothing::hpy) {
}

usbd_l::usbd_l(int n, smoothing s):_n(n),_csr(s == smoothing::csr),_lm(nullptr), _A(1),_B(1),_C(9),_D(1),_E(9),_F(1) {
	switch (s) {
		case smoothing::kn:
			_lm = shared_ptr<dalm>(new kn(_n));
			break;
		case smoothing::hpy:
			_lm = shared_ptr<dalm>(new hpy(_n));
			break;
		case smoothing::frozen:
			_lm = shared_ptr<dalm>(new frozen_lm(_n));
			break;
		#ifndef USBD_NO_CSR
		case smoothing::csr:
			_lm = shared_ptr<dalm>(new csr_lm(_n));
			break;
		#endif
		default:
			break;
	}
	beta_distribution be;
	_general_prior = be(_A, _B);
	_cr_prior = be(_C, _D);
	_pnc_prior = be(_E, _F);
}

usbd_l::~usbd_l() {
}

usbd_l::usbd_l(const usbd_l& d) {
	_n = d._n;
	_csr = d._csr;
	_lm = d._lm;
	_A = d._A;
	_B = d._B;
	_C = d._C;
	_D = d._D;
	_E = d._E;
	_F = d._F;
	_punc.clear();
	for (auto& i : d._punc) {
		_punc.emplace_back(i);
	}
	_general_prior = d._general_prior;
	_cr_prior = d._cr_prior;
	_pnc_prior = d._pnc_prior;
}

usbd_l& usbd_l::operator=(const usbd_l& d) {
	_n = d._n;
	_csr = d._csr;
	_lm = d._lm;
	_A = d._A;
	_B = d._B;
	_C = d._C;
	_D = d._D;
	_E = d._E;
	_F = d._F;
	_punc.clear();
	for (auto& i : d._punc) {
		_punc.emplace_back(i);
	}
	_general_prior = d._general_prior;
	_cr_prior = d._cr_prior;
	_pnc_prior = d._pnc_prior;
	return *this;
}

void usbd_l::set_punc(unsigned int c) {
	if (find(_punc.begin(),_punc.end(),c) == _punc.end())
		_punc.emplace_back(c);
}


void usbd_l::set_prior(double g, double c, double p) {
	if (g > 0)
		_general_prior = g;
	if (c > 0)
		_cr_prior = c;
	if (p > 0)
		_pnc_prior = p;
}

void usbd_l::set_general_prior(double p) {
	if (p > 0)
		_general_prior = p;
}

void usbd_l::set_cr_prior(double p) {
	if (p > 0)
		_cr_prior = p;
}

void usbd_l::set_punc_prior(double p) {
	if (p > 0)
		_pnc_prior = p;
}

void usbd_l::set_hyper_general(double a, double b) {
	if (a >= 0 && b >= 0) {
		_A = a;
		_B = b;
	}
	beta_distribution be;
	_general_prior = be(_A, _B);
}

void usbd_l::set_hyper_cr(double c, double d) {
	if (c >= 0 && d >= 0) {
		_C = c;
		_D = d;
	}
	beta_distribution be;
	_general_prior = be(_C, _D);
}

void usbd_l::set_hyper_punc(double e, double f) {
	if (e >= 0 && f >= 0) {
		_E = e;
		_F = f;
	}
	beta_distribution be;
	_general_prior = be(_E, _F);
}

void usbd_l::estimate_lm_hyper(int iter) {
	_lm->estimate(iter);
}

void usbd_l::estimate_prior(cio& corpus, vector<vector<int> >& boundaries) {
	_estimate_gen_cr_prior(corpus, boundaries);
	// for punctuation
	_estimate_punc_prior(corpus, boundaries);
}

void usbd_l::add(io& d, vector<int>& head) {
	int size = head.size()-1;
	int rd[size] = {0};
	rd::shuffle(rd, size);
	for (auto i = 0; i < size; ++i) {
		int h = head[rd[i]];
		int t = head[rd[i]+1];
		word w(*d.raw, h, t-h);
		_lm->add(w);
	}
}

void usbd_l::remove(io& d, vector<int>& head) {
	int size = head.size()-1;
	for (auto i = 0; i < size; ++i) {
		int h = head[i];
		int t = head[i+1];
		word w(*d.raw, h, t-h);
		_lm->remove(w);
	}
}

void usbd_l::_estimate_gen_cr_prior(cio& corpus, vector<vector<int> >& boundaries) {
	double a = 0, b = 0, c = 0, d = 0;
	for (auto i : boundaries) {
		a += i.size()-1;
	}
	for (auto i = 0; i < (int)corpus.chunk->size(); ++i) {
		io& doc = (*corpus.chunk)[i];
		b += doc.raw->size();
		int match = 0;
		int j = 0, k = 0;
		while (1) {
			if (doc.head[j] == boundaries[i][k]) {
				++j, ++k, ++match;
			} else if (doc.head[j] < boundaries[i][k]) {
				++j;
			} else if (doc.head[j] > boundaries[i][k]) {
				++k;
			}
			if (j >= (int)doc.head.size() && k >= (int)boundaries[i].size())
				break;
		}
		c += match - 1; // discount match at bos
		d += doc.head.size() - 1; // discount head[0]
	}
	b -= a;
	d -= c;
	beta_distribution be;
	_general_prior = be(_A+a, _B+b);
	_cr_prior = be(_C+c, _D+d);
}

void usbd_l::_estimate_punc_prior(cio& corpus, vector<vector<int> >& boundaries) {
	double e = 0, f = 0;
	for (auto i = 0; i < (int)corpus.chunk->size(); ++i) {
		io& doc = (*corpus.chunk)[i];
		int bsize = (int)boundaries[i].size();
		int k = 1;
		int match = 0;
		int count = 0;
		for (auto j = 0; j < (int)doc.raw->size(); ++j) {
			auto it = find(_punc.begin(), _punc.end(), (*doc.raw)[j]);
			if (it == _punc.end()) {
				continue;
			}
			while (k < bsize-1 && boundaries[i][k] < j+1)
				++k;
			if (k < bsize && boundaries[i][k] == j+1) {
				++match;
			} else {
				++count;
			}
		}
		e += match;
		f += count;
	}
	beta_distribution be;
	_pnc_prior = be(_E+e, _F+f);
}

void usbd_l::pretrain(io& f, int iter) {
	int size = f.head.size() - 1;
	for (auto i = 0; i < iter; ++i) {
		int rd[size] = {0};
		rd::shuffle(rd, size);
		for (auto j = 0; j < size; ++j) {
			int head = f.head[rd[j]];
			int tail = f.head[rd[j]+1];
			word w(*f.raw, head, tail-head);
			if (i > 0)
				_lm->remove(w);
			_lm->add(w);
		}
		_lm->estimate(20);
	}
}

void usbd_l::init(cio& c, int n) {
	return;
}

void usbd_l::sample(io& d, vector<int>& b) {
	if (d.raw->size() > BUFSIZE) {
		auto i = d.head[0];
		while (i < (int)d.raw->size()) {
			io g;
			g.head.clear();
			g.raw = d.raw;
			g.head.emplace_back(i);
			for (auto j = 0; j < (int)d.head.size() && d.head[j] < i+BUFSIZE; ++j) {
				if (d.head[j] > i)
					g.head.emplace_back(d.head[j]);
			}
			if (g.head[g.head.size()-1] != d.head[d.head.size()-1]) {
				g.head.emplace_back(min((int)d.raw->size(), i+BUFSIZE));
			}
			vector<int> c;
			_sample(g, c);
			if (i == 0) {
				for (auto& j : c) {
					b.emplace_back(j);
				}
			} else {
				if (!b.empty())
					b.pop_back();
				for (auto k = 1; k < (int)c.size(); ++k) {
					b.emplace_back(c[k]);
				}
			}
			if (c.size() > 2) {
				i = c[c.size()-2];
			} else {
				//i = min((int)d.raw->size(), i+BUFSIZE/2);
				i = min((int)d.raw->size(), i+BUFSIZE-_n);
			}
		}
	} else {
		_sample(d, b);
	}
}

// O(T) FFBS。j>=L(L=_n-1)のlongバケツはScore(s,t)=A(s)+B(t)に加法分離できる
// (docs/ffbs_math_explainer_2026-12.md、docs/ffbs_backward_sampling_o_t_2026-12.md)。
// A_marg[k] = 先頭k文字が完全な文列に分解できる対数周辺確率(k=0の空列は0)。
// Aarr[s]/Rarr[s] = long候補開始位置sのA(s)と、その累積logsumexp(s'<=sの和)。
// 後ろ向きは「short各候補+long総質量」でまずカテゴリカル抽選し、long側が
// 選ばれた場合に限り、Rarrに対する逐次棄却スキャンでsを1つ確定する
// (この順序を守らないとO(T^2)に戻る、2026-12-23レビュー指摘)。
void usbd_l::_sample(io& f, vector<int>& b) {
	vector<double> cum;
	vector<vector<double> > bos;
	vector<vector<double> > eos;
	_cumurative(f, cum);
	_bos(f, bos);
	_eos(f, eos);
	int size = f.head.size()-1;
	int head = f.head[0];
	int tail = f.head[size];
	int len = tail-head;
	int L = max(1, _n-1);
	vector<double> A_marg(len+1, 0.0);
	int nlong = max(0, len-L+1);
	vector<double> Aarr(nlong), Rarr(nlong);
	for (int t = 0; t < len; ++t) {
		int bnum = t+1;
		if (bnum >= L) {
			int s_new = bnum-L;
			double a_s = A_marg[s_new]+bos[s_new][_n-2]-cum[s_new+_n-2];
			Aarr[s_new] = a_s;
			Rarr[s_new] = (s_new == 0) ? a_s : math::lse(Rarr[s_new-1], a_s);
		}
		double acc = 0;
		bool first = true;
		int jmax = min(bnum, L-1);
		for (int j = 1; j <= jmax; ++j) {
			int s = t-j+1;
			int bb = min(j-1, _n-2);
			int e = min(j, _n-1);
			double lp = cum[t]-cum[s+bb]+bos[s][bb]+eos[t+1][e];
			acc = math::lse(acc, lp+A_marg[s], first);
			first = false;
		}
		if (bnum >= L) {
			int s_max = bnum-L;
			double Bt = cum[t]+eos[t+1][_n-1];
			acc = math::lse(acc, Bt+Rarr[s_max], first);
			first = false;
		}
		A_marg[t+1] = acc;
	}
	b.emplace_back(tail);
	int t = len-1;
	uniform u;
	while (t >= 0) {
		int bnum = t+1;
		int jmax = min(bnum, L-1);
		vector<double> table;
		for (int j = 1; j <= jmax; ++j) {
			int s = t-j+1;
			int bb = min(j-1, _n-2);
			int e = min(j, _n-1);
			double lp = cum[t]-cum[s+bb]+bos[s][bb]+eos[t+1][e];
			table.emplace_back(lp+A_marg[s]);
		}
		int s_max = -1;
		if (bnum >= L) {
			s_max = bnum-L;
			double Bt = cum[t]+eos[t+1][_n-1];
			table.emplace_back(Bt+Rarr[s_max]);
		}
		int idx = (table.size() == 1) ? 0 : rd::ln_draw(table);
		int l;
		if (s_max >= 0 && idx == (int)table.size()-1) {
			int p = s_max;
			while (p > 0) {
				double thresh = Aarr[p]-Rarr[p];
				if (log(u(0,1)) < thresh)
					break;
				--p;
			}
			l = t-p+1;
		} else {
			l = idx+1;
		}
		t -= l;
		if (t >= 0)
			b.emplace_back(head+t+1);
	}
	b.emplace_back(head);
	reverse(b.begin(), b.end());
}

void usbd_l::parse(io& d, vector<int>& b) {
	if (d.raw->size() > BUFSIZE) {
		auto i = d.head[0];
		while (i < (int)d.raw->size()) {
			io g;
			g.head.clear();
			g.raw = d.raw;
			g.head.emplace_back(i);
			for (auto j = 0; j < (int)d.head.size() && d.head[j] < i+BUFSIZE; ++j) {
				if (d.head[j] > i)
					g.head.emplace_back(d.head[j]);
			}
			if (g.head[g.head.size()-1] != d.head[d.head.size()-1]) {
				g.head.emplace_back(min((int)d.raw->size(), i+BUFSIZE));
			}
			vector<int> c;
			_parse(g, c);
			if (i == 0) {
				for (auto& j : c) {
					b.emplace_back(j);
				}
			} else {
				if (!b.empty())
					b.pop_back();
				for (auto k = 1; k < (int)c.size(); ++k) {
					b.emplace_back(c[k]);
				}
			}
			if (c.size() > 2) {
				i = c[c.size()-2];
			} else {
				i = min((int)d.raw->size(), i+BUFSIZE/2);
			}
		}
	} else {
		_parse(d, b);
	}
}

// _sampleと同じ前向き周辺確率(lse)だが、後ろ向きは確率的サンプリングでなく
// argmax(決定的)。longバケツの「一番良い候補」はlogsumexp(Rarr)ではなく
// 累積max(Marr/argM)で求める必要がある(Rarrは候補数に応じて架空に底上げ
// されるため、argmaxに使うとlong側へ誤ったバイアスがかかる。
// docs/ffbs_parse_argmax_bias_explainer_2026-12.md参照)。
// long内部の同点はs最大(=j最短)を、short/longの同点はshortを優先する
// (旧rd::bestの、table内で先に現れる候補を残す挙動に一致させるため)。
void usbd_l::_parse(io& f, vector<int>& b) {
	vector<double> cum;
	vector<vector<double> > bos;
	vector<vector<double> > eos;
	_cumurative(f, cum);
	_bos(f, bos);
	_eos(f, eos);
	int size = f.head.size()-1;
	int head = f.head[0];
	int tail = f.head[size];
	int len = tail-head;
	int L = max(1, _n-1);
	vector<double> A_marg(len+1, 0.0);
	int nlong = max(0, len-L+1);
	vector<double> Aarr(nlong), Rarr(nlong), Marr(nlong);
	vector<int> argM(nlong);
	for (int t = 0; t < len; ++t) {
		int bnum = t+1;
		if (bnum >= L) {
			int s_new = bnum-L;
			double a_s = A_marg[s_new]+bos[s_new][_n-2]-cum[s_new+_n-2];
			Aarr[s_new] = a_s;
			Rarr[s_new] = (s_new == 0) ? a_s : math::lse(Rarr[s_new-1], a_s);
			if (s_new == 0 || a_s >= Marr[s_new-1]) {
				Marr[s_new] = a_s;
				argM[s_new] = s_new;
			} else {
				Marr[s_new] = Marr[s_new-1];
				argM[s_new] = argM[s_new-1];
			}
		}
		double acc = 0;
		bool first = true;
		int jmax = min(bnum, L-1);
		for (int j = 1; j <= jmax; ++j) {
			int s = t-j+1;
			int bb = min(j-1, _n-2);
			int e = min(j, _n-1);
			double lp = cum[t]-cum[s+bb]+bos[s][bb]+eos[t+1][e];
			acc = math::lse(acc, lp+A_marg[s], first);
			first = false;
		}
		if (bnum >= L) {
			int s_max = bnum-L;
			double Bt = cum[t]+eos[t+1][_n-1];
			acc = math::lse(acc, Bt+Rarr[s_max], first);
			first = false;
		}
		A_marg[t+1] = acc;
	}
	b.emplace_back(tail);
	int t = len-1;
	while (t >= 0) {
		int bnum = t+1;
		int jmax = min(bnum, L-1);
		double bestv = -INFINITY;
		int bestj = 1;
		for (int j = 1; j <= jmax; ++j) {
			int s = t-j+1;
			int bb = min(j-1, _n-2);
			int e = min(j, _n-1);
			double lp = cum[t]-cum[s+bb]+bos[s][bb]+eos[t+1][e];
			double v = lp+A_marg[s];
			if (v > bestv) {
				bestv = v;
				bestj = j;
			}
		}
		if (bnum >= L) {
			int s_max = bnum-L;
			double Bt = cum[t]+eos[t+1][_n-1];
			double longv = Bt+Marr[s_max];
			if (longv > bestv) {
				bestv = longv;
				bestj = t-argM[s_max]+1;
			}
		}
		t -= bestj;
		if (t >= 0)
			b.emplace_back(head+t+1);
	}
	b.emplace_back(head);
	reverse(b.begin(), b.end());
}

void usbd_l::_cumurative(io& d, vector<double>& cum) {
	int head = d.head[0];
	int tail = d.head[d.head.size()-1];
	double c = 0;
	word w(*d.raw, head, tail-head);
	int len = tail-head+1;
	double ln_gen_prior = log(1.-_general_prior);
	double ln_cr_prior = log(1.-_cr_prior);
	double ln_pnc_prior = log(1.-_pnc_prior);
	int h = head;
	int p = 0;
	for (auto i = head; i < tail; ++i) {
		while(i > h)
			h = d.head[++p];
		bool match = false;
		if (h == i)
			match = true;
		bool is_punct = false;
		if (i > 0 && find(_punc.begin(), _punc.end(), (*d.raw)[i-1]) != _punc.end()) {
			is_punct = true;
		}
		c += _lm->lp(w, i-head);
		if (match) {
			c += ln_cr_prior;
		} else if (is_punct) {
			c += ln_pnc_prior;
		} else {
			c += ln_gen_prior;
		}
		cum.emplace_back(c);
	}
}

void usbd_l::_bos(io& d, vector<vector<double> >& bos) {
	int head = d.head[0];
	int tail = d.head[d.head.size()-1];
	double ln_gen_prior = log(1.-_general_prior);
	double ln_cr_prior = log(1.-_cr_prior);
	double ln_pnc_prior = log(1.-_pnc_prior);
	for (int i = head; i < tail; ++i) {
		bos.emplace_back(vector<double>());
		word w(*d.raw, i, _n);
		double c = 0;
		int h = head;
		int p = 0;
		for (int n = 0; n < _n-1; ++n) {
			if (i+n > tail)
				break;
			while (i+n > h)
				h = d.head[++p];
			bool match = false;
			if (n > 0 && h == i+n)
				match = true;
			bool is_punct = false;
			if (n > 0 && find(_punc.begin(), _punc.end(), (*d.raw)[i+n-1]) != _punc.end()) {
				is_punct = true;
			}
			double lp = _lm->lp(w, n);
			c += lp;
			if (match) {
				c += ln_cr_prior;
			} else if (is_punct) {
				c += ln_pnc_prior;
			} else {
				c += ln_gen_prior;
			}
			bos[i-head].emplace_back(c);
		}
	}
}

void usbd_l::_eos(io& d, vector<vector<double> >& eos) {
	int head = d.head[0];
	int tail = d.head[d.head.size()-1];
	double ln_gen_prior = log(_general_prior);
	double ln_cr_prior = log(_cr_prior);
	double ln_pnc_prior = log(_pnc_prior);
	int h = head;
	int p = 0;
	for (int i = head; i < tail+1; ++i) {
		eos.emplace_back(vector<double>());
		while (i > h)
			h = d.head[++p];
		bool match = false;
		if (h == i)
			match = true;
		bool is_punct = false;
		if (i > 0 && find(_punc.begin(), _punc.end(), (*d.raw)[i-1]) != _punc.end())
			is_punct = true;
		for (int n = 0; n < _n; ++n) {
			int e = max(0, i-n);
			word w(*d.raw, e, n);
			double lp = _lm->lp(w, n);
			if (match) {
				lp += ln_cr_prior;
			} else if (is_punct) {
				lp += ln_pnc_prior;
			} else {
				lp += ln_gen_prior;
			}
			eos[i-head].emplace_back(lp);
		}
	}
}

void usbd_l::eval(cio& target, cio& correct, vector<double>& c) {
	if (target.chunk->size() != correct.chunk->size())
		return;
	if (!c.empty())
		c.clear();
	int letters = 0;
	int correct_seg = 0;
	int target_seg = 0;
	int tp = 0;
	int fp = 0;
	int fn = 0;
	for (auto i = 0; i < (int)target.chunk->size(); ++i) {
		correct_seg += (*correct.chunk)[i].head.size();
		target_seg += (*target.chunk)[i].head.size();
		letters += (*target.chunk)[i].raw->size();
		int j = 0;
		int k = 0;
		while (1) {
			if ((*correct.chunk)[i].head[j] == (*target.chunk)[i].head[k]) {
				++tp, ++j, ++k;
			} else if ((*correct.chunk)[i].head[j] < (*target.chunk)[i].head[k]) {
				++j; // correct boundary missing in target -> false negative
				++fn;
			} else {
				++k; // spurious boundary in target -> false positive
				++fp;
			}
			if (j >= (int)(*correct.chunk)[i].head.size() && k < (int)(*target.chunk)[i].head.size()) {
				int last = (*correct.chunk)[i].head[(*correct.chunk)[i].head.size()-1];
				for (; k < (int)(*target.chunk)[i].head.size(); ++k) {
					if ((*target.chunk)[i].head[k] == last)
						++tp;
					else
						++fp;
				}
			} else if (j < (int)(*correct.chunk)[i].head.size() && k >= (int)(*target.chunk)[i].head.size()) {
				int last = (*target.chunk)[i].head[(*target.chunk)[i].head.size()-1];
				for (; j < (int)(*correct.chunk)[i].head.size(); ++j) {
					if ((*correct.chunk)[i].head[j] == last)
						++tp;
					else
						++fn;
				}
			}
			if (j >= (int)(*correct.chunk)[i].head.size() && k >= (int)(*target.chunk)[i].head.size())
				break;
		}
	}
	int tn = letters-correct_seg;
	double prec = (double)tp/((double)tp+fp);
	double rec = (double)tp/((double)tp+fn);
	double f1 = prec*rec*2./(prec+rec);
	double acc = (double)(tp+tn)/(double)(tp+fp+tn+fn);
	c.emplace_back(prec);
	c.emplace_back(rec);
	c.emplace_back(f1);
	c.emplace_back(acc);
}

void usbd_l::save(const char *file) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "wb")) == NULL)
		throw "failed to open file in usbd_l::save";
	try {
		if (fwrite(&_n, sizeof(int), 1, fp) != 1)
			throw "failed to write _n in usbd_l::save";
		if (fwrite(&_A, sizeof(double), 1, fp) != 1)
			throw "failed to write _A in usbd_l::save";
		if (fwrite(&_B, sizeof(double), 1, fp) != 1)
			throw "failed to write _B in usbd_l::save";
		if (fwrite(&_C, sizeof(double), 1, fp) != 1)
			throw "failed to write _C in usbd_l::save";
		if (fwrite(&_D, sizeof(double), 1, fp) != 1)
			throw "failed to write _D in usbd_l::save";
		if (fwrite(&_E, sizeof(double), 1, fp) != 1)
			throw "failed to write _E in usbd_l::save";
		if (fwrite(&_F, sizeof(double), 1, fp) != 1)
			throw "failed to write _F in usbd_l::save";
		if (fwrite(&_general_prior, sizeof(double), 1, fp) != 1)
			throw "failed to write _general_prior in usbd_l::save";
		if (fwrite(&_cr_prior, sizeof(double), 1, fp) != 1)
			throw "failed to write _cr_prior in usbd_l::save";
		if (fwrite(&_pnc_prior, sizeof(double), 1, fp) != 1)
			throw "failed to write _pnc_prior in usbd_l::save";
		int size = _punc.size();
		if (fwrite(&size, sizeof(int), 1, fp) != 1)
			throw "failed to write punc_size in usbd_l::save";
		if (fwrite(&_punc[0], sizeof(unsigned int), size, fp) != size)
			throw "failed to write _punc in usbd_l::save";
		string lm(file);
		lm += ".lm";
		_lm->save(lm.c_str());
	} catch (const char *ex) {
		throw ex;
	}
	fclose(fp);
}

void usbd_l::load(const char *file, bool infer_only) {
	FILE *fp = NULL;
	if ((fp = fopen(file, "rb")) == NULL)
		throw "failed to open file in usbd_l::load";
	try {
		if (fread(&_n, sizeof(int), 1, fp) != 1)
			throw "failed to load _n in usbd_l::load";
		if (fread(&_A, sizeof(double), 1, fp) != 1)
			throw "failed to load _A in usbd_l::load";
		if (fread(&_B, sizeof(double), 1, fp) != 1)
			throw "failed to load _B in usbd_l::load";
		if (fread(&_C, sizeof(double), 1, fp) != 1)
			throw "failed to load _C in usbd_l::load";
		if (fread(&_D, sizeof(double), 1, fp) != 1)
			throw "failed to load _D in usbd_l::load";
		if (fread(&_E, sizeof(double), 1, fp) != 1)
			throw "failed to load _E in usbd_l::load";
		if (fread(&_F, sizeof(double), 1, fp) != 1)
			throw "failed to load _F in usbd_l::load";
		if (fread(&_general_prior, sizeof(double), 1, fp) != 1)
			throw "failed to load _general_prior in usbd_l::load";
		if (fread(&_cr_prior, sizeof(double), 1, fp) != 1)
			throw "failed to load _cr_prior in usbd_l::load";
		if (fread(&_pnc_prior, sizeof(double), 1, fp) != 1)
			throw "failed to load _pnc_prior in usbd_l::load";
		int size = 0;
		if (fread(&size, sizeof(int), 1, fp) != 1)
			throw "failed to load punc_size in usbd_l::load";
		_punc.resize(size);
		if (fread(&_punc[0], sizeof(unsigned int), size, fp) != size)
			throw "failed to load _punc in usbd_l::load";
		string lm(file);
		lm += ".lm";
		_lm->load(lm.c_str(), infer_only);
	} catch (const char *ex) {
		throw ex;
	}
	fclose(fp);
}

