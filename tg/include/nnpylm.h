#ifndef NPBNLP_NNPYLM_H
#define NPBNLP_NNPYLM_H

#include"nio.h"
#include"hpyp.h"
#include"vpyp.h"
#include"clattice.h"
#include"vtable.h"
#include<mutex>
#include<functional>
namespace npbnlp {
	class nnpylm {
		public:
			nnpylm();
			nnpylm(int n, int m, int l);
			virtual ~nnpylm();
			virtual nsentence sample(nio& f, int i);
			virtual nsentence parse(nio& f, int i);
			virtual void add(nsentence& s);
			virtual void remove(nsentence& s);
			virtual void estimate(int iter);
			virtual void set_duration_prior(double mu, double kappa, double r);
			virtual void set_max_chunk(int n);
			virtual void set_h(double h);
			virtual void set_h(double chunk_h, double word_h);
			virtual void set_clength_prior(int lo, int hi, double cdf);
			virtual void poisson_correction(int n = 100);
			/* virtual void set(int v); */
			virtual int n();
			virtual int m();
			virtual int l();
			virtual void save(const char *file);
			virtual void load(const char *file);
		protected:
			int _n;
			double _dur_mu;
			double _dur_kappa;
			double _dur_r;
			double _hl;
			double _hl_word;
			int _clength_lo;
			int _clength_hi;
			double _clength_cdf;
			int _max_chunk;
			std::shared_ptr<hpyp> _chunk;
			std::shared_ptr<hpyp> _word;
			std::shared_ptr<vpyp> _letter;
			std::shared_ptr<std::vector<int> > _num;
			std::shared_ptr<std::vector<int> > _change;
			std::shared_ptr<std::vector<int> > _len;
			std::shared_ptr<std::vector<int> > _words;
			std::shared_ptr<std::vector<double> > _lprior;
			std::shared_ptr<std::vector<double> > _cprior;
			std::shared_ptr<std::vector<int> > _chsize;
			std::shared_ptr<std::vector<int> > _maxlen;
			void _forward(clattice2& l, int i, const context *c, double& ln_prior, chunk& ch, chunk& p, vt& a, vt& b, int n, bool unk);
			void _backward(clattice2& l, int i, const context *c, chunk& ch, double& lp, vt& b, int n, bool unk);
			void _ch_draw(std::vector<int>& c);
			void _type_prior(clattice2& l);
			void _update_chsize();
			std::mutex _mutex;
		private:

	};
}

#endif

