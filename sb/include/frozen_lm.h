#ifndef NPBNLP_FROZEN_LM_H
#define NPBNLP_FROZEN_LM_H
#include"dalm.h"
#include"sda.h"
#include"frozen_restaurant.h"
#include<memory>
namespace npbnlp {
	class frozen_lm : public dalm {
		public:
			frozen_lm(int n);
			double lp(word& w) override;
			double lp(sentence& s) override;
			double lp(word& w, int i) override;
			double lp(sentence& s, int i) override;
			bool add(word& w) override { throw "frozen_lm is inference-only: add() unsupported"; }
			bool add(sentence& s) override { throw "frozen_lm is inference-only: add() unsupported"; }
			bool remove(word& w) override { throw "frozen_lm is inference-only: remove() unsupported"; }
			bool remove(sentence& s) override { throw "frozen_lm is inference-only: remove() unsupported"; }
			void estimate(int iter) override { throw "frozen_lm is inference-only: estimate() unsupported"; }
			int save(const char *file) override { throw "frozen_lm is inference-only: save() unsupported"; }
			int load(const char *file, bool infer_only = false) override;
			void set_base(dalm *base) override { throw "frozen_lm does not support set_base()"; }
		protected:
			int _n;
			int _v;
			std::shared_ptr<sda<frozen_restaurant> > _nz;
			double _lp(word& w, int i, int n);
			double _lp(sentence& s, int i, int n);
	};
}
#endif
