#ifndef NPBNLP_CSR_LM_H
#define NPBNLP_CSR_LM_H
#include"dalm.h"
#include"csr_trie.h"
#include"csr_payload.h"
#include<vector>
#include<unordered_map>
#include<memory>
namespace npbnlp {
	class csr_lm : public dalm {
	public:
		csr_lm(int n);
		double lp(word& w) override;
		double lp(sentence& s) override;
		double lp(word& w, int i) override;
		double lp(sentence& s, int i) override;
		bool add(word& w) override { throw "csr_lm is inference-only: add() unsupported"; }
		bool add(sentence& s) override { throw "csr_lm is inference-only: add() unsupported"; }
		bool remove(word& w) override { throw "csr_lm is inference-only: remove() unsupported"; }
		bool remove(sentence& s) override { throw "csr_lm is inference-only: remove() unsupported"; }
		void estimate(int iter) override { throw "csr_lm is inference-only: estimate() unsupported"; }
		int save(const char *file) override { throw "csr_lm is inference-only: save() unsupported"; }
		int load(const char *file, bool infer_only = false) override;
		void set_base(dalm *base) override { throw "csr_lm is inference-only: set_base() unsupported"; }
	private:
		int _n, _v;
		csr_trie _trie;
		std::unordered_map<uint32_t,uint16_t> _raw_to_rank;
		std::vector<npb::csr_payload> _payload;
		std::vector<uint32_t> _level_payload_offset;
		template<class Seq> double _lp_seq(Seq& s, int i, int n);
		double _lp(word& w, int i, int n);
		double _lp(sentence& s, int i, int n);
	};
}
#endif
