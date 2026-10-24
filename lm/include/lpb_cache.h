#ifndef NPBNLP_LPB_CACHE_H
#define NPBNLP_LPB_CACHE_H

#include<atomic>
#include<cstddef>
#include<vector>
namespace npbnlp {
	struct lpb_key {
		const void *_lm;
		unsigned char _kind;
		std::vector<int> _value;
		bool operator==(const lpb_key& k) const {
			return _lm == k._lm && _kind == k._kind && _value == k._value;
		}
	};
	struct lpb_key_hash {
		size_t operator()(const lpb_key& k) const {
			size_t h = reinterpret_cast<size_t>(k._lm) ^ k._kind;
			for (int v : k._value) h = h * 1000003u ^ static_cast<unsigned int>(v);
			return h;
		}
	};
	bool lpb_cache_enabled();
	bool lpb_cache_check();
	bool lpb_cache_find(const lpb_key&, double&);
	void lpb_cache_store(const lpb_key&, double);
	void lpb_cache_verify(double, double, const lpb_key&);
}
#endif
