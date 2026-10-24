#ifndef NPBNLP_PC_CACHE_H
#define NPBNLP_PC_CACHE_H

#include<vector>
#include<unordered_map>
#include<memory>
#include<shared_mutex>

namespace npbnlp {
	class context;
	class lm;
	struct pc_stats {
		unsigned long draws = 0;
		unsigned long hits = 0;
	};
	class pc_cache {
		struct entry {
			std::vector<double> p;
			double c;
		};
		context *_root;
		std::vector<int> _k;
		std::unordered_map<const context *, std::shared_ptr<const entry> > _entries;
		mutable std::shared_mutex _mutex;
		size_t _bytes;
		size_t _limit;
		std::shared_ptr<const entry> make_entry(const context *, lm *) const;
		std::shared_ptr<const entry> get(const context *, lm *, bool&, pc_stats&);
		bool verify(const context *, lm *, const entry *) const;
		int draw(const entry *) const;
		void make_keys();
	public:
		explicit pc_cache(context *root);
		int sample(context *h, lm *m, pc_stats& stats);
		size_t entries() const;
		size_t bytes() const;
	};
	bool pc_cache_enabled();
	bool pc_cache_check();
	bool pc_cache_stats_enabled();
}

#endif
