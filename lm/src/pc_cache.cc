#include"pc_cache.h"
#include"context.h"
#include"lm.h"
#include"math.h"
#include"rd.h"
#include<cstdlib>
#include<cstring>
#include<limits>
#include<mutex>

using namespace std;
namespace npbnlp {
	static bool env_flag(const char *name, bool def) {
		const char *v = getenv(name);
		return v ? strcmp(v, "0") != 0 : def;
	}
	static size_t cache_limit() {
		static const size_t limit = [] {
			const char *v = getenv("NPBNLP_PC_CACHE_MB");
			if (!v)
				return size_t(1024) * 1024 * 1024;
			char *end = nullptr;
			unsigned long long mb = strtoull(v, &end, 10);
			if (end == v)
				return size_t(1024) * 1024 * 1024;
			if (mb > numeric_limits<size_t>::max() / (1024 * 1024))
				return numeric_limits<size_t>::max();
			return static_cast<size_t>(mb) * 1024 * 1024;
		}();
		return limit;
	}
	bool pc_cache_enabled() {
		static const bool enabled = env_flag("NPBNLP_PC_CACHE", true);
		return enabled;
	}
	bool pc_cache_check() {
		static const bool enabled = env_flag("NPBNLP_PC_CACHE_CHECK", false);
		return enabled;
	}
	bool pc_cache_stats_enabled() {
		static const bool enabled = env_flag("NPBNLP_PC_CACHE_STATS", false);
		return enabled;
	}
	pc_cache::pc_cache(context *root):_root(root),_bytes(0),_limit(cache_limit()) {
		make_keys();
	}
	void pc_cache::make_keys() {
		_k = _root->restaurant_keys();
	}
	shared_ptr<const pc_cache::entry> pc_cache::make_entry(const context *h, lm *m) const {
		vector<double> t;
		for (int k : _k)
			t.push_back(m->lp(k, h));
		if (t.size() == 1)
			return make_shared<entry>(entry{{1.}, 1.});
		double z = 0;
		for (int i = 0; i < (int)t.size(); ++i)
			z = math::lse(z, t[i], (i == 0));
		shared_ptr<entry> e = make_shared<entry>();
		e->p.resize(t.size(), 0);
		e->c = 0;
		// This uses the same expression and order as rd::ln_draw.
		for (int i = 0; i < (int)t.size(); ++i) {
			e->p[i] = exp(t[i]-z);
			e->c += e->p[i];
		}
		return e;
	}
	shared_ptr<const pc_cache::entry> pc_cache::get(const context *h, lm *m, bool& hit, pc_stats& stats) {
		{
			shared_lock<shared_mutex> lock(_mutex);
			auto it = _entries.find(h);
			if (it != _entries.end()) {
				hit = true;
				++stats.hits;
				return it->second;
			}
		}
		hit = false;
		shared_ptr<const entry> made = make_entry(h, m);
		unique_lock<shared_mutex> lock(_mutex);
		auto it = _entries.find(h);
		if (it != _entries.end()) {
			hit = true;
			++stats.hits;
			return it->second;
		}
		size_t size = sizeof(entry) + made->p.capacity() * sizeof(double);
		if (size <= _limit - min(_bytes, _limit)) {
			_entries.emplace(h, made);
			_bytes += size;
		}
		return made;
	}
	bool pc_cache::verify(const context *h, lm *m, const entry *e) const {
		if (!pc_cache_check())
			return true;
		shared_ptr<const entry> actual = make_entry(h, m);
		if (actual->p.size() != e->p.size() ||
			memcmp(actual->p.data(), e->p.data(), e->p.size() * sizeof(double)) != 0 ||
			memcmp(&actual->c, &e->c, sizeof(double)) != 0)
			throw "pc cache mismatch";
		return true;
	}
	int pc_cache::draw(const entry *e) const {
		if (e->p.size() == 1)
			return 0;
		vector<double> p(e->p);
		return rd::draw(e->c, p);
	}
	int pc_cache::sample(context *h, lm *m, pc_stats& stats) {
		++stats.draws;
		bool hit = false;
		shared_ptr<const entry> e = get(h, m, hit, stats);
		if (hit)
			verify(h, m, e.get());
		return _k[draw(e.get())];
	}
	size_t pc_cache::entries() const {
		shared_lock<shared_mutex> lock(_mutex);
		return _entries.size();
	}
	size_t pc_cache::bytes() const {
		shared_lock<shared_mutex> lock(_mutex);
		return _bytes;
	}
}
