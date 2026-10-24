#include"lpb_cache.h"
#include"lm.h"
#include<cstdlib>
#include<cstring>
#include<iostream>
#include<mutex>
#include<unordered_map>

using namespace std;
namespace npbnlp {
	std::atomic<unsigned long> lpb_generation(0);
	static thread_local unordered_map<lpb_key, double, lpb_key_hash> cache;
	static thread_local unsigned long seen_generation = 0;
	static atomic<unsigned long> hits(0), misses(0), checked(0);
	static bool env_flag(const char *name, bool def) {
		const char *v = getenv(name);
		if (v)
			return strcmp(v, "0") != 0;
		return def;
	}
	bool lpb_cache_enabled() {
		static const bool v = env_flag("NPBNLP_LPB_CACHE", true);
		return v;
	}
	bool lpb_cache_check() {
		static const bool v = env_flag("NPBNLP_LPB_CACHE_CHECK", false);
		return v;
	}
	static void report() {
		if (lpb_cache_check())
			cerr << "LPB_CACHE hits=" << hits.load() << " misses=" << misses.load() << " checked=" << checked.load() << "\n";
	}
	struct reporter {
		reporter() {
			atexit(report);
		}
	} reporter_instance;
	bool lpb_cache_find(const lpb_key& k, double& v) {
		unsigned long generation = lpb_generation.load();
		if (seen_generation != generation) {
			cache.clear();
			seen_generation = generation;
		}
		auto i = cache.find(k);
		if (i == cache.end()) {
			if (lpb_cache_check())
				++misses;
			return false;
		}
		v = i->second;
		if (lpb_cache_check())
			++hits;
		return true;
	}
	void lpb_cache_store(const lpb_key& k, double v) {
		cache[k] = v;
	}
	void lpb_cache_verify(double cached, double actual, const lpb_key& k) {
		if (!lpb_cache_check())
			return;
		++checked;
		if (memcmp(&cached, &actual, sizeof(double)) != 0) {
			cerr << "LPB_CACHE mismatch kind=" << (int)k._kind
				<< " size=" << k._value.size() << "\n";
			throw "lpb cache mismatch";
		}
	}
}
