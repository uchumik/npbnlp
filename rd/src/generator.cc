#include"seed.h"
#include"generator.h"
#ifdef _OPENMP
#include<omp.h>
#endif

using namespace std;
using namespace npbnlp;

mutex generator::_mutex;
shared_ptr<generator> generator::_gn;

shared_ptr<generator> generator::create() {
	lock_guard<mutex> lock(_mutex);
	if (_gn == nullptr) {
		_gn = shared_ptr<generator>(new generator);
	}
	return _gn;
}

void generator::reseed() {
	lock_guard<mutex> lock(_mutex);
	if (_gn == nullptr)
		_gn = shared_ptr<generator>(new generator);
	else {
		_gn->_base = (*seed::create())();
		_gn->_version.fetch_add(1, memory_order_release);
	}
}


generator::generator(): _base(0), _version(0) {
	_base = (*seed::create())();
	_version.fetch_add(1, memory_order_release);
}

generator::~generator() {
}

generator::gen_t& generator::operator()() {
	static thread_local gen_t engine;
	static thread_local uint64_t initialized_version = 0;
	uint64_t version = _version.load(memory_order_acquire);
	if (initialized_version != version) {
		lock_guard<mutex> lock(_mutex);
		version = _version.load(memory_order_acquire);
		unsigned int base = _base;
		int tid = 0;
#ifdef _OPENMP
		tid = omp_get_thread_num();
#endif
		if (tid == 0)
			engine.seed(base);
		else {
			seed_seq seq{base, static_cast<unsigned int>(tid)};
			engine.seed(seq);
		}
		initialized_version = version;
	}
	return engine;
}
