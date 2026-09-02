#include"seed.h"
#include"generator.h"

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
		shared_ptr<seed> s = seed::create();
#ifdef _OPENMP
		int t = omp_get_num_procs();
		_gn->_g = shared_ptr<sp>(new sp(t));
		for (int i = 0; i < t; ++i)
			(*_gn->_g)[i] = mt19937((*s)());
#else
		_gn->_g = shared_ptr<sp>(new mt19937((*s)()));
#endif
	}
}


generator::generator() {
	shared_ptr<seed> s = seed::create();
#ifdef _OPENMP
	// one engine per processor, not per omp_get_max_threads(): the array is
	// sized once and indexed by omp_get_thread_num() afterwards, so a later
	// omp_set_num_threads() above the value seen here would run off the end
	int t = omp_get_num_procs();
	_g = shared_ptr<gen_t>(new sp(t));
	for (int i = 0; i < t; ++i)
		(*_g)[i] = mt19937((*s)()); 
#else
	_g = shared_ptr<sp>(new mt19937((*s)()));
#endif
}

generator::~generator() {
}

generator::gen_t& generator::operator()() {
#ifdef _OPENMP
	return (*_g)[omp_get_thread_num()];
#else
	return (*_g);
#endif
}
