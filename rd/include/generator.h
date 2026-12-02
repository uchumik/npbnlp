#ifndef NPBNLP_GENERATOR_H
#define NPBNLP_GENERATOR_H

#include"seed.h"
#include<atomic>
#include<cstdint>
#include<random>
#include<mutex>
namespace npbnlp {
	class generator {
		public:
			using gen_t = std::mt19937;
			static std::shared_ptr<generator> create();
			static void reseed();
			generator(const generator&) = delete;
			generator(generator&&) = delete;
			generator& operator=(const generator&) = delete;
			generator& operator=(generator&&) = delete;
			gen_t& operator()();
			virtual ~generator();
		private:
			static std::mutex _mutex;
			generator();
			static std::shared_ptr<generator> _gn;
			unsigned int _base;
			std::atomic<std::uint64_t> _version;
	};
}

#endif
