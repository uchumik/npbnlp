include_directories(${CMAKE_SOURCE_DIR}/io/include)
include_directories(${CMAKE_SOURCE_DIR}/rd/include)
include_directories(${CMAKE_SOURCE_DIR}/lm/include)

set(CMAKE_CXX_FLAGS "-std=c++17 -O3")
add_library(rd SHARED beta.cc generator.cc seed.cc uniform.cc poisson.cc vtable.cc negative_binomial.cc)
# generator keeps one engine per thread behind #ifdef _OPENMP; without the flag
# that whole branch is dead and every thread shares a single mt19937
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
	target_link_libraries(rd PUBLIC OpenMP::OpenMP_CXX)
endif()

