add_subdirectory(src)

add_executable(wo127_payload_test src/wo127_payload_test.cc)
set_property(TARGET wo127_payload_test PROPERTY CXX_STANDARD 17)
target_include_directories(wo127_payload_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME wo127_payload_test COMMAND wo127_payload_test)
enable_testing()
