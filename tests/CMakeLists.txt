find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(vecsearch_tests
  test_distance.cpp
  test_flat.cpp
  test_hnsw.cpp
  test_io.cpp
  test_parallel.cpp
  test_quantizer.cpp)
target_link_libraries(vecsearch_tests PRIVATE vecsearch::vecsearch GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(vecsearch_tests DISCOVERY_TIMEOUT 120)
