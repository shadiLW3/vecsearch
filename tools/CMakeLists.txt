add_executable(vecsearch_gen gen.cpp)
target_link_libraries(vecsearch_gen PRIVATE vecsearch::vecsearch)
target_compile_options(vecsearch_gen PRIVATE ${VECSEARCH_WARNINGS})

add_executable(vecsearch_bench bench.cpp)
target_link_libraries(vecsearch_bench PRIVATE vecsearch::vecsearch)
target_compile_options(vecsearch_bench PRIVATE ${VECSEARCH_WARNINGS})

add_executable(vecsearch_kernels kernels.cpp)
target_link_libraries(vecsearch_kernels PRIVATE vecsearch::vecsearch)
target_compile_options(vecsearch_kernels PRIVATE ${VECSEARCH_WARNINGS})

install(TARGETS vecsearch_gen vecsearch_bench vecsearch_kernels RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
