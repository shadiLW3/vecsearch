cmake_minimum_required(VERSION 3.20)

project(vecsearch
  VERSION 0.1.0
  DESCRIPTION "Approximate nearest neighbor search in modern C++"
  LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VECSEARCH_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(VECSEARCH_BUILD_TOOLS "Build the command line tools" ${PROJECT_IS_TOP_LEVEL})
option(VECSEARCH_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(VECSEARCH_NATIVE "Tune code generation for the build machine" OFF)
option(VECSEARCH_WERROR "Treat compiler warnings as errors" OFF)
option(VECSEARCH_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(VECSEARCH_TSAN "Build with ThreadSanitizer" OFF)

find_package(Threads REQUIRED)

if(VECSEARCH_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

if(VECSEARCH_TSAN)
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

if(VECSEARCH_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native VECSEARCH_HAS_MARCH_NATIVE)
  check_cxx_compiler_flag(-mcpu=native VECSEARCH_HAS_MCPU_NATIVE)
  if(VECSEARCH_HAS_MARCH_NATIVE)
    add_compile_options(-march=native)
  elseif(VECSEARCH_HAS_MCPU_NATIVE)
    add_compile_options(-mcpu=native)
  endif()
endif()

add_library(vecsearch
  src/eval.cpp
  src/flat_index.cpp
  src/hnsw.cpp
  src/io.cpp
  src/kernels.cpp
  src/quantizer.cpp
  src/storage.cpp
  src/types.cpp)
add_library(vecsearch::vecsearch ALIAS vecsearch)

target_compile_features(vecsearch PUBLIC cxx_std_20)
set_target_properties(vecsearch PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(vecsearch PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(vecsearch PUBLIC Threads::Threads)

if(MSVC)
  set(VECSEARCH_WARNINGS /W4)
  if(VECSEARCH_WERROR)
    list(APPEND VECSEARCH_WARNINGS /WX)
  endif()
else()
  set(VECSEARCH_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
  if(VECSEARCH_WERROR)
    list(APPEND VECSEARCH_WARNINGS -Werror)
  endif()
endif()
target_compile_options(vecsearch PRIVATE ${VECSEARCH_WARNINGS})

if(VECSEARCH_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(VECSEARCH_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(VECSEARCH_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS vecsearch EXPORT vecsearchTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vecsearchTargets
  NAMESPACE vecsearch::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecsearch)

configure_package_config_file(cmake/vecsearchConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/vecsearchConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecsearch)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/vecsearchConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/vecsearchConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/vecsearchConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecsearch)
