cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

project(dxbc2hlsl LANGUAGES CXX)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(dxbc2hlsl_lib STATIC
    src/dxbc2hlsl.cpp
    src/dxbc2hlsl_c.cpp
    src/dxbc/container.cpp
    src/dxbc/rdef.cpp
    src/dxbc/ifce.cpp
    src/dxbc/spdb.cpp
    src/dxbc/decoder.cpp
    src/analysis/resources.cpp
    src/analysis/atomics.cpp
    src/analysis/signatures.cpp
    src/analysis/cfg.cpp
    src/analysis/types.cpp
    src/analysis/types_dataflow.cpp
    src/analysis/types_fuse.cpp
    src/analysis/collapse.cpp
    src/emit/format.cpp
    src/emit/writer.cpp
    src/emit/writer_write.cpp
    src/emit/decls.cpp
    src/emit/ops_alu.cpp
    src/emit/ops_alu_int.cpp
    src/emit/ops_collapse.cpp
    src/emit/ops_double.cpp
    src/emit/ops_flow.cpp
    src/emit/ops_tex.cpp
    src/emit/ops_mem.cpp
    src/emit/stages_gs_tess.cpp
    src/emit/ifce_emit.cpp
    src/emit/emitter.cpp
)
target_include_directories(dxbc2hlsl_lib
    PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(dxbc2hlsl_lib PUBLIC cxx_std_20)
target_compile_definitions(dxbc2hlsl_lib PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(dxbc2hlsl_lib PRIVATE /W4 /permissive- /Zc:__cplusplus /Zi)
else()
    target_compile_options(dxbc2hlsl_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(dxbc2hlsl
    src/cli/main.cpp
)
target_link_libraries(dxbc2hlsl PRIVATE dxbc2hlsl_lib d3dcompiler.lib)
target_compile_features(dxbc2hlsl PRIVATE cxx_std_20)
target_compile_definitions(dxbc2hlsl PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(dxbc2hlsl PRIVATE /W4 /permissive- /Zc:__cplusplus /Zi)
    target_link_options(dxbc2hlsl PRIVATE $<$<CONFIG:Release>:/DEBUG:FULL;/OPT:REF;/OPT:ICF>)
endif()

add_library(dxbc2hlsl_shared SHARED
    src/dxbc2hlsl_c.cpp
)
set_target_properties(dxbc2hlsl_shared PROPERTIES OUTPUT_NAME "dxbc2hlsl")
target_link_libraries(dxbc2hlsl_shared PRIVATE dxbc2hlsl_lib)
target_include_directories(dxbc2hlsl_shared PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(dxbc2hlsl_shared PUBLIC cxx_std_20)
target_compile_definitions(dxbc2hlsl_shared PRIVATE DXBC2HLSL_BUILD_DLL NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(dxbc2hlsl_shared PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

enable_testing()

add_executable(unit_tests
    tests/unit_tests.cpp
)
target_link_libraries(unit_tests PRIVATE dxbc2hlsl_lib)
target_include_directories(unit_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
target_compile_features(unit_tests PRIVATE cxx_std_20)
target_compile_definitions(unit_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(unit_tests PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()
add_test(NAME unit_tests COMMAND unit_tests)

add_executable(warp_verify
    tests/warp_verify.cpp
)
target_link_libraries(warp_verify PRIVATE d3d12.lib d3d11.lib dxgi.lib d3dcompiler.lib)
set_target_properties(warp_verify PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
