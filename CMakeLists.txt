cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

project(dxbc2hlsl VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(dxbc2hlsl_core OBJECT
    src/dxbc2hlsl.cpp
    src/dxbc/container.cpp
    src/dxbc/rdef.cpp
    src/dxbc/ifce.cpp
    src/dxbc/spdb.cpp
    src/dxbc/decoder.cpp
    src/analysis/resources.cpp
    src/analysis/rdef_layout.cpp
    src/analysis/atomics.cpp
    src/analysis/signatures.cpp
    src/analysis/cfg.cpp
    src/analysis/types.cpp
    src/analysis/types_dataflow.cpp
    src/analysis/types_fuse.cpp
    src/analysis/collapse.cpp
    src/analysis/collapse_patterns.cpp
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
set_target_properties(dxbc2hlsl_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(dxbc2hlsl_core
    PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(dxbc2hlsl_core PUBLIC cxx_std_20)
target_compile_definitions(dxbc2hlsl_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(dxbc2hlsl_core PRIVATE /W4 /permissive- /Zc:__cplusplus /Z7)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(dxbc2hlsl_core PRIVATE /MP)
    endif()
else()
    target_compile_options(dxbc2hlsl_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
    target_precompile_headers(dxbc2hlsl_core PRIVATE
        <algorithm>
        <array>
        <cstdint>
        <span>
        <string>
        <string_view>
        <unordered_map>
        <vector>
    )
endif()

add_library(dxbc2hlsl_lib STATIC
    $<TARGET_OBJECTS:dxbc2hlsl_core>
    src/dxbc2hlsl_c.cpp
)
add_library(dxbc2hlsl::lib ALIAS dxbc2hlsl_lib)
set_target_properties(dxbc2hlsl_lib PROPERTIES EXPORT_NAME lib)
target_include_directories(dxbc2hlsl_lib
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/src>
)
target_compile_features(dxbc2hlsl_lib PUBLIC cxx_std_20)
target_compile_definitions(dxbc2hlsl_lib PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(dxbc2hlsl_lib PRIVATE /W4 /permissive- /Zc:__cplusplus /Z7)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(dxbc2hlsl_lib PRIVATE /MP)
    endif()
else()
    target_compile_options(dxbc2hlsl_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(dxbc2hlsl_shared SHARED
    $<TARGET_OBJECTS:dxbc2hlsl_core>
    src/dxbc2hlsl_c.cpp
)
add_library(dxbc2hlsl::shared ALIAS dxbc2hlsl_shared)
set_target_properties(dxbc2hlsl_shared PROPERTIES
    EXPORT_NAME shared
    OUTPUT_NAME "dxbc2hlsl"
    PDB_NAME "dxbc2hlsl_dll"
)
target_include_directories(dxbc2hlsl_shared
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/src>
)
target_compile_features(dxbc2hlsl_shared PUBLIC cxx_std_20)
target_compile_definitions(dxbc2hlsl_shared
    INTERFACE $<$<PLATFORM_ID:Windows>:DXBC2HLSL_USE_DLL>
    PRIVATE DXBC2HLSL_BUILD_DLL NOMINMAX WIN32_LEAN_AND_MEAN
)
if(MSVC)
    target_compile_options(dxbc2hlsl_shared PRIVATE /W4 /permissive- /Zc:__cplusplus /Z7)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(dxbc2hlsl_shared PRIVATE /MP)
    endif()
    target_link_options(dxbc2hlsl_shared PRIVATE $<$<CONFIG:Release>:/DEBUG:FULL;/OPT:REF;/OPT:ICF>)
else()
    target_compile_options(dxbc2hlsl_shared PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(dxbc2hlsl
    src/cli/main.cpp
)
target_compile_features(dxbc2hlsl PRIVATE cxx_std_20)
target_compile_definitions(dxbc2hlsl PRIVATE DXBC2HLSL_VERSION="${PROJECT_VERSION}" NOMINMAX WIN32_LEAN_AND_MEAN)
if(WIN32)
    target_link_libraries(dxbc2hlsl PRIVATE dxbc2hlsl_lib d3dcompiler.lib)
    set(DXBC2HLSL_RC_FILETYPE "VFT_DLL")
    set(DXBC2HLSL_RC_DESCRIPTION "dxbc2hlsl C ABI shared library")
    set(DXBC2HLSL_RC_INTERNAL_NAME "dxbc2hlsl")
    set(DXBC2HLSL_RC_ORIGINAL_FILENAME "dxbc2hlsl.dll")
    configure_file("${CMAKE_CURRENT_LIST_DIR}/cmake/version.rc.in" "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlsl_dll.rc" @ONLY)
    target_sources(dxbc2hlsl_shared PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlsl_dll.rc")

    set(DXBC2HLSL_RC_FILETYPE "VFT_APP")
    set(DXBC2HLSL_RC_DESCRIPTION "dxbc2hlsl DXBC to HLSL decompiler")
    set(DXBC2HLSL_RC_INTERNAL_NAME "dxbc2hlsl")
    set(DXBC2HLSL_RC_ORIGINAL_FILENAME "dxbc2hlsl.exe")
    configure_file("${CMAKE_CURRENT_LIST_DIR}/cmake/version.rc.in" "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlsl_exe.rc" @ONLY)
    target_sources(dxbc2hlsl PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlsl_exe.rc")
else()
    find_package(Threads REQUIRED)
    target_link_libraries(dxbc2hlsl PRIVATE dxbc2hlsl_lib Threads::Threads)
endif()
if(MSVC)
    target_compile_options(dxbc2hlsl PRIVATE /W4 /permissive- /Zc:__cplusplus /Z7)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(dxbc2hlsl PRIVATE /MP)
    endif()
    target_link_options(dxbc2hlsl PRIVATE $<$<CONFIG:Release>:/DEBUG:FULL;/OPT:REF;/OPT:ICF>)
else()
    target_compile_options(dxbc2hlsl PRIVATE -Wall -Wextra -Wpedantic)
endif()

install(TARGETS dxbc2hlsl_lib dxbc2hlsl_shared dxbc2hlsl
    EXPORT dxbc2hlslTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/dxbc2hlsl DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(EXPORT dxbc2hlslTargets
    FILE dxbc2hlslTargets.cmake
    NAMESPACE dxbc2hlsl::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dxbc2hlsl
)
configure_package_config_file(
    "${CMAKE_CURRENT_LIST_DIR}/cmake/dxbc2hlslConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlslConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dxbc2hlsl
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlslConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlslConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/dxbc2hlslConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dxbc2hlsl
)

enable_testing()

add_executable(unit_tests
    tests/unit/unit_tests.cpp
    tests/unit/test_decoder.cpp
    tests/unit/test_types.cpp
    tests/unit/test_readable.cpp
    tests/unit/test_collapse.cpp
    tests/unit/test_fuzz.cpp
)
target_link_libraries(unit_tests PRIVATE dxbc2hlsl_lib)
target_include_directories(unit_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src" "${CMAKE_CURRENT_LIST_DIR}/tests/unit")
target_compile_features(unit_tests PRIVATE cxx_std_20)
target_compile_definitions(unit_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(unit_tests PRIVATE /W4 /permissive- /Zc:__cplusplus)
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(unit_tests PRIVATE /MP)
    endif()
else()
    target_compile_options(unit_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME unit_tests COMMAND unit_tests WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")

if(WIN32)
    add_executable(warp_verify
        tests/warp/warp_meta.cpp
        tests/warp/warp_d3d.cpp
        tests/warp/warp_run.cpp
        tests/warp/warp_main.cpp
    )
    target_include_directories(warp_verify PRIVATE "${CMAKE_CURRENT_LIST_DIR}/tests/warp")
    target_link_libraries(warp_verify PRIVATE d3d12.lib d3d11.lib dxgi.lib d3dcompiler.lib)
    set_target_properties(warp_verify PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    if(MSVC AND CMAKE_GENERATOR MATCHES "Visual Studio")
        target_compile_options(warp_verify PRIVATE /MP)
    endif()
endif()
