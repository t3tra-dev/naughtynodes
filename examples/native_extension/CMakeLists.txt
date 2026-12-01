cmake_minimum_required(VERSION 3.26.1)
project(nn_native_demo LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
# No core headers, private symbols, shared C++ types or naughtynodes build tree.
nanobind_add_module(_dense NB_STATIC native/module.cpp)
target_compile_features(_dense PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(_dense PRIVATE /W4)
else()
    target_compile_options(_dense PRIVATE -Wall -Wextra -Wpedantic)
endif()
set(stub_directory "${PROJECT_BINARY_DIR}/stubs/nn_native_demo")
file(MAKE_DIRECTORY "${stub_directory}")
# A package marker lets Pyright resolve this generated tree through extraPaths.
file(WRITE "${stub_directory}/__init__.pyi" "")
nanobind_add_stub(nn_dense_stub MODULE _dense OUTPUT "${stub_directory}/_dense.pyi"
    PYTHON_PATH "$<TARGET_FILE_DIR:_dense>" DEPENDS _dense)
install(TARGETS _dense LIBRARY DESTINATION nn_native_demo RUNTIME DESTINATION nn_native_demo)
install(FILES "${stub_directory}/_dense.pyi" DESTINATION nn_native_demo)
