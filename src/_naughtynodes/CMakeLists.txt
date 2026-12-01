# The core has no Python or nanobind dependency; bindings form a separate target.
add_library(naughtynodes_core STATIC
    lib/foundation/context.cpp
    lib/foundation/integer.cpp
    lib/machine/storage.cpp
    lib/machine/execution.cpp
    lib/machine/algorithms.cpp
    lib/machine/minimization.cpp
    lib/machine/transducer.cpp
    lib/machine/transducer_algorithms.cpp
    lib/encoded/table.cpp
    lib/encoded/transducer.cpp
    lib/encoded/scalar.cpp
    lib/encoded/registers.cpp
    lib/encoded/value_output.cpp
    lib/encoded/weighted.cpp
    lib/encoded/weighted_output.cpp
    lib/encoded/lexer.cpp
    lib/encoded/ranked.cpp
    lib/encoded/lowering/transducer.cpp
    lib/encoded/lowering/from_machine.cpp
)
add_library(naughtynodes::core ALIAS naughtynodes_core)
target_compile_features(naughtynodes_core PUBLIC cxx_std_20)
target_include_directories(naughtynodes_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
set_target_properties(naughtynodes_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

nanobind_add_module(_native NB_STATIC bindings/module.cpp)
target_link_libraries(_native PRIVATE naughtynodes::core)

foreach(target IN ITEMS naughtynodes_core _native)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()

# Pyright reads this tree for editable installs. Wheels install the same generated
# stub alongside the extension; handwritten copies are not needed.
set(stub_directory "${PROJECT_BINARY_DIR}/stubs/naughtynodes")
file(MAKE_DIRECTORY "${stub_directory}")
nanobind_add_stub(naughtynodes_native_stub
    MODULE _native
    OUTPUT "${stub_directory}/_native.pyi"
    PYTHON_PATH "$<TARGET_FILE_DIR:_native>"
    DEPENDS _native
)

install(TARGETS _native
    LIBRARY DESTINATION naughtynodes
    RUNTIME DESTINATION naughtynodes
)
install(FILES "${stub_directory}/_native.pyi" DESTINATION naughtynodes)
