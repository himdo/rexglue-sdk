# Unit Tests for ReXGlue core components

add_executable(unit_tests
    test_memory.cpp
    graphics/texture_transfer_test.cpp
    memory/heap_allocation_test.cpp
    kernel/object_table_test.cpp
    audio/frame_pipe_test.cpp
    audio/xma_transfer_test.cpp
    core/cvar_test.cpp
    core/fiber_test.cpp
    core/filesystem_test.cpp
    core/frame_recorder_test.cpp
    core/vfs_overwrite_test.cpp
    graphics/completed_queries_test.cpp
    graphics/hdr_output_test.cpp
    graphics/descriptor_table_state_test.cpp
    graphics/edram_dump_dispatch_test.cpp
    graphics/vertex_buffer_request_batch_test.cpp
    graphics/index_buffer_binding_test.cpp
    graphics/constant_register_copy_test.cpp
    graphics/vertex_buffer_residency_test.cpp
    graphics/shared_memory_upload_ranges_test.cpp
    graphics/shader_constant_overrides_test.cpp
    graphics/descriptor_set_bind_merge_test.cpp
    core/hash_test.cpp
    core/stream_test.cpp
    core/stream_read_cache_test.cpp
    core/chrono_test.cpp
    ppc/import_function_test.cpp
    ppc/stack_test.cpp
    system/guest_path_test.cpp
    system/file_position_test.cpp
    system/achievement_manager_test.cpp
    system/function_dispatcher_test.cpp
    system/xsocket_address_test.cpp
    system/wait_storage_test.cpp
    input/input_assignment_test.cpp
    codegen/codegen_writer_test.cpp
    codegen/output_partition_test.cpp
    codegen/output_stamp_test.cpp
    graphics/pipeline_records_test.cpp
)

target_sources(unit_tests PRIVATE
    audio/output_mix_test.cpp
    # Exercise the internal mixer without exporting test hooks from rexruntime.
    ${PROJECT_SOURCE_DIR}/src/audio/downmix.cpp
    graphics/vertex_fetch_validity_test.cpp
    ${PROJECT_SOURCE_DIR}/src/rexglue/ui/ui.cpp
    ${PROJECT_SOURCE_DIR}/src/rexglue/ui/progress.cpp
    # Private to rexfilesystem and not in rexruntime's export table; compiled
    # in directly (it has no SDK dependencies).
    ${PROJECT_SOURCE_DIR}/src/filesystem/devices/stream_read_cache.cpp
)

target_include_directories(unit_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(unit_tests PRIVATE
    rexcodegen
    rexruntime
    Catch2::Catch2WithMain
)

# ReXApp is shipped as source for recomp projects, rather than compiled into
# rexui. Keep its SDK-consumer compilation path covered by the test build.
add_library(rexapp_compile_test OBJECT
    ${PROJECT_SOURCE_DIR}/src/ui/rex_app.cpp
)
target_link_libraries(rexapp_compile_test PRIVATE
    rexruntime
    rexui
    rexinput
    rexaudio
)
add_dependencies(unit_tests rexapp_compile_test)

# Strip Tracy/profiling instrumentation from test targets
target_compile_options(unit_tests PRIVATE
    -UTRACY_ENABLE -UREXGLUE_ENABLE_PROFILING
    -UREXGLUE_ENABLE_PERF_COUNTERS -UREXGLUE_PROFILE_GUEST_FUNCTIONS
)

set_target_properties(unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:rexruntime>
)
if(UNIX AND NOT APPLE)
    set_target_properties(unit_tests PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH ON
    )
endif()

# Discover tests
include(Catch)
catch_discover_tests(unit_tests
    TEST_PREFIX "unit."
    PROPERTIES
        LABELS "unit"
        TIMEOUT 60
)
