add_executable(test_fbga test_fb2d.cc)
target_link_libraries(test_fbga PRIVATE fbga::fbga Catch2::Catch2WithMain project_warnings)

if(FBGA_ENABLE_AUTODIFF)
  target_sources(test_fbga PRIVATE test_fb2d_autodiff.cc)
  target_link_libraries(test_fbga PRIVATE autodiff::autodiff)
endif()

include(Catch)
catch_discover_tests(test_fbga)
