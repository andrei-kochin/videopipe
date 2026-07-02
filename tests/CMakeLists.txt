cmake_minimum_required(VERSION 3.14)

find_package(GTest REQUIRED)

file(GLOB TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_executable(tests ${TEST_SOURCES})

target_link_libraries(tests PRIVATE GTest::gtest)

target_include_directories(tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)

enable_testing()
add_test(NAME tests COMMAND tests)
