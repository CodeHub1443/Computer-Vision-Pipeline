cmake_minimum_required(VERSION 3.18)
project(cv_pipeline)

set(CMAKE_CXX_STANDARD 17)

include_directories(D:/ffmpeg-8.1-full_build-shared/ffmpeg-8.1-full_build-shared/include)
link_directories(D:/ffmpeg-8.1-full_build-shared/ffmpeg-8.1-full_build-shared/lib)

add_executable(cv_pipeline src/main.cpp)

target_link_libraries(cv_pipeline
    avformat
    avcodec
    avutil
)
