#include <gtest/gtest.h>
#include "decoder_callback.hpp"

TEST(DecoderCallbackTest, DefaultValues) {
    DecoderCallback cb;
    EXPECT_EQ(cb.m_decoder_context, nullptr);
    EXPECT_EQ(cb.m_hip_stream, nullptr);
    EXPECT_EQ(cb.m_decode_index, 0u);
    EXPECT_EQ(cb.m_display_index, 0u);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(cb.m_dev_mem_ptr[i], nullptr);
        EXPECT_EQ(cb.m_pitch[i], 0u);
    }
    EXPECT_EQ(cb.m_frame_width, 0u);
    EXPECT_EQ(cb.m_frame_height, 0u);
    EXPECT_FALSE(cb.m_stop);
    EXPECT_EQ(cb.m_user_data, nullptr);
}

TEST(DecoderCallbackTest, SetValues) {
    DecoderCallback cb;
    int dummy_context = 42;
    cb.m_decoder_context = &dummy_context;
    cb.m_decode_index = 100;
    cb.m_display_index = 200;
    cb.m_frame_width = 1920;
    cb.m_frame_height = 1080;
    cb.m_stop = true;

    EXPECT_EQ(cb.m_decoder_context, &dummy_context);
    EXPECT_EQ(cb.m_decode_index, 100u);
    EXPECT_EQ(cb.m_display_index, 200u);
    EXPECT_EQ(cb.m_frame_width, 1920u);
    EXPECT_EQ(cb.m_frame_height, 1080u);
    EXPECT_TRUE(cb.m_stop);
}

TEST(DecoderCallbackTest, DevMemPtrAndPitch) {
    DecoderCallback cb;
    int planes[3] = {1, 2, 3};
    cb.m_dev_mem_ptr[0] = &planes[0];
    cb.m_dev_mem_ptr[1] = &planes[1];
    cb.m_dev_mem_ptr[2] = &planes[2];
    cb.m_pitch[0] = 1920;
    cb.m_pitch[1] = 960;
    cb.m_pitch[2] = 960;

    EXPECT_EQ(cb.m_dev_mem_ptr[0], &planes[0]);
    EXPECT_EQ(cb.m_dev_mem_ptr[1], &planes[1]);
    EXPECT_EQ(cb.m_dev_mem_ptr[2], &planes[2]);
    EXPECT_EQ(cb.m_pitch[0], 1920u);
    EXPECT_EQ(cb.m_pitch[1], 960u);
    EXPECT_EQ(cb.m_pitch[2], 960u);
}

TEST(DecoderCallbackTest, UserData) {
    DecoderCallback cb;
    auto data = std::make_shared<int>(42);
    cb.m_user_data = data;
    EXPECT_NE(cb.m_user_data, nullptr);
    EXPECT_EQ(*std::static_pointer_cast<int>(cb.m_user_data), 42);
}

TEST(DecoderCallbackFuncTest, FunctionType) {
    bool called = false;
    DecoderCallbackFunc func = [](DecoderCallback& cb, void* data) {
        *static_cast<bool*>(data) = true;
        cb.m_stop = true;
    };

    DecoderCallback cb;
    func(cb, &called);
    EXPECT_TRUE(called);
    EXPECT_TRUE(cb.m_stop);
}
