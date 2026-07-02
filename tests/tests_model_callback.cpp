#include <gtest/gtest.h>
#include "model_callback.hpp"

TEST(ModelCallbackTest, DefaultValues) {
    ModelCallback cb;
    EXPECT_EQ(cb.m_model, nullptr);
    EXPECT_EQ(cb.m_decode_index, 0u);
    EXPECT_EQ(cb.m_display_index, 0u);
    EXPECT_EQ(cb.m_model_data, nullptr);
    EXPECT_FALSE(cb.m_stop);
    EXPECT_EQ(cb.m_user_data, nullptr);
}

TEST(ModelCallbackTest, SetValues) {
    ModelCallback cb;
    int dummy_model = 1;
    cb.m_model = &dummy_model;
    cb.m_decode_index = 10;
    cb.m_display_index = 20;
    cb.m_stop = true;

    EXPECT_EQ(cb.m_model, &dummy_model);
    EXPECT_EQ(cb.m_decode_index, 10u);
    EXPECT_EQ(cb.m_display_index, 20u);
    EXPECT_TRUE(cb.m_stop);
}

TEST(ModelCallbackTest, ModelData) {
    ModelCallback cb;
    auto data = std::make_shared<float>(3.14f);
    cb.m_model_data = data;
    EXPECT_NE(cb.m_model_data, nullptr);
    EXPECT_FLOAT_EQ(*std::static_pointer_cast<float>(cb.m_model_data), 3.14f);
}

TEST(ModelCallbackTest, UserData) {
    ModelCallback cb;
    auto data = std::make_shared<int>(99);
    cb.m_user_data = data;
    EXPECT_NE(cb.m_user_data, nullptr);
    EXPECT_EQ(*std::static_pointer_cast<int>(cb.m_user_data), 99);
}

TEST(ModelCallbackFuncTest, FunctionType) {
    bool called = false;
    ModelCallbackFunc func = [](ModelCallback& cb, void* data) {
        *static_cast<bool*>(data) = true;
        cb.m_stop = true;
    };

    ModelCallback cb;
    func(cb, &called);
    EXPECT_TRUE(called);
    EXPECT_TRUE(cb.m_stop);
}
