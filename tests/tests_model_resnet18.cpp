#include <gtest/gtest.h>
#include "model_resnet18.hpp"

TEST(ModelResnet18Test, StaticGetters) {
    EXPECT_EQ(ModelResnet18::get_channels(), 3);
    EXPECT_EQ(ModelResnet18::get_width(), 224);
    EXPECT_EQ(ModelResnet18::get_height(), 224);
    EXPECT_EQ(ModelResnet18::get_output_size(), 1000);
}

TEST(ModelResnet18Test, GetNameByIdValid) {
    std::string name = ModelResnet18::get_name_by_id(0);
    EXPECT_FALSE(name.empty());
}

TEST(ModelResnet18Test, GetNameByIdInvalid) {
    EXPECT_THROW(ModelResnet18::get_name_by_id(1000), std::runtime_error);
}

TEST(ModelInferenceDataResnet18Test, DefaultValues) {
    ModelInferenceDataResnet18 data;
    EXPECT_EQ(data.m_input_data, nullptr);
    EXPECT_EQ(data.m_output_data, nullptr);
    EXPECT_EQ(data.m_size, 0);
    EXPECT_TRUE(data.m_completed.empty());
    EXPECT_TRUE(data.m_user_data.empty());
}
