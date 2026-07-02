#include <gtest/gtest.h>
#include "model_yolo.hpp"

TEST(ModelYoloDetectionTest, DefaultValues) {
    ModelYoloDetection det;
    EXPECT_EQ(det.m_class_id, 0);
    EXPECT_FLOAT_EQ(det.m_score, 0.0f);
    EXPECT_FLOAT_EQ(det.m_x, 0.0f);
    EXPECT_FLOAT_EQ(det.m_y, 0.0f);
    EXPECT_FLOAT_EQ(det.m_right, 0.0f);
    EXPECT_FLOAT_EQ(det.m_bottom, 0.0f);
    EXPECT_FLOAT_EQ(det.m_width, 0.0f);
    EXPECT_FLOAT_EQ(det.m_height, 0.0f);
}

TEST(ModelInferenceDataYoloTest, DefaultValues) {
    ModelInferenceDataYolo data;
    EXPECT_EQ(data.m_input_data, nullptr);
    EXPECT_EQ(data.m_output_data, nullptr);
    EXPECT_EQ(data.m_size, 0);
    EXPECT_TRUE(data.m_completed.empty());
    EXPECT_TRUE(data.m_user_data.empty());
}

TEST(ModelYoloTest, StaticGetters) {
    EXPECT_EQ(ModelYolo::get_channels(), 3);
    EXPECT_EQ(ModelYolo::get_width(), 640);
    EXPECT_EQ(ModelYolo::get_height(), 640);
    EXPECT_EQ(ModelYolo::get_output_size(), 8400);
}

TEST(ModelYoloTest, GetNameByIdValid) {
    EXPECT_EQ(ModelYolo::get_name_by_id(0), "person");
    EXPECT_EQ(ModelYolo::get_name_by_id(79), "toothbrush");
}

TEST(ModelYoloTest, GetNameByIdInvalid) {
    EXPECT_THROW(ModelYolo::get_name_by_id(80), std::runtime_error);
}

TEST(ModelYoloTest, ThresholdAccessors) {
    ModelYolo model;
    EXPECT_FLOAT_EQ(model.get_threshold(), 0.25f);
    model.set_threshold(0.5f);
    EXPECT_FLOAT_EQ(model.get_threshold(), 0.5f);
}

TEST(ModelYoloTest, IouThresholdAccessors) {
    ModelYolo model;
    EXPECT_FLOAT_EQ(model.get_iou_threshold(), 0.45f);
    model.set_iou_threshold(0.6f);
    EXPECT_FLOAT_EQ(model.get_iou_threshold(), 0.6f);
}
