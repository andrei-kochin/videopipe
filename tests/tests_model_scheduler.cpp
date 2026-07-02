#include <gtest/gtest.h>
#include "model_scheduler.hpp"

TEST(ModelSchedulerTest, Constants) {
    EXPECT_EQ(MIN_MODEL_THREAD_COUNT, 1);
}
