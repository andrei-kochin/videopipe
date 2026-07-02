#include <gtest/gtest.h>
#include "decode_scheduler.hpp"

TEST(DecodeSchedulerTest, DefaultState) {
    DecodeScheduler scheduler;
    EXPECT_FALSE(scheduler.has_tasks());
}

TEST(DecodeSchedulerTest, DeviceId) {
    DecodeScheduler scheduler;
    scheduler.set_device_id(1);
    EXPECT_EQ(scheduler.get_device_id(), 1);
}

TEST(DecodeSchedulerTest, RunWithoutInit) {
    DecodeScheduler scheduler;
    EXPECT_THROW(scheduler.run(), std::runtime_error);
}
