#include <gtest/gtest.h>
#include "decoder_context.hpp"

TEST(DecoderContextTest, DefaultState) {
    DecoderContext ctx;
    EXPECT_EQ(ctx.get_available_chunks(), 0u);
    EXPECT_FALSE(ctx.is_decoder_initialized());
    EXPECT_EQ(ctx.get_parsed_chunks(), 0u);
    EXPECT_EQ(ctx.get_decoding_frames(), 0u);
    EXPECT_EQ(ctx.get_decoded_frames(), 0u);
    EXPECT_FALSE(ctx.get_source_empty());
    EXPECT_FALSE(ctx.is_locked());
    EXPECT_FALSE(ctx.has_tasks());
}

TEST(DecoderContextTest, SetSourceEmpty) {
    DecoderContext ctx;
    EXPECT_FALSE(ctx.get_source_empty());
    ctx.set_source_empty();
    EXPECT_TRUE(ctx.get_source_empty());
    ctx.set_source_empty(false);
    EXPECT_FALSE(ctx.get_source_empty());
}

TEST(DecoderContextTest, PushChunk) {
    DecoderContext ctx;
    uint8_t data[] = {0x00, 0x00, 0x00, 0x01, 0x40, 0x01};
    ctx.push_chunk(data, sizeof(data), 100);
    EXPECT_EQ(ctx.get_available_chunks(), 1u);
    EXPECT_TRUE(ctx.has_tasks());
}

TEST(DecoderContextTest, PushMultipleChunks) {
    DecoderContext ctx;
    uint8_t data1[] = {0x00, 0x00, 0x00, 0x01, 0x40};
    uint8_t data2[] = {0x00, 0x00, 0x00, 0x01, 0x42};
    ctx.push_chunk(data1, sizeof(data1), 0);
    ctx.push_chunk(data2, sizeof(data2), 100);
    EXPECT_EQ(ctx.get_available_chunks(), 2u);
}

TEST(DecoderContextTest, OutputCallbacks) {
    DecoderContext ctx;
    bool called = false;
    DecoderCallbackFunc func = [](DecoderCallback& cb, void* data) {
        *static_cast<bool*>(data) = true;
    };

    ctx.push_output_callback(func, &called);

    auto popped = ctx.pop_output_callback();
    EXPECT_EQ(popped.first, func);
    EXPECT_EQ(popped.second, &called);
}

TEST(DecoderContextTest, RemoveOutputCallback) {
    DecoderContext ctx;
    DecoderCallbackFunc func1 = [](DecoderCallback&, void*) {};
    DecoderCallbackFunc func2 = [](DecoderCallback&, void*) {};

    ctx.push_output_callback(func1, nullptr);
    ctx.push_output_callback(func2, nullptr);
    ctx.remove_output_callback(func1);

    auto remaining = ctx.pop_output_callback();
    EXPECT_EQ(remaining.first, func2);
}

TEST(DecoderContextTest, LoadBitstreamInvalidPath) {
    DecoderContext ctx;
    EXPECT_THROW(ctx.load_bitstream("nonexistent_file.bin"), std::runtime_error);
}
