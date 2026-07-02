#ifndef DECODER_CALLBACK_HPP
#define DECODER_CALLBACK_HPP

#include <cstdint>
#include <memory>

struct DecoderCallback {
    void* m_decoder_context = nullptr;
    void* m_hip_stream = nullptr;
    uint64_t m_decode_index = 0;
    uint64_t m_display_index = 0;
    void* m_dev_mem_ptr[3] = {nullptr, nullptr, nullptr};
    uint32_t m_pitch[3] = {0, 0, 0};
    uint32_t m_frame_width = 0;
    uint32_t m_frame_height = 0;
    bool m_stop = false;
    std::shared_ptr<void> m_user_data = nullptr;
};

using DecoderCallbackFunc = void(*)(DecoderCallback&, void*);

#endif // DECODER_CALLBACK_HPP
