#ifndef DECODER_CONTEXT_HPP
#define DECODER_CONTEXT_HPP

#include <cstdint>
#include <chrono>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "hip/hip_runtime.h"
#include "rocdecode/rocdecode.h"
#include "rocdecode/rocparser.h"
#include "decoder_callback.hpp"

#define MAX_DECODE_SURFACES 5

struct DataChunk;

class DecoderContext {
private:
    static std::chrono::milliseconds c_timestamp;
    std::mutex m_mutex;
    std::unique_ptr<std::lock_guard<std::mutex>> m_guard;
    bool m_locked = false;
    static int c_device_count;
    int m_device_id = -1;
    hipStream_t m_hip_stream = nullptr;
    RocdecVideoParser m_parser = nullptr;
    rocDecDecoderHandle m_decoder = nullptr;
    size_t m_decode_surfaces = 0;
    std::deque<DataChunk> m_chunks;
    bool m_source_empty = false;
    std::shared_ptr<uint8_t> m_stream_data = nullptr;
    size_t m_stream_size = 0;
    size_t m_parsed_chunks = 0;
    size_t m_decoding_frames = 0;
    size_t m_decoded_frames = 0;
    uint16_t m_coded_width = 0;
    uint16_t m_coded_height = 0;
    std::vector<std::pair<DecoderCallbackFunc, void*>> m_decoder_callbacks;

protected:
    void init_device_count();
    static int handle_sequence(void* user_data, RocdecVideoFormat* format);
    static int handle_decode(void* user_data, RocdecPicParams* params);
    static int handle_display(void* user_data, RocdecParserDispInfo* display_info);
    void create_parser();
    void destroy_parser();
    void create_decoder(RocdecVideoFormat* format);
    void destroy_decoder();
    void clear_chunks();
    void clear_bitstream();
    void find_chunks();

public:
    DecoderContext();
    virtual ~DecoderContext();

    void init(int device_id);
    size_t get_available_chunks();
    bool is_decoder_initialized();
    size_t get_parsed_chunks();
    size_t get_decoding_frames();
    size_t get_decoded_frames();
    bool get_source_empty();
    void set_source_empty(bool value = true);
    void load_bitstream(const std::string& full_path);
    void push_chunk(void* data, size_t size, int64_t pts = 0);
    bool parse_next_chunk();
    void push_output_callback(DecoderCallbackFunc callback_func, void* call_data);
    void remove_output_callback(DecoderCallbackFunc callback_func);
    std::pair<DecoderCallbackFunc, void*> pop_output_callback();
    void lock(hipStream_t hip_stream);
    void unlock();
    bool is_locked();
    bool has_tasks();
};

#endif // DECODER_CONTEXT_HPP
