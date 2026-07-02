#ifndef DECODE_SCHEDULER_HPP
#define DECODE_SCHEDULER_HPP

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#define MIN_DECODER_THREAD_COUNT 2

struct DecodeThread;
class DecoderContext;

class DecodeScheduler {
private:
    int m_device_id = -1;
    std::vector<DecodeThread*> m_thread_pool;
    std::mutex m_decoders_mutex;
    std::vector<DecoderContext*> m_decoders;

protected:
    void thread_func(DecodeThread* descriptor);
    DecoderContext* get_next_decoder(size_t& offset);

public:
    DecodeScheduler();
    virtual ~DecodeScheduler();

    void init(uint8_t thread_count, int device_id = 0);
    void set_device_id(int device_id);
    int get_device_id();
    DecoderContext* create_decoder(const std::string& full_path, uint16_t count = 1);
    void run();
    void stop();
    bool has_tasks();
};

#endif // DECODE_SCHEDULER_HPP
