#ifndef MODEL_SCHEDULER_HPP
#define MODEL_SCHEDULER_HPP

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <migraphx/migraphx.hpp>
#include "decoder_callback.hpp"
#include "model_callback.hpp"

#define MIN_MODEL_THREAD_COUNT 1

struct ModelThread;

class ModelScheduler {
protected:
    std::mutex m_mutex;
    std::unique_ptr<std::lock_guard<std::mutex>> m_guard;
    bool m_locked = false;
    int m_device_id = 0;
    size_t m_batch_size = 1;
    std::string m_model_path;
    uint8_t m_actual_thread_count = MIN_MODEL_THREAD_COUNT;
    std::vector<ModelThread*> m_thread_pool;
    std::string m_target_device = "cpu";
    std::vector<std::pair<ModelCallbackFunc, void*>> m_model_callbacks;

    std::string get_cache_path();
    void init_model();
    virtual void init_inputs() = 0;
    virtual void init_outputs() = 0;
    virtual void pre_process(ModelScheduler* scheduler, migraphx::program* program, void* data) = 0;
    virtual void post_process(ModelCallback& callback_data, void* data) = 0;
    virtual void* get_available_batch() = 0;
    virtual void do_inference(ModelScheduler* scheduler, migraphx::program* program, void* data) = 0;
    void thread_func(ModelThread* descriptor);
    void stop();
    virtual void warm_up(migraphx::program* program) = 0;

public:
    ModelScheduler();
    virtual ~ModelScheduler();

    void init(uint8_t thread_count, const std::string& model_path, size_t batch_size = 1, int device_id = 0);
    static void decoder_callback(DecoderCallback& cb, void* call_data);
    void clear_cache();
    void set_device_id(int device_id);
    int get_device_id();
    void set_target_device(const std::string& target_device);
    std::string get_target_device();
    void push_output_callback(ModelCallbackFunc callback_func, void* call_data);
    void remove_output_callback(ModelCallbackFunc callback_func);
    std::pair<ModelCallbackFunc, void*> pop_output_callback();
    void lock();
    void unlock();
    bool is_locked();
    virtual void* lock_input(uint16_t& batch_index) = 0;
    virtual void unlock_input(void* batch, uint16_t batch_index) = 0;
    void process_input();
    bool is_ready();
    virtual bool has_tasks() = 0;
};

#endif // MODEL_SCHEDULER_HPP
