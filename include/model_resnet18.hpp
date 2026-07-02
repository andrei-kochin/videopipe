#ifndef MODEL_RESNET18_HPP
#define MODEL_RESNET18_HPP

#include "model_scheduler.hpp"

struct ModelInferenceDataResnet18 {
    void* m_input_data = nullptr;
    void* m_output_data = nullptr;
    std::vector<std::shared_ptr<void>> m_user_data;
    uint16_t m_size = 0;
    std::vector<bool> m_completed;
};

class ModelResnet18 : public ModelScheduler {
private:
    std::vector<ModelInferenceDataResnet18> m_batch_pool;
    std::vector<ModelInferenceDataResnet18> m_batch_data;

    void* allocate_input();
    void* allocate_output();

protected:
    void init_inputs() override;
    void init_outputs() override;
    void pre_process(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) override;
    void post_process(ModelCallback& callback_data, void* inference_data_ptr) override;
    void* get_available_batch() override;
    void do_inference(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) override;
    void warm_up(migraphx::program* program) override;

public:
    ModelResnet18();
    ~ModelResnet18() override;

    static void decoder_callback(DecoderCallback& cb, void* call_data);
    static int get_channels();
    static int get_width();
    static int get_height();
    static int get_output_size();
    static std::string get_name_by_id(size_t id);

    void* lock_input(uint16_t& batch_index) override;
    void unlock_input(void* batch, uint16_t batch_index) override;
    bool has_tasks() override;
};

#endif // MODEL_RESNET18_HPP
