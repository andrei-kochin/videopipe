#include "model_resnet18.hpp"
#include "model_resnet18_dict.hpp"
#include "csc_kernel.hpp"
#include <stdexcept>
#include <algorithm>
#include <cstring>

#define MODEL_INPUT_WIDTH 224
#define MODEL_INPUT_HEIGHT 224
#define MODEL_OUTPUT_LEN 1000

ModelResnet18::ModelResnet18() = default;

ModelResnet18::~ModelResnet18() {
    stop();
    for (auto& batch : m_batch_pool) {
        if (batch.m_input_data) {
            hipFree(batch.m_input_data);
        }
        if (batch.m_output_data) {
            hipFree(batch.m_output_data);
        }
    }
}

void* ModelResnet18::allocate_input() {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, m_batch_size * 3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT * sizeof(float));
    if (err != hipSuccess) {
        throw std::runtime_error("hipMalloc failed for input allocation");
    }
    return ptr;
}

void* ModelResnet18::allocate_output() {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, m_batch_size * MODEL_OUTPUT_LEN * sizeof(float));
    if (err != hipSuccess) {
        throw std::runtime_error("hipMalloc failed for output allocation");
    }
    return ptr;
}

void ModelResnet18::init_inputs() {
    m_batch_pool.resize(m_actual_thread_count);
    for (auto& batch : m_batch_pool) {
        batch.m_input_data = allocate_input();
        batch.m_completed.resize(m_batch_size, false);
        batch.m_user_data.resize(m_batch_size, nullptr);
    }
}

void ModelResnet18::init_outputs() {
    for (auto& batch : m_batch_pool) {
        batch.m_output_data = allocate_output();
    }
}

void ModelResnet18::pre_process(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) {
    (void)scheduler;
    (void)program;
    (void)inference_data_ptr;
}

void ModelResnet18::post_process(ModelCallback& callback_data, void* inference_data_ptr) {
    auto& inference_data = *static_cast<ModelInferenceDataResnet18*>(inference_data_ptr);

    size_t output_size = m_batch_size * MODEL_OUTPUT_LEN * sizeof(float);
    auto* output_data = new float[m_batch_size * MODEL_OUTPUT_LEN];

    hipError_t err = hipMemcpy(output_data, inference_data.m_output_data, output_size, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        delete[] output_data;
        throw std::runtime_error("hipMemcpy failed in post_process");
    }

    callback_data.m_model_data = std::shared_ptr<void>(output_data, [](void* p) { delete[] static_cast<float*>(p); });

    std::fill(inference_data.m_completed.begin(), inference_data.m_completed.end(), false);
    inference_data.m_size = 0;
}

void* ModelResnet18::get_available_batch() {
    lock();
    ModelInferenceDataResnet18* found = nullptr;
    for (auto it = m_batch_data.begin(); it != m_batch_data.end(); ++it) {
        bool all_completed = std::all_of(it->m_completed.begin(), it->m_completed.end(), [](bool v) { return v; });
        if (all_completed && it->m_size == static_cast<uint16_t>(m_batch_size)) {
            found = &(*it);
            m_batch_data.erase(it);
            break;
        }
    }
    unlock();
    return found;
}

void ModelResnet18::do_inference(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) {
    (void)scheduler;
    auto& inference_data = *static_cast<ModelInferenceDataResnet18*>(inference_data_ptr);

    auto parameter_shapes = program->get_parameter_shapes();
    migraphx::program_parameters program_parameters;
    program_parameters.add("main:#output_0",
        migraphx::argument(parameter_shapes["main:#output_0"], inference_data.m_output_data));
    program_parameters.add("input",
        migraphx::argument(parameter_shapes["input"], inference_data.m_input_data));
    program->eval(program_parameters);
}

void ModelResnet18::warm_up(migraphx::program* program) {
    if (m_batch_pool.empty()) {
        throw std::runtime_error("Batch pool is empty");
    }
    do_inference(this, program, &m_batch_pool[0]);
}

void ModelResnet18::decoder_callback(DecoderCallback& cb, void* call_data) {
    auto& model_scheduler = *static_cast<ModelResnet18*>(call_data);
    uint16_t batch_index = 0;
    auto* batch_data = static_cast<ModelInferenceDataResnet18*>(model_scheduler.lock_input(batch_index));
    batch_data->m_user_data[batch_index] = cb.m_user_data;

    Nv12ToResizedRGB(
        static_cast<uint8_t*>(cb.m_dev_mem_ptr[0]),
        static_cast<int>(cb.m_pitch[0]),
        static_cast<uint8_t*>(cb.m_dev_mem_ptr[1]),
        static_cast<int>(cb.m_pitch[1]),
        static_cast<float*>(batch_data->m_input_data) + batch_index * 3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT,
        static_cast<int>(cb.m_frame_width),
        static_cast<int>(cb.m_frame_height),
        MODEL_INPUT_WIDTH,
        MODEL_INPUT_HEIGHT,
        static_cast<hipStream_t>(cb.m_hip_stream));

    model_scheduler.unlock_input(batch_data, batch_index);
    model_scheduler.process_input();
}

int ModelResnet18::get_channels() { return 3; }
int ModelResnet18::get_width() { return MODEL_INPUT_WIDTH; }
int ModelResnet18::get_height() { return MODEL_INPUT_HEIGHT; }
int ModelResnet18::get_output_size() { return MODEL_OUTPUT_LEN; }

std::string ModelResnet18::get_name_by_id(size_t id) {
    if (id > 999) {
        throw std::runtime_error("Invalid id: out of range 0..999");
    }
    return id2label.at(id);
}

void* ModelResnet18::lock_input(uint16_t& batch_index) {
    lock();
    ModelInferenceDataResnet18* found = nullptr;
    for (auto& batch : m_batch_data) {
        if (batch.m_size < static_cast<uint16_t>(m_batch_size)) {
            found = &batch;
            break;
        }
    }

    if (!found) {
        ModelInferenceDataResnet18 new_batch;
        new_batch.m_input_data = allocate_input();
        new_batch.m_output_data = allocate_output();
        new_batch.m_completed.resize(m_batch_size, false);
        new_batch.m_user_data.resize(m_batch_size, nullptr);
        m_batch_data.push_back(new_batch);
        found = &m_batch_data.back();
    }

    batch_index = found->m_size;
    found->m_size++;
    unlock();
    return found;
}

void ModelResnet18::unlock_input(void* batch, uint16_t batch_index) {
    lock();
    auto& inference_data = *static_cast<ModelInferenceDataResnet18*>(batch);
    inference_data.m_completed[batch_index] = true;
    unlock();
}

bool ModelResnet18::has_tasks() {
    return !m_batch_data.empty();
}
