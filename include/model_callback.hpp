#ifndef MODEL_CALLBACK_HPP
#define MODEL_CALLBACK_HPP

#include <cstdint>
#include <memory>

struct ModelCallback {
    void* m_model = nullptr;
    uint64_t m_decode_index = 0;
    uint64_t m_display_index = 0;
    std::shared_ptr<void> m_model_data = nullptr;
    bool m_stop = false;
    std::shared_ptr<void> m_user_data = nullptr;
};

using ModelCallbackFunc = void(*)(ModelCallback&, void*);

#endif // MODEL_CALLBACK_HPP
