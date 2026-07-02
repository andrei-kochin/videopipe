#ifndef MAIN_HPP
#define MAIN_HPP

#include "decoder_callback.hpp"
#include "model_callback.hpp"

void decoding_done(DecoderCallback& decoder_callback, void* call_data);
void inference_done(ModelCallback& model_callback, void* call_data);

#endif // MAIN_HPP
