#include <cstdio>
#include "pico/stdlib.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// SEU ARQUIVO DE MODELO (certifique-se que está na mesma pasta)
#include "wine_quality_mlp.h" 

#include "tflm_wrapper.h"

namespace {
    // Aumentei um pouco a arena pois o modelo pode variar
    constexpr int kTensorArenaSize = 10 * 1024; 
    alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

    static tflite::MicroErrorReporter micro_error_reporter;
    static tflite::ErrorReporter* error_reporter = &micro_error_reporter;
    static const tflite::Model* model = nullptr;
    static tflite::MicroInterpreter* interpreter = nullptr;
    static TfLiteTensor* input_tensor = nullptr;
    static TfLiteTensor* output_tensor = nullptr;

    // Resolver para as operações do modelo
    static tflite::MicroMutableOpResolver<10> resolver; 
}

int tflm_init_model(void) {
    // Carrega o array do modelo (nome da variável dentro de wine_quality_mlp.h)
    model = tflite::GetModel(wine_quality_mlp_tflite);
    
    if (model == nullptr) {
        printf("Erro: modelo nulo.\n");
        return -1;
    }

    // Registra operações comuns em MLPs
    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddSoftmax();
    resolver.AddReshape(); // Às vezes necessário dependendo de como o Keras exportou

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize, nullptr, nullptr, false
    );

    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        printf("AllocateTensors falhou.\n");
        return -2;
    }

    input_tensor  = interpreter->input(0);
    output_tensor = interpreter->output(0);

    return 0;
}

int tflm_infer(const float in_features[11], float out_scores[3]) {
    if (!interpreter || !input_tensor || !output_tensor) return -1;

    // Copia as 11 features para o tensor de entrada
    for (int i = 0; i < 11; i++) {
        input_tensor->data.f[i] = in_features[i];
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        printf("Invoke falhou.\n");
        return -2;
    }

    // Copia as 3 probabilidades de saída
    for (int i = 0; i < 3; i++) {
        out_scores[i] = output_tensor->data.f[i];
    }

    return 0;
}