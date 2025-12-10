#ifndef TFLM_WRAPPER_H_
#define TFLM_WRAPPER_H_

#ifdef __cplusplus
extern "C" {
#endif

// Inicializa o modelo
int tflm_init_model(void);

// Executa inferência
// in_features: 11 entradas do Vinho
// out_scores: 3 saídas (probabilidades)
int tflm_infer(const float in_features[11], float out_scores[3]);

#ifdef __cplusplus
}
#endif

#endif