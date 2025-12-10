#ifndef WINE_DATASET_H
#define WINE_DATASET_H

#define NUM_SAMPLES 3
#define NUM_FEATURES 11
#define NUM_CLASSES 3

// Nomes das classes para exibição
static const char* CLASS_NAMES[3] = {"Baixa", "Media", "Alta"};

// 3 Amostras de teste (extraídas do seu código anterior)
static const float wine_features[NUM_SAMPLES][NUM_FEATURES] = {
    // Amostra 0: Baixa Qualidade (Esperado: 0)
    {7.4, 0.70, 0.00, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4},
    
    // Amostra 1: Qualidade Média (Esperado: 1)
    {7.8, 0.58, 0.02, 2.0, 0.073, 9.0, 18.0, 0.9968, 3.36, 0.57, 9.5},

    // Amostra 2: Alta Qualidade (Esperado: 2)
    {8.5, 0.28, 0.56, 1.8, 0.092, 35.0, 103.0, 0.9969, 3.30, 0.75, 10.5}
};

// Labels esperados para as amostras acima
static const int wine_labels[NUM_SAMPLES] = {0, 1, 2};

#endif // WINE_DATASET_H