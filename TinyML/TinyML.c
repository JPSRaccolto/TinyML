#include <stdio.h>
#include "pico/stdlib.h"

#include "tflm_wrapper.h"       // Wrapper C++ para TFLite
#include "wine_dataset.h"       // Contém as 3 amostras de teste
#include "wine_normalization.h" // Contém wine_means e wine_stds

// Configurações do seu projeto
#define NUM_SAMPLES 3
#define NUM_FEATURES 11

// Função para normalizar os dados (Z-score normalization)
// input = (valor - média) / desvio_padrão
void normalize_input(const float in[11], float out[11]) {
    for (int i = 0; i < 11; i++) {
        out[i] = (in[i] - wine_means[i]) / wine_stds[i];
    }
}

// Função para encontrar o índice da maior probabilidade (Argmax)
int argmax(const float v[3]) {
    int idx = 0;
    float max = v[0];
    for (int i = 1; i < 3; i++) {
        if (v[i] > max) { 
            max = v[i]; 
            idx = i; 
        }
    }
    return idx;
}

// --- PONTO DE ENTRADA PRINCIPAL ---
int main() {
    // 1. Inicializa a comunicação USB/Serial do Pico
    stdio_init_all();
    
    // Aguarda um tempo para você conseguir abrir o monitor serial após o upload
    sleep_ms(3000); 

    printf("\n==============================================\n");
    printf("=== TinyML Wine Quality - Raspberry Pi Pico ===\n");
    printf("==============================================\n");

    // 2. Inicializa o modelo TensorFlow Lite Micro
    if (tflm_init_model() != 0) {
        printf("ERRO: Falha ao inicializar o modelo TFLite!\n");
        return 1; // Encerra se falhar
    }
    printf("Modelo carregado e inicializado com sucesso.\n");

    // 3. Loop Infinito (equivalente ao void loop() do Arduino)
    while(true) {
        printf("\n--- Iniciando Nova Rodada de Testes ---\n");

        // Percorre as 3 amostras de teste definidas em wine_dataset.h
        for (int i = 0; i < NUM_SAMPLES; i++) {
            float features_norm[11]; // Vetor para dados normalizados
            float scores[3];         // Vetor para probabilidades de saída

            // Passo A: Normalizar os dados brutos
            normalize_input(wine_features[i], features_norm);

            // Passo B: Executar a inferência (Chama o C++)
            tflm_infer(features_norm, scores);

            // Passo C: Interpretar o resultado
            int pred = argmax(scores);       // Qual classe venceu?
            int real = wine_labels[i];       // Qual era a classe correta?

            // Exibir resultados
            printf("\nAmostra %d:\n", i + 1);
            printf("  Esperado: %s | Predito: %s\n", CLASS_NAMES[real], CLASS_NAMES[pred]);
            printf("  Confianca: [Baixa: %.1f%%] [Media: %.1f%%] [Alta: %.1f%%]\n", 
                   scores[0]*100, scores[1]*100, scores[2]*100);
            
            if (pred == real) {
                printf("  Resultado: [CORRETO] \n");
            } else {
                printf("  Resultado: [INCORRETO] \n");
            }

            sleep_ms(1000); // Pausa entre amostras
        }

        printf("\nFim da rodada. Aguardando 5 segundos...\n");
        sleep_ms(5000);
    }

    return 0; // Nunca deve chegar aqui
}