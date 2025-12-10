#ifndef WINE_NORM_H
#define WINE_NORM_H

// Parâmetros do StandardScaler (obtidos do treinamento Python)
static const float wine_means[11] = {
    8.31963727,  0.52782051,  0.27097561,  2.53880597,
    0.08746654,  15.87492200, 46.46779237, 0.99674668,
    3.31111254,  0.65814884,  10.42298062
};

static const float wine_stds[11] = {
    1.74055180, 0.17905970, 0.19480113, 1.40948711,
    0.04707724, 10.46015695, 32.89532441, 0.00188733,
    0.15438646, 0.16950522, 1.06533430
};

#endif