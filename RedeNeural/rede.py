import random

def layer(x, W, B):
    zs = []
    as_ = []


    for i in range(len(W)):
        z = 0

        
        for j in range(len(x)):
            z += W[i][j] * x[j]

        z += B[i]               
        a = 1 / (1 + 2.71828**(-z))

        zs.append(z)
        as_.append(a)

    return zs, as_


def network(x, W1, B1, W2, B2):
    h_z, h_a = layer(x, W1, B1)
    y_z, y_a = layer(h_a, W2, B2)
    return (h_z, h_a, y_z, y_a)


def delta_output(y_true, y_a, y_z):
    deltas = []
    for i in range(len(y_true)):
        erro = y_a[i] - y_true[i]
        sigmoid_prime = y_a[i] * (1 - y_a[i])
        delta = erro * sigmoid_prime
        deltas.append(delta)
    return deltas

def delta_hidden(h_z, h_a, W2, delta_out):
    deltas = []

    # loop pelos neurônios da camada oculta
    for j in range(len(h_a)):
        soma = 0
        
        # somatório dos deltas da saída * pesos que chegam na saída
        for i in range(len(delta_out)):
            soma += W2[i][j] * delta_out[i]
        
        sigmoid_prime = h_a[j] * (1 - h_a[j])
        
        delta = soma * sigmoid_prime
        deltas.append(delta)

    return deltas

def update_weights(W, B, deltas, inputs, lr):
    for i in range(len(W)):          # neurônios
        for j in range(len(W[i])):   # pesos do neurônio
            W[i][j] -= lr * deltas[i] * inputs[j]
        B[i] -= lr * deltas[i]


def train(x, y_true, W1, B1, W2, B2, lr):
    # 1. Forward
    h_z, h_a, y_z, y_a = network(x, W1, B1, W2, B2)

    # 2. Delta da saída
    delta_out = delta_output(y_true, y_a, y_z)

    # 3. Delta da camada oculta
    delta_hid = delta_hidden(h_z, h_a, W2, delta_out)

    # 4. Atualizar pesos camada de saída
    update_weights(W2, B2, delta_out, h_a, lr)

    # 5. Atualizar pesos camada oculta
    update_weights(W1, B1, delta_hid, x, lr)

    return W1, B1, W2, B2

def init_weights(n_inputs, n_hidden, n_outputs):
    W1 = [[random.uniform(-0.1, 0.1) for _ in range(n_inputs)] for _ in range(n_hidden)]
    B1 = [0 for _ in range(n_hidden)]
    
    W2 = [[random.uniform(-0.1, 0.1) for _ in range(n_hidden)] for _ in range(n_outputs)]
    B2 = [0 for _ in range(n_outputs)]

    return W1, B1, W2, B2

def train_epoch(dataset, W1, B1, W2, B2, lr):
    total_error = 0
    for x, y_true in dataset:
        W1, B1, W2, B2 = train(x, y_true, W1, B1, W2, B2, lr)
        y_pred = network(x, W1, B1, W2, B2)[3]  # y_a
        total_error += mse(y_true, y_pred)
    return W1, B1, W2, B2, total_error


