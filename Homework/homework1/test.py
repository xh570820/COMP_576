class DeepNeuralNetwork#########################################################################################:
    def __init__(self, nn_input_dim, hidden_sizes, nn_output_dim,
                 act='relu', reg_lambda=0.0, seed=0):
        self.layers = []
        dims = [nn_input_dim] + list(hidden_sizes)
        # hidden layers
        for i in range(len(hidden_sizes)):
            self.layers.append(Layer(dims[i], dims[i+1], actFunc_l=act,
                                     reg_lambda=reg_lambda, seed=seed+i))
        # output linear layer (logits)
        self.layers.append(Layer(dims[-1], nn_output_dim, actFunc_l='linear',
                                 reg_lambda=reg_lambda, seed=seed+999))
        self.reg_lambda = reg_lambda
        self.probs = None  # (C, m)

    def feedforward(self, X):  # X: (D, m)
        A = X
        for layer in self.layers:
            A = layer.feedforward(A)
        logits = A  # (C, m)
        # stable softmax over rows (classes) for each column (sample)
        shift = logits - np.max(logits, axis=0, keepdims=True)
        exp_scores = np.exp(shift)
        self.probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)  # (C, m)
        return self.probs

    def calculate_loss(self, X, y):  # y: (m,)
        m = X.shape[1]
        self.feedforward(X)
        correct = self.probs[y, np.arange(m)]         # (m,)
        data_loss = np.mean(-np.log(correct + 1e-12)) # CE
        # L2 over all Ws
        reg = sum(np.sum(layer.Wl**2) for layer in self.layers)
        return data_loss + 0.5 * self.reg_lambda * reg

    def backprop(self, X, y):
        m = X.shape[1]
        # softmax + CE delta at logits (linear last layer → dZ = delta)
        delta = self.probs.copy()                      # (C, m)
        delta[y, np.arange(m)] -= 1                    # (C, m)
        # last layer backward: give dA (here dA == dZ, because linear)
        dA = self.layers[-1].backprop(delta)           # (H_{L-1}, m)
        # hidden layers backward
        for layer in reversed(self.layers[:-1]):
            dA = layer.backprop(dA)

    def step(self, lr):
        for layer in self.layers:
            layer.step(lr)

    def fit_model(self, X, y, lr=0.05, num_passes=10000, print_loss=True):
        for i in range(num_passes):
            self.feedforward(X)
            self.backprop(X, y)
            self.step(lr)
            if print_loss and i % 1000 == 0:
                print(f"iter {i:5d}  loss={self.calculate_loss(X, y):.4f}")

    def predict(self, X):
        probs = self.feedforward(X)  # (C, m)
        return np.argmax(probs, axis=0)  # (m,)