import numpy as np
from sklearn import datasets, linear_model
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_covtype

def generate_data():
    '''
    generate data
    :return: X: input data, y: given labels
    '''
    np.random.seed(0)
    # X, y = datasets.make_moons(200, noise=0.20)
    
    
    cov_type = fetch_covtype()
    X,y=cov_type.data[:2000, :], cov_type.target[:2000]

    return X, y

def plot_decision_boundary(pred_func, X, y):
    '''
    plot the decision boundary
    :param pred_func: function used to predict the label
    :param X: input data
    :param y: given labels
    :return:
    '''
    # Set min and max values and give it some padding
    x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
    y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
    h = 0.01
    # Generate a grid of points with distance h between them
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    # Predict the function value for the whole gid
    Z = pred_func(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    # Plot the contour and training examples
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral) # type: ignore
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral) # type: ignore
    plt.show()
    
    
class DeepNeuralNetwork:
    """
    This class builds and trains a neural network
    """
    def __init__(self, nn_input_dim:int , hidden_sizes:list , nn_output_dim, actFun_type='Tanh', reg_lambda=0.01, seed=0):
        '''
        :param nn_input_dim: input dimension
        :param nn_hidden_sizes: list, contains the number of hidden units for each layer
        :param nn_output_dim: output dimension
        :param actFun_type: type of activation function. 3 options: 'tanh', 'sigmoid', 'relu'
        :param reg_lambda: regularization coefficient
        :param seed: random seed
        '''
        self.dims = [nn_input_dim] + hidden_sizes + [nn_output_dim]
        self.actFun_type = actFun_type
        self.reg_lambda = reg_lambda
        
        # initialize the weights and biases in the network
        np.random.seed(seed)
        self.layers = []
        for i in range(len(hidden_sizes)):
            self.layers.append(Layer(self.dims[i],self.dims[i+1], actFunc_l=self.actFun_type, reg_lambda=0.01, seed=seed+i))
        self.layers.append(Layer(self.dims[-2],self.dims[-1], actFunc_l='Identity', reg_lambda=0.01, seed=seed+999))
        self.probs = None
        
        
        
        # self.W1 = np.random.randn(self.nn_input_dim, self.nn_hidden_dim) / np.sqrt(self.nn_input_dim)
        # self.b1 = np.zeros((1, self.nn_hidden_dim))
        # self.W2 = np.random.randn(self.nn_hidden_dim, self.nn_output_dim) / np.sqrt(self.nn_hidden_dim)
        # self.b2 = np.zeros((1, self.nn_output_dim))


    def feedforward(self, X):
        '''
        feedforward builds a 3-layer neural network and computes the two probabilities,
        one for class 0 and one for class 1
        :param X: input data
        :param actFun: activation function
        :return:
        '''

        # YOU IMPLEMENT YOUR feedforward HERE
        A = X
        for layer in self.layers:
            A = layer.feedforward(A)
        A_shift = A - np.max(A, axis=0, keepdims=True)
        exp_scores = np.exp(A_shift)
        self.probs = exp_scores / (np.sum(exp_scores, axis=0, keepdims=True)+1e-12)
        
        
        # print("z1:", self.z1.shape)
        # print("a1:", self.a1.shape)

        # print("z2:", self.z2.shape)
        
        # print("probs:", self.probs.shape)
        return self.probs

    def calculate_loss(self, X, y):
        '''
        calculate_loss computes the loss for prediction
        :param X: input data
        :param y: given labels
        :return: the loss for prediction
        '''
        m = X.shape[1]
        probs = self.feedforward(X)
        y_idx = np.asarray(y).ravel().astype(int)-1
        data_loss = -np.log(probs[y_idx, np.arange(m)] + 1e-12).sum()
        data_loss += self.reg_lambda / 2.0 * sum(np.sum(layer.Wl**2) for layer in self.layers)
        return data_loss / m
        

    def backprop(self, X, y):
        '''
        backprop implements backpropagation to compute the gradients used to update the parameters in the backward step
        :param X: input data
        :param y: given labels
        :return: dL/dW1, dL/b1, dL/dW2, dL/db2
        '''

        # IMPLEMENT YOUR BACKPROP HERE
        m = X.shape[1]
        delta = self.probs.copy()
        y_idx = np.asarray(y).ravel().astype(int) -1
        delta[y_idx, np.arange(m)] -= 1
        
        dA = self.layers[-1].backprop(delta)
        
        for layer in reversed(self.layers[:-1]):
            dA = layer.backprop(dA)
            
    def step(self, lr):
        for layer in self.layers:
            layer.step(lr)

    def fit_model(self, X, y, lr=0.01, num_passes=20000, print_loss=True):
        '''
        fit_model uses backpropagation to train the network
        :param X: input data
        :param y: given labels
        :param num_passes: the number of times that the algorithm runs through the whole dataset
        :param print_loss: print the loss or not
        :return:
        '''
        # Gradient descent.
        for i in range(0, num_passes):
            # Forward propagation
            self.feedforward(X)
            # Backpropagation
            self.backprop(X, y)

            # Add regularization terms (b1 and b2 don't have regularization terms)
            self.step(lr)
            # Optionally print the loss.
            # This is expensive because it uses the whole dataset, so we don't want to do it too often.
            if print_loss and i % 1000 == 0:
                print("Loss after iteration %i: %f" % (i, self.calculate_loss(X, y)))
            if i < 3:
                gnorms = [np.linalg.norm(layer.dWl) for layer in self.layers]
                wnorms = [np.linalg.norm(layer.Wl) for layer in self.layers]
                print(f"iter {i} grad_norms={gnorms}, weight_norms={wnorms}")
    
    def predict(self, X):
        '''
        predict infers the label of a given data point X
        :param X: input data
        :return: label inferred
        '''
        probs = self.feedforward(X)
        return np.argmax(probs, axis=0)+1
    
    def visualize_decision_boundary(self, X, y):
        '''
        visualize_decision_boundary plots the decision boundary created by the trained network
        :param X: input data
        :param y: given labels
        :return:
        '''
        plot_decision_boundary(lambda x: self.predict(x.T), X.T, np.asarray(y).ravel())   

    
    
    
    
    
class Layer:
    def __init__(self, in_dim, out_dim, actFunc_l, reg_lambda=0.01, seed=0):
        '''
        :param in_dim: input dimension 
        :param out_dim: output dimension
        :param actFun_type: type of activation function. 3 options: 'tanh', 'sigmoid', 'relu'
        :param reg_lambda: regularization coefficient
        :param seed: random seed
        '''
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.actFunc_l = actFunc_l
        self.reg_lambda = reg_lambda
        self.seed = seed
        
        # Initialization
        np.random.seed(seed)
        # self.Wl = np.random.randn(self.out_dim, self.in_dim) * self.reg_lambda
        # self.bl = np.zeros([self.out_dim,1])
        
        limit = np.sqrt(6.0 / (self.in_dim + self.out_dim))
        self.Wl = np.random.uniform(-limit, limit, size=(self.out_dim, self.in_dim))
        self.bl = np.zeros((self.out_dim, 1))
        
        #caches
        self.prev_A = None
        self.Zl = None
        self.dWl = None
        self.dbl = None
        self.dAl = None
        self.dZl = None
        self.dA_prev = None
        
    def actFun(self, z):
        '''
        actFun computes the activation functions
        :param z: net input
        :param type: Tanh, Sigmoid, or ReLU
        :return: activations
        '''

        # YOU IMPLMENT YOUR actFun HERE
        if self.actFunc_l == 'Tanh':
            activations = np.tanh(z)
        elif self.actFunc_l == 'Sigmoid':
            activations = 1/(1+ np.exp(-z))
        elif self.actFunc_l == 'ReLU':
            activations = np.maximum(0,z)
        elif self.actFunc_l == 'Identity':
            activations = z
        else:
            print('Invalid activation functions! Choose Tanh, Sigmoid, or ReLU')
        return activations

    def diff_actFun(self, z):
        '''
        diff_actFun comput es the derivatives of the activation functions wrt the net input
        :param z: net input
        :param type: Tanh, Sigmoid, or ReLU
        :return: the derivatives of the activation functions wrt the net input
        '''

        # YOU IMPLEMENT YOUR diff_actFun HERE
        if self.actFunc_l == 'Tanh':
            diff_act = 1- (np.tanh(z))**2
        elif self.actFunc_l == 'Sigmoid':
            s = 1/(1+ np.exp(-z))
            diff_act = s*(1-s)
        elif self.actFunc_l == 'ReLU':
            diff_act = np.where(z<0,0,1)
        elif self.actFunc_l == 'Identity':
            diff_act = np.ones_like(z)
        else:
            print('Invalid activation functions! Choose Tanh, Sigmoid, or ReLU')

        return diff_act
        
    def feedforward(self, prev_A):
        '''
        feedforward builds a single-layer neural network and computes the activations for the next layer
        :param prev_A: input data
        :param actFun: activation function
        :return:
        '''
        self.prev_A = prev_A
        self.Zl = np.dot(self.Wl, prev_A) + self.bl
        self.Al = self.actFun(self.Zl)
        
        
        # print("Zl:", self.Zl.shape)
        # print("Al:", self.Al.shape)
        # print("Wl:", self.Wl.shape)
        return self.Al
    
    def backprop(self, dAl):
        m = self.prev_A.shape[1]
        self.dZl = dAl * self.diff_actFun(self.Zl)
        self.dWl = (np.dot(self.dZl, self.prev_A.T))/m
        self.dWl += self.reg_lambda * self.Wl / m
        self.dbl = np.sum(self.dZl, axis=1,keepdims=True)/m
        self.dA_prev = np.dot(self.Wl.T, self.dZl)
        
        return self.dA_prev
    
    def step(self, lr):
        self.Wl -= lr*self.dWl
        self.bl -= lr*self.dbl
        
        
def main():
    # generate and visualize Make-Moons dataset
    X, y = generate_data()
    X = X.T
    y = y.T.reshape(1,2000)
    
    print(X.shape,y.shape)
    # plt.scatter(X[0, :2000], X[1, :2000], s=20, c=y.T, cmap=plt.cm.Spectral)
    # plt.show()

    model = DeepNeuralNetwork(nn_input_dim=54, hidden_sizes=[10,10,5,2] , nn_output_dim=7, actFun_type='Tanh')
    model.fit_model(X,y)
    model.visualize_decision_boundary(X,y)

if __name__ == "__main__":
    main()