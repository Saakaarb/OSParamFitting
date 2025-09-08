from matplotlib import pyplot as plt
import numpy as np

if __name__ == "__main__":

    # load the result
    result = np.loadtxt("result_solution.csv", delimiter=",")

    plt.plot(result[:,0], result[:,1], label="truth")
    plt.plot(result[:,0], result[:,3], label="predicted")
    plt.legend()
    plt.show()

    plt.plot(result[:,1], result[:,2], label="truth")
    plt.plot(result[:,3], result[:,4], label="predicted")
    plt.legend()
    plt.yscale("log")
    plt.show()
