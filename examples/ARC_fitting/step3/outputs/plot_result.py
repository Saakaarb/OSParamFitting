from matplotlib import pyplot as plt
import numpy as np

if __name__ == "__main__":

    # load the loss files

    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    # load data
    pso_fitting = np.loadtxt("pso_fitting.log", delimiter=",")
    NODE_fitting = np.loadtxt("NODE_fitting.log", delimiter=",")

    plot_list_x=list(pso_fitting[:,0])+list(max(pso_fitting[:,0])+NODE_fitting[:,0])
    plot_list_y=list(pso_fitting[:,1])+list(NODE_fitting[:,1])
    
    plt.plot(plot_list_x,plot_list_y, label="PSO")
    plt.plot(max(pso_fitting[:,0])+NODE_fitting[:,0],NODE_fitting[:,1], label="NODE")
    plt.grid()
    plt.tight_layout()
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()  # Fix spacing to prevent label cutoff
    plt.savefig("ARC_fitting_loss_plot.png")
    plt.close()


    # load the result
    result = np.loadtxt("result_solution.csv", delimiter=",")

    time = result[:,0]/60
    temperature_true = result[:,1]-273.15
    rate_true = result[:,2]*60
    temperature_predicted = result[:,3]-273.15
    rate_predicted = result[:,4]*60
    plt.plot(time, temperature_true, label="truth")
    plt.plot(time, temperature_predicted, label="predicted")
    plt.xlabel("Time(s)")
    plt.ylabel("Temperature($^\circ$C)")
    plt.grid(True)
    plt.legend()
    plt.savefig("time_temperature.png")
    plt.close()

    plt.plot(temperature_true, rate_true, label="truth")
    plt.plot(temperature_predicted, rate_predicted, label="predicted")
    plt.xlabel("Temperature($^\circ$C)")
    plt.ylabel("Rate($^\circ$C/s)")
    plt.legend()
    plt.yscale("log")
    plt.grid(True)
    plt.savefig("temperature_rate.png")
