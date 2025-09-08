import matplotlib.pyplot as plt
import numpy as np

def plot_result(design_point: np.ndarray, label: str="default"):
    plt.plot(design_point)
    plt.show()

if __name__ == "__main__":
    

    # load data
    pso_fitting = np.loadtxt("pso_fitting.log", delimiter=",")
    NODE_fitting = np.loadtxt("NODE_fitting.log", delimiter=",")

    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plot_list_x=list(pso_fitting[:,0])+list(max(pso_fitting[:,0])+NODE_fitting[:,0])
    plot_list_y=list(pso_fitting[:,1])+list(NODE_fitting[:,1])
    
    plt.plot(plot_list_x,plot_list_y, label="PSO")
    plt.plot(max(pso_fitting[:,0])+NODE_fitting[:,0],NODE_fitting[:,1], label="NODE")
    plt.grid()
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()  # Fix spacing to prevent label cutoff
    plt.savefig("vanderpol_loss_plot.png")
    plt.close()

    # load result
    result = np.loadtxt("result_solution.csv", delimiter=",")
    
    # plot result
    time=result[:,0]
    true_soln_x1=result[:,1]
    true_soln_x2=result[:,2]
    model_soln_x1=result[:,3]
    model_soln_x2=result[:,4]

    plt.plot(true_soln_x1,true_soln_x2, label="True trajectory",linewidth=4)
    plt.plot(model_soln_x1,model_soln_x2, label="Model trajectory")
    plt.xlabel("State variable x1")
    plt.ylabel("State variable x2")
    plt.grid()
    plt.legend()
    plt.savefig("vanderpol_result_trajectory.png")
    plt.close()


    