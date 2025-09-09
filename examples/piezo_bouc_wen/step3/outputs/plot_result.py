import matplotlib.pyplot as plt
import numpy as np

def plot_result(design_point: np.ndarray, label: str="default"):
    plt.plot(design_point)
    plt.show()

if __name__ == "__main__":
    
    #load data
    pso_fitting = np.loadtxt("pso_fitting.log", delimiter=",")
    NODE_fitting = np.loadtxt("NODE_fitting.log", delimiter=",")
    
    plot_list_x=list(pso_fitting[:,0])+list(max(pso_fitting[:,0])+NODE_fitting[:,0])
    plot_list_y=list(pso_fitting[:,1])+list(NODE_fitting[:,1])

    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"

    # plot pso_fitting and NODE_fitting
    plt.plot(plot_list_x,plot_list_y, label="PSO")
    plt.plot(max(pso_fitting[:,0])+NODE_fitting[:,0],NODE_fitting[:,1], label="NODE")
    plt.grid()
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()  # Fix spacing to prevent label cutoff
    plt.savefig("piezo_bouc_wen_loss_plot.png", dpi=300, bbox_inches='tight')
    plt.close()

    # load result
    result = np.loadtxt("result_solution.csv", delimiter=",")

    # plot result

    time=result[:,0]

    true_soln=result[:,1]
    model_soln=result[:,2]

    plt.plot(time,true_soln, label="True")
    plt.plot(time,model_soln, label="Model")
    plt.xlabel("Time")
    plt.ylabel("Displacement")
    plt.legend()
    plt.grid()
    plt.savefig("piezo_bouc_wen_result_xp.png")
    plt.close()

    # plot hysterisis loop

    h=result[:,3]
    V_applied=result[:,4]
    plt.grid()
    plt.plot(V_applied,model_soln)
    plt.xlabel("Voltage")
    plt.ylabel("Displacement")
    plt.savefig("piezo_bouc_wen_result_hysteresis.png")
    plt.close()

    # plot voltage
    