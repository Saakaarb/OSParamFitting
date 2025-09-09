import numpy as np

# Key: 
# Nts: number of time steps in dataset
# Ny: number of state variables defined in the user_input.xml file
# N_col: number of columns in dataset provided (including the first columna as time) 

def user_defined_system(t: float, y: np.ndarray, trainable_parameters: dict, fixed_parameters: dict):

        # Arguments:
        # t: time (float)
        # y: state vector (np.ndarray of size [Ny])
        # trainable_parameters: dictionary of trainable parameters. keys identical to the names in the user_input.xml file
        # fixed_parameters: dictionary of fixed parameters. keys identical to the names in the user_input.xml file

        

        # this part is to be populated by the model
        #--------------------------------
        A1 = trainable_parameters['A1']
        Ea1 = trainable_parameters['Ea1']
        h1 = trainable_parameters['h1']
        A2 = trainable_parameters['A2']
        Ea2 = trainable_parameters['Ea2']
        h2 = trainable_parameters['h2']
        m2 = trainable_parameters['m2']
        n2 = trainable_parameters['n2']
        kb = fixed_parameters['kb']

        c1 = y[0]
        c2 = y[1]
        T = y[2]

        #--------------------------------

        # this part is to be populated by the user
        #--------------------------------

        #--------------------------------
        return derivatives # of shape [Ny]. Each derivative term must be user defined

def _compute_loss_problem(solution_time: np.ndarray, solution: np.ndarray, dataset: np.ndarray, trainable_parameters: dict, fixed_parameters: dict):

        # Arguments:
        # solution_time: time (np.ndarray of size [Nts])
        # solution: state vector (np.ndarray of size [Nts,Ny])
        # dataset: dataset (np.ndarray of size [Nts,N_col-1])
        # trainable_parameters: dictionary of trainable parameters. keys identical to the names in the user_input.xml file
        # fixed_parameters: dictionary of fixed parameters. keys identical to the names in the user_input.xml file

        loss=0.0

        # this part is to be populated by the model
        #--------------------------------
        A1 = trainable_parameters['A1']
        Ea1 = trainable_parameters['Ea1']
        h1 = trainable_parameters['h1']
        A2 = trainable_parameters['A2']
        Ea2 = trainable_parameters['Ea2']
        h2 = trainable_parameters['h2']
        m2 = trainable_parameters['m2']
        n2 = trainable_parameters['n2']
        kb = fixed_parameters['kb']
        #--------------------------------


        # this part is to be populated by the user
        #--------------------------------

        #--------------------------------

        return loss # scalar
        

def write_problem_result(solution_time: np.ndarray, solution: np.ndarray, dataset: np.ndarray, trainable_parameters: dict, fixed_parameters: dict):

        # Arguments:
        # solution_time: time (np.ndarray of size [Nts])
        # solution: state vector (np.ndarray of size [Nts,Ny])
        # dataset: dataset (np.ndarray of size [Nts,N_col-1])
        # trainable_parameters: dictionary of trainable parameters. keys identical to the names in the user_input.xml file
        # fixed_parameters: dictionary of fixed parameters. keys identical to the names in the user_input.xml file
        # Change the size of writeout_array as per your requirement

        # this part is to be populated by the model
        #--------------------------------
        A1 = trainable_parameters['A1']
        Ea1 = trainable_parameters['Ea1']
        h1 = trainable_parameters['h1']
        A2 = trainable_parameters['A2']
        Ea2 = trainable_parameters['Ea2']
        h2 = trainable_parameters['h2']
        m2 = trainable_parameters['m2']
        n2 = trainable_parameters['n2']
        kb = fixed_parameters['kb']
        #--------------------------------

        Nts = solution_time.shape[0]
        T = solution[:,2]
        writeout_array = np.zeros([solution_time.shape[0],5]) # DEFINE THIS as required!

        # this part is to be populated by the user
        #--------------------------------

        #--------------------------------

        return writeout_array # of custom shape
