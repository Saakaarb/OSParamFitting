# ARC Fitting Example

This example demonstrates parameter estimation for a battery thermal runaway model using OSParamFitting. The system models the battery thermal runaway process using ARC data, with 8 trainable parameters and 3 integrated variables.

## Problem Description

The ARC fitting example estimates parameters for a battery model that includes:
- **8 Trainable Parameters**: A1, Ea1, h1, A2, Ea2, h2, m2, n2
- **3 Integrated Variables**: c1, c2, T (concentrations and temperature)
- **1 Fixed Parameter**: kb (Boltzmann constant)
- **Data File**: NMC_SOC80_M2_normalized_converted_units.csv

## How to Run This Example

### Prerequisites

1. Ensure you have OSParamFitting installed (see main README)
2. Set up your `.env` file with `OPENAI_ENV_KEY=your_api_key`
3. Navigate to the OSParamFitting base directory

### Step 1: Create Session Structure

```bash
# Create the main sessions directory (if it doesn't exist)
mkdir -p sessions

# Create a session for the ARC fitting
cd sessions
mkdir arc_fitting_session
cd arc_fitting_session

# Create the inputs directory
mkdir inputs
```

### Step 2: Copy Example Files

```bash
# Copy the example XML configuration
cp ../../examples/ARC_fitting/inputs/user_input.xml inputs/

# Copy the example data file
cp ../../examples/ARC_fitting/inputs/NMC_SOC80_M2_normalized_converted_units.csv inputs/
```

### Step 3: Run the Three-Stage Workflow

#### Stage 1: Generate Code Skeleton
```bash
python create_user_model.py arc_fitting_session
```

#### Stage 2: Validate Your Setup
```bash
python check_user_input.py arc_fitting_session
```

#### Stage 3: Parameter Estimation
```bash
python fit_parameters.py arc_fitting_session
```

## Expected Results

After successful completion, you'll find in your output directory:
- `final_design_point.csv`: Best parameter values found
- `result_solution.csv`: Solution trajectory with fitted parameters  
- `pso_fitting.log`, `NODE_fitting.log`: Detailed optimization logs
- `fitting_error.txt`: Any errors encountered (if applicable)



