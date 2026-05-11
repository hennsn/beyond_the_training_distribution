import numpy as np
from scipy.stats import special_ortho_group
import random 

def gaussian_rejection_sampling(func, input_dimension, bounds, num_points, max_tries=100000, allowed_min=-1e99, allowed_max=1e99):
    """
    Performs Gaussian rejection sampling on a sympy expression given bounds.

    Parameters:
        expr (sympy.Expr): The symbolic expression to evaluate.
        bounds (list of tuples): A list of (lower, upper) bounds for each input variable.
        num_points (int): The number of points to sample.
        max_tries (int): Maximum number of retries for sampling.
        allowed_min (float): Minimum allowed value for outputs.
        allowed_max (float): Maximum allowed value for outputs.

    Returns:
        X (np.ndarray): Array of shape (num_points, num_variables) containing sampled inputs.
        y (np.ndarray): Array of shape (num_points,) containing evaluated outputs.
    """
    # SPECIAL CASE: if the function is a constant = input_dimension == 0, return the constant value on all _input points
    if input_dimension == 0:
        y_pred = func()
        outputs = np.ones(num_points) * y_pred
        inputs = np.empty((num_points, 0))  # Correct shape: (n_points, 0)
        return inputs, outputs, True
    
    # Step 1: Initialize sampling variables
    num_variables = input_dimension
    total_valid_points = 0
    valid_X = []
    valid_y = []

    # Step 2: Calculate Gaussian parameters (mean and standard deviation) for each dimension
    means = []
    stds = []
    lower, upper = bounds[0], bounds[1]
    for _ in range(input_dimension):
        means.append((lower + upper) / 2)  # Mean is the midpoint of the bounds
        stds.append((upper - lower) / 6)  # Standard deviation is 1/6th of the range

    # Step 3: Perform rejection sampling
    tries = 0
    while total_valid_points < num_points and tries < max_tries:
        # Generate Gaussian samples for each variable
        X = np.zeros((num_points, num_variables))
        for i in range(num_variables):
            # only fill the samples for which variables exist, this is a special case because for some equations there exist more bounds than variables (e.g. ODEs)
            if (i+1) > num_variables:
                break
            X[:, i] = np.random.normal(means[i], stds[i], size=num_points)

        # Evaluate the sympy expression at the sampled points
        y = func(*X.T)  # Transpose X to pass columns as arguments
        y = np.array(y).flatten()

        # Identify valid points: No NaN, No Inf, within allowed range, and within bounds
        valid_mask = ~np.isnan(y) & ~np.isinf(y) & (y >= allowed_min) & (y <= allowed_max)

        for i in range(num_variables):
            if (i+1) > num_variables:
                break
            lower, upper = bounds[0], bounds[1]
            valid_mask &= (X[:, i] >= lower) & (X[:, i] <= upper)

        # Collect valid points
        valid_X.append(X[valid_mask])
        valid_y.append(y[valid_mask])
        total_valid_points += np.sum(valid_mask)

        # Increment tries if not enough valid points are found
        tries += 1

    # Step 7: Final check and return
    if total_valid_points < num_points:
        return None, None, False

    # Combine valid samples into final arrays
    valid_X = np.vstack(valid_X)[:num_points]
    valid_y = np.concatenate(valid_y)[:num_points]

    return valid_X, valid_y, True

def uniform_rejection_sampling(func, input_dimension, bounds, num_points, max_tries=100000, allowed_min=-1e99, allowed_max=1e99):
    """
    Uniformly samples a sympy expression given bounds, the number of sample points,
    and additional rejection sampling functionality.
    
    Parameters:
        expr (sympy.Expr): The symbolic expression to evaluate.
        bounds (tuple): A tuple (lower, upper) bounds for all input variable.
        num_points (int): The number of points to sample.
        max_tries (int): Maximum number of retries for sampling.
        allowed_min (float): Minimum allowed value for outputs.
        allowed_max (float): Maximum allowed value for outputs.

    Returns:
        X (np.ndarray): Array of shape (num_points, num_variables) containing sampled inputs.
        y (np.ndarray): Array of shape (num_points,) containing evaluated outputs.
    """
    # SPECIAL CASE: if the function is a constant = input_dimension == 0, return the constant value on all _input points
    if input_dimension == 0:
        y_pred = func()
        outputs = np.ones(num_points) * y_pred
        inputs = np.empty((num_points, 0))  # Correct shape: (n_points, 0)
        return inputs, outputs, True
    
    # Step 1: Initialize sampling variables
    num_variables = input_dimension
    total_valid_points = 0
    valid_X = []
    valid_y = []
    
    # Step 2: Perform rejection sampling
    tries = 0
    while total_valid_points < num_points and tries < max_tries:        
        X = np.random.uniform(bounds[0], bounds[1], size=(num_points, num_variables))
        
        # Evaluate the sympy expression at the sampled points
        y = func(*X.T)  # Transpose X to pass columns as arguments
        y = np.array(y).flatten()
        
        # Identify valid points: No NaN, No Inf, and within allowed range
        valid_mask = ~np.isnan(y) & ~np.isinf(y) & (y >= allowed_min) & (y <= allowed_max)
        
        # Collect valid points
        valid_X.append(X[valid_mask])
        valid_y.append(y[valid_mask])
        total_valid_points += np.sum(valid_mask)
        
        # Increment tries if not enough valid points are found
        tries += 1
    
    # Step 3: Final check and return
    if total_valid_points < num_points:
        return None, None, False
    
    # Combine valid samples into final arrays
    valid_X = np.vstack(valid_X)[:num_points]
    valid_y = np.concatenate(valid_y)[:num_points]
    
    return valid_X, valid_y, True

def haar_sampling(func, n_points, input_dimension, n_centroids=None, max_trials=1000000, rotate=True, offset=None, bounds=(-1,1), scale=1, allowed_min=-9999*10**99, allowed_max=9999*10**9):
    
    # SPECIAL CASE: if the function is a constant = input_dimension == 0, return the constant value on all _input points
    if input_dimension == 0:
        y_pred = func()
        outputs = np.ones(n_points) * y_pred
        inputs = np.empty((n_points, 0))  # Correct shape: (n_points, 0)
        return inputs, outputs, True
    
    # params
    n_centroids = np.random.randint(1, 10) if n_centroids is None else n_centroids  # one of [1,...,10]
    input_distribution_types = ["gaussian", "uniform"]
    input_distribution_type = np.random.choice(input_distribution_types)
    rng = np.random.RandomState(seed=None) #np.random.RandomState(0)

    # sampling algorithm
    inputs, outputs = [], []
    remaining_points = n_points
    trials = 0

    means = rng.randn(n_centroids, input_dimension,)
    covariances = rng.uniform(0, 1, size=(n_centroids, input_dimension))
    if rotate:
        rotations = [
            special_ortho_group.rvs(input_dimension)
            if input_dimension > 1
            else np.identity(1)
            for i in range(n_centroids)
        ]
    else:
        rotations = [np.identity(input_dimension) for i in range(n_centroids)]

    weights = rng.uniform(0, 1, size=(n_centroids,))
    weights /= np.sum(weights)
    n_points_comp = rng.multinomial(n_points, weights)

    while remaining_points > 0 and trials < max_trials:
        if input_distribution_type == "gaussian":
            _input = np.vstack(
                        [
                            rng.multivariate_normal(mean, np.diag(covariance), int(sample))
                            @ rotation
                            for (mean, covariance, rotation, sample) in zip(
                                means, covariances, rotations, n_points_comp
                            )
                        ]
                    )
        elif input_distribution_type == "uniform":
                        _input = np.vstack(
                            [
                                (
                                    mean
                                    + rng.uniform(-1, 1, size=(sample, input_dimension))
                                    * np.sqrt(covariance)
                                )
                                @ rotation
                                for (mean, covariance, rotation, sample) in zip(
                                    means, covariances, rotations, n_points_comp
                                )
                            ]
                        )

        # RANDOM SUBBOX SCALING: scale the inputs into a random subbox with lower and upper bounds. IMPORTANT: this will cover different boxes with different distributions.
        # Generate hypercube bounds
        lower_bounds = np.random.uniform(bounds[0], bounds[1], input_dimension)
        upper_bounds = np.random.uniform(lower_bounds, bounds[1], input_dimension)
        hypercube_bounds = np.column_stack((lower_bounds, upper_bounds))
        # Get the support of the standardized inputs
        min_values = np.min(_input, axis=0)  # Minimum along each column (dimension)
        max_values = np.max(_input, axis=0)  # Maximum along each column (dimension)
        # Rescale inputs into target support
        L = min_values
        U = max_values
        L_new = lower_bounds
        U_new = upper_bounds
        _input = ((_input - L) / (U - L)) * (U_new - L_new) + L_new

        output = func(*_input.T) 

        # reshape outputs to allow mask indexing
        output = output.reshape(-1, 1)
        
        ## get rid of nans
        is_nan_idx = np.any(np.isnan(output), -1)
        _input = _input[~is_nan_idx, :]
        output = output[~is_nan_idx, :]

        ## get rid of too large numbers
        output[np.abs(output) >= allowed_max] = np.nan
        output[np.abs(output) == np.inf] = np.nan
        is_nan_idx = np.any(np.isnan(output), -1)
        _input = _input[~is_nan_idx, :]
        output = output[~is_nan_idx, :]

        valid_points = output.shape[0]

        trials += 1
        remaining_points -= valid_points
        if valid_points == 0:
            continue

        inputs.append(_input)
        outputs.append(output)
        
    if remaining_points > 0:
        return None, None, False

    inputs = np.concatenate(inputs, 0)[:n_points]
    outputs = np.concatenate(outputs, 0)[:n_points]

    return inputs, outputs, True

def haar_sampling_std_normal(func, n_points, input_dimension, n_centroids=None, max_trials=1000000, rotate=True, offset=None, bounds=(-1,1), scale=1, allowed_min=-9999*10**99, allowed_max=9999*10**9):
    
    # SPECIAL CASE: if the function is a constant = input_dimension == 0, return the constant value on all _input points
    if input_dimension == 0:
        y_pred = func()
        outputs = np.ones(n_points) * y_pred
        inputs = np.empty((n_points, 0))  # Correct shape: (n_points, 0)
        return inputs, outputs, True
    
    # params
    n_centroids = np.random.randint(1, 10) if n_centroids is None else n_centroids  # one of [1,...,10]
    input_distribution_types = ["gaussian", "uniform"]
    input_distribution_type = np.random.choice(input_distribution_types)
    rng = np.random.RandomState(seed=None) #np.random.RandomState(0)

    # sampling algorithm
    inputs, outputs = [], []
    remaining_points = n_points
    trials = 0

    means = rng.randn(n_centroids, input_dimension,)
    covariances = rng.uniform(0, 1, size=(n_centroids, input_dimension))
    if rotate:
        rotations = [
            special_ortho_group.rvs(input_dimension)
            if input_dimension > 1
            else np.identity(1)
            for i in range(n_centroids)
        ]
    else:
        rotations = [np.identity(input_dimension) for i in range(n_centroids)]

    weights = rng.uniform(0, 1, size=(n_centroids,))
    weights /= np.sum(weights)
    n_points_comp = rng.multinomial(n_points, weights)

    while remaining_points > 0 and trials < max_trials:
        if input_distribution_type == "gaussian":
            _input = np.vstack(
                        [
                            rng.multivariate_normal(mean, np.diag(covariance), int(sample))
                            @ rotation
                            for (mean, covariance, rotation, sample) in zip(
                                means, covariances, rotations, n_points_comp
                            )
                        ]
                    )
        elif input_distribution_type == "uniform":
                        _input = np.vstack(
                            [
                                (
                                    mean
                                    + rng.uniform(-1, 1, size=(sample, input_dimension))
                                    * np.sqrt(covariance)
                                )
                                @ rotation
                                for (mean, covariance, rotation, sample) in zip(
                                    means, covariances, rotations, n_points_comp
                                )
                            ]
                        )

        _input = (_input - np.mean(_input, axis=0, keepdims=True)) / np.std(_input, axis=0, keepdims=True)
        _input *= scale
        if offset is not None:
            mean, std = offset
            _input *= std
            _input += mean

        output = func(*_input.T) 

        # reshape outputs to allow mask indexing
        output = output.reshape(-1, 1)
        
        ## get rid of nans
        is_nan_idx = np.any(np.isnan(output), -1)
        _input = _input[~is_nan_idx, :]
        output = output[~is_nan_idx, :]

        ## get rid of too large numbers
        output[np.abs(output) >= allowed_max] = np.nan
        output[np.abs(output) == np.inf] = np.nan
        is_nan_idx = np.any(np.isnan(output), -1)
        _input = _input[~is_nan_idx, :]
        output = output[~is_nan_idx, :]

        valid_points = output.shape[0]

        trials += 1
        remaining_points -= valid_points
        if valid_points == 0:
            continue

        inputs.append(_input)
        outputs.append(output)
        
    if remaining_points > 0:
        return None, None, False

    inputs = np.concatenate(inputs, 0)[:n_points]
    outputs = np.concatenate(outputs, 0)[:n_points]

    return inputs, outputs, True

def add_noise_to_points(input_points, output_points):
    """
    Adds noise to the points if they are provided, otherwise skips them. 
    """
    max_noise_level = random.choice([0, 0.001, 0.01, 0.1])
    noise_gamma = np.random.uniform(0, max_noise_level)
    rng = np.random.RandomState(seed=None)

    if input_points is not None:
        try:
            feature_noise = rng.uniform(0, noise_gamma)
            input_points = np.array([x + np.random.normal(0, feature_noise*np.sqrt(np.mean(np.square(x))), size=len(x)) for x in input_points.T]).T
        except:
            return None, None, False

    if output_points is not None:
        try:
            target_noise = rng.uniform(0, noise_gamma)
            output_points += np.random.normal(0, target_noise*np.sqrt(np.mean(np.square(output_points))), size=output_points.shape)
        except:
            return None, None, False

    return input_points, output_points, True


def haar_box_sampling(func, input_dimension, num_valid_points_needed, max_box_size=10, max_num_centroids=10, box_lower_bound=-10, box_upper_bound=10, num_samples_per_try=1000, max_trials=10, rotate=True, offset=None, scale=1, allowed_min=-9999*10**99, allowed_max=9999*10**99, input_distribution_mode="mixed", noise_gamma=None):
    # params
    n_centroids = np.random.randint(1, max_num_centroids)
    input_distribution_types = ["gaussian", "uniform"]
    curr_box_upper_bound = box_upper_bound #np.random.uniform(1, box_upper_bound) # box_upper_bound
    curr_box_lower_bound = -curr_box_upper_bound
    box_offset = np.random.uniform(-max_box_size, max_box_size) if max_box_size > 0 else 0
    
    max_noise_level = random.choice([0, 0.001, 0.01, 0.1])
    if noise_gamma is not None:
        noise_gamma = noise_gamma 
    elif max_noise_level > 0:
        noise_gamma = np.random.uniform(0, max_noise_level)
    else:
        noise_gamma = 0

    # create random number generator 
    rng = np.random.RandomState(seed=None) #np.random.RandomState(0)
    
    input_points, output_points = [], []

    if input_dimension == 0:
        return None, False

    means = rng.randn(n_centroids, input_dimension,)
    covariances = rng.uniform(0, 1, size=(n_centroids, input_dimension))
    if rotate:
        rotations = [
            special_ortho_group.rvs(input_dimension)
            if input_dimension > 1
            else np.identity(1)
            for i in range(n_centroids)
        ]
    else:
        rotations = [np.identity(input_dimension) for i in range(n_centroids)]

    weights = rng.uniform(0, 1, size=(n_centroids,))
    weights /= np.sum(weights)
    n_points_comp = rng.multinomial(num_valid_points_needed, weights)
    #input_distribution_type = np.random.choice(input_distribution_types)

    trials = 0
    remaining_points = num_valid_points_needed
    while remaining_points > 0 and trials < max_trials:
        #if input_distribution_type == "gaussian":
        if np.random.choice(input_distribution_types) == "gaussian":
            curr_input_points = np.vstack(
                [
                    rng.multivariate_normal(mean, np.diag(covariance), int(sample)) @ rotation
                    for (mean, covariance, rotation, sample) in zip(
                        means, covariances, rotations, n_points_comp
                    )
                ]
            )
        #elif input_distribution_type == "uniform":
        else:
            curr_input_points = np.vstack(
                [
                    (
                        mean
                        + rng.uniform(-1, 1, size=(sample, input_dimension)) * np.sqrt(covariance)
                    )
                    @ rotation
                    for (mean, covariance, rotation, sample) in zip(
                        means, covariances, rotations, n_points_comp
                    )
                ]
            )


        # BOX SCALING: scale the distribution into the desired box with lower and upper bounds
        curr_input_points = (curr_input_points - np.mean(curr_input_points, axis=0, keepdims=True)) / np.std(curr_input_points, axis=0, keepdims=True)
        curr_input_min = np.min(curr_input_points)
        curr_input_max = np.max(curr_input_points)
        curr_input_range = np.abs(curr_input_min - curr_input_max)

        curr_input_points = ((curr_input_points - curr_input_min) / curr_input_range) * (curr_box_upper_bound - curr_box_lower_bound) + curr_box_lower_bound
        
        # BOX SHIFTING
        curr_input_points += box_offset

        # evaluate the test function at the input_points
        curr_output_points = func(*curr_input_points.T) 

        # CONSTANT CASE: if the function is constant, simulate the sampling around the centroids with constant values -> numpy always returns a single float if values are const ...
        if len(np.unique(curr_output_points)) == 1:
            trials += 1
            continue
    
        # -----------------
        # NON-CONSTANT CASE
        curr_output_points = curr_output_points.reshape(-1, 1)

        ## get rid of nans
        is_nan_idx = np.any(np.isnan(curr_output_points), -1)
        curr_input_points = curr_input_points[~is_nan_idx, :]
        curr_output_points = curr_output_points[~is_nan_idx, :]

        ## get rid of too large numbers
        curr_output_points[np.abs(curr_output_points) >= allowed_max] = np.nan
        curr_output_points[np.abs(curr_output_points) == np.inf] = np.nan
        is_nan_idx = np.any(np.isnan(curr_output_points), -1)
        curr_input_points = curr_input_points[~is_nan_idx, :]
        curr_output_points = curr_output_points[~is_nan_idx, :]

        valid_points = curr_output_points.shape[0]
        trials += 1
        remaining_points -= valid_points
        
        if valid_points == 0:
            continue

        input_points.append(curr_input_points)
        output_points.append(curr_output_points)

    if remaining_points > 0:
        # if we could not find enough valid points in the measuring cube after max_trials, stop the point sampling and return.
        return None, False

    input_points = np.concatenate(input_points, 0)[:num_valid_points_needed] 
    output_points = np.concatenate(output_points, 0)[:num_valid_points_needed] 

    # NOISE: add noise to the output points 
    try:
        if noise_gamma > 0:
            gamma = rng.uniform(0, noise_gamma)
            norm = scipy.linalg.norm((np.abs(output_points) + 1e-100) / np.sqrt(output_points.shape[0]))
            noise = gamma * norm * np.random.randn(*output_points.shape)
            output_points += noise
    except Exception as e:
        #print(e, "norm computation error")
        return None, False

    # add the output points as a column to the input points building a matrix of all valid points found
    valid_point_matrix = np.column_stack((input_points, output_points)) 

    return valid_point_matrix, True
