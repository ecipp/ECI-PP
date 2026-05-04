import numpy as np
import os
import torch


#=================================================================================================
# Generate J nested incremental constraint sets / extraCLs
def generate_extraCLs(consPath, y, orig_num, extra_num, J, imbCluster):
    if isinstance(y, torch.Tensor):
        if y.is_cuda:
            y = y.cpu()
        y = y.numpy()
    labels = np.unique(y)
    n_samples = len(y)
    sample_indices = np.arange(n_samples)
    all_constraints = []

    # Generate orig_num original constraints and store them in all_constraints
    seen_pairs = set()
    orig_ml, orig_cl = [], []
    while len(orig_ml) + len(orig_cl) < orig_num:
        pair = tuple(np.random.choice(sample_indices, 2, replace=False)) 
        if pair not in seen_pairs and pair[0] != pair[1]:
            seen_pairs.add(pair)
            if y[pair[0]] == y[pair[1]]:
                orig_ml.append(pair)
            else:
                orig_cl.append(pair)
    all_constraints.append((orig_ml, orig_cl))

    # Generate extra_num additional constraints and store them in all_constraints
    if imbCluster is not None:
        chosen_class = imbCluster  # Use the category specified by imbCluster to generate extra constraints
        chosen_class_indices = sample_indices[y == chosen_class]
    else:
        chosen_class = np.random.choice(labels)  # Randomly select a category
        chosen_class_indices = sample_indices[y == chosen_class]
    other_class_indices = sample_indices[y != chosen_class]

    extra_pairs = []
    for j in range(2, J+1):
        extra_num_j = (extra_num // (J - 1)) * (j - 1)
        while len(extra_pairs) < extra_num_j:
            sample_1 = np.random.choice(chosen_class_indices)          # Select sample_1 from the specified category
            sample_2 = np.random.choice(other_class_indices)           # Select sample_2 from the remaining categories
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                extra_pairs.append(pair)
        # Temporarily save this constraint set (contains "orig constraints" and "extra constraints so far")
        this_ml = orig_ml.copy()
        this_cl = orig_cl.copy()
        for p in extra_pairs:
            if y[p[0]] == y[p[1]]:
                this_ml.append(p)
            else:
                this_cl.append(p)
        all_constraints.append((this_ml, this_cl))

    # Save the constraint sets to files
    os.makedirs(consPath, exist_ok=True)
    for idx, constraints in enumerate(all_constraints, start=1):
        np.savez(f'{consPath}/constraints_{idx}.npz', ml=np.array(constraints[0]), cl=np.array(constraints[1]))
#=================================================================================================



#=================================================================================================
# Generate J nested incremental constraint sets / balance
def generate_balance(consPath, y, orig_num, extra_num, J):
    if isinstance(y, torch.Tensor):
        if y.is_cuda:
            y = y.cpu()
        y = y.numpy()
    n_samples = len(y)
    sample_indices = np.arange(n_samples)
    all_constraints = []

    # Generate orig_num original constraints and store them in all_constraints
    seen_pairs = set()
    orig_ml, orig_cl = [], []
    while len(orig_ml) + len(orig_cl) < orig_num:
        pair = tuple(np.random.choice(sample_indices, 2, replace=False))
        if pair not in seen_pairs and pair[0] != pair[1]:
            seen_pairs.add(pair)
            if y[pair[0]] == y[pair[1]]:
                orig_ml.append(pair)
            else:
                orig_cl.append(pair)
    all_constraints.append((orig_ml, orig_cl))

    # Generate extra_num additional constraints and store them in all_constraints
    extra_pairs = []
    for j in range(2, J+1):
        extra_num_j = (extra_num // (J - 1)) * (j - 1)
        while len(extra_pairs) < extra_num_j:
            sample_1 = np.random.choice(sample_indices)     # Select from all samples
            sample_2 = np.random.choice(sample_indices)     # Select from all samples
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                extra_pairs.append(pair)
        # Temporarily save this constraint set (contains "orig constraints" and "extra constraints so far")
        this_ml = orig_ml.copy()
        this_cl = orig_cl.copy()
        for p in extra_pairs:
            if y[p[0]] == y[p[1]]:
                this_ml.append(p)
            else:
                this_cl.append(p)
        all_constraints.append((this_ml, this_cl))

    # Save the constraint sets to files
    os.makedirs(consPath, exist_ok=True)
    for idx, constraints in enumerate(all_constraints, start=1):
        np.savez(f'{consPath}/constraints_{idx}.npz', ml=np.array(constraints[0]), cl=np.array(constraints[1]))
#=================================================================================================



#=================================================================================================
# Generate J nested incremental constraint sets / soft constraints from expert model
def generate_soft(consPath, X, y, expert_model, orig_num, extra_num, J, device='cuda', temperature=1.0,
                  save_expert_id=False, expert_specs=None, corruption_prob=0.0, oracle_mode=False):
    """
    Generate soft constraints using expert model predictions.

    Behavior:
        - Single expert: keeps the original semantics.
          orig_num / extra_num are the set-level constraint counts.
        - Multi expert: orig_num / extra_num are interpreted PER EXPERT.
          Therefore every saved constraint set contains exactly the same number of
          constraints from each expert.
        - Oracle mode: single-expert only. Constraints are generated directly from
          ground-truth labels as hard 0/1 oracle constraints, while still being
          saved through the soft-constraint pipeline.

    For multi expert, expert_id is always stored.
    """
    if isinstance(y, torch.Tensor):
        if y.is_cuda:
            y = y.cpu()
        y = y.numpy()

    if not isinstance(X, torch.Tensor):
        X = torch.FloatTensor(X)
    X = X.to(device)

    n_samples = len(X)
    sample_indices = np.arange(n_samples)
    all_constraints = []

    if isinstance(expert_model, (list, tuple)):
        expert_models = list(expert_model)
        multi_expert = True
    else:
        expert_models = [expert_model]
        multi_expert = False

    if isinstance(temperature, (list, tuple, np.ndarray)):
        temperatures = [float(t) for t in temperature]
    else:
        temperatures = [float(temperature)] * len(expert_models)
    if len(temperatures) != len(expert_models):
        raise ValueError(f"temperature length mismatch: got {len(temperatures)} but expert_models has {len(expert_models)}")

    if isinstance(corruption_prob, (list, tuple, np.ndarray)):
        corruption_probs = [float(p) for p in corruption_prob]
    else:
        corruption_probs = [float(corruption_prob)] * len(expert_models)
    if len(corruption_probs) != len(expert_models):
        raise ValueError(f"corruption_prob length mismatch: got {len(corruption_probs)} but expert_models has {len(expert_models)}")
    for p_cor in corruption_probs:
        if not (0.0 <= p_cor <= 1.0):
            raise ValueError(f"Each corruption probability must be in [0,1], got {p_cor}")

    n_experts = len(expert_models)
    use_expert_id = (multi_expert or save_expert_id)

    if oracle_mode and multi_expert:
        raise ValueError("oracle_mode=True is only supported for single-expert soft-constraint generation.")

    if oracle_mode:
        print(f"Oracle mode enabled for {n_samples} samples: the judgement channel uses ground-truth labels to generate hard 0/1 constraints.")
        print("Configured corruption probabilities are still applied in the subsequent corruption channel.")
        class_probs_list = None
    else:
        print(f"Computing class probabilities for {n_samples} samples using expert model(s)...")
        if n_experts == 1:
            print(f"Temperature: {temperatures[0]:.4f}")
            print(f"Corruption probability: {corruption_probs[0]:.4f}")
        else:
            for i in range(n_experts):
                print(f"Temperature Expert[{i}]: {temperatures[i]:.4f}")
                print(f"Corruption probability Expert[{i}]: {corruption_probs[i]:.4f}")

        class_probs_list = []
        for k, mdl in enumerate(expert_models):
            mdl.eval()
            with torch.no_grad():
                batch_size = 256
                all_probs = []
                for i in range(0, n_samples, batch_size):
                    batch_X = X[i:min(i + batch_size, n_samples)]
                    batch_probs = mdl.predict_proba(batch_X, temperature=temperatures[k])
                    all_probs.append(batch_probs)
                class_probs_k = torch.cat(all_probs, dim=0)
            class_probs_list.append(class_probs_k)

        print(f"Class probabilities computed. Shape: {class_probs_list[0].shape}")

    def _apply_corruption(clean_y_soft, expert_id):
        clean_y_soft = float(np.clip(clean_y_soft, 0.0, 1.0))
        if np.random.rand() < corruption_probs[int(expert_id)]:
            return float(np.random.uniform(0.0, 1.0)), 1
        return clean_y_soft, 0

    def _make_constraint(pair, expert_id):
        if oracle_mode:
            y_soft_clean = 1.0 if y[pair[0]] == y[pair[1]] else 0.0
        else:
            prob_1 = class_probs_list[expert_id][pair[0]]
            prob_2 = class_probs_list[expert_id][pair[1]]
            y_soft_clean = torch.dot(prob_1, prob_2).item()
        y_soft, is_special = _apply_corruption(y_soft_clean, expert_id)
        if use_expert_id:
            return (pair[0], pair[1], y_soft, int(expert_id), is_special)
        return (pair[0], pair[1], y_soft, is_special)

    if n_experts == 1:
        seen_pairs = set()
        constraints_seq = []

        print(f"Generating {orig_num} original soft constraints...")
        while len(constraints_seq) < orig_num:
            pair = tuple(np.random.choice(sample_indices, 2, replace=False))
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                constraints_seq.append(_make_constraint(pair, 0))

        all_constraints.append(constraints_seq.copy())
        print(f"Generated {len(all_constraints[0])} original constraints.")

        for j in range(2, J + 1):
            increment = 0 if J <= 1 else (extra_num // (J - 1)) * (j - 1)
            total_target = orig_num + increment
            print(f"Generating constraint set {j}/{J} with total_target={total_target} constraints...")
            while len(constraints_seq) < total_target:
                sample_1 = np.random.choice(sample_indices)
                sample_2 = np.random.choice(sample_indices)
                pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
                if pair not in seen_pairs and pair[0] != pair[1]:
                    seen_pairs.add(pair)
                    constraints_seq.append(_make_constraint(pair, 0))
            all_constraints.append(constraints_seq.copy())
            print(f"Constraint set {j} has {len(all_constraints[-1])} total constraints.")
    else:
        print(f"Multi-expert mode: orig_num={orig_num} and extra_num={extra_num} are interpreted PER EXPERT.")
        seen_pairs_by_expert = [set() for _ in range(n_experts)]
        constraints_seq_by_expert = [[] for _ in range(n_experts)]

        def _sample_new_pair_for_expert(expert_id):
            seen_pairs = seen_pairs_by_expert[expert_id]
            while True:
                sample_1 = np.random.choice(sample_indices)
                sample_2 = np.random.choice(sample_indices)
                pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
                if pair[0] == pair[1]:
                    continue
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                return pair

        print(f"Generating set 1/{J}: {orig_num} constraints per expert, total {orig_num * n_experts}.")
        for eid in range(n_experts):
            while len(constraints_seq_by_expert[eid]) < orig_num:
                pair = _sample_new_pair_for_expert(eid)
                constraints_seq_by_expert[eid].append(_make_constraint(pair, eid))

        combined = []
        for eid in range(n_experts):
            combined.extend(constraints_seq_by_expert[eid])
        all_constraints.append(combined)

        for j in range(2, J + 1):
            increment = 0 if J <= 1 else (extra_num // (J - 1)) * (j - 1)
            per_expert_target = orig_num + increment
            print(
                f"Generating constraint set {j}/{J} with per_expert_target={per_expert_target}, total_target={per_expert_target * n_experts}..."
            )
            for eid in range(n_experts):
                while len(constraints_seq_by_expert[eid]) < per_expert_target:
                    pair = _sample_new_pair_for_expert(eid)
                    constraints_seq_by_expert[eid].append(_make_constraint(pair, eid))
            combined = []
            for eid in range(n_experts):
                combined.extend(constraints_seq_by_expert[eid])
            all_constraints.append(combined)
            print(f"Constraint set {j} has {len(all_constraints[-1])} total constraints ({per_expert_target} per expert).")

    os.makedirs(consPath, exist_ok=True)
    for idx, constraints in enumerate(all_constraints, start=1):
        if use_expert_id:
            constraints_array = np.array(
                constraints,
                dtype=[('ind1', np.int32), ('ind2', np.int32), ('y_soft', np.float32), ('expert_id', np.int32), ('is_special', np.int32)]
            )
            if expert_specs is None:
                expert_specs_save = None
            else:
                expert_specs_save = np.array([str(s) for s in expert_specs], dtype=object)

            np.savez(
                f'{consPath}/constraints_{idx}.npz',
                soft_constraints=constraints_array,
                n_experts=np.int32(n_experts),
                expert_specs=expert_specs_save,
                corruption_probs=np.asarray(corruption_probs, dtype=np.float32)
            )
        else:
            constraints_array = np.array(
                constraints,
                dtype=[('ind1', np.int32), ('ind2', np.int32), ('y_soft', np.float32), ('is_special', np.int32)]
            )
            np.savez(
                f'{consPath}/constraints_{idx}.npz',
                soft_constraints=constraints_array,
                corruption_probs=np.asarray(corruption_probs, dtype=np.float32)
            )

        n_regular = int(np.sum(constraints_array['is_special'] == 0))
        n_special = int(np.sum(constraints_array['is_special'] == 1))
        print(f"Saved constraint set {idx} to {consPath}/constraints_{idx}.npz with {len(constraints)} constraints ({n_regular} regular, {n_special} corrupted)")

    print(f"Successfully generated {len(all_constraints)} constraint sets with soft constraints.")
#=================================================================================================


#=================================================================================================
# Generate J nested incremental constraint sets / synthetic constraints for mnistfuse dataset
def generate_synthetic(consPath, y, orig_num, extra_num, J, cohort='A', synthetic_rate=0.5):
    """
    Generate synthetic constraints specifically designed for mnistfuse dataset.
    The dataset should only contain labels 3, 5, 8, and 999.
    
    Each constraint set contains:
    - (1 - synthetic_rate) * 100% balanced constraints from classes 3, 5, 8 (y_soft = 1.0 or 0.0)
    - synthetic_rate * 100% synthetic constraints based on cohort type
    
    Args:
        consPath: Path to save constraint files
        y: Ground truth labels (must only contain 3, 5, 8, 999)
        orig_num: Number of original constraints
        extra_num: Number of extra constraints to add incrementally
        J: Total number of constraint sets to generate
        cohort: Type of synthetic constraints ('A', 'B', 'C', 'D', or 'E')
        synthetic_rate: Proportion of synthetic constraints (default=0.5)
    
    Cohort types:
        A: ind1 from class 3, ind2 from class 3 → y_soft = 1.0        (confident & correct)
        B: ind1 from class 999, ind2 from class 3 or 5 → y_soft = 0.5 (uncertain & correct)
        C: ind1 from class 999, ind2 from class 3 or 5 → y_soft = 1.0 (confident & incorrect)
        D: ind1 from class 3, ind2 from class 3 → y_soft = 0.5        (uncertain & incorrect)
        E: ind1 from class 5, ind2 from class 3 → y_soft = 1.0        (confident & incorrect)
    """
    # Convert to numpy if needed
    if isinstance(y, torch.Tensor):
        if y.is_cuda:
            y = y.cpu()
        y = y.numpy()
    
    # Validate that dataset only contains labels 3, 5, 8, 999
    unique_labels = np.unique(y)
    expected_labels = {3, 5, 8, 999}
    if set(unique_labels) != expected_labels:
        raise ValueError(f"Dataset labels must be exactly {{3, 5, 8, 999}}, but got {set(unique_labels)}. "
                        f"This function is specifically designed for mnistfuse dataset.")
    
    # Validate cohort parameter
    valid_cohorts = ['A', 'B', 'C', 'D', 'E']
    if cohort not in valid_cohorts:
        raise ValueError(f"cohort must be one of {valid_cohorts}, but got '{cohort}'")
    
    # Validate synthetic_rate
    if not (0.0 <= synthetic_rate <= 1.0):
        raise ValueError(f"synthetic_rate must be in [0.0, 1.0], but got {synthetic_rate}")
    
    print(f"Generating synthetic constraints for mnistfuse dataset...")
    print(f"Cohort type: {cohort}")
    print(f"Synthetic rate: {synthetic_rate * 100:.1f}%")
    
    n_samples = len(y)
    sample_indices = np.arange(n_samples)
    
    # Get indices for each class
    indices_3 = sample_indices[y == 3]
    indices_5 = sample_indices[y == 5]
    indices_8 = sample_indices[y == 8]
    indices_999 = sample_indices[y == 999]
    indices_358 = sample_indices[(y == 3) | (y == 5) | (y == 8)]
    indices_35 = sample_indices[(y == 3) | (y == 5)]
    
    print(f"Sample distribution - Class 3: {len(indices_3)}, Class 5: {len(indices_5)}, "
          f"Class 8: {len(indices_8)}, Class 999: {len(indices_999)}")
    
    all_constraints = []
    seen_pairs = set()
    
    def generate_constraint_set(target_num):
        """Generate a constraint set with target_num constraints"""
        constraints = []
        
        # Calculate number of balanced and synthetic constraints
        n_synthetic = int(target_num * synthetic_rate)
        n_balanced = target_num - n_synthetic
        
        print(f"  Generating {n_balanced} balanced constraints and {n_synthetic} synthetic constraints...")
        
        # Generate balanced constraints from classes 3, 5, 8
        balanced_count = 0
        attempts = 0
        max_attempts = target_num * 100
        
        while balanced_count < n_balanced and attempts < max_attempts:
            attempts += 1
            # Randomly select two samples from classes 3, 5, 8
            sample_1 = np.random.choice(indices_358)
            sample_2 = np.random.choice(indices_358)
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                # y_soft = 1.0 if same class, 0.0 otherwise
                y_soft = 1.0 if y[pair[0]] == y[pair[1]] else 0.0
                is_special = 0  # 0 = regular constraint
                constraints.append((pair[0], pair[1], y_soft, is_special))
                balanced_count += 1
        
        if balanced_count < n_balanced:
            print(f"  Warning: Only generated {balanced_count}/{n_balanced} balanced constraints after {max_attempts} attempts")
        
        # Generate synthetic constraints based on cohort type
        synthetic_count = 0
        attempts = 0
        
        while synthetic_count < n_synthetic and attempts < max_attempts:
            attempts += 1
            
            # Generate pair based on cohort type
            if cohort == 'A':
                # ind1 from class 3, ind2 from class 3, y_soft = 1.0
                sample_1 = np.random.choice(indices_3)
                sample_2 = np.random.choice(indices_3)
                y_soft = 1.0
                
            elif cohort == 'B':
                # ind1 from class 999, ind2 from class 3 or 5, y_soft = 0.5
                sample_1 = np.random.choice(indices_999)
                sample_2 = np.random.choice(indices_35)
                y_soft = 0.5
                
            elif cohort == 'C':
                # ind1 from class 999, ind2 from class 3 or 5, y_soft = 1.0
                sample_1 = np.random.choice(indices_999)
                sample_2 = np.random.choice(indices_35)
                y_soft = 1.0
                
            elif cohort == 'D':
                # ind1 from class 3, ind2 from class 3, y_soft = 0.5
                sample_1 = np.random.choice(indices_3)
                sample_2 = np.random.choice(indices_3)
                y_soft = 0.5
                
            elif cohort == 'E':
                # ind1 from class 5, ind2 from class 3, y_soft = 1.0
                sample_1 = np.random.choice(indices_5)
                sample_2 = np.random.choice(indices_3)
                y_soft = 1.0
            
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                is_special = 1  # 1 = special/synthetic constraint
                constraints.append((pair[0], pair[1], y_soft, is_special))
                synthetic_count += 1
        
        if synthetic_count < n_synthetic:
            print(f"  Warning: Only generated {synthetic_count}/{n_synthetic} synthetic constraints after {max_attempts} attempts")
        
        return constraints
    
    # Generate orig_num original constraints
    print(f"Generating constraint set 1/{J} with {orig_num} constraints...")
    orig_constraints = generate_constraint_set(orig_num)
    all_constraints.append(orig_constraints)
    print(f"  Generated {len(orig_constraints)} constraints for set 1")
    
    # Generate extra constraints incrementally
    for j in range(2, J + 1):
        total_num = orig_num + (extra_num // (J - 1)) * (j - 1)
        print(f"Generating constraint set {j}/{J} with {total_num} constraints...")
        
        # We need to generate (total_num - len(orig_constraints)) new constraints
        new_constraints_needed = total_num - len(orig_constraints)
        new_constraints = []
        
        # Calculate balanced and synthetic for new constraints
        n_synthetic_new = int(new_constraints_needed * synthetic_rate)
        n_balanced_new = new_constraints_needed - n_synthetic_new
        
        print(f"  Generating {n_balanced_new} new balanced and {n_synthetic_new} new synthetic constraints...")
        
        # Generate new balanced constraints
        balanced_count = 0
        attempts = 0
        max_attempts = new_constraints_needed * 100
        
        while balanced_count < n_balanced_new and attempts < max_attempts:
            attempts += 1
            sample_1 = np.random.choice(indices_358)
            sample_2 = np.random.choice(indices_358)
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                y_soft = 1.0 if y[pair[0]] == y[pair[1]] else 0.0
                is_special = 0  # 0 = regular constraint
                new_constraints.append((pair[0], pair[1], y_soft, is_special))
                balanced_count += 1
        
        # Generate new synthetic constraints
        synthetic_count = 0
        attempts = 0
        
        while synthetic_count < n_synthetic_new and attempts < max_attempts:
            attempts += 1
            
            if cohort == 'A':
                sample_1 = np.random.choice(indices_3)
                sample_2 = np.random.choice(indices_3)
                y_soft = 1.0
            elif cohort == 'B':
                sample_1 = np.random.choice(indices_999)
                sample_2 = np.random.choice(indices_35)
                y_soft = 0.5
            elif cohort == 'C':
                sample_1 = np.random.choice(indices_999)
                sample_2 = np.random.choice(indices_35)
                y_soft = 1.0
            elif cohort == 'D':
                sample_1 = np.random.choice(indices_3)
                sample_2 = np.random.choice(indices_3)
                y_soft = 0.5
            elif cohort == 'E':
                sample_1 = np.random.choice(indices_5)
                sample_2 = np.random.choice(indices_3)
                y_soft = 1.0
            
            pair = (sample_1, sample_2) if sample_1 < sample_2 else (sample_2, sample_1)
            
            if pair not in seen_pairs and pair[0] != pair[1]:
                seen_pairs.add(pair)
                is_special = 1  # 1 = special/synthetic constraint
                new_constraints.append((pair[0], pair[1], y_soft, is_special))
                synthetic_count += 1
        
        # Combine original and new constraints
        this_constraints = orig_constraints + new_constraints
        all_constraints.append(this_constraints)
        print(f"  Generated {len(this_constraints)} total constraints for set {j}")
    
    # Save the constraint sets to files
    os.makedirs(consPath, exist_ok=True)
    for idx, constraints in enumerate(all_constraints, start=1):
        # Convert list of tuples to numpy structured array
        constraints_array = np.array(constraints, dtype=[('ind1', np.int32), 
                                                          ('ind2', np.int32), 
                                                          ('y_soft', np.float32),
                                                          ('is_special', np.int32)])
        np.savez(f'{consPath}/constraints_{idx}.npz', 
                 soft_constraints=constraints_array)
        
        # Count regular and special constraints
        n_regular = np.sum(constraints_array['is_special'] == 0)
        n_special = np.sum(constraints_array['is_special'] == 1)
        print(f"Saved constraint set {idx} to {consPath}/constraints_{idx}.npz with "
              f"{len(constraints)} constraints ({n_regular} regular, {n_special} special)")
    
    print(f"Successfully generated {len(all_constraints)} constraint sets with synthetic constraints (cohort {cohort}).")
#=================================================================================================
