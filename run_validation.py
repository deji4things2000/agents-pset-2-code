#!/usr/bin/env python3
"""
Validation script comparing LLM agents against Fehr & Fischbacher (2004) human data.
Run with: python3 run_validation.py [--quick] [--params PARAMS_FILE]
"""

import os
import json
import argparse
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import product

# Benchmark data from Fehr & Fischbacher (2004)
HUMAN_BENCHMARKS = {
    'cooperation_rate': {'mean': 0.65, 'std': 0.12, 'n': 120},
    'punishment_frequency': {'mean': 0.34, 'std': 0.08, 'n': 84},
    'free_rider_punishment': {'mean': 0.74, 'std': 0.10, 'n': 84}  # % of free-riders punished
}

def parse_args():
    parser = argparse.ArgumentParser(description='Run human validation experiment')
    parser.add_argument('--quick', action='store_true', help='Run with fewer agents/groups')
    parser.add_argument('--params', type=str, default='param_grid.json', 
                       help='JSON file with parameter grid')
    return parser.parse_args()

def create_param_grid(quick=False):
    """Create parameter grid for search."""
    if quick:
        # Minimal grid for testing
        grid = {
            'temperature': [0.5, 1.0],
            'prompt': ['neutral', 'norms'],
            'memory': [3],
            'persona_weight': [0.5]
        }
    else:
        # Full grid from experimental design
        grid = {
            'temperature': [0.1, 0.5, 1.0, 1.5, 2.0],
            'prompt': ['neutral', 'norms', 'emotional', 'identity'],
            'memory': [0, 3, 5, 10],
            'persona_weight': [0.0, 0.5, 1.0]
        }
    
    # Save grid
    with open('param_grid.json', 'w') as f:
        json.dump(grid, f, indent=2)
    return grid

def run_simulation(params, run_id, quick=False):
    """Run single simulation with given parameters."""
    output_dir = Path(f"outputs/validation/run_{run_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create temp config
    config = {
        'agent': {
            'temperature': params['temperature'],
            'system_prompt': params['prompt'],
            'memory_window': params['memory']
        },
        'population': {'persona_weight': params['persona_weight']},
        'simulation': {
            'public_goods': {
                'num_rounds': 10,
                'endowment': 20,
                'threshold': 40
            }
        }
    }
    
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Run population generation
    subprocess.run([
        'python3', 'generate_population.py',
        f'population.seed={run_id}',
        f'population.n={20 if quick else 100}'
    ], check=True, capture_output=True)
    
    # Run experiments
    subprocess.run([
        'python3', 'run_experiments.py',
        f'agent.temperature={params["temperature"]}',
        f'agent.system_prompt={params["prompt"]}',
        f'simulation.seed={run_id}',
        f'output.base_dir={output_dir}',
        f'simulation.public_goods.num_rounds=10',
        f'simulation.public_goods.endowment=20',
        f'simulation.public_goods.threshold=40',
        '--config-dir', 'conf'
    ], check=True, capture_output=True)
    
    # Run analysis
    subprocess.run([
        'python3', 'run_analysis.py',
        f'output.base_dir={output_dir}'
    ], check=True, capture_output=True)
    
    return output_dir

def compute_fidelity(sim_data):
    """Compute fidelity score compared to human benchmarks."""
    scores = []
    
    for metric, human in HUMAN_BENCHMARKS.items():
        if metric in sim_data:
            sim_mean = sim_data[metric]
            mse = (sim_mean - human['mean'])**2
            fidelity = 1 - (mse / (human['std']**2))
            scores.append(max(0, min(1, fidelity)))
    
    return np.mean(scores) if scores else 0

def extract_metrics(output_dir):
    """Extract key metrics from simulation output."""
    # Load step-level data
    steps_path = output_dir / 'tables' / 'simulation_steps.csv'
    if not steps_path.exists():
        return {}
    
    steps = pd.read_csv(steps_path)
    
    # Calculate cooperation rate
    coop_rate = len(steps[steps['round_total'] >= 40]) / len(steps) if len(steps) > 0 else 0
    
    # TODO: Extract punishment frequency (requires punishment data)
    # For now, placeholder
    punish_rate = 0.0
    
    return {
        'cooperation_rate': coop_rate,
        'punishment_frequency': punish_rate,
        'n_rounds': len(steps)
    }

def main():
    args = parse_args()
    
    print("\n" + "="*60)
    print("VALIDATION EXPERIMENT: Fehr & Fischbacher (2004) Replication")
    print("="*60)
    
    # Create parameter grid
    grid = create_param_grid(args.quick)
    param_list = list(product(*grid.values()))
    print(f"\nTesting {len(param_list)} parameter combinations")
    
    results = []
    best_fidelity = 0
    best_params = None
    
    for i, param_tuple in enumerate(param_list):
        params = dict(zip(grid.keys(), param_tuple))
        print(f"\n[{i+1}/{len(param_list)}] Testing: {params}")
        
        try:
            output_dir = run_simulation(params, i, args.quick)
            metrics = extract_metrics(output_dir)
            
            if metrics:
                fidelity = compute_fidelity(metrics)
                results.append({
                    **params,
                    'fidelity': fidelity,
                    **metrics
                })
                
                if fidelity > best_fidelity:
                    best_fidelity = fidelity
                    best_params = params
                    
                print(f"  Fidelity: {fidelity:.3f}")
        except Exception as e:
            print(f"  Failed: {e}")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('outputs/validation_results.csv', index=False)
    
    # Statistical test against human data
    if len(results_df) > 0:
        best_run = results_df.loc[results_df['fidelity'].idxmax()]
        t_stat, p_value = stats.ttest_1samp(
            results_df['cooperation_rate'].dropna(), 
            HUMAN_BENCHMARKS['cooperation_rate']['mean']
        )
        
        print("\n" + "="*60)
        print("VALIDATION RESULTS")
        print("="*60)
        print(f"Best fidelity: {best_fidelity:.3f}")
        print(f"Best parameters: {best_params}")
        print(f"\nT-test vs human benchmark:")
        print(f"  t({len(results_df)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
        print(f"\nResults saved to: outputs/validation_results.csv")
    
    print("\n✅ Validation complete!")

if __name__ == "__main__":
    main()