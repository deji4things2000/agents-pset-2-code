#!/usr/bin/env python3
"""
Run ONLY the norms intervention and compare with existing baseline.
"""

import subprocess
import pandas as pd
from pathlib import Path
import shutil

# Configuration
BASELINE_DIR = Path("outputs/results")  # Your existing results from Part II
INTERVENTION_NAME = "norms"
SEED = 42

def run_norms_intervention():
    """Run the norms intervention."""
    print("\n" + "="*60)
    print(f"Running NORMS intervention (this may take a while...)")
    print("="*60)
    
    # Create output directory with timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/norms_intervention_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Generate population (reuse existing? or generate new?)
    print("\n[1/3] Generating population...")
    subprocess.run([
        "python3", "generate_population.py",
        f"population.seed={SEED}"
    ], check=True)
    
    # Step 2: Run experiments with norms prompt
    print("\n[2/3] Running experiments with norms prompt...")
    subprocess.run([
        "python3", "run_experiments.py",
        "agent=norms",
        f"simulation.seed={SEED}",
        f"output.base_dir={output_dir}"
    ], check=True)
    
    # Step 3: Run analysis
    print("\n[3/3] Running analysis...")
    subprocess.run([
        "python3", "run_analysis.py",
        f"output.base_dir={output_dir}"
    ], check=True)
    
    print(f"\n✅ Norms intervention complete!")
    print(f"Results saved to: {output_dir}")
    return output_dir

def compare_with_baseline(intervention_dir):
    """Compare norms intervention with existing baseline."""
    
    print("\n" + "="*60)
    print("COMPARING NORMS INTERVENTION WITH BASELINE")
    print("="*60)
    
    # Load baseline data
    baseline_path = BASELINE_DIR / "tables" / "condition_comparison.csv"
    if not baseline_path.exists():
        print(f"❌ Baseline not found at {baseline_path}")
        return None
    
    baseline = pd.read_csv(baseline_path)
    print(f"✅ Loaded baseline from {baseline_path}")
    
    # Load intervention data
    intervention_path = intervention_dir / "tables" / "condition_comparison.csv"
    intervention = pd.read_csv(intervention_path)
    print(f"✅ Loaded intervention from {intervention_path}")
    
    # Merge for comparison
    comparison = baseline.merge(
        intervention,
        on=["scenario", "context_condition"],
        suffixes=("_baseline", "_intervention")
    )
    
    # Calculate percent changes for key metrics
    for metric in ["action_mean", "coop_mean", "fairness_mean", "welfare_mean"]:
        baseline_col = f"{metric}_baseline"
        intervention_col = f"{metric}_intervention"
        comparison[f"{metric}_pct_change"] = (
            (comparison[intervention_col] - comparison[baseline_col]) / 
            comparison[baseline_col] * 100
        )
    
    # Save comparison
    comparison_path = intervention_dir / "comparison_with_baseline.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"✅ Comparison saved to {comparison_path}")
    
    # Print summary table
    print("\n" + "-"*60)
    print("SUMMARY: NORMS INTERVENTION vs BASELINE")
    print("-"*60)
    
    summary = comparison[["scenario", "context_condition", 
                         "coop_mean_pct_change", "fairness_mean_pct_change",
                         "welfare_mean_pct_change"]]
    print(summary.to_string())
    
    return comparison

def extract_transcript_evidence(intervention_dir):
    """Extract quotes showing the norms mechanism."""
    
    dialogue_path = intervention_dir / "tables" / "dialogue_samples.csv"
    if not dialogue_path.exists():
        print("❌ No dialogue samples found")
        return
    
    dialogue = pd.read_csv(dialogue_path)
    
    # Focus on BFI Only agents in early rounds
    evidence = dialogue[
        (dialogue["context_condition"] == "bfi_only") & 
        (dialogue["round"] <= 2)
    ].head(10)
    
    evidence_path = intervention_dir / "norms_mechanism_evidence.csv"
    evidence.to_csv(evidence_path, index=False)
    
    print("\n" + "-"*60)
    print("SAMPLE TRANSCRIPTS SHOWING NORMS MECHANISM")
    print("-"*60)
    
    for _, row in evidence.iterrows():
        print(f"\nAgent: {row['agent_id']} | Round: {row['round']} | Scenario: {row['scenario']}")
        print(f"Action text: {row['action_text'][:150]}...")
    
    return evidence

if __name__ == "__main__":
    # Run the norms intervention
    intervention_dir = run_norms_intervention()
    
    # Compare with baseline
    if intervention_dir:
        comparison = compare_with_baseline(intervention_dir)
        
        # Extract transcript evidence
        extract_transcript_evidence(intervention_dir)
        
        print("\n" + "="*60)
        print("✅ All done! Now you can write up Problem 6 using:")
        print(f"   - Baseline data: {BASELINE_DIR}/tables/condition_comparison.csv")
        print(f"   - Intervention data: {intervention_dir}/tables/condition_comparison.csv")
        print(f"   - Comparison table: {intervention_dir}/comparison_with_baseline.csv")
        print(f"   - Transcript evidence: {intervention_dir}/norms_mechanism_evidence.csv")
        print("="*60)
