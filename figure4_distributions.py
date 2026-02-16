"""
Figure 4: Distribution plots comparing returns before and after change-points
Shows probability density functions (PDF) overlaid for before/after periods
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'Data.csv'
CHANGEPOINTS_FILE = 'changepoints_summary.csv'
OUTPUT_DIR = 'figures/'
SAVE_FIGURES = True

# All 8 indices
INDICES = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance', 
           'Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

def load_and_prepare_data(filepath):
    """Load data and calculate log-returns"""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate log-returns
    for col in INDICES:
        if col in df.columns:
            df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
    
    df = df.dropna().reset_index(drop=True)
    print(f"Data loaded: {len(df)} observations\n")
    
    return df

def load_changepoints(filepath):
    """Load change-point information from CSV"""
    try:
        df_cp = pd.read_csv(filepath)
        changepoints_dict = {}
        
        for _, row in df_cp.iterrows():
            changepoints_dict[row['Index']] = {
                'index': int(row['Changepoint_Index']),
                'date': pd.to_datetime(row['Changepoint_Date'])
            }
        
        print(f"Loaded change-points for {len(changepoints_dict)} indices\n")
        return changepoints_dict
    
    except FileNotFoundError:
        print(f"Warning: {filepath} not found. Run figure2_changepoint.py first!")
        return None

def plot_distribution_single(df, index_name, changepoint_idx, save_fig=False):
    """Plot distribution for single index comparing before/after change-point"""
    
    log_return_col = f'{index_name}_log_return'
    data = df[log_return_col].values
    
    # Split data at change-point
    before_cp = data[:changepoint_idx]
    after_cp = data[changepoint_idx:]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot distributions using KDE (Kernel Density Estimation)
    # Before change-point
    before_cp_clean = before_cp[~np.isnan(before_cp)]
    sns.kdeplot(data=before_cp_clean, ax=ax, linewidth=2.5, 
                label='Before change-point', color='blue', alpha=0.7)
    
    # After change-point
    after_cp_clean = after_cp[~np.isnan(after_cp)]
    sns.kdeplot(data=after_cp_clean, ax=ax, linewidth=2.5, 
                label='After change-point', color='red', linestyle='--', alpha=0.7)
    
    # Add vertical line at zero
    ax.axvline(x=0, color='black', linestyle=':', linewidth=1.5, alpha=0.5)
    
    # Labels and title
    ax.set_xlabel('Log-returns', fontsize=12, fontweight='bold')
    ax.set_ylabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title(f'{index_name} Log-returns Distribution', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # Add statistics
    stats_text = (f"Before CP: μ={np.mean(before_cp_clean):.5f}, σ={np.std(before_cp_clean, ddof=1):.5f}\n"
                  f"After CP:  μ={np.mean(after_cp_clean):.5f}, σ={np.std(after_cp_clean, ddof=1):.5f}")
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure4_{index_name.replace(" ", "_")}_distribution.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    plt.show(block=False)
    plt.pause(0.5)

def plot_all_distributions_grid(df, changepoints_dict, save_fig=False):
    """Create grid of distribution plots for all indices"""
    
    print("\n" + "="*80)
    print("Creating combined distribution plots figure...")
    print("="*80)
    
    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()
    
    for idx, index_name in enumerate(INDICES):
        print(f"\n[{idx+1}/8] Plotting {index_name}...")
        
        if index_name not in changepoints_dict:
            print(f"  Warning: No change-point found for {index_name}")
            continue
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found")
            continue
        
        data = df[log_return_col].values
        changepoint_idx = changepoints_dict[index_name]['index']
        
        # Split data
        before_cp = data[:changepoint_idx]
        after_cp = data[changepoint_idx:]
        
        # Clean data
        before_cp_clean = before_cp[~np.isnan(before_cp)]
        after_cp_clean = after_cp[~np.isnan(after_cp)]
        
        # Plot distributions
        try:
            # Before change-point (blue solid line)
            sns.kdeplot(data=before_cp_clean, ax=axes[idx], linewidth=2,
                       label='Before change-point', color='blue', alpha=0.7)
            
            # After change-point (red dashed line)
            sns.kdeplot(data=after_cp_clean, ax=axes[idx], linewidth=2,
                       label='After change-point', color='red', 
                       linestyle='--', alpha=0.7)
            
            # Vertical line at zero
            axes[idx].axvline(x=0, color='black', linestyle=':', linewidth=1, alpha=0.5)
            
            # Labels
            axes[idx].set_xlabel('Log-returns', fontsize=8, fontweight='bold')
            axes[idx].set_ylabel('Probability', fontsize=8, fontweight='bold')
            axes[idx].set_title(f'({chr(97+idx)}) {index_name} log-returns', 
                               fontsize=10, fontweight='bold')
            axes[idx].legend(loc='upper right', fontsize=7, framealpha=0.9)
            axes[idx].grid(True, alpha=0.3)
            
            # Calculate statistics
            mean_before = np.mean(before_cp_clean)
            std_before = np.std(before_cp_clean, ddof=1)
            mean_after = np.mean(after_cp_clean)
            std_after = np.std(after_cp_clean, ddof=1)
            
            print(f"  Before CP: μ={mean_before:.5f}, σ={std_before:.5f}")
            print(f"  After CP:  μ={mean_after:.5f}, σ={std_after:.5f}")
            
            # Test for distribution change (Kolmogorov-Smirnov test)
            ks_stat, ks_pval = stats.ks_2samp(before_cp_clean, after_cp_clean)
            print(f"  KS test: stat={ks_stat:.4f}, p-value={ks_pval:.4e}")
            
        except Exception as e:
            print(f"  Error plotting distribution: {e}")
            continue
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure4_All_Distributions.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n{'='*80}")
        print(f"Saved: {filename}")
        print(f"{'='*80}")
    
    plt.show(block=False)
    plt.pause(2)

def test_distribution_changes(df, changepoints_dict):
    """Statistical tests for distribution changes"""
    
    print("\n" + "="*120)
    print("STATISTICAL TESTS FOR DISTRIBUTION CHANGES")
    print("="*120)
    print(f"{'Index':<20} {'KS Statistic':<15} {'KS p-value':<15} {'T-test p-value':<15} {'Levene p-value':<15} {'Significant?':<15}")
    print("-"*120)
    
    for index_name in INDICES:
        if index_name not in changepoints_dict:
            continue
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            continue
        
        data = df[log_return_col].values
        changepoint_idx = changepoints_dict[index_name]['index']
        
        before_cp = data[:changepoint_idx]
        after_cp = data[changepoint_idx:]
        
        # Clean data
        before_cp_clean = before_cp[~np.isnan(before_cp)]
        after_cp_clean = after_cp[~np.isnan(after_cp)]
        
        # Kolmogorov-Smirnov test (tests if distributions are different)
        ks_stat, ks_pval = stats.ks_2samp(before_cp_clean, after_cp_clean)
        
        # T-test (tests if means are different)
        t_stat, t_pval = stats.ttest_ind(before_cp_clean, after_cp_clean)
        
        # Levene test (tests if variances are different)
        levene_stat, levene_pval = stats.levene(before_cp_clean, after_cp_clean)
        
        # Check significance at 5% level
        significant = "Yes" if (ks_pval < 0.05 or t_pval < 0.05 or levene_pval < 0.05) else "No"
        
        print(f"{index_name:<20} {ks_stat:<15.4f} {ks_pval:<15.4e} "
              f"{t_pval:<15.4e} {levene_pval:<15.4e} {significant:<15}")
    
    print("="*120)
    print("\nInterpretation:")
    print("- KS test: Tests if the overall distributions are different")
    print("- T-test: Tests if the means are different")
    print("- Levene test: Tests if the variances (volatility) are different")
    print("- p-value < 0.05 indicates significant difference at 95% confidence level")

def main():
    print("="*80)
    print("FIGURE 4: Distribution Analysis (Before vs After Change-Points)")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Load change-points
    changepoints_dict = load_changepoints(CHANGEPOINTS_FILE)
    
    if changepoints_dict is None:
        print("\nERROR: Cannot proceed without change-points.")
        print("Please run figure2_changepoint.py first to generate changepoints_summary.csv")
        return
    
    # Create combined distribution plots
    plot_all_distributions_grid(df, changepoints_dict, save_fig=SAVE_FIGURES)
    
    # Statistical tests
    test_distribution_changes(df, changepoints_dict)
    
    # Optional: Generate individual plots
    generate_individual = input("\nGenerate individual distribution plots for each index? (y/n): ").lower()
    if generate_individual == 'y':
        for index_name in INDICES:
            if index_name in changepoints_dict:
                print(f"\nPlotting {index_name}...")
                plot_distribution_single(df, index_name, 
                                       changepoints_dict[index_name]['index'],
                                       save_fig=SAVE_FIGURES)
    
    print("\n" + "="*80)
    print("Figure 4 generation complete!")
    print("="*80)
    
    plt.show()

if __name__ == "__main__":
    main()
