"""
Figure 3: Box-plots comparing returns before and after change-points
Shows distribution changes across the structural break
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
sns.set_palette("Set2")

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

def calculate_statistics(data):
    """Calculate statistics for a data segment"""
    return {
        'mean': np.mean(data),
        'std': np.std(data, ddof=1),
        'median': np.median(data),
        'q1': np.percentile(data, 25),
        'q3': np.percentile(data, 75),
        'min': np.min(data),
        'max': np.max(data),
        'count': len(data)
    }

def plot_boxplots_single(df, index_name, changepoint_idx, save_fig=False):
    """Create box-plot for single index comparing before/after change-point"""
    
    log_return_col = f'{index_name}_log_return'
    data = df[log_return_col].values
    
    # Split data at change-point
    before_cp = data[:changepoint_idx]
    after_cp = data[changepoint_idx:]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create box-plot
    box_data = [before_cp * 100, after_cp * 100]  # Convert to percentage
    positions = [1, 2]
    
    bp = ax.boxplot(box_data, positions=positions, widths=0.6,
                    patch_artist=True,
                    showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='red', markersize=8),
                    boxprops=dict(facecolor='lightblue', edgecolor='blue', linewidth=1.5),
                    whiskerprops=dict(color='blue', linewidth=1.5),
                    capprops=dict(color='blue', linewidth=1.5),
                    medianprops=dict(color='darkred', linewidth=2))
    
    # Labels
    ax.set_xticklabels(['Before change-point', 'After change-point'], fontsize=11, fontweight='bold')
    ax.set_ylabel(f'{index_name} returns (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'{index_name} Returns: Before vs After Change-Point', fontsize=13, fontweight='bold')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add statistics
    stats_before = calculate_statistics(before_cp * 100)
    stats_after = calculate_statistics(after_cp * 100)
    
    stats_text = (f"Before CP: μ={stats_before['mean']:.3f}%, σ={stats_before['std']:.3f}%, n={stats_before['count']}\n"
                  f"After CP:  μ={stats_after['mean']:.3f}%, σ={stats_after['std']:.3f}%, n={stats_after['count']}")
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure3_{index_name.replace(" ", "_")}_boxplot.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
    
    plt.show(block=False)
    plt.pause(0.5)

def plot_all_boxplots_grid(df, changepoints_dict, save_fig=False):
    """Create grid of box-plots for all indices"""
    
    print("\n" + "="*80)
    print("Creating combined box-plots figure...")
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
        before_cp = data[:changepoint_idx] * 100  # Convert to percentage
        after_cp = data[changepoint_idx:] * 100
        
        # Create box-plot
        box_data = [before_cp, after_cp]
        bp = axes[idx].boxplot(box_data, positions=[1, 2], widths=0.5,
                               patch_artist=True,
                               showmeans=True,
                               meanprops=dict(marker='D', markerfacecolor='red', markersize=6),
                               boxprops=dict(facecolor='lightblue', edgecolor='blue', linewidth=1.2),
                               whiskerprops=dict(color='blue', linewidth=1.2),
                               capprops=dict(color='blue', linewidth=1.2),
                               medianprops=dict(color='darkred', linewidth=1.5))
        
        # Labels
        axes[idx].set_xticklabels(['Before change-point', 'After change-point'], 
                                   fontsize=8, fontweight='bold')
        axes[idx].set_ylabel(f'{index_name} returns (%)', fontsize=9, fontweight='bold')
        axes[idx].set_title(f'({chr(97+idx)}) {index_name} returns', fontsize=10, fontweight='bold')
        axes[idx].axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Calculate and display statistics
        stats_before = calculate_statistics(before_cp)
        stats_after = calculate_statistics(after_cp)
        
        # Compare volatility
        vol_change = ((stats_after['std'] - stats_before['std']) / stats_before['std']) * 100
        
        print(f"  Before CP: μ={stats_before['mean']:.3f}%, σ={stats_before['std']:.3f}%")
        print(f"  After CP:  μ={stats_after['mean']:.3f}%, σ={stats_after['std']:.3f}%")
        print(f"  Volatility change: {vol_change:+.1f}%")
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure3_All_Boxplots.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n{'='*80}")
        print(f"Saved: {filename}")
        print(f"{'='*80}")
    
    plt.show(block=False)
    plt.pause(2)

def print_statistics_table(df, changepoints_dict):
    """Print comprehensive statistics table"""
    
    print("\n" + "="*120)
    print("STATISTICS COMPARISON: BEFORE vs AFTER CHANGE-POINT")
    print("="*120)
    print(f"{'Index':<20} {'Period':<15} {'Mean(%)':<12} {'Std(%)':<12} {'Median(%)':<12} {'IQR(%)':<12} {'N':<8}")
    print("-"*120)
    
    for index_name in INDICES:
        if index_name not in changepoints_dict:
            continue
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            continue
        
        data = df[log_return_col].values * 100  # Convert to percentage
        changepoint_idx = changepoints_dict[index_name]['index']
        
        before_cp = data[:changepoint_idx]
        after_cp = data[changepoint_idx:]
        
        stats_before = calculate_statistics(before_cp)
        stats_after = calculate_statistics(after_cp)
        
        iqr_before = stats_before['q3'] - stats_before['q1']
        iqr_after = stats_after['q3'] - stats_after['q1']
        
        print(f"{index_name:<20} {'Before':<15} "
              f"{stats_before['mean']:<12.4f} {stats_before['std']:<12.4f} "
              f"{stats_before['median']:<12.4f} {iqr_before:<12.4f} {stats_before['count']:<8}")
        
        print(f"{'':<20} {'After':<15} "
              f"{stats_after['mean']:<12.4f} {stats_after['std']:<12.4f} "
              f"{stats_after['median']:<12.4f} {iqr_after:<12.4f} {stats_after['count']:<8}")
        
        print("-"*120)
    
    print("="*120)

def main():
    print("="*80)
    print("FIGURE 3: Box-plots Analysis (Before vs After Change-Points)")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Load change-points
    changepoints_dict = load_changepoints(CHANGEPOINTS_FILE)
    
    if changepoints_dict is None:
        print("\nERROR: Cannot proceed without change-points.")
        print("Please run figure2_changepoint.py first to generate changepoints_summary.csv")
        return
    
    # Create combined box-plots
    plot_all_boxplots_grid(df, changepoints_dict, save_fig=SAVE_FIGURES)
    
    # Print statistics table
    print_statistics_table(df, changepoints_dict)
    
    # Optional: Generate individual plots
    generate_individual = input("\nGenerate individual box-plots for each index? (y/n): ").lower()
    if generate_individual == 'y':
        for index_name in INDICES:
            if index_name in changepoints_dict:
                print(f"\nPlotting {index_name}...")
                plot_boxplots_single(df, index_name, 
                                    changepoints_dict[index_name]['index'],
                                    save_fig=SAVE_FIGURES)
    
    print("\n" + "="*80)
    print("Figure 3 generation complete!")
    print("="*80)
    
    plt.show()

if __name__ == "__main__":
    main()