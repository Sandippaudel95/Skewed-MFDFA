"""
Figure 1: Level and Log-Returns Time Series
Creates plots showing raw index values and their log-returns for all 8 indices
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configuration
DATA_FILE = 'Data.csv'
OUTPUT_DIR = 'figures/'
SAVE_FIGURES = True

# All 8 indices
INDICES = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance', 
           'Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def load_and_prepare_data(filepath):
    """Load data and calculate log-returns"""
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    print(f"Data loaded: {len(df)} observations")
    print(f"Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
    
    # Calculate log-returns
    for col in INDICES:
        df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
    
    # Remove first row with NaN
    df = df.dropna().reset_index(drop=True)
    
    return df

def plot_single_index(df, index_name, save_fig=False):
    """Plot level and log-returns for a single index"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: Index Level
    axes[0].plot(df['Date'], df[index_name], color='blue', linewidth=1)
    axes[0].set_ylabel(f'{index_name}', fontsize=11, fontweight='bold')
    axes[0].set_title(f'(a) {index_name}', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Log-returns
    log_return_col = f'{index_name}_log_return'
    axes[1].plot(df['Date'], df[log_return_col], color='red', linewidth=0.8)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    axes[1].set_ylabel(f'{index_name} log-returns', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Date', fontsize=11, fontweight='bold')
    axes[1].set_title(f'(b) {index_name} log-returns', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(f'{OUTPUT_DIR}Figure1_{index_name.replace(" ", "_")}.png', 
                    dpi=300, bbox_inches='tight')
        print(f"Saved: Figure1_{index_name.replace(' ', '_')}.png")
    
    plt.show()
    plt.close()

def plot_all_indices_grid(df, save_fig=False):
    """Plot all 8 indices in a 4x4 grid (level on left, log-returns on right)"""
    fig, axes = plt.subplots(8, 2, figsize=(16, 24))
    
    for i, index_name in enumerate(INDICES):
        log_return_col = f'{index_name}_log_return'
        
        # Left column: Index Level
        axes[i, 0].plot(df['Date'], df[index_name], color='blue', linewidth=0.8)
        axes[i, 0].set_ylabel(index_name, fontsize=9, fontweight='bold')
        axes[i, 0].set_title(f'({chr(97+i*2)}) {index_name}', fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        axes[i, 0].tick_params(axis='x', rotation=45, labelsize=7)
        
        # Right column: Log-returns
        axes[i, 1].plot(df['Date'], df[log_return_col], color='red', linewidth=0.6)
        axes[i, 1].axhline(y=0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
        axes[i, 1].set_ylabel(f'{index_name} returns', fontsize=9, fontweight='bold')
        axes[i, 1].set_title(f'({chr(98+i*2)}) {index_name} log-returns', fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
        axes[i, 1].tick_params(axis='x', rotation=45, labelsize=7)
    
    axes[-1, 0].set_xlabel('Date', fontsize=10, fontweight='bold')
    axes[-1, 1].set_xlabel('Date', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(f'{OUTPUT_DIR}Figure1_All_Indices.png', dpi=300, bbox_inches='tight')
        print(f"Saved: Figure1_All_Indices.png")
    
    plt.show()
    plt.close()

def main():
    print("="*80)
    print("FIGURE 1: Time Series and Log-Returns Analysis")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Plot all indices in one figure
    print("\nGenerating combined figure for all 8 indices...")
    plot_all_indices_grid(df, save_fig=SAVE_FIGURES)
    
    # Optional: Generate individual plots for each index
    generate_individual = input("\nGenerate individual plots for each index? (y/n): ").lower()
    if generate_individual == 'y':
        for index_name in INDICES:
            print(f"\nPlotting {index_name}...")
            plot_single_index(df, index_name, save_fig=SAVE_FIGURES)
    
    print("\n" + "="*80)
    print("Figure 1 generation complete!")
    print("="*80)

if __name__ == "__main__":
    main()
