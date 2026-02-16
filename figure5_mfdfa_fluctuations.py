"""
Figure 5: MF-DFA Fluctuation Analysis
Plots q-order fluctuations F_q(s) vs scale s before and after change-points
Similar to Figures 5 and 6 in reference paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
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

# MF-DFA parameters
Q_VALUES = [-5, -3, -1, 0, 1, 3, 5]  # Different q orders
MIN_SCALE = 16
MAX_SCALE = None  # Will be set based on data length
POLYNOMIAL_ORDER = 1  # Linear detrending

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
    """Load change-point information"""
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

def mfdfa(data, scales, q_values, m=1):
    """
    Multifractal Detrended Fluctuation Analysis
    
    Parameters:
    -----------
    data : array
        Time series data
    scales : array
        Scales to analyze
    q_values : array
        q-order moments
    m : int
        Polynomial order for detrending
    
    Returns:
    --------
    Fq : dict
        Fluctuation functions for each q
    """
    
    N = len(data)
    
    # Step 1: Calculate profile (cumulative sum)
    Y = np.cumsum(data - np.mean(data))
    
    # Dictionary to store results
    Fq = {q: [] for q in q_values}
    
    # Step 2: For each scale
    for s in scales:
        # Number of segments
        Ns = int(N / s)
        
        # Calculate local trends for each segment
        variance = []
        
        # Forward direction
        for v in range(Ns):
            start = v * s
            end = start + s
            
            # Get segment
            segment = Y[start:end]
            x = np.arange(len(segment))
            
            # Fit polynomial
            coeffs = np.polyfit(x, segment, m)
            fit = np.polyval(coeffs, x)
            
            # Calculate variance
            var = np.mean((segment - fit) ** 2)
            variance.append(var)
        
        # Backward direction (to use all data)
        for v in range(Ns):
            start = N - (v + 1) * s
            end = start + s
            
            segment = Y[start:end]
            x = np.arange(len(segment))
            
            coeffs = np.polyfit(x, segment, m)
            fit = np.polyval(coeffs, x)
            
            var = np.mean((segment - fit) ** 2)
            variance.append(var)
        
        variance = np.array(variance)
        
        # Step 3: Calculate q-order fluctuation function
        for q in q_values:
            if q == 0:
                # Special case: q=0 uses logarithmic averaging
                Fq_s = np.exp(0.5 * np.mean(np.log(variance + 1e-10)))
            else:
                # General case
                Fq_s = np.mean(variance ** (q / 2.0)) ** (1.0 / q)
            
            Fq[q].append(Fq_s)
    
    # Convert to arrays
    for q in q_values:
        Fq[q] = np.array(Fq[q])
    
    return Fq

def generate_scales(data_length, min_scale=16, max_scale=None):
    """Generate logarithmically spaced scales"""
    
    if max_scale is None:
        max_scale = data_length // 4
    
    # Logarithmically spaced scales
    num_scales = 20
    scales = np.unique(np.logspace(np.log10(min_scale), 
                                   np.log10(max_scale), 
                                   num_scales).astype(int))
    
    return scales

def plot_mfdfa_single(data_before, data_after, index_name, q_values, save_fig=False):
    """Plot MF-DFA for single index (before and after change-point)"""
    
    # Generate scales
    scales_before = generate_scales(len(data_before), MIN_SCALE)
    scales_after = generate_scales(len(data_after), MIN_SCALE)
    
    # Perform MF-DFA
    print(f"    Running MF-DFA before change-point...")
    Fq_before = mfdfa(data_before, scales_before, q_values, m=POLYNOMIAL_ORDER)
    
    print(f"    Running MF-DFA after change-point...")
    Fq_after = mfdfa(data_after, scales_after, q_values, m=POLYNOMIAL_ORDER)
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Color map for different q values
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(q_values)))
    
    # Plot before change-point
    for i, q in enumerate(q_values):
        axes[0].loglog(scales_before, Fq_before[q], 'o-', 
                      color=colors[i], linewidth=2, markersize=6,
                      label=f'q={q}', alpha=0.8)
    
    axes[0].set_xlabel('scale (segment sample size)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('F_q', fontsize=12, fontweight='bold')
    axes[0].set_title(f'{index_name} before change-point', fontsize=13, fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=10)
    axes[0].grid(True, alpha=0.3, which='both')
    
    # Plot after change-point
    for i, q in enumerate(q_values):
        axes[1].loglog(scales_after, Fq_after[q], 'o-', 
                      color=colors[i], linewidth=2, markersize=6,
                      label=f'q={q}', alpha=0.8)
    
    axes[1].set_xlabel('scale (segment sample size)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('F_q', fontsize=12, fontweight='bold')
    axes[1].set_title(f'{index_name} after change-point', fontsize=13, fontweight='bold')
    axes[1].legend(loc='upper left', fontsize=10)
    axes[1].grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure5_{index_name.replace(" ", "_")}_MFDFA.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"    Saved: {filename}")
    
    plt.show(block=False)
    plt.pause(0.5)

def plot_mfdfa_grid_4indices(df, changepoints_dict, indices_subset, save_fig=False, fig_num=5):
    """Plot MF-DFA for 4 indices in a 4x2 grid"""
    
    print(f"\n{'='*80}")
    print(f"Creating Figure {fig_num}: MF-DFA Fluctuation Plots")
    print(f"{'='*80}")
    
    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(Q_VALUES)))
    
    for idx, index_name in enumerate(indices_subset):
        print(f"\n[{idx+1}/4] Processing {index_name}...")
        
        if index_name not in changepoints_dict:
            print(f"  Warning: No change-point for {index_name}")
            continue
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found")
            continue
        
        # Get data
        data = df[log_return_col].values
        changepoint_idx = changepoints_dict[index_name]['index']
        
        # Split data
        data_before = data[:changepoint_idx]
        data_after = data[changepoint_idx:]
        
        # Clean data
        data_before = data_before[~np.isnan(data_before)]
        data_after = data_after[~np.isnan(data_after)]
        
        # Generate scales
        scales_before = generate_scales(len(data_before), MIN_SCALE)
        scales_after = generate_scales(len(data_after), MIN_SCALE)
        
        # MF-DFA
        print(f"    Running MF-DFA...")
        try:
            Fq_before = mfdfa(data_before, scales_before, Q_VALUES, m=POLYNOMIAL_ORDER)
            Fq_after = mfdfa(data_after, scales_after, Q_VALUES, m=POLYNOMIAL_ORDER)
            
            # Plot before (left column)
            for i, q in enumerate(Q_VALUES):
                axes[idx, 0].loglog(scales_before, Fq_before[q], 'o-',
                                   color=colors[i], linewidth=1.5, markersize=4,
                                   label=f'q={q}', alpha=0.8)
            
            axes[idx, 0].set_xlabel('scale (segment sample size)', fontsize=9, fontweight='bold')
            axes[idx, 0].set_ylabel('F_q', fontsize=9, fontweight='bold')
            axes[idx, 0].set_title(f'({chr(97+idx*2)}) {index_name} before change-point', 
                                  fontsize=10, fontweight='bold')
            axes[idx, 0].legend(loc='upper left', fontsize=7, ncol=2)
            axes[idx, 0].grid(True, alpha=0.3, which='both')
            
            # Plot after (right column)
            for i, q in enumerate(Q_VALUES):
                axes[idx, 1].loglog(scales_after, Fq_after[q], 'o-',
                                   color=colors[i], linewidth=1.5, markersize=4,
                                   label=f'q={q}', alpha=0.8)
            
            axes[idx, 1].set_xlabel('scale (segment sample size)', fontsize=9, fontweight='bold')
            axes[idx, 1].set_ylabel('F_q', fontsize=9, fontweight='bold')
            axes[idx, 1].set_title(f'({chr(98+idx*2)}) {index_name} after change-point', 
                                  fontsize=10, fontweight='bold')
            axes[idx, 1].legend(loc='upper left', fontsize=7, ncol=2)
            axes[idx, 1].grid(True, alpha=0.3, which='both')
            
            print(f"    ✓ Plotted successfully")
            
        except Exception as e:
            print(f"    ✗ Error: {e}")
            continue
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure{fig_num}_MFDFA_Fluctuations.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n{'='*80}")
        print(f"Saved: {filename}")
        print(f"{'='*80}")
    
    plt.show(block=False)
    plt.pause(2)

def main():
    print("="*80)
    print("FIGURE 5: MF-DFA FLUCTUATION ANALYSIS")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Load change-points
    changepoints_dict = load_changepoints(CHANGEPOINTS_FILE)
    
    if changepoints_dict is None:
        print("\nERROR: Cannot proceed without change-points.")
        return
    
    # Create Figure 5 for first 4 indices
    indices_fig5 = INDICES[:4]
    plot_mfdfa_grid_4indices(df, changepoints_dict, indices_fig5, save_fig=SAVE_FIGURES, fig_num=5)
    
    # Create Figure 6 for remaining 4 indices
    if len(INDICES) > 4:
        print("\n" + "="*80)
        print("Creating Figure 6 for remaining indices...")
        print("="*80)
        indices_fig6 = INDICES[4:]
        plot_mfdfa_grid_4indices(df, changepoints_dict, indices_fig6, save_fig=SAVE_FIGURES, fig_num=6)
    
    print("\n" + "="*80)
    print("Figure 5 (and 6) generation complete!")
    print("="*80)
    
    plt.show()

if __name__ == "__main__":
    main()
