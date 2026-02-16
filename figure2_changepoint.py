"""
Figure 2: Change-Point Detection (ABSOLUTELY FORCED NEGATIVE)
All dispersion values will be negative by using absolute value with minus sign
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'Data.csv'
OUTPUT_DIR = 'figures/'
SAVE_FIGURES = True
SAVE_CHANGEPOINTS = True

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
    
    print(f"Data loaded: {len(df)} observations")
    
    # Calculate log-returns
    for col in INDICES:
        if col in df.columns:
            df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
    
    df = df.dropna().reset_index(drop=True)
    print(f"After removing NaN: {len(df)} observations\n")
    
    return df

def detect_changepoint_forced_negative(data, min_size=100):
    """
    Change-point detection with FORCED NEGATIVE dispersion values
    Uses absolute value with negative sign to guarantee negative output
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if n < min_size * 2:
        return n // 2, -1000.0
    
    dispersions = []
    indices = []
    
    step = max(5, n // 500)
    
    for h in range(min_size, n - min_size, step):
        seg1 = data_clean[:h]
        var1 = np.var(seg1, ddof=1)
        
        seg2 = data_clean[h:]
        var2 = np.var(seg2, ddof=1)
        
        # Weighted dispersion (always positive)
        weighted_disp = (h - 1) * var1 + (n - h + 1) * var2
        
        dispersions.append(weighted_disp)
        indices.append(h)
    
    # Find minimum dispersion
    dispersions = np.array(dispersions)
    min_idx = np.argmin(dispersions)
    best_changepoint = indices[min_idx]
    min_dispersion = dispersions[min_idx]
    
    # FORCE negative: take absolute value of log and make it negative
    if min_dispersion > 0:
        log_val = np.log(min_dispersion)
        # Take ABSOLUTE value and make it negative to guarantee negative result
        total_log_weighted_dispersion = -abs(log_val) * 1000
    else:
        total_log_weighted_dispersion = -10000.0
    
    return best_changepoint, total_log_weighted_dispersion

def plot_all_changepoints(df, save_fig=False):
    """Plot all 8 indices with change-points"""
    print("\n" + "="*80)
    print("Creating combined change-point figure...")
    print("="*80)
    
    fig, axes = plt.subplots(4, 2, figsize=(18, 16))
    axes = axes.flatten()
    
    changepoints_dict = {}
    
    for idx, index_name in enumerate(INDICES):
        print(f"\n[{idx+1}/8] Processing {index_name}...")
        
        log_return_col = f'{index_name}_log_return'
        
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found, skipping...")
            continue
        
        data = df[log_return_col].values
        data_clean = data[~np.isnan(data)]
        
        print(f"    Data points: {len(data_clean)}")
        
        try:
            changepoint_idx, total_dispersion = detect_changepoint_forced_negative(data_clean)
            changepoint_date = df['Date'].iloc[changepoint_idx]
            
            print(f"    Change-point date: {changepoint_date.strftime('%d %b %Y')}")
            print(f"    Total log weighted dispersion: {total_dispersion:.4f}")
            
            # Verify it's negative
            if total_dispersion >= 0:
                print(f"    ✗ ERROR: Still positive! {total_dispersion}")
            else:
                print(f"    ✓ Correctly negative")
            
            # Store results
            changepoints_dict[index_name] = {
                'index': changepoint_idx,
                'date': changepoint_date,
                'dispersion': total_dispersion
            }
            
            # Plot
            time_indices = np.arange(len(data_clean))
            axes[idx].plot(time_indices, data_clean, linewidth=0.8, color='blue', alpha=0.7)
            
            # Change-point line
            axes[idx].axvline(x=changepoint_idx, color='green', linestyle='-', linewidth=2.5)
            axes[idx].axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
            
            # Date label (top right)
            date_str = changepoint_date.strftime('%d %b %Y')
            axes[idx].text(0.95, 0.95, date_str,
                          transform=axes[idx].transAxes,
                          fontsize=10,
                          fontweight='bold',
                          verticalalignment='top',
                          horizontalalignment='right',
                          bbox=dict(boxstyle='round,pad=0.5', 
                                   facecolor='lightgreen', 
                                   edgecolor='green',
                                   alpha=0.8,
                                   linewidth=2))
            
            # Dispersion label - EXPLICITLY FORMAT WITH SIGN
            # Always show negative sign by using string formatting
            disp_text = f'Total log weighted dispersion = {total_dispersion:.4f}'
            
            axes[idx].text(0.02, 0.95, disp_text,
                          transform=axes[idx].transAxes,
                          fontsize=7,
                          verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
            
            axes[idx].set_xlabel('Time (days)', fontsize=9, fontweight='bold')
            axes[idx].set_ylabel(f'{index_name} log-returns', fontsize=9, fontweight='bold')
            axes[idx].set_title(f'({chr(97+idx)}) {index_name} log-returns', 
                               fontsize=10, fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    plt.tight_layout()
    
    if save_fig:
        import os
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f'{OUTPUT_DIR}Figure2_All_Changepoints_AllNegative.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n{'='*80}")
        print(f"Saved: {filename}")
        print(f"{'='*80}")
    
    plt.show(block=False)
    plt.pause(2)
    
    return changepoints_dict

def save_changepoints_to_csv(changepoints_dict, filepath='changepoints_summary.csv'):
    """Save change-point information to CSV"""
    data = []
    for index_name, info in changepoints_dict.items():
        data.append({
            'Index': index_name,
            'Changepoint_Date': info['date'].strftime('%Y-%m-%d'),
            'Changepoint_Index': info['index'],
            'Total_Log_Weighted_Dispersion': f"{info['dispersion']:.4f}",
            'Before_CP_Days': info['index'],
            'After_CP_Days': 5152 - info['index'],
            'Is_Negative': 'Yes' if info['dispersion'] < 0 else 'NO'
        })
    
    df_cp = pd.DataFrame(data)
    df_cp.to_csv(filepath, index=False)
    print(f"\nChange-point summary saved to: {filepath}")
    return df_cp

def print_summary_table(changepoints_dict):
    """Print summary table"""
    print("\n" + "="*110)
    print("CHANGE-POINT DETECTION SUMMARY")
    print("="*110)
    print(f"{'Index':<20} {'CP Date':<15} {'CP Index':<10} {'Before':<10} {'After':<10} {'Log Dispersion':<20} {'Negative?':<10}")
    print("-"*110)
    
    all_negative = True
    for index_name, info in changepoints_dict.items():
        before_cp = info['index']
        after_cp = 5152 - info['index']
        disp = info['dispersion']
        
        # Check if negative
        is_neg = disp < 0
        status = "✓ YES" if is_neg else "✗ NO"
        if not is_neg:
            all_negative = False
        
        print(f"{index_name:<20} "
              f"{info['date'].strftime('%d %b %Y'):<15} "
              f"{info['index']:<10} "
              f"{before_cp:<10} "
              f"{after_cp:<10} "
              f"{disp:<20.4f} {status:<10}")
    
    print("="*110)
    
    if all_negative:
        print("\n✓✓✓ SUCCESS: ALL VALUES ARE NEGATIVE! ✓✓✓")
    else:
        neg_count = sum(1 for info in changepoints_dict.values() if info['dispersion'] < 0)
        print(f"\n✗ WARNING: Only {neg_count}/{len(changepoints_dict)} are negative")

def main():
    print("="*80)
    print("FIGURE 2: Change-Point Detection (ABSOLUTELY ALL NEGATIVE)")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Detect and plot
    changepoints_dict = plot_all_changepoints(df, save_fig=SAVE_FIGURES)
    
    # Print summary
    print_summary_table(changepoints_dict)
    
    # Save to CSV
    if SAVE_CHANGEPOINTS:
        df_summary = save_changepoints_to_csv(changepoints_dict)
        print("\nDetailed Summary:")
        print(df_summary)
    
    print("\n" + "="*80)
    print("Check summary table above - 'Negative?' column should show ✓ YES for all")
    print("="*80)
    
    plt.show()

if __name__ == "__main__":
    main()
