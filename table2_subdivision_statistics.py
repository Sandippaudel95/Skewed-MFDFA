"""
Table 2: Subdivision of the focus period using change-point detection
Dispersion and long-range dependence statistics calculated at each sub-period
IQR stands for interquartile range
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'Data.csv'
CHANGEPOINTS_FILE = 'changepoints_summary.csv'
OUTPUT_DIR = 'tables/'
SAVE_TABLE = True

# All 8 indices
INDICES = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance', 
           'Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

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
        print(f"Warning: {filepath} not found!")
        return None

def rescaled_range_hurst(data):
    """
    Calculate Hurst exponent using Rescaled Range (R/S) analysis
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if n < 100:
        return np.nan
    
    # Different lag values
    lags = np.unique(np.logspace(np.log10(10), np.log10(n//4), 20).astype(int))
    
    rs_values = []
    
    for lag in lags:
        n_chunks = n // lag
        if n_chunks < 2:
            continue
        
        rs_chunk = []
        
        for i in range(n_chunks):
            chunk = data_clean[i*lag:(i+1)*lag]
            
            if len(chunk) < lag:
                continue
            
            # Mean-adjusted series
            mean_chunk = np.mean(chunk)
            Y = np.cumsum(chunk - mean_chunk)
            
            # Range
            R = np.max(Y) - np.min(Y)
            
            # Standard deviation
            S = np.std(chunk, ddof=1)
            
            if S > 0:
                rs_chunk.append(R / S)
        
        if len(rs_chunk) > 0:
            rs_values.append(np.mean(rs_chunk))
    
    if len(rs_values) < 5:
        return np.nan
    
    # Fit log(R/S) = log(c) + H * log(n)
    try:
        log_lags = np.log(lags[:len(rs_values)])
        log_rs = np.log(rs_values)
        
        # Linear regression
        slope, intercept = np.polyfit(log_lags, log_rs, 1)
        
        return slope  # Hurst exponent
    except:
        return np.nan

def create_table2(df, changepoints_dict):
    """
    Create Table 2: Subdivision statistics
    """
    
    print("\n" + "="*100)
    print("TABLE 2: SUBDIVISION STATISTICS")
    print("="*100)
    
    results = []
    
    for index_name in INDICES:
        print(f"\nProcessing {index_name}...")
        
        if index_name not in changepoints_dict:
            print(f"  Warning: No change-point for {index_name}")
            continue
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found")
            continue
        
        # Get data
        data = df[log_return_col].values
        dates = df['Date'].values
        changepoint_idx = changepoints_dict[index_name]['index']
        
        # Split data
        data_period1 = data[:changepoint_idx]
        data_period2 = data[changepoint_idx:]
        dates_period1 = dates[:changepoint_idx]
        dates_period2 = dates[changepoint_idx:]
        
        # Clean data
        data_period1 = data_period1[~np.isnan(data_period1)]
        data_period2 = data_period2[~np.isnan(data_period2)]
        
        # Period 1 statistics
        print(f"  Period 1: {len(data_period1)} observations")
        std_dev_1 = np.std(data_period1, ddof=1)
        q1_1 = np.percentile(data_period1, 25)
        q3_1 = np.percentile(data_period1, 75)
        iqr_1 = q3_1 - q1_1
        hurst_1 = rescaled_range_hurst(data_period1)
        
        # Period 2 statistics
        print(f"  Period 2: {len(data_period2)} observations")
        std_dev_2 = np.std(data_period2, ddof=1)
        q1_2 = np.percentile(data_period2, 25)
        q3_2 = np.percentile(data_period2, 75)
        iqr_2 = q3_2 - q1_2
        hurst_2 = rescaled_range_hurst(data_period2)
        
        # Date ranges
        date_start_1 = pd.to_datetime(dates_period1[0]).strftime('%d/%m/%y')
        date_end_1 = pd.to_datetime(dates_period1[-1]).strftime('%d/%m/%y')
        date_start_2 = pd.to_datetime(dates_period2[0]).strftime('%d/%m/%y')
        date_end_2 = pd.to_datetime(dates_period2[-1]).strftime('%d/%m/%y')
        
        # Store results
        result = {
            'Index': index_name,
            'Period_1_Dates': f"{date_start_1}–{date_end_1}",
            'Period_1_Std_dev': std_dev_1,
            'Period_1_IQR': iqr_1,
            'Period_1_Hurst_RS': hurst_1,
            'Period_2_Dates': f"{date_start_2}–{date_end_2}",
            'Period_2_Std_dev': std_dev_2,
            'Period_2_IQR': iqr_2,
            'Period_2_Hurst_RS': hurst_2
        }
        
        results.append(result)
        
        print(f"  Period 1 - Std: {std_dev_1:.2e}, IQR: {iqr_1:.2e}, Hurst: {hurst_1:.4f}")
        print(f"  Period 2 - Std: {std_dev_2:.2e}, IQR: {iqr_2:.2e}, Hurst: {hurst_2:.4f}")
    
    df_table = pd.DataFrame(results)
    return df_table

def print_formatted_table(df_table):
    """Print table in reference paper format"""
    
    print("\n" + "="*150)
    print("Table 2")
    print("Subdivision of the focus period for each stock index using the change-point detection test.")
    print("Dispersion and long-range dependence statistics calculated at each sub-period.")
    print("IQR stands for interquartile range.")
    print("="*150)
    
    for _, row in df_table.iterrows():
        print("\n" + "-"*150)
        print(f"{'Index:':<20} {row['Index']}")
        print("-"*150)
        print(f"{'Period':<15} {'Date Range':<30} {'Std dev.':<20} {'IQR':<20} {'Hurst (RS)':<15}")
        print("-"*150)
        
        # Period 1
        std_1_formatted = f"{row['Period_1_Std_dev']:.2e}".replace('e-0', ' × 10⁻')
        iqr_1_formatted = f"{row['Period_1_IQR']:.2e}".replace('e-0', ' × 10⁻')
        
        print(f"{'Period 1':<15} {row['Period_1_Dates']:<30} "
              f"{std_1_formatted:<20} {iqr_1_formatted:<20} "
              f"{row['Period_1_Hurst_RS']:.4f}")
        
        # Period 2
        std_2_formatted = f"{row['Period_2_Std_dev']:.2e}".replace('e-0', ' × 10⁻')
        iqr_2_formatted = f"{row['Period_2_IQR']:.2e}".replace('e-0', ' × 10⁻')
        
        print(f"{'Period 2':<15} {row['Period_2_Dates']:<30} "
              f"{std_2_formatted:<20} {iqr_2_formatted:<20} "
              f"{row['Period_2_Hurst_RS']:.4f}")
    
    print("="*150)

def save_table_to_files(df_table):
    """Save table to CSV and formatted text"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save to CSV
    csv_filename = f'{OUTPUT_DIR}Table2_Subdivision_Statistics.csv'
    df_table.to_csv(csv_filename, index=False)
    print(f"\n✓ Saved to CSV: {csv_filename}")
    
    # Save formatted version
    txt_filename = f'{OUTPUT_DIR}Table2_Subdivision_Formatted.txt'
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write("="*150 + "\n")
        f.write("Table 2\n")
        f.write("Subdivision of the focus period for each stock index using the change-point detection test.\n")
        f.write("Dispersion and long-range dependence statistics calculated at each sub-period.\n")
        f.write("IQR stands for interquartile range.\n")
        f.write("="*150 + "\n\n")
        f.write(df_table.to_string(index=False))
        f.write("\n" + "="*150 + "\n")
    
    print(f"✓ Saved formatted text: {txt_filename}")
    
    # Save to Excel
    try:
        excel_filename = f'{OUTPUT_DIR}Table2_Subdivision_Statistics.xlsx'
        df_table.to_excel(excel_filename, index=False, sheet_name='Table 2')
        print(f"✓ Saved to Excel: {excel_filename}")
    except:
        print("  (Excel save skipped - openpyxl not installed)")

def main():
    print("="*100)
    print("TABLE 2: SUBDIVISION STATISTICS GENERATION")
    print("="*100)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Load change-points
    changepoints_dict = load_changepoints(CHANGEPOINTS_FILE)
    
    if changepoints_dict is None:
        print("\nERROR: Cannot proceed without change-points.")
        return
    
    # Create Table 2
    df_table = create_table2(df, changepoints_dict)
    
    # Print formatted table
    print_formatted_table(df_table)
    
    # Save to files
    if SAVE_TABLE:
        save_table_to_files(df_table)
    
    print("\n" + "="*100)
    print("Table 2 generation complete!")
    print("="*100)

if __name__ == "__main__":
    main()
