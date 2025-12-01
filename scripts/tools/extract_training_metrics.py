#!/usr/bin/env python3
"""
Extract training metrics from trainer log file and save to CSV.
Allows configurable number of evenly distributed samples per epoch via
the `--samples-per-epoch` CLI option (default 1).
"""

import re
import csv
import argparse
from pathlib import Path
from collections import defaultdict


def parse_log_file(log_path):
    """Parse the trainer log file and extract metrics."""
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Find all epoch sections (handle both ANSI codes and plain text)
    epoch_pattern = r'(?:\x1b\[4m\x1b\[1m|\[4m\[1m) > EPOCH: (\d+)/\d+(?:\x1b\[0m|\[0m)'
    epochs = [(m.start(), int(m.group(1))) for m in re.finditer(epoch_pattern, content)]
    
    print(f"Found {len(epochs)} epochs")
    
    metrics_data = []
    
    for idx, (epoch_start, epoch_num) in enumerate(epochs):
        # Determine the end of this epoch
        if idx + 1 < len(epochs):
            epoch_end = epochs[idx + 1][0]
        else:
            epoch_end = len(content)
        
        epoch_content = content[epoch_start:epoch_end]
        
        # Find all step entries in this epoch (handle both ANSI codes and plain text)
        step_pattern = r'(?:\x1b\[1m|\[1m)   --> TIME: ([^\x1b\[]+) -- STEP: (\d+)/(\d+) -- GLOBAL_STEP: (\d+)(?:\x1b\[0m|\[0m)\n(.*?)(?=(?:\x1b\[1m|\[1m)   -->|(?:\x1b\[4m\x1b\[1m|\[4m\[1m) > EPOCH|$)'
        step_matches = list(re.finditer(step_pattern, epoch_content, re.DOTALL))
        
        if not step_matches:
            continue
        
        total_steps = len(step_matches)

        # Determine which step indices to sample for this epoch. The
        # number of samples is provided by a global variable that is
        # injected by main() (default 1). If samples_per_epoch >=
        # total_steps, sample every step once.
        samples = getattr(parse_log_file, 'samples_per_epoch', 1)

        if total_steps == 0:
            selected_indices = []
        else:
            if samples >= total_steps:
                selected_indices = list(range(total_steps))
            else:
                # Choose `samples` indices evenly spread across the epoch.
                step_width = total_steps / float(samples)
                selected_indices = [min(total_steps - 1, int((i + 0.5) * step_width)) for i in range(samples)]
        
        for idx in selected_indices:
            match = step_matches[idx]
            timestamp = match.group(1).strip()
            step = int(match.group(2))
            total_step = int(match.group(3))
            global_step = int(match.group(4))
            metrics_text = match.group(5)
            
            # Parse metrics from the text
            metrics = {
                'epoch': epoch_num,
                'step': step,
                'total_steps_in_epoch': total_step,
                'global_step': global_step,
                'timestamp': timestamp
            }
            
            # Extract all metrics using regex
            metric_pattern = r'\| > (\w+): ([\d.e\-]+(?:, device=\'cuda:\d+\')?)?\s+\(([\d.e\-]+(?:, device=\'cuda:\d+\')?)?\)'
            for metric_match in re.finditer(metric_pattern, metrics_text):
                metric_name = metric_match.group(1)
                current_value = metric_match.group(2)
                avg_value = metric_match.group(3)
                
                # Clean tensor values (remove device info)
                if current_value:
                    current_value = re.sub(r', device=.*', '', current_value)
                    try:
                        current_value = float(current_value)
                    except ValueError:
                        continue
                
                if avg_value:
                    avg_value = re.sub(r', device=.*', '', avg_value)
                    try:
                        avg_value = float(avg_value)
                    except ValueError:
                        continue
                
                # Store both current and average values
                metrics[f'{metric_name}_current'] = current_value
                metrics[f'{metric_name}_avg'] = avg_value
            
            metrics_data.append(metrics)
    
    return metrics_data


def save_to_csv(metrics_data, output_path):
    """Save metrics to CSV file."""
    
    if not metrics_data:
        print("No metrics data to save!")
        return
    
    # Get all unique column names
    all_columns = set()
    for row in metrics_data:
        all_columns.update(row.keys())
    
    # Define column order (basic info first, then metrics alphabetically)
    basic_columns = ['epoch', 'step', 'total_steps_in_epoch', 'global_step', 'timestamp']
    metric_columns = sorted([col for col in all_columns if col not in basic_columns])
    columns = basic_columns + metric_columns
    
    # Write to CSV
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(metrics_data)
    
    print(f"✓ Saved {len(metrics_data)} metric samples to {output_path}")
    print(f"✓ Total columns: {len(columns)}")
    print(f"✓ Epochs covered: {min(m['epoch'] for m in metrics_data)} to {max(m['epoch'] for m in metrics_data)}")


def main():
    parser = argparse.ArgumentParser(description='Extract training metrics from log file')
    parser.add_argument('--log-file', 
                        default='backup/vits_finetune_v3-November-19-2025_03+38PM-45344a7/trainer_0_log.txt',
                        help='Path to trainer log file')
    parser.add_argument('--output', 
                        default='training_metrics.csv',
                        help='Output CSV file path')
    parser.add_argument('--samples-per-epoch', '-s',
                        type=int,
                        default=1,
                        help='Number of evenly-distributed samples to extract per epoch (default: 1)')
    
    args = parser.parse_args()
    
    log_path = Path(args.log_file)
    if not log_path.exists():
        print(f"Error: Log file not found: {log_path}")
        return
    
    print(f"Parsing log file: {log_path}")
    # Attach the requested samples_per_epoch to the parse function so it
    # can be accessed from within. We clamp to at least 1.
    parse_log_file.samples_per_epoch = max(1, int(getattr(args, 'samples_per_epoch', 1)))
    metrics_data = parse_log_file(log_path)
    
    output_path = Path(args.output)
    save_to_csv(metrics_data, output_path)


if __name__ == '__main__':
    main()
