import os
import pickle

def load_lines(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def show_errors():
    # Load data
    dev_nl = load_lines('data/dev.nl')
    dev_sql_gt = load_lines('data/dev.sql')
    dev_sql_pred = load_lines('results/t5_ft_ft_experiment_dev.sql')
    
    # Load records
    with open('records/ground_truth_dev.pkl', 'rb') as f:
        gt_records, _ = pickle.load(f)
    
    with open('records/t5_ft_ft_experiment_dev.pkl', 'rb') as f:
        pred_records, error_msgs = pickle.load(f)
    
    print("=" * 80)
    print("ERROR EXAMPLES - First 20 Incorrect Predictions")
    print("=" * 80)
    
    error_count = 0
    for i, (nl, gt_sql, pred_sql, gt_rec, pred_rec, err_msg) in enumerate(
        zip(dev_nl, dev_sql_gt, dev_sql_pred, gt_records, pred_records, error_msgs)):
        
        # Check if incorrect
        if set(gt_rec) == set(pred_rec) and err_msg == "":
            continue
        
        error_count += 1
        
        print(f"\n{'='*80}")
        print(f"ERROR #{error_count} (Index: {i})")
        print(f"{'='*80}")
        print(f"Question:        {nl}")
        print(f"\nGround Truth:    {gt_sql}")
        print(f"Predicted:       {pred_sql}")
        print(f"\nGT Records:      {len(gt_rec)} records")
        print(f"Pred Records:    {len(pred_rec)} records")
        
        if err_msg:
            print(f"\n⚠️  SQL Error:     {err_msg}")
        else:
            print(f"\n✓ SQL Valid but returns wrong records")
        
        # Show first few records if available
        if len(gt_rec) > 0 and len(gt_rec) <= 5:
            print(f"\nGT Records:      {gt_rec}")
        if len(pred_rec) > 0 and len(pred_rec) <= 5:
            print(f"Pred Records:    {pred_rec}")
        
        if error_count >= 20:
            break
    
    print("\n" + "=" * 80)
    print(f"Total errors shown: {error_count}")
    print("=" * 80)
    print("\nNow manually analyze these errors and categorize them into:")
    print("1. Syntax errors (SQL syntax is invalid)")
    print("2. Schema errors (wrong table/column names)")
    print("3. Logic errors (wrong JOIN, WHERE, aggregation)")
    print("4. Semantic errors (valid SQL but wrong interpretation)")
    print("=" * 80)

if __name__ == "__main__":
    show_errors()