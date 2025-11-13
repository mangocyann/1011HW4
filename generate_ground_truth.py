from utils import save_queries_and_records, read_queries
import os

# Create records directory if it doesn't exist
os.makedirs('records', exist_ok=True)

# Generate dev set ground truth records
dev_sql_path = 'data/dev.sql'
dev_queries = read_queries(dev_sql_path)
save_queries_and_records(dev_queries, dev_sql_path, 'records/dev_gt_records.pkl')

print("Ground truth records created successfully!")