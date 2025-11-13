import os


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    with open(schema_path, 'r') as f:
        schema = f.read()
    return schema

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    sql_block_pattern = r'```(?:sql|SQL)?\s*(.*?)```'
    matches = re.findall(sql_block_pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        # Get the last SQL block (in case there are multiple)
        query = matches[-1].strip()
        if query:
            return query
    
    # Pattern 2: Look for SELECT statements (case insensitive)
    select_pattern = r'(SELECT\s+.*?(?:;|$))'
    matches = re.findall(select_pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        query = matches[-1].strip()
        # Remove trailing semicolon if present
        if query.endswith(';'):
            query = query[:-1]
        return query
    
    # Pattern 3: If response looks like it starts with SQL keywords
    sql_keywords = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER']
    lines = response.strip().split('\n')
    for i, line in enumerate(lines):
        line_upper = line.strip().upper()
        if any(line_upper.startswith(keyword) for keyword in sql_keywords):
            # Take from this line onwards until we hit a period or newline after semicolon
            query_lines = []
            for j in range(i, len(lines)):
                query_lines.append(lines[j])
                if ';' in lines[j]:
                    break
            query = ' '.join(query_lines).strip()
            if query.endswith(';'):
                query = query[:-1]
            return query
    
    # If nothing found, return the response as-is (stripped)
    query = response.strip()
    if query.endswith(';'):
        query = query[:-1]
    return query

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")