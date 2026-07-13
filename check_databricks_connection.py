"""Simple Databricks connection checker.

Run this from the same environment you run the pipeline in. It prints detailed
errors to help debug common issues (missing env, missing package, network/auth).
"""
import os
from dotenv import load_dotenv
load_dotenv()
import pandas as pd

try:
    from databricks import sql
except Exception as e:
    print("ERROR: databricks-sql-connector not installed or failed to import:", e)
    raise

server = os.environ.get("DATABRICKS_SERVER_HOSTNAME")
path = os.environ.get("DATABRICKS_HTTP_PATH")
token = os.environ.get("DATABRICKS_ACCESS_TOKEN")
print("Server:", server)
print("Path:  ", path)
print("Token present:", bool(token))

if not all([server, path, token]):
    missing = [k for k, v in {
        'DATABRICKS_SERVER_HOSTNAME': server,
        'DATABRICKS_HTTP_PATH': path,
        'DATABRICKS_ACCESS_TOKEN': token,
    }.items() if not v]
    raise SystemExit("Missing environment vars: " + ",".join(missing))

try:
    with sql.connect(server_hostname=server, http_path=path, access_token=token) as conn:
        df = pd.read_sql("select 1 as ok", conn)
    print("Connection test succeeded, query result:\n", df)
except Exception as e:
    print("Connection test failed with error:", repr(e))
    raise
