"""Check original file identity and training schema without loading all pitches."""
import ast
import hashlib
from pathlib import Path
import sys
import pyarrow.parquet as pq
import pyarrow as pa

folder = Path(__file__).parent/"training"
path = Path(sys.argv[1]) if len(sys.argv)>1 else folder/"mlb_statcast_data.parquet"
source = ast.parse((folder/"mlb.py").read_text(encoding="utf8"))
cols = next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign)
            and getattr(n.targets[0],"id","")=="columns_to_keep")
table = pq.ParquetFile(path)
missing = set(cols)-set(table.schema_arrow.names)
if missing:
    raise ValueError(sorted(missing))
if not pa.types.is_timestamp(table.schema_arrow.field("game_date").type):
    raise TypeError("Convert game_date to timestamp[ns]")
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream,"sha256").hexdigest()
print(table.metadata.num_rows, "rows", len(cols), "columns required", digest)
print("Original snapshot" if digest=="a066a35b390010db0a1927faF3b6bc5903273c6c2a9a977a9b4353e26c23cb3e".lower()
      else "Different snapshot. Expect differences in metrics.")
