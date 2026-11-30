import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for path in sorted((ROOT/'runs/robustness').glob('*/summary.json')):
    record=json.loads(path.read_text())
    rows.append({k:v for k,v in record.items() if k!='conditions'})
out=ROOT/'runs/experiment-summary.json'
out.write_text(json.dumps({'runs':rows,'expected_runs':6,'complete':len(rows)==6,
 'selection_rule':'epoch_40 for every run; seed 7 for all fixed corruptions','metric_units':'AP percentage points'},indent=2))
print(out)
