
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from provenance import verify_import
name=sys.argv[1]
dist=sys.argv[2]
sha=sys.argv[3] if len(sys.argv)>3 and sys.argv[3]!='-' else None
forbidden=sys.argv[4:] if len(sys.argv)>4 else []
try:
    rec=verify_import(name,dist,sha,forbidden)
    print(json.dumps({'status':'PASS','rec':rec},ensure_ascii=False))
except Exception as e:
    # try to capture partial? verify_import raises with json
    msg=str(e)
    print(json.dumps({'status':'FAIL','error':msg[:4000]},ensure_ascii=False))
