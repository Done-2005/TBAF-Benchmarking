import json, os, sys, hashlib, importlib.metadata as md
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(65536),b''): h.update(c)
    return h.hexdigest()

def verify_import(name, expected_dist, expected_wheel_sha256=None, forbidden_path_parts=None):
    """Fail-closed import provenance verification. Returns record; raises RuntimeError on failure."""
    rec={"requested":name,"expected_dist":expected_dist,"cwd":os.getcwd(),"executable":sys.executable,"sys_path_first8":sys.path[:8]}
    try:
        mod=__import__(name)
    except Exception as e:
        rec["import_error"]=str(e)
        raise RuntimeError(f"PROVENANCE_FAIL: cannot import {name}: {e}")
    rec["module_file"]=getattr(mod,'__file__',None)
    rec["module_version_attr"]=getattr(mod,'__version__',None)
    try:
        rec["dist_version"]=md.version(expected_dist)
        d=md.distribution(expected_dist)
        rec["dist_name"]=d.metadata.get('Name')
        rec["dist_version_meta"]=d.metadata.get('Version')
        try:
            du=d.read_text('direct_url.json')
            rec["direct_url"]=json.loads(du) if du else None
        except Exception as e:
            rec["direct_url_error"]=str(e)
        rec["dist_locate_file"]=str(d.locate_file(''))
    except Exception as e:
        rec["dist_error"]=str(e)
    rp=Path(rec["module_file"]).resolve() if rec.get("module_file") else None
    sp=Path(sys.executable).resolve().parent.parent/"Lib"/"site-packages"
    rec["site_packages"]=str(sp)
    rec["resolved_module_file"]=str(rp) if rp else None
    rec["is_in_env_site_packages"]=bool(rp and sp.resolve() in rp.parents)
    rec["forbidden_hits"]=[]
    for part in (forbidden_path_parts or []):
        if rp and part.lower() in str(rp).lower():
            rec["forbidden_hits"].append(part)
    # wheel hash check from direct_url archive if local
    if expected_wheel_sha256 and rec.get("direct_url",{}).get("url","").startswith("file:///"):
        url=rec["direct_url"]["url"]
        # file:///C:/...
        import urllib.parse
        local=url.replace("file:///","")
        local=urllib.parse.unquote(local).replace("/","\\")
        p=Path(local)
        rec["wheel_path"]=str(p)
        rec["wheel_exists"]=p.exists()
        if p.exists():
            rec["wheel_sha256"]=sha256(p)
            rec["wheel_sha256_ok"]=(rec["wheel_sha256"].lower()==expected_wheel_sha256.lower())
    rec["ok"]=rec["is_in_env_site_packages"] and not rec["forbidden_hits"]
    if expected_wheel_sha256 and "wheel_sha256_ok" in rec:
        rec["ok"]=rec["ok"] and rec["wheel_sha256_ok"]
    if not rec["ok"]:
        raise RuntimeError("PROVENANCE_FAIL: "+json.dumps(rec,ensure_ascii=False))
    return rec
