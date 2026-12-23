
import json, os, sys, hashlib, importlib.metadata as md, inspect
from pathlib import Path
out={}
out['cwd']=os.getcwd()
out['executable']=sys.executable
out['sys_path_first5']=sys.path[:5]
try:
    import nrtf_aww_cleanroom as rtf
    out['rtf_file']=getattr(rtf,'__file__',None)
    out['rtf_version_attr']=getattr(rtf,'__version__',None)
    out['rtf_package']=getattr(rtf,'__package__',None)
    try:
        out['dist_version']=md.version('nrtf-aww-cleanroom-prototype')
    except Exception as e:
        out['dist_version_error']=str(e)
    try:
        d=md.distribution('nrtf-aww-cleanroom-prototype')
        out['dist_name']=d.metadata['Name']
        out['dist_version_meta']=d.metadata['Version']
        out['dist_files_count']=len(list(d.files)) if d.files else None
        # locate wheel/source via direct_url
        try:
            du=d.read_text('direct_url.json')
            out['direct_url']=json.loads(du) if du else None
        except Exception as e:
            out['direct_url_error']=str(e)
        out['dist_locate_file']=str(d.locate_file(''))
    except Exception as e:
        out['dist_error']=str(e)
    # check if file is inside site-packages of env
    rp=Path(out['rtf_file']).resolve() if out['rtf_file'] else None
    sp=Path(sys.executable).resolve().parent.parent/'Lib'/'site-packages'
    out['site_packages']=str(sp)
    out['resolved_rtf_file']=str(rp) if rp else None
    out['is_in_site_packages']= (sp.resolve() in rp.parents) if rp else False
    out['is_in_workspace_rtf']= 'RTF-V5\\rtf' in str(rp) if rp else False
except Exception as e:
    out['import_error']=str(e)
print(json.dumps(out, ensure_ascii=False))
