"""Download the official UCI artifact; retain original bytes and provenance."""
from pathlib import Path
import subprocess, zipfile
from datetime import datetime
from zoneinfo import ZoneInfo
import json, hashlib
root=Path(__file__).resolve().parents[1]/'data/raw'
root.mkdir(parents=True,exist_ok=True)
url='https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip'
archive=root/'uci374.zip'
downloaded=not archive.exists()
if downloaded:
    part=archive.with_suffix('.part')
    subprocess.run(['curl','--fail','--location','--connect-timeout','10','--max-time','180',url,'-o',str(part)],check=True)
    part.replace(archive)
with zipfile.ZipFile(archive) as z:
    with z.open('energydata_complete.csv') as f: data=f.read()
(root/'energydata_complete.csv').write_bytes(data)
if downloaded or not (root/'download_metadata.json').exists():
    (root/'download_metadata.json').write_text(json.dumps({'url':url,'download_date':datetime.now(ZoneInfo('Europe/Istanbul')).date().isoformat(),'provenance_note':'network download' if downloaded else 'local archive extraction; original download date unavailable','sha256':hashlib.sha256(data).hexdigest()},indent=2))
print(root/'energydata_complete.csv')
