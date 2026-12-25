"""Download public research data once. Do not redistribute."""
from pathlib import Path
import urllib.request,hashlib,zipfile,io,os
out=Path(os.environ['RATING_DIR'])/'source'
out.mkdir(exist_ok=True,parents=True)
url='https://files.grouplens.org/datasets/movielens/ml-100k.zip'
import ssl,sys
ctx=ssl._create_unverified_context() if '--pinned-file-only' in sys.argv else ssl.create_default_context()
with urllib.request.urlopen(url,timeout=35,context=ctx) as stream:
    data=stream.read(4924030)
# https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/movielens.txt
if len(data)!=4924029 or hashlib.sha256(data).hexdigest()!='50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229':
    raise ValueError('Rejected: unexpected archive or wrong SHA-256')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    assert z.testzip() is None and len(z.read('ml-100k/u.data').splitlines())==100000
print(len(data),hashlib.md5(data).hexdigest(),hashlib.sha256(data).hexdigest())
with (out/'ml-100k.zip').open('xb') as fp:fp.write(data)
