"""Obtain only the 11 published Lyon text members. No benchmark data."""
import concurrent.futures
import hashlib
from pathlib import Path
import sys
from urllib.parse import quote


MD5 = {
    "Bellecour_trajs.txt": "cf44fddaeb239cf2de7a21bfcb3e3577",
    "Centre_Depistage_trajs.txt": "57fb4a1a0605cb498da4741065741421",
    "Croix_Rousse_Marché_trajs.txt": "fa7b24b782090d29c61f8a0d2101d6c7",
    "Part_Dieu_Gare_trajs.txt": "3941b1d4750009188392bf9519e90960",
    "Passerelle_Bouchut_trajs.txt": "8a145a3287c95fb5d5d589fcd382dc89",
    "Perrache_Gare_trajs.txt": "9e14631200efb9920c19534247a52e3d",
    "Pont_Morand_trajs.txt": "d8c3dc9867f47c74d5e5ea69880292a0",
    "README.txt": "7afd7ff9da18994057661daecbbeec5f",
    "Saint_Jean_trajs.txt": "d8a015708dc43deb10d6937194ed459f",
    "Terreaux_Terrasses_trajs.txt": "7737e01af64bb816fa358fe4698b99be",
    "Trottoir_Croix_Rousse_trajs.txt": "0a77f41699b805e885e07d6597b7cde3"
}
URL = "https://zenodo.org/records/4527462/files/"


def fetch(folder, name):
    import requests
    with requests.get(URL+quote(name)+'?download=1', timeout=(12, 90), stream=True) as res:
        res.raise_for_status()
        if not res.headers['Content-Type'].startswith('text/plain'):
            raise ValueError('content type')
        buf = bytearray()
        for chunk in res.iter_content(65536):
            buf.extend(chunk)
            if len(buf) > 4000000:
                raise ValueError('size limit')
    if hashlib.md5(buf).hexdigest() != MD5[name]:
        raise ValueError('manifest mismatch')
    with (folder/name).open('xb') as f:
        f.write(buf)
    print(name, len(buf), hashlib.sha256(buf).hexdigest(), flush=True)


def acquire(folder, names):
    folder.mkdir(exist_ok=True)
    if not set(names) <= MD5.keys() or len(set(names)) != len(names):
        raise ValueError('member names')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
        jobs = [workers.submit(fetch, folder, name) for name in names]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    acquire(Path(sys.argv[1]), sys.argv[2:] or list(MD5))
