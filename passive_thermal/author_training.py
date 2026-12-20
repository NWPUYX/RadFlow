"""Audit and sample disjoint original ASCNet public training images."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .column_correction import digest
from .study import load, save


SIZE = (640, 480)


def fingerprint(image):
    reduced = np.asarray(image.resize((32, 24), Image.Resampling.LANCZOS), dtype=np.float32)
    signature = reduced[:, 1:] >= reduced[:, :-1]
    centered = reduced.reshape(-1) - reduced.mean()
    norm = np.linalg.norm(centered)
    return sha256(np.asarray(image).tobytes()).hexdigest(), signature, centered/max(norm,1e-12)


def audit(archive, inputs, output):
    inputs = load(inputs)
    development_file = Path(inputs['development']) / 'data.json'
    official_dir = Path(inputs['ascnet'])
    official_manifest = official_dir / 'input_manifest.json'
    if (digest(development_file) != inputs['development_sha256']
            or digest(official_manifest) != inputs['official_manifest_sha256']):
        raise ValueError('The existing RF15 data protocol changed before the author training audit')
    partition = load(development_file)
    members = load(official_manifest)['pairs']
    paths = [(group,item['path']) for group in ('train','validation') for item in partition[group]]
    paths += [('official',official_dir/item['clean']['path']) for item in members]
    known = []
    for group,path in paths:
        with Image.open(path) as image:
            if image.mode != 'L' or image.size != SIZE:
                raise ValueError(f'Expected verified native source image {path}')
            known.append((group, Path(path).name, fingerprint(image)))
    hashes = {f[0]:(group,name) for group,name,f in known}
    signatures = np.stack([f[1] for _,_,f in known])
    references = np.stack([f[2] for _,_,f in known])
    accepted, excluded = [], []
    with ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f'ASCNet training ZIP CRC failed for {bad}')
        for entry in zf.infolist():
            if entry.is_dir():
                continue
            with zf.open(entry) as stream, Image.open(stream) as image:
                if image.mode != 'L' or image.size != SIZE:
                    excluded.append({'member':entry.filename, 'reason':'format', 'mode':image.mode,'size':list(image.size)})
                    continue
                key, signature, vector = fingerprint(image)
            if key in hashes:
                group,name = hashes[key]
                excluded.append({'member':entry.filename,'reason':'exact','reference_split':group,'reference_name':name})
                continue
            similar = references @ vector
            hamming = np.count_nonzero(signatures != signature, axis=(1,2))
            matches = np.flatnonzero((similar >= .995) | (hamming <= 16))
            if matches.size:
                index = int(matches[np.argmax(similar[matches])])
                group,name,_ = known[index]
                excluded.append({'member':entry.filename,'reason':'near','reference_split':group,'reference_name':name,
                                 'correlation':float(similar[index]),'descriptors_different':int(hamming[index])})
                continue
            accepted.append({'member':entry.filename,'decoded_sha256':key})
            hashes[key] = ('author_supplement',entry.filename)
    report = {'zip_path':str(archive.resolve()),'zip_sha256':digest(archive),
              'dataset':'ASCNet author-supplied original training archive','width_height':list(SIZE),
              'reference_counts':{group:sum(g == group for g,_,_ in known) for group in ('train','validation','official')},
              'accepted':accepted,'excluded':excluded}
    save(output,report)
    return len(accepted), len(excluded)


def samples(manifest, count, seed, device):
    reference = load(manifest)
    archive = Path(reference['zip_path'])
    if digest(archive) != reference['zip_sha256']:
        raise ValueError('ASCNet author training archive changed against verified audit')
    pool = reference['accepted']
    indices = np.random.default_rng(seed).choice(len(pool),size=min(count,len(pool)),replace=False)
    items = []
    with ZipFile(archive) as zf:
        for index in indices:
            entry = pool[int(index)]
            with zf.open(entry['member']) as stream, Image.open(stream) as image:
                value = np.array(image)
                if (image.mode != 'L' or image.size != SIZE
                        or sha256(value.tobytes()).hexdigest() != entry['decoded_sha256']):
                    raise ValueError(f'ASCNet training source changed: {entry["member"]}')
            items.append(value)
    return torch.from_numpy(np.stack(items)).to(device=device,dtype=torch.float32)[:,None]/255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(audit(args.archive,args.inputs,args.output))


if __name__ == '__main__':
    main()
