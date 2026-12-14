#!/usr/bin/env python3
"""Run official Stanford 2020-11-17 parser on unchanged final text_syntax,
using parser's built-in batch mode. Count using official Tregex engine + source
expressions from the local L2SCA distribution, established byte-equivalent on 60 pilots.
No revisions to the NLP rules; full provenance saved for audit."""
import csv, os, sys, hashlib, json, shutil, subprocess, time, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('--input',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--vendor',type=Path,required=True,help='Unpacked L2SCA-2023-08-15 folder')
ap.add_argument('--archive',type=Path,required=True,help='Original L2SCA .tgz')
ap.add_argument('--pilot-reference',type=Path,required=True)
args=ap.parse_args()
src=args.input.resolve();root=args.output.resolve();vendor=args.vendor.resolve();archive=args.archive.resolve()
tools_dir=Path(__file__).resolve().parent
root.mkdir(parents=True,exist_ok=True)
expected='1cf48c2963b31182a4450e6e3298fbd2720a9c1cd08886029b41fe457d65b4f1'
if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected: raise ValueError('L2SCA archive differs from archived version')
# Read string literals, never execute third-party Python code.
import ast
source = vendor / 'analyzeFolder.py'
if hashlib.sha256(source.read_bytes()).hexdigest() != '8a24f5a378264a62e6d8a2328fb1aee0b32be531fb3436b7ffa2e519cbb3ac22':
    raise ValueError("Unexpected L2SCA pattern source")
tree = ast.parse(source.read_text(encoding="utf-8").split("patternlist=")[0])
patterns = {node.targets[0].id: node.value.value.strip("'") for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)}
order = "s vp c t dc ct cp cn1 cn2 cn3 fc ft vp_q".split()
pattern_file = root / "patterns.txt"
pattern_file.write_text("\n".join(patterns[key] for key in order) + "\n", encoding="utf-8")
compiler = ['javac'] if shutil.which('javac') else ['java','-m','jdk.compiler/com.sun.tools.javac.Main']
subprocess.run(compiler+['-cp' ,str(vendor/'stanford-tregex.jar'),'-d',str(root),str(tools_dir/'BatchTregexCounter.java')],check=True)
chunk_size=400
input_dir=root/'input_3033'; parsed_dir=root/'parsed_3033'; log_dir=root/'parser_logs';
for d in (input_dir,parsed_dir,log_dir):d.mkdir(exist_ok=True,parents=True)
hash_file=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with src.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==3033
assert len({r['number'] for r in rows})==3033
manifest=[]
for r in rows:
    n=int(r['number']);s=r['text_syntax'];assert s.strip(),n
    name=f'tweet_{n:06d}.txt'; p=input_dir/name
    b=(s+'\n').encode('utf-8')
    if not p.exists():p.write_bytes(b)
    assert p.read_bytes()==b
    manifest.append(dict(number=n,Filename=name,original_group=r['information_type'],sha256=hashlib.sha256(b).hexdigest(),original_index=len(manifest)))
with (root/'manifest_3033.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
with (root/'run_provenance.json').open('w',encoding='utf-8') as f:
    json.dump(dict(input_source=str(src),input_source_sha256=hash_file(src),archive_sha256=hash_file(archive),software_root=str(vendor),original_L2SCA_script_sha256=hash_file(vendor/'analyzeFolder.py'),batch_counter_source_sha256=hash_file(tools_dir/'BatchTregexCounter.java'),batch_counter_reference_test='Requires 60 rows x 24 fields; see run log for outcome',n_inputs=len(manifest),input_transform='Final CSV text_syntax + single trailing newline; identical to validated 60-input method',parser='official stanford-parser-full-2020-11-17 LexicalizedParser in bundled archive',tregex='bundled Stanford TregexPattern engine with same 13 source patterns; findNextMatchingNode equivalent to official -o flag',is_raw_official_output=False,software_version_note='archive named 2023-08-15 (4.2.2 release) but internal README reports 4.2.1'),f,indent=2,ensure_ascii=False)
# The archived reference results for 60 posts are checked below.
files=sorted(input_dir.glob('*.txt'))
chunks=[files[i:i+chunk_size] for i in range(0,len(files),chunk_size)]
parser_cmd_base=['java','-mx1500m','-cp','stanford-parser-full-2020-11-17/*', 'edu.stanford.nlp.parser.lexparser.LexicalizedParser','-outputFormat','penn','-writeOutputFiles','-outputFilesExtension','parsed']
def process(i,paths):
    target=parsed_dir/f'shard_{i:02d}';target.mkdir(exist_ok=True)
    if len(list(target.glob('*.txt.parsed')))==len(paths):return f'shard {i} skipped(existing), n={len(paths)}'
    cmd=parser_cmd_base+['-outputFilesDirectory',str(target),'edu/stanford/nlp/models/lexparser/englishPCFG.ser.gz']+[str(p) for p in paths]
    p=subprocess.run(cmd,cwd=str(vendor),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors='replace')
    (log_dir/f'shard_{i:02d}.stderr.log').write_text(p.stderr,encoding='utf-8')
    (log_dir/f'shard_{i:02d}.stdout.log').write_text(p.stdout,encoding='utf-8')
    n=len(list(target.glob('*.txt.parsed')))
    if p.returncode!=0 or n!=len(paths):raise RuntimeError(f'Parser shard {i} return {p.returncode}, parsed {n}/{len(paths)}; tail {p.stderr[-1800:]}')
    return f'shard {i} success {n}/{len(paths)}'
start=time.time()
with ThreadPoolExecutor(max_workers=2) as pool:
    fs={pool.submit(process,i,paths):i for i,paths in enumerate(chunks)}
    for future in as_completed(fs):
        print(future.result(), 'elapsed_s=',round(time.time()-start,1),flush=True)
allpar=[p for p in parsed_dir.rglob('*.txt.parsed') if p.parent.name!='all_parsed']
assert len(allpar)==len(rows),(len(allpar),len(rows))
# Counting engine expects a single folder; copy parsed source files (no contents altered)
flat=parsed_dir/'all_parsed';flat.mkdir(exist_ok=True)
for p in allpar:
    q=flat/p.name
    shutil.copyfile(p,q)
assert len(list(flat.glob('*.txt.parsed')))==3033
p=subprocess.run(['java','-mx500m','-cp',str(root)+os.pathsep+str(vendor/'stanford-tregex.jar'), 'BatchTregexCounter',str(flat),str(root/'l2sca_3033_official_equivalent_raw.csv'),str(pattern_file)],capture_output=True,text=True)
(log_dir/'batch_tregex.stderr.log').write_text(p.stderr,encoding='utf-8')
if p.returncode:raise RuntimeError('Tregex engine failed: '+p.stderr[-3000:])
with (root/'l2sca_3033_official_equivalent_raw.csv').open(newline='',encoding='utf-8') as f:res=list(csv.DictReader(f))
assert len(res)==3033, len(res)
assert {r['Filename'] for r in res}=={r['Filename'] for r in manifest}
# verify independent official 60 spot against all output, 24 fields each
with args.pilot_reference.open(newline='',encoding='utf-8-sig') as f: pilotraw=list(csv.DictReader(f))
d={r['Filename']:r for r in res}
if len(pilotraw)!=60 or len({row['Filename'] for row in pilotraw})!=60 or set(pilotraw[0])!=set(res[0]):raise ValueError('Expected 60 distinct pilot rows with all fields')
mis=[]
for r in pilotraw:
    for col,val in r.items():
        if d[r['Filename']][col]!=val:mis.append((r['Filename'],col,val,d[r['Filename']][col]))
if mis:raise AssertionError('60 official exact match validation failed '+repr(mis[:20]))
print('SUCCESS ALL 3033; pilot byte-exact official 60x24; elapsed_s',round(time.time()-start,1),flush=True)
