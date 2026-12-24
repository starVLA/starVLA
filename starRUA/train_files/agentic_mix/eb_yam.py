#!/usr/bin/env python3
"""Build StarRUA training inputs from frozen native embodied-episode traces. CPU only."""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile
import zlib

from PIL import Image
import pyarrow.parquet as pq
from transformers import AutoTokenizer

legacy_work = os.environ.get("PEAR_WORK")
data_default = Path(legacy_work).absolute().parent / "datasets" if legacy_work else Path("playground/Datasets/EmbodiedAgent")
mix_default = Path(legacy_work) / "data/peaRSFT/agentic_mix_v1" if legacy_work else Path("playground/Datasets/AgenticRollouts/mix")
model_default = Path(legacy_work or ".") / "models/Qwen3.5-9B"
DATA = Path(os.environ.get("STARRUA_DATASETS", os.environ.get("PEAR_DATASETS", data_default))).absolute()
CONTROL = DATA / "agentic_download_control_20261202"
OUTPUT = Path(os.environ.get("STARRUA_MIX_ROOT", os.environ.get("PEAR_MIX_ROOT", mix_default))).absolute()
MODEL = Path(os.environ.get("MODEL_PATH", str(model_default))).absolute()
libero_parent = Path(legacy_work or ".").absolute().parent
LONG = Path(os.environ.get("LIBERO_LONG_BDDL", libero_parent / "LIBERO/libero/libero/bddl_files/libero_10")).absolute()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_atomic(path, raw):
    tmp = path.with_name('.' + path.name + '.' + str(os.getpid()))
    tmp.write_bytes(raw)
    tmp.replace(path)


def text(value):
    return {'type': 'text', 'text': value}


def image(path):
    return {'type': 'image', 'image': str(path)}


def dual_check(raw, entry):
    assert len(raw) == entry['size']
    digest = sha(raw)
    if 'lfs' in entry:
        assert digest == entry['lfs']['oid']
    else:
        git_blob = b'blob ' + str(len(raw)).encode() + b'\x00' + raw
        assert hashlib.sha1(git_blob).hexdigest() == entry['oid']
    return digest


def normalize(value):
    return ' '.join(re.findall(r'[a-z0-9]+', value.lower()))


def long_table():
    table = {}
    for path in sorted(LONG.glob('*.bddl')):
        lang = re.search(r'\(:language\s+([^)]*)\)', path.read_text()).group(1)
        table[normalize(lang)] = path.name
    assert len(table) == 10
    return table


def label_exclusion(task, table):
    assert not any(k in normalize(task) for k in table)
    assert 'libero_10' not in task.lower() and 'libero-long' not in task.lower()


class Build:
    def __init__(self, name, tokenizer):
        self.folder = OUTPUT / name
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'images').mkdir(exist_ok=True)
        self.tokenizer = tokenizer
        self.stats = Counter()
        self.images = {}
        self.rows = []
        self.uids = set()

    def store_image(self, data, source, expected_size=None):
        digest = sha(data)
        if digest not in self.images:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                fmt = im.format
                dims = list(im.size)
                assert fmt in ('PNG','JPEG') and im.width > 0 and im.height > 0
            local = self.folder / 'images' / (digest + ('.png' if fmt=='PNG' else '.jpg'))
            if not local.exists():
                write_atomic(local, data)
            assert sha(local.read_bytes()) == digest
            self.images[digest] = dict(file=str(local), sha256=digest, size=dims,
                                       format=fmt, bytes=len(data))
        rec = self.images[digest]
        if expected_size:
            assert rec['size'] == expected_size
        return image(rec['file']), dict(**source, sha256=digest, size=rec['size'])

    def add(self, row):
        assert row['uid'] not in self.uids
        self.uids.add(row['uid'])
        msgs = row['messages']
        sup = row['supervise']
        assert sup == sorted(set(sup)) and sup and sup[-1] == len(msgs)-1
        assert all(msgs[i]['role']=='assistant' for i in sup)
        imcount = sum(b['type']=='image' for m in msgs for b in m['content'])
        assert imcount
        rendered = self.tokenizer.apply_chat_template(msgs, tools=row.get('tools'), tokenize=False)
        assert rendered.count('<|image_pad|>') == imcount
        if row.get('tools'):
            assert rendered.count('<function=Bash>') == sum(
                t['function']['name']=='Bash' for m in msgs for t in m.get('tool_calls',[]))
        token_count = len(self.tokenizer.encode(rendered,add_special_tokens=False))
        assert token_count < 164096
        self.stats['max_text_template_tokens_before_vision_expansion'] = max(
            token_count, self.stats['max_text_template_tokens_before_vision_expansion'])
        self.stats['max_image_slots_per_row'] = max(imcount, self.stats['max_image_slots_per_row'])
        self.stats['rendered_image_slots'] += imcount
        self.stats['supervised_assistant_messages'] += len(sup)
        self.rows.append(row)

    def finish(self, audit):
        payload = ''.join(dump(r)+'\n' for r in self.rows).encode()
        rows_path = self.folder / 'rows.jsonl'
        write_atomic(rows_path, payload)
        assert len(lines(rows_path)) == len(self.rows)
        audit.update(row_count=len(self.rows), episode_count=len({r['episode_key'] for r in self.rows}),
                     rows_sha256=sha(rows_path.read_bytes()), validated_unique_images=len(self.images),
                     unique_image_bytes=sum(r['bytes'] for r in self.images.values()),
                     qwen_template_sha256=sha((MODEL/'chat_template.jinja').read_bytes()),
                     qwen_tokenizer=str(MODEL), **self.stats)
        write_atomic(self.folder/'audit.json',(json.dumps(audit,indent=2,ensure_ascii=False)+'\n').encode())
        print(self.folder.name, len(self.rows), self.stats, flush=True)


def build_eb(tokenizer):
    build = Build('embodiedbench',tokenizer)
    table = long_table()
    results = {}
    for ctrl in sorted(CONTROL.glob('EB-*_trajectory_dataset')):
        manifest = read(ctrl/'manifest.json')
        assert read(ctrl/'VERIFIED.json')['revision'] == manifest['revision']
        entries = {f['path']:f for f in manifest['files']}
        index_path = ctrl/'success_multiturn.jsonl'
        selection = read(ctrl/'SUCCESS_MULTITURN_INDEX.json')
        assert sha(index_path.read_bytes()) == selection['index_sha256']
        index = [r for r in lines(index_path) if r['recommended_base_split']]
        source_name = selection['source_file']
        root = DATA/'EmbodiedBench'/ctrl.name
        raw = (root/source_name).read_bytes()
        file_sha = dual_check(raw,entries[source_name])
        records = json.loads(raw)
        del raw
        images_by_ref = {}
        with ZipFile(root/'images.zip') as archive:
            for rec in index:
                idx = rec['source_row_index']
                row = records[idx]
                turns = row['trajectory']
                assert row['success']==1 and row['eval_set']=='base' and len(turns)>=2
                assert rec['model_name']==row['model_name'] and rec['episode_id']==row['episode_id']
                label_exclusion(row['instruction'],table)
                messages, supervised, observations = [], [], []
                prev_actions = []
                for step,turn in enumerate(turns):
                    ref = turn['input_image_path']
                    if ref not in images_by_ref:
                        info = archive.getinfo(ref)
                        blob = archive.read(info)
                        assert zlib.crc32(blob) & 0xffffffff == info.CRC
                        images_by_ref[ref] = build.store_image(blob, dict(zip_member=ref,zip_crc32=f'{info.CRC:08x}'))
                    picture, metadata = images_by_ref[ref]
                    if step:
                        feedback = [{k:act[k] for k in ('step_id','action','action_success','env_feedback')}
                                    for act in prev_actions]
                        assert feedback
                        observation = dump(feedback)
                    else:
                        observation = row['input']
                    messages.append({'role':'user','content':[text(observation),picture]})
                    actions = turn['executable_plan']
                    answer = {k:turn[k] for k in ('visual_description','reasoning_and_reflection','language_plan')}
                    if ctrl.name.startswith('EB-Man_'):
                        ids = [json.loads(a['action']) if isinstance(a['action'],str) else a['action'] for a in actions]
                        assert all(isinstance(v,list) and len(v)==7 for v in ids)
                    else:
                        ids = [a['action'][0] for a in actions]
                        assert all(isinstance(v,int) for v in ids)
                    answer['executable_plan'] = ids
                    supervised.append(len(messages))
                    messages.append({'role':'assistant','content':[text(dump(answer))]})
                    observations.append(dict(trajectory_index_0=step, previous_feedback_from_trajectory_index_0=step-1 if step else None,
                                             decision_uses_only_input_image_path=ref, **metadata))
                    prev_actions = actions
                key = 'embodiedbench/'+ctrl.name+'/row-'+str(idx)
                build.add(dict(uid=key,episode_key=key,source='embodiedbench',success=True,suite=ctrl.name.split('_')[0],messages=messages,supervise=supervised,
                               source_sha256=file_sha,source_record_sha256=sha(dump(row).encode()),
                               source_locator=dict(repo=manifest['repo'],revision=manifest['revision'],
                                                   source_file=source_name,source_row_index_0=idx,
                                                   episode_id=row['episode_id'],model_name=row['model_name'],
                                                   split='base',observations=observations,
                                                   duplicate_candidate_source_rows=rec['candidate_source_row_indices']),
                               success_evidence=dict(source_field='success',value=row['success'])))
        results[manifest['repo']] = dict(revision=manifest['revision'], source=source_name,
                                         source_sha256=file_sha,images_zip_sha256=entries['images.zip']['lfs']['oid'],
                                         base_episodes=len(index),input_image_paths=len(images_by_ref),
                                         decisions=sum(len(records[r['source_row_index']]['trajectory']) for r in index))
        print(ctrl.name,results[manifest['repo']],flush=True)
    assert len(build.rows)==624
    build.finish(dict(sources=results,long_exclusion=dict(task_files_checked=sorted(table.values()),
        matching_instructions=0,provenance='Four named EmbodiedBench suites; no LIBERO trajectories. Additional normalized source instruction match against all ten LIBERO-Long BDDL tasks.'),
        role_mapping='Qwen role envelopes are derived from published per-round fields. First user text is the source input. Later user messages contain exactly the prior completed decision’s action list with simulator feedback, followed by the current source input_image_path. No post-action or terminal images are emitted.',
        assistant_mapping='Copies three source model-authored fields and projects each executable_plan to logged action IDs or 7D vectors. The release lists executed actions, which can be shorter than a model’s originally proposed plan. The wire-level model output is not published.',
        success_selection='First successful multi-decision episode per (repo, model_name, eval_set, episode_id) in base. Only terminal source success is used for selection; its label is never a message.'))


# Strict grammar for the published Claude Bash arguments. Only robot_client calls and bounded output
# of the same robot call are allowed. Reject shell evaluation and unrelated programs.
ROBOT_STEP = re.compile(r"python3 robot_client\.py \. (?P<op>move_ee|move_delta|gripper|home|frames|state|status|deproject)(?: '(?P<args>[^']+)')?(?: \| head -c (?P<cap>[1-9][0-9]{0,3}))?")
PARAM_KEYS = {'move_ee':{'position','rotation','mode','speed'},'move_delta':{'dpos','drot','mode','speed'},
              'gripper':{'action'},'deproject':{'capture','cam','u','v','depth'},'frames':{'cams'},
              'home':set(),'state':set(),'status':set()}
PHYSICAL = {'move_ee','move_delta','gripper','home'}


def safe_value(v):
    if isinstance(v,dict): return all(k in {'x','y','z','w'} and safe_value(x) for k,x in v.items())
    if isinstance(v,list): return all(safe_value(x) for x in v)
    if isinstance(v,str): return v in {'wrist','top','plan','open','close','servo','linear'}
    return type(v) in (int,float) and abs(v)<100000


def robot_ops(args):
    if set(args)!={'command','description'}: return []
    cmd = args['command']
    if re.search(r'[;$<>\n`\\]',cmd) or re.search(r'[/\\]|<HOME>|<USER>|<REPO>',args['description']): return []
    ops = []
    for fragment in cmd.split('&&'):
        m = ROBOT_STEP.fullmatch(fragment.strip())
        if not m: return []
        op = m['op']
        vals = json.loads(m['args']) if m['args'] else {}
        if not isinstance(vals,dict) or set(vals)-PARAM_KEYS[op] or not all(safe_value(v) for v in vals.values()): return []
        ops.append(op)
    return ops


def as_call(cid, name, args):
    return {'role':'assistant','content':[],'tool_calls':[
        {'id':cid,'type':'function','function':{'name':name,'arguments':args}}]}


def native_blocks(events):
    for ln,ev in enumerate(events):
        blocks = ev.get('message',{}).get('content',[])
        if isinstance(blocks,list):
            for n,b in enumerate(blocks):
                if isinstance(b,dict): yield ln,n,b


def observed_schemas():
    # Public traces contain argument key names and values, but do not publish the vendor's full
    # original tool-declaration JSON. Limit the Qwen declarations to fields used in these traces.
    return [{'type':'function','function':{'name':name,'parameters':{'type':'object',
            'properties':{k:{'type':'string'} for k in keys},'required':keys,'additionalProperties':False}}}
            for name,keys in [('Read',['file_path']),('Bash',['command','description'])]]


def build_yam(tokenizer):
    build = Build('yam',tokenizer)
    ctrl = CONTROL/'agent-as-policy'
    manifest = read(ctrl/'manifest.json')
    assert read(ctrl/'VERIFIED.json')['revision'] == manifest['revision']
    root = DATA/'Agent-as-Policy/agent-as-policy'
    entries = {f['path']:f for f in manifest['files']}
    slugs=lines(ctrl/'success_adjudicated_multiturn.jsonl')
    assert sha((ctrl/'success_adjudicated_multiturn.jsonl').read_bytes()) == read(ctrl/'scientific_audit.json')['independently_adjudicated_success_multiturn']['sha256']
    image_q = read(ctrl/'YAM_MEDIA_QA.json')['native_tool_image_locators']
    q = {(r['session_id'],r['tool_use_id']):r for r in image_q}
    assert len(q)==len(image_q)
    paper_path = 'docs/paper_trials.json'
    paper_raw = (root/paper_path).read_bytes()
    paper_sha = dual_check(paper_raw,entries[paper_path])
    paper = {r['session_id']:r for r in json.loads(paper_raw)}
    report = {}
    table = long_table()
    # Keep only sessions with adjudicated final success and published exact model-visible bytes.
    for rec in slugs:
        sid = rec['session_id']
        if not any(k[0]==sid for k in q): continue
        src = rec['native_trace']
        raw = (root/src).read_bytes()
        trace_sha = dual_check(raw,entries[src])
        events = [json.loads(line) for line in raw.splitlines()]
        del raw
        verdict = paper[sid]
        f = root/rec['source_file']
        fields = ['session_id','task','prompt_text','outcome','labeling','model']
        source = pq.read_table(f,columns=fields).slice(rec['row_0'],1).to_pylist()[0]
        assert source['session_id']==sid and source['outcome']==verdict['outcome']=='success'
        assert source['task']==verdict['task']==rec['task']=='twopairs'
        assert source['labeling']['source']==rec['grading_source']=='paper_code'
        task = source['prompt_text'].split('\n## Interface\n',1)[0]
        assert '## Task' in task and 'Assemble the two pairs' in task
        label_exclusion(task,table)
        coords = {(b['tool_use_id']):(ln,n,b) for ln,n,b in native_blocks(events) if b.get('type')=='tool_result'}
        calls = [(ln,n,b) for ln,n,b in native_blocks(events) if b.get('type')=='tool_use']
        assert len({b['id'] for _,_,b in calls})==len(calls)
        history = []
        metrics = Counter()
        cached = {}
        for call_i,(ln,cn,b) in enumerate(calls):
            name,cid,args = b['name'],b['id'],b['input']
            key = (sid,cid)
            result = coords.get(cid)
            # Omitted substantive tool calls terminate a window. No disconnected before/after pairs.
            if not result or result[0]<=ln or (call_i+1<len(calls) and result[0]>=calls[call_i+1][0]):
                history=[]; continue
            rn,rcn,rb = result
            source_meta = dict(call_line_0=ln,call_content_index_0=cn,tool_use_id=cid,
                               reply_line_0=rn,reply_content_index_0=rcn,tool=name)
            if name=='Read' and key in q and set(args)=={'file_path'}:
                proof = q[key]
                rel = proof['requested_path']
                base = '<REPO>/free_agent/sessions/'+sid+'/'
                if not (args['file_path'] in {rel,base+rel} and proof['category']=='direct_capture_read'
                        and re.fullmatch(r'frames/[0-9]+_(?:top|wrist)\.png',rel)):
                    history=[]; continue
                assert (rn,rcn)==(proof['trace_line_index_0'],proof['message_content_index_0'])
                content = rb['content']
                assert len(content)==1 and content[0]['type']=='image' and content[0]['source']['type']=='base64'
                # Defer actual writes until some eligible physical decision uses this picture.
                entry = dict(kind='camera', call=as_call(cid,name,args), cid=cid,
                             image_proof=proof,image_source=content[0]['source'], meta=source_meta)
            elif name=='Bash' and (ops:=robot_ops(args)):
                response=rb.get('content')
                if not isinstance(response,str) or not re.search(r'\{\s*"ok"\s*:',response) or re.search(
                    r'<HOME>|<USER>|/home/|/root/|/mnt/|/Users/|<task-notification>|background task',response,re.I):
                    history=[]; continue
                entry = dict(kind='robot',call=as_call(cid,name,args),cid=cid,ops=ops,meta=source_meta,
                             reply={'role':'tool','tool_call_id':cid,'name':name,'content':[text(response)]})
                window=history[-4:]
                camera_ids=[i for i,e in enumerate(window) if e['kind']=='camera']
                if camera_ids and PHYSICAL.intersection(ops):
                    # Start at a real camera Read. Include intervening robot calls and actual outputs in order.
                    window=window[camera_ids[max(0,len(camera_ids)-2)]:]
                    messages=[{'role':'user','content':[text(task)]}]
                    used=[]
                    for item in window:
                        messages.append(item['call'])
                        meta=item['meta'].copy()
                        if item['kind']=='camera':
                            img=item['image_proof']
                            if item['cid'] not in cached:
                                blob=base64.b64decode(item['image_source']['data'],validate=True)
                                assert len(blob)==img['bytes'] and sha(blob)==img['sha256']
                                cached[item['cid']]=build.store_image(blob,dict(source='native_tool_result_base64',
                                    requested_path=img['requested_path'],native_result_content_index_0=img['result_content_index_0'],
                                    category=img['category']),expected_size=img['actual_tool_image_size'])
                            picture,meta_img=cached[item['cid']]
                            messages.append({'role':'tool','tool_call_id':item['cid'],'name':'Read','content':[picture]})
                            meta['camera']=meta_img
                        else:
                            messages.append(item['reply'])
                        used.append(meta)
                    messages.append(entry['call'])
                    k='yam/'+sid
                    build.add(dict(uid=k+'/line-'+str(ln),episode_key=k,source='yam',success=True,suite='YAM-twopairs',
                        messages=messages,supervise=[len(messages)-1],tools=observed_schemas(),source_sha256=trace_sha,
                        source_locator=dict(repo=manifest['repo'],revision=manifest['revision'],trace=src,
                            paper_trial_file=paper_path,session_id=sid,parquet=rec['source_file'],row_0=rec['row_0'],
                            task=source['task'],model=source['model'],history=used,target=source_meta,
                            target_robot_commands=ops,task_input_source='prompt_text from its beginning through the Task section, before Interface'),
                        success_evidence=dict(outcome='success',source=source['labeling']['source'],
                            manifest_outcome=verdict['outcome'],paper_manifest_sha256=paper_sha,
                            parquet_sha256=entries[rec['source_file']]['lfs']['oid'])))
                    metrics['physical_target_windows']+=1
                    for op in ops: metrics['target_command_'+op]+=1
                history.append(entry);continue
            else:
                history=[];continue
            history.append(entry)
        report[sid]=dict(grading_source=rec['grading_source'],outcome=source['outcome'],
                         decoded_visible_camera_results=len(cached),trace_sha256=trace_sha,**metrics)
        print(sid,report[sid],flush=True)
    assert len(report)==5 and all(a['physical_target_windows']>0 for a in report.values())
    build.finish(dict(repo=manifest['repo'],revision=manifest['revision'],sessions=report,
        native_model_visible_success_sessions=len({r['session_id'] for r in image_q if r['outcome']=='success'}),
        independently_graded_success_sessions=len(slugs),intersecting_sessions=len(report),
        long_exclusion=dict(task_files_checked=sorted(table.values()),matching_instructions=0,
                            provenance='Physical dual-arm YAM twopairs task, real camera media; paper trials and independent parquet source provenance checked against every selected session.'),
        window='Each target is a recorded Bash call from message.content, restricted to a bounded robot_client grammar with literal JSON and optional output truncation. Preceded by a contiguous window of at most four native eligible call-result pairs including one or two direct robot-camera Read calls. An omitted or unsupported tool call breaks the window. Only prior images, never target reply/after-state, are in messages. Non-tool internal telemetry and reasoning are omitted.',
        schemas='Native Read/Bash tool names, native argument keys and argument values. Release does not publish a full original vendor schema; supplied Qwen tool declarations constrain keys to observed fields only. Raw msg.content is used, distinct from platform-specific wire_tool_inputs.',
        outcome='Each row belongs to an independently paper_code-graded success, with successful outcome matched across paper_trials and parquet. Intermediate commands can reflect local failures in these successful sessions. Target action outcome is outside the training input.',
        images='Byte-for-byte original model-visible tool_result base64, matched by tool_use_id and native line/content offsets; only direct published camera reads included. Goal, scratch/processed pictures, standalone posthoc MP4 frames and reconstructed captures excluded.'))


def qa_vision(name):
    from transformers import AutoProcessor
    import torch
    torch.set_num_threads(1)
    proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
    folder=OUTPUT/name
    samples={}
    for row in lines(folder/'rows.jsonl'):
        group=row['suite'] if name=='embodiedbench' else row['episode_key']
        n=sum(i['type']=='image' for m in row['messages'] for i in m['content'])
        if group not in samples or n>samples[group][0]:
            samples[group]=(n,row)
    results=[]
    image_id=proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    for group,(count,row) in sorted(samples.items()):
        rendered=proc.apply_chat_template(row['messages'],tools=row.get('tools'),tokenize=False)
        ims=[]
        for m in row['messages']:
            for b in m['content']:
                if b['type']=='image':
                    with Image.open(b['image']) as im:
                        ims.append(im.convert('RGB'))
        assert len(ims)==rendered.count('<|image_pad|>')==count
        processed=proc(text=[rendered],images=ims,return_tensors='pt')
        grid=processed.image_grid_thw
        patches=grid.prod(dim=1).sum().item()
        visual_tokens=patches//proc.image_processor.merge_size**2
        assert processed.pixel_values.device.type=='cpu'
        assert list(grid.shape)==[count,3] and patches==processed.pixel_values.shape[0]
        assert visual_tokens==int((processed.input_ids==image_id).sum())
        assert processed.input_ids.shape[-1]<164096
        results.append(dict(group=group,uid=row['uid'],image_count=count,
                            image_grid_thw=grid.tolist(),patches=patches,vision_tokens=visual_tokens,
                            input_tokens=processed.input_ids.shape[-1]))
    audit=read(folder/'audit.json')
    audit['real_cpu_vision_processor_probes']=results
    write_atomic(folder/'audit.json',(json.dumps(audit,indent=2,ensure_ascii=False)+'\n').encode())
    print('completed native Qwen image processor test',name,len(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set STARRUA_DATASETS, STARRUA_MIX_ROOT and MODEL_PATH to select the source, output and checkpoint.",
    )
    parser.add_argument('source',choices=['embodiedbench','yam','both','verify-vision'])
    args=parser.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    if args.source in ('embodiedbench','both'): build_eb(tokenizer)
    if args.source in ('yam','both'): build_yam(tokenizer)
    if args.source in ('embodiedbench','both','verify-vision'): qa_vision('embodiedbench')
    if args.source in ('yam','both','verify-vision'): qa_vision('yam')
