#!/usr/bin/env python3
"""Convert pinned, publisher-indexed Guava and CaPtain episodes for the Qwen3.5 mixed run."""
import argparse
import hashlib
import io
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

legacy_work = os.environ.get("PEAR_WORK")
data_default = Path(legacy_work).absolute().parent / "datasets" if legacy_work else Path("playground/Datasets/EmbodiedAgent")
mix_default = Path(legacy_work) / "data/peaRSFT/agentic_mix_v1" if legacy_work else Path("playground/Datasets/AgenticRollouts/mix")
model_default = Path(legacy_work or ".") / "models/Qwen3.5-9B"
DATA = Path(os.environ.get("STARRUA_DATASETS", os.environ.get("PEAR_DATASETS", data_default))).absolute()
CONTROL = DATA / "agentic_download_control_20261202"
OUT = Path(os.environ.get("STARRUA_MIX_ROOT", os.environ.get("PEAR_MIX_ROOT", mix_default))).absolute()
MODEL = os.environ.get("MODEL_PATH", str(model_default))
SOURCES = {
    'guava': ('Guava-4B-SFT-data', 'AIcell/Guava-4B-SFT-data', 'c8ad063ce81b822885117363ae819a82d12b5fa8',
              'data/version-13b/training.jsonl', 'dd33b7c53016905570d48ad0bfcedc9cd9a8aae9a2add1fcb00718ca4028a26f'),
    'captain': ('CaPtain-SFT-Data', 'YijiaFan/CaPtain-SFT-Data', 'c3e8314ad16edd96b31c7912ecd22ac15419ce85',
                'data/sft.jsonl', '84644e7e387314cef676842b9a69e3755eb55b1018a1083588f91f339e3882f7'),
}
GSO = {'libero_goal', 'libero_object', 'libero_spatial'}
HARNESS = ('https://github.com/waltstephen/CaPtain-Harness/blob/7e3221cd61ee5f1d485ff92650ed5148b9b0da4e/'
           'src/captain_harness/adapters/libero/backend.py#L36-L64')

def dump(obj):
    return json.dumps(obj, separators=(',',':'), ensure_ascii=False)

def check(test, explanation):
    if not test:
        raise ValueError(explanation)

def read_record(stream, locator):
    stream.seek(locator['byte_offset'])
    buf = stream.read(locator['byte_length'])
    return json.loads(buf), hashlib.sha256(buf).hexdigest()

def shell(source, episode_id, row_id, digest, locator):
    _, repo, rev, filename, file_sha = SOURCES[source]
    return {
        'uid': f'{source}/{row_id}', 'episode_key': f'{source}/{episode_id}', 'source': source,
        'source_sha256': digest,
        'origin': {'repository':repo,'revision':rev,'file':filename,'file_sha256':file_sha,
                   'episode_id':episode_id,'row_id':row_id,'byte_offset':locator['byte_offset'],
                   'byte_length':locator['byte_length'],'row_index_zero_based':locator['row_index_zero_based']
                   if 'row_index_zero_based' in locator else locator['row_0']},
    }

def absolute(root, rel):
    path = Path(rel)
    check(not path.is_absolute() and '..' not in path.parts and path.suffix.lower() in {'.png','.jpg','.jpeg'}, rel)
    return str(root/path)

def image_paths(msgs):
    return [p['image'] for m in msgs if isinstance(m.get('content'),list) for p in m['content'] if p['type']=='image']

def build_guava(episode, fd, root, stats):
    if not episode['strict_native_multiturn']:
        stats['excluded_unproven_native_episodes']+=1
        return
    data, digest = read_record(fd, episode)
    uid = data['id']
    check(uid == episode['episode_id'] and digest == episode['raw_row_sha256'], uid)
    md = json.loads(data['metadata'])
    paths = iter(data['images'])
    msgs, supervise = [], []
    for i,m in enumerate(data['messages']):
        role = m['role']
        content = m['content']
        if role=='assistant':
            check(m.get('loss') is True and content.startswith('<think>') and '</think>' in content, uid)
            if i<len(data['messages'])-1:
                call = re.search(r'<tool_call>(.*?)</tool_call>', content, flags=re.S)
                check(call,uid)
                spec=json.loads(call[1])
                check(isinstance(spec['name'],str) and isinstance(spec['arguments'],dict),uid)
                stats['supervised_tool_calls']+=1
            else:
                check('<tool_call>' not in content and 'Task complete.' in content,uid)
                stats['supervised_success_finishes']+=1
            supervise.append(i)
        if role=='user':
            pieces=content.split('<image>')
            check(len(pieces)==2, uid)
            content=[]
            if pieces[0]:
                content.append({'type':'text','text':pieces[0]})
            content.append({'type':'image','image':absolute(root,next(paths))})
            if pieces[1]:
                content.append({'type':'text','text':pieces[1]})
            if i>1:
                role='tool'
        msgs.append({'role':role,'content':content})
    check(next(paths,None) is None and len(supervise)==episode['assistant_turns'], uid)
    check(md['success'] is True and all(episode['strict_criteria'].values()), uid)
    row=shell('guava',uid,uid,digest,episode)
    row.update(messages=msgs,supervise=supervise,task=episode['task'],
               success_evidence={'metadata.success':True,'metadata.quality.task_success':True,'metadata.quality.eligible':True,
                                 'strict_native_multiturn':True,'metadata.final_reward':md['final_reward']})
    row['origin']['published_role_mapping']='First user is the task. Each subsequent source user is the observed tool result of the immediately preceding inline JSON call.'
    yield row

def normalize_captain(msgs, root):
    out=[]
    for m in msgs:
        norm=dict(m)
        if isinstance(m['content'],list):
            parts=[]
            for part in m['content']:
                if part['type']=='image':
                    parts.append(dict(part,image=absolute(root,part['image'])))
                else:
                    check(part['type']=='text' and isinstance(part['text'],str),'unknown content part')
                    parts.append(part)
            norm['content']=parts
        out.append(norm)
    return out

def build_captain(ep, fd, root, stats):
    if ep['suite'] not in GSO:
        return
    suite,task,seed=ep['suite'],ep['task_id'],ep['seed']
    state_kind='official' if seed<1000 else 'fresh'
    init_index=seed%50 if state_kind=='official' else seed-1000
    stats['eligible_'+suite+'_episodes']+=1
    stats['state_'+state_kind+'_episodes']+=1
    if suite=='libero_goal' and state_kind=='official' and 40<=init_index<=49:
        stats['excluded_goal100_overlap_episodes']+=1
        return
    seen={}
    uid=ep['episode']
    for w in sorted(ep['source_windows'], key=lambda r:(r['request_index'],r['row_0'])):
        data,digest=read_record(fd,w)
        m=data['meta']
        rid=data['id']
        check(m['episode']==uid and m['suite']==suite and m['task_id']==task and m['seed']==seed, rid)
        check(m['source']=='agent' and m['host_final_success'] is True and ep['host_final_success'] is True,rid)
        stats['eligible_source_windows']+=1
        if m.get('nosup_reason'):
            stats['excluded_nosup_windows']+=1
            continue
        msgs=data['messages']
        check(image_paths(msgs)==data['images'] and len(data['images'])==m['n_images'], rid)
        check(len(data['tools'])==1 and data['tools'][0]['function']['name']=='python' and '# TASK.md' in msgs[0]['content'],rid)
        check(msgs[-1]['role']=='assistant',rid)
        apos=[i for i,p in enumerate(msgs) if p['role']=='assistant']
        ords=m['supervise_turns'] if m.get('supervise_turns') is not None else [len(apos)-1]
        check(ords==sorted(set(ords)) and all(0<=k<len(apos) for k in ords),rid)
        accepted, call_ids=[], []
        for o in ords:
            target_i=apos[o]
            act=msgs[target_i]
            if not act.get('tool_calls'):
                stats['excluded_nontool_assistant_targets']+=1
                continue
            check(len(act['tool_calls'])==1,rid)
            call=act['tool_calls'][0];tool=call['function'];call_id=call['id']
            check(tool['name']=='python' and isinstance(tool['arguments'].get('input'),str) and tool['arguments']['input'].strip(),rid)
            # A source turn can repeat in many overlapping or compacted views.
            signature=hashlib.sha256(dump([act.get('content'),act.get('reasoning_content'),tool]).encode()).hexdigest()
            if call_id in seen:
                check(seen[call_id]==signature, 'conflicting published tool call '+call_id)
                stats['duplicate_supervision_targets_removed']+=1
                continue
            seen[call_id]=signature
            accepted.append(target_i);call_ids.append(call_id)
        if not accepted:
            stats['windows_without_eligible_tool_target']+=1
            continue
        # Drop only source messages strictly after the last retained target. All earlier observations are unmodified.
        cropped=msgs[:accepted[-1]+1]
        stats['trailing_messages_after_last_target_excluded']+=len(msgs)-len(cropped)
        normalized=normalize_captain(cropped,root)
        check(accepted[0] > max(i for i,x in enumerate(cropped) if x['role']=='user'),rid)
        check(bool(image_paths(normalized)),rid)
        row=shell('captain',uid,rid,digest,w)
        row.update(messages=normalized,tools=data['tools'],supervise=accepted,task_id=task,suite=suite,
                   success_evidence={'meta.host_final_success':True,'meta.source':'agent'},
                   published_code_rewritten=True)
        row['origin'].update(subset=m['subset'],generator_origin=m['origin'],request_index=m['request_index'],
                             turn_index=m['turn_index'],source_supervise_turns=m.get('supervise_turns'),
                             supervised_tool_call_ids=call_ids,publisher_reported_tokens=m['total_tokens'],
                             publisher_loss_weight=m.get('loss_weight',1.0),seed=seed,init_state_source=state_kind,
                             init_state_index=init_index,normalized_helper_library=['val','need','downq','go'])
        stats['supervised_tool_calls']+=len(accepted)
        yield row

def image_qa(source, root, paths):
    from PIL import Image
    if source=='guava':
        manifest=json.loads((root/'checksums.json').read_text())
    else:
        manifest={r['path']:r['lfs']['oid'] for r in json.loads((DATA/'CaPtain-SFT-Data-control/repo_manifest.json').read_text())['files'] if r['path'].startswith('images/') and 'lfs' in r}
    def verify(p):
        path=Path(p); rel=path.relative_to(root).as_posix();buf=path.read_bytes()
        check(hashlib.sha256(buf).hexdigest()==manifest[rel],p)
        with Image.open(io.BytesIO(buf)) as im:
            im.load()
            return f'{im.format}:{im.mode}:{im.width}x{im.height}'
    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(Counter(ex.map(verify,sorted(paths))))

def build(source):
    from transformers import AutoProcessor
    name,repo,rev,file,file_sha=SOURCES[source]
    root=DATA/name
    qc=CONTROL/name
    proof=json.loads((qc/'VERIFIED.json').read_text())
    check(proof['revision']==rev and proof['failed']==0, source)
    out=OUT/source;out.mkdir(parents=True,exist_ok=True)
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    stats=Counter()
    image_set=set();uids=set();ep_set=set();suites=Counter();tasks=Counter();source_lengths=[]
    sha=hashlib.sha256()
    idx=(qc/'success_multiturn.jsonl').read_bytes()
    builder=build_guava if source=='guava' else build_captain
    partial=out/f'.rows.{os.getpid()}.tmp'
    with (root/file).open('rb') as fd, partial.open('wb') as dst:
        for line in idx.splitlines():
            episode=json.loads(line)
            stats['source_success_multiturn_episodes']+=1
            for row in builder(episode,fd,root,stats):
                uid=row['uid'];ep=row['episode_key']
                check(uid not in uids, uid);uids.add(uid);ep_set.add(ep)
                messages=row['messages']
                supervise=row['supervise']
                check(supervise==sorted(set(supervise)) and supervise and supervise[-1]==len(messages)-1,uid)
                check(all(messages[i]['role']=='assistant' for i in supervise),uid)
                row['success']=True
                row.setdefault('suite','guava')
                images=image_paths(messages)
                rendered=proc.apply_chat_template(messages,tools=row.get('tools'),tokenize=False,add_generation_prompt=False)
                check(rendered.count('<|image_pad|>')==len(images) and len(images)>0,uid)
                check(rendered.count('<|im_start|>assistant\n')==sum(m['role']=='assistant' for m in messages),uid)
                if source=='guava':
                    check(rendered.count('<|im_start|>assistant\n<think>')==len(supervise),uid)
                else:
                    for i in supervise:
                        code=messages[i]['tool_calls'][0]['function']['arguments']['input']
                        check(code in rendered, uid)
                    source_lengths.append(row['origin']['publisher_reported_tokens'])
                suites[row['suite']]+=1
                tasks[row['task'] if source=='guava' else f"{row['suite']}/{row['task_id']}"]+=1
                image_set.update(images)
                stats['image_references']+=len(images)
                stats['supervised_assistant_messages']+=len(supervise)
                stats['rows_with_prior_tool_feedback']+=any(m['role']=='tool' for m in messages[:supervise[-1]])
                buf=(dump(row)+'\n').encode()
                sha.update(buf);dst.write(buf)
    stats['episodes_written']=len(ep_set);stats['rows_written']=len(uids);stats['unique_images_verified']=len(image_set)
    if source=='guava':
        check(len(uids)==72 and stats['supervised_tool_calls']==855 and stats['supervised_success_finishes']==72,source)
    else:
        stats.setdefault('duplicate_supervision_targets_removed',0)
        stats.setdefault('excluded_goal100_overlap_episodes',0)
        check(len(ep_set)==816 and stats['eligible_source_windows']==5152 and stats['supervised_tool_calls']==17334,source)
    print(f'{source}: rows={len(uids)}, verifying {len(image_set)} unique images',flush=True)
    shapes=image_qa(source,root,image_set)
    audit={'source':source,'repository':repo,'revision':rev,'source_file_sha256':file_sha,
           'source_success_index_sha256':hashlib.sha256(idx).hexdigest(),'rows_file':'rows.jsonl','rows_sha256':sha.hexdigest(),
           'counts':dict(stats),'image_decodes_by_format':shapes,'suites_rows':dict(suites),'task_rows':dict(tasks),
           'renderer':MODEL,'all_rows_chat_template_rendered':True,
           'holdout': 'Guava is a different environment. Only original strict native main episodes accepted.' if source=='guava'
               else 'Standard G/S/O suites only. Excluded all LIBERO-10 and LIBERO-90, QA and explicit old Goal100 official trials 40–49. Fresh state ids are disjoint from official state ids.',
           'supervision': 'All publisher loss=true assistant actions and final success declaration; feedback role mapped to tool so Qwen retains prior reasoning.'
               if source=='guava' else 'Source supervise_turns or last assistant only, after removing nosup_reason and non-tool answers. Deduplicated by episode/call-id; no observations after final retained target. All prior source context and native Python schema retained. Rewritten actions and original per-row weight recorded as provenance only.'}
    audit['success']=True
    audit['success_evidence']=({'metadata.success':True,'metadata.quality.task_success':True,'metadata.quality.eligible':True} if source=='guava' else {'meta.host_final_success':True,'meta.source':'agent'})
    if source_lengths:
        audit['captain_seed_mapping_evidence']=HARNESS
        audit['publisher_tokens_per_retained_window']={str(k):sum(n<=k for n in source_lengths) for k in (8192,16384,32768,65536)}
        audit['publisher_tokens_per_retained_window'].update(min=min(source_lengths),max=max(source_lengths))
    auditpart=out/f'.audit.{os.getpid()}.tmp';auditpart.write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    partial.replace(out/'rows.jsonl')
    auditpart.replace(out/'audit.json')
    print(json.dumps(audit,ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set STARRUA_DATASETS, STARRUA_MIX_ROOT and MODEL_PATH to select the source, output and checkpoint.",
    )
    parser.add_argument('source',choices=['guava','captain'])
    build(parser.parse_args().source)
