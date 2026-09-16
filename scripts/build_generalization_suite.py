"""Freeze a development generalization protocol before adaptation evaluation.

Public held-out labels plus authored held-out task families. Authored tasks are
not an independent human benchmark. All views of a bilingual family stay together.
"""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decisionmaking.data import file_hash,load_records
from decisionmaking.schema import DecisionRequest,Question,Option
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/generalization-v1';OUT.mkdir(exist_ok=True)
rows=[]
blocked=set()
for directory in ['revision','revision-v2']:
 for split in ['train','validation','calibration','test']:
  blocked.update(r.state.strip().casefold() for r in load_records(ROOT/f'data/{directory}/{split}.jsonl'))
blocked.update(json.loads(l)['request']['state'].strip().casefold() for l in (ROOT/'data/behavior-suite.jsonl').read_text().splitlines())


def add_views(group,states,question,options,answer,axis,family,source):
 if any(s.strip().casefold() in blocked for s in states.values()):return
 for state_lang in ['en','zh']:
  for query_lang in ['en','zh']:
   q=Question(id='q',type='choice',question=question[query_lang],options=[Option(id=k,description=v[query_lang]) for k,v in options.items()])
   rows.append({'id':f'{group}:{state_lang}:{query_lang}','group_id':group,'axis':axis,'task_family':family,'source':source,'state_language':state_lang,'query_language':query_lang,'expected':answer,'request':DecisionRequest(state=states[state_lang],questions=[q]).model_dump()})


def bilingual(zh,en):return {'zh':zh,'en':en}

sets={
 'email':{'email_sendemail':bilingual('发送电子邮件','Send an email'),'email_query':bilingual('查询收到的电子邮件','Check received emails'),'email_addcontact':bilingual('添加邮件联系人','Add an email contact'),'email_querycontact':bilingual('查询邮件联系人的信息','Look up an email contact')},
 'lights':{'iot_hue_lighton':bilingual('打开灯','Turn lights on'),'iot_hue_lightoff':bilingual('关闭灯','Turn lights off'),'iot_hue_lightdim':bilingual('调暗灯光','Dim the lights'),'iot_hue_lightup':bilingual('调亮灯光','Brighten the lights')}
}
raw={lang:{str(r['id']):r for r in map(json.loads,(ROOT/f'data/raw/{locale}.jsonl').read_text().splitlines())} for lang,locale in [('en','en-US'),('zh','zh-CN')]}
for domain,options in sets.items():
 for label in options:
  candidates=[r for r in raw['en'].values() if r['partition']=='test' and r['intent']==label]
  candidates.sort(key=lambda r:hashlib.sha256(f"open-label:{r['id']}".encode()).hexdigest())
  selected=0
  for r in candidates:
   states={lang:raw[lang][str(r['id'])]['utt'] for lang in raw}
   if any(s.strip().casefold() in blocked for s in states.values()):continue
   if selected>=6:break
   assert all(raw[lang][str(r['id'])]['intent']==label for lang in raw)
   add_views(f"massive:{r['id']}",states,bilingual('用户请求执行什么操作？','What operation does the user request?'),options,label,'unseen_labels',domain,'MASSIVE 1.1 official test labels')
   selected+=1

acts={'ask':bilingual('询问信息','Ask for information'),'request':bilingual('要求执行操作','Request an action'),'feeling':bilingual('表达情绪感受','Express an emotion'),'report':bilingual('陈述一项事实','Report a fact')}
speech=[
 ('ask','鲸鱼为什么需要到水面呼吸？','Why do whales need to surface to breathe?'),
 ('ask','这两种电池有什么区别？','What is the difference between these two batteries?'),
 ('request','把这段文字复制到一个新文档里。','Copy this text into a new document.'),
 ('request','请把文件按修改日期排序。','Sort the files by modification date.'),
 ('feeling','实在太令人失望了，我现在气坏了。','This is so disappointing. I am furious right now.'),
 ('feeling','终于完成了，我高兴得想跳起来！','It is finally finished. I am so happy I could jump for joy!'),
 ('report','仓库在每天下午三点关门。','The warehouse closes at three every afternoon.'),
 ('report','这台打印机的型号是 R42。','The model number of this printer is R42.')]
for i,(answer,zh,en) in enumerate(speech):
 add_views(f'speech:{i}',bilingual(zh,en),bilingual('这句话的主要交际目的是什么？','What is the primary communicative purpose of this message?'),acts,answer,'unseen_task','speech_act','Assistant-authored diagnostic; not independent human annotation')
options={'yes':bilingual('符合条件','Meets the condition'),'no':bilingual('不符合条件','Does not meet the condition'),'unknown':bilingual('信息不足，无法判断','Insufficient information to determine')}
rules=[
 ('yes','规则：购买至少三本书可获返券。该订单购买了四本书。','Rule: buying at least three books earns a voucher. This order contains four books.'),
 ('no','规则：购买至少三本书可获返券。该订单购买了两本书。','Rule: buying at least three books earns a voucher. This order contains two books.'),
 ('unknown','规则：购买至少三本书可获返券。该订单未注明书的数量。','Rule: buying at least three books earns a voucher. The number of books is not given.'),
 ('yes','规则：设备重量不超过十公斤才可寄送。该设备重十公斤。','Rule: a device can be shipped only if it weighs at most ten kilograms. This device weighs ten kilograms.'),
 ('no','规则：设备重量不超过十公斤才可寄送。该设备重十二公斤。','Rule: a device can be shipped only if it weighs at most ten kilograms. This device weighs twelve kilograms.'),
 ('unknown','规则：设备重量不超过十公斤才可寄送。只知道设备是蓝色的。','Rule: a device can be shipped only if it weighs at most ten kilograms. All that is known is that this device is blue.')]
for i,(answer,zh,en) in enumerate(rules):
 add_views(f'rule:{i}',bilingual(zh,en),bilingual('根据资料，这个对象符合所述条件吗？','Based on the text, does this item meet the stated condition?'),options,answer,'unseen_task','rule_application','Assistant-authored diagnostic; not independent human annotation')
path=OUT/'suite.jsonl'
content='\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n'
if path.exists() and path.read_text()!=content:raise ValueError('Frozen suite would change; create a new version instead')
path.write_text(content)
manifest={'suite_sha256':file_hash(path),'records':len(rows),'families':len({r['group_id'] for r in rows}),'axes':['unseen_labels','unseen_task','en->zh and zh->en question/candidates'],
 'excluded_training_labels':list(sets['email'])+list(sets['lights']),
 'reserved_task_families':['speech_act','rule_application'],'minimum_screening_accuracy':.85,
 'gate_note':'Every task-family and language direction must meet screening threshold; small related views cannot establish acceptance. Do not tune on this suite.',
 'limitations':'Authored cases and public labels have not received independent review. This is a frozen development challenge, not a sealed human acceptance benchmark.'}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(manifest,ensure_ascii=False,indent=2))
