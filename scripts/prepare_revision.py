"""Separate revision dataset: reviewed semantics + controlled contrasts + public NLI.

User regressions are NEVER read as training examples. Authored contrast templates are
explicitly synthetic; their validation scores are not natural-language acceptance.
"""
import hashlib,itertools,json,random,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from decisionmaking.schema import Record,Question,Option,candidate_text
from decisionmaking.data import audit_splits,load_records
from scripts.prepare_massive import INTENTS
INTENTS = dict(INTENTS)
INTENTS["alarm_set"] = ("设置闹钟或定时提醒", "Set an alarm or timed reminder")

ROOT=Path(__file__).resolve().parents[1]
SPLITS=["train","validation","calibration","test"]
rows={s:[] for s in SPLITS}
assets=json.loads((ROOT/"data/assets.json").read_text())
tokenizer=AutoTokenizer.from_pretrained(assets["model_path"],local_files_only=True)


def add(split,state,lang,q,answer,group,source):
    row=Record(id=f"{group}:{lang}:{len(rows[split])}",group_id=group,language=lang,source=source,
        state=state,question=q,target=[float(o.id==answer) for o in q.options])
    rows[split].append(row)


def bq(lang,desc):
    return Question(id="check",type="binary",question=f"用户是否想要：{desc}？" if lang=="zh" else f"Does the user want to: {desc}?",positive_id="yes",
        options=[Option(id="yes",description="是，用户提出了该请求。" if lang=="zh" else "Yes, the user requests this."),Option(id="no",description="否，用户没有提出该请求。" if lang=="zh" else "No, the user does not request this.")])


# Keep the original intent subset as an anchor, but remove the demonstrably ambiguous
# reminder mappings; do not pretend absence of a source label establishes semantic negation.
for split in SPLITS:
    for r in load_records(ROOT/f"data/processed/{split}.jsonl"):
        if r.question.type=="choice" and "提醒" not in r.state and "remind" not in r.state.lower():
            for option in r.question.options:
                if option.id == "alarm_set":
                    option.description = INTENTS["alarm_set"][0 if r.language == "zh" else 1]
            rows[split].append(r)

actions={
 "alarm_set":(["九分钟后提醒我关窗","半小时后叫我去取包裹","晚上八点提醒我给花浇水","明早六点叫醒我"], ["remind me to close the window in nine minutes","remind me to collect the parcel in half an hour","remind me to water the plants at eight tonight","wake me at six tomorrow"]),
 "alarm_remove":(["关闭今夜的闹钟","删除早晨的闹铃","取消设置的叫醒闹钟","移除所有闹钟"],["turn off tonight's alarm","delete the morning alarm","cancel the wake-up alarm","remove all alarms"]),
 "calendar_set":(["在日历中新增团队例会","把牙医预约加入日程","安排星期六的读书会","创建下个月的生日活动"],["add a team meeting to my calendar","put the dentist appointment on my schedule","schedule a book club on Saturday","create a birthday calendar event next month"]),
 "calendar_query":(["查看周三的日程","查查今天有哪些会议","告诉我下次预约的日期","读一下这周的日历"],["check my schedule on Wednesday","check today's meetings","tell me the date of my next appointment","read this week's calendar"]),
 "play_music":(["播放一段爵士乐","给我放首摇滚歌曲","打开古典音乐歌单","播放我收藏的歌曲"],["play some jazz","play a rock song","start my classical music playlist","play my saved songs"]),
 "weather_query":(["查询周末的天气","看看当地是否降温","告诉我今天的气温","查查下午是否有暴雨"],["check the weekend weather","check whether it will get colder here","tell me today's temperature","check for heavy rain this afternoon"]),
 "takeaway_order":(["帮我下单一份寿司外卖","订购两份炒饭送来","给我点一碗面条外卖","订一份三明治送到办公室"],["order sushi for delivery","order two portions of fried rice delivered here","order a noodle takeaway","order a sandwich delivered to the office"]),
 "transport_query":(["查查下一班公交几点到","查询去车站的地铁路线","告诉我末班电车时间","查询机场大巴的时刻表"],["check when the next bus arrives","look up the subway route to the station","tell me the last tram time","check the airport bus timetable"])
}
mentions={
 "alarm_set":("昨晚的闹钟很响","yesterday's alarm was loud"),"alarm_remove":("我刚才看到了闹钟开关","I noticed the alarm switch"),
 "calendar_set":("同事在讨论会议安排","my colleagues are discussing a meeting"),"calendar_query":("桌上有一本日历","there is a calendar on the desk"),
 "play_music":("邻居一直在听音乐","my neighbor is listening to music"),"weather_query":("我刚看到了一张雨景照片","I just saw a photo of rain"),
 "takeaway_order":("朋友说寿司很好吃","my friend says sushi tastes good"),"transport_query":("窗外开过一辆公交车","a bus passed outside")}
frames={
 "train":[("请{a}。","Please {a}."),("不需要{b}，我想让你{a}。","I do not need you to {b}. I want you to {a}."),("{m}。不过现在请{a}。","{m}. But now please {a}."),("请{a}，同时也请{b}。","Please {a}, and also {b}."),("我只是在聊这些事，没有要求你{b}。","I am only talking about this; I am not asking you to {b}." )],
 "validation":[("我真正需要的是{a}，不用{b}。","What I need is for you to {a}, not {b}."),("顺带说一下，{m}。我要你{a}。","By the way, {m}. I want you to {a}." )],
 "calibration":[("别{b}了，麻烦{a}。","Instead of doing this: {b}, please {a}."),("请同时做两件事：{a}和{b}。","Please do both: {a} and {b}." )],
 "test":[("{m}，这跟我的请求无关。我的请求是{a}。","{m}; that is unrelated. My request is: {a}."),("我的两个请求分别是{a}以及{b}。","My two requests are to {a} and to {b}." )]
}
keys=list(INTENTS)
for split in SPLITS:
    for a,b in itertools.permutations(keys,2):
        for fi,(fz,fe) in enumerate(frames[split]):
            variant=int(hashlib.sha256((a+b+split+str(fi)).encode()).hexdigest()[:8],16)%4
            group=f"controlled:{split}:{a}:{b}:{fi}"
            multi=(split=="train" and fi==3) or (split in ["calibration","test"] and fi==1)
            neither=split=="train" and fi==4
            for li,lang,frame in [(0,"zh",fz),(1,"en",fe)]:
                state=frame.format(a=actions[a][li][variant],b=actions[b][li][(variant+1)%4],m=mentions[b][li])
                source="authored_request_contrasts_v1"
                if not multi and not neither:
                    options=[Option(id=k,description=INTENTS[k][li]) for k in keys]
                    q=Question(id="intent",type="choice",question="用户想做什么？" if lang=="zh" else "What does the user want to do?",options=options)
                    add(split,state,lang,q,a,group,source)
                for probe in [a,b]:
                    answer="yes" if not neither and (probe==a or multi) else "no"
                    add(split,state,lang,bq(lang,INTENTS[probe][li]),answer,group,source)

# Public natural-language inference: translated counterparts share an index group.
for split in SPLITS:
    original="validation" if split in ["validation","calibration"] else split
    tables={lang:pq.read_table(ROOT/f"data/raw/xnli/{lang}/{original}-00000-of-00001.parquet").to_pylist() for lang in ["en","zh"]}
    assert len(tables["en"])==len(tables["zh"])
    candidates=list(range(len(tables["en"])))
    if original=="validation":candidates=[i for i in candidates if i%2==(split=="calibration")]
    candidates.sort(key=lambda i:hashlib.sha256(f"xnli:{original}:{i}".encode()).hexdigest())
    limit=450 if split=="train" else 90
    selected=0
    for i in candidates:
        if selected>=limit:break
        if tables["en"][i]["label"]!=tables["zh"][i]["label"]:raise ValueError("NLI alignment mismatch")
        sample=[]
        for lang in ["en","zh"]:
            r=tables[lang][i]
            ds=["资料能够支持该说法。","资料不足以判断该说法。","资料与该说法矛盾。"] if lang=="zh" else ["The text supports the claim.","There is not enough information to determine the claim.","The text contradicts the claim."]
            q=Question(id="nli",type="choice",question=f"仅根据资料，判断这个说法：{r['hypothesis']}" if lang=="zh" else f"Based only on the text, evaluate this claim: {r['hypothesis']}",
                options=[Option(id=k,description=d) for k,d in zip(["entailment","neutral","contradiction"],ds)])
            if len(tokenizer.encode(r["premise"]))>512 or max(len(tokenizer.encode(candidate_text(q,o))) for o in q.options)>96:break
            sample.append((r,q,lang))
        if len(sample)!=2:continue
        for r,q,lang in sample:add(split,r["premise"],lang,q,["entailment","neutral","contradiction"][r["label"]],f"xnli:{original}:{i}","XNLI public translated NLI")
        selected+=1

# Any identical state/premise family across splits is removed from all splits rather
# than preferentially moving test content into train. This also excludes user states.
texts={}
for s,rs in rows.items():
    for r in rs:texts.setdefault(r.state.strip().casefold(),set()).add(s)
bad={t for t,ss in texts.items() if len(ss)>1}
regression_states={json.loads(l)["request"]["state"].strip().casefold() for l in (ROOT/"data/behavior-suite.jsonl").read_text().splitlines()}
out=ROOT/"data/revision";out.mkdir(exist_ok=True)
for s in SPLITS:
    rows[s]=[r for r in rows[s] if r.state.strip().casefold() not in bad|regression_states]
    (out/f"{s}.jsonl").write_text("\n".join(r.model_dump_json() for r in rows[s])+"\n")
audit=audit_splits({s:out/f"{s}.jsonl" for s in SPLITS})
manifest={"audit":audit,"sources":{s:dict(Counter(r.source for r in rs)) for s,rs in rows.items()},
    "excluded_cross_split_states":len(bad),"user_regressions_in_training":False,
    "limitations":"Controlled templates are synthetic; no unseen-task or calibration guarantee. XNLI redistribution license not yet verified; local research only."}
(out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(manifest,indent=2,ensure_ascii=False))
