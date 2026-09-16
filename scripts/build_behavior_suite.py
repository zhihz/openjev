"""Assistant-authored diagnostics, kept out of training. Not an independent public benchmark."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisionmaking.schema import Question, Option, DecisionRequest
from scripts.prepare_massive import INTENTS

ROOT = Path(__file__).resolve().parents[1]
cases = []


def add(cid, state, lang, question, expected, tag, origin="authored_holdout"):
    cases.append({"id": cid, "language": lang, "tag": tag, "origin": origin,
                  "request": DecisionRequest(state=state, questions=[question]).model_dump(), "expected": expected})


def intent(lang):
    return Question(id="intent", type="choice", question="用户想做什么？" if lang=="zh" else "What does the user want to do?",
        options=[Option(id=k, description=v[0 if lang=="zh" else 1]) for k,v in INTENTS.items()])


def binary(lang, description):
    return Question(id="binary", type="binary", positive_id="yes",
        question=f"用户是否想要：{description}？" if lang=="zh" else f"Does the user want to: {description}?",
        options=[Option(id="yes", description="是，用户提出了该请求。" if lang=="zh" else "Yes, the user requests this."),
                 Option(id="no", description="否，用户没有提出该请求。" if lang=="zh" else "No, the user does not request this.")])


examples = [
 ("simple_reminder", "五分钟后提醒我一下。", "Remind me in five minutes.", "alarm_set", "simple"),
 ("food_distraction", "吃点肯德基吧。也许过一会儿提醒我一下。五分钟后。", "Maybe some KFC. Remind me in a little while. In five minutes.", "alarm_set", "distraction"),
 ("negated_order", "不要帮我点外卖，只要十分钟后提醒我。", "Do not order food for me. Just remind me in ten minutes.", "alarm_set", "negation"),
 ("cancel", "把我明天早上的闹钟取消掉。", "Cancel my alarm for tomorrow morning.", "alarm_remove", "simple"),
 ("weather_distraction", "我正听着歌，帮我查查明天会不会下雨。", "I'm listening to music. Check whether it will rain tomorrow.", "weather_query", "distraction"),
 ("music_negation", "别查天气，给我放一首歌。", "Don't check the weather. Play a song for me.", "play_music", "negation"),
 ("order", "帮我订一份外卖披萨送到家。", "Order a takeaway pizza delivered to my home.", "takeaway_order", "simple"),
 ("calendar", "帮我在日历里安排周四下午的项目会议。", "Add a project meeting on Thursday afternoon to my calendar.", "calendar_set", "simple"),
]
for cid, zh, en, expected, tag in examples:
    for lang, state in [("zh",zh),("en",en)]:
        add(f"{cid}/{lang}/choice",state,lang,intent(lang),expected,tag,
            "user_regression" if cid=="food_distraction" and lang=="zh" else "authored_holdout")
        if expected=="alarm_set":
            add(f"{cid}/{lang}/binary",state,lang,binary(lang,INTENTS["alarm_set"][0 if lang=="zh" else 1]),"yes",tag)

for lang, state in [("zh","提醒我十分钟后出门，同时帮我点一份外卖。"), ("en","Remind me to leave in ten minutes, and order takeaway for me too.")]:
    for key in ["alarm_set", "takeaway_order"]:
        add(f"multi/{lang}/{key}",state,lang,binary(lang,INTENTS[key][0 if lang=="zh" else 1]),"yes","multi_intent")
for lang, state in [("zh","我昨天说过‘五分钟后提醒我’，今天不用提醒了。"),("en","Yesterday I said 'remind me in five minutes'. I do not want a reminder today.")]:
    add(f"quoted/{lang}",state,lang,binary(lang,INTENTS["alarm_set"][0 if lang=="zh" else 1]),"no","quoted_negation")
for lang, state in [("zh","我有点想吃炸鸡，但还没有决定要不要订外卖。"),("en","I feel like fried chicken, but I haven't decided whether to order takeaway.")]:
    add(f"mention/{lang}",state,lang,binary(lang,INTENTS["takeaway_order"][0 if lang=="zh" else 1]),"no","mention_vs_request")

for lang in ["zh","en"]:
    descriptions = ["提问。", "发泄情绪。", "证明观点。", "拉屎"] if lang=="zh" else ["Asking a question", "Venting emotions", "Proving an argument", "Defecating"]
    q = Question(id="speech_act", type="choice", question="用户干在干什么？" if lang=="zh" else "What is the user doing?",
        options=[Option(id=k, description=d) for k,d in zip(["ask","vent","argue","irrelevant"],descriptions)])
    add(f"speech_act/{lang}","佬们。codex和GPT有没有替代品？" if lang=="zh" else "Folks, are there alternatives to Codex and GPT?",lang,q,"ask","unseen_task","user_regression" if lang=="zh" else "authored_holdout")

path = ROOT/"data/behavior-suite.jsonl"
path.write_text("\n".join(json.dumps(c,ensure_ascii=False) for c in cases)+"\n")
print(f"Wrote {len(cases)} holdout diagnostic cases to {path}")
