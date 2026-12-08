"""Summarize process medians, absolute memory, repeated-step traces and paired deltas."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles
from xml.etree import ElementTree as ET

COLORS = {"a7":"#88456e", "a8":"#19618c", "numpy":"#27805e", "torch":"#b85019"}


def quart(values):
    assert len(values)==5
    q = quantiles(values,n=4,method="inclusive")
    return median(values), q[0], q[2]


def csvfile(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summary(out):
    groups, mem, allocations = {},{},{}
    with (out/"timings.jsonl").open("w") as raw:
        for f in sorted([*out.glob("timing-*.json"), *out.glob("pair-*.json"), *out.glob("focus-*.json")]):
            proc = json.loads(f.read_text())
            for row in proc["data"]:
                times = row["samples_ns"]
                assert len(times)==20 and len(row["warmups_ns"])==5
                record = dict(group=proc["group"], label=proc["label"], rep=proc["rep"], pid=proc["meta"]["pid"], **row)
                raw.write(json.dumps(record)+"\n")
                key = (proc["group"],proc["label"],row["case"],row["dtype"],row["mode"])
                groups.setdefault(key,{})[proc["rep"]] = median(times) / row["loops"] / 1000
    stats=[]
    for (group,label,case,dtype,mode), reps in sorted(groups.items()):
        m,q1,q3 = quart(list(reps.values()))
        batch = int(case[3:]) if case.startswith("mlp") else 0
        stats.append(dict(group=group,backend=label,case=case,dtype=dtype,scope=mode,
                          median_us=m,q1_us=q1,q3_us=q3,iqr_us=q3-q1,
                          examples_per_sec=batch*1e6/m if batch else "",replicate_us=list(reps.values())))
    csvfile(out/"timing-summary.csv",stats)
    for p in out.glob("memory-*.json"):
        proc=json.loads(p.read_text())
        mem.setdefault((proc["label"],proc["scenario"]),{})[proc["rep"]]=proc["data"]
    memrows=[]
    for (label,scenario), reps in sorted(mem.items()):
        m,q1,q3 = quart([x["peak_rss"]/2**20 for x in reps.values()])
        diffs = [(r["peak_rss"]-mem[label,"inputs"][i]["peak_rss"])/2**20 for i,r in reps.items()]
        ref = reps[0]
        memrows.append(dict(backend=label,scenario=scenario,peak_mib=m,q1_mib=q1,q3_mib=q3,
                            incremental_mib=median(diffs),setup_peak_mib=median(r["setup_peak"] for r in reps.values())/2**20,
                            max_refs_alive=max(r.get("refs_alive",0) for r in reps.values()),
                            refs_checked=ref.get("refs_checked"),live_operations=ref.get("live_operations"),
                            **ref["persistent"]))
    csvfile(out/"memory-summary.csv",memrows)
    for p in out.glob("allocation-*.json"):
        proc=json.loads(p.read_text())
        allocations.setdefault(proc["label"],[]).append(proc["data"])
    rows=[]
    for label,reps in sorted(allocations.items()):
        m,q1,q3=quart([r["traced_peak"]/2**20 for r in reps])
        rows.append(dict(backend=label,traced_mib=m,q1_mib=q1,q3_mib=q3,
                         peak_rss_mib=median(r["peak_rss"] for r in reps)/2**20,
                         prior_peak_mib=median(r["before_peak"] for r in reps)/2**20))
    csvfile(out/"matmul-memory.csv",rows)
    return stats,memrows,mem


def plot(path,title,axis,labels,series,*,log=False):
    w,h=865,380
    l,t,gw,gh=84,81,740,225
    root=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox=f"0 0 {w} {h}",
                    attrib={"font-family":"sans-serif","font-size":"13","role":"img"})
    ET.SubElement(root,"title").text=title
    ET.SubElement(root,"rect",width="100%",height="100%",fill="white")
    def text(x,y,s,**kw):
        ET.SubElement(root,"text",x=str(x),y=str(y),attrib=kw).text=str(s)
    text(l,26,title,**{"font-size":"21"})
    for i,name in enumerate(series):
        text(l+150*i,52,name,fill=COLORS[name])
    values=[v for line in series.values() for v in line if v is not None]
    top=math.ceil(math.log10(max(values))) if log else max(values)*1.05
    low=math.floor(math.log10(min(values))) if log else 0.
    def y(v):
        return t+gh*(1-((math.log10(v) if log else v)-low)/(top-low))
    def x(i):
        return l+24+(gw-48)*i/(len(labels)-1)
    ticks=[10**n for n in range(low,top+1)] if log else [top*i/4 for i in range(5)]
    for tick in ticks:
        yt=y(tick)
        ET.SubElement(root,"path",d=f"M{l} {yt} h{gw}",stroke="#d9dee4")
        text(l-8,yt+4,f"{tick:,.3g}",**{"text-anchor":"end"})
    for i,label in enumerate(labels):
        text(x(i),t+gh+22,label,**{"text-anchor":"middle"})
    for name,line in series.items():
        points=[(x(i),y(v)) for i,v in enumerate(line) if v is not None]
        ET.SubElement(root,"polyline",points=" ".join(f"{a:.2f},{b:.2f}" for a,b in points),
                      fill="none",stroke=COLORS[name],attrib={"stroke-width":"2.5"})
        for a,b in points:
            ET.SubElement(root,"circle",cx=str(a),cy=str(b),r="3.7",fill=COLORS[name])
    text(l,t+gh+50,axis)
    ET.ElementTree(root).write(path,encoding="utf-8",xml_declaration=True)


def figures(out,stats,memrows,mem):
    def time(backend,case,scope):
        group="pair" if backend in ("a7","a8") else "timing"
        return next(r for r in stats if (r["group"],r["backend"],r["case"],r["dtype"],r["scope"])
                    ==(group,backend,case,"float32",scope))
    cases=["mm64","mm64T","mm256","mm256T","asym","asymT","large"]
    plot(out/"matmul.svg","Float32 matmul · inference","Median microseconds, logarithmic axis. T = transposed inputs.",
         cases,{b:[time(b,c,"inference")["median_us"] for c in cases] for b in ("numpy","a8","torch")},log=True)
    plot(out/"matmul-backward.svg","Float32 matmul · fresh-graph backward","Median microseconds, logarithmic axis.",
         cases,{b:[time(b,c,"backward")["median_us"] for c in cases] for b in ("a7","a8","torch")},log=True)
    sizes=[1,32,128]
    plot(out/"training-throughput.svg","64 → 64 → 10 MLP · complete Adam step","Examples per second by minibatch size.",
         sizes,{b:[time(b,f"mlp{s}","step")["examples_per_sec"] for s in sizes] for b in ("a7","a8","torch")})
    modes=["inputs","inference","one","1000"]
    def peak(b,s):
        return next((r["peak_mib"] for r in memrows if (r["backend"],r["scenario"])==(b,s)),None)
    plot(out/"memory.svg","MLP process memory · separate fresh processes","Absolute peak RSS in MiB, median of five processes.",
         modes,{b:[peak(b,s) for s in modes] for b in ("numpy","a7","a8","torch")})
    series={}
    for b in ("a7","a8","torch"):
        traces=[r["trace"] for r in mem[b,"1000"].values()]
        steps=[item[0] for item in traces[0]]
        series[b]=[median(r[i][1]/2**20 for r in traces) for i in range(len(steps))]
    plot(out/"memory-trace.svg","Repeated Adam steps · current process RSS","MiB by sampled step (categorical spacing).",
         steps,series)
    paired=[]
    for item in stats:
        if item["group"]=="pair" and item["backend"]=="a8":
            other=next(r for r in stats if (r["group"],r["backend"],r["case"],r["dtype"],r["scope"])==
                       ("pair","a7",item["case"],item["dtype"],item["scope"]))
            paired.append(dict(case=item["case"],dtype=item["dtype"],scope=item["scope"],
                               baseline_us=other["median_us"],candidate_us=item["median_us"],
                               latency_change_pct=100*(item["median_us"]/other["median_us"]-1)))
    csvfile(out/"paired-summary.csv",paired)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--baseline-only",action="store_true")
    args=p.parse_args()
    stats,rows,mem=summary(args.output)
    if not args.baseline_only:
        figures(args.output,stats,rows,mem)
