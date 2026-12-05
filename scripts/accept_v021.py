"""Development witnesses only; previously exposed corpus is not an independent holdout."""
import os
import accept_v020 as old
import accept_v0201 as portfolio
from optimizer.search_v021 import search
from verifier.integer_width import emit_width
from frontend.multivar import parse_expression

def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cases=[
        ("(x|y)-(x&y)",("x","y")),
        ("((x+y)+z)+1",("x","y","z")),
        ("(x*y+x*z)-(y+z)*(x-1)",("x","y","z")),
        ("(x^y)+2*(x&y)",("x","y")),
    ]
    report={"scope":"development witnesses, not independent holdout",
            "global_target_110":"NOT_PROVEN","production_release":"HOLD","cases":[]}
    for width in (32,64):
        for expression,p in cases:
            source=parse_expression(expression,p)
            candidates,trace=search(source,p,width,seconds=5)
            if not candidates: raise RuntimeError("NO_VERIFIED_WITNESS:"+expression)
            item=dict(expression=expression,parameters=p,width=width,
                      reference_llvm=emit_width(source,p,width))
            row=portfolio.case(item,len(report["cases"]),"development")
            row["search"]=trace
            report["cases"].append(row)
            old.write(old.OUT/"report.json",report)
            print(width,expression,row["selected"],row["unique_machine"],flush=True)
    report["verdict"]="PASS_DEVELOPMENT_WITNESSES"
    old.write(old.OUT/"report.json",report)
if __name__=="__main__": main()
