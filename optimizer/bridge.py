from optimizer.machine import machine_optimize

from optimizer.multivar import optimize

from optimizer.polynomial import variables_used

from frontend.multivar import (
    prove,
    dag_cost,
)


def rename(node,old,new):

    op = node[0]

    if op == "var":

        return (
            "var",
            new if node[1] == old
            else node[1],
        )

    if op == "const":
        return node

    return (
        op,
        rename(node[1],old,new),
        rename(node[2],old,new),
    )


def optimize_combined(source,parameters):

    best,trace = optimize(
        source,parameters
    )

    used = variables_used(source)

    if len(used) == 1:

        variable = next(iter(used))

        candidate,legacy_trace = (
            machine_optimize(
                rename(
                    source,variable,"x"
                )
            )
        )

        candidate = rename(
            candidate,"x",variable
        )

        proof = prove(
            source,candidate,parameters
        )

        accepted = (
            proof["verdict"] == "PASS"
            and dag_cost(candidate)
            < dag_cost(best)
        )

        trace["legacy_engine"] = {
            "proof":proof,
            "accepted":accepted,
            "candidate":candidate,
        }

        if accepted:
            best = candidate

    from optimizer.search_v021 import search, cost
    try:
        search_root = best if dag_cost(best) < dag_cost(source) else source
        candidates, details = search(search_root, parameters, 64, seeds=(best,))
        trace["search_v021"] = details
        for candidate in candidates:
            if cost(candidate) < cost(best):
                best = candidate
    except Exception as exc:
        trace["search_v021"] = {"verdict": "ABSTAIN", "reason": str(exc)}
    from verifier.known_bits import simplify_known_bits
    try:
        kb_cand = simplify_known_bits(best, width=64)
        if kb_cand != best and dag_cost(kb_cand) <= dag_cost(best):
            kb_proof = prove(source, kb_cand, parameters)
            if kb_proof.get("verdict") == "PASS":
                best = kb_cand
                trace["known_bits"] = {"verdict": "PASS", "accepted": True}
    except Exception as exc:
        trace["known_bits"] = {"verdict": "ABSTAIN", "reason": str(exc)}

    return best,trace
